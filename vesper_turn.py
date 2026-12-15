"""VesperTurn: the turn model. It reads the voice activity, the mel, the recognizer's newest frames and a look at the chunk still filling.

A causal transformer. The bundle holds a list of weight sets, `members`, which run as one batched network whose outputs are their
mean. Attention keeps a key/value cache, so a call costs only its new frames however long the conversation has run. On a GPU the work of a call is recorded once as a
CUDA graph and replayed (`GraphTurnNetwork`).

Inputs of one call of n 20 ms frames:
  mel     (2, n, 80)  mel codes of the two sides (the other side's audio is zeroed: only its voice activity is read)
  vad     (n, 2)      voice activity of each side, 0..1
  struct  (n, 10)     voice-activity timing features
  nem     (n, 1026)   features of the recognizer's last closed chunk
  frames  (groups, index)        groups (U, 7, 256): the recognizer frames of a closed chunk; index (n,): the group each frame reads, -1 none
  probes  (groups, step, index)  groups (V, 4, 256): the last frames of a look at the filling chunk; step (V,): 0, 1, 2 for 160 / 320 /
                                 480 ms into it; index (n,): the probe each frame reads, -1 none
Recognizer codes are int8 divided by 32, as float.
"""
import math
import warnings

import torch
import torch.nn.functional as F

from vesper_graph_encoder import GPU_LOCK

WIN = 1500                              # frames of context (30 s)
CACHE_SLACK = 256                       # spare cache rows, so the window slides without copying on every call
PRICES = (0.2, 1.0)                     # the two prices of waiting the model is asked about: patient, quick
RESUME_S = (0.2, 0.5, 1.0, 2.0, 3.0)    # horizons of the chance that the user goes on
INT8_MAX = 127


class TurnNetwork:
    width, heads, layers = 384, 6, 10

    def __init__(self, bundle, device="cpu", window=WIN, prices=PRICES):
        """bundle: the dict in vesperturn_int8.pt (meta, config, members)"""
        members = bundle["members"]
        self.config = bundle["config"]
        self.device, self.window, self.members = device, window, len(members)
        self.head_width = self.width // self.heads

        # int8 layers: weights are dequantized once, activations are rounded to their int8 grid on every call
        self.weight, self.bias, self.scale = {}, {}, {}
        for name in members[0]["int8"]:
            layers = [member["int8"][name] for member in members]
            weights = [layer["w"].float() * layer["w_scale"].float().reshape(-1, *([1] * (layer["w"].dim() - 1))) for layer in layers]
            self.weight[name] = torch.stack(weights).to(device)
            self.bias[name] = torch.stack([layer["bias"].float() for layer in layers]).to(device)
            self.scale[name] = torch.tensor([float(layer["a_scale"]) for layer in layers], dtype=torch.float32).reshape(-1, 1, 1).to(device)
        for name in ("mel_c.0.c", "mel_c.2.c"):          # the convolutions run grouped: members side by side on the channel axis
            self.weight[name] = self.weight[name].reshape(self.members * self.weight[name].shape[1], *self.weight[name].shape[2:])
            self.bias[name] = self.bias[name].reshape(-1)

        self.float_weight = {name: torch.stack([m["float"][name].float() for m in members]).to(device) for name in members[0]["float"]}
        self.mel_mean = torch.stack([m["mel_mu"].float() for m in members]).to(device)
        self.mel_std = torch.stack([m["mel_sd"].float() for m in members]).to(device)
        self.rope_frequency = (1.0 / (10000 ** (torch.arange(0, self.head_width, 2).float() / self.head_width))).to(device)
        codes = [[(code >> bit) & 1 for bit in range(8)] for code in range(256)]
        self.future_bits = torch.tensor(codes, dtype=torch.float32).to(device)      # class -> (user, other side) x four time bins
        self.set_prices(prices)

    def set_prices(self, prices):
        if not all(0.05 <= price <= 4.0 for price in prices):
            raise ValueError("prices must lie in [0.05, 4]")
        self.prices = tuple(float(price) for price in prices)

    # ------------------------------------------------------------------------------------------------------------------------- state
    def new_state(self):
        """one conversation: convolution cache, attention cache, cached frames, frames seen"""
        return {"conv": [torch.zeros(2, self.members * 80, 2, device=self.device), torch.zeros(2, self.members * self.width, 2, device=self.device)],
                "cache": [None] * self.layers, "length": 0, "position": 0}

    def _append(self, state, layer, keys, values):
        """write this call's keys and values after the cached ones, in place"""
        frames, length = keys.shape[2], state["length"]
        cache = state["cache"][layer]
        if cache is None or length + frames > cache[0].shape[2]:
            capacity = max(self.window + CACHE_SLACK, length + frames)
            grown = [torch.empty(self.members, self.heads, capacity, self.head_width, device=self.device) for _ in range(2)]
            if cache is not None:
                grown[0][:, :, :length] = cache[0][:, :, :length]
                grown[1][:, :, :length] = cache[1][:, :, :length]
            cache = state["cache"][layer] = grown
        cache[0][:, :, length:length + frames] = keys
        cache[1][:, :, length:length + frames] = values
        return cache

    def _drop_old(self, state):
        """move the last `window` frames to the front of the cache, inside the same buffers"""
        start = state["length"] - self.window
        for keys_values in state["cache"]:
            for buffer in keys_values:
                buffer[:, :, :self.window] = buffer[:, :, start:state["length"]].clone()
        state["length"] = self.window

    # ------------------------------------------------------------------------------------------------------------------------ layers
    def _linear(self, x, name):                              # int8 layer, x (members, n, in) -> (members, n, out)
        scale = self.scale[name]
        x = torch.clamp(torch.round(x / scale), -INT8_MAX, INT8_MAX) * scale
        return torch.baddbmm(self.bias[name][:, None, :], x, self.weight[name].transpose(1, 2))

    def _float_linear(self, x, name):                        # the small heads are kept in float32
        return torch.baddbmm(self.float_weight[name + ".bias"][:, None, :], x, self.float_weight[name + ".weight"].transpose(1, 2))

    def _two_layer(self, x, name):                           # linear, GELU, linear (int8)
        return self._linear(F.gelu(self._linear(x, name + ".0")), name + ".2")

    def _norm(self, x, name):                                # per-member layer norm, x (members, n, width)
        return F.layer_norm(x, (x.shape[-1],)) * self.float_weight[name + ".weight"][:, None, :] + self.float_weight[name + ".bias"][:, None, :]

    def _conv(self, x, name):                                # x (2, members*channels, time) -> one frame shorter
        scale = self.scale[name].reshape(self.members, 1).repeat_interleave(x.shape[1] // self.members, 0).reshape(1, -1, 1)
        x = torch.clamp(torch.round(x / scale), -INT8_MAX, INT8_MAX) * scale
        return F.conv1d(x, self.weight[name], self.bias[name], groups=self.members)

    @staticmethod
    def _rotate(x, cos, sin):
        """rotary position encoding"""
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)

    # ----------------------------------------------------------------------------------------------------------------------- forward
    def _frame_input(self, state, mel, vad, struct, nem, in_place=False, two_sided=False):
        """(members, n, width) before the transformer blocks. in_place keeps the convolution cache in its own buffer (a recorded graph
        holds that address)"""
        members, frames, width = self.members, mel.shape[1], self.width
        x = ((mel[None] / 10.0 - 16.0) - self.mel_mean[:, None, None, :]) / self.mel_std[:, None, None, :]
        if not two_sided:
            x[:, 1] = 0.0                                                # live: the other side's audio is never read
        x = x.permute(1, 0, 3, 2).reshape(2, members * 80, frames)
        for i, name in enumerate(("mel_c.0.c", "mel_c.2.c")):
            joined = torch.cat([state["conv"][i], x], 2)
            if in_place:
                state["conv"][i].copy_(joined[:, :, -2:])
            else:
                state["conv"][i] = joined[:, :, -2:].contiguous()
            x = F.gelu(self._conv(joined, name))
        x = x.reshape(2, members, width, frames).permute(1, 0, 3, 2)
        hidden = self._linear(torch.cat([x[:, 0], x[:, 1]], -1), "enc.mel")
        activity = torch.cat([vad, struct], -1)[None].expand(members, -1, -1)
        hidden = hidden + self._linear(F.gelu(self._linear(activity, "enc.vad.0")), "enc.vad.2")
        if not two_sided:
            nem = torch.cat([nem[:, :513], torch.zeros_like(nem[:, 513:])], -1)      # the user's half only
        normed = F.layer_norm(nem, (nem.shape[-1],))[None] * self.float_weight["enc.nem.0.weight"][:, None, :] + self.float_weight["enc.nem.0.bias"][:, None, :]
        return hidden + self._linear(F.gelu(self._linear(normed, "enc.nem.1")), "enc.nem.3")

    def _add_probe(self, hidden, probes, name):
        """add one side's look at its unfinished chunk to each frame that has one (name: its layers, \"pr\" or \"pr2\")"""
        groups, step, index = probes
        members, count = self.members, groups.shape[0]
        z = F.gelu(self._linear(groups.reshape(1, count * 4, 256).expand(members, -1, -1), name + ".each.0")).reshape(members, count, -1)
        z = torch.cat([z, F.one_hot(step, 3).to(z.dtype)[None].expand(members, -1, -1)], -1)
        z = self._linear(z, name + ".out")
        return hidden + z[:, index.clamp(min=0)] * (index >= 0)[None, :, None]

    def _add_recognizer(self, hidden, frames, probes):
        """add what the chunk frames and the probe say to each input frame; a frame that reads none gets nothing"""
        members = self.members
        if probes is not None:
            hidden = self._add_probe(hidden, probes, "pr")
        if frames is not None:
            groups, index = frames
            count = groups.shape[0]
            z = F.gelu(self._linear(groups.reshape(1, count * 7, 256).expand(members, -1, -1), "fr.each.0")).reshape(members, count, -1)
            z = self._linear(z, "fr.out")
            hidden = hidden + z[:, index.clamp(min=0)] * (index >= 0)[None, :, None]
        return hidden

    def _block(self, hidden, layer, cos, sin):
        """the two halves of a transformer block around its attention: queries, keys, values before; output and feed-forward after"""
        name = f"blocks.{layer}"
        members, frames = hidden.shape[0], hidden.shape[1]
        projected = self._linear(self._norm(hidden, name + ".n1"), name + ".qkv")
        queries, keys, values = projected.view(members, frames, 3, self.heads, self.head_width).permute(2, 0, 3, 1, 4)

        def finish(attended):
            out = hidden + self._linear(attended.transpose(1, 2).reshape(members, frames, self.width), name + ".o")
            return out + self._linear(F.gelu(self._linear(self._norm(out, name + ".n2"), name + ".ff.0")), name + ".ff.2")

        return self._rotate(queries, cos, sin), self._rotate(keys, cos, sin), values, finish

    @torch.no_grad()
    def step(self, mel, vad, struct, nem, state, frames=None, probes=None, two_sided=False, other_probes=None):
        """the next n frames of one conversation (inputs: module docstring) -> dict of outputs, each (n, ...)

        two_sided: also read the other side's mel and recognizer features, and `other_probes`. Only turnbench_run.py uses it"""
        count = mel.shape[1]
        hidden = self._add_recognizer(self._frame_input(state, mel, vad, struct, nem, two_sided=two_sided), frames, probes)
        if two_sided and other_probes is not None:
            hidden = self._add_probe(hidden, other_probes, "pr2")
        position = state["position"]
        angle = torch.arange(position, position + count, dtype=torch.float32, device=self.device)[:, None] * self.rope_frequency[None]
        cos, sin = angle.cos(), angle.sin()
        for layer in range(self.layers):
            queries, keys, values, finish = self._block(hidden, layer, cos, sin)
            cache = self._append(state, layer, keys, values)
            length = state["length"]
            start = max(0, length - self.window)
            keys, values = cache[0][:, :, start:length + count], cache[1][:, :, start:length + count]
            current = length - start
            i = torch.arange(count, device=self.device)[:, None]
            j = torch.arange(keys.shape[2], device=self.device)[None]
            mask = (j <= current + i) & (j > current + i - self.window)        # causal, and no further back than the window
            hidden = finish(F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask))
        state["position"] = position + count
        state["length"] += count
        if state["length"] > self.window + CACHE_SLACK:
            self._drop_old(state)
        return self._outputs(self._norm(hidden, "nf"), struct[None, :, :5].expand(self.members, -1, -1))

    def _outputs(self, hidden, user_struct):
        members, frames = hidden.shape[0], hidden.shape[1]
        head = self._two_layer(hidden, "head")                                    # logits: end of turn, interruption
        done = self._linear(hidden, "why.0")
        explain = self._linear(hidden, "expl.0")
        aux = self._linear(hidden, "aux.0")
        when = self._linear(hidden, "when.0")
        now = self._linear(hidden, "now.0")
        why = explain.softmax(-1)
        level = self.config["level"]                                              # how many of the optional heads this model has
        absent = lambda size: hidden.new_zeros(members, frames, size)
        classes = self._float_linear(hidden, "vaphead").softmax(-1) if level >= 1 else None
        future = classes @ self.future_bits if level >= 1 else absent(8)
        stretch = self._float_linear(hidden, "mvh").softmax(-1) if level >= 2 else absent(4)
        words_left = self._float_linear(hidden, "lefth").softmax(-1) if level >= 2 else absent(5)
        sound = self._float_linear(hidden, "sndh").softmax(-1) if level >= 2 else absent(3)
        following = self._float_linear(hidden, "nxth").softmax(-1) if level >= 2 else absent(9)
        next_words = self._float_linear(hidden, "nwh").view(members, frames, 3, 8).softmax(-1).flatten(-2) if level >= 2 else absent(24)

        # a last layer reads every other output and corrects the two turn logits
        mixed = torch.cat([head, done, explain, aux, when, now, future, stretch, words_left, sound, following, next_words, user_struct], -1)
        mixed = F.layer_norm(mixed, (mixed.shape[-1],)) * self.float_weight["mix.0.weight"][:, None, :] + self.float_weight["mix.0.bias"][:, None, :]
        mixed = self._float_linear(F.gelu(self._float_linear(mixed, "mix.1")), "mix.3")

        resume = aux[..., :len(RESUME_S)]
        if self.config["hazard"]:                                                 # per-interval chances -> chance by each horizon
            resume = 1 - torch.cumprod(1 - torch.sigmoid(resume), -1)
        else:
            resume = torch.sigmoid(resume)
        go = []
        for price in self.prices:
            price_input = torch.full_like(hidden[..., :1], math.log(price / 0.5))
            go.append(torch.sigmoid(self._two_layer(torch.cat([hidden, price_input, why], -1), "go")))

        why = why.mean(0)                                                         # finished, added more, mid-thought, trailed off
        first_act = self.config["n_resume"] + self.config["n_remaining"]
        out = dict(event=torch.sigmoid(head).mean(0), mix=torch.sigmoid(head + mixed).mean(0), done=torch.sigmoid(done).mean(0), why=why,
                   resume=resume.mean(0), go=torch.cat(go, -1).mean(0), when=torch.sigmoid(when).mean(0), now=torch.sigmoid(now).mean(0),
                   acts=aux[..., first_act:first_act + 4].softmax(-1).mean(0),
                   finished=why[..., 0:1] + why[..., 1:2], over=why[..., 0:1] + why[..., 3:4])
        if level >= 1:
            out["future"] = future.mean(0)                                        # (n, 8): user bins 0-0.2-0.6-1.2-2.0 s, then the other side's
        if level >= 2:
            out.update(stretch=stretch.mean(0), words_left=words_left.mean(0), sound=sound.mean(0), next=following.mean(0),
                       next_words=next_words.mean(0).view(frames, 3, 8))
        if "floorh.weight" in self.float_weight:
            # share of floor-holding speech in five bins up to 2.4 s (user, then the other side), then two single chances
            out.update(floor=torch.sigmoid(self._float_linear(hidden, "floorh")).mean(0).view(frames, 2, 5),
                       complete=torch.sigmoid(self._float_linear(hidden, "comph")).mean(0),
                       cut_off=torch.sigmoid(self._float_linear(hidden, "cuth")).mean(0))
        return out


class GraphTurnNetwork(TurnNetwork):
    """`TurnNetwork` on a GPU with the work of a call recorded once as a CUDA graph and replayed.

    A step is hundreds of tiny kernels, and launching them one by one from Python is where the time goes. The graph does the same arithmetic:
    attention reads the whole fixed-size cache through a mask instead of a slice of it (a masked key gets weight 0, and the cache starts
    zeroed so nothing stale can reach the result), and the write position and context length are device scalars read at replay. What the chunk
    frames and probes add varies in shape, so it is computed outside and handed in.

    Graphs belong to one conversation (they hold its cache addresses) and one call size; a size is recorded the second time it is seen.
    All graph work runs under `GPU_LOCK`, so streams and threads never record or replay at once. If recording fails, that size runs eagerly."""
    SIZES = range(2, 29)

    def __init__(self, *args, **kwargs):
        self._epoch = 0                             # bumped when the prices change: older graphs are stale
        super().__init__(*args, **kwargs)
        self.capacity = self.window + CACHE_SLACK
        self._warm = set()                          # call sizes whose kernels have run once outside a recording
        self._pool = self._anchor = None            # memory shared by all graphs, see _graph_pool
        self._warned = False

    def set_prices(self, prices):
        super().set_prices(prices)
        self._epoch += 1

    def new_state(self):
        state = super().new_state()
        shape = (self.members, self.heads, self.capacity, self.head_width)
        state["cache"] = [[torch.zeros(shape, device=self.device) for _ in range(2)] for _ in range(self.layers)]
        state.update(graphs={}, seen={}, epoch=self._epoch, failed=set())
        return state

    def _graph_body(self, state, count, mel, vad, struct, nem, recognizer, position, length):
        hidden = self._frame_input(state, mel, vad, struct, nem, in_place=True) + recognizer
        offset = torch.arange(count, device=self.device)
        angle = (position + offset.float())[:, None] * self.rope_frequency[None]
        cos, sin = angle.cos(), angle.sin()
        rows = length + offset
        j = torch.arange(state["cache"][0][0].shape[2], device=self.device)[None]       # an oversized call may have grown the cache
        mask = (j <= rows[:, None]) & (j > rows[:, None] - self.window)
        for layer in range(self.layers):
            queries, keys, values, finish = self._block(hidden, layer, cos, sin)
            cache = state["cache"][layer]
            cache[0].index_copy_(2, rows, keys.contiguous())
            cache[1].index_copy_(2, rows, values.contiguous())
            hidden = finish(F.scaled_dot_product_attention(queries, cache[0], cache[1], attn_mask=mask))
        return self._outputs(self._norm(hidden, "nf"), struct[None, :, :5].expand(self.members, -1, -1))

    def _graph_pool(self):
        """one memory pool for all graphs: they never run at the same time and their outputs are copied out, so sharing is safe and keeps
        VRAM flat. PyTorch frees a pool with its last graph and then rejects the handle, so a tiny graph held by the model keeps it alive"""
        if self._anchor is None:
            anchor = torch.cuda.CUDAGraph()
            with torch.cuda.graph(anchor, capture_error_mode="thread_local"):
                torch.zeros(1, device=self.device)
            self._anchor, self._pool = anchor, anchor.pool()
        return self._pool

    def _record(self, state, count, inputs):
        if count not in self._warm:                 # kernel setup must not happen inside a recording: run this size on a throw-away state
            scratch = self.new_state()
            zeros = [torch.zeros_like(t) for t in inputs]
            for _ in range(3):
                self._graph_body(scratch, count, *zeros, torch.zeros((), device=self.device), torch.zeros((), dtype=torch.long, device=self.device))
            torch.cuda.synchronize()
            self._warm.add(count)
        buffers = [torch.zeros_like(t) for t in inputs]
        position = torch.zeros((), device=self.device)
        length = torch.zeros((), dtype=torch.long, device=self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool(), capture_error_mode="thread_local"):
            outputs = self._graph_body(state, count, *buffers, position, length)
        return dict(graph=graph, inputs=buffers, position=position, length=length, outputs=outputs)

    def _clear_gpu_error(self):
        """a failed recording leaves its error for the next GPU call: spend it on a throw-away one"""
        for _ in range(4):
            try:
                (torch.ones(1, device=self.device) * 2).sum().item()
                torch.cuda.synchronize()
                return
            except RuntimeError:
                pass

    @torch.no_grad()
    def step(self, mel, vad, struct, nem, state, frames=None, probes=None):
        with GPU_LOCK:
            return self._step_locked(mel, vad, struct, nem, state, frames, probes)

    def _step_locked(self, mel, vad, struct, nem, state, frames, probes):
        count = mel.shape[1]
        if state["length"] + count > self.capacity:          # make room first: recorded graphs hold the cache buffers' addresses
            self._drop_old(state)
        record = state["graphs"].get(count)
        usable = count in self.SIZES and state["epoch"] == self._epoch and count not in state["failed"]
        if usable and record is None:
            state["seen"][count] = state["seen"].get(count, 0) + 1
            usable = state["seen"][count] >= 2
        if not usable:
            return self._eager_step(mel, vad, struct, nem, state, frames, probes)

        recognizer = self._add_recognizer(torch.zeros(self.members, count, self.width, device=self.device), frames, probes)
        inputs = (mel, vad, struct, nem, recognizer)
        if record is None:
            try:
                record = state["graphs"][count] = self._record(state, count, inputs)
            except Exception as error:
                state["failed"].add(count)
                if not self._warned:
                    self._warned = True
                    warnings.warn(f"a CUDA graph could not be recorded ({type(error).__name__}: {error}); running without it",
                                  RuntimeWarning, stacklevel=3)
                self._clear_gpu_error()
                return self._eager_step(mel, vad, struct, nem, state, frames, probes)

        for buffer, value in zip(record["inputs"], inputs):
            buffer.copy_(value)
        record["position"].fill_(float(state["position"]))
        record["length"].fill_(state["length"])
        record["graph"].replay()
        out = {name: value.clone() for name, value in record["outputs"].items()}      # copied out: the next replay reuses the memory
        state["position"] += count
        state["length"] += count
        return out

    def _eager_step(self, mel, vad, struct, nem, state, frames, probes):
        """the ordinary step on a state whose buffers recorded graphs also read"""
        conv = list(state["conv"])
        addresses = [cache[0].data_ptr() for cache in state["cache"]]
        out = TurnNetwork.step(self, mel, vad, struct, nem, state, frames, probes)
        for i in range(2):                                   # the ordinary step replaces the convolution cache: copy it back
            conv[i].copy_(state["conv"][i])
        state["conv"] = conv
        if addresses != [cache[0].data_ptr() for cache in state["cache"]]:          # an oversized call grew the cache: graphs point at freed memory
            state["graphs"].clear()
            state["seen"].clear()
            for cache in state["cache"]:
                for buffer in cache:
                    buffer[:, :, state["length"]:].zero_()   # masked keys must be finite: 0 x NaN is NaN
        return out
