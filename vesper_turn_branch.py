"""VesperTurn with the decision branch: a copy of the last transformer blocks with small heads of its own, one question each.

The trunk is the released turn head, unchanged. After block `k-1` its hidden state also runs through `10-k` further blocks per member (with their own
key/value caches), a layer norm and these heads:

  event     what happens next:  br_eot = P(the floor passes), br_int = P(this is an interruption)
  why       what kind of pause: finished / finished, then added more / mid-thought / trailed off (4 probabilities)
  resume    P(the user speaks again within 0.2, 0.5, 1, 2, 3 s if nobody else takes the floor)
  go        P(answer now | price of waiting): one value per price asked for (a price is "cut-ins one second of waiting is worth")
  done      P(the turn is really over), read directly (one value)
  when, now P(the considerate moment to answer has come), P(the user is still talking)

All four members run as one batched network, as the trunk does. Every output is the mean over members.
"""
import math
import threading

import torch
import torch.nn.functional as F

from vesper_turn_batched import BatchedTurn, _rope

WIN = 1500                              # frames of context (30 s), as the heads were trained and scored
RESUME_S = (0.2, 0.5, 1.0, 2.0, 3.0)
WHY = ("finished", "added_more", "mid_thought", "trailed_off")
PRICES = (0.2, 1.0)                     # patient, quick
SIGNALS = ("br_eot", "eot_why", "x_finished", "x_done", "risk_new", "risk_new1", "go_patient", "go_quick", "when", "now", "risk")


class BranchTurn(BatchedTurn):
    def __init__(self, members, branch, dev="cpu", win=WIN, prices=PRICES):
        """members: the VesperTurn bundle's; branch: the decision-branch dict stored in vesperturn_branch_int8.pt"""
        super().__init__(members, dev, win)
        self.k = int(branch["k"])
        bm = branch["members"]
        assert len(bm) == self.M
        for key in bm[0]["int8"]:
            ws, bs, a = [], [], []
            for m in bm:
                d = m["int8"][key]; w = d["w"].float()
                ws.append(w * d["w_scale"].float().reshape(-1, *([1] * (w.dim() - 1)))); bs.append(d["bias"].float()); a.append(float(d["a_scale"]))
            self.w["br." + key] = torch.stack(ws).to(dev); self.b["br." + key] = torch.stack(bs).to(dev)
            self.a["br." + key] = torch.tensor(a, dtype=torch.float32).reshape(self.M, 1, 1).to(dev)
        for key in bm[0]["float"]:
            self.f["br." + key] = torch.stack([m["float"][key].float() for m in bm]).to(dev)
        self.set_prices(prices)

    def set_prices(self, prices):
        if not all(0.05 <= p <= 4.0 for p in prices):
            raise ValueError("prices must lie in [0.05, 4]")
        self.prices = tuple(float(p) for p in prices)

    def new_state(self):
        st = super().new_state()
        st["kv"] = [None] * (self.L + self.L - self.k)
        return st

    def _block(self, h, p, l, st, cos, sin, n):
        M, d = self.M, self.d
        q, k, v = self._lin(self._ln(h, p + ".n1"), p + ".qkv").view(M, n, 3, self.H, self.hd).permute(2, 0, 3, 1, 4)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        kb = self._append(st, l, k, v)
        lo = max(0, st["len"] - self.win)
        k, v = kb[0][:, :, lo:st["len"] + n], kb[1][:, :, lo:st["len"] + n]
        tc = st["len"] - lo
        i = torch.arange(n, device=self.dev)[:, None]; j = torch.arange(k.shape[2], device=self.dev)[None]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=(j <= tc + i) & (j > tc + i - self.win))
        h = h + self._lin(a.transpose(1, 2).reshape(M, n, d), p + ".o")
        return h + self._lin(F.gelu(self._lin(self._ln(h, p + ".n2"), p + ".ff.0")), p + ".ff.2")

    def _head(self, x, name):                               # linear, GELU, linear
        return self._lin(F.gelu(self._lin(x, name + ".0")), name + ".2")

    @torch.no_grad()
    def step(self, mel, vad, stf, nem, st):
        """inputs as BatchedTurn.step. Returns (trunk, branch): trunk = per-member logits (ev, aux, wtc, dec);
        branch = dict of member means: event (n,2), why (n,4), resume (n,5), go (n,len(prices)), done (n,1), finished (n,1), over (n,1)"""
        M, n, d = self.M, mel.shape[1], self.d
        x = ((mel[None] / 10.0 - 16.0) - self.mu[:, None, None, :]) / self.sd[:, None, None, :]
        x[:, 1] = 0.0
        x = x.permute(1, 0, 3, 2).reshape(2, M * 80, n)
        for j, k in ((0, "mel_c.0.c"), (1, "mel_c.2.c")):
            xx = torch.cat([st["cs"][j], x], 2); st["cs"][j] = xx[:, :, -2:]
            x = F.gelu(self._conv(xx, k))
        x = x.reshape(2, M, d, n).permute(1, 0, 3, 2)
        e = self._lin(torch.cat([x[:, 0], x[:, 1]], -1), "enc.mel")
        vs = torch.cat([vad, stf], -1)[None].expand(M, -1, -1)
        e = e + self._lin(F.gelu(self._lin(vs, "enc.vad.0")), "enc.vad.2")
        nn_ = F.layer_norm(nem, (nem.shape[-1],))[None] * self.f["enc.nem.0.weight"][:, None, :] + self.f["enc.nem.0.bias"][:, None, :]
        e = e + self._lin(F.gelu(self._lin(nn_, "enc.nem.1")), "enc.nem.3")
        pos = st["pos"]
        ang = torch.arange(pos, pos + n, dtype=torch.float32, device=self.dev)[:, None] * self.inv[None]
        cos, sin = ang.cos(), ang.sin(); h = e
        for l in range(self.L):
            if l == self.k:
                fork = h
            h = self._block(h, f"blocks.{l}", l, st, cos, sin, n)
        g = fork
        for j in range(self.L - self.k):
            g = self._block(g, f"br.blocks.{j}", self.L + j, st, cos, sin, n)
        st["pos"] = pos + n; st["len"] += n
        if st["len"] > self.win + 256:
            drop = st["len"] - self.win
            for b in st["kv"]:
                b[0][:, :, :self.win] = b[0][:, :, drop:st["len"]].clone(); b[1][:, :, :self.win] = b[1][:, :, drop:st["len"]].clone()
            st["len"] = self.win
        hn = self._ln(h, "nf")
        ev = self._lin(hn, "out.ev") + F.pad(self.rule * stf[None][:, :, [4, 9]], (2, 0))
        trunk = (ev, self._lin(hn, "out.aux"), self._lin(hn, "out.wtc"), self._lin(hn, "out.dec"))
        b = self._branch_heads(self._ln(g, "br.nf"))
        b["risk"] = 1 - torch.sigmoid(trunk[2][..., 11:12]).mean(0)          # the trunk's chance the user speaks again within 3 s
        return trunk, b

    def _branch_heads(self, g):
        why = self._lin(g, "br.expl.0").softmax(-1)
        z = self._lin(g, "br.aux.0")[..., :len(RESUME_S)]
        resume = 1 - torch.cumprod(1 - torch.sigmoid(z), -1)
        go = []
        for p in self.prices:
            price = torch.full_like(g[..., :1], math.log(p / 0.5))
            go.append(torch.sigmoid(self._head(torch.cat([g, price, why], -1), "br.go")))
        w = why.mean(0)
        return dict(event=torch.sigmoid(self._head(g, "br.head")).mean(0), when=torch.sigmoid(self._lin(g, "br.when.0")).mean(0), now=torch.sigmoid(self._lin(g, "br.now.0")).mean(0), why=w, resume=resume.mean(0), go=torch.cat(go, -1).mean(0),
                    done=torch.sigmoid(self._lin(g, "br.why.0")).mean(0), finished=w[..., 0:1] + w[..., 1:2], over=w[..., 0:1] + w[..., 3:4])

    @staticmethod
    def signals(b):
        """the numbers the send policy reads, (n, len(SIGNALS)), in the order of SIGNALS"""
        return torch.cat([b["event"][:, :1], b["done"], b["finished"], b["over"], b["resume"][:, 4:5], b["resume"][:, 2:3], b["go"][:, :2], b["when"], b["now"], b["risk"]], -1)


class GraphBranchTurn(BranchTurn):
    """BranchTurn on a GPU with the per-call work recorded once as a CUDA graph and replayed.

    A step is about 1,600 tiny kernels; launching them one by one from Python is what costs the time on a GPU, not the arithmetic. The graph does the same
    arithmetic: attention reads the whole fixed-size cache with a mask instead of a slice of it (a masked-out key gets weight 0, and the cache is zero-filled
    so no stale value can reach the result), and the write position, rotary position and context length are device scalars the graph reads at replay.
    One graph per stream and per call size; a size is recorded the second time it is seen in a stream, anything else runs the plain step."""
    SIZES = range(2, 29)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cap = self.win + 256
        self._warm = False
        self._lock = threading.Lock()

    def set_prices(self, prices):
        super().set_prices(prices)
        self._warm = getattr(self, "_warm", False)
        self._epoch = getattr(self, "_epoch", 0) + 1                    # graphs recorded under other prices are stale

    def new_state(self):
        st = super().new_state()
        st["kv"] = [[torch.zeros(self.M, self.H, self.cap, self.hd, device=self.dev) for _ in range(2)] for _ in st["kv"]]
        st["g"], st["seen"], st["epoch"], st["bad"] = {}, {}, self._epoch, set()
        return st

    def _shift(self, st):
        drop = st["len"] - self.win
        for b in st["kv"]:
            b[0][:, :, :self.win] = b[0][:, :, drop:st["len"]].clone(); b[1][:, :, :self.win] = b[1][:, :, drop:st["len"]].clone()
        st["len"] = self.win

    def _gstep(self, st, n, mel, vad, stf, nem, posT, lenT):
        M, d = self.M, self.d
        x = ((mel[None] / 10.0 - 16.0) - self.mu[:, None, None, :]) / self.sd[:, None, None, :]
        x[:, 1] = 0.0
        x = x.permute(1, 0, 3, 2).reshape(2, M * 80, n)
        for j, k in ((0, "mel_c.0.c"), (1, "mel_c.2.c")):
            xx = torch.cat([st["cs"][j], x], 2); st["cs"][j].copy_(xx[:, :, -2:])
            x = F.gelu(self._conv(xx, k))
        x = x.reshape(2, M, d, n).permute(1, 0, 3, 2)
        e = self._lin(torch.cat([x[:, 0], x[:, 1]], -1), "enc.mel")
        vs = torch.cat([vad, stf], -1)[None].expand(M, -1, -1)
        e = e + self._lin(F.gelu(self._lin(vs, "enc.vad.0")), "enc.vad.2")
        nn_ = F.layer_norm(nem, (nem.shape[-1],))[None] * self.f["enc.nem.0.weight"][:, None, :] + self.f["enc.nem.0.bias"][:, None, :]
        e = e + self._lin(F.gelu(self._lin(nn_, "enc.nem.1")), "enc.nem.3")
        ar = torch.arange(n, device=self.dev)
        ang = (posT + ar.float())[:, None] * self.inv[None]
        cos, sin = ang.cos(), ang.sin()
        idx = lenT + ar
        jj = torch.arange(self.cap, device=self.dev)[None]
        mask = (jj <= (lenT + ar)[:, None]) & (jj > (lenT + ar)[:, None] - self.win)

        def block(h, p, l):
            q, k, v = self._lin(self._ln(h, p + ".n1"), p + ".qkv").view(M, n, 3, self.H, self.hd).permute(2, 0, 3, 1, 4)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            kb = st["kv"][l]
            kb[0].index_copy_(2, idx, k.contiguous()); kb[1].index_copy_(2, idx, v.contiguous())
            a = F.scaled_dot_product_attention(q, kb[0], kb[1], attn_mask=mask)
            h = h + self._lin(a.transpose(1, 2).reshape(M, n, d), p + ".o")
            return h + self._lin(F.gelu(self._lin(self._ln(h, p + ".n2"), p + ".ff.0")), p + ".ff.2")

        h = e
        for l in range(self.L):
            if l == self.k:
                fork = h
            h = block(h, f"blocks.{l}", l)
        g = fork
        for j in range(self.L - self.k):
            g = block(g, f"br.blocks.{j}", self.L + j)
        hn = self._ln(h, "nf")
        ev = self._lin(hn, "out.ev") + F.pad(self.rule * stf[None][:, :, 4:10:5], (2, 0))
        trunk = (ev, self._lin(hn, "out.aux"), self._lin(hn, "out.wtc"), self._lin(hn, "out.dec"))
        b = self._branch_heads(self._ln(g, "br.nf"))
        b["risk"] = 1 - torch.sigmoid(trunk[2][..., 11:12]).mean(0)
        return trunk, b

    def _capture(self, st, n, mel, vad, stf, nem):
        if not self._warm:                                              # one eager pass on a throw-away state: cuBLAS / kernel initialisation must not happen inside a capture
            dummy = self.new_state(); dummy["g"] = None
            z = (torch.zeros_like(mel), torch.zeros_like(vad), torch.zeros_like(stf), torch.zeros_like(nem))
            for _ in range(3):
                self._gstep(dummy, n, *z, torch.zeros((), device=self.dev), torch.zeros((), dtype=torch.long, device=self.dev))
            torch.cuda.synchronize(); self._warm = True
        ins = [torch.zeros_like(t) for t in (mel, vad, stf, nem)]
        posT = torch.zeros((), device=self.dev); lenT = torch.zeros((), dtype=torch.long, device=self.dev)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, capture_error_mode="thread_local"):
            out = self._gstep(st, n, *ins, posT, lenT)
        return dict(graph=gr, ins=ins, posT=posT, lenT=lenT, out=out)

    @torch.no_grad()
    def step(self, mel, vad, stf, nem, st):
        n = mel.shape[1]
        if st.get("g") is not None and st["len"] + n > self.cap:         # make room before the call so the cache buffers are never re-allocated (a graph holds their addresses)
            self._shift(st)
        if n not in self.SIZES or st.get("g") is None or st.get("epoch") != self._epoch:
            return self._eager(mel, vad, stf, nem, st)
        rec = st["g"].get(n)
        if rec is None:
            if n in st["bad"]:
                return self._eager(mel, vad, stf, nem, st)
            st["seen"][n] = st["seen"].get(n, 0) + 1
            if st["seen"][n] < 2:
                return self._eager(mel, vad, stf, nem, st)
            try:
                with self._lock:
                    rec = st["g"][n] = self._capture(st, n, mel, vad, stf, nem)
            except Exception:
                st["bad"].add(n)
                torch.cuda.synchronize()
                return self._eager(mel, vad, stf, nem, st)
        with self._lock:
            for dst, src in zip(rec["ins"], (mel, vad, stf, nem)):
                dst.copy_(src)
            rec["posT"].fill_(float(st["pos"])); rec["lenT"].fill_(st["len"])
            rec["graph"].replay()
            trunk, b = rec["out"]
            out = tuple(t.clone() for t in trunk), {k: v.clone() for k, v in b.items()}
        st["pos"] += n; st["len"] += n
        return out

    def _eager(self, mel, vad, stf, nem, st):
        """the plain step on this state. Its cache lives in the same fixed buffers a recorded graph reads, so the convolution cache (which the plain step
        replaces by a new tensor) is copied back into its buffer"""
        if st.get("g") is None:
            return BranchTurn.step(self, mel, vad, stf, nem, st)
        cs = list(st["cs"]); kv = [b[0].data_ptr() for b in st["kv"]]
        out = BranchTurn.step(self, mel, vad, stf, nem, st)
        if kv != [b[0].data_ptr() for b in st["kv"]]:                  # an oversized call re-allocated the cache: recorded graphs point at freed memory
            st["g"].clear(); st["seen"].clear()
            for c in st["kv"]:
                c[0][:, :, st["len"]:].zero_(); c[1][:, :, st["len"]:].zero_()      # masked keys must be finite: 0 x NaN is NaN
        for j in range(2):
            cs[j].copy_(st["cs"][j])
        st["cs"] = cs
        return out
