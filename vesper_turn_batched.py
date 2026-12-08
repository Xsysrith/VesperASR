"""VesperTurn ensemble evaluated as ONE batched network instead of four separate ones.

The four members share an architecture, so their weights are stacked along a leading member axis and every layer is a single batched matmul / grouped
convolution. The arithmetic per member is unchanged (same W8A8 fake-quantisation, same attention window); what changes is that a step issues about a
quarter of the kernels, which is what limits the speed on a GPU (hundreds of tiny kernels per step) and removes the per-step thread hand-offs on the CPU.
Results match the per-member reference (`vesperasr.Member`) to float rounding. State lives in a plain object owned by the caller, so any number of
streams can share one loaded model with no locking.
"""
import torch
import torch.nn.functional as F

SLACK = 256                     # extra cache rows so the window slides without copying on every call
WIN = 281                       # default attention window in frames; the runtime passes its own


class BatchedTurn:
    d, H, L = 384, 6, 10

    def __init__(self, members, dev="cpu", win=WIN):
        """members: the `members` list of the VesperTurn bundle (dicts with 'int8', 'float', 'mel_mu', 'mel_sd')"""
        self.dev, self.win, self.M = dev, win, len(members)
        self.hd = self.d // self.H
        M = self.M
        keys = list(members[0]["int8"])
        self.w, self.b, self.a = {}, {}, {}
        for k in keys:
            ws, bs, a = [], [], []
            for m in members:
                dct = m["int8"][k]; w = dct["w"].float(); ws.append(w * dct["w_scale"].float().reshape(-1, *([1] * (w.dim() - 1)))); bs.append(dct["bias"].float()); a.append(float(dct["a_scale"]))
            self.w[k] = torch.stack(ws).to(dev); self.b[k] = torch.stack(bs).to(dev)
            self.a[k] = torch.tensor(a, dtype=torch.float32).reshape(M, 1, 1).to(dev)
        # the two convolutions run as grouped convolutions: members side by side on the channel axis
        for k in ("mel_c.0.c", "mel_c.2.c"):
            self.w[k] = self.w[k].reshape(M * self.w[k].shape[1], *self.w[k].shape[2:]); self.b[k] = self.b[k].reshape(-1)
        self.f = {k: torch.stack([m["float"][k].float() for m in members]).to(dev) for k in members[0]["float"]}
        self.mu = torch.stack([m["mel_mu"].float() for m in members]).to(dev); self.sd = torch.stack([m["mel_sd"].float() for m in members]).to(dev)
        self.inv = (1.0 / (10000 ** (torch.arange(0, self.hd, 2).float() / self.hd))).to(dev)
        self.rule = self.f["rule_w"].reshape(M, 1, -1)

    # ---- state -------------------------------------------------------------------------------------------------------------------------------
    def new_state(self):
        M, d = self.M, self.d
        return {"cs": [torch.zeros(2, M * 80, 2, device=self.dev), torch.zeros(2, M * d, 2, device=self.dev)], "kv": [None] * self.L, "len": 0, "pos": 0}

    def _append(self, st, l, k, v):
        """write this call's keys/values after the cached ones, in place (a preallocated buffer instead of re-concatenating the whole window every call)"""
        n, ln = k.shape[2], st["len"]
        kb = st["kv"][l]
        if kb is None or ln + n > kb[0].shape[2]:
            cap = max(self.win + SLACK, ln + n)
            new = [torch.empty(self.M, self.H, cap, self.hd, device=self.dev) for _ in range(2)]
            if kb is not None:
                new[0][:, :, :ln] = kb[0][:, :, :ln]; new[1][:, :, :ln] = kb[1][:, :, :ln]
            kb = st["kv"][l] = new
        kb[0][:, :, ln:ln + n] = k; kb[1][:, :, ln:ln + n] = v
        return kb

    # ---- layers ------------------------------------------------------------------------------------------------------------------------------
    def _q(self, x, k):
        return torch.clamp(torch.round(x / self.a[k]), -127, 127) * self.a[k]

    def _lin(self, x, k):                                   # x (M, n, in) -> (M, n, out)
        return torch.baddbmm(self.b[k][:, None, :], self._q(x, k), self.w[k].transpose(1, 2))

    def _ln(self, x, n):                                    # per-member affine layer norm, x (M, n, d)
        return F.layer_norm(x, (x.shape[-1],)) * self.f[n + ".weight"][:, None, :] + self.f[n + ".bias"][:, None, :]

    def _conv(self, x, k):                                  # x (2, M*C, T) -> (2, M*C', T-1), per-member weights through groups
        a = self.a[k].reshape(self.M, 1)
        a = a.repeat_interleave(x.shape[1] // self.M, 0).reshape(1, -1, 1)
        return F.conv1d(torch.clamp(torch.round(x / a), -127, 127) * a, self.w[k], self.b[k], groups=self.M)

    @torch.no_grad()
    def step(self, mel, vad, stf, nem, st):
        """mel (2,n,80) float codes, vad (n,2) 0..1, stf (n,10), nem (n,1026) -> per-member logits (M,n,4) ev, (M,n,16) aux, (M,n,24) wtc, (M,n,4) dec"""
        M, n, d = self.M, mel.shape[1], self.d
        x = ((mel[None] / 10.0 - 16.0) - self.mu[:, None, None, :]) / self.sd[:, None, None, :]        # (M, 2, n, 80)
        x[:, 1] = 0.0                                                                                  # mono-agent training: the agent's mel is zeroed after normalisation
        x = x.permute(1, 0, 3, 2).reshape(2, M * 80, n)                                                # (2, M*80, n)
        for j, k in ((0, "mel_c.0.c"), (1, "mel_c.2.c")):
            xx = torch.cat([st["cs"][j], x], 2); st["cs"][j] = xx[:, :, -2:]
            x = F.gelu(self._conv(xx, k))
        x = x.reshape(2, M, d, n).permute(1, 0, 3, 2)                                                  # (M, 2, n, d)
        e = self._lin(torch.cat([x[:, 0], x[:, 1]], -1), "enc.mel")
        vs = torch.cat([vad, stf], -1)[None].expand(M, -1, -1)
        e = e + self._lin(F.gelu(self._lin(vs, "enc.vad.0")), "enc.vad.2")
        nn_ = F.layer_norm(nem, (nem.shape[-1],))[None] * self.f["enc.nem.0.weight"][:, None, :] + self.f["enc.nem.0.bias"][:, None, :]
        e = e + self._lin(F.gelu(self._lin(nn_, "enc.nem.1")), "enc.nem.3")
        pos = st["pos"]
        ang = torch.arange(pos, pos + n, dtype=torch.float32, device=self.dev)[:, None] * self.inv[None]
        cos, sin = ang.cos(), ang.sin(); h = e
        for l in range(self.L):
            p = f"blocks.{l}"
            q, k, v = self._lin(self._ln(h, p + ".n1"), p + ".qkv").view(M, n, 3, self.H, self.hd).permute(2, 0, 3, 1, 4)    # each (M, H, n, hd)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            kb = self._append(st, l, k, v)
            lo = max(0, st["len"] - self.win)                 # attend over exactly the last `win` cached frames plus this call's
            k, v = kb[0][:, :, lo:st["len"] + n], kb[1][:, :, lo:st["len"] + n]
            tc = st["len"] - lo
            i = torch.arange(n, device=self.dev)[:, None]; j = torch.arange(k.shape[2], device=self.dev)[None]
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=(j <= tc + i) & (j > tc + i - self.win))
            h = h + self._lin(a.transpose(1, 2).reshape(M, n, d), p + ".o")
            h = h + self._lin(F.gelu(self._lin(self._ln(h, p + ".n2"), p + ".ff.0")), p + ".ff.2")
        st["pos"] = pos + n; st["len"] += n
        if st["len"] > self.win + SLACK:                      # keep the cache bounded: drop what is older than the attention window
            drop = st["len"] - self.win
            for b in st["kv"]:
                b[0][:, :, :self.win] = b[0][:, :, drop:st["len"]].clone(); b[1][:, :, :self.win] = b[1][:, :, drop:st["len"]].clone()
            st["len"] = self.win
        hn = self._ln(h, "nf")
        ev = self._lin(hn, "out.ev") + F.pad(self.rule * stf[None][:, :, [4, 9]], (2, 0))
        return ev, self._lin(hn, "out.aux"), self._lin(hn, "out.wtc"), self._lin(hn, "out.dec")


def _rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
