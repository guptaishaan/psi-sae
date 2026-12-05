"""The two SAE arms, sharing one input transform and one encoder form.

    x  = (h - mu) / s                               mu: mean vector, s: one scalar RMS scale
    a  = W_enc (x - b_dec) + b_enc
    z  = ReLU(a) on the selected entries, 0 elsewhere
    xh = W_dec z + b_dec ,   h_hat = mu + s * xh

arm "topk"      : per vector, the k largest scores are selected.
arm "batchtopk" : Matryoshka BatchTopK. One top-(B*k) selection over the whole B x F score matrix
                  (ties broken by flattened index); the same sparse code is cut at each prefix
                  width and decoded with the matching decoder rows; the loss is the weighted
                  mean of the prefix MSEs.  At inference a frozen scalar threshold replaces the
                  batch selection.

Master weights and Adam state are float32; matrix multiplies run in bfloat16 when amp=True;
ranking and loss accumulation are float32.  Gradient accumulation over microbatches uses ONE
global mask computed in a selection pass over the whole effective batch.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NonFinite(RuntimeError):
    pass


class SAE(nn.Module):
    def __init__(self, d, n_features, k, arm, prefixes=None, weights=None, seed=0, amp=True):
        super().__init__()
        assert arm in ("topk", "batchtopk")
        self.d, self.F, self.k, self.arm, self.amp = d, n_features, k, arm, amp
        if arm == "batchtopk":
            assert prefixes and prefixes[-1] == n_features and sorted(prefixes) == list(prefixes)
            assert abs(sum(weights) - 1) < 1e-9 and len(weights) == len(prefixes)
        self.prefixes = list(prefixes) if arm == "batchtopk" else [n_features]
        self.weights = list(weights) if arm == "batchtopk" else [1.0]
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(n_features, d, generator=g)
        w = w / w.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(w.clone())          # [F, d]: row j is the decoder direction of feature j
        self.W_enc = nn.Parameter(w.clone())          # [F, d]: encoder starts as the decoder transpose
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("s", torch.ones(()))
        self.register_buffer("threshold", torch.tensor(float("nan")))

    # ---- input transform ----
    @torch.no_grad()
    def fit_normaliser(self, h):
        h = h.to(self.W_dec.dtype)
        mu = h.mean(0)
        s = ((h - mu).pow(2).sum(1).mean() / self.d).sqrt()
        if not torch.isfinite(s) or s <= 0 or not torch.isfinite(mu).all():
            raise NonFinite("normalisation scale is nonfinite or zero")
        self.mu.copy_(mu); self.s.copy_(s)

    def normalise(self, h):
        return (h.to(self.W_dec.dtype) - self.mu) / self.s

    def denormalise(self, x):
        return self.mu + self.s * x

    # ---- pieces ----
    def _mm(self, fn):
        if self.amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return fn().to(self.W_dec.dtype)
        return fn()

    def preacts(self, x):
        return self._mm(lambda: F.linear(x - self.b_dec, self.W_enc, self.b_enc))

    def decode_rows(self, z, lo, hi):
        """Contribution of features lo..hi-1 to the reconstruction (no bias)."""
        return self._mm(lambda: z[:, lo:hi] @ self.W_dec[lo:hi])

    def topk_mask(self, a):
        idx = a.topk(self.k, dim=1).indices
        return torch.zeros_like(a, dtype=torch.bool).scatter_(1, idx, True)

    # ---- inference ----
    @torch.no_grad()
    def encode(self, h):
        a = self.preacts(self.normalise(h))
        if self.arm == "topk":
            return torch.relu(a) * self.topk_mask(a)
        if torch.isnan(self.threshold):
            raise RuntimeError("batchtopk inference threshold has not been calibrated")
        return torch.relu(a) * (a > self.threshold)

    @torch.no_grad()
    def reconstruct(self, h, prefix=None):
        z = self.encode(h)
        p = self.F if prefix is None else prefix
        return self.denormalise(self.decode_rows(z, 0, p) + self.b_dec), z


def global_topk_mask(scores, n):
    """Boolean mask of the n largest entries of `scores` [B, F]; equal scores are taken in order of
    flattened (row-major) index."""
    flat = scores.reshape(-1)
    n = min(n, flat.numel())
    v = flat.topk(n, sorted=False).values.min()
    mask = flat > v
    need = n - int(mask.sum())
    if need > 0:
        eq = (flat == v).nonzero().flatten()[:need]
        mask[eq] = True
    return mask.view_as(scores)


def losses(sae, x, mask, n_total, dead=None, k_aux=0):
    """Main loss (already divided by the EFFECTIVE batch size n_total) and optional AuxK loss for one
    microbatch x [b, d] under a fixed selection mask [b, F]."""
    a = sae.preacts(x)
    z = torch.relu(a) * mask
    denom = n_total * sae.d
    main = x.new_zeros(())
    rec = sae.b_dec.expand_as(x)
    lo = 0
    for p, w in zip(sae.prefixes, sae.weights):
        rec = rec + sae.decode_rows(z, lo, p)
        main = main + w * (rec - x).pow(2).sum() / denom
        lo = p
    aux = None
    if dead is not None and k_aux > 0 and bool(dead.any()):
        resid = (x - rec).detach()                     # full-width reconstruction residual
        sc = a.masked_fill(~dead, float("-inf"))
        kk = min(k_aux, int(dead.sum()))
        v, i = sc.topk(kk, dim=1)
        z_aux = torch.zeros_like(a).scatter(1, i, torch.relu(torch.nan_to_num(v, neginf=0.0)))
        aux = (sae.decode_rows(z_aux, 0, sae.F) - resid).pow(2).sum() / denom
    return main, aux, z


def lr_at(step, total_steps, peak, warmup, final_frac):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total_steps - warmup)
    return peak * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


class Trainer:
    def __init__(self, sae, lr, total_steps, warmup, opt_cfg, aux_cfg, final_frac=0.1, microbatch=1024):
        self.sae, self.peak, self.total, self.warmup, self.final_frac = sae, lr, total_steps, warmup, final_frac
        self.micro = microbatch
        self.clip = opt_cfg["grad_clip"]
        self.opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=tuple(opt_cfg["betas"]), eps=opt_cfg["eps"],
                                    weight_decay=opt_cfg["weight_decay"])
        self.aux = aux_cfg
        self.since_fired = torch.zeros(sae.F, device=sae.W_dec.device)   # vectors since the feature last fired
        self.step_i, self.vectors_seen, self.aux_skips, self.aux_skips_total = 0, 0, 0, 0

    def step(self, h):
        """One optimiser update on raw residuals h [B, d]. Returns a dict of diagnostics."""
        sae = self.sae
        params = list(sae.parameters())
        if not torch.isfinite(h.float()).all():
            raise NonFinite("nonfinite input")
        x = sae.normalise(h)
        B = x.shape[0]
        parts = list(x.split(self.micro))
        if sae.arm == "batchtopk":                     # selection pass: one global mask for the whole batch
            with torch.no_grad():
                scores = torch.cat([sae.preacts(p) for p in parts])
                masks = list(global_topk_mask(scores, B * sae.k).split(self.micro))
                del scores
        else:
            with torch.no_grad():
                masks = [sae.topk_mask(sae.preacts(p)) for p in parts]
        dead = self.since_fired >= self.aux["dead_after_vectors"]
        use_aux = bool(dead.any())
        self.opt.zero_grad(set_to_none=True)
        main_sum, aux_sum, aux_ok = 0.0, 0.0, True
        aux_grads = [torch.zeros_like(p) for p in params] if use_aux else None
        fired = torch.zeros(sae.F, dtype=torch.bool, device=x.device)
        l0 = 0
        for p, m in zip(parts, masks):
            main, aux, z = losses(sae, p, m, B, dead if use_aux else None, self.aux["k_aux"])
            if not torch.isfinite(main):
                raise NonFinite("nonfinite main loss")
            main.backward(retain_graph=aux is not None)
            main_sum += float(main)
            if aux is not None and aux_ok:
                if torch.isfinite(aux):                # the aux graph is differentiated separately, so a
                    g = torch.autograd.grad(aux, params, allow_unused=True)   # bad aux term never touches .grad
                    for acc, gi in zip(aux_grads, g):
                        if gi is not None:
                            acc += gi
                    aux_sum += float(aux)
                else:
                    aux_ok = False
            fired |= (z > 0).any(0)
            l0 += int((z > 0).sum())
            del main, aux, z
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise NonFinite("nonfinite main-only gradient")
        aux_used = False
        if use_aux:
            if aux_ok and all(torch.isfinite(g).all() for g in aux_grads):
                for p, g in zip(params, aux_grads):
                    p.grad += self.aux["weight"] * g
                self.aux_skips, aux_used = 0, True
            else:
                self.aux_skips += 1
                self.aux_skips_total += 1
                if self.aux_skips >= self.aux["max_consecutive_skips"]:
                    raise NonFinite(f"{self.aux_skips} consecutive auxiliary skips")
        if not all(torch.isfinite(p.grad).all() for p in params):
            raise NonFinite("nonfinite total gradient")
        with torch.no_grad():                          # remove the radial part of each decoder row's gradient
            g = sae.W_dec.grad
            g -= sae.W_dec * (sae.W_dec * g).sum(1, keepdim=True)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, self.clip))
        lr = lr_at(self.step_i, self.total, self.peak, self.warmup, self.final_frac)
        for grp in self.opt.param_groups:
            grp["lr"] = lr
        self.opt.step()
        with torch.no_grad():
            sae.W_dec /= sae.W_dec.norm(dim=1, keepdim=True)
        if not all(torch.isfinite(p).all() for p in params):
            raise NonFinite("nonfinite parameters after update")
        self.since_fired = torch.where(fired, torch.zeros_like(self.since_fired), self.since_fired + B)
        self.step_i += 1
        self.vectors_seen += B
        return dict(step=self.step_i, vectors=self.vectors_seen, loss_main=main_sum,
                    loss_aux=aux_sum if aux_used else None, aux_used=aux_used, aux_skips=self.aux_skips_total,
                    l0=l0 / B, grad_norm=gnorm, lr=lr, n_dead=int(dead.sum()),
                    n_fired=int(fired.sum()))


@torch.no_grad()
def calibrate_threshold(sae, h, target_l0, chunk=1024):
    """Scalar cutoff on preactivations whose strictly-above count gives the mean L0 closest to target_l0
    (equal errors -> the sparser choice). Returns (threshold, achieved L0)."""
    a = torch.cat([sae.preacts(sae.normalise(c)) for c in h.split(chunk)])
    N = a.shape[0]
    pos = a[a > 0]
    n = int(round(target_l0 * N))
    if pos.numel() <= n:
        thr = torch.zeros((), device=a.device)
    else:
        top = pos.topk(n + 1, sorted=True).values      # cutoff = (n+1)-th largest: at most n lie strictly above
        thr = top[-1]
    sae.threshold.copy_(thr)
    return float(thr), float((a > thr).sum()) / N


@torch.no_grad()
def evaluate(sae, h, chunk=1024):
    """MSE and explained variance in model units, and L0 (full width and per prefix)."""
    h = h.to(sae.W_dec.dtype)
    mean = h.mean(0)
    sse, l0, l0p = 0.0, 0, [0] * len(sae.prefixes)
    for c in h.split(chunk):
        hh, z = sae.reconstruct(c)
        sse += float((hh - c).pow(2).sum())
        l0 += int((z > 0).sum())
        for i, p in enumerate(sae.prefixes):
            l0p[i] += int((z[:, :p] > 0).sum())
    sst = float((h - mean).pow(2).sum())
    N = h.shape[0]
    return dict(mse=sse / (N * sae.d), explained_variance=1 - sse / sst, l0=l0 / N,
                l0_per_prefix=[v / N for v in l0p], n=N)
