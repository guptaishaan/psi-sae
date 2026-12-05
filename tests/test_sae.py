"""Unit tests of the SAE code against independent dense references (CPU, float64, tiny sizes).

    python tests/test_sae.py     -> prints one line per test, exits nonzero on failure
"""
import json
import sys

import torch

from psi_sae.sae import model as S

torch.set_default_dtype(torch.float64)
D, NF, K, B = 16, 48, 4, 24
PREF, W = [6, 12, 24, 48], [0.25] * 4
OPT = dict(betas=[0.9, 0.999], eps=1e-8, weight_decay=0.0, grad_clip=1.0)
AUX_OFF = dict(k_aux=8, dead_after_vectors=10 ** 9, weight=1 / 32, max_consecutive_skips=10)
res = {}


def make(arm, seed=0):
    m = S.SAE(D, NF, K, arm, PREF, W, seed=seed, amp=False)
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():                               # move off the symmetric init so tests are not trivial
        m.W_enc += 0.3 * torch.randn(NF, D, generator=g)
        m.b_enc += 0.1 * torch.randn(NF, generator=g)
        m.b_dec += 0.1 * torch.randn(D, generator=g)
    return m


def data(seed=1, n=B):
    return torch.randn(n, D, generator=torch.Generator().manual_seed(seed)) * 3 + 1


# 1. global mask with ties == brute-force stable ordering
sc = torch.randint(0, 6, (B, NF), generator=torch.Generator().manual_seed(3)).double()
n = B * K
order = sorted(range(sc.numel()), key=lambda i: (-float(sc.flatten()[i]), i))[:n]
ref = torch.zeros(sc.numel(), dtype=torch.bool); ref[order] = True
got = S.global_topk_mask(sc, n)
res["global_mask_ties"] = bool((got.flatten() == ref).all()) and int(got.sum()) == n


# 2. microbatched gradient == dense reference gradient
def ref_loss(m, x, arm):
    a = (x - m.b_dec) @ m.W_enc.T + m.b_enc
    if arm == "topk":
        mask = torch.zeros_like(a, dtype=torch.bool)
        for r in range(a.shape[0]):
            mask[r, a[r].topk(K).indices] = True
        z = torch.relu(a) * mask
        return ((z @ m.W_dec + m.b_dec - x) ** 2).mean(), z
    flat = a.detach().flatten()
    order = sorted(range(flat.numel()), key=lambda i: (-float(flat[i]), i))[:a.shape[0] * K]
    mask = torch.zeros(flat.numel(), dtype=torch.bool); mask[order] = True
    z = torch.relu(a) * mask.view_as(a)
    loss = 0
    for p, w in zip(PREF, W):                           # each prefix decoded from scratch
        zp = z.clone(); zp[:, p:] = 0
        loss = loss + w * ((zp @ m.W_dec + m.b_dec - x) ** 2).mean()
    return loss, z


for arm in ("topk", "batchtopk"):
    for micro in (B, 7):                                # 7 does not divide 24: partial last microbatch
        m = make(arm); h = data()
        m.fit_normaliser(h)
        x = m.normalise(h)
        loss, z = ref_loss(m, x, arm)
        gref = torch.autograd.grad(loss, list(m.parameters()))
        gref = [g.clone() for g in gref]
        gref[0] = gref[0] - m.W_dec * (m.W_dec * gref[0]).sum(1, keepdim=True)   # W_dec is parameter 0
        tot = torch.sqrt(sum((g ** 2).sum() for g in gref))
        gref = [g * min(1.0, 1.0 / (float(tot) + 1e-6)) for g in gref]   # torch clip_grad_norm_ uses max_norm/(norm+1e-6)
        tr = S.Trainer(m, 1e-3, 10, 1, OPT, AUX_OFF, microbatch=micro)
        captured = {}
        orig = tr.opt.step
        tr.opt.step = lambda: captured.update(g=[p.grad.clone() for p in m.parameters()]) or orig()
        out = tr.step(h)
        err = max(float((a - b).abs().max()) for a, b in zip(captured["g"], gref))
        ok = err < 1e-10 and abs(out["loss_main"] - float(loss)) < 1e-10 and abs(out["l0"] - float((z > 0).sum()) / B) < 1e-12
        ok = ok and float((m.W_dec.norm(dim=1) - 1).abs().max()) < 1e-12
        res[f"grad_{arm}_micro{micro}"] = ok
        if not ok:
            print("  err", err, out["loss_main"], float(loss))

# 3. AuxK: dead features get gradient; a NaN auxiliary term is skipped and leaves the main gradient intact
for arm in ("topk", "batchtopk"):
    h = data(5)
    grads = {}
    for mode in ("no_aux", "aux", "nan_aux"):
        m = make(arm, seed=2); m.fit_normaliser(h)
        aux = dict(AUX_OFF, dead_after_vectors=5) if mode != "no_aux" else AUX_OFF
        tr = S.Trainer(m, 1e-3, 10, 1, dict(OPT, grad_clip=1e9), aux, microbatch=7)
        tr.since_fired[NF // 2:] = 100                  # second half of the dictionary is "dead"
        if mode == "nan_aux":
            real = S.losses
            S.losses = lambda *a, **k: (lambda r: (r[0], r[1] * float("nan"), r[2]))(real(*a, **k))
        cap = {}
        orig = tr.opt.step
        tr.opt.step = lambda: cap.update(g=[p.grad.clone() for p in m.parameters()]) or orig()
        out = tr.step(h)
        if mode == "nan_aux":
            S.losses = real
        grads[mode] = (cap["g"], out)
    d_aux = max(float((a - b).abs().max()) for a, b in zip(grads["aux"][0], grads["no_aux"][0]))
    d_nan = max(float((a - b).abs().max()) for a, b in zip(grads["nan_aux"][0], grads["no_aux"][0]))
    res[f"auxk_{arm}"] = (grads["aux"][1]["aux_used"] and d_aux > 1e-8 and grads["aux"][1]["loss_aux"] > 0
                          and not grads["nan_aux"][1]["aux_used"] and grads["nan_aux"][1]["aux_skips"] == 1
                          and d_nan == 0.0)

# 4. ten consecutive auxiliary skips stop the run; nonfinite input stops immediately
m = make("topk"); h = data(); m.fit_normaliser(h)
tr = S.Trainer(m, 1e-3, 100, 1, OPT, dict(AUX_OFF, dead_after_vectors=5), microbatch=7)
real = S.losses
S.losses = lambda *a, **k: (lambda r: (r[0], r[1] * float("nan") if r[1] is not None else None, r[2]))(real(*a, **k))
stopped = None
for i in range(12):
    tr.since_fired[NF // 2:] = 100
    try:
        tr.step(h)
    except S.NonFinite:
        stopped = i + 1
        break
S.losses = real
res["aux_stop_after_10"] = stopped == 10
try:
    hb = h.clone(); hb[0, 0] = float("inf"); tr.step(hb); res["nonfinite_input_stops"] = False
except S.NonFinite:
    res["nonfinite_input_stops"] = True

# 5. threshold calibration: achieved L0 closest to target from the sparse side; encode/decode round trip
m = make("batchtopk"); h = data(7, 200); m.fit_normaliser(h)
thr, l0 = S.calibrate_threshold(m, h, K)
a = m.preacts(m.normalise(h))
res["threshold_l0"] = abs(l0 - K) < 1e-9 and int((a > thr).sum()) == K * 200
ev = S.evaluate(m, h)
hh, z = m.reconstruct(h)
manual = (z @ m.W_dec + m.b_dec) * m.s + m.mu
res["reconstruct_units"] = float((hh - manual).abs().max()) < 1e-10 and abs(ev["l0"] - K) < 1e-9 \
    and ev["l0_per_prefix"][-1] == ev["l0"]

# 6. lr schedule: warm-up then cosine to 10% of peak
res["lr_schedule"] = abs(S.lr_at(0, 1000, 1.0, 100, 0.1) - 0.01) < 1e-12 and abs(S.lr_at(99, 1000, 1.0, 100, 0.1) - 1) < 1e-12 \
    and abs(S.lr_at(1000, 1000, 1.0, 100, 0.1) - 0.1) < 1e-12 and abs(S.lr_at(550, 1000, 1.0, 100, 0.1) - 0.55) < 1e-12

for k, v in res.items():
    print(("PASS " if v else "FAIL ") + k)
if len(sys.argv) > 1:
    json.dump(res, open(sys.argv[1], "w"), indent=1)
sys.exit(0 if all(res.values()) else 1)
