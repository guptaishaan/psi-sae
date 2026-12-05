"""The colour wheel in the RAW block-24 activations (no SAE): ring geometry and linear read-outs of hue.

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.color.hue_ring        -> runs/audit/colour_raw_analysis.json

Input: runs/audit/colour_raw.npz from color/raw_activations.py. Each row is one token with a colour bin:
    RGB tokens    the hue of their own patch
    depth tokens  the hue of the RGB patch at the same (x, y, t) that the model read earlier in the clip
Three analyses, all with scenes of the label-validation split held out for testing:
    ring       mean activation of each of the 12 hue bins -> PCA of the 12 means. Going round the PC1-PC2 plane,
               do the 12 hues come in colour-wheel order? (24 of the 12! possible orders are, so chance is ~5e-8)
    read-out   ridge regression from the activation to (cos hue, sin hue), every hue weighted equally.
               Reported: median angular error per hue, then the median over hues (chance = 90 degrees).
    controls   for depth tokens: a read-out fitted on shuffled hues; a read-out that only sees the depth patch's
               own disparity and (x, y) position; and whether the read-out follows the hue at THIS location or the
               hue of another patch of the same frame.
"""
import json
import os

import numpy as np
import torch

from psi_sae.autointerp import common as A
from psi_sae.color.feature_tuning import NB
from psi_sae.color.hue_features import HUES, THETA

dev = "cuda" if torch.cuda.is_available() else "cpu"


def ang_err(a, b):
    return np.abs(np.angle(np.exp(1j * (a - b))))


def wheel_order(angle):
    """True when the hue bins, sorted by their angle in the plane, run 0, 1, ..., 11 up to rotation and direction."""
    step = np.diff(np.r_[np.argsort(angle), np.argsort(angle)[0]]) % 12
    return bool((step == 1).all() or (step == 11).all())


def ridge(F, rows, hue_bin):
    """Fit (cos, sin) of the hue on F[rows], each hue bin weighted equally. Returns (W, mean of the fit rows)."""
    Ft = F[torch.from_numpy(np.flatnonzero(rows)).to(dev)]
    mu = Ft.mean(0); Fc = Ft - mu
    b = hue_bin[rows]
    y = torch.tensor(np.c_[np.cos(THETA[b]), np.sin(THETA[b])], dtype=torch.float32, device=dev)
    w = torch.tensor(1.0 / np.bincount(b, minlength=12)[b], dtype=torch.float32, device=dev)
    G = (Fc * w[:, None]).T @ Fc
    lam = 1e-2 * torch.trace(G) / G.shape[0]
    return torch.linalg.solve(G + lam * torch.eye(G.shape[0], device=dev), (Fc * w[:, None]).T @ y), mu


def predict(F, W, mu):
    p = ((F - mu) @ W).cpu().numpy()
    return np.arctan2(p[:, 1], p[:, 0])


def score(pred, hue_bin, rows):
    """(mean cos of the error, median angular error in degrees), both averaged over hue bins with >= 10 test rows."""
    e, b = ang_err(pred[rows], THETA[hue_bin[rows]]), hue_bin[rows]
    hs = [h for h in range(12) if (b == h).sum() >= 10]
    return float(np.mean([np.cos(e[b == h]).mean() for h in hs])), float(np.median([np.degrees(np.median(e[b == h])) for h in hs]))


def main():
    z = np.load(os.path.join(A.AUDIT, "colour_raw.npz"))
    col, split, scene = z["col"], z["split"], z["scene"]
    X = torch.from_numpy(z["X"]).view(torch.bfloat16).float().to(dev)
    kind, b = col // NB, col % NB                     # kind 0 = RGB token, 1 = depth token; b = colour bin
    test = split == "label_validation"; train = ~test
    assert not set(scene[train]) & set(scene[test])
    print(f"rows: {len(col)} ({(kind == 0).sum()} RGB, {(kind == 1).sum()} depth) from {len(set(scene))} scenes")
    rng = np.random.default_rng(0)
    out = dict(rows=int(len(col)), scenes=len(set(scene)))

    # ---- ring: PCA of the 12 hue-mean activations
    means = {}
    for k, name in ((0, "rgb"), (1, "depth")):
        M = torch.stack([X[torch.from_numpy((kind == k) & (b == h)).to(dev)].mean(0) for h in range(12)])
        Mc = M - M.mean(0, keepdim=True); means[name] = Mc
        U, s, _ = torch.linalg.svd(Mc, full_matrices=False)
        pc, ev = (U * s).cpu().numpy(), (s ** 2 / (s ** 2).sum()).cpu().numpy()
        ang = np.arctan2(pc[:, 1], pc[:, 0])
        print(f"[ring, {name} tokens] variance in PC1/PC2: {ev[0]:.2f}/{ev[1]:.2f}; colour-wheel order: {wheel_order(ang)} "
              f"({' > '.join(HUES[i] for i in np.argsort(ang))})")
        out["ring_" + name] = dict(pc=pc[:, :3].tolist(), ev=ev[:3].tolist(), wheel_order=wheel_order(ang),
                                   n=[int(((kind == k) & (b == h)).sum()) for h in range(12)])
    cos = (torch.nn.functional.normalize(means["rgb"], dim=1) @ torch.nn.functional.normalize(means["depth"], dim=1).T).cpu().numpy()
    out["rgb_depth_cos"] = cos.tolist()

    # ---- linear read-outs of hue
    chrom = b < 12
    r_tr, r_te, d_tr, d_te = [(kind == k) & chrom & m for k in (0, 1) for m in (train, test)]
    W, mu = ridge(X, r_tr, b)
    mu_d = X[torch.from_numpy(np.flatnonzero(d_tr)).to(dev)].mean(0)
    Wd, mud = ridge(X, d_tr, b)
    pred_d = predict(X, Wd, mud)
    shuffled = b.copy(); i = np.flatnonzero(d_tr); shuffled[i] = rng.permutation(b[i])
    Ws, mus = ridge(X, d_tr, shuffled)
    # baseline that sees only the depth patch itself: one-hot disparity bin, row, column, and disparity x row
    disp = np.nan_to_num(z["disp"], nan=0.5)
    db, yb, xb = np.clip((disp * 12).astype(int), 0, 11), np.clip(z["y"] // 4, 0, 7).astype(np.int64), np.clip(z["x"] // 4, 0, 7).astype(np.int64)
    F1 = torch.zeros(len(col), 12 + 8 + 8 + 96, device=dev); r = torch.arange(len(col), device=dev)
    for off, v in ((0, db), (12, yb), (20, xb), (28, db * 8 + yb)):
        F1[r, off + torch.from_numpy(v).to(dev)] = 1
    Wb, mub = ridge(F1, d_tr, b)
    probe = dict(rgb=score(predict(X, W, mu), b, r_te), rgb_to_depth=score(predict(X, W, mu_d), b, d_te),
                 depth=score(pred_d, b, d_te), shuffled=score(predict(X, Ws, mus), b, d_te),
                 depth_value_and_position_only=score(predict(F1, Wb, mub), b, d_te))
    names = dict(rgb="RGB tokens -> own hue", rgb_to_depth="RGB-trained read-out on depth tokens -> earlier RGB hue",
                 depth="depth tokens -> earlier RGB hue", shuffled="control: depth read-out fitted on shuffled hues",
                 depth_value_and_position_only="control: depth patch's own disparity and position only")
    print("[read-out] median hue error on held-out scenes (chance 90 deg)")
    for k, v in probe.items():
        print(f"   {names[k]:58s} {v[1]:3.0f} deg   (mean cos {v[0]:.2f})")
    out["probe"] = probe

    # ---- location control: this location's hue, or the hue of another patch of the same frame?
    other = z["other"]
    m = d_te & (other >= 0) & (other < 12)
    m &= ang_err(THETA[np.clip(b, 0, 11)], THETA[np.clip(other, 0, 11)]) >= np.pi / 3
    e_here, e_other = ang_err(pred_d[m], THETA[b[m]]), ang_err(pred_d[m], THETA[other[m]])
    out["location_control"] = dict(n=int(m.sum()), err_here=float(np.degrees(np.median(e_here))),
                                   err_other=float(np.degrees(np.median(e_other))), closer_to_here=float((e_here < e_other).mean()))
    print(f"[location] {m.sum()} depth tokens where another patch of the frame differs by >= 60 deg: error {out['location_control']['err_here']:.0f} deg "
          f"to this location's hue, {out['location_control']['err_other']:.0f} deg to the other's; closer to this one for {(e_here < e_other).mean():.0%}")
    json.dump(out, open(os.path.join(A.AUDIT, "colour_raw_analysis.json"), "w"))


if __name__ == "__main__":
    main()
