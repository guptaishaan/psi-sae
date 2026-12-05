"""Seed matching for the runs of one recipe.

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.sae.seedmatch --out sae --runs R_s0 R_s1 R_s2 --tag topk_per_role [--shard_list f]

For every pair of seeds: unit-normalise decoder directions, take each feature's 32 nearest positive-cosine
neighbours in both directions, and compute the maximum-weight one-to-one matching on the edges with
cosine >= threshold (exact: the sparse edge graph is split into connected components and each component is
solved by the Hungarian algorithm). Reported at 0.70 (primary), 0.60 and 0.80.
A stable reference feature (reference = first run) has a matched partner in every other seed, positive
activation correlation with each partner on the validation rows, and is active in >= 10 validation scenes.
Writes runs/pilot/<out>/seedmatch_<tag>.json and .pt (matches and the stable-feature list).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from psi_sae import config as C
from psi_sae.sae import evaluate as E
from psi_sae.data import loader as PD

dev = "cuda"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


@torch.no_grad()
def neighbour_edges(A, B, k=32, chunk=4096):
    """Union of top-k positive-cosine neighbours A->B and B->A. A, B: unit rows. -> (i, j, cos) numpy."""
    def one(X, Y):
        I, J, W = [], [], []
        for s in range(0, X.shape[0], chunk):
            c = X[s:s + chunk] @ Y.T
            w, j = c.topk(min(k, Y.shape[0]), dim=1)
            i = torch.arange(s, s + c.shape[0], device=X.device)[:, None].expand_as(j)
            m = w > 0
            I.append(i[m]); J.append(j[m]); W.append(w[m])
        return torch.cat(I), torch.cat(J), torch.cat(W)
    i1, j1, w1 = one(A, B)
    j2, i2, w2 = one(B, A)
    key = torch.cat([i1, i2]) * B.shape[0] + torch.cat([j1, j2])
    w = torch.cat([w1, w2])
    key, inv = torch.unique(key, return_inverse=True)
    wu = torch.zeros(len(key), device=w.device, dtype=w.dtype).scatter_(0, inv, w)
    return (key // B.shape[0]).cpu().numpy(), (key % B.shape[0]).cpu().numpy(), wu.double().cpu().numpy()


def max_weight_matching(i, j, w, thr):
    """Exact maximum-weight one-to-one matching on edges with w >= thr. -> (i, j, w) of matched pairs."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    k = w >= thr
    i, j, w = i[k], j[k], w[k]
    if len(i) == 0:
        return i, j, w
    ui, ii = np.unique(i, return_inverse=True)
    uj, jj = np.unique(j, return_inverse=True)
    n = len(ui) + len(uj)
    g = coo_matrix((np.ones(len(i)), (ii, len(ui) + jj)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    el = lab[ii]
    order = np.argsort(el, kind="stable")
    bounds = np.flatnonzero(np.diff(el[order])) + 1
    mi, mj, mw = [], [], []
    for grp in np.split(order, bounds):
        if len(grp) == 1:
            mi.append(i[grp[0]]); mj.append(j[grp[0]]); mw.append(w[grp[0]])
            continue
        ri, r = np.unique(ii[grp], return_inverse=True)
        ci, c = np.unique(jj[grp], return_inverse=True)
        M = np.zeros((len(ri), len(ci)))
        M[r, c] = w[grp]
        a, b = linear_sum_assignment(M, maximize=True)
        ok = M[a, b] > 0                      # an assignment on a non-edge is not a match
        mi += list(ui[ri[a[ok]]]); mj += list(uj[ci[b[ok]]]); mw += list(M[a[ok], b[ok]])
    return np.array(mi, dtype=np.int64), np.array(mj, dtype=np.int64), np.array(mw)


@torch.no_grad()
def pair_activation_corr(ra, rb, ia, ib, X, R):
    """Pearson correlation of activations of feature ia (run a) and ib (run b) over validation rows."""
    ia_t, ib_t = torch.from_numpy(ia).to(dev), torch.from_numpy(ib).to(dev)
    s = {k: torch.zeros(len(ia), device=dev, dtype=torch.float64) for k in ("a", "b", "aa", "bb", "ab")}
    for k in range(0, len(X), 2048):
        h, r = X[k:k + 2048], R[k:k + 2048]
        za = E.encode(ra[0], ra[1].fwd(h, r))[:, ia_t].double()
        zb = E.encode(rb[0], rb[1].fwd(h, r))[:, ib_t].double()
        s["a"] += za.sum(0); s["b"] += zb.sum(0); s["aa"] += (za * za).sum(0); s["bb"] += (zb * zb).sum(0); s["ab"] += (za * zb).sum(0)
    n = len(X)
    cov = s["ab"] / n - s["a"] * s["b"] / n ** 2
    va, vb = s["aa"] / n - (s["a"] / n) ** 2, s["bb"] / n - (s["b"] / n) ** 2
    ok = (va > 1e-12) & (vb > 1e-12)
    return torch.where(ok, cov / (va.clamp(min=1e-12) * vb.clamp(min=1e-12)).sqrt(), torch.zeros_like(cov)).cpu().numpy()


@torch.no_grad()
def active_scenes(run, X, R, scene_idx, n_scenes):
    """Number of distinct validation scenes in which each feature fires."""
    m, tf, _ = run
    cnt = torch.zeros(m.F, device=dev, dtype=torch.long)
    seen = []
    for k in range(0, len(X), 2048):
        z = E.encode(m, tf.fwd(X[k:k + 2048], R[k:k + 2048]))
        rr, ff = (z > 0).nonzero(as_tuple=True)
        seen.append(torch.unique(scene_idx[k:k + 2048][rr] * m.F + ff))
    key = torch.unique(torch.cat(seen))
    cnt.scatter_add_(0, key % m.F, torch.ones_like(key))
    return cnt.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard_list", default="")
    ap.add_argument("--max_shards", type=int, default=0)
    ap.add_argument("--heldout_rows", type=int, default=100_000)
    a = ap.parse_args()
    cfg, chash = C.load()
    base = os.path.join(C.RUNS, "pilot", a.out)
    runs = {}
    for n in a.runs:
        m, tf, ck = E.load_run(os.path.join(base, n))
        if m.arm == "batchtopk":
            m.threshold.fill_(json.load(open(os.path.join(base, n, "threshold.json")))["threshold"])
        runs[n] = (m, tf, ck)
    shs = PD.list_shards("pilot", a.max_shards or None, a.shard_list or None)
    X, R, I = PD.load_rows(shs, "sae_validation", max_rows=a.heldout_rows)
    X, R = X.to(dev), R.to(dev)
    codes, uniq = I.scene_id.factorize()
    scene_idx = torch.from_numpy(codes).to(dev)
    log(f"validation rows {len(X)}, scenes {len(uniq)}")
    D = {n: torch.nn.functional.normalize(runs[n][0].W_dec.detach().float(), dim=1) for n in runs}
    names = list(runs)
    rep = dict(config_hash=chash, runs=names, validation_rows=len(X), validation_scenes=len(uniq), pairs={})
    matches = {}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            na, nb = names[x], names[y]
            i, j, w = neighbour_edges(D[na], D[nb])
            r = {}
            for thr in (0.6, 0.7, 0.8):
                mi, mj, mw = max_weight_matching(i, j, w, thr)
                r[f"matched_{thr}"] = int(len(mi))
                if thr == 0.7:
                    corr = pair_activation_corr(runs[na], runs[nb], mi, mj, X, R) if len(mi) else np.zeros(0)
                    matches[(na, nb)] = dict(i=mi, j=mj, cos=mw, act_corr=corr)
                    F = D[na].shape[0]
                    r.update(unmatched_a=int(F - len(mi)), unmatched_b=int(D[nb].shape[0] - len(mi)),
                             cos_quantiles=[float(q) for q in np.quantile(mw, [0.1, 0.5, 0.9])] if len(mi) else None,
                             act_corr_quantiles=[float(q) for q in np.quantile(corr, [0.1, 0.5, 0.9])] if len(mi) else None,
                             frac_positive_act_corr=float((corr > 0).mean()) if len(mi) else None)
                    pf = runs[na][0].prefixes
                    lvl = np.searchsorted(np.array(pf), mi, side="right")
                    r["matched_by_prefix_level"] = {int(pf[k]): int((lvl == k).sum()) for k in range(len(pf))}
            rep["pairs"][f"{na}|{nb}"] = r
            log(na, nb, {k: v for k, v in r.items() if k.startswith("matched_0")})
    # stable reference features: reference = first run
    ref = names[0]
    F = D[ref].shape[0]
    ok = np.ones(F, dtype=bool)
    for other in names[1:]:
        mt = matches[(ref, other)]
        has = np.zeros(F, dtype=bool)
        has[mt["i"][mt["act_corr"] > 0]] = True
        ok &= has
    scenes = active_scenes(runs[ref], X, R, scene_idx, len(uniq))
    stable = ok & (scenes >= 10) if len(names) > 1 else np.zeros(F, dtype=bool)
    rep.update(reference=ref, matched_in_all_other_seeds=int(ok.sum()) if len(names) > 1 else 0,
               stable_reference_features=int(stable.sum()), gate_min_stable=20,
               gate_pass=bool(stable.sum() >= 20))
    json.dump(rep, open(os.path.join(base, f"seedmatch_{a.tag}.json"), "w"), indent=1)
    torch.save(dict(matches={f"{k[0]}|{k[1]}": v for k, v in matches.items()}, stable=np.flatnonzero(stable),
                    active_scenes=scenes), os.path.join(base, f"seedmatch_{a.tag}.pt"))
    log("stable reference features", int(stable.sum()), "done")


if __name__ == "__main__":
    main()
