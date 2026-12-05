"""Quality checks for trained pilot SAEs.

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.sae.evaluate --out sweep --runs A B C --tag sweep1 [--splice_clips 40]

For every run: BatchTopK inference threshold (calibrated on the threshold_calibration split to L0 = k),
held-out explained variance per input role, L0, inactive features, how features split across input roles
(role-size-corrected firing shares; exact per-pair counts), then spliced-in next-token loss on held-out
clips (CE recovery vs replacing by the per-role training mean). Report: runs/pilot/<out>/eval_<tag>.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from psi_sae import config as C
from psi_sae.data import sampling as K
from psi_sae import psi_model as M
from psi_sae.data import loader as PD
from psi_sae.sae import model as S

ROLES = K.ROLES
dev = "cuda"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class TF:
    def __init__(self, mu, s):
        self.mu, self.s = mu.to(dev).float(), s.to(dev).float()

    def fwd(self, h, r):
        return (h.float() - self.mu[r]) / self.s[r, None]

    def inv(self, x, r):
        return self.mu[r] + self.s[r, None] * x


def load_run(path):
    ck = torch.load(os.path.join(path, "sae.pt"), map_location="cpu", weights_only=False)
    m = S.SAE(ck["sae"]["W_dec"].shape[1], ck["n_features"], ck["k"], ck["arm"], ck["prefixes"], ck["weights"], amp=True)
    m.load_state_dict(ck["sae"])
    m.amp = False        # float32 at inference: bf16 preactivations are too coarse to hit a target L0 with one threshold
    return m.to(dev).eval(), TF(ck["mu"], ck["s"]), ck


@torch.no_grad()
def encode(m, x):
    a = m.preacts(x)
    if m.arm == "topk":
        return torch.relu(a) * m.topk_mask(a)
    assert not torch.isnan(m.threshold)
    return torch.relu(a) * (a > m.threshold)


@torch.no_grad()
def recon(m, tf, h, r, prefix=None):
    x = tf.fwd(h, r)
    z = encode(m, x)
    xh = m.decode_rows(z, 0, prefix or m.F) + m.b_dec
    return tf.inv(xh, r), z


@torch.no_grad()
def heldout(m, tf, X, Rr, ck):
    R = len(ROLES)
    mean_r = torch.stack([X[Rr == r].float().mean(0) if (Rr == r).any() else torch.zeros(X.shape[1], device=dev) for r in range(R)])
    mean_all = X.float().mean(0)
    sse = torch.zeros(R, device=dev, dtype=torch.float64); sst = torch.zeros_like(sse)
    sse_p = torch.zeros(len(m.prefixes), device=dev, dtype=torch.float64)
    sst_g = torch.zeros((), device=dev, dtype=torch.float64)
    sse_x = torch.zeros((), device=dev, dtype=torch.float64)
    fire = torch.zeros(m.F, R, device=dev, dtype=torch.float64)
    l0 = 0
    for i in range(0, len(X), 2048):
        h, r = X[i:i + 2048], Rr[i:i + 2048]
        hh, z = recon(m, tf, h, r)
        sse.index_add_(0, r, (hh - h.float()).pow(2).sum(1).double())
        sst.index_add_(0, r, (h.float() - mean_r[r]).pow(2).sum(1).double())
        sst_g += (h.float() - mean_all).pow(2).sum().double()
        sse_x += (tf.fwd(hh, r) - tf.fwd(h, r)).pow(2).sum().double()
        if m.arm == "batchtopk":
            x = tf.fwd(h, r)
            for pi, p in enumerate(m.prefixes):
                sse_p[pi] += (tf.inv(m.decode_rows(z, 0, p) + m.b_dec, r) - h.float()).pow(2).sum().double()
        fire += (z > 0).double().T @ F.one_hot(r, R).double()
        l0 += int((z > 0).sum())
    cnt = torch.bincount(Rr, minlength=R).double()
    rate = fire / cnt.clamp(min=1)
    tot = rate.sum(1); alive = tot > 0
    share = rate[alive] / tot[alive, None]
    g, d, t = (share[:, ROLES.index(x)] > 0.1 for x in ("rgb", "geometry", "text"))
    out = dict(n=len(X), l0=l0 / len(X),
               ev_by_role={ROLES[i]: float(1 - sse[i] / sst[i]) for i in range(R) if cnt[i] > 0},
               ev_all=float(1 - sse.sum() / sst_g),
               mse_normalised=float(sse_x / (len(X) * X.shape[1])),
               inactive_frac_heldout=float((~alive).double().mean()),
               dead_frac_training=float((ck["since_fired"] >= 1_000_000).double().mean()),
               mostly_one_role={ROLES[i]: int((share[:, i] > 0.9).sum()) for i in range(R)},
               pairs=dict(rgb_geometry_only=int((g & d & ~t).sum()), rgb_text_only=int((g & t & ~d).sum()),
                          geometry_text_only=int((d & t & ~g).sum()), all_three=int((g & d & t).sum())))
    if m.arm == "batchtopk":
        out["ev_per_prefix"] = {int(p): float(1 - sse_p[i] / sst_g) for i, p in enumerate(m.prefixes)}
    return out


@torch.no_grad()
def splice(cfg, runs, mean_tr, n_clips):
    from psi_sae.data import collect as CP
    C.setup_ccwm(cfg)
    ptr, held = None, []
    for fn in CP.chunk_files(cfg, 0):
        d = torch.load(fn, weights_only=False); ptr = d["pointer_token"]
        held += [s for s in d["samples"] if s["split"] == "sae_validation"][:n_clips // 4]
    model = M.load_model(cfg, dev)
    hook = M.ResidualHook(model, cfg["hook"]["block"])
    TG = ["rgb", "geometry", "text", "pointer"]
    conds = ["baseline", "mean"] + list(runs)
    ce_sum = {c: np.zeros(len(TG)) for c in conds}; ce_n = np.zeros(len(TG))
    kl_sum = {c: np.zeros(len(TG)) for c in conds}
    for ci, s in enumerate(held):
        ann = K.annotate(s, ptr)
        seq, pos, tgt = s["seq"].to(dev).long(), s["pos"].to(dev).long(), s["tgt"].to(dev).long()
        p = torch.from_numpy((ann.in_role != "pad").to_numpy()).to(dev).nonzero().flatten()
        r = torch.from_numpy(ann.in_role.map({x: i for i, x in enumerate(ROLES)}).fillna(0).to_numpy()).long().to(dev)[p]
        tr_role = torch.from_numpy(ann.tgt_role.map({x: i for i, x in enumerate(TG)}).fillna(-1).to_numpy()).long().to(dev)
        lm = (tgt != -1) & (tr_role >= 0)
        hook.set("capture"); base = M.run_logits(model, seq, pos); h = hook.captured[p]
        lb = F.log_softmax(base[lm], -1)
        for c in conds:
            if c == "baseline":
                new = base
            else:
                rep = mean_tr[r] if c == "mean" else torch.cat([recon(*runs[c][:2], h[i:i + 1024], r[i:i + 1024])[0] for i in range(0, len(p), 1024)])
                hook.set("replace", p, rep); new = M.run_logits(model, seq, pos)
            ln = F.log_softmax(new[lm], -1)
            ce = -ln.gather(1, tgt[lm][:, None])[:, 0]
            kl = (lb.exp() * (lb - ln)).sum(1)
            for j in range(len(TG)):
                mj = tr_role[lm] == j
                ce_sum[c][j] += float(ce[mj].sum()); kl_sum[c][j] += float(kl[mj].sum())
                if c == "baseline":
                    ce_n[j] += int(mj.sum())
            del ln, new
        hook.set("off")
        if ci % 10 == 0:
            log(f"splice {ci}/{len(held)}")
    out = {}
    for c in conds:
        ce = ce_sum[c] / np.maximum(ce_n, 1)
        out[c] = dict(ce_by_target_role=dict(zip(TG, ce.tolist())), ce_all=float(ce_sum[c].sum() / ce_n.sum()),
                      kl_all=float(kl_sum[c].sum() / ce_n.sum()))
    b, mn = out["baseline"], out["mean"]
    for c in runs:
        out[c]["ce_recovery_all"] = (mn["ce_all"] - out[c]["ce_all"]) / (mn["ce_all"] - b["ce_all"])
        out[c]["ce_recovery_by_target_role"] = {
            t: (mn["ce_by_target_role"][t] - out[c]["ce_by_target_role"][t]) / (mn["ce_by_target_role"][t] - b["ce_by_target_role"][t])
            if mn["ce_by_target_role"][t] - b["ce_by_target_role"][t] >= 0.01 else None for t in TG}
        log(c, "CE recovery", round(out[c]["ce_recovery_all"], 4), out[c]["ce_recovery_by_target_role"])
    out["n_clips"] = len(held); out["loss_tokens_by_target_role"] = dict(zip(TG, ce_n.tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--splice_clips", type=int, default=40)
    ap.add_argument("--max_shards", type=int, default=0)
    ap.add_argument("--shard_list", default="")
    ap.add_argument("--calib_rows", type=int, default=16384)
    ap.add_argument("--heldout_rows", type=int, default=150_000)
    a = ap.parse_args()
    cfg, chash = C.load()
    base = os.path.join(C.RUNS, "pilot", a.out)
    shs = PD.list_shards("pilot", a.max_shards or None, a.shard_list or None)
    Xc, Rc, _ = PD.load_rows(shs, "threshold_calibration", max_rows=a.calib_rows)
    Xv, Rv, _ = PD.load_rows(shs, "sae_validation", max_rows=a.heldout_rows)
    Xt, Rt, _ = PD.load_rows(shs[:8], "train", max_rows=200_000, spread=False)
    Xc, Rc, Xv, Rv = Xc.to(dev), Rc.to(dev), Xv.to(dev), Rv.to(dev)
    mean_tr = torch.stack([Xt[Rt == r].float().mean(0) for r in range(len(ROLES))]).to(dev)
    del Xt
    log(f"{len(shs)} shards; calibration rows {len(Xc)}, validation rows {len(Xv)}")
    runs, rep = {}, dict(config_hash=chash, n_shards=len(shs), runs={})
    for name in a.runs:
        m, tf, ck = load_run(os.path.join(base, name))
        r = dict(meta=json.load(open(os.path.join(base, name, "meta.json"))))
        if m.arm == "batchtopk":
            thr, got = S.calibrate_threshold(m, tf.fwd(Xc, Rc), m.k, chunk=1024)
            r["threshold"], r["calibration_l0"] = thr, got
            json.dump(dict(threshold=thr, calibration_l0=got), open(os.path.join(base, name, "threshold.json"), "w"))
        r["heldout"] = heldout(m, tf, Xv, Rv, ck)
        log(name, json.dumps({k: v for k, v in r["heldout"].items() if k != "n"})[:700])
        runs[name] = (m, tf, ck); rep["runs"][name] = r
    del Xv, Xc
    if a.splice_clips:
        rep["splice"] = splice(cfg, runs, mean_tr, a.splice_clips)
    json.dump(rep, open(os.path.join(base, f"eval_{a.tag}.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
