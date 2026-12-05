"""Preflight normalisation test: does one shared scale (A) or one mean+scale per input role (B)
give the better SAE?  Same vectors, same batches, same seed, same TopK recipe; only the input
transform differs.

    A "global"  : x = (h - mu) / s            mu, s fit on all training vectors
    B "per_role": x = (h - mu_r) / s_r        r = input role of the position (rgb / geometry / text / pointer)

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.sae.normtest
Writes runs/normtest/report.json, train_log.jsonl and the trained SAEs.
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from psi_sae import config as C
from psi_sae.data import sampling as K
from psi_sae.data import collect_stage as CR
from psi_sae import psi_model as M
from psi_sae.sae import model as S
from psi_sae.data import shards as SH
from psi_sae.sae.transform import Transform

DRY = bool(os.environ.get("NT_DRY"))                               # code check on the smoke-test shards
STAGE = "smoke" if DRY else "normtest"
OUT = os.path.join(C.RUNS, STAGE)
dev = "cuda"
ROLES = K.ROLES


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main():
    cfg, chash = C.load()
    C.setup_ccwm(cfg)
    nt = cfg["normtest"]
    if DRY:
        nt = dict(nt, n_features=2048, epochs=2, batch=1024, splice_clips=4, lrs=[1e-4])
    # ---- data ----
    V, I = [], []
    for d in sorted(glob.glob(os.path.join(OUT, "shards", "w*")) or [os.path.join(OUT, "shards")]):
        for line in SH.read_manifest(d):
            v, idx = SH.read_shard(d, line, verify=True)
            V.append(v); I.append(idx)
    V = torch.cat(V); I = pd.concat(I, ignore_index=True)
    assert I.vector_id.is_unique
    role = torch.from_numpy(I.in_role.map({r: i for i, r in enumerate(ROLES)}).to_numpy()).long()
    is_tr = torch.from_numpy((I.split == "train").to_numpy())
    Xtr, Rtr = V[is_tr].to(dev), role[is_tr].to(dev)
    Xhe, Rhe = V[~is_tr].to(dev), role[~is_tr].to(dev)
    log(f"vectors {len(V)} train {len(Xtr)} held-out {len(Xhe)}; scenes {I.scene_id.nunique()}")
    data = dict(n=len(V), n_train=int(len(Xtr)), n_heldout=int(len(Xhe)), scenes=int(I.scene_id.nunique()),
                in_role_frac=I.in_role.value_counts(normalize=True).to_dict(),
                in_modality_frac=I.in_modality.value_counts(normalize=True).to_dict(),
                family_frac=I.family.value_counts(normalize=True).to_dict(),
                group_frac=I.drop_duplicates("scene_id").group.value_counts(normalize=True).to_dict()
                if "group" in I else None,
                norm_median_by_role={r: float(V[role == i].float().norm(dim=1).median()) for i, r in enumerate(ROLES)})
    fit = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:200_000].to(dev)   # mean and scale need far fewer than 1M vectors
    tfs = {v: Transform(v, Xtr[fit], Rtr[fit]) for v in ("global", "per_role")}
    data["scales"] = {v: [float(x) for x in t.s] for v, t in tfs.items()}
    log("scales", data["scales"])

    # ---- train: same batch order for every run ----
    steps = int(nt["epochs"] * len(Xtr) // nt["batch"])
    g = torch.Generator().manual_seed(nt["seed"])
    order = torch.cat([torch.randperm(len(Xtr), generator=g) for _ in range(int(np.ceil(nt["epochs"])))]).to(dev)
    runs, tlog = {}, []
    for variant in ("global", "per_role"):
        for lr in nt["lrs"]:
            name = f"{variant}_lr{lr:g}"
            tf = tfs[variant]
            m = S.SAE(cfg["sae"]["d_in"], nt["n_features"], nt["k"], "topk", seed=nt["seed"], amp=True).to(dev)
            tr = S.Trainer(m, lr, steps, nt["warmup"], cfg["optimizer"], cfg["auxk"], cfg["lr"]["final_frac"], nt["batch"])
            t0 = time.time()
            for st in range(steps):
                rows = order[st * nt["batch"]:(st + 1) * nt["batch"]]
                out = tr.step(tf.fwd(Xtr[rows], Rtr[rows]))        # the SAE's own normaliser stays the identity
                if st % 100 == 0 or st == steps - 1:
                    out["run"] = name; tlog.append(out)
                    log(name, {k: out[k] for k in ("step", "loss_main", "n_dead", "aux_used", "lr")})
            runs[name] = (m, tf)
            torch.save(dict(sae=m.state_dict(), mu=tf.mu, s=tf.s, variant=variant, lr=lr), os.path.join(OUT, ("dry_" if DRY else "") + name + ".pt"))
            log(name, f"trained {steps} steps in {time.time() - t0:.0f}s")
    with open(os.path.join(OUT, "normtest_train_log.jsonl"), "w") as f:
        for r in tlog:
            f.write(json.dumps(r) + "\n")

    # ---- held-out reconstruction and feature usage, per input role ----
    @torch.no_grad()
    def recon(m, tf, h, r):
        x = tf.fwd(h, r)
        a = m.preacts(x)
        z = torch.relu(a) * m.topk_mask(a)
        xh = m.decode_rows(z, 0, m.F) + m.b_dec
        return tf.inv(xh, r), z, x, xh

    res = {}
    R = len(ROLES)
    with torch.no_grad():
        mean_he = torch.stack([Xhe[Rhe == r].float().mean(0) for r in range(R)])
        mean_all = Xhe.float().mean(0)
        for name, (m, tf) in runs.items():
            sse = torch.zeros(R, device=dev, dtype=torch.float64); sst = torch.zeros_like(sse)
            sse_n = torch.zeros((), device=dev, dtype=torch.float64); sst_n = torch.zeros_like(sse_n)
            sst_g = torch.zeros_like(sse_n)
            fire = torch.zeros(m.F, R, device=dev, dtype=torch.float64)
            xmean = torch.cat([tf.fwd(Xhe[i:i + 8192], Rhe[i:i + 8192]) for i in range(0, len(Xhe), 8192)]).mean(0)
            for i in range(0, len(Xhe), 4096):
                h, r = Xhe[i:i + 4096], Rhe[i:i + 4096]
                hh, z, x, xh = recon(m, tf, h, r)
                e = (hh - h.float()).pow(2).sum(1).double()
                t = (h.float() - mean_he[r]).pow(2).sum(1).double()
                sse.index_add_(0, r, e); sst.index_add_(0, r, t)
                sst_g += (h.float() - mean_all).pow(2).sum().double()
                sse_n += (xh - x).pow(2).sum().double(); sst_n += (x - xmean).pow(2).sum().double()
                oh = F.one_hot(r, R).double()
                fire += (z > 0).double().T @ oh
            cnt = torch.bincount(Rhe, minlength=R).double()
            rate = fire / cnt                                         # firing rate of each feature within each role
            tot = rate.sum(1)
            alive = tot > 0
            share = rate[alive] / tot[alive, None]                    # role-size-corrected share of a feature's firing
            content = [ROLES.index(x) for x in ("rgb", "geometry", "text")]
            res[name] = dict(
                ev_by_role={ROLES[i]: float(1 - sse[i] / sst[i]) for i in range(R)},
                ev_global_model_units=float(1 - sse.sum() / sst_g),
                ev_training_space=float(1 - sse_n / sst_n),
                dead_frac_heldout=float((~alive).double().mean()),
                features_mostly_one_role={ROLES[i]: int((share[:, i] > 0.9).sum()) for i in range(R)},
                features_shared_two_or_more_content_roles=int(((share[:, content] > 0.1).sum(1) >= 2).sum()),
                features_rgb_and_geometry=int(((share[:, content[0]] > 0.1) & (share[:, content[1]] > 0.1)).sum()),
                n_alive=int(alive.sum()))
            log(name, res[name])

    # ---- spliced-in loss on held-out clips ----
    del Xtr, order
    torch.cuda.empty_cache()
    clips, ptr, _ = CR.load_clips(cfg, chash, STAGE, check_hash=not DRY)
    held = [s for s in clips if s["split"] != "train"]
    per_fam = nt["splice_clips"] // 4
    chosen = []
    for fam in cfg["data"]["sequence_quotas"]:
        chosen += [s for s in held if s["family"] == fam][:per_fam]
    model = M.load_model(cfg, dev)
    hook = M.ResidualHook(model, cfg["hook"]["block"])
    mean_tr = tfs["per_role"].mu                                   # per-role training mean: the mean-replacement baseline
    TG = ["rgb", "geometry", "text", "pointer"]
    conds = ["baseline", "mean"] + list(runs)
    ce_sum = {c: np.zeros(len(TG)) for c in conds}; ce_n = np.zeros(len(TG))
    kl_sum = {c: np.zeros(len(TG)) for c in conds}
    with torch.no_grad():
        for ci, s in enumerate(chosen):
            ann = K.annotate(s, ptr)
            seq, pos = s["seq"].to(dev).long(), s["pos"].to(dev).long()
            tgt = s["tgt"].to(dev).long()
            ok = torch.from_numpy((ann.in_role != "pad").to_numpy()).to(dev)
            p = ok.nonzero().flatten()
            r = torch.from_numpy(ann.in_role.map({x: i for i, x in enumerate(ROLES)}).fillna(0).to_numpy()).long().to(dev)[p]
            tr_role = torch.from_numpy(ann.tgt_role.map({x: i for i, x in enumerate(TG)}).fillna(-1).to_numpy()).long().to(dev)
            lm = (tgt != -1) & (tr_role >= 0)
            hook.set("capture"); base = M.run_logits(model, seq, pos); h = hook.captured[p]
            lb = F.log_softmax(base[lm], -1)
            for c in conds:
                if c == "baseline":
                    new = base
                else:
                    rep = mean_tr[r] if c == "mean" else recon(*runs[c], h, r)[0]
                    hook.set("replace", p, rep); new = M.run_logits(model, seq, pos)
                ln = F.log_softmax(new[lm], -1)
                ce = -ln.gather(1, tgt[lm][:, None])[:, 0]
                kl = (lb.exp() * (lb - ln)).sum(1)
                for j in range(len(TG)):
                    mj = tr_role[lm] == j
                    ce_sum[c][j] += float(ce[mj].sum()); kl_sum[c][j] += float(kl[mj].sum())
                    if c == "baseline":
                        ce_n[j] += int(mj.sum())
                del ln
            hook.set("off")
            if ci % 10 == 0:
                log(f"splice {ci}/{len(chosen)}")
    splice = {}
    for c in conds:
        ce = ce_sum[c] / np.maximum(ce_n, 1)
        splice[c] = dict(ce_by_target_role=dict(zip(TG, ce.tolist())), ce_all=float(ce_sum[c].sum() / ce_n.sum()),
                         kl_by_target_role=dict(zip(TG, (kl_sum[c] / np.maximum(ce_n, 1)).tolist())),
                         kl_all=float(kl_sum[c].sum() / ce_n.sum()))
    b, mn = splice["baseline"], splice["mean"]
    for c in runs:
        splice[c]["ce_recovery_all"] = (mn["ce_all"] - splice[c]["ce_all"]) / (mn["ce_all"] - b["ce_all"])
        splice[c]["ce_recovery_by_target_role"] = {
            t: (mn["ce_by_target_role"][t] - splice[c]["ce_by_target_role"][t]) / (mn["ce_by_target_role"][t] - b["ce_by_target_role"][t])
            if mn["ce_by_target_role"][t] - b["ce_by_target_role"][t] >= 0.01 else None for t in TG}
        log(c, "recovery", splice[c]["ce_recovery_all"], splice[c]["ce_recovery_by_target_role"])
    json.dump(dict(stage="normtest", config_hash=chash, settings=nt, steps=steps, data=data, heldout=res, splice=splice,
                   splice_clips=len(chosen), loss_tokens_by_target_role=dict(zip(TG, ce_n.tolist()))),
              open(os.path.join(OUT, "normtest_dry_report.json" if DRY else "report.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
