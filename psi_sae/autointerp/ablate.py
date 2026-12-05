"""Stage 7: ablation of single features on the final-test split (GPU only, no agent calls).

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.autointerp.ablate --tag <tag> --features 12 345 ... [--clips 24]

For a feature f, in clips where it fires (the clips with its strongest firings, final-test split):
    baseline   normal forward pass -> next-token loss at every position
    ablate f   at block 24, at the positions where f is active, subtract f's contribution to the SAE
               reconstruction:  h' = h - s_role * z_f * W_dec[f]   (the SAE error term is left in place)
    controls   K other features that are ACTIVE AT THE SAME POSITIONS with the closest activation: the same
               operation with that feature instead. This asks "is removing f worse than removing another
               active feature of similar size at the same tokens?"
Only later layers and later positions can change. Reported per feature:
    effect            mean extra loss (nats) per clip, summed over all positions, for f and for the controls
    ratio, p          f vs the mean control; one-sided sign test over clips (f > mean control)
    by_target         extra loss split by the kind of token being predicted (rgb, depth, flow, campose, text, pointer)
    same_location     for patch firings: extra loss on LATER tokens at the same (x, y, t) in OTHER elements,
                      vs later tokens at other locations of those elements (per token)
    prediction_check  does the frozen description's "most_affected_prediction" equal the target kind with the
                      largest extra loss relative to the controls?
The predicted effect is read from frozen.json, which was written before this script runs.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from psi_sae import config as C
from psi_sae.autointerp import clips as AC
from psi_sae.autointerp import common as A
from psi_sae.autointerp import gather as G
from psi_sae import psi_model as M

dev = "cuda"
TG = ["rgb", "depth", "flow", "campose", "text", "pointer"]
SPLIT = "final_test"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def target_kind(ann):
    """Kind of the token predicted at each position (index into TG, -1 = none)."""
    nxt = ann.tgt_modality.map(A.MOD_OF_CLASS)
    k = nxt.map({m: i for i, m in enumerate(TG)}).fillna(-1).to_numpy().astype(np.int64)
    k[(ann.tgt_role == "pointer").to_numpy()] = TG.index("pointer")
    k[(ann.tgt_role == "pad").to_numpy()] = -1
    return k


@torch.no_grad()
def losses(model, seq, pos, tgt):
    lg = M.run_logits(model, seq, pos)
    ok = tgt != -1
    ce = torch.zeros(len(tgt), device=dev)
    ce[ok] = F.cross_entropy(lg[ok], tgt[ok], reduction="none")
    return ce


def sign_test(d):
    d = np.asarray(d); d = d[d != 0]
    n, k = len(d), int((d > 0).sum())
    return float(sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


def clip_index(tag, clips):
    """Sparse activations of the wanted clips from the final-test index: clip -> (pos, cnt, feat, act)."""
    want, out = set(int(c) for c in clips), {}
    for fn in A.block_files(tag, SPLIT):
        ids = np.load(fn)["clips"]
        if not want & set(ids.tolist()):
            continue
        b = A.read_block(fn)
        for ci, pos, cnt, feat, act in A.clip_slices(b):
            if ci in want:
                out[ci] = (pos.astype(np.int64), cnt.astype(np.int64), feat.astype(np.int64), act.astype(np.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features", nargs="*", default=[])
    ap.add_argument("--list", default="")
    ap.add_argument("--clips", type=int, default=24)
    ap.add_argument("--controls", type=int, default=5)
    a = ap.parse_args()
    feats = [int(f) for f in list(a.features) + (json.load(open(a.list)) if a.list else [])]
    cfg, chash = C.load(); C.setup_ccwm(cfg)
    m, tf, ck, meta = A.load_sae(a.tag, dev)
    W = m.W_dec.detach().float()                                  # [F, d]
    fr = G.Firings(a.tag, SPLIT)
    d = AC.load_split(SPLIT)
    samples, ptr = d["samples"], d["pointer_token"]
    model = M.load_model(cfg, dev)
    hook = M.ResidualHook(model, cfg["hook"]["block"])
    os.makedirs(A.adir(a.tag, "ablation"), exist_ok=True)
    for f in feats:
        out = A.adir(a.tag, "ablation", f"{f}.json")
        if os.path.exists(out):
            continue
        try:
            os.close(os.open(out + ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t0 = time.time()
        c, p, x = fr.of(f)
        if not len(c):
            json.dump(dict(feature=f, status="no firings in final test"), open(out, "w")); continue
        # clips ranked by their strongest firing
        uc, inv = np.unique(c, return_inverse=True)
        best = np.zeros(len(uc)); np.maximum.at(best, inv, x)
        clips = uc[np.argsort(-best)][:a.clips]
        idx = clip_index(a.tag, clips)
        rng = np.random.default_rng(f)
        rows = []
        for cl in clips:
            s = samples[int(cl)]
            ann, valid, cat, role = A.ann_arrays(s, ptr)
            pos_i, cnt, feat, act = idx[int(cl)]
            rowid = np.repeat(np.arange(len(pos_i)), cnt)
            mine = feat == f
            fpos, fact = pos_i[rowid[mine]], act[mine]            # positions where f fires, its activations
            if not len(fpos):
                continue
            seq, pos, tgt0 = s["seq"].to(dev).long(), s["pos"].to(dev).long(), s["tgt"].to(dev).long()
            # The dataset gives a loss target only to some tokens (in question-answer clips: only the answer tokens).
            # Here EVERY next token is a target (checked: the dataset target equals the next token wherever it exists),
            # so the effect on later image / depth / flow tokens is measured in every clip. Padding stays excluded.
            tk = target_kind(ann)
            tgt = torch.cat([seq[1:], seq.new_full((1,), -1)])
            tgt[torch.from_numpy(tk == -1).to(dev)] = -1
            trained = (tgt0 != -1).cpu().numpy()
            hook.set("capture")
            base = losses(model, seq, pos, tgt)
            h = hook.captured.clone()
            P = torch.from_numpy(fpos).to(dev)
            sc = tf.s[torch.from_numpy(role[fpos]).to(dev)]

            def ablate(feat_ids, acts):
                delta = sc[:, None] * torch.from_numpy(acts).to(dev)[:, None] * W[torch.from_numpy(feat_ids).to(dev)]
                hook.set("replace", P, h[P].float() - delta)
                ce = losses(model, seq, pos, tgt)
                hook.set("off")
                return (ce - base).cpu().numpy(), float(delta.norm(dim=1).mean())

            d_f, norm_f = ablate(np.full(len(fpos), f, np.int64), fact)
            # controls: at each firing position, another active feature with the closest activation
            ctrl = []
            for k in range(a.controls):
                cf, ca = [], []
                for q, v in zip(rowid[mine], fact):
                    lo, hi = cnt[:q].sum(), cnt[:q + 1].sum()
                    ff, aa = feat[lo:hi], act[lo:hi]
                    o = np.argsort(np.abs(aa - v))
                    o = o[ff[o] != f][:max(3, a.controls)]
                    j = o[rng.integers(len(o))] if len(o) else None
                    cf.append(int(ff[j]) if j is not None else f); ca.append(float(aa[j]) if j is not None else 0.0)
                dc, norm_c = ablate(np.asarray(cf, np.int64), np.asarray(ca, np.float32))
                ctrl.append((dc, norm_c))
            first = int(fpos.min())
            # same-location tokens: later tokens at an (x, y, t) where f fired on a patch token, in a different element
            xa, ya, ta, ea, pa = ann.x.to_numpy(), ann.y.to_numpy(), ann.t.to_numpy(), ann.elem_index.to_numpy(), ann.patch_id.to_numpy()
            same = np.zeros(len(tk), bool); other = np.zeros(len(tk), bool)
            for q in fpos[pa[fpos] >= 0]:
                later = (np.arange(len(tk)) > q) & (pa >= 0) & (ea != ea[q]) & (ta == ta[q])
                hit = later & (xa == xa[q]) & (ya == ya[q])
                same |= hit
                other |= later & ~hit & np.isin(ea, np.unique(ea[hit]))
            other &= ~same
            r = dict(clip=int(cl), n_fire=int(len(fpos)), first=first, total=float(d_f.sum()),
                     total_trained=float(d_f[trained].sum()), control_total_trained=float(np.mean([dc[trained].sum() for dc, _ in ctrl])),
                     n_targets=int((tk != -1).sum()), n_trained_targets=int(trained.sum()),
                     control_total=[float(dc.sum()) for dc, _ in ctrl], norm=norm_f, control_norm=[n_ for _, n_ in ctrl],
                     by_target={TG[i]: float(d_f[tk == i].sum()) for i in range(len(TG))},
                     control_by_target={TG[i]: float(np.mean([dc[tk == i].sum() for dc, _ in ctrl])) for i in range(len(TG))},
                     same_loc=dict(n=int(same.sum()), f=float(d_f[same].mean()) if same.any() else None,
                                   ctrl=float(np.mean([dc[same].mean() for dc, _ in ctrl])) if same.any() else None),
                     other_loc=dict(n=int(other.sum()), f=float(d_f[other].mean()) if other.any() else None,
                                    ctrl=float(np.mean([dc[other].mean() for dc, _ in ctrl])) if other.any() else None))
            rows.append(r)
        if not rows:
            json.dump(dict(feature=f, status="no usable clips"), open(out, "w")); continue
        tot = np.array([r["total"] for r in rows]); ct = np.array([np.mean(r["control_total"]) for r in rows])
        byt = {t: float(np.mean([r["by_target"][t] for r in rows])) for t in TG}
        cbyt = {t: float(np.mean([r["control_by_target"][t] for r in rows])) for t in TG}
        excess = {t: byt[t] - cbyt[t] for t in TG}
        top = max(excess, key=excess.get)
        sl = [(r["same_loc"]["f"], r["other_loc"]["f"]) for r in rows if r["same_loc"]["f"] is not None and r["other_loc"]["f"] is not None]
        res = dict(feature=f, status="ok", config_hash=chash, n_clips=len(rows), effect=float(tot.mean()), control_effect=float(ct.mean()),
                   ratio=float(tot.mean() / ct.mean()) if ct.mean() > 0 else None, p_sign=sign_test(tot - ct),
                   frac_clips_f_larger=float((tot > ct).mean()), mean_delta_norm=float(np.mean([r["norm"] for r in rows])),
                   mean_control_delta_norm=float(np.mean([np.mean(r["control_norm"]) for r in rows])),
                   effect_trained_targets=float(np.mean([r["total_trained"] for r in rows])),
                   control_effect_trained_targets=float(np.mean([r["control_total_trained"] for r in rows])),
                   targets="every next token (padding excluded)", by_target=byt, control_by_target=cbyt, excess_by_target=excess, most_affected=top,
                   same_location=dict(n_clips=len(sl), same=float(np.mean([s_[0] for s_ in sl])) if sl else None,
                                      other=float(np.mean([s_[1] for s_ in sl])) if sl else None,
                                      p_sign=sign_test([s_[0] - s_[1] for s_ in sl]) if sl else None),
                   clips=rows)
        fp = A.adir(a.tag, "features", str(f), "label", "frozen.json")
        if os.path.exists(fp):
            pred = (json.load(open(fp))["description"].get("ablation_prediction") or {}).get("most_affected_prediction")
            res["predicted_most_affected"] = pred
            res["prediction_correct"] = (pred == top) if pred in TG else None
        json.dump(res, open(out, "w"), indent=1)
        log(f"feature {f}: {len(rows)} clips, effect {res['effect']:.3f} vs control {res['control_effect']:.3f}, p {res['p_sign']:.3g}, "
            f"most affected {top}, {time.time() - t0:.0f}s")
    log("done")


if __name__ == "__main__":
    main()
