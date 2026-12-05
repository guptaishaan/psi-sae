"""Recolouring experiment: change the colour of ONE RGB patch in the input and see whether the model's
prediction for the depth patch at the same location changes (GPU only, no SAE, no agents).

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.color.recolour --worker i --nworkers n [--clips 300] [--per_clip 4]
        -> runs/audit/recolour/w<i>of<n>.json

An RGB patch is a pointer followed by 4 codes; the FIRST code alone sets the patch's mean colour (the quantizer's
coarse head, see autointerp/planted.py). For a clearly coloured patch that has a depth patch at the same (x, y, t) later
in the clip, the first code is replaced by another first code seen in real data:
    opposite   a code whose hue is >= 150 degrees away, closest in brightness and saturation
    same       a different code of the same hue bin, closest in brightness and saturation (token-change control)
Everything else in the sequence is untouched (teacher forcing). Measured at the depth POINTER of a location, where
the model predicts that patch's first depth code:
    kl_match     KL(baseline || edited) at the depth patch of the edited location
    kl_near/far  the same at depth patches of the same frame time 1 patch away / further away
    d_disp       change of the expected disparity (nearness) of the predicted first depth code at the matched location
    d_ce         change of the loss on the true first depth code at the matched location
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from psi_sae.autointerp import clips as AC
from psi_sae.color import feature_tuning as CO
from psi_sae.autointerp import common as A
from psi_sae.autointerp import planted as PL
from psi_sae import config as C
from psi_sae import psi_model as M

SPLIT = "final_test"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def hue_dist(h1, h2):
    d = np.abs(h1 - h2) % 1.0
    return np.minimum(d, 1 - d) * 360


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--clips", type=int, default=300)
    ap.add_argument("--per_clip", type=int, default=4)
    ap.add_argument("--tag", default="m3e4s0", help="audit tag that holds planted/coarse_lut.npz")
    a = ap.parse_args()
    cfg, chash = C.load(); C.setup_ccwm(cfg)
    lut = dict(np.load(A.adir(a.tag, "planted", "coarse_lut.npz")))
    lut_bin, H, S_, V_ = CO.colour_bins(lut["rgb"])
    d = AC.load_split(SPLIT); samples, ptr = d["samples"], d["pointer_token"]
    order = np.random.default_rng(7).permutation(len(samples))

    # pool of first codes that occur in real clips (so a replacement is always a token the model has seen in that slot)
    seen = set()
    for ci in order[-400:]:
        v = PL.clip_values(samples[ci], ptr, lut)
        m = (v["slot"] == 1) & (v["mod"] == "rgb") & (v["pid"] >= 0)
        seen.update(v["tok"][m].tolist())
    pool = np.array(sorted(t for t in seen if 0 <= t < 65000 and 0 <= lut_bin[t] < 12))
    log(f"replacement pool: {len(pool)} chromatic first codes")
    pH, pS, pV, pB = H[pool], S_[pool], V_[pool], lut_bin[pool]

    def pick(tok, kind):
        dh = hue_dist(pH, H[tok])
        ok = (dh >= 150) if kind == "opposite" else ((pB == lut_bin[tok]) & (pool != tok))
        if not ok.any():
            return None
        cost = np.abs(pV - V_[tok]) + np.abs(pS - S_[tok]) + np.where(ok, 0, 1e9)
        return int(pool[cost.argmin()])

    model = M.load_model(cfg, "cuda")
    disp = torch.from_numpy(lut["disp"]).float().cuda()
    out, n_clips, t0 = [], 0, time.time()
    todo = [ci for k, ci in enumerate(order[:-400]) if k % a.nworkers == a.worker]
    for ci in todo:
        if n_clips >= a.clips // a.nworkers:
            break
        s = samples[ci]
        v = PL.clip_values(s, ptr, lut)
        key = (v["t"].astype(np.int64) << 20) | (v["y"].astype(np.int64) << 10) | v["x"].astype(np.int64)
        okf = v["first"] >= 0
        fb = np.where(okf, lut_bin[np.clip(v["first"], 0, 64999)], -1)
        src = np.flatnonzero((v["slot"] == 1) & (v["mod"] == "rgb") & (v["pid"] >= 0) & (fb >= 0) & (fb < 12))
        dptr = np.flatnonzero((v["slot"] == 0) & (v["mod"] == "depth") & (v["pid"] >= 0))
        if len(src) == 0 or len(dptr) < 20:
            continue
        T = len(v["tok"])
        nxt_ok = dptr + 1 < T
        dptr = dptr[nxt_ok]
        dpos = {int(k_): int(p) for k_, p in zip(key[dptr][::-1], dptr[::-1])}        # first depth pointer of each location
        cand = [int(r) for r in src if dpos.get(int(key[r]), -1) > r]
        if not cand:
            continue
        rng = np.random.default_rng(1000 + int(ci))
        cand = rng.permutation(cand)[:a.per_clip]
        seq, pos = s["seq"].cuda().long(), s["pos"].cuda().long()
        dp = torch.from_numpy(dptr).cuda()
        with torch.no_grad():
            lg0 = M.run_logits(model, seq, pos)[dp].float()
            lp0 = torch.log_softmax(lg0, -1); del lg0
        true1 = seq[dp + 1]
        for r in cand:
            tok = int(v["tok"][r])
            dm = dpos[int(key[r])]
            jm = int(np.flatnonzero(dptr == dm)[0])
            same_t = (v["t"][dptr] == v["t"][r]) & (dptr > r)
            dist = np.sqrt((v["x"][dptr] - v["x"][r]).astype(float) ** 2 + (v["y"][dptr] - v["y"][r]).astype(float) ** 2)
            for kind in ("opposite", "same"):
                new = pick(tok, kind)
                if new is None:
                    continue
                seq2 = seq.clone(); seq2[r] = new
                with torch.no_grad():
                    lp1 = torch.log_softmax(M.run_logits(model, seq2, pos)[dp].float(), -1)
                    kl = (lp0.exp() * (lp0 - lp1)).sum(-1).cpu().numpy()
                    p0, p1 = lp0[jm, :65000].exp(), lp1[jm, :65000].exp()
                    e0, e1 = float((p0 * disp).sum() / p0.sum()), float((p1 * disp).sum() / p1.sum())
                    dce = float(lp0[jm, true1[jm]] - lp1[jm, true1[jm]])
                near = same_t & (dist > 0) & (dist <= 1.5); far = same_t & (dist > 3)
                later_other_t = (dptr > r) & (v["t"][dptr] != v["t"][r])
                out.append(dict(clip=int(ci), family=s["family"], pos=int(r), kind=kind, tok=tok, new=new,
                                hue=float(H[tok] * 360), new_hue=float(H[new] * 360), lum=float(V_[tok]), new_lum=float(V_[new]),
                                kl_match=float(kl[jm]), kl_near=float(kl[near].mean()) if near.any() else None,
                                kl_far=float(kl[far].mean()) if far.any() else None, n_far=int(far.sum()),
                                kl_other_t=float(kl[later_other_t].mean()) if later_other_t.any() else None,
                                disp0=e0, d_disp=e1 - e0, d_ce=dce, gap=int(dm - r)))
        n_clips += 1
        if n_clips % 5 == 0:
            log(f"{n_clips} clips, {len(out)} edits, {(time.time() - t0) / n_clips:.1f}s per clip")
            os.makedirs(os.path.join(A.AUDIT, "recolour"), exist_ok=True)
            json.dump(dict(config_hash=chash, rows=out), open(os.path.join(A.AUDIT, "recolour", f"w{a.worker}of{a.nworkers}.json"), "w"), default=float)
    os.makedirs(os.path.join(A.AUDIT, "recolour"), exist_ok=True)
    json.dump(dict(config_hash=chash, rows=out, done=True), open(os.path.join(A.AUDIT, "recolour", f"w{a.worker}of{a.nworkers}.json"), "w"), default=float)
    log(f"done: {n_clips} clips, {len(out)} edits")


if __name__ == "__main__":
    main()
