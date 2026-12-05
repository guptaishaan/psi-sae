"""Stage 6: geometry checks against MEASURED depth and flow (code only, no agent, no generated flow).

    python -m psi_sae.autointerp.geometry --tag <tag> --features 12 345 ...     -> runs/audit/<tag>/geometry/<id>.json

For every patch location (x, y, t) of a clip the measured values are read from the clip's own depth and
flow tokens (coarse per-patch value of the quantizer: normalised disparity, flow magnitude). For a feature,
all patch tokens of the token categories it fires on, in audit-validation clips where it fires, are split
into firing / not firing, and for each geometric variable the AUC is computed (0.5 = unrelated):
    near    disparity at the token's location (higher = nearer)          far = 1 - near
    moving  flow magnitude at the token's location                        static = 1 - moving
    depth_edge   largest disparity difference to the 4 neighbouring patches that are present
The frozen description's geometry_claim (near / far / moving / static / depth_edge) PASSES when the AUC of
that variable is >= 0.65. motion_direction and camera_motion claims are reported as "not checked".
The four AUCs are reported for every feature, whatever its claim.
"""
import argparse
import json
import os

import numpy as np

from psi_sae.autointerp import clips as AC
from psi_sae.autointerp import common as A
from psi_sae.autointerp import gather as G
from psi_sae.autointerp import planted as PL
from psi_sae.autointerp import score as SC

SPLIT = "label_validation"
PASS_AUC = 0.65


def location_maps(v):
    """dict (x, y, t) -> disparity, flow magnitude, from the clip's depth / flow patches (first code of each patch)."""
    first = (v["slot"] == 1) & (v["pid"] >= 0)
    disp, fmag = {}, {}
    for i in np.flatnonzero(first & (v["mod"] == "depth")):
        disp.setdefault((int(v["x"][i]), int(v["y"][i]), int(v["t"][i])), float(v["disp"][i]))
    for i in np.flatnonzero(first & (v["mod"] == "flow")):
        fmag.setdefault((int(v["x"][i]), int(v["y"][i]), int(v["t"][i])), float(v["fmag"][i]))
    return disp, fmag


def feature_geometry(tag, fid, data_of, samples, ptr, lut, max_clips=150, seed=0):
    c, p, a = data_of(SPLIT, fid)
    rng = np.random.default_rng(seed)
    clips = np.unique(c)
    clips = rng.permutation(clips)[:max_clips]
    Y, D, M, E = [], [], [], []
    for cl in clips:
        v = PL.clip_values(samples[int(cl)], ptr, lut)
        disp, fmag = location_maps(v)
        fire = np.zeros(len(v["tok"]), bool)
        fire[p[c == cl].astype(np.int64)] = True
        cats = set(v["cat"][fire].tolist())
        cand = np.flatnonzero(v["valid"] & (v["pid"] >= 0) & np.isin(v["cat"], list(cats)))
        for i in cand:
            k = (int(v["x"][i]), int(v["y"][i]), int(v["t"][i]))
            d = disp.get(k, np.nan)
            nb = [disp.get((k[0] + dx, k[1] + dy, k[2]), np.nan) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            e = np.nanmax(np.abs(np.asarray(nb) - d)) if not np.isnan(d) and not np.all(np.isnan(nb)) else np.nan
            Y.append(fire[i]); D.append(d); M.append(fmag.get(k, np.nan)); E.append(e)
    Y = np.asarray(Y, bool)
    out = dict(feature=fid, n_clips=int(len(clips)), n_tokens=int(len(Y)), n_firing=int(Y.sum()), auc={})
    for name, x in (("near", D), ("moving", M), ("depth_edge", E)):
        x = np.asarray(x, float); ok = ~np.isnan(x)
        n_pos, n_neg = int((Y & ok).sum()), int((~Y & ok).sum())
        out["auc"][name] = dict(auc=SC.auc(Y[ok], x[ok]) if n_pos >= 30 and n_neg >= 30 else None, n_firing=n_pos, n_not=n_neg)
    for name, src in (("far", "near"), ("static", "moving")):
        v_ = out["auc"][src]["auc"]
        out["auc"][name] = dict(auc=None if v_ is None else 1 - v_, n_firing=out["auc"][src]["n_firing"], n_not=out["auc"][src]["n_not"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features", nargs="*", default=[])
    ap.add_argument("--list", default="")
    a = ap.parse_args()
    feats = list(a.features) + (json.load(open(a.list)) if a.list else [])
    feats = [f if str(f).startswith("P") else int(f) for f in feats]
    lut = dict(np.load(A.adir(a.tag, "planted", "coarse_lut.npz")))
    d = AC.load_split(SPLIT)
    fr = G.Firings(a.tag, SPLIT) if any(not isinstance(f, str) for f in feats) else None
    planted = PL.Planted(a.tag)
    of = lambda sp, f: planted.of(sp, f) if isinstance(f, str) else fr.of(f)
    os.makedirs(A.adir(a.tag, "geometry"), exist_ok=True)
    for f in feats:
        out = A.adir(a.tag, "geometry", f"{f}.json")
        if os.path.exists(out):
            continue
        r = feature_geometry(a.tag, f, of, d["samples"], d["pointer_token"], lut)
        fp = A.adir(a.tag, "features", str(f), "label", "frozen.json")
        if os.path.exists(fp):
            claim = json.load(open(fp))["description"].get("geometry_claim", "none")
            r["claim"] = claim
            if claim in r["auc"]:
                v = r["auc"][claim]["auc"]
                r["claim_status"] = "insufficient_evidence" if v is None else ("pass" if v >= PASS_AUC else "fail")
            else:
                r["claim_status"] = "no_claim" if claim in ("none", None, "") else "not_checked"
        json.dump(r, open(out, "w"), indent=1)
        print(f, r.get("claim"), r.get("claim_status"), {k: (None if v["auc"] is None else round(v["auc"], 3)) for k, v in r["auc"].items()}, flush=True)


if __name__ == "__main__":
    main()
