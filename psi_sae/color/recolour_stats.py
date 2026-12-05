"""Statistics of the recolouring experiment.

    python -m psi_sae.color.recolour_stats        reads runs/audit/recolour/w*.json written by color/recolour.py

Every recoloured RGB patch has two edits: its first code swapped for one of the OPPOSITE hue, and for another code
of the SAME hue bin (control for "a token changed"). The effect is the KL divergence between the model's original
and new prediction of the first depth code at the same location. One-sided sign tests over patches.
"""
import glob
import json
import os

import numpy as np
from scipy.stats import binomtest

from psi_sae.autointerp import common as A


def sign_test(d):
    d = np.asarray(d, float); d = d[np.isfinite(d) & (d != 0)]
    k = int((d > 0).sum())
    return k, len(d), binomtest(k, len(d), 0.5).pvalue if len(d) else 1.0


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(A.AUDIT, "recolour", "w*.json"))):
        rows += json.load(open(f))["rows"]
    by = {}
    for r in rows:
        by.setdefault((r["clip"], r["pos"]), {})[r["kind"]] = r
    pairs = [v for v in by.values() if "opposite" in v and "same" in v]
    print(f"clips {len({r['clip'] for r in rows})}, recoloured patches {len(by)}, with both edits {len(pairs)}")
    g = lambda kind, k: np.array([np.nan if v[kind][k] is None else v[kind][k] for v in pairs], float)
    for kind in ("opposite", "same"):
        dh = np.abs(g(kind, "hue") - g(kind, "new_hue")); dh = np.minimum(dh, 360 - dh)
        print(f"\n{kind}-hue swap: hue moved by a median of {np.median(dh):.0f} deg, brightness by {np.median(np.abs(g(kind, 'lum') - g(kind, 'new_lum'))):.3f}")
        for k, name in (("kl_match", "same location"), ("kl_near", "1 patch away"), ("kl_far", "> 3 patches away"), ("kl_other_t", "other frame time")):
            print(f"   KL at depth patches, {name:18s} median {np.nanmedian(g(kind, k)):.4f} nats")
    o, s, far = g("opposite", "kl_match"), g("same", "kl_match"), g("opposite", "kl_far")
    print("\nopposite > same hue, at the same location: %d of %d patches (p = %.1g); ratio of medians %.1f" % (*sign_test(o - s), np.median(o) / np.median(s)))
    print("opposite hue: same location > far locations: %d of %d (p = %.1g); ratio of medians %.1f" % (*sign_test(o - far), np.nanmedian(o) / np.nanmedian(far)))


if __name__ == "__main__":
    main()
