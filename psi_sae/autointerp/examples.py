"""Per-feature example sets: sampling (code only) and rendering (GPU, for the pictures).

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.autointerp.examples --tag <tag> --features 12 345 P1 ...   (or --list file.json)

For each feature, under runs/audit/<tag>/features/<id>/ :
    card/      45 examples from the DISCOVERY split for the two proposers (with heat panel and activations)
    break/     pools from the BREAK split for the tester: round1 + one pool per attack (12 each, blinded)
    score/     det_a, det_b (detection) and loc (localisation pairs) from the AUDIT-VALIDATION split (blinded)
    manifest.json   every example with its true activation (never copied into an agent's folder)
A scene (clip) is used at most once inside the scoring sets.
"""
import argparse
import json
import os
import time
import zlib

import numpy as np

from psi_sae.autointerp import cards as CD
from psi_sae.autointerp import clips as AC
from psi_sae.autointerp import common as A
from psi_sae.autointerp import gather as G

SPLITS = dict(card="feature_discovery", brk="break_tests", score="label_validation")
N_BREAK = 12
ATTACKS = ["weak", "neighbors", "same_clip", "other_modality", "random"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Data:
    def __init__(self, tag, planted=None):
        self.tag = tag
        self.samples, self.indexed, self.fir, self.ptr = {}, {}, {}, None
        for sp in set(SPLITS.values()):
            d = AC.load_split(sp)
            self.samples[sp], self.ptr = d["samples"], d["pointer_token"]
            ids = [np.load(fn)["clips"] for fn in A.block_files(tag, sp)]
            self.indexed[sp] = np.concatenate(ids)
        self.planted = planted                         # object with .of(split, id) for planted features
        p = A.adir(tag, "neighbors.json")
        self.neighbors = {int(k): v for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}
        self._ann = {}

    def real(self, split):
        """Firings of the real features, loaded on first use (planted-only runs never need them)."""
        if split not in self.fir:
            self.fir[split] = G.Firings(self.tag, split)
        return self.fir[split]

    def of(self, split, feat):
        if isinstance(feat, str):
            return self.planted.of(split, feat)
        return self.real(split).of(feat)

    def arrays(self, split, c):
        k = (split, int(c))
        if k not in self._ann:
            ann, valid, cat, role = A.ann_arrays(self.samples[split][int(c)], self.ptr)
            self._ann[k] = dict(valid=valid, cat=cat, x=ann.x.to_numpy(), y=ann.y.to_numpy(), t=ann.t.to_numpy(),
                                eidx=ann.elem_index.to_numpy(), slot=ann.code_slot.to_numpy(), pid=ann.patch_id.to_numpy())
            if len(self._ann) > 4000:
                self._ann.pop(next(iter(self._ann)))
        return self._ann[k]


class Sampler:
    """Draws examples of one feature in one split. An example is dict(split, clip, pos, act, kind)."""

    def __init__(self, data, split, feat, rng):
        self.d, self.split, self.feat, self.rng = data, split, feat, rng
        self.c, self.p, self.a = data.of(split, feat)
        self.clips = np.unique(self.c)
        self.by_clip = {}
        order = np.argsort(self.c, kind="stable")
        u, start = np.unique(self.c[order], return_index=True)
        for cl, lo, hi in zip(u, start, np.r_[start[1:], len(order)]):
            self.by_clip[int(cl)] = order[lo:hi]
        self.fire_clip = set(self.by_clip)
        self.q25, self.q95 = (np.quantile(self.a, [0.25, 0.95]) if len(self.a) else (0.0, 0.0))
        self.no_fire = np.asarray([c for c in data.indexed[split] if int(c) not in self.fire_clip])
        self._sub = None

    def ex(self, i, kind):
        return dict(split=self.split, clip=int(self.c[i]), pos=int(self.p[i]), act=float(self.a[i]), kind=kind)

    def cat_of(self, e):
        return int(self.d.arrays(self.split, e["clip"])["cat"][e["pos"]])

    def masks(self):
        a = self.a
        top = a >= self.q95
        weak = (a <= self.q25) & ~top
        return {"top": top, "weak": weak, "middle": ~top & ~weak, "any": np.ones(len(a), bool)}

    def subsample(self):
        """Token category of a subsample of the firings (the 300 strongest + 1500 random), for balanced draws."""
        if self._sub is None:
            n = len(self.a)
            idx = np.unique(np.r_[np.argsort(-self.a)[:300], self.rng.choice(n, size=min(1500, n), replace=False)]) if n else np.zeros(0, int)
            cat = np.array([self.d.arrays(self.split, int(self.c[i]))["cat"][self.p[i]] for i in idx], dtype=np.int64)
            share = np.bincount(cat, minlength=len(A.CATS)) / max(1, len(cat))
            self._sub = (idx, cat, [int(k) for k in np.flatnonzero(share >= 0.03)])
        return self._sub

    def take(self, idx, n, used, per_clip, order=None):
        out = []
        for i in (self.rng.permutation(idx) if order is None else order):
            if len(out) >= n:
                break
            cl = int(self.c[i])
            if used.get(cl, 0) < per_clip:
                out.append(int(i)); used[cl] = used.get(cl, 0) + 1
        return out

    def firing(self, band, n, used, per_clip=1):
        """n firings from an amplitude band: top (>= Q95), middle, weak (<= Q25), any, strongest.
        Half are drawn uniformly, half balanced over the token categories that hold >= 3% of the firings, so
        that the less common side of a cross-modal feature (e.g. its depth tokens) is always shown."""
        if not len(self.a) or n <= 0:
            return []
        sub, scat, major = self.subsample()
        if band == "strongest":
            order = np.argsort(-self.a)
            pool = np.arange(len(self.a))
        else:
            order = None
            pool = np.flatnonzero(self.masks()[band])
        n_bal = n // 2 if len(major) > 1 else 0
        out = []
        if n_bal:
            in_pool = np.isin(sub, pool)
            per_cat = {k: sub[in_pool & (scat == k)] for k in major}
            if band == "strongest":
                per_cat = {k: v[np.argsort(-self.a[v])] for k, v in per_cat.items()}
            else:
                per_cat = {k: self.rng.permutation(v) for k, v in per_cat.items()}
            ptr = {k: 0 for k in major}
            stuck = 0
            while len(out) < n_bal and stuck < len(major):
                stuck = 0
                for k in major:
                    if len(out) >= n_bal:
                        break
                    v = per_cat[k]
                    while ptr[k] < len(v) and (used.get(int(self.c[v[ptr[k]]]), 0) >= per_clip or int(v[ptr[k]]) in out):
                        ptr[k] += 1
                    if ptr[k] < len(v):
                        i = int(v[ptr[k]]); out.append(i); used[int(self.c[i])] = used.get(int(self.c[i]), 0) + 1; ptr[k] += 1
                    else:
                        stuck += 1
        rest = self.take(pool[~np.isin(pool, out)] if order is None else pool, n - len(out), used, per_clip,
                         order=None if order is None else [i for i in order if i not in out])
        out += rest
        return [self.ex(i, "top" if band == "strongest" else self.band(self.a[i])) for i in out]

    def band(self, v):
        return "top" if v >= self.q95 else ("weak" if v <= self.q25 else "middle")

    def scene_firing(self, clip, how, want_cat=None):
        idx = self.by_clip[int(clip)]
        if want_cat is not None:
            cats = self.d.arrays(self.split, int(clip))["cat"][self.p[idx].astype(np.int64)]
            if (cats == want_cat).any():
                idx = idx[cats == want_cat]
        i = idx[np.argmax(self.a[idx])] if how == "max" else self.rng.choice(idx)
        return self.ex(int(i), self.band(self.a[i]))

    def zero_in_clip(self, clip, cat, kind, elem=None, exclude_patch=None):
        ar = self.d.arrays(self.split, clip)
        ok = ar["valid"] & (ar["cat"] == cat)
        if int(clip) in self.by_clip:
            ok[self.p[self.by_clip[int(clip)]].astype(np.int64)] = False
            if exclude_patch is not None:                       # also keep away from patches where it fires
                fp = set(ar["pid"][self.p[self.by_clip[int(clip)]].astype(np.int64)].tolist()) - {-1}
                if fp:
                    ok &= ~np.isin(ar["pid"], list(fp))
        if elem is not None:
            ok &= ar["eidx"] == elem
        idx = np.flatnonzero(ok)
        if not len(idx):
            return None
        return dict(split=self.split, clip=int(clip), pos=int(self.rng.choice(idx)), act=0.0, kind=kind)

    def zero_other_clip(self, cat, used, kind="inactive_other_clip"):
        # clips where the feature never fires; if it fires in (nearly) every clip, any clip not used yet
        pool = self.no_fire if len(self.no_fire) >= 100 else self.d.indexed[self.split]
        for c in self.rng.permutation(pool)[:80]:
            if used.get(int(c), 0):
                continue
            e = self.zero_in_clip(int(c), cat, kind)
            if e:
                used[int(c)] = 1
                return e
        return None

    def zero_same_clip(self, used, kind="inactive_same_clip", cat=None, clips=None, same_elem=True):
        """Non-firing token of a clip where the feature fires elsewhere, same category (and element) as a firing there."""
        pool = self.clips if clips is None else clips
        for c in self.rng.permutation(pool)[:60]:
            if used.get(int(c), 0):
                continue
            i = self.rng.choice(self.by_clip[int(c)])
            ar = self.d.arrays(self.split, int(c))
            k = int(ar["cat"][self.p[i]]) if cat is None else cat
            e = self.zero_in_clip(int(c), k, kind, elem=int(ar["eidx"][self.p[i]]) if same_elem else None, exclude_patch=True)
            if e:
                used[int(c)] = 1
                e["paired_firing"] = self.ex(int(i), self.band(self.a[i]))
                return e
        return None

    def neighbor_only(self, used, kind="neighbor_fires"):
        """Token where a decoder-neighbour feature fires and this feature does not."""
        nb = self.d.neighbors.get(self.feat, []) if not isinstance(self.feat, str) else []
        for j in self.rng.permutation(len(nb))[:32] if nb else []:
            nf = nb[int(j)][0]
            try:
                c, p, a = self.d.real(self.split).of(nf)
            except KeyError:
                continue
            if not len(c):
                continue
            strong = np.flatnonzero(a >= np.median(a))
            for i in self.rng.permutation(strong)[:40]:
                cl = int(c[i])
                if used.get(cl, 0):
                    continue
                if cl in self.by_clip and int(p[i]) in set(self.p[self.by_clip[cl]].tolist()):
                    continue
                used[cl] = 1
                return dict(split=self.split, clip=cl, pos=int(p[i]), act=0.0, kind=kind, neighbor=int(nf), neighbor_cos=nb[int(j)][1])
        return None

    def other_modality(self, used, kind="other_modality"):
        """The token at the same patch location in another modality of a clip where the feature fires (truth looked up)."""
        for i in self.rng.permutation(len(self.c))[:200]:
            cl = int(self.c[i])
            if used.get(cl, 0):
                continue
            ar = self.d.arrays(self.split, cl)
            p = int(self.p[i])
            if ar["pid"][p] < 0:
                continue
            want_ptr = ar["slot"][p] == 0
            same = (ar["x"] == ar["x"][p]) & (ar["y"] == ar["y"][p]) & (ar["t"] == ar["t"][p]) & (ar["pid"] >= 0) & \
                   (ar["eidx"] != ar["eidx"][p]) & ((ar["slot"] == 0) if want_ptr else (ar["slot"] == 1))
            idx = np.flatnonzero(same)
            if not len(idx):
                continue
            q = int(self.rng.choice(idx))
            fi = self.by_clip[cl]
            hit = fi[self.p[fi] == q]
            used[cl] = 1
            return dict(split=self.split, clip=cl, pos=q, act=float(self.a[hit[0]]) if len(hit) else 0.0, kind=kind)
        return None

    def cats_of_firings(self, n):
        i = self.rng.choice(len(self.c), size=n)
        return [int(self.d.arrays(self.split, int(self.c[j]))["cat"][self.p[j]]) for j in i]


def stats_text(data, s, rng, n=400):
    """Facts about where the feature fires (a random sample of its firings in the break split), for the tester."""
    if not len(s.c):
        return "(the feature does not fire on these clips)"
    idx = rng.choice(len(s.c), size=min(n, len(s.c)), replace=False)
    cats, reg, fam = {}, {}, {}
    for i in idx:
        cl, p = int(s.c[i]), int(s.p[i])
        ar = data.arrays(s.split, cl)
        k = A.CATS[int(ar["cat"][p])]
        cats[k] = cats.get(k, 0) + 1
        f = data.samples[s.split][cl]["family"]
        fam[f] = fam.get(f, 0) + 1
        if ar["pid"][p] >= 0:
            vis = ar["pid"] >= 0
            w, h = int(ar["x"][vis].max()) + 1, int(ar["y"][vis].max()) + 1
            r = f"{['top', 'middle', 'bottom'][min(2, int(3 * ar['y'][p] / h))]}-{['left', 'centre', 'right'][min(2, int(3 * ar['x'][p] / w))]}"
            reg[r] = reg.get(r, 0) + 1
    pct = lambda d: ", ".join(f"{k} {100 * v / sum(d.values()):.0f}%" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))
    return (f"It fires in {len(s.clips)} of {len(data.indexed[s.split])} clips; in a clip where it fires, it fires on a median of "
            f"{int(np.median([len(v) for v in s.by_clip.values()]))} tokens.\n"
            f"Share of its firings by token type (modality_content or modality_pointer): {pct(cats)}\n"
            f"Share of its patch firings by image region: {pct(reg) if reg else 'n/a (no patch tokens)'}\n"
            f"Share of its firings by task family: {pct(fam)}")


def fill(target, makers):
    """Call makers in turn until `target` examples exist (a maker returns an example or None)."""
    out, miss = [], 0
    while len(out) < target and miss < 4 * len(makers) + 8:
        for mk in makers:
            if len(out) >= target:
                break
            e = mk()
            if e is None:
                miss += 1
            else:
                out.append(e)
    return out


def build_sets(data, feat, seed):
    """All example sets of one feature (no pictures). Returns a manifest dict."""
    rng = np.random.default_rng([seed, zlib.crc32(str(feat).encode())])
    man = dict(feature=feat, sets={}, info={})
    # ---------------- card (discovery)
    s = Sampler(data, SPLITS["card"], feat, rng)
    amax = float(s.a.max()) if len(s.a) else 1.0
    man["info"].update(amax_discovery=amax, q25=float(s.q25), q95=float(s.q95),
                       scenes={k: int(len(np.unique(data.of(sp, feat)[0]))) for k, sp in SPLITS.items()})
    used = {}
    card = s.firing("strongest", 10, used) + s.firing("top", 5, used, per_clip=2) + s.firing("middle", 10, used, per_clip=2) + \
        s.firing("weak", 10, used, per_clip=2)
    card += s.firing("any", 35 - len(card), used, per_clip=2)      # a band can be empty (e.g. constant activation): top up
    cats = s.cats_of_firings(10) if len(s.c) else []
    u2 = {}
    card += fill(5, [lambda: s.zero_other_clip(cats[rng.integers(len(cats))], u2)]) if cats else []
    card += fill(5, [lambda: s.zero_same_clip(u2)]) if cats else []
    man["sets"]["card"] = card
    # ---------------- break pools
    b = Sampler(data, SPLITS["brk"], feat, rng)
    bc = b.cats_of_firings(40) if len(b.c) else [0]
    used = {}
    rc = lambda: bc[rng.integers(len(bc))]
    nbr = lambda: b.neighbor_only(used) or b.zero_same_clip(used)
    pools = {}
    r1 = b.firing("top", 2, used) + b.firing("middle", 2, used) + b.firing("weak", 2, used)
    r1 += b.firing("any", 6 - len(r1), used)
    pools["round1"] = r1 + fill(2, [nbr]) + fill(2, [lambda: b.zero_same_clip(used)]) + fill(2, [lambda: b.zero_other_clip(rc(), used)])
    wk = b.firing("weak", 6, used)
    wk += b.firing("any", 6 - len(wk), used)
    pools["weak"] = wk + fill(3, [lambda: b.zero_same_clip(used)]) + fill(3, [lambda: b.zero_other_clip(rc(), used)])
    pools["neighbors"] = b.firing("any", 6, used) + fill(6, [nbr])
    pools["same_clip"] = b.firing("any", 6, used) + fill(6, [lambda: b.zero_same_clip(used)])
    om = fill(8, [lambda: b.other_modality(used)])
    pools["other_modality"] = om + b.firing("any", N_BREAK - len(om), used) if len(om) >= 4 else []
    rnd_cat = lambda: int(rng.choice([c for c in range(len(A.CATS))]))
    pools["random"] = b.firing("any", 6, used) + fill(6, [lambda: b.zero_other_clip(rnd_cat(), used)])
    for k, v in pools.items():
        man["sets"][f"break_{k}"] = [v[i] for i in rng.permutation(len(v))]
    man["info"]["stats_text"] = stats_text(data, b, rng)
    # ---------------- scoring (audit validation): every scene at most once
    v = Sampler(data, SPLITS["score"], feat, rng)
    n_scenes = len(v.clips)
    n_det = min(40, n_scenes)
    n_loc = min(20, max(0, n_scenes - n_det - 10))
    # detection positives: half from scenes chosen so that every token category holding >= 3% of the firings is
    # covered (round-robin over categories), half from random scenes (alternating strongest / random firing)
    pos, taken = [], set()
    if n_scenes:
        sub, scat, major = v.subsample()
        if len(major) > 1:
            per_cat = {k: rng.permutation(sub[scat == k]) for k in major}
            ptr = {k: 0 for k in major}
            stuck = 0
            while len(pos) < n_det // 2 and stuck < len(major):
                stuck = 0
                for k in major:
                    if len(pos) >= n_det // 2:
                        break
                    q = per_cat[k]
                    while ptr[k] < len(q) and int(v.c[q[ptr[k]]]) in taken:
                        ptr[k] += 1
                    if ptr[k] < len(q):
                        i = int(q[ptr[k]]); taken.add(int(v.c[i])); pos.append(v.ex(i, v.band(v.a[i])))
                    else:
                        stuck += 1
    rest = [c for c in rng.permutation(v.clips) if int(c) not in taken]
    for i, c in enumerate(rest[:n_det - len(pos)]):
        pos.append(v.scene_firing(c, "max" if i % 2 else "random")); taken.add(int(c))
    rest = [c for c in rest if int(c) not in taken]
    loc_sc, rest_sc = np.asarray(rest[:n_loc], dtype=np.int64), np.asarray(rest[n_loc:], dtype=np.int64)
    used = {int(c): 1 for c in list(taken) + list(loc_sc)}
    vc = [v.cat_of(e) for e in pos] or [0]
    rc = lambda: vc[rng.integers(len(vc))]
    n_neg = len(pos)
    neg = fill(n_neg // 2, [lambda: v.zero_other_clip(rc(), used, "neg_easy")])
    neg += fill(n_neg // 4, [lambda: v.neighbor_only(used, "neg_neighbor")])
    neg += fill(n_neg - len(neg), [lambda: v.zero_same_clip(used, "neg_same_clip", clips=rest_sc) if len(rest_sc) else None,
                                   lambda: v.neighbor_only(used, "neg_neighbor"),
                                   lambda: v.zero_other_clip(rc(), used, "neg_easy")])
    det = pos + neg
    det = [det[i] for i in rng.permutation(len(det))]
    man["sets"]["score_det_a"], man["sets"]["score_det_b"] = det[::2], det[1::2]
    loc = []
    for c in loc_sc:
        e = v.scene_firing(c, "max")
        ar = data.arrays(v.split, int(c))
        z = v.zero_in_clip(int(c), int(ar["cat"][e["pos"]]), "loc_negative", elem=int(ar["eidx"][e["pos"]]), exclude_patch=True)
        if z:
            e["kind"] = "loc_positive"; e["pair"] = int(c); z["pair"] = int(c)
            loc += [e, z]
    man["sets"]["score_loc"] = [loc[i] for i in rng.permutation(len(loc))]
    man["info"]["n_det_pos"], man["info"]["n_det_neg"], man["info"]["n_loc_pairs"] = len(pos), len(neg), len(loc) // 2
    return man


def render_sets(data, man, renderer, out, views):
    """Pictures and public metadata of every example. Adds 'file' and 'meta' to each example."""
    feat = man["feature"]
    amax = man["info"]["amax_discovery"]
    heat_cache = {}

    def heat(split, clip):
        k = (split, clip)
        if k not in heat_cache:
            c, p, a = data.of(split, feat)
            m = c == clip
            heat_cache[k] = {int(pp): float(aa) for pp, aa in zip(p[m], a[m])}
        return heat_cache[k]

    for name, exs in man["sets"].items():
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        for i, e in enumerate(exs):
            k = (e["split"], e["clip"])
            if k not in views:
                views[k] = CD.ClipView(renderer, data.samples[e["split"]][e["clip"]], data.ptr)
                if len(views) > 48:
                    views.pop(next(iter(views)))
            view = views[k]
            show_heat = name == "card" and e["act"] > 0
            img = CD.render(view, e["pos"], heat=heat(*k) if show_heat else None)
            e["file"] = f"{i + 1:02d}.png"
            img.save(os.path.join(d, e["file"]), optimize=True)
            e["meta"] = view.meta(e["pos"])
            e["rel"] = round(e["act"] / amax, 4) if amax > 0 else 0.0
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features", nargs="*", default=[])
    ap.add_argument("--list", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    from psi_sae import config as C
    cfg, _ = C.load(); C.setup_ccwm(cfg)
    from psi_sae.autointerp import render as R
    feats = list(a.features) + (json.load(open(a.list)) if a.list else [])
    feats = [f if str(f).startswith("P") else int(f) for f in feats]
    planted = None
    if a.planted or any(isinstance(f, str) for f in feats):
        from psi_sae.autointerp import planted as PL
        planted = PL.Planted(a.tag)
    data = Data(a.tag, planted)
    renderer = R.Renderer("cuda")
    views = {}
    for f in feats:
        out = A.adir(a.tag, "features", str(f))
        os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "manifest.json")):
            continue
        try:
            os.close(os.open(os.path.join(out, "claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t0 = time.time()
        man = build_sets(data, f, a.seed)
        man = render_sets(data, man, renderer, out, views)
        json.dump(man, open(os.path.join(out, "manifest.json.tmp"), "w"), indent=1)
        os.replace(os.path.join(out, "manifest.json.tmp"), os.path.join(out, "manifest.json"))
        log(f"feature {f}: {sum(len(v) for v in man['sets'].values())} examples, {man['info']}, {time.time() - t0:.0f}s")
    log("done")


if __name__ == "__main__":
    main()
