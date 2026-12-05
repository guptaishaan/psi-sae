"""Held-out clips for the audit, one file per split, plus the split-leakage check.

    python -m psi_sae.autointerp.clips            -> runs/audit/clips/<split>.pt  and  runs/audit/clips/leakage_report.json

Clips come from every pilot fixture chunk. A clip's split is fixed by a hash of its scene id. Scene ids
of some datasets carry a time window or chunk suffix (factory056_worker016_00018_00050000ms_00060000ms),
so two clips of ONE source video can have different scene ids and land in different splits. The audit
needs the split used to write a description, the split used to attack it and the split used to score it
to share no source video, so a clip is dropped from a later audit split when its SOURCE key already
occurs in an earlier one (order: feature_discovery, break_tests, label_validation, final_test).
"""
import collections
import json
import os
import re

import torch

from psi_sae import config as C
from psi_sae.data import collect as CP

SPLITS = ["feature_discovery", "break_tests", "label_validation", "final_test"]
OUT = os.path.join(C.RUNS, "audit", "clips")
SUFFIX = [re.compile(r"_\d+ms_\d+ms$"), re.compile(r"_chunk\d+of\d+$")]


def source_key(scene_id, group):
    s = scene_id
    for rx in SUFFIX:
        s = rx.sub("", s)
    return f"{group}|{s}"


def load_split(split):
    return torch.load(os.path.join(OUT, f"{split}.pt"), weights_only=False)


def main():
    cfg, chash = C.load()
    os.makedirs(OUT, exist_ok=True)
    seen, per, ptr = set(), collections.defaultdict(list), None
    train_sources, n_all = set(), 0
    for c in cfg["pilot"]["collect_order"]:
        for fn in CP.chunk_files(cfg, c):
            d = torch.load(fn, weights_only=False)
            ptr = d["pointer_token"]
            for s in d["samples"]:
                n_all += 1
                if s["scene_id"] in seen:
                    continue
                seen.add(s["scene_id"])
                s["source"] = source_key(s["scene_id"], s["group"])
                if s["split"] == "train":
                    train_sources.add(s["source"])
                elif s["split"] in SPLITS:
                    per[s["split"]].append(s)
            del d
            print(fn, {k: len(v) for k, v in per.items()}, flush=True)
    rep = dict(config_hash=chash, fixture_clips=n_all, unique_scenes=len(seen), splits={})
    used_sources, used_scenes = set(), set()
    for sp in SPLITS:
        keep, drop_src = [], 0
        own = set()
        for s in per[sp]:
            assert s["scene_id"] not in used_scenes
            if s["source"] in used_sources:
                drop_src += 1
                continue
            keep.append(s); own.add(s["source"])
        used_sources |= own
        used_scenes |= {s["scene_id"] for s in keep}
        for i, s in enumerate(keep):
            s["clip"] = i
        rep["splits"][sp] = dict(
            clips=len(keep), dropped_source_in_earlier_audit_split=drop_src, sources=len(own),
            sources_also_in_train=len(own & train_sources),
            by_family=dict(collections.Counter(s["family"] for s in keep)),
            by_group=dict(collections.Counter(s["group"] for s in keep)))
        torch.save(dict(samples=keep, pointer_token=ptr, split=sp, config_hash=chash), os.path.join(OUT, f"{sp}.pt"))
        print(sp, rep["splits"][sp], flush=True)
    # the check itself: no scene and no source in two audit splits
    sc = {sp: {s["scene_id"] for s in load_split(sp)["samples"]} for sp in SPLITS}
    so = {sp: {s["source"] for s in load_split(sp)["samples"]} for sp in SPLITS}
    ov = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            ov[f"{a}&{b}"] = dict(scenes=len(sc[a] & sc[b]), sources=len(so[a] & so[b]))
    rep["overlap"] = ov
    rep["pass"] = all(v["scenes"] == 0 and v["sources"] == 0 for v in ov.values())
    json.dump(rep, open(os.path.join(OUT, "leakage_report.json"), "w"), indent=1)
    print("leakage check pass:", rep["pass"], ov)


if __name__ == "__main__":
    main()
