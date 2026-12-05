"""Sample real Psi sequences for one plan sequence family with the model's own training dataloader.

    python -m psi_sae.data.make_fixture --family geometry_prediction --n 10 --seed 0 --out runs/smoke/fixture

Each kept sequence stores seq / pos / tgt, the element table from the dataloader's allocation
record, the scene id (source basename) and the scene's split (seeded stable hash of the scene id).
Sequences that come with a non-causal attention-mask spec are skipped and counted.
"""
import argparse
import hashlib
import importlib
import os
import time

import yaml

from psi_sae import config as C


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def split_of(scene_id, splits, seed):
    """Stable hash of the scene id -> split name."""
    h = int(hashlib.sha256(f"{seed}:{scene_id}".encode()).hexdigest()[:15], 16) / float(16 ** 15)
    acc = 0.0
    for name, frac in splits:
        acc += frac
        if h < acc:
            return name
    return splits[-1][0]


def local_groups(cfg, names, max_paths=None):
    """Groups of the training config whose data are on local disk, with bucket paths remapped."""
    y = yaml.safe_load(open(cfg["env"]["train_yaml"]))
    out, report = [], []
    for g in y["dataset_groups"]:
        if g["name"] not in names:
            continue
        kept = []
        for dp in g["data_paths"]:
            new, ok = {}, True
            for k, p in dp.items():
                q = p
                for a, b in cfg["env"]["path_map"]:
                    if p.startswith(a):
                        q = b + p[len(a):]
                        break
                ok = ok and os.path.isdir(q)
                new[k] = q
            if ok:
                kept.append(new)
        report.append(dict(group=g["name"], weight=g.get("weight"), kept=len(kept),
                           dropped=len(g["data_paths"]) - len(kept)))
        if kept:
            g2 = dict(g, data_paths=kept[:max_paths] if max_paths else kept)
            if g["name"] in cfg["env"].get("group_weights", {}):
                g2["weight"] = cfg["env"]["group_weights"][g["name"]]
            out.append(g2)
    return y, out, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_paths", type=int, default=0)
    ap.add_argument("--part", type=int, default=-1)
    a = ap.parse_args()
    cfg, chash = C.load()
    C.setup_ccwm(cfg)
    import torch
    from ccwm.psi2.dataset import PSI2SequenceDataset

    y, groups, report = local_groups(cfg, cfg["env"]["families"][a.family], a.max_paths or None)
    log(a.family, report)
    if not groups:
        raise SystemExit(f"{a.family}: no group on local disk")
    mp, cn = y["model"]["config_class"].rsplit(".", 1)
    mc = getattr(importlib.import_module(mp), cn)()
    t0 = time.time()
    ds = PSI2SequenceDataset(model_config=mc, max_seq_len=cfg["env"]["max_seq_len"], debug=False,
                             shuffle_patches=bool(y["dataset"].get("shuffle_patches", True)), groups=groups)
    log(f"dataset built: len {len(ds)} in {time.time() - t0:.0f}s")

    import random
    import numpy as np
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    out, used, n_masked, n_fail, n_dup, tries, stale = [], set(), 0, 0, 0, 0, 0
    while len(out) < a.n and tries < 200 * a.n:
        tries += 1; stale += 1
        if stale > 5000:
            log(f"no new scene in 5000 tries: stopping at {len(out)}/{a.n}")
            break
        idx = int(torch.randint(0, len(ds), (1,), generator=gen))
        try:
            seq, pos, tgt, mask = ds[idx]
        except Exception as e:
            n_fail += 1
            if n_fail <= 3:
                log("sample failed:", repr(e)[:200])
            continue
        if mask is not None:
            n_masked += 1
            continue
        scene = str(getattr(ds, "_last_basename", ""))
        if not scene or scene in used:
            n_dup += 1
            continue
        used.add(scene); stale = 0
        if len(used) % 1000 == 0:
            log(f"{len(used)}/{a.n} masked {n_masked} failed {n_fail} dup {n_dup}")
        elems = [(e.name, e.modality_cls.__name__.lower(), int(e.start), int(e.end)) for e in ds._last_alloc_info]
        out.append(dict(seq=seq.to(torch.int32), pos=pos.to(torch.int16), tgt=tgt.to(torch.int32), elems=elems,
                        scene_id=scene, notation=str(getattr(ds, "_last_chosen_notation", "")), family=a.family,
                        dataset_index=idx, group=ds.groups[ds._last_chosen_group_idx].name,
                        split=split_of(scene, cfg["data"]["splits"], cfg["data"]["split_seed"])))
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"{a.family}.pt" if a.part < 0 else f"{a.family}.part{a.part}.pt")
    torch.save(dict(samples=out, family=a.family, report=report, seed=a.seed, config_hash=chash,
                    skipped=dict(masked=n_masked, failed=n_fail, duplicate_scene=n_dup), tries=tries,
                    pointer_token=int(mc.pointer_token)),
               fn + ".tmp")
    os.replace(fn + ".tmp", fn)
    log(f"saved {len(out)}/{a.n} masked {n_masked} failed {n_fail} dup {n_dup}")


if __name__ == "__main__":
    main()
