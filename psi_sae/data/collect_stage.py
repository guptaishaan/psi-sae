"""Teacher-forced collection of block residuals for a stage, one worker per GPU.

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.data.collect_stage --stage normtest --worker i --nworkers n

Clips of all families are pooled, de-duplicated by scene, shuffled with the stage seed (so each
quota window mixes families), and cut into windows of `window_clips`; each window is one shard.
"""
import argparse
import hashlib
import os
import time

import numpy as np
import torch

from psi_sae import config as C
from psi_sae.data import sampling as K
from psi_sae import psi_model as M
from psi_sae.data import shards as SH


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_clips(cfg, chash, stage, check_hash=True):
    """All clips of a stage in a fixed shuffled order, unique scenes."""
    clips, ptr = [], None
    for fam in cfg["data"]["sequence_quotas"]:
        d = torch.load(os.path.join(C.RUNS, stage, "fixture", f"{fam}.pt"), weights_only=False)
        if check_hash and d["config_hash"] != chash:
            raise RuntimeError(f"{fam} fixture was built under another config hash")
        clips += d["samples"]; ptr = d["pointer_token"]
    seen, uniq = set(), []
    for s in clips:
        if s["scene_id"] not in seen:
            seen.add(s["scene_id"]); uniq.append(s)
    order = np.random.default_rng(cfg[stage]["seed"]).permutation(len(uniq))
    return [uniq[i] for i in order], ptr, len(clips) - len(uniq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    a = ap.parse_args()
    cfg, chash = C.load()
    C.setup_ccwm(cfg)
    st = cfg[a.stage]
    clips, ptr, ndup = load_clips(cfg, chash, a.stage)
    W = st["window_clips"]
    windows = [clips[i:i + W] for i in range(0, len(clips), W)]
    mine = [(wi, w) for wi, w in enumerate(windows) if wi % a.nworkers == a.worker]
    log(f"{len(clips)} clips ({ndup} duplicate scenes dropped), {len(windows)} windows, this worker {len(mine)}")
    model = M.load_model(cfg, "cuda")
    hook = M.ResidualHook(model, cfg["hook"]["block"])
    sd = os.path.join(C.RUNS, a.stage, "shards", f"w{a.worker}of{a.nworkers}")
    ck = os.path.join(C.RUNS, "checkpoint.sha256")
    SH.write_run_manifest(sd, dict(
        config_hash=chash, checkpoint=cfg["env"]["checkpoint"],
        checkpoint_digest=hashlib.sha256(open(ck, "rb").read()).hexdigest(), adapter=None,
        code_revision=M.code_revision(cfg), hook=dict(cfg["hook"], module_path=hook.module_path),
        seed=st["seed"], precision="bfloat16", execution_mode="teacher_forced", pointer_token=ptr,
        worker=a.worker, nworkers=a.nworkers, windows=[wi for wi, _ in mine]))
    reports = []
    for wi, w in mine:
        t0 = time.time()
        vec, index, rep = K.collect_window(model, hook, w, cfg, ptr, seed=st["seed"] * 100003 + wi)
        index["window"] = np.int32(wi)
        SH.write_shard(sd, wi, vec, index)
        rep["window"] = wi
        reports.append(rep)
        log(f"window {wi}: {len(index)} rows in {time.time() - t0:.0f}s {rep['achieved_frac']}")
    torch.save(reports, os.path.join(sd, "quota_reports.pt"))
    log("done")


if __name__ == "__main__":
    main()
