"""Pilot collection: teacher-forced block residuals, any number of workers, start/stop any time.

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.data.collect --chunk 0 --name g3a

The fixture comes in chunks (runs/pilot/fixture/chunk{c}/{family}.pt). A chunk's clips are pooled,
scenes already present in the same or an earlier chunk are dropped, the rest are shuffled with the
pilot seed and cut into windows of `window_clips`; one window = one shard. A worker takes a window by
creating its claim file atomically, so workers can be added or removed without any coordination.
Stop file: runs/pilot/STOP (workers finish their current window and exit).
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


def chunk_files(cfg, c):
    """Fixture files of chunk c (one per family, or one per family part)."""
    ch = cfg["pilot"]["chunks"][c]
    d = os.path.join(C.RUNS, "pilot", "fixture", f"chunk{c}")
    out = []
    for fam in cfg["data"]["sequence_quotas"]:
        k = ch.get("parts", {}).get(fam, 0)
        out += [os.path.join(d, f"{fam}.pt")] if not k else [os.path.join(d, f"{fam}.part{i}.pt") for i in range(k)]
    return out


def chunk_clips(cfg, chunk):
    """Clips of one chunk in a fixed shuffled order; scenes of the chunks listed in its "after" removed."""
    seen, ptr, hashes = set(), None, []
    for c in cfg["pilot"]["chunks"][chunk]["after"]:
        for fn in chunk_files(cfg, c):
            d = torch.load(fn, weights_only=False)
            seen.update(s["scene_id"] for s in d["samples"]); hashes.append(d["config_hash"])
            del d
    clips = []
    for fn in chunk_files(cfg, chunk):
        d = torch.load(fn, weights_only=False)
        ptr = d["pointer_token"]; hashes.append(d["config_hash"]); clips += d["samples"]
        del d
    uniq = []
    for s in clips:
        if s["scene_id"] not in seen:
            seen.add(s["scene_id"]); uniq.append(s)
    order = np.random.default_rng(cfg["pilot"]["seed"] * 1000 + chunk).permutation(len(uniq))
    return [uniq[i] for i in order], ptr, len(clips) - len(uniq), sorted(set(hashes))


def claim(path):
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    # one worker per GPU: names are g<gpu>[_suffix]; leave if another worker with the same g<gpu> is alive
    import re, subprocess
    tag = a.name.split("_")[0]
    for ln in subprocess.run(["pgrep", "-af", "psi_sae.data.collect"], capture_output=True, text=True).stdout.splitlines():
        pid, cmd = ln.split(" ", 1)
        if int(pid) != os.getpid() and "python" in cmd.split(" ")[0] and re.search(rf"--name {tag}(_|\s|$)", cmd):
            log(f"another worker already runs on {tag} (pid {pid}); exiting"); return
    cfg, chash = C.load()
    C.setup_ccwm(cfg)
    st = cfg["pilot"]
    clips, ptr, ndup, fhash = chunk_clips(cfg, a.chunk)
    W = st["window_clips"]
    windows = [clips[i:i + W] for i in range(0, len(clips), W)]
    log(f"chunk {a.chunk}: {len(clips)} clips ({ndup} duplicate scenes dropped), {len(windows)} windows")
    base = os.path.join(C.RUNS, "pilot")
    cd = os.path.join(base, "claims"); os.makedirs(cd, exist_ok=True)
    sd = os.path.join(base, "shards", f"c{a.chunk}_{a.name}")
    model = M.load_model(cfg, "cuda")
    hook = M.ResidualHook(model, cfg["hook"]["block"])
    ck = os.path.join(C.RUNS, "checkpoint.sha256")
    SH.write_run_manifest(sd, dict(
        config_hash=chash, fixture_config_hashes=fhash, checkpoint=cfg["env"]["checkpoint"],
        checkpoint_digest=hashlib.sha256(open(ck, "rb").read()).hexdigest(), adapter=None,
        code_revision=M.code_revision(cfg), hook=dict(cfg["hook"], module_path=hook.module_path),
        seed=st["seed"], precision="bfloat16", execution_mode="teacher_forced", pointer_token=ptr,
        chunk=a.chunk, worker=a.name, n_windows=len(windows)))
    n, gid0 = 0, a.chunk * 100000
    for wi, w in enumerate(windows):
        if os.path.exists(os.path.join(base, "STOP")):
            log("STOP file found"); break
        if os.path.exists(os.path.join(cd, f"{gid0 + wi:07d}")):
            continue
        gid = a.chunk * 100000 + wi          # global window id = shard id
        if not claim(os.path.join(cd, f"{gid:07d}")):
            continue
        t0 = time.time()
        vec, index, rep = K.collect_window(model, hook, w, cfg, ptr, seed=st["seed"] * 100003 + gid, stop_early=True)
        index["window"] = np.int32(gid)
        SH.write_shard(sd, gid, vec, index)
        open(os.path.join(cd, f"{gid:07d}"), "w").write(a.name)
        n += 1
        log(f"window {gid}: {len(index)} rows in {time.time() - t0:.0f}s {rep['achieved_frac']}")
    else:
        open(os.path.join(cd, f"DONE_c{a.chunk}"), "w").write(a.name)      # no unclaimed window left in this chunk
    log(f"done, {n} windows")


if __name__ == "__main__":
    main()
