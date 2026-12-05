"""Activation shards: raw bfloat16 vectors + a joinable columnar index + an append-only manifest.

    <dir>/shard_00000.bf16.npy     int16 array [rows, D] holding the bfloat16 bit patterns (lossless)
    <dir>/shard_00000.parquet      one row per vector (position metadata, see data/sampling.py)
    <dir>/manifest.jsonl           one line per shard: file names, rows, sha256 of both files
    <dir>/run.json                 run-level manifest (config hash, checkpoint, hook, seed, ...)
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_run_manifest(d, run):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "run.json")
    if os.path.exists(p):
        raise FileExistsError(f"{p} exists: shard directories are immutable")
    json.dump(run, open(p, "w"), indent=1, sort_keys=True)


def write_shard(d, shard_id, vectors, index):
    """vectors: bfloat16 tensor [N, D]; index: DataFrame with N rows. Never overwrites."""
    assert vectors.dtype == torch.bfloat16 and vectors.ndim == 2 and len(index) == vectors.shape[0]
    stem = f"shard_{shard_id:05d}"
    fv, fi = os.path.join(d, stem + ".bf16.npy"), os.path.join(d, stem + ".parquet")
    if os.path.exists(fv) or os.path.exists(fi):
        raise FileExistsError(fv)
    index = index.reset_index(drop=True).copy()
    index["shard"] = shard_id
    index["row"] = np.arange(len(index), dtype=np.int32)
    np.save(fv, vectors.cpu().contiguous().view(torch.int16).numpy())
    index.to_parquet(fi, index=False)
    line = dict(shard=shard_id, vectors=os.path.basename(fv), index=os.path.basename(fi), rows=len(index),
                d=int(vectors.shape[1]), dtype="bfloat16-as-int16",
                sha256_vectors=sha256_file(fv), sha256_index=sha256_file(fi))
    with open(os.path.join(d, "manifest.jsonl"), "a") as f:
        f.write(json.dumps(line, sort_keys=True) + "\n")
    return line


def read_manifest(d):
    return [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl"))]


def read_shard(d, line, verify=True):
    fv, fi = os.path.join(d, line["vectors"]), os.path.join(d, line["index"])
    if verify:
        if sha256_file(fv) != line["sha256_vectors"] or sha256_file(fi) != line["sha256_index"]:
            raise RuntimeError(f"checksum mismatch in shard {line['shard']}")
    v = torch.from_numpy(np.load(fv)).view(torch.bfloat16)
    idx = pd.read_parquet(fi)
    if v.shape[0] != line["rows"] or len(idx) != line["rows"]:
        raise RuntimeError("row count mismatch")
    return v, idx
