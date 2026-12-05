"""Reading the pilot shards for SAE training and evaluation.

Shards are listed in shard-id order (the id is the global window id), so `max_shards=n` is the same
prefix for every run that asks for it. Training rows are the rows whose scene split is "train".
"""
import glob
import os
import queue
import threading

import numpy as np
import pandas as pd
import torch

from psi_sae import config as C
from psi_sae.data import sampling as K
from psi_sae.data import shards as SH

ROLES = K.ROLES
ROLE_ID = {r: i for i, r in enumerate(ROLES)}


def list_shards(stage="pilot", max_shards=None, shard_list=None):
    """shard_list: path of a json list of shard ids (the frozen pilot list); only those shards are used."""
    out = []
    for d in sorted(glob.glob(os.path.join(C.RUNS, stage, "shards", "*"))):
        if os.path.exists(os.path.join(d, "manifest.jsonl")):
            out += [(int(l["shard"]), d, l) for l in SH.read_manifest(d)]
    out.sort(key=lambda t: t[0])
    assert len({t[0] for t in out}) == len(out), "duplicate shard ids"
    if shard_list:
        import json
        keep = set(json.load(open(shard_list)))
        out = [t for t in out if t[0] in keep]
        assert len(out) == len(keep), f"shard list names {len(keep)} shards, {len(out)} found"
    return out[:max_shards] if max_shards else out


def shard_meta(sh):
    """(role id int8, split name array) of one shard, from the index only."""
    idx = pd.read_parquet(os.path.join(sh[1], sh[2]["index"]), columns=["in_role", "split"])
    return idx.in_role.map(ROLE_ID).to_numpy().astype(np.int8), idx.split.to_numpy()


def load_rows(shs, split, max_rows=None, verify=False, spread=True):
    """Rows of the given split(s) -> (vectors bf16 [N, D], role id int64 [N], index).
    With max_rows and spread=True the rows are taken evenly from ALL shards (evenly spaced inside each
    shard), so a small sample still covers many scenes; spread=False fills from the first shards.
    Only the needed rows are read (memory map)."""
    splits = [split] if isinstance(split, str) else list(split)
    per = int(np.ceil(max_rows / len(shs))) if (max_rows and spread) else None
    V, I, n = [], [], 0
    for sh in shs:
        idx = pd.read_parquet(os.path.join(sh[1], sh[2]["index"]))
        keep = np.flatnonzero(idx.split.isin(splits).to_numpy())
        if per is not None and len(keep) > per:
            keep = keep[np.unique(np.linspace(0, len(keep) - 1, per).round().astype(int))]
        if max_rows:
            keep = keep[:max_rows - n]
        if len(keep):
            mm = np.load(os.path.join(sh[1], sh[2]["vectors"]), mmap_mode="r")
            assert mm.shape[0] == len(idx) == sh[2]["rows"]
            V.append(torch.from_numpy(np.ascontiguousarray(mm[keep])).view(torch.bfloat16))
            I.append(idx.iloc[keep]); n += len(keep)
        if max_rows and n >= max_rows:
            break
    V = torch.cat(V); I = pd.concat(I, ignore_index=True)
    return V, torch.from_numpy(I.in_role.map(ROLE_ID).to_numpy()).long(), I


class TrainStream:
    """Batches of training rows. Each epoch visits the shards in a seeded random order, `group` shards
    at a time; the rows of a group are shuffled together on the GPU. The order depends only on
    (shard list, data_seed), so runs that differ in arm / normalisation / model seed see the same batches."""

    def __init__(self, shs, batch, epochs, data_seed=0, group=8, device="cuda"):
        self.shs, self.batch, self.epochs, self.seed, self.group, self.dev = shs, batch, epochs, data_seed, group, device
        self.n_train = 0
        for sh in shs:
            _, sp = shard_meta(sh)
            self.n_train += int((sp == "train").sum())
        self.steps = self.epochs * self.n_train // batch

    def _reader(self, q):
        try:
            for ep in range(self.epochs):
                order = np.random.default_rng([self.seed, ep]).permutation(len(self.shs))
                for gi in range(0, len(order), self.group):
                    V, R = [], []
                    for j in order[gi:gi + self.group]:
                        sh = self.shs[j]
                        v, idx = SH.read_shard(sh[1], sh[2], verify=False)
                        keep = torch.from_numpy((idx.split == "train").to_numpy())
                        V.append(v[keep]); R.append(torch.from_numpy(idx.in_role.map(ROLE_ID).to_numpy())[keep])
                    q.put((ep, gi, torch.cat(V), torch.cat(R).long()))
            q.put(None)
        except Exception as e:                                     # surface reader errors in the training loop
            q.put(e)

    def __iter__(self):
        q = queue.Queue(maxsize=2)
        threading.Thread(target=self._reader, args=(q,), daemon=True).start()
        carry_v, carry_r, done = None, None, 0
        while True:
            item = q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            ep, gi, V, R = item
            V, R = V.to(self.dev), R.to(self.dev)
            perm = torch.randperm(len(V), generator=torch.Generator().manual_seed(self.seed * 1000003 + ep * 10007 + gi)).to(self.dev)
            V, R = V[perm], R[perm]
            if carry_v is not None:
                V, R = torch.cat([carry_v, V]), torch.cat([carry_r, R])
            nb = len(V) // self.batch
            for b in range(nb):
                if done >= self.steps:
                    return
                yield V[b * self.batch:(b + 1) * self.batch], R[b * self.batch:(b + 1) * self.batch]
                done += 1
            carry_v, carry_r = V[nb * self.batch:].clone(), R[nb * self.batch:].clone()
            del V, R, perm
