"""Train one SAE on the pilot shards.

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.sae.train --name NAME --arm topk|batchtopk --norm per_role|global \
        --lr 3e-4 --seed 0 [--max_shards N] [--epochs 1] [--out sweep]

Writes runs/pilot/<out>/<NAME>/{meta.json, train_log.jsonl, sae.pt}. The input transform (mean and scale,
global or per input role) is fit once on training rows of 8 seeded-random shards, frozen, and saved with
the SAE; the SAE's own normaliser stays the identity.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from psi_sae import config as C
from psi_sae.data import loader as PD
from psi_sae.sae import model as S
from psi_sae.sae.transform import Transform


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arm", required=True, choices=["topk", "batchtopk"])
    ap.add_argument("--norm", required=True, choices=["per_role", "global"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_shards", type=int, default=0)
    ap.add_argument("--shard_list", default="")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--n_features", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--out", default="sae")
    ap.add_argument("--stage", default="pilot")
    a = ap.parse_args()
    cfg, chash = C.load()
    dev = "cuda"
    od = os.path.join(C.RUNS, a.stage, a.out, a.name)
    if os.path.exists(os.path.join(od, "sae.pt")):
        raise SystemExit(f"{od}/sae.pt exists")
    os.makedirs(od, exist_ok=True)
    sc, oc = cfg["sae"], cfg["optimizer"]
    F = a.n_features or sc["n_features"]
    prefixes = sc["matryoshka_prefixes"] if F == sc["n_features"] else [F // 32, 3 * F // 32, 7 * F // 32, 15 * F // 32, F]
    shs = PD.list_shards(a.stage, a.max_shards or None, a.shard_list or None)
    stream = PD.TrainStream(shs, oc["batch"], a.epochs, data_seed=a.seed, device=dev)   # same order across arms within a seed, different across seeds
    warm = a.warmup or cfg["lr"]["pilot_warmup"]
    log(f"{a.name}: {len(shs)} shards, {stream.n_train} train vectors, {stream.steps} steps, F={F}")

    fit_ids = np.random.default_rng(12345).permutation(len(shs))[:8]
    hv, hr, _ = PD.load_rows([shs[i] for i in sorted(fit_ids)], "train", max_rows=200_000, spread=False)
    tf = Transform(a.norm, hv.to(dev), hr.to(dev))
    del hv, hr
    log("scales", [round(float(x), 3) for x in tf.s])

    m = S.SAE(sc["d_in"], F, sc["k"], a.arm, prefixes, sc["matryoshka_weights"], seed=a.seed, amp=True).to(dev)
    tr = S.Trainer(m, a.lr, stream.steps, warm, oc, cfg["auxk"], cfg["lr"]["final_frac"], oc["microbatch"])
    meta = dict(args=vars(a), config_hash=chash, n_features=F, prefixes=prefixes, n_shards=len(shs),
                shard_ids=[s[0] for s in shs], n_train=stream.n_train, steps=stream.steps, warmup=warm,
                scales=[float(x) for x in tf.s], status="running")
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)

    def save(tag):
        torch.save(dict(sae=m.state_dict(), mu=tf.mu, s=tf.s, variant=a.norm, arm=a.arm, n_features=F, k=sc["k"],
                        prefixes=prefixes, weights=sc["matryoshka_weights"], step=tr.step_i,
                        since_fired=tr.since_fired), os.path.join(od, tag))

    t0 = time.time()
    with open(os.path.join(od, "train_log.jsonl"), "w") as f:
        for X, R in stream:
            out = tr.step(tf.fwd(X, R))
            if tr.step_i % 100 == 1 or tr.step_i == stream.steps:
                out["elapsed"] = time.time() - t0
                f.write(json.dumps(out) + "\n"); f.flush()
                log(a.name, {k: (round(out[k], 5) if isinstance(out[k], float) else out[k])
                             for k in ("step", "loss_main", "l0", "n_dead", "aux_used", "lr")},
                    f"{tr.vectors_seen / (time.time() - t0):.0f} vec/s")
            if tr.step_i % 5000 == 0:
                save("sae.partial.pt")
    save("sae.pt")
    if os.path.exists(os.path.join(od, "sae.partial.pt")):
        os.remove(os.path.join(od, "sae.partial.pt"))
    meta.update(status="done", seconds=time.time() - t0, steps_done=tr.step_i, aux_skips=tr.aux_skips_total)
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
