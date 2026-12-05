"""Full-clip feature index: run held-out clips through Psi to block 24, encode EVERY non-pad position
with the SAE, store the sparse activations.

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.autointerp.index --tag <tag> --name g3 [--run_dir runs/pilot/sae2/<run>] [--limit split=n ...]

Any number of workers; a worker takes a block of clips by creating its claim file. One block file:
    clips [nc]            clip ids (index into runs/audit/clips/<split>.pt)
    pos_ptr [nc+1], pos [P] int16   token positions (non-pad) of each clip, ascending
    cnt [P] uint16        number of active features at each position
    fire_ptr [nc+1], feat [N] uint16, act [N] float16   active features of each position, in position order
"""
import argparse
import os
import time

import numpy as np
import torch

from psi_sae import config as C
from psi_sae.autointerp import clips as AC
from psi_sae.autointerp import common as A
from psi_sae.sae import evaluate as E
from psi_sae import psi_model as M

dev = "cuda"
DEFAULT_LIMIT = {"feature_discovery": 2500, "break_tests": 2500, "label_validation": 4500, "final_test": 1000}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def clip_order(n, split):
    """Fixed shuffled order, so a limit keeps the family mix and every worker agrees on the blocks."""
    return np.random.default_rng(abs(hash(split)) % 1000 + 7 if False else sum(map(ord, split))).permutation(n)


@torch.no_grad()
def encode_clip(model, hook, m, tf, s, ptr):
    ann, valid, cat, role = A.ann_arrays(s, ptr)
    hook.set("capture_stop")
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(s["seq"][None].to(dev).long(), s["pos"][None].to(dev).long(), return_hidden_only=True)
    except M.StopForward:
        pass
    hook.set("off")
    p = np.flatnonzero(valid)
    h = hook.captured[torch.from_numpy(p).to(dev)]
    r = torch.from_numpy(role[p]).to(dev)
    cnt, feat, act = [], [], []
    for i in range(0, len(p), 1024):
        z = E.encode(m, tf.fwd(h[i:i + 1024], r[i:i + 1024]))
        nz = z > 0
        cnt.append(nz.sum(1).cpu().numpy().astype(np.uint16))
        idx = nz.nonzero()                                   # row-major: position order, then feature id
        feat.append(idx[:, 1].cpu().numpy().astype(np.uint16))
        act.append(z[nz].cpu().numpy().astype(np.float16))
    return p.astype(np.int16), np.concatenate(cnt), np.concatenate(feat), np.concatenate(act)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_LIMIT))
    ap.add_argument("--limit", nargs="*", default=[])
    ap.add_argument("--run_dir", default="", help="first call for a new tag: the SAE run directory this tag stands for")
    a = ap.parse_args()
    if a.run_dir:
        A.register_sae(a.tag, a.run_dir)
    limit = dict(DEFAULT_LIMIT)
    limit.update({k: int(v) for k, v in (x.split("=") for x in a.limit)})
    cfg, chash = C.load()
    C.setup_ccwm(cfg)
    m, tf, ck, meta = A.load_sae(a.tag, dev)
    assert m.F <= 65536
    model = M.load_model(cfg, dev)
    hook = M.ResidualHook(model, cfg["hook"]["block"])
    for split in a.splits:
        d = AC.load_split(split)
        samples, ptr = d["samples"], d["pointer_token"]
        order = clip_order(len(samples), split)[:limit[split]]
        out = A.adir(a.tag, "index", split)
        os.makedirs(os.path.join(out, "claims"), exist_ok=True)
        blocks = [order[i:i + A.BLOCK] for i in range(0, len(order), A.BLOCK)]
        log(f"{split}: {len(order)} of {len(samples)} clips, {len(blocks)} blocks")
        for bi, ids in enumerate(blocks):
            fn = os.path.join(out, f"block_{bi:05d}.npz")
            if os.path.exists(fn):
                continue
            try:
                os.close(os.open(os.path.join(out, "claims", f"{bi:05d}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
            t0 = time.time()
            P, Cn, Ft, Ac, pp, fp = [], [], [], [], [0], [0]
            for ci in ids:
                p, cnt, feat, act = encode_clip(model, hook, m, tf, samples[ci], ptr)
                P.append(p); Cn.append(cnt); Ft.append(feat); Ac.append(act)
                pp.append(pp[-1] + len(p)); fp.append(fp[-1] + len(feat))
            tmp = fn + f".tmp{os.getpid()}.npz"
            np.savez(tmp, clips=np.asarray(ids, np.int32), pos_ptr=np.asarray(pp, np.int64), pos=np.concatenate(P),
                     cnt=np.concatenate(Cn), fire_ptr=np.asarray(fp, np.int64), feat=np.concatenate(Ft),
                     act=np.concatenate(Ac))
            os.replace(tmp, fn)
            log(f"{split} block {bi}/{len(blocks)}: {pp[-1]} positions, L0 {fp[-1] / max(1, pp[-1]):.1f}, {time.time() - t0:.0f}s")
    log("done")


if __name__ == "__main__":
    main()
