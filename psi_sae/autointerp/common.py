"""Shared pieces of the audit (auto-interpretability) pipeline.

Audit directory of one SAE:  runs/audit/<tag>/
    sae.json          which SAE run this is (path, arm, sha256 of sae.pt) and the inference threshold
    index/<split>/block_00000.npz   sparse feature activations of every non-pad position of every clip
    stats/<split>.pt  per-feature statistics from the index
"""
import hashlib
import json
import os

import numpy as np

from psi_sae import config as C
from psi_sae.data import sampling as K

AUDIT = os.path.join(C.RUNS, "audit")
ROLES = K.ROLES
ROLE_ID = {r: i for i, r in enumerate(ROLES)}
# position category = (modality of the element, pointer or content token)
MODS = ["rgb", "depth", "flow", "campose", "text"]
MOD_OF_CLASS = {"rgb": "rgb", "depth": "depth", "disparity": "depth", "flow": "flow", "campose": "campose",
                "camera": "campose", "text": "text", "textquestion": "text", "textanswer": "text"}
CATS = [f"{m}_content" for m in MODS] + [f"{m}_pointer" for m in MODS]
BLOCK = 32          # clips per index block


def adir(tag, *p):
    d = os.path.join(AUDIT, tag, *p)
    return d


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ann_arrays(sample, ptr):
    """Annotation of one clip plus the arrays the audit uses for every position."""
    ann = K.annotate(sample, ptr)
    valid = (ann.in_role != "pad").to_numpy()
    mod = ann.in_modality.map(MOD_OF_CLASS)
    cat = np.full(len(ann), -1, np.int8)
    ok = mod.notna().to_numpy()
    mid = mod.map({m: i for i, m in enumerate(MODS)}).fillna(0).to_numpy().astype(np.int8)
    is_ptr = (ann.in_role == "pointer").to_numpy()
    cat[ok] = (mid + np.where(is_ptr, len(MODS), 0))[ok]
    cat[~valid] = -1
    role = ann.in_role.map(ROLE_ID).fillna(0).to_numpy().astype(np.int64)
    return ann, valid, cat, role


def load_sae(tag, device="cuda", calibrate=True):
    """SAE + normalisation of an audit tag. For BatchTopK the inference threshold is calibrated once
    (same procedure and rows as sae/evaluate.py) and frozen in runs/audit/<tag>/sae.json."""
    from psi_sae.sae import evaluate as E
    from psi_sae.data import loader as PD
    from psi_sae.sae import model as S
    meta_p = adir(tag, "sae.json")
    meta = json.load(open(meta_p))
    m, tf, ck = E.load_run(meta["run_dir"])
    if m.arm == "batchtopk":
        if "threshold" not in meta:
            if not calibrate:
                raise RuntimeError("threshold not calibrated yet")
            cfg, _ = C.load()
            shs = PD.list_shards("pilot", None, os.path.join(C.RUNS, "pilot", "shard_list.json"))
            Xc, Rc, _ = PD.load_rows(shs, "threshold_calibration", max_rows=16384)
            thr, got = S.calibrate_threshold(m, tf.fwd(Xc.to(device), Rc.to(device)), m.k, chunk=1024)
            meta = json.load(open(meta_p))
            if "threshold" not in meta:                       # another worker may have written it meanwhile
                meta.update(threshold=thr, calibration_l0=got)
                json.dump(meta, open(meta_p + f".tmp{os.getpid()}", "w"), indent=1)
                os.replace(meta_p + f".tmp{os.getpid()}", meta_p)
        m.threshold.fill_(meta["threshold"])
    return m, tf, ck, meta


def register_sae(tag, run_dir):
    os.makedirs(adir(tag), exist_ok=True)
    p = adir(tag, "sae.json")
    if os.path.exists(p):
        return json.load(open(p))
    mj = json.load(open(os.path.join(run_dir, "meta.json")))
    meta = dict(tag=tag, run_dir=os.path.abspath(run_dir), sae_sha256=sha256_file(os.path.join(run_dir, "sae.pt")),
                arm=mj.get("arm"), norm=mj.get("norm"), lr=mj.get("lr"), seed=mj.get("seed"))
    json.dump(meta, open(p, "w"), indent=1)
    return meta


def block_files(tag, split):
    d = adir(tag, "index", split)
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("block_") and f.endswith(".npz"))


def read_block(fn):
    z = np.load(fn)
    return {k: z[k] for k in z.files}


def clip_slices(b):
    """Yield (clip id, positions int16 [P], per-position firing counts, feat [N], act [N]) for a block."""
    pp, fp = b["pos_ptr"], b["fire_ptr"]
    for i, c in enumerate(b["clips"]):
        yield int(c), b["pos"][pp[i]:pp[i + 1]], b["cnt"][pp[i]:pp[i + 1]], b["feat"][fp[i]:fp[i + 1]], b["act"][fp[i]:fp[i + 1]]
