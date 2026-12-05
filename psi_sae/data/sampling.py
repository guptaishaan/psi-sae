"""Per-position metadata, quota sampling, and teacher-forced collection of block residuals.

Input roles (mutually exclusive):
    pointer   : the pointer token (65000) that opens a patch or a text element
    rgb       : RGB content code
    geometry  : depth / flow / camera content code
    text      : text content token (plain text, question, answer)
The "target" of a position is the token the model predicts there (the next token in the sequence).
"""
import numpy as np
from psi_sae import psi_model as M
import pandas as pd
import torch

ROLE_OF_CLASS = {"rgb": "rgb", "depth": "geometry", "disparity": "geometry", "flow": "geometry",
                 "campose": "geometry", "camera": "geometry", "text": "text", "textquestion": "text",
                 "textanswer": "text"}
ROLES = ["rgb", "geometry", "text", "pointer"]


def annotate(sample, pointer_token):
    """One row per input position of a sequence."""
    seq, pos, tgt = sample["seq"].long().numpy(), sample["pos"].long().numpy(), sample["tgt"].long().numpy()
    T = len(seq)
    cls = np.array(["none"] * (T + 1), dtype=object)
    elem = np.array([""] * (T + 1), dtype=object)
    eidx = np.full(T + 1, -1)
    for j, (name, c, s, e) in enumerate(sample["elems"]):
        cls[s:min(e, T + 1)] = c
        elem[s:min(e, T + 1)] = name
        eidx[s:min(e, T + 1)] = j
    unknown = sorted(set(cls[:T]) - set(ROLE_OF_CLASS) - {"none"})
    if unknown:
        raise ValueError(f"unmapped element classes {unknown}")
    is_ptr = seq == pointer_token
    content_role = np.array([ROLE_OF_CLASS.get(c, "pad") for c in cls], dtype=object)
    role = np.where(is_ptr, "pointer", content_role[:T]).astype(object)
    role[cls[:T] == "none"] = "pad"
    # patch = a pointer and the content codes after it, inside one element; text elements have no patches
    idx = np.arange(T)
    patch_start = np.maximum.accumulate(np.where(is_ptr, idx, -1))
    elem_start = np.array([sample["elems"][j][2] if j >= 0 else T for j in eidx[:T]])
    patch_start = np.where(patch_start >= elem_start, patch_start, -1)   # a pointer of an earlier element does not count
    visual = np.array([ROLE_OF_CLASS.get(c) in ("rgb", "geometry") for c in cls[:T]])
    patch_id = np.where(visual, patch_start, -1)
    code_slot = np.where(patch_start >= 0, np.arange(T) - patch_start, -1)     # 0 = the pointer itself
    # target side: the token predicted at position i is input token i+1
    nxt_cls = cls[1:T + 1]
    nxt_ptr = np.append(is_ptr[1:], tgt[-1] == pointer_token)
    nxt_role = np.where(nxt_ptr, "pointer", content_role[1:T + 1]).astype(object)
    nxt_role[nxt_cls == "none"] = "pad"
    if T > 1:                                            # where a loss target exists it must be the next input token
        m = tgt[:-1] != -1
        if not (tgt[:-1][m] == seq[1:][m]).all():
            raise ValueError("target is not the next input token: alignment assumption broken")
    return pd.DataFrame(dict(
        position=np.arange(T, dtype=np.int32), in_token=seq.astype(np.int32), in_channel=pos[:, 3].astype(np.int16),
        x=pos[:, 0].astype(np.int16), y=pos[:, 1].astype(np.int16), t=pos[:, 2].astype(np.int16),
        elem_index=eidx[:T].astype(np.int16), elem_name=elem[:T], in_modality=cls[:T], in_role=role,
        patch_id=patch_id.astype(np.int32), code_slot=code_slot.astype(np.int16),
        tgt_token=tgt.astype(np.int32), loss_masked=tgt == -1, tgt_modality=nxt_cls, tgt_role=nxt_role))


def candidates(ann, max_content_per_patch, rng):
    """Eligible positions per role for one clip; at most `max_content_per_patch` content codes per patch."""
    out = {}
    for r in ROLES:
        idx = ann.index[ann.in_role == r].to_numpy()
        if r in ("rgb", "geometry") and len(idx):
            idx = rng.permutation(idx)
            pid = ann.patch_id.to_numpy()[idx]
            order = np.argsort(pid, kind="stable")
            idx, pid = idx[order], pid[order]
            first = np.r_[0, np.nonzero(np.diff(pid))[0] + 1]
            rank = np.arange(len(pid)) - np.repeat(first, np.diff(np.r_[first, len(pid)]))
            idx = idx[rank < max_content_per_patch]
        out[r] = rng.permutation(idx)
    return out


def allocate(caps, quotas, budget):
    """caps[c][r] = eligible positions of role r in clip c. Returns alloc[c][r] and a report.
    Scarce roles are served first, spread evenly over clips; what a role cannot supply is
    redistributed over the roles that still have capacity, in proportion to their quotas."""
    n = len(caps)
    left = np.full(n, budget)
    cap = np.array([[c[r] for r in ROLES] for c in caps], dtype=np.int64)
    alloc = np.zeros_like(cap)
    target = {r: int(round(quotas[r] * budget * n)) for r in ROLES}

    def give(ri, amount):
        got = 0
        while amount > 0:
            avail = np.minimum(cap[:, ri] - alloc[:, ri], left)
            act = np.nonzero(avail > 0)[0]
            if len(act) == 0:
                break
            share = max(1, amount // len(act))
            for c in act:
                g = int(min(avail[c], share, amount))
                alloc[c, ri] += g; left[c] -= g; amount -= g; got += g
                if amount == 0:
                    break
        return got

    order = sorted(range(len(ROLES)), key=lambda i: cap[:, i].sum() / max(1, target[ROLES[i]]))
    first = {ROLES[i]: give(i, target[ROLES[i]]) for i in order}
    for _ in range(8):                                   # redistribute what is still unassigned
        spare = int(left.sum())
        open_ = [i for i in range(len(ROLES)) if (np.minimum(cap[:, i] - alloc[:, i], left) > 0).any()]
        if spare == 0 or not open_:
            break
        w = np.array([quotas[ROLES[i]] for i in open_]); w = w / w.sum()
        for i, wi in zip(open_, w):
            give(i, int(np.ceil(spare * wi)))
    tot = int(alloc.sum())
    report = dict(budget_total=int(budget * n), allocated=tot,
                  target={r: target[r] for r in ROLES}, capacity={r: int(cap[:, i].sum()) for i, r in enumerate(ROLES)},
                  achieved={r: int(alloc[:, i].sum()) for i, r in enumerate(ROLES)},
                  achieved_frac={r: float(alloc[:, i].sum() / max(1, tot)) for i, r in enumerate(ROLES)},
                  missed_before_redistribution={r: target[r] - first[r] for r in ROLES})
    return [{r: int(alloc[c, i]) for i, r in enumerate(ROLES)} for c in range(n)], report


@torch.no_grad()
def collect_window(model, hook, samples, cfg, pointer_token, seed, device="cuda", stop_early=False):
    """Teacher-forced collection for one window of clips. Returns (vectors bf16 [N, D], index, report)."""
    rng = np.random.default_rng(seed)
    anns = [annotate(s, pointer_token) for s in samples]
    cands = [candidates(a, cfg["data"]["max_content_positions_per_patch"], rng) for a in anns]
    alloc, report = allocate([{r: len(c[r]) for r in ROLES} for c in cands], cfg["data"]["position_quotas"],
                             cfg["data"]["max_vectors_per_clip"])
    vecs, rows = [], []
    for ci, (s, ann, cand, al) in enumerate(zip(samples, anns, cands, alloc)):
        take = np.sort(np.concatenate([cand[r][:al[r]] for r in ROLES]).astype(np.int64))
        if len(take) == 0:
            continue
        hook.set("capture_stop" if stop_early else "capture")
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(s["seq"][None].to(device).long(), s["pos"][None].to(device).long(), return_hidden_only=True)
        except M.StopForward:
            pass
        hook.set("off")
        h = hook.captured[torch.from_numpy(take).to(device)]
        if h.dtype != torch.bfloat16:
            raise TypeError(f"residual dtype {h.dtype}, expected bfloat16")
        vecs.append(h.cpu())
        r = ann.iloc[take].copy()
        r.insert(0, "vector_id", [f"{s['scene_id']}:{p}" for p in take])
        r.insert(1, "scene_id", s["scene_id"]); r.insert(2, "clip_index", np.int32(ci))
        r["split"], r["family"], r["notation"] = s["split"], s["family"], s["notation"]
        r["execution_mode"], r["branch"], r["cfg_branch"] = "teacher_forced", "serial", "none"
        rows.append(r)
    return torch.cat(vecs), pd.concat(rows, ignore_index=True), report
