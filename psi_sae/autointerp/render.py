"""Decode a clip's tokens back to pictures (RGB frames, depth maps, flow maps) for the audit cards.

A clip element (rgb0, d0, f01, ...) holds a SUBSET of the frame's 16x16-pixel patches, in random order.
Each patch is: pointer token, then its content codes (RGB 4, depth 2, flow 2). The quantizers decode a
dense grid of codes, so patches that are not in the sequence are filled with code 0 and then painted
flat grey; `locality_test` measures how much the fill value changes the pixels of the present patches.

    Renderer(device).element(sample, ann, j) -> dict(img uint8 [H, W, 3], mask bool [h, w], kind, extra)
"""
import importlib
import os

import numpy as np
import torch

from psi_sae import config as C

# tokenizer (quantizer) checkpoints of Psi; PSI_QUANTIZER_CACHE may point at a faster node-local copy
QROOT = os.environ.get("PSI_QUANTIZER_ROOT", os.path.join(C.CONFIG["env"]["ccwm_root"], "out"))
QCACHE = os.environ.get("PSI_QUANTIZER_CACHE", "")
QUANT = {
    "rgb": "PLPQ-ImageNetOpenImages-wavelet-small-bs512-lr1e-4-l1-dinov21e0224-coarsel11e-2/model_best.pt",
    "flow": "HLQ-flow-nq2-gen2_0-wavelet-small-bs512-lr1e-4-l2-coarsel21e-2-fg_v1_5/model_best.pt",
    "depth": "HLQ-depth-nq2-gen2_0-wavelet-small-bs512-lr1e-4-l1-dinov21e0224-coarsel11e-2-200k_ft500k_3/model_best.pt",
}
NCODES = {"rgb": 4, "depth": 2, "flow": 2}
PATCH = 16
GREY = 110


def load_quantizer(kind, device):
    """Same steps as ccwm.utils.model_wrapper.ModelFactory.load_model, reading the existing checkpoint only."""
    from ccwm.utils.model_wrapper import dict_to_cfg
    local = os.path.join(QCACHE, QUANT[kind]) if QCACHE else ""
    ck = torch.load(local if os.path.exists(local) else os.path.join(QROOT, QUANT[kind]), map_location="cpu", weights_only=False)
    cfg = dict_to_cfg(ck["cfg"])
    mod, cls = cfg.model_class.rsplit(".", 1)
    m = getattr(importlib.import_module(mod), cls)(cfg)
    sd = ck["model"] if "model" in ck else ck["weights"]
    m.load_state_dict({k.replace("_orig_mod.", "").replace("_orig_module.", ""): v for k, v in sd.items()}, strict=True)
    return m.to(device).float().eval()


def flow_to_rgb(flow, max_mag=None):
    """[H, W, 2] pixel displacements -> colour picture: hue = direction, brightness/saturation = speed."""
    mag = np.sqrt((flow ** 2).sum(-1))
    ang = np.arctan2(flow[..., 1], flow[..., 0])
    mm = max_mag or max(float(np.percentile(mag, 99)), 1.0)
    h = (ang + np.pi) / (2 * np.pi)
    s = np.clip(mag / mm, 0, 1)
    hsv = np.stack([h, s, np.ones_like(h)], -1).reshape(-1, 3)
    i = np.floor(hsv[:, 0] * 6).astype(int) % 6
    f = hsv[:, 0] * 6 - np.floor(hsv[:, 0] * 6)
    v = hsv[:, 2]; p = v * (1 - hsv[:, 1]); q = v * (1 - f * hsv[:, 1]); t = v * (1 - (1 - f) * hsv[:, 1])
    rgb = np.zeros_like(hsv)
    for k, (a, b, c) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = i == k
        rgb[m] = np.stack([a[m], b[m], c[m]], -1)
    return (rgb.reshape(*flow.shape[:2], 3) * 255).astype(np.uint8), mm


class Renderer:
    def __init__(self, device="cuda"):
        self.dev = device
        self.q = {k: load_quantizer(k, device) for k in QUANT}
        self._coarse = {}
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @staticmethod
    def grid(ann, j):
        """Dense code grid of element j: codes [h, w, n], mask [h, w], patch_id [h, w] (-1 = absent)."""
        a = ann[(ann.elem_index == j) & (ann.patch_id >= 0)]
        kind = {"disparity": "depth"}.get(a.in_modality.iloc[0], a.in_modality.iloc[0])
        n = NCODES[kind]
        w, h = int(a.x.max()) + 1, int(a.y.max()) + 1
        return a, kind, n, w, h

    @torch.no_grad()
    def decode(self, kind, codes):
        """codes long [h, w, n] -> float array: rgb [H, W, 3] in 0..1, depth [H, W] (normalised disparity), flow [H, W, 2] px."""
        h, w, n = codes.shape
        flat = codes.reshape(1, -1, n).to(self.dev)
        out = self.q[kind].decode(flat, shape=(h * PATCH, w * PATCH))
        if kind == "rgb":
            return (out * self.std + self.mean).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
        if kind == "depth":
            return out[0, 0].float().cpu().numpy()
        return (out * 40.0)[0].permute(1, 2, 0).float().cpu().numpy()

    @torch.no_grad()
    def coarse(self, kind):
        """[65000, C]: the value of a patch given by its FIRST code alone (the quantizer's coarse head; exact per patch)."""
        if kind not in self._coarse:
            vocab = torch.arange(65000, device=self.dev).float()[None, :, None]
            self._coarse[kind] = self.q[kind].decode_coarse_tokens(vocab)[0, :, :, 0].T.float().cpu().numpy()
        return self._coarse[kind]

    @torch.no_grad()
    def decode_alone(self, kind, codes, mask):
        """Every present patch decoded BY ITSELF (a 1x1 grid), so absent neighbours cannot change it.
        The decoders are convolutional over patches: with filler codes for the absent patches the present
        ones come out wrong (measured against the coarse per-patch values: correlation 0.53-0.77 with filler,
        0.99 alone for depth and RGB). Flow is drawn from the coarse per-patch vector directly (flat per patch)."""
        h, w, n = codes.shape
        ys, xs = np.nonzero(mask)
        C = {"rgb": 3, "depth": 1, "flow": 2}[kind]
        out = np.zeros((h * PATCH, w * PATCH, C), np.float32)
        if len(ys) == 0:
            return out if C > 1 else out[..., 0]
        if kind == "flow":
            v = self.coarse("flow")[codes[ys, xs, 0].clamp(0, 64999).numpy()] * 40.0
            for k in range(len(ys)):
                out[ys[k] * PATCH:(ys[k] + 1) * PATCH, xs[k] * PATCH:(xs[k] + 1) * PATCH] = v[k]
            return out
        single = codes[ys, xs][:, None, :].to(self.dev)
        parts = []
        for i in range(0, len(single), 512):
            o = self.q[kind].decode(single[i:i + 512], shape=(PATCH, PATCH))
            if kind == "rgb":
                o = (o * self.std + self.mean).clamp(0, 1).permute(0, 2, 3, 1)
            else:
                o = o[:, :1].permute(0, 2, 3, 1)
            parts.append(o.float().cpu().numpy())
        o = np.concatenate(parts)
        for k in range(len(ys)):
            out[ys[k] * PATCH:(ys[k] + 1) * PATCH, xs[k] * PATCH:(xs[k] + 1) * PATCH] = o[k]
        return out if C > 1 else out[..., 0]

    def element(self, ann, j, canvas=None, fill=0):
        """Picture of element j of an annotated clip. canvas = (w, h) in patches (default: the element's own extent)."""
        a, kind, n, w, h = self.grid(ann, j)
        if canvas:
            w, h = max(w, canvas[0]), max(h, canvas[1])
        codes = torch.full((h, w, n), fill, dtype=torch.long)
        mask = np.zeros((h, w), bool)
        pid = np.full((h, w), -1, np.int64)
        c = a[a.code_slot >= 1]
        codes[c.y.to_numpy(), c.x.to_numpy(), c.code_slot.to_numpy() - 1] = torch.from_numpy(c.in_token.to_numpy()).long()
        p = a[a.code_slot == 0]
        mask[p.y.to_numpy(), p.x.to_numpy()] = True
        pid[p.y.to_numpy(), p.x.to_numpy()] = p.patch_id.to_numpy()
        raw = self.decode_alone(kind, codes, mask)
        extra = {}
        if kind == "rgb":
            img = (raw * 255).astype(np.uint8)
        elif kind == "depth":
            v = raw[np.kron(mask, np.ones((PATCH, PATCH), bool))]
            lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 1.0)
            g = np.clip((raw - lo) / max(hi - lo, 1e-6), 0, 1)
            img = (np.stack([g, g, g], -1) * 255).astype(np.uint8)          # bright = near (large disparity)
            extra = dict(disparity_lo=lo, disparity_hi=hi)
        else:
            m = np.kron(mask, np.ones((PATCH, PATCH), bool))
            mm = max(float(np.percentile(np.sqrt((raw[m] ** 2).sum(-1)), 99)), 1.0) if m.any() else 1.0
            img, mm = flow_to_rgb(raw, mm)
            extra = dict(flow_max_px=mm)
        img = img.copy()
        img[~np.kron(mask, np.ones((PATCH, PATCH), bool))] = GREY
        return dict(img=img, mask=mask, patch_id=pid, kind=kind, raw=raw, extra=extra, w=w, h=h)

    def locality_test(self, ann, j):
        """Max and mean absolute pixel change inside present patches when absent patches change fill code
        (must be exactly 0 with per-patch decoding)."""
        a = self.element(ann, j, fill=0); b = self.element(ann, j, fill=31337)
        m = np.kron(a["mask"], np.ones((PATCH, PATCH), bool))
        d = np.abs(a["raw"].astype(np.float64) - b["raw"].astype(np.float64))[m]
        scale = float(np.abs(a["raw"][m]).max()) or 1.0
        return dict(kind=a["kind"], max_abs=float(d.max()), mean_abs=float(d.mean()), value_scale=scale,
                    present=int(a["mask"].sum()), grid=int(a["mask"].size))
