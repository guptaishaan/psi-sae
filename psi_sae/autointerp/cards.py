"""Examples for the audit: what one example is, how it is drawn, and how examples are sampled.

One example = one token position of one held-out clip. The picture shows
    main panel   the element (frame / depth map / flow map) that holds the token; the token's patch is boxed
                 MAGENTA box = content token (the model has read at least part of this patch)
                 YELLOW box  = pointer token (the model knows the patch LOCATION but has not read its content yet)
                 darkened patches = come later in the sequence (the model has not seen them at this token)
                 flat grey = patch is not part of this clip's sequence at all
    zoom panel   the neighbourhood of the boxed patch, enlarged
    heat panel   (only for agents that may see activations) where the feature fires in this element
    context row  up to three earlier elements of the clip, with a white box at the same patch location
Text and camera tokens have no patch; their picture is the context row plus the text itself.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from psi_sae.autointerp import common as A
from psi_sae.autointerp import render as R

P = R.PATCH
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_enc = None


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def text_of(tokens):
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("gpt2")
    out = bytearray()
    for t in tokens:
        try:
            out.extend(_enc.decode_single_token_bytes(int(t)))
        except KeyError:
            out.extend(b"?")
    return out.decode("utf-8", errors="replace")


class ClipView:
    """One clip: annotation, decoded pictures (cached), and what a token position is."""

    def __init__(self, renderer, sample, ptr):
        self.r, self.s, self.ptr = renderer, sample, ptr
        self.ann, self.valid, self.cat, self.role = A.ann_arrays(sample, ptr)
        a = self.ann
        self.elems = sample["elems"]
        self.mod = [A.MOD_OF_CLASS.get(c) for _, c, _, _ in self.elems]
        vis = a[(a.patch_id >= 0)]
        self.canvas = (int(vis.x.max()) + 1, int(vis.y.max()) + 1) if len(vis) else (1, 1)
        self._img = {}
        self.x, self.y, self.t = a.x.to_numpy(), a.y.to_numpy(), a.t.to_numpy()
        self.slot, self.pid, self.eidx = a.code_slot.to_numpy(), a.patch_id.to_numpy(), a.elem_index.to_numpy()
        self.tok = a.in_token.to_numpy()

    def elem(self, j):
        if j not in self._img:
            self._img[j] = self.r.element(self.ann, j, canvas=self.canvas)
        return self._img[j]

    def is_visual(self, j):
        return self.mod[j] in ("rgb", "depth", "flow")

    def meta(self, pos):
        """Everything about a token that the model itself has access to (no activations)."""
        j = int(self.eidx[pos]); name, cls, st, en = self.elems[j]
        mod = self.mod[j]
        nxt = self.ann.tgt_modality.iloc[pos]; nrole = self.ann.tgt_role.iloc[pos]
        m = dict(element=name, modality=mod, sequence_position=int(pos), layout=self.s["notation"],
                 task_family=self.s["family"], frame_time=int(self.t[pos]))
        if self.is_visual(j):
            n = R.NCODES[mod]; k = int(self.slot[pos])
            m.update(token_kind="pointer" if k == 0 else f"content code {k} of {n}",
                     content_seen="no (pointer: location known, content not read yet)" if k == 0 else
                     ("all of this patch" if k == n else f"first {k} of {n} codes of this patch"),
                     patch_x=int(self.x[pos]), patch_y=int(self.y[pos]), grid_w=self.canvas[0], grid_h=self.canvas[1],
                     patches_of_element_seen=int(((self.eidx[:pos + 1] == j) & (self.slot[:pos + 1] == 0)).sum()))
        elif mod == "text":
            k = pos - st
            m.update(token_kind="pointer (start of text)" if self.tok[pos] == self.ptr else "text token",
                     token_text="" if self.tok[pos] == self.ptr else text_of([self.tok[pos]]),
                     text_before=text_of([t for t in self.tok[st:pos] if t != self.ptr])[-300:],
                     text_element_type=cls)
        else:
            m.update(token_kind="pointer (start of camera pose)" if self.tok[pos] == self.ptr else f"camera pose number {pos - st} of 8",
                     token_value=int(self.tok[pos]))
        m["next_token_to_predict"] = ("pointer of the next patch / element" if nrole == "pointer" else
                                      f"{A.MOD_OF_CLASS.get(nxt, nxt)} token" if nrole != "pad" else "none (end of sequence)")
        prior = [self.elems[i][0] for i in range(j)]
        m["earlier_elements"] = ",".join(prior) if prior else "(none)"
        # all text the model has read so far (earlier text elements), for context
        txt = []
        for i in range(j):
            if self.mod[i] == "text":
                s0, e0 = self.elems[i][2], self.elems[i][3]
                txt.append(f"{self.elems[i][0]}: " + text_of([t for t in self.tok[s0:e0] if t != self.ptr]))
        if txt:
            m["earlier_text"] = " | ".join(txt)[-600:]
        return m

    def context_elems(self, pos, k=3):
        j = int(self.eidx[pos])
        prev = [i for i in range(j) if self.is_visual(i)]
        t = self.t[pos]
        same_t = [i for i in prev if self.t[self.elems[i][2]] == t]
        rest = [i for i in prev if i not in same_t]
        pick = (same_t[::-1] + rest[::-1])[:k]
        return sorted(pick)


def _box(d, x, y, colour, scale=1.0, width=3):
    x0, y0, x1, y1 = x * P * scale, y * P * scale, (x + 1) * P * scale, (y + 1) * P * scale
    for w in range(width):
        d.rectangle([x0 - 1 - w, y0 - 1 - w, x1 + w, y1 + w], outline=colour)
    d.rectangle([x0 - 2 - width, y0 - 2 - width, x1 + 1 + width, y1 + 1 + width], outline=(0, 0, 0))


def _label(img, text, size=15):
    """Stack a caption strip above a panel."""
    w = max(img.width, 60)
    out = Image.new("RGB", (w, img.height + size + 8), (255, 255, 255))
    ImageDraw.Draw(out).text((3, 2), text, fill=(0, 0, 0), font=font(size))
    out.paste(img, (0, size + 8))
    return out


def _wrap(text, n):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


def render(view, pos, heat=None):
    """Picture of one example. heat: optional dict token position -> activation of the feature in this clip."""
    j = int(view.eidx[pos]); mod = view.mod[j]; name = view.elems[j][0]
    panels_top, kinds = [], {"rgb": "RGB frame", "depth": "depth map (bright = near)", "flow": "optical flow (colour = direction, strong colour = fast)"}
    if view.is_visual(j):
        el = view.elem(j)
        img = el["img"].astype(np.float32)
        a = view.ann
        later = a[(a.elem_index == j) & (a.code_slot == 0) & (a.position > pos)]
        seen_mask = np.ones(el["mask"].shape, bool)
        seen_mask[later.y.to_numpy(), later.x.to_numpy()] = False
        dim = ~np.kron(seen_mask, np.ones((P, P), bool)) & np.kron(el["mask"], np.ones((P, P), bool))
        img[dim] = img[dim] * 0.3
        main = Image.fromarray(img.astype(np.uint8))
        x, y = int(view.x[pos]), int(view.y[pos])
        colour = (255, 220, 0) if view.slot[pos] == 0 else (255, 0, 255)
        zoom_src = main.copy()
        _box(ImageDraw.Draw(main), x, y, colour)
        r = 3
        x0, y0 = max(0, x - r), max(0, y - r); x1, y1 = min(el["w"], x + r + 1), min(el["h"], y + r + 1)
        z = zoom_src.crop((x0 * P, y0 * P, x1 * P, y1 * P)).resize(((x1 - x0) * P * 4, (y1 - y0) * P * 4), Image.BICUBIC)
        _box(ImageDraw.Draw(z), x - x0, y - y0, colour, scale=4, width=4)
        panels_top = [_label(main, f"{name}: {kinds[mod]}"), _label(z, "zoom on the boxed patch")]
        if heat is not None:
            g = np.asarray(Image.fromarray(el["img"]).convert("L").convert("RGB")).astype(np.float32) * 0.6 + 60
            hm = np.zeros(el["mask"].shape, np.float32)
            rows = a[(a.elem_index == j)]
            for p_, xx, yy in zip(rows.position.to_numpy(), rows.x.to_numpy(), rows.y.to_numpy()):
                v = heat.get(int(p_), 0.0)
                if v > hm[yy, xx]:
                    hm[yy, xx] = v
            mx = max(float(max(heat.values())) if heat else 0.0, 1e-6)
            al = np.kron(np.clip(hm / mx, 0, 1), np.ones((P, P), np.float32))[..., None] * 0.85
            g = g * (1 - al) + np.array([255, 30, 30], np.float32) * al
            hp = Image.fromarray(g.astype(np.uint8))
            hp = hp.resize((hp.width // 2, hp.height // 2), Image.BILINEAR)
            panels_top.append(_label(hp, "red = feature fires here"))
    ctx = []
    for i in view.context_elems(pos):
        e = view.elem(i)
        im = Image.fromarray(e["img"])
        sc = 0.5
        im = im.resize((int(im.width * sc), int(im.height * sc)), Image.BILINEAR)
        if view.is_visual(j):
            _box(ImageDraw.Draw(im), int(view.x[pos]), int(view.y[pos]), (255, 255, 255), scale=sc, width=2)
        ctx.append(_label(im, f"earlier: {view.elems[i][0]} ({view.mod[i]}, frame time {int(view.t[view.elems[i][2]])})", 13))
    text_panel = None
    if not view.is_visual(j):
        m = view.meta(pos)
        if mod == "text":
            lines = [f"TEXT TOKEN in element {name}.", "Text read so far (the marked token is in [[ ]]):"]
            lines += _wrap(m["text_before"] + " [[" + m["token_text"] + "]]", 90)
        else:
            lines = [f"CAMERA POSE TOKEN in element {name}: {m['token_kind']}, value {m['token_value']}."]
        text_panel = Image.new("RGB", (900, 22 * len(lines) + 16), (255, 255, 235))
        d = ImageDraw.Draw(text_panel)
        for k, ln in enumerate(lines):
            d.text((8, 8 + 22 * k), ln, fill=(0, 0, 0), font=font(17))
    rows = []
    if panels_top:
        rows.append(panels_top)
    if text_panel is not None:
        rows.append([text_panel])
    if ctx:
        rows.append(ctx)
    if not rows:
        rows = [[Image.new("RGB", (300, 40), (255, 255, 255))]]
    W = max(sum(p.width for p in row) + 10 * (len(row) - 1) for row in rows) + 20
    H = sum(max(p.height for p in row) for row in rows) + 10 * (len(rows) + 1)
    out = Image.new("RGB", (W, H), (255, 255, 255))
    yy = 10
    for row in rows:
        xx = 10
        for p in row:
            out.paste(p, (xx, yy)); xx += p.width + 10
        yy += max(p.height for p in row) + 10
    if max(out.size) > 1560:
        s = 1560 / max(out.size)
        out = out.resize((int(out.width * s), int(out.height * s)), Image.LANCZOS)
    return out


# ------------------------------------------------------------------ sampling

class Pool:
    """Clips of one split with lazy annotation; draws token positions for one feature."""

    def __init__(self, split, samples, ptr, clip_ids, seed):
        self.split, self.samples, self.ptr = split, samples, ptr
        self.clip_ids = np.asarray(clip_ids)
        self.rng = np.random.default_rng(seed)
        self._ann = {}

    def arrays(self, c):
        if c not in self._ann:
            ann, valid, cat, role = A.ann_arrays(self.samples[c], self.ptr)
            self._ann[c] = dict(valid=valid, cat=cat, x=ann.x.to_numpy(), y=ann.y.to_numpy(), t=ann.t.to_numpy(),
                                eidx=ann.elem_index.to_numpy(), slot=ann.code_slot.to_numpy())
            if len(self._ann) > 3000:
                self._ann.pop(next(iter(self._ann)))
        return self._ann[c]

    def zero_position(self, c, fire_pos, cat, avoid_patch=None, same_elem=None):
        """A random position of clip c with category `cat` where the feature is NOT active."""
        a = self.arrays(c)
        ok = a["valid"] & (a["cat"] == cat)
        ok[np.asarray(list(fire_pos), dtype=np.int64)] = False
        if same_elem is not None:
            ok &= a["eidx"] == same_elem
        idx = np.flatnonzero(ok)
        return int(self.rng.choice(idx)) if len(idx) else None


def amplitude_bands(act):
    q25, q95 = np.quantile(act, [0.25, 0.95])
    return q25, q95


def pick_distinct(idx, clips, n, rng, per_clip=1, used=None):
    """Take up to n of idx, at most per_clip per clip, clips not in `used` first."""
    used = {} if used is None else used
    out = []
    order = rng.permutation(idx)
    for strict in (True, False):
        for i in order:
            if len(out) >= n:
                break
            c = int(clips[i])
            if i in out or used.get(c, 0) >= (1 if strict else per_clip):
                continue
            out.append(int(i)); used[c] = used.get(c, 0) + 1
    return out
