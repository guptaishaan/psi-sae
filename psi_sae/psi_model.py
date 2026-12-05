"""Thin interface to the frozen Psi model: load, run, read or replace the residual at one block.

The hook site is the OUTPUT of transformer block `block` (zero-based): in ccwm/psi2/model.py
Block.forward this is x after `x = x + attn(...)` and `x = x + mlp(...)`, i.e. after both residual
additions and before the next block's ln_1.
"""
import hashlib
import os

import torch


def load_model(cfg, device="cuda"):
    from ccwm.psi2.checkpointing import Checkpointing
    model = Checkpointing().load(cfg["env"]["checkpoint"], device=device, dtype=torch.bfloat16,
                                 print_overview=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def code_revision(cfg):
    """ccwm has no git metadata here, so identify the code by hashing the files that are used."""
    out = {}
    for f in ("model.py", "dataset.py", "checkpointing.py", "config.py", "tokenallocator.py"):
        p = os.path.join(cfg["env"]["ccwm_root"], "ccwm", "psi2", f)
        out[f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


class StopForward(Exception):
    """Raised by the hook in mode "capture_stop": the blocks after the hooked one are not needed."""


class ResidualHook:
    """Forward hook on one block.

    mode "capture_stop": as "capture", then aborts the forward pass (later blocks cannot change this output)

    mode "off"     : returns None (PyTorch keeps the block output object)
    mode "capture" : stores the block output [T, D] of batch element 0, changes nothing
    mode "replace" : overwrites rows `positions` of the output with `vectors`
    """

    def __init__(self, model, block):
        self.block = block
        self.module = model.transformer.h[block]
        self.module_path = f"transformer.h.{block}"
        self.mode, self.captured, self.positions, self.vectors = "off", None, None, None
        self.info = None
        self.handle = self.module.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if isinstance(out, (tuple, list)):
            raise RuntimeError("block returned extras (kv / attention); this hook expects the plain tensor path")
        self.info = dict(type=type(out).__name__, shape=list(out.shape), dtype=str(out.dtype))
        if self.mode == "off":
            return None
        if self.mode in ("capture", "capture_stop"):
            self.captured = out[0].detach().clone()
            if self.mode == "capture_stop":
                raise StopForward
            return None
        if self.mode == "replace":
            new = out.clone()
            new[0, self.positions] = self.vectors.to(new.dtype)
            return new
        raise ValueError(self.mode)

    def set(self, mode, positions=None, vectors=None):
        self.mode, self.positions, self.vectors = mode, positions, vectors

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def run_logits(model, seq, pos, chunk=512):
    """Teacher-forced pass of one sequence. Returns float32 logits [T, V] on the GPU."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(seq[None], pos[None], return_hidden_only=True)
        if isinstance(h, (tuple, list)):
            h = h[0]
        out = [model._lm_head_forward(h[:, i:i + chunk])[0].float() for i in range(0, h.shape[1], chunk)]
    return torch.cat(out)
