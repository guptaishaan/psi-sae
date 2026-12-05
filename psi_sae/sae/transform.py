"""Input normalisation applied before the SAE.

    global   : x = (h - mu) / s          one mean vector and one scalar RMS scale for all tokens
    per_role : x = (h - mu_r) / s_r      one mean and scale per input role (rgb / geometry / text / pointer)

The transform is fit once on training rows, frozen, and saved next to the SAE weights.
"""
import torch

from psi_sae.data.sampling import ROLES


class Transform:
    """Fit on activations h [N, d] with role_id [N] (int64 index into ROLES)."""

    def __init__(self, variant, h, role_id):
        self.variant = variant
        h = h.float()
        if variant == "global":
            mu = h.mean(0)
            s = ((h - mu).pow(2).sum(1).mean() / h.shape[1]).sqrt()
            self.mu, self.s = mu[None].repeat(len(ROLES), 1), s.repeat(len(ROLES))
        else:
            mus, ss = [], []
            for r in range(len(ROLES)):
                hr = h[role_id == r]
                mu = hr.mean(0)
                mus.append(mu); ss.append(((hr - mu).pow(2).sum(1).mean() / h.shape[1]).sqrt())
            self.mu, self.s = torch.stack(mus), torch.stack(ss)
        assert torch.isfinite(self.mu).all() and torch.isfinite(self.s).all() and (self.s > 0).all()

    def fwd(self, h, role_id):
        return (h.float() - self.mu[role_id]) / self.s[role_id, None]

    def inv(self, x, role_id):
        return self.mu[role_id] + self.s[role_id, None] * x
