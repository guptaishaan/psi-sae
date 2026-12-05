"""Unit tests of the matching: brute force on small random graphs, and recovery of a known permutation."""
import itertools
import numpy as np
import torch
from psi_sae.sae import seedmatch as SM

rng = np.random.default_rng(0)
# 1. exactness against brute force on small dense problems
for trial in range(200):
    n, m = rng.integers(2, 6), rng.integers(2, 6)
    W = rng.random((n, m)); W[rng.random((n, m)) < 0.5] = 0
    i, j = np.nonzero(W); w = W[i, j]
    thr = 0.3
    mi, mj, mw = SM.max_weight_matching(i, j, w, thr)
    assert len(set(mi)) == len(mi) and len(set(mj)) == len(mj)
    assert all(W[a, b] >= thr for a, b in zip(mi, mj))
    Wt = np.where(W >= thr, W, 0); best = 0.0
    for k in range(0, min(n, m) + 1):
        for rows in itertools.combinations(range(n), k):
            for cols in itertools.permutations(range(m), k):
                if all(Wt[r, c] > 0 for r, c in zip(rows, cols)):
                    best = max(best, sum(Wt[r, c] for r, c in zip(rows, cols)))
    assert abs(mw.sum() - best) < 1e-9, (trial, mw.sum(), best)
# 2. known permutation with noise is recovered; unrelated features stay unmatched
g = torch.Generator().manual_seed(0)
A = torch.nn.functional.normalize(torch.randn(500, 64, generator=g), dim=1)
perm = torch.randperm(500, generator=g)
B = A[perm] + 0.05 * torch.randn(500, 64, generator=g)
B[:100] = torch.randn(100, 64, generator=g)            # 100 features of B replaced by unrelated directions
B = torch.nn.functional.normalize(B, dim=1)
i, j, w = SM.neighbour_edges(A, B, k=32, chunk=128)
mi, mj, mw = SM.max_weight_matching(i, j, w, 0.7)
truth = {int(perm[b]): b for b in range(100, 500)}
assert len(mi) == 400 and all(truth.get(int(a)) == int(b) for a, b in zip(mi, mj)), len(mi)
print("seedmatch tests passed: 200 brute-force cases exact; permutation recovered (400/400, 100 unrelated unmatched)")
