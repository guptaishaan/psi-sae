# Pilot report (written by run_overnight.py)

Finished 2026-12-02 05:42. Primary normalisation: **global** (same-patch RGB-depth links on the sweep SAEs: {'per_role': 296, 'global': 301}).

Collection: 26.32M vectors in 804 shards (stopped: disk reserve reached); bad shards: 0.
Input-role shares: {'rgb': 0.43, 'geometry': 0.253, 'pointer': 0.184, 'text': 0.133}

## Learning rates selected by the sweep

| recipe | LR | flag |
|---|---|---|
| topk_per_role | 1e-3 |  |
| batchtopk_per_role | 1e-3 |  |
| topk_global | 1e-3 |  |
| batchtopk_global | 1e-3 |  |

## Gates per run (EV >= 0.7, dead <= 0.2, CE recovery >= 0.8)

| run | result | EV | EV rgb | EV geometry | EV text | dead | L0 | CE recovery | CE rec. text |
|---|---|---|---|---|---|---|---|---|---|
| topk_per_role_s0 | FAIL | 0.829 | 0.791 | 0.848 | 0.870 | 0.442 | 64.0 | 0.985 | 0.984 |
| topk_per_role_s1 | FAIL | 0.829 | 0.791 | 0.848 | 0.870 | 0.453 | 64.0 | 0.986 | 0.982 |
| topk_per_role_s2 | FAIL | 0.830 | 0.791 | 0.848 | 0.870 | 0.431 | 64.0 | 0.985 | 0.983 |
| batchtopk_per_role_s0 | PASS | 0.830 | 0.802 | 0.831 | 0.856 | 0.010 | 65.2 | 0.989 | 0.977 |
| batchtopk_per_role_s1 | FAIL | 0.826 | 0.796 | 0.827 | 0.846 | 0.316 | 65.3 | 0.989 | 0.971 |
| batchtopk_per_role_s2 | FAIL | 0.824 | 0.794 | 0.826 | 0.841 | 0.212 | 65.3 | 0.989 | 0.965 |
| topk_global_s0 | FAIL | 0.830 | 0.795 | 0.841 | 0.808 | 0.313 | 64.0 | 0.986 | 0.965 |
| topk_global_s1 | FAIL | 0.830 | 0.795 | 0.842 | 0.818 | 0.313 | 64.0 | 0.986 | 0.967 |
| topk_global_s2 | FAIL | 0.830 | 0.795 | 0.842 | 0.817 | 0.310 | 64.0 | 0.987 | 0.967 |
| batchtopk_global_s0 | PASS | 0.832 | 0.815 | 0.808 | 0.612 | 0.013 | 65.0 | 0.987 | 0.731 |
| batchtopk_global_s1 | PASS | 0.832 | 0.814 | 0.808 | 0.610 | 0.013 | 65.2 | 0.987 | 0.707 |
| batchtopk_global_s2 | PASS | 0.833 | 0.815 | 0.809 | 0.607 | 0.013 | 65.1 | 0.987 | 0.708 |

## Per recipe

| recipe | seeds passing | stable features (need 20) | matched pairs at cos 0.70 | recipe passes |
|---|---|---|---|---|
| topk_per_role | 0/3 | 2920 | [7851, 7901, 7809] | NO |
| batchtopk_per_role | 1/3 | 1566 | [4003, 3661, 3597] | NO |
| topk_global | 0/3 | 2084 | [3497, 3517, 3620] | NO |
| batchtopk_global | 3/3 | 1040 | [1792, 1809, 1808] | YES |

## Half data vs full data (TopK, global, seed 0)

EV 0.824 (half) vs 0.830 (full); dead 0.090 vs 0.313.

## Same-patch test on pilot seed-0 SAEs (features linking RGB and geometry of the same patch)

| run | RGB-depth links | fire on both | RGB-flow links |
|---|---|---|---|
| topk_per_role_s0 | 372 | 2047 | 29 |
| batchtopk_per_role_s0 | 292 | 1537 | 19 |
| topk_global_s0 | 437 | 2161 | 28 |
| batchtopk_global_s0 | 276 | 1675 | 17 |

## Jobs that failed

none

Not done here (see plan): rollout contexts, adapter transfer, rank-64 PCA baseline, lag-1 autocorrelation, absorption, bootstrap intervals.
