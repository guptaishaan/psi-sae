# Retrain report (LR 3e-4, plus 5.5e-4 probe)

Finished 2026-12-02 16:55.

| run | result | EV | EV rgb | EV geometry | EV text | dead | L0 | CE recovery | CE rec. text |
|---|---|---|---|---|---|---|---|---|---|
| batchtopk_per_role_lr3e-4_s0 | PASS | 0.811 | 0.779 | 0.813 | 0.830 | 0.001 | 64.5 | 0.987 | 0.954 |
| batchtopk_per_role_lr3e-4_s1 | PASS | 0.812 | 0.780 | 0.814 | 0.832 | 0.001 | 64.0 | 0.986 | 0.959 |
| batchtopk_per_role_lr3e-4_s2 | PASS | 0.812 | 0.780 | 0.815 | 0.832 | 0.001 | 64.5 | 0.986 | 0.964 |
| batchtopk_per_role_lr5.5e-4_s0 (probe) | PASS | 0.822 | 0.791 | 0.824 | 0.848 | 0.002 | 64.9 | 0.988 | 0.970 |
| topk_per_role_lr3e-4_s0 | PASS | 0.823 | 0.782 | 0.844 | 0.875 | 0.005 | 64.0 | 0.982 | 0.983 |
| topk_per_role_lr3e-4_s1 | PASS | 0.823 | 0.782 | 0.845 | 0.876 | 0.006 | 64.0 | 0.983 | 0.983 |
| topk_per_role_lr3e-4_s2 | PASS | 0.824 | 0.783 | 0.845 | 0.876 | 0.005 | 64.0 | 0.983 | 0.983 |
| topk_per_role_lr5.5e-4_s0 (probe) | PASS | 0.827 | 0.787 | 0.848 | 0.881 | 0.047 | 64.0 | 0.984 | 0.985 |
| topk_global_lr3e-4_s0 | PASS | 0.824 | 0.787 | 0.837 | 0.785 | 0.007 | 64.0 | 0.983 | 0.946 |
| topk_global_lr3e-4_s1 | PASS | 0.824 | 0.787 | 0.838 | 0.792 | 0.006 | 64.0 | 0.983 | 0.949 |
| topk_global_lr3e-4_s2 | PASS | 0.824 | 0.787 | 0.837 | 0.787 | 0.006 | 64.0 | 0.983 | 0.948 |

| recipe | seeds passing | stable features | matched pairs at cos 0.70 | passes |
|---|---|---|---|---|
| batchtopk_per_role | 3/3 | 472 | [1010, 958, 1038] | YES |
| topk_per_role | 3/3 | 1072 | [2270, 2281, 2257] | YES |
| topk_global | 3/3 | 695 | [1355, 1439, 1360] | YES |

| run | RGB-depth links | fire on both | RGB-flow links |
|---|---|---|---|
| batchtopk_per_role_lr3e-4_s0 | 227 | 1435 | 13 |
| topk_per_role_lr3e-4_s0 | 335 | 2078 | 22 |
| topk_global_lr3e-4_s0 | 384 | 2074 | 19 |
| batchtopk_per_role_lr5.5e-4_s0 | 256 | 1489 | 21 |
| topk_per_role_lr5.5e-4_s0 | 394 | 2105 | 30 |

Failed jobs: none
