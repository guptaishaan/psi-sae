# Replication

Every script is run as a module from the repository root and documents its arguments and outputs in its docstring.

## Without the model

The small result files under `results/` are enough for the tests, figures and tables.

```bash
pip install -e .
python tests/test_sae.py && python tests/test_seedmatch.py
export PSI_SAE_RUNS=results
python -m psi_sae.figures.lr_dead_features     # dead features vs learning rate
python -m psi_sae.figures.prefix_curve         # variance explained by the first N features
python -m psi_sae.figures.colour_wheels        # hue ring, hue-selective features
python -m psi_sae.figures.tables               # SAE metrics, validated features
python -m psi_sae.color.recolour_stats         # recolouring experiment
```

Figures are written to `figures/`.

## Setup for a full run

Ψ-0.6, its tokenizers and its training data are private. Everything that touches them goes through
`psi_sae/psi_model.py` (load the model, hook block 24), `psi_sae/data/make_fixture.py` (Ψ's dataloader) and
`psi_sae/autointerp/render.py` (decode tokens to pictures).

1. `pip install -e .` in an environment that can import the Ψ code base (`ccwm`).
2. Edit `CONFIG["env"]` in `psi_sae/config.py`: where the Ψ code, the checkpoint, its training yaml and the token
   datasets live. All other settings are in the same file.
3. `python -m psi_sae.config` writes `runs/config.resolved.json`. Every stage refuses to run if this file and
   `config.py` disagree, and stores the config hash with its outputs.
4. `(cd <checkpoint dir> && sha256sum *) > runs/checkpoint.sha256` records which weights were used.

Outputs go to `runs/` and job logs to `logs/` (change with `PSI_SAE_RUNS`, `PSI_SAE_LOGS`).

## 1. Data collection

```bash
NGPU=8 scripts/collect.sh         # sample clips (CPU), then collect on 8 GPUs; workers can be stopped and restarted
```

Freezing the shard list and verifying it (checksums, role and family totals) is the first step of
`psi_sae.pipeline.sweep_and_pilot` below. It writes `runs/pilot/collection_report.json`.

## 2. SAE training and evaluation

The two drivers in `psi_sae/pipeline/` queue jobs on free GPUs, skip work that already exists, apply the pass
thresholds and write a report.

| Step | Command | Result |
|---|---|---|
| Normalisation test (global vs per-role, 16k SAE) | `scripts/normtest.sh` | `normtest/report.json` |
| Learning-rate sweep, 12 short runs | `scripts/lr_sweep.sh GPU ARM NORM` for each of the 4 recipes | `pilot/sweep/` |
| Sweep evaluation, rate selection, full-length runs at 1e-3 | `python -m psi_sae.pipeline.sweep_and_pilot` | `pilot/gate_report.json` |
| Retrain at 3e-4, 3 recipes × 3 seeds | `python -m psi_sae.pipeline.retrain` | `pilot/retrain_gate_report.json` |
| 16k pilot SAE | `scripts/pilot_16k.sh GPU` | `pilot/sae16k/` |

The main SAE is `runs/pilot/sae2/batchtopk_per_role_lr3e-4_s0`.

## 3. Automated interpretability

Agents are headless Claude Code processes. Each runs in a fresh folder holding only the pictures it may see, with
one tool (Read), and its transcript is checked afterwards for reads outside that folder. Set `PSI_SAE_AGENT_WORK` to
a folder outside the repository for these work folders, and `AUDIT_LABEL_MODEL` to change the proposer and tester
model.

```bash
T=m3e4s0; RUN=runs/pilot/sae2/batchtopk_per_role_lr3e-4_s0
python -m psi_sae.autointerp.clips                                        # held-out clips per split, leakage check
scripts/index.sh $T 30000 $RUN                                            # every feature activation at every token
for s in feature_discovery break_tests label_validation; do python -m psi_sae.autointerp.stats --tag $T --split $s; done
python -m psi_sae.autointerp.select --tag $T --seedmatch runs/pilot/sae2/seedmatch_batchtopk_per_role.pt
python -m psi_sae.autointerp.gather --tag $T --features shortlist --neighbors 32 --position
python -m psi_sae.autointerp.select --tag $T --final                      # -> selection.json (group_A = the 40 features)
python -m psi_sae.autointerp.planted --tag $T                             # planted control features
python -m psi_sae.autointerp.examples --tag $T --features 1377 3823 ...   # GPU, draws the example pictures
python -m psi_sae.autointerp.label --tag $T --features 1377 3823 ...      # proposers, tester, scorer
python -m psi_sae.autointerp.score --tag $T
python -m psi_sae.autointerp.controls --tag $T --report
python -m psi_sae.autointerp.ablate --tag $T --features 1377 3823 ...
```

## 4. Colour analysis

Needs `psi_sae.autointerp.planted` to have run once: it writes the table that maps a patch's first token to its
mean colour.

```bash
for s in feature_discovery label_validation break_tests; do python -m psi_sae.color.feature_tuning --tag m3e4s0 --split $s; done
python -m psi_sae.color.hue_features --tag m3e4s0 --seedmatch runs/pilot/sae2/seedmatch_batchtopk_per_role.pt
python -m psi_sae.color.raw_activations && python -m psi_sae.color.hue_ring
for i in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$i python -m psi_sae.color.recolour --worker $i --nworkers 5 & done; wait
python -m psi_sae.color.recolour_stats
```

## Result files

`results/` mirrors the layout of `runs/` but holds only the small report files: the collection report, every
evaluation and seed-matching report, the selected features with their scores and descriptions, the ablations, and
the colour analysis. Activations, SAE weights, example pictures and agent transcripts are not included.
