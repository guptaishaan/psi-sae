"""All settings of the project in one place, plus the site-specific paths.

    python -m psi_sae.config            -> writes runs/config.resolved.json and prints its sha256

Every stage loads the resolved file and stores its hash with its outputs; nothing reads defaults from
code. To run at another site, edit CONFIG["env"] (where the Psi code, checkpoint and token data live)
and run the command above once.

Output locations (override with environment variables):
    PSI_SAE_RUNS   all outputs: shards, SAEs, reports, the autointerp tree   (default: <repo>/runs)
    PSI_SAE_LOGS   logs of jobs started by the pipeline drivers                (default: <repo>/logs)
"""
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.abspath(os.environ.get("PSI_SAE_RUNS", os.path.join(REPO, "runs")))
LOGS = os.path.abspath(os.environ.get("PSI_SAE_LOGS", os.path.join(REPO, "logs")))
RESOLVED = os.path.join(RUNS, "config.resolved.json")

CONFIG = {
    # ---- environment bindings (the plan's "decisions required": best available on this node) ----
    "env": {
        "ccwm_root": "/ccn2/u/klemenk/Code/ccwm",
        "checkpoint": "/ccn2/u/khaiaw/Code/ccwm/out/PSI2_8B_RGBCFDT_VL_Instruct_v2/model_01200000",
        "adapter": None,                       # no adapter weights identified -> transfer arm blocked
        "train_yaml": "/ccn2/u/khaiaw/Code/ccwm/ccwm/psi2/training_runs/"
                      "20260531_8B_RGBCFDT_VL_Instruct_v2_TPUv5e.yaml",
        "path_map": [["/bvd2/", "/ccn2/dataset/bvd2/codes/"],
                     ["/vision_text/", "/ccn2b/dataset/btd/codes/"],
                     ["/text/text/", "/ccn2b/dataset/btd/codes/text/"]],
        # plan sequence family -> dataset groups of the checkpoint's training config
        "families": {
            "video_qa": ["image_vqa", "image_captions", "global_vqa"],
            "geometry_prediction": ["vision", "global_text_to_camera_depth", "local_text_to_camera_depth"],
            "counterfactual_simulation": ["global_captions_counterfactuals", "local_captions_counterfactuals"],
            "spatial_reasoning": ["spatial_cot_phase_1"],
        },
        # per-group sampling weights inside a family (overrides the training yaml); COCO captions raised
        "group_weights": {"image_captions": 2.0, "image_vqa": 1.0},
        "max_seq_len": 4096,
        "precision": "bfloat16",
    },
    # ---- hook, data, SAE and optimiser settings ----
    "hook": {"block": 24, "zero_based": True, "site": "block output (after both residual additions)",
             "adapter": "off"},
    "data": {
        "sequence_quotas": {"video_qa": 0.25, "geometry_prediction": 0.25,
                            "counterfactual_simulation": 0.30, "spatial_reasoning": 0.20},
        "position_quotas": {"rgb": 0.35, "geometry": 0.25, "text": 0.25, "pointer": 0.15},
        "context_mix": {"teacher_forced": 0.70, "rollout": 0.30},
        "splits": [["train", 0.80], ["threshold_calibration", 0.01], ["sae_validation", 0.02],
                   ["feature_discovery", 0.02], ["break_tests", 0.02], ["label_validation", 0.03],
                   ["final_test", 0.10]],
        "split_seed": 0,
        "shard_rows": 32768, "max_vectors_per_clip": 256, "max_content_positions_per_patch": 2,
    },
    "sae": {"d_in": 4096, "n_features": 65536, "k": 64,
            "matryoshka_prefixes": [2048, 6144, 14336, 30720, 65536], "matryoshka_weights": [0.2] * 5,
            "init": "unit-norm gaussian decoder columns; encoder = decoder^T; biases zero"},
    # per-role chosen by the user after the Dec 1 normalisation test (runs/normtest/report.json)
    "normalization": {"n_fit": 1_000_000, "kind": "per input role: mean vector + one scalar RMS scale",
                      "roles": ["rgb", "geometry", "text", "pointer"]},
    "optimizer": {"name": "adam", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
                  "grad_clip": 1.0, "batch": 4096, "microbatch": 1024,
                  "matmul_dtype": "bfloat16", "master_dtype": "float32", "ema": False},
    "lr": {"sweep": [1e-4, 3e-4, 1e-3], "sweep_vectors": 5_000_000, "sweep_warmup": 100,
           "pilot_warmup": 500, "schedule": "cosine", "final_frac": 0.10},
    # pilot: collection runs toward 50M with no fixed stop; fixture is built in chunks so GPUs start early.
    # target_vectors: user-approved 30M (plan: 50M); collection also stops when free disk < disk_reserve_gb.
    # sweep LRs are 1e-4/3e-4/1e-3 (plan: 3e-5/1e-4/3e-4) after the Dec 1 normalisation test; both normalisations are run.
    "pilot": {"vectors": 50_000_000, "target_vectors": 30_000_000, "disk_reserve_gb": 50,
              "seeds": [0, 1, 2], "checkpoint_every": 5000, "seed": 1,
              "window_clips": 128, "vision_paths": 10,
              "chunks": [{"seed": 10, "after": [], "n": {"video_qa": 4000, "geometry_prediction": 4000,
                                            "counterfactual_simulation": 4800, "spatial_reasoning": 3200}},
                         {"seed": 11, "after": [0, 2],
                          "n": {"video_qa": 46000, "geometry_prediction": 46000,
                                "counterfactual_simulation": 55200, "spatial_reasoning": 36800}},
                         # chunk 2: built in parallel parts on node14 to bridge the slow chunk-1 build
                         {"seed": 2000, "after": [0],
                          "n": {"video_qa": 10000, "geometry_prediction": 10000,
                                "counterfactual_simulation": 12000, "spatial_reasoning": 8000},
                          "parts": {"video_qa": 2, "geometry_prediction": 8,
                                    "counterfactual_simulation": 6, "spatial_reasoning": 1}}],
              "collect_order": [0, 2, 1]},
    # Retrain registered 2026-12-02 after the pilot report, approved by the user: at the sweep-selected
    # LR 1e-3 dead features grew past the 20% gate over the full-length run (TopK 31-45%). 3e-4 had 0% dead
    # in the sweep; 5.5e-4 is a single-seed probe between the two. This is a post-hoc LR change (the plan's
    # rule would have stopped); the 1e-3 pilot results stay on record in runs/pilot/sae and MORNING_REPORT.md.
    "retrain": {"out": "sae2", "lr": "3e-4", "seeds": [0, 1, 2],
                "recipes": [["batchtopk", "per_role"], ["topk", "per_role"], ["topk", "global"]],
                "probe": {"lr": "5.5e-4", "seed": 0, "recipes": [["batchtopk", "per_role"], ["topk", "per_role"]]}},
    "auxk": {"k_aux": 512, "dead_after_vectors": 1_000_000, "weight": 1 / 32, "max_consecutive_skips": 10},
    "threshold": {"match": "paired TopK mean L0", "flag_l0_diff": 2},
    "gates": {"explained_variance": 0.70, "max_inactive": 0.20, "ce_recovery": 0.80,
              "ce_increase_max": 0.05, "min_passing_seeds": 2},
    # ---- preflight normalisation test: one shared scale (A) vs one mean+scale per input role (B) ----
    "normtest": {"n_clips": 4000, "n_features": 16384, "k": 64, "lrs": [1e-4, 3e-4], "epochs": 10,
                 "batch": 4096, "warmup": 100, "seed": 0, "splice_clips": 100, "vision_paths": 10,
                 "window_clips": 128},
    # ---- smoke-test overrides (tiny SAE; everything else as above) ----
    "smoke": {"n_clips": 40, "n_features": 4096, "matryoshka_prefixes": [128, 384, 896, 1920, 4096],
              "batch": 1024, "microbatch": 256, "updates": 2, "lr": 1e-4, "seed": 0,
              "geometry_vision_paths": 4},
}


def canonical(cfg):
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def config_hash(cfg):
    return hashlib.sha256(canonical(cfg).encode()).hexdigest()


def load():
    """Load the resolved config; refuse to run if it differs from this file."""
    cfg = json.load(open(RESOLVED))
    if canonical(cfg) != canonical(json.loads(canonical(CONFIG))):
        raise RuntimeError("runs/config.resolved.json differs from config.py: reconcile before running")
    return cfg, config_hash(cfg)


def setup_ccwm(cfg):
    if cfg["env"]["ccwm_root"] not in sys.path:
        sys.path.insert(0, cfg["env"]["ccwm_root"])


if __name__ == "__main__":
    os.makedirs(RUNS, exist_ok=True)
    json.dump(json.loads(canonical(CONFIG)), open(RESOLVED, "w"), indent=1, sort_keys=True)
    print(RESOLVED, config_hash(CONFIG))
