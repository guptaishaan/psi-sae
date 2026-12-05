# Sparse autoencoders on a video world model

Sparse autoencoders (SAEs) trained on [Ψ-0.6](https://neuroailab.github.io/psi-website/blog/psi-0-6.html), an 8B-parameter world model that reads RGB, depth, optical flow,
camera pose and text as one token sequence. We collect activations from the model, train and evaluate SAEs, label
their features with language-model agents, and study how the model stores colour.

**Main findings**

- A 65,536-feature Matryoshka BatchTopK SAE explains 81% of the variance in held-out activations and keeps 98.7% of
  the model's prediction quality when its reconstruction is spliced back in.
- Some features fire on both the RGB token and the depth token of the same image location.
- The model arranges hue on a wheel. 61 SAE features split that wheel into slices, and an RGB patch's colour can be
  read from the depth token at the same location.

<p><img src="figures/hue_ring.png" width="330"> <img src="figures/hue_features.png" width="330"></p>

## Code

| Folder | What it does |
|---|---|
| [psi_sae/data/](psi_sae/data/) | Samples clips with Ψ's dataloader, collects block-24 activations, stores and loads them. |
| [psi_sae/sae/](psi_sae/sae/) | The SAE (TopK and Matryoshka BatchTopK), training, evaluation, and matching features across seeds. |
| [psi_sae/pipeline/](psi_sae/pipeline/) | Drivers for the learning-rate sweep and the full training runs. |
| [psi_sae/autointerp/](psi_sae/autointerp/) | Feature labelling: filters, example pictures, proposer / tester / scorer agents, controls, ablation. |
| [psi_sae/color/](psi_sae/color/) | Colour analysis: hue-selective features, the hue ring, hue read-outs, the recolouring experiment. |
| [psi_sae/figures/](psi_sae/figures/) | Scripts for the figures and tables. |
| [results/](results/) | Small result files, enough to regenerate every figure and table. |

Ψ-0.6 and its data are private, so the steps that run the model need lab access. The SAE code, the tests and the
figure scripts run anywhere.

Commands to reproduce each step are in [REPLICATION.md](REPLICATION.md).
