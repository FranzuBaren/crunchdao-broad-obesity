# crunchdao-broad-obesity

Submissions to the **Broad Institute Obesity ML Competition** hosted on
[CrunchDAO](https://hub.crunchdao.com), tackling the prediction of single-cell
transcriptomic responses to genetic perturbations in an obesity model system.

The competition is split into sequential parts. This repository collects two of
them:

| Part | Task | Code |
|------|------|------|
| **Part 1** | Predict the effect of held-out **single-gene** perturbations on single-cell gene expression | [`part1/`](part1/) |
| **Part 2** | Predict the effect of held-out **combinatorial (two-gene)** perturbations | [`part2/`](part2/) |

A technical note uniting both parts is in
[`note/technical-note.pdf`](note/technical-note.pdf) (LaTeX source alongside it).

Author: **Francesco Orsi** (CrunchDAO handle: `dull-francesco`).

---

## Problem setting

Each task provides single-cell RNA-seq data (AnnData / `.h5ad`) of control and
perturbed cells. The goal is to predict, for a set of held-out perturbation
targets, the full distribution of single-cell expression responses. Submissions
implement a `train()` / `infer()` interface, are pushed to the CrunchDAO cloud,
and are scored on held-out perturbations. The leaderboard combines several
metrics, including Pearson correlation of the perturbation delta, Maximum Mean
Discrepancy (MMD) between predicted and true cell populations, and an L1 term.

## Part 1: single-gene perturbations

Approach (see [`part1/Method_Description.md`](part1/) for the full write-up).
Key ingredients:

- Per-program low-rank covariance (rather than a single global one) for
  realistic, per-state noise.
- KNN-adaptive covariance: neighbour cells supply perturbation-specific noise.
- Leave-one-out CV tuning of the noise scale via an MMD proxy on training data.
- Gene-regulatory features: the target's expression-weighted influence on other
  genes.
- A dedicated model for the highly variable genes evaluated by Pearson, plus
  control-vs-perturbed delta features per gene.
- A multi-strategy ensemble (Ridge, KNN, gene-level regression) with LOO-tuned
  blending.
- Signature-based program scoring and a program-proportion model with
  Dirichlet-like normalization.

## Part 2: combinatorial (two-gene) perturbations

Approach (see [`part2/Method_description.md`](part2/) for the full write-up).
Key ingredients:

- Delta-SVD: eigen-perturbations extracted from the known single/observed deltas.
- Ridge out-of-distribution transfer from the known perturbations to the held-out
  (OOD) targets at single-cell scale.
- Delta denoising via projection onto the leading eigen-perturbations.
- A transcription-factor to target biological prior, injected additively on the
  Ridge residual for OOD-touching pairs, using curated master-regulator panels
  (e.g. PPARG, SREBF1, FOXO1, CEBPD, ChREBP/MLXIPL, CREB1).

## Reproducing

Each part is self-contained:

```bash
cd part1   # or part2
pip install -r requirements.txt
```

The code follows the CrunchDAO submission format. To run it on the competition
infrastructure, set up the competition project with the CrunchDAO CLI and push:

```bash
pip install crunch-cli --upgrade
crunch setup broad-obesity-1 <model-name> --token <your-token>   # or broad-obesity-2
# copy main.py, requirements.txt and the method description into the project
crunch push
```

Note: the raw competition data is distributed by CrunchDAO and is not included
here.

## Repository layout

```
crunchdao-broad-obesity/
├── part1/        # single-gene perturbation model
│   ├── main.py
│   ├── requirements.txt
│   └── Method_Description.md
├── part2/        # combinatorial two-gene perturbation model
│   ├── main.py
│   ├── requirements.txt
│   └── Method_description.md
├── .gitignore
└── README.md
```
