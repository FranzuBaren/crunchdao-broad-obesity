# Method Description

## Overview

Crunch 2 (combinatorial two-gene perturbations), "Perturbation Space
Projection". The method models perturbation effects directly in delta space
rather than in cell space. It builds a low-dimensional basis of
eigen-perturbations from the known single-gene deltas, transfers those deltas to
the held-out (out-of-distribution) targets by ridge regression across cells,
denoises the predicted delta by projecting it onto the leading
eigen-perturbations, and generates cells by adding the clean delta to sampled
control (NC) cells.

## Method

1. Delta-SVD. SVD on the known delta vectors (perturbed minus control) yields
   eigen-perturbations, the directions a CRISPR knockout can move the
   transcriptome in this cell type. In the final run, 6 components explained
   about 0.94 of the delta variance.
2. Ridge OOD transfer. For the unknown targets (CEBPD, CREB1, FOXO1, MLXIPL,
   PPARG, PPARG2, SREBF1), ridge regression on roughly 90K cells predicts OOD
   expression from the known perturbations; the coefficients weight the transfer
   of known deltas, and correlated predictors are auto-deduplicated.
3. Transcription-factor prior. For the OOD master regulators, a curated
   TF-to-target prior is injected additively on the ridge residual.
4. Delta denoising. The combined delta is projected onto the top
   eigen-perturbations to strip components that do not resemble a real CRISPR
   response.
5. Cell generation. 100 control (NC) cells are sampled and the clean delta is
   added; a baseline subspace projection (BSP) on the score genes is applied,
   and program proportions are predicted separately.

## Data and resources

Uses only the provided competition data: obesity_challenge_2.h5ad (90,815 cells
by 36,601 genes), a local ground-truth file for validation, and the
score_genes_2, predict_perturbations_2, score_perturbations_2 and
signature_genes.csv files. No external datasets and no pretrained models.
Implemented with numpy, pandas, scipy, scikit-learn and PyTorch (GPU if
available, CPU fallback).
