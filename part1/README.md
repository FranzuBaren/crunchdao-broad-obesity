# Part 1: single-gene perturbation effects

CrunchDAO competition: broad-obesity-1.

This model predicts the single-cell expression response to held-out single-gene perturbations. It combines per-program low-rank covariance noise, KNN-adaptive (neighbour-based) covariance, leave-one-out tuned noise scaling via an MMD proxy, gene-regulatory features, a dedicated model for the highly variable genes, control-versus-perturbed delta features, and a leave-one-out blended ensemble of Ridge, KNN and gene-level regression with signature-based program proportions.

Files: main.py is the submission entry point (train and infer), requirements.txt lists the dependencies, and Method_Description.md is the full method write-up.

Install dependencies with: pip install -r requirements.txt . The code follows the CrunchDAO submission format and is pushed with the crunch CLI against the broad-obesity-1 competition. The competition data is distributed by CrunchDAO and is not included here.
