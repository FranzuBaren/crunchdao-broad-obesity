# Part 2: combinatorial (two-gene) perturbation effects

CrunchDAO competition: broad-obesity-2.

This model predicts the single-cell expression response to held-out combinatorial (two-gene) perturbations. It builds on Part 1 and adds Delta-SVD eigen-perturbations extracted from the known deltas, Ridge out-of-distribution transfer from known to held-out targets at single-cell scale, delta denoising by projection onto the leading eigen-perturbations, and an additive transcription-factor to target biological prior on OOD-touching pairs using curated master-regulator panels (PPARG, SREBF1, FOXO1, CEBPD, ChREBP/MLXIPL, CREB1).

Files: main.py is the submission entry point (train and infer), requirements.txt lists the dependencies, and Method_description.md is the method write-up.

Install dependencies with: pip install -r requirements.txt . The code follows the CrunchDAO submission format and is pushed with the crunch CLI against the broad-obesity-2 competition. The competition data is distributed by CrunchDAO and is not included here.
