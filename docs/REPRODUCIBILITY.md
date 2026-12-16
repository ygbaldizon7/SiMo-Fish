# Reproducibility scope

## CPU numerical replay

`python scripts/reproduce.py` verifies repository checksums, audits the 244-image session-identifiable benchmark derivative, and recomputes the reported behavioral-fidelity, controlled-error, and tracking-agreement summaries from the retained experimental outputs. Numerical comparisons use identical row keys and fail when rows are missing, duplicated, or materially different.

The replay covers:

- the 72-image held-out segmentation TEST manifest;
- TEST and Validation behavioral descriptor statistics;
- controlled centroid-noise, missing-observation, contiguous-gap, and identity-contamination summaries;
- TEST per-tracklet, per-clip, and aggregate agreement with the automatic Silver reference.

The numerical tolerances are `atol=1e-7` and `rtol=1e-8`, with matching NaN positions required.

## Statistical definitions

For each descriptor, finite reference/prediction pairs are retained jointly. The replay reports MAE, RMSE, sMAPE, Lin's concordance correlation coefficient, Bland-Altman bias and descriptive limits of agreement. Clip-cluster bootstrap intervals use 2000 resamples and seed 42, matching the reported analysis.

## GPU procedures

Detector training/evaluation and FP-MAFT inference are separate procedures. The final detector-training/TEST environment reported for the study used Python 3.13.15, PyTorch 2.11.0+cu128, CUDA 12.8, Ultralytics 8.4.150, and an NVIDIA Tesla T4. Hardware and library differences can change timing and, in some cases, exact decoded frames.

The source videos are not duplicated in this package. Their expected filenames are listed in `configs/external_assets.json`. FP-MAFT additionally requires SAM 2.1 Hiera base-plus and the matching SAM2 configuration/source installation.

## Data integrity

`checksums.json` records SHA-256 hashes for the packaged reproducibility materials. Model checkpoint hashes are also fixed in `configs/test_protocol.json`. New runs must be written under `runs/` and must not replace files in `data/results/`.

The complete 325-image audit is represented in `data/metadata/dataset_manifest.csv`; the 81 generic-session images excluded from the benchmark are not duplicated in this minimal package.
