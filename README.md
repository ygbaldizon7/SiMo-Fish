# SiMo-Fish reproducibility repository

This repository contains the computational materials required to verify and reproduce the experiments reported in **Reliable Vision-Based Behavioral Phenotyping of Flathead Grey Mullet: Linking Instance Segmentation and Fixed-Population Multi-Object Tracking to Behavioral Measurement Fidelity**.

The repository is limited to scientific data, evaluated model checkpoints, cached detector outputs, retained experimental results, FP-MAFT source code, evaluation code, and environment/configuration files. Manuscript source and typesetting files are not part of this package.

## Included materials

- `data/annotated/`: 244-image session-identifiable benchmark derivative with YOLO polygon labels.
- `data/results/`: retained TEST, Validation, automatic-reference, behavioral-fidelity, and controlled-perturbation outputs used for numerical verification.
- `models/`: the three detector checkpoints used by the recorded experiments.
- `src/simofish_repro/fpmaft.py`: FP-MAFT implementation.
- `scripts/reproduce.py`: CPU recomputation of the reported statistical summaries.
- `scripts/run_fpmaft.py`: FP-MAFT inference on an input source video.
- `scripts/evaluate_segmentation.py`: held-out segmentation evaluation.
- `scripts/train_segmentation.py`: paired YOLO segmentation training using the documented recipe.

The original SiMo-Fish dataset is available from Mendeley Data, DOI **10.17632/rz62trmgpv.1**.

## Quick verification

Python 3.12 is used for the CPU replay:

```bash
python -m venv .venv
python -m pip install -r requirements-analysis.txt
python scripts/check_assets.py
python scripts/reproduce.py
python -m unittest discover -s tests -v
```

`runs/reproduction/verification.json` contains the numerical comparison report, and `runs/reproduction/tables/` contains the recomputed tables.

## Regenerate figures

After running `scripts/reproduce.py`, the numerical figures can be regenerated as vector PDF files with:

```bash
python scripts/generate_figures.py
```

The PDFs are written to `runs/reproduction/figures/`. The script regenerates the segmentation comparison, core tracking summaries, descriptor-specific heatmaps, Validation-to-TEST comparison, controlled perturbation curves, mean-speed agreement plots, and automatic-reference tier sensitivity analysis.

## Dataset split

| Split | Images | Fish instances |
|---|---:|---:|
| Training | 124 | 3017 |
| Validation | 48 | 1104 |
| Held-out TEST | 72 | 1612 |

The packaged benchmark contains the 244 session-identifiable images used for training, validation, and held-out TEST. `data/metadata/dataset_manifest.csv` also records the 81 generic-session images excluded from the principal benchmark, allowing the full audited collection totals (325 images, 7345 instances) to be traced without duplicating unused image files.

## FP-MAFT inference

Full temporal-memory inference requires CUDA, FFmpeg, the included YOLO26 checkpoint, and a local SAM 2.1 Hiera base-plus checkpoint with its matching SAM2 configuration/source installation. See `docs/INFERENCE.md`.

Example preflight:

```bash
python scripts/run_fpmaft.py \
  --video /path/to/source.mp4 \
  --session 20250218120550 \
  --sam2-checkpoint /path/to/sam2_checkpoint.pt \
  --sam2-config <sam2-config-id> \
  --output runs/fpmaft_session1 \
  --check-only
```

## Reproducibility scope

The CPU replay recomputes statistical summaries from retained paired descriptors, frame matches, reference observations, and perturbation outputs. It does not perform detector training or video inference. GPU procedures are provided separately so that new executions do not overwrite the retained evaluation outputs.

See `docs/REPRODUCIBILITY.md`, `docs/INFERENCE.md`, and `docs/DATA_DICTIONARY.md` for details.
