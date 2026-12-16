# FP-MAFT inference

`src/simofish_repro/fpmaft.py` contains the FP-MAFT tracking implementation. `scripts/run_fpmaft.py` decodes the centered 20-second clip defined by the TEST protocol, performs YOLO26 instance segmentation, initializes SAM2 temporal memory, and runs the fixed-population tracker with 30 numerical identities and a 2-second temporal initialization period.

## Requirements

Use a CUDA-capable environment with:

- the included `models/yolo26s-seg-paired.pt`;
- PyTorch compatible with the installed CUDA runtime;
- Ultralytics 8.4.150;
- OpenCV, NumPy, pandas and SciPy;
- FFmpeg available on `PATH`;
- SAM 2.1 Hiera base-plus checkpoint and the matching SAM2 source/configuration.

Install the Python inventory in `requirements-inference.txt`, then install a CUDA-compatible PyTorch build and the required SAM2 package/source.

## Execution

Run a file/hash preflight first:

```bash
python scripts/run_fpmaft.py \
  --video /path/to/source.mp4 \
  --session 20250218120550 \
  --sam2-checkpoint /path/to/sam2_checkpoint.pt \
  --sam2-config <sam2-config-id> \
  --output runs/fpmaft_session1 \
  --check-only
```

Remove `--check-only` to execute inference. The output contains the decoded frames, tracker outputs and a `run_manifest.json` with input hashes and software versions. Use a new output directory for every run.

The three recorded TEST clips contain 382, 399 and 397 decoded frames, corresponding to 19.10, 19.95 and 19.85 frames/s. A different FFmpeg/runtime combination can yield a different decode and should be recorded as a new execution.
