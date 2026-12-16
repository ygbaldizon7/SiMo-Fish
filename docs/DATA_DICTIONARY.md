# Data dictionary

## Annotated collection

`data/annotated/images/` contains the 244 session-identifiable 1920 x 1080 benchmark images. `data/annotated/labels/` contains matching YOLO polygon labels, one fish instance per nonempty row:

```text
0 x1 y1 x2 y2 ... xK yK
```

Coordinates are normalized by image width and height. These annotations identify fish instances within each image; they do not provide persistent identities, head/tail landmarks, or behavioral classes.

`data/metadata/dataset_manifest.csv` records image name, session, split, instance count, width and height.

## Retained result collections

| Directory | Contents |
|---|---|
| `data/results/test_tracking/` | Held-out segmentation rows, tracker outputs, protocol and TEST image manifest |
| `data/results/test_analysis/` | Silver reference, frame matches, tracking agreement, individual/group descriptor pairs and TEST statistics |
| `data/results/validation_analysis/` | Validation descriptor pairs and statistics |
| `data/results/controlled_error/` | Controlled perturbation descriptor pairs and summaries |

Compressed CSV files use the `.csv.gz` extension and can be read directly with pandas.

## Principal schemas

- **Tracks:** frame, numerical track ID, centroid coordinates and tracker-state fields.
- **Silver observations:** frame, Silver tracklet ID, centroid, image-space fish scale and cross-model evidence.
- **Frame matches:** clip, reference tier, method, frame, reference ID, predicted ID and centroid errors.
- **Individual descriptor pairs:** paired reference/prediction values for mean speed, speed variability, cumulative distance, net displacement, path efficiency and mean absolute turning rate.
- **Group descriptor pairs:** nearest-neighbor distance, dispersion, convex-hull area, mean group speed and polarization on matched fish subsets.
- **Perturbation pairs:** scenario, severity, replicate, application flag, and paired reference/perturbed descriptor values.

Positions and distances are in pixels, speeds in pixels/s, areas in pixels^2, turning rate in rad/s; path efficiency and polarization are dimensionless.
