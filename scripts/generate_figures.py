from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METHOD_ORDER = [
    "FPMAFT_YOLO26",
    "MAFT_YOLO11dev",
    "LegacyIDManager30_YOLO11",
    "LegacyIDManager30_YOLO26",
]
METHOD_LABELS = {
    "FPMAFT_YOLO26": "FP26",
    "MAFT_YOLO11dev": "MAFT11-dev",
    "LegacyIDManager30_YOLO11": "Legacy11",
    "LegacyIDManager30_YOLO26": "Legacy26",
}
DESCRIPTOR_ORDER = [
    "mean_speed_px_s",
    "speed_std_px_s",
    "cumulative_distance_px",
    "net_displacement_px",
    "path_efficiency",
    "mean_abs_turn_rate_rad_s",
    "mean_nnd_px",
    "dispersion_px",
    "convex_hull_area_px2",
    "mean_group_speed_px_s",
    "polarization",
]
DESCRIPTOR_LABELS = {
    "mean_speed_px_s": "Mean speed",
    "speed_std_px_s": "Speed variability",
    "cumulative_distance_px": "Cumulative distance",
    "net_displacement_px": "Net displacement",
    "path_efficiency": "Path efficiency",
    "mean_abs_turn_rate_rad_s": "Turning rate",
    "mean_nnd_px": "Mean NND",
    "dispersion_px": "Dispersion",
    "convex_hull_area_px2": "Convex-hull area",
    "mean_group_speed_px_s": "Mean group speed",
    "polarization": "Polarization",
}


def save_pdf(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def figure6_segmentation(root: Path, outdir: Path) -> None:
    f = root / "data/results/test_analysis/FINAL_TEST_segmentation_metrics.csv.gz"
    df = read_csv(f)
    metrics = ["mask_precision", "mask_recall", "mask_mAP50", "mask_mAP50_95"]
    labels = ["Precision", "Recall", "mAP50", "mAP50:95"]
    x = np.arange(len(metrics))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for j, (_, row) in enumerate(df.iterrows()):
        vals = [row[m] for m in metrics]
        shift = (j - (len(df)-1)/2) * width
        ax.bar(x + shift, vals, width=width, label=row["model"].replace("s-seg-paired", ""))
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mask metric")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_pdf(fig, outdir / "Figure6_segmentation_metrics.pdf")


def figure7_tracking(root: Path, outdir: Path) -> None:
    df = read_csv(root / "runs/reproduction/tables/TEST_tracking_aggregate.csv")
    df = df[df["tier"].eq("core")].copy()
    df = df[df["method"].isin(METHOD_ORDER)].set_index("method").reindex(METHOD_ORDER).reset_index()
    specs = [
        ("silver_observation_coverage_mean", "silver_observation_coverage_sd", "Coverage", "Figure7a_coverage.pdf"),
        ("weighted_identity_purity_mean", "weighted_identity_purity_sd", "Identity purity", "Figure7b_identity_purity.pdf"),
        ("stable_tracklet_rate_mean", "stable_tracklet_rate_sd", "Stable tracklets", "Figure7c_stable_tracklets.pdf"),
    ]
    for mean_col, sd_col, ylabel, fname in specs:
        fig, ax = plt.subplots(figsize=(6.2, 4.3))
        x = np.arange(len(df))
        ax.errorbar(x, df[mean_col], yerr=df[sd_col], fmt="o", capsize=4)
        ax.set_xticks(x, [METHOD_LABELS[m] for m in df["method"]], rotation=15)
        ax.set_ylabel("Mean ± SD")
        ax.set_title(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        save_pdf(fig, outdir / fname)


def figure8_descriptor_heatmaps(root: Path, outdir: Path) -> None:
    df = read_csv(root / "runs/reproduction/tables/TEST_behavioral_fidelity_statistics.csv")
    df = df[df["tier"].eq("core") & df["method"].isin(METHOD_ORDER)].copy()
    for metric, title, fname in [
        ("sMAPE_percent", "Descriptor-specific sMAPE (%)", "Figure8a_sMAPE_heatmap.pdf"),
        ("CCC", "Descriptor-specific concordance (CCC)", "Figure8b_CCC_heatmap.pdf"),
    ]:
        pivot = df.pivot_table(index="descriptor", columns="method", values=metric, aggfunc="first")
        pivot = pivot.reindex(index=DESCRIPTOR_ORDER, columns=METHOD_ORDER)
        data = pivot.to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(7.7, 6.0))
        im = ax.imshow(data, aspect="auto")
        ax.set_xticks(np.arange(len(METHOD_ORDER)), [METHOD_LABELS[m] for m in METHOD_ORDER], rotation=20)
        ax.set_yticks(np.arange(len(DESCRIPTOR_ORDER)), [DESCRIPTOR_LABELS[d] for d in DESCRIPTOR_ORDER])
        ax.set_title(title)
        cbar = fig.colorbar(im, ax=ax)
        cbar.ax.set_ylabel("sMAPE (%)" if metric == "sMAPE_percent" else "CCC", rotation=90)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if np.isfinite(data[i, j]):
                    txt = f"{data[i,j]:.1f}" if metric == "sMAPE_percent" else f"{data[i,j]:.2f}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7)
        fig.tight_layout()
        save_pdf(fig, outdir / fname)


def figure9_generalization(root: Path, outdir: Path) -> None:
    val = read_csv(root / "runs/reproduction/tables/VALIDATION_core_method_behavioral_summary.csv")
    test = read_csv(root / "runs/reproduction/tables/TEST_core_method_behavioral_summary.csv")
    val = val[val["method"].isin(METHOD_ORDER)].set_index("method").reindex(METHOD_ORDER)
    test = test[test["method"].isin(METHOD_ORDER)].set_index("method").reindex(METHOD_ORDER)
    x = np.arange(len(METHOD_ORDER))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.bar(x - width/2, val["median_sMAPE_percent"], width=width, label="Validation")
    ax.bar(x + width/2, test["median_sMAPE_percent"], width=width, label="TEST")
    ax.set_xticks(x, [METHOD_LABELS[m] for m in METHOD_ORDER], rotation=15)
    ax.set_ylabel("Median descriptor sMAPE (%)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_pdf(fig, outdir / "Figure9_validation_to_TEST.pdf")


def figure10_perturbations(root: Path, outdir: Path) -> None:
    df = read_csv(root / "runs/reproduction/tables/controlled_error_behavior_summary.csv")
    keep = ["mean_speed_px_s", "cumulative_distance_px", "net_displacement_px", "mean_abs_turn_rate_rad_s"]
    labels = {d: DESCRIPTOR_LABELS[d] for d in keep}
    scenarios = [
        ("centroid_noise_fraction_scale", 100.0, "Noise / fish scale (%)", "Figure10a_centroid_noise.pdf"),
        ("random_missing", 100.0, "Missing observations (%)", "Figure10b_random_missingness.pdf"),
        ("contiguous_gap_s", 1.0, "Gap duration (s)", "Figure10c_contiguous_gap.pdf"),
        ("id_contamination_fraction_tracklets", 100.0, "Affected tracklets (%)", "Figure10d_identity_contamination.pdf"),
    ]
    for scenario, xscale, xlabel, fname in scenarios:
        fig, ax = plt.subplots(figsize=(6.6, 4.5))
        sub = df[df["scenario"].eq(scenario)]
        for descriptor in keep:
            q = sub[sub["descriptor"].eq(descriptor)].sort_values("severity")
            ax.plot(q["severity"] * xscale, q["mean_sMAPE_percent"], marker="o", label=labels[descriptor])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean sMAPE (%)")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        save_pdf(fig, outdir / fname)


def figure11_mean_speed(root: Path, outdir: Path) -> None:
    f = root / "data/results/test_analysis/behavioral_fidelity/individual_behavioral_fidelity_pairs.csv.gz"
    df = read_csv(f)
    d = df[df["tier"].eq("core") & df["method"].eq("FPMAFT_YOLO26")].copy()
    d = d[np.isfinite(d["ref_mean_speed_px_s"]) & np.isfinite(d["pred_mean_speed_px_s"])]

    # 11a: paired measurements
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for session, q in d.groupby("session", sort=True):
        ax.scatter(q["ref_mean_speed_px_s"], q["pred_mean_speed_px_s"], label=str(session), s=24)
    lo = min(d["ref_mean_speed_px_s"].min(), d["pred_mean_speed_px_s"].min())
    hi = max(d["ref_mean_speed_px_s"].max(), d["pred_mean_speed_px_s"].max())
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set_xlabel("Silver mean speed (px/s)")
    ax.set_ylabel("Prediction (px/s)")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_pdf(fig, outdir / "Figure11a_mean_speed_paired.pdf")

    # 11b: Bland-Altman
    pair_mean = (d["ref_mean_speed_px_s"].to_numpy() + d["pred_mean_speed_px_s"].to_numpy()) / 2
    diff = d["pred_mean_speed_px_s"].to_numpy() - d["ref_mean_speed_px_s"].to_numpy()
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    low, high = bias - 1.96*sd, bias + 1.96*sd
    fig, ax = plt.subplots(figsize=(5.8, 4.5))
    for session, q in d.groupby("session", sort=True):
        qm = (q["ref_mean_speed_px_s"].to_numpy() + q["pred_mean_speed_px_s"].to_numpy()) / 2
        qd = q["pred_mean_speed_px_s"].to_numpy() - q["ref_mean_speed_px_s"].to_numpy()
        ax.scatter(qm, qd, label=str(session), s=24)
    ax.axhline(bias, linestyle="-")
    ax.axhline(low, linestyle="--")
    ax.axhline(high, linestyle="--")
    ax.set_xlabel("Pair mean (px/s)")
    ax.set_ylabel("Prediction - Silver (px/s)")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_pdf(fig, outdir / "Figure11b_mean_speed_bland_altman.pdf")


def figure12_reference_tiers(root: Path, outdir: Path) -> None:
    df = read_csv(root / "runs/reproduction/tables/TEST_behavioral_fidelity_statistics.csv")
    df = df[df["method"].isin(METHOD_ORDER)].copy()
    summary = (
        df.groupby(["tier", "method"], as_index=False)["sMAPE_percent"]
          .median()
          .rename(columns={"sMAPE_percent": "median_sMAPE"})
    )
    tiers = ["strict", "core", "relaxed"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(len(tiers))
    for method in METHOD_ORDER:
        q = summary[summary["method"].eq(method)].set_index("tier").reindex(tiers)
        ax.plot(x, q["median_sMAPE"], marker="o", label=METHOD_LABELS[method])
    ax.set_xticks(x, ["Strict", "Core", "Relaxed"])
    ax.set_ylabel("Median descriptor sMAPE (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_pdf(fig, outdir / "Figure12_reference_tier_sensitivity.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate paper figures as vector PDF files.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root (default: parent directory of scripts/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: runs/reproduction/figures).",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    outdir = (args.output or (root / "runs/reproduction/figures")).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    figure6_segmentation(root, outdir)
    figure7_tracking(root, outdir)
    figure8_descriptor_heatmaps(root, outdir)
    figure9_generalization(root, outdir)
    figure10_perturbations(root, outdir)
    figure11_mean_speed(root, outdir)
    figure12_reference_tiers(root, outdir)

    print(f"\nAll figures saved as vector PDFs in:\n{outdir}")


if __name__ == "__main__":
    main()
