#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Two log-scale box-and-strip plots for low-wind days and drought duration."""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\Administrator\Documents\风能"
OUT = os.path.join(BASE, "Wind_Drought_TwoFigures")
os.makedirs(OUT, exist_ok=True)
XLSX = os.path.join(
    BASE, "Wind_Generation_Impact_cf_fixed",
    "Wind_Generation_Impact_Data.xlsx")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})

REGIONS = ["东北", "华北", "西北", "华东", "华南", "华中", "西南"]
REGION_LABELS = {
    "东北": "Northeast", "华北": "North China", "西北": "Northwest",
    "华东": "East China", "华南": "South China", "华中": "Central China",
    "西南": "Southwest",
}
REGION_COLORS = {
    "东北": "#1F78B4", "华北": "#D64B4B", "西北": "#E98A3E",
    "华东": "#4CA96D", "华南": "#8B5E9C", "华中": "#D4A76A",
    "西南": "#B55539",
}


def save_all(fig, base):
    for ext in [".pdf", ".svg", ".png", ".tiff"]:
        fig.savefig(os.path.join(OUT, base + ext),
                    dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved", base)


def draw_metric(df, col, base, title, xlabel):
    positions = np.arange(len(REGIONS), dtype=float) * 0.82
    data = []
    for r in REGIONS:
        vals = df[df["region"] == r][col].to_numpy(dtype=float)
        # Guard the logarithmic axis: all values must be strictly positive.
        vals = np.clip(vals, 0.1, None)
        data.append(vals)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.subplots_adjust(left=0.20, right=0.96, top=0.84, bottom=0.22)

    bp = ax.boxplot(
        data, positions=positions, vert=False, widths=0.42,
        patch_artist=True, showmeans=True, meanline=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.1},
        meanprops={"color": "#D64B4B", "linewidth": 0.9,
                   "linestyle": "--"})
    for j, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(REGION_COLORS[REGIONS[j]])
        patch.set_alpha(0.42)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(1.0)
    for whisker in bp["whiskers"]:
        whisker.set_color("#333333")
        whisker.set_linewidth(0.9)
    for cap in bp["caps"]:
        cap.set_color("#333333")
        cap.set_linewidth(0.9)

    # Jittered site-level observations.
    for j, (region, vals) in enumerate(zip(REGIONS, data)):
        step = max(1, len(vals) // 400)
        sample = vals[::step]
        u = (np.arange(len(sample)) * 0.61803398875) % 1.0
        jitter = (u - 0.5) * 2.0 * 0.10
        ax.scatter(
            sample, positions[j] + jitter,
            s=1.7, alpha=0.26, color=REGION_COLORS[region],
            linewidths=0, zorder=2)
        ax.scatter(
            [np.mean(vals)], [positions[j]], marker="D", s=15,
            color="#111111", edgecolors="white", linewidths=0.5,
            zorder=5)

    ax.set_xscale("log")
    all_vals = np.concatenate(data)
    ax.set_xlim(max(0.1, np.min(all_vals) * 0.7),
                np.max(all_vals) * 1.25)
    ticks = [10, 50, 100, 500, 1000, 5000]
    ticks = [t for t in ticks
             if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_yticks(positions)
    ax.set_yticklabels([REGION_LABELS[r] for r in REGIONS], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Region")
    ax.set_title(title, loc="left", fontsize=9,
                 fontweight="bold", pad=6)
    ax.grid(axis="x", color="#E5E5E5", lw=0.5, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3, width=0.6, colors="#333333")
    ax.text(
        0.99, 0.02,
        "Box: IQR; line: median; diamond: mean; points: sampled sites; log scale",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8, color="#666666")
    save_all(fig, base)


def main():
    df = pd.read_excel(XLSX, sheet_name="Site CF 2025")
    n_before = len(df)
    df = df.dropna(subset=["region", "low", "max_run"]).copy()
    n_after = len(df)
    print(f"Wind-drought records: {n_before} -> {n_after}")

    draw_metric(
        df, "low", "fig_ext_wind_drought_lowdays",
        "Low-wind days below cut-in (<3 m s$^{-1}$)",
        "Low-wind days per site (log scale)")
    draw_metric(
        df, "max_run", "fig_ext_wind_drought_duration",
        "Longest low-wind spell (wind drought)",
        "Longest spell per site (days, log scale)")
    print("ALL DONE:", OUT)


if __name__ == "__main__":
    main()
