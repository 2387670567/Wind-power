#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Redraw fig_novel_temp_wind_corr as a Nature-style region x month heatmap.

Each cell is the Pearson correlation between daily mean temperature and daily
mean wind speed within one region and calendar month (all mapped site-days).
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

# Nature-figure Python fragment: editable text and compact typography.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})

BASE = r"C:\Users\Administrator\Documents\风能"
OUT = os.path.join(BASE, "Wind_Climate_Renewed")
CSV = os.path.join(BASE, "Wind_sites_daily_climate_2025.csv")
MAP_CSV = os.path.join(OUT, "_site_region_map.csv")

REGIONS = ["东北", "华北", "西北", "华东", "华南", "华中", "西南"]
REGION_LABELS = {
    "东北": "Northeast",
    "华北": "North China",
    "西北": "Northwest",
    "华东": "East China",
    "华南": "South China",
    "华中": "Central China",
    "西南": "Southwest",
}
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main():
    site_region = pd.read_csv(MAP_CSV)
    region_map = dict(zip(site_region["site_name"], site_region["region"]))

    sums = []
    total_rows = 0
    dropped_unmapped = 0
    reader = pd.read_csv(
        CSV,
        usecols=["site_name", "date", "wind_speed_ms", "temp_mean_C"],
        chunksize=200000,
        dtype={"site_name": str, "date": str,
               "wind_speed_ms": "float32", "temp_mean_C": "float32"},
    )
    for i, chunk in enumerate(reader):
        n_before = len(chunk)
        chunk = chunk.dropna(subset=["wind_speed_ms", "temp_mean_C"]).copy()
        n_after = len(chunk)
        total_rows += n_after
        chunk["region"] = chunk["site_name"].map(region_map)
        before = len(chunk)
        chunk = chunk.dropna(subset=["region"])
        dropped_unmapped += before - len(chunk)
        if i == 0:
            print(f"dropna per chunk: {n_before} -> {n_after} rows")
        chunk["month"] = chunk["date"].str.slice(5, 7).astype("int8")

        x = chunk["temp_mean_C"].astype("float64")
        y = chunk["wind_speed_ms"].astype("float64")
        agg = chunk[["region", "month"]].copy()
        agg["n"] = 1
        agg["sx"] = x
        agg["sy"] = y
        agg["sxx"] = x * x
        agg["syy"] = y * y
        agg["sxy"] = x * y
        sums.append(agg.groupby(["region", "month"], as_index=False).sum())
        if (i + 1) % 5 == 0:
            print(f"  processed {i + 1} chunks, {total_rows:,} rows")

    agg = pd.concat(sums, ignore_index=True).groupby(
        ["region", "month"], as_index=False
    ).sum()
    print(f"Total site-days used: {total_rows:,}; unmapped dropped: {dropped_unmapped:,}")

    n = agg["n"]
    r = (
        (n * agg["sxy"] - agg["sx"] * agg["sy"])
        / np.sqrt(
            (n * agg["sxx"] - agg["sx"] ** 2)
            * (n * agg["syy"] - agg["sy"] ** 2)
        )
    )
    agg["pearson_r"] = r

    matrix = np.full((len(REGIONS), 12), np.nan)
    n_matrix = np.zeros((len(REGIONS), 12), dtype=float)
    for _, row in agg.iterrows():
        i = REGIONS.index(row["region"])
        j = int(row["month"]) - 1
        matrix[i, j] = row["pearson_r"]
        n_matrix[i, j] = row["n"]

    # Keep a traceable source table next to the figure.
    source = agg[["region", "month", "n", "pearson_r"]].copy()
    source["region"] = source["region"].map(REGION_LABELS)
    source.to_csv(os.path.join(OUT, "temp_wind_corr_region_month.csv"),
                  index=False, encoding="utf-8-sig")

    draw_heatmap(matrix)


def draw_heatmap(matrix):
    max_abs = np.nanmax(np.abs(matrix))
    limit = float(max(0.4, np.ceil(max_abs * 10) / 10))
    cmap = plt.get_cmap("RdBu_r")
    norm = mpl.colors.Normalize(vmin=-limit, vmax=limit)

    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto",
                   origin="upper", interpolation="nearest")

    # White grid lines between cells, invisible ticks.
    ax.set_xticks(np.arange(-0.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(range(12))
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_yticks(range(7))
    ax.set_yticklabels([REGION_LABELS[r] for r in REGIONS])
    ax.set_xlabel("Month")
    ax.set_ylabel("Region")
    ax.tick_params(axis="x", length=3)
    ax.tick_params(axis="y", length=3)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if np.isnan(val):
                continue
            rgba = cmap(norm(val))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            text_color = "white" if lum < 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6.2, color=text_color)

    ax.text(-0.035, 1.035, "a", transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="bottom", ha="left")

    cbar = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.02)
    cbar.set_label("Pearson r (temperature vs wind speed)", fontsize=7)
    cbar.ax.tick_params(labelsize=6.5)

    fig.tight_layout(pad=0.8)
    for ext in [".svg", ".pdf", ".png", ".tiff"]:
        fig.savefig(os.path.join(OUT, "fig_novel_temp_wind_corr" + ext),
                    dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_novel_temp_wind_corr.{svg,pdf,png,tiff}")


if __name__ == "__main__":
    main()
