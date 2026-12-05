#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Original-style CF map with national outline and South China Sea inset."""

import os
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.lines import Line2D
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.validation import make_valid

BASE = r"C:\Users\Administrator\Documents\风能"
OUT = os.path.join(BASE, "Wind_CF_Map_OriginalStyle_Outline")
os.makedirs(OUT, exist_ok=True)

CF_XLSX = os.path.join(
    BASE, "Wind_Generation_Impact_cf_fixed",
    "Wind_Generation_Impact_Data.xlsx")
FUTURE_CSV = os.path.join(BASE, "Wind_sites_future_climate_ssp585.csv")
PROJECTS = os.path.join(BASE, "China_Wind_Projects_2026.xlsx")
BOUNDARY = r"C:\Users\Administrator\Documents\ChatGPT\光伏发电\china_boundary_full.json"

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
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})


def polygon_list(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type == "MultiPolygon":
        return list(geom.geoms)
    if geom.geom_type == "GeometryCollection":
        out = []
        for g in geom.geoms:
            out.extend(polygon_list(g))
        return out
    return []


def draw_outline(ax, geom, color="#777777", lw=0.7, zorder=1):
    for poly in polygon_list(geom):
        coords = np.asarray(poly.exterior.coords)
        ax.add_patch(MplPolygon(
            coords, closed=True, facecolor="none",
            edgecolor=color, linewidth=lw,
            joinstyle="round", zorder=zorder))


def main():
    site = pd.read_excel(CF_XLSX, sheet_name="Site CF 2025")
    site = site[["site_name", "region", "cf"]]
    coords = pd.read_csv(
        FUTURE_CSV, usecols=["site_name", "lat", "lon"]
    ).drop_duplicates("site_name")
    df = site.merge(coords, on="site_name", how="left")
    n_before = len(df)
    df = df.dropna(subset=["lat", "lon", "cf"]).copy()
    n_after = len(df)
    print(f"CF map sites: {n_before} -> {n_after}")

    with open(BOUNDARY, encoding="utf-8") as f:
        geo = json.load(f)
    provinces = []
    jd = []
    for ft in geo["features"]:
        props = ft.get("properties", {})
        geom = make_valid(shape(ft["geometry"]))
        if str(props.get("adchar", "")) == "JD":
            jd.append(geom)
        else:
            provinces.append(geom)
    china = unary_union(provinces)
    jd_line = unary_union(jd)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    fig.subplots_adjust(left=0.09, right=0.86, bottom=0.13, top=0.90)

    draw_outline(ax, china, color="#777777", lw=0.65, zorder=1)
    draw_outline(ax, jd_line, color="#888888", lw=0.65, zorder=1)

    sc = ax.scatter(
        df["lon"], df["lat"], c=df["cf"],
        cmap="viridis", s=1.4, vmin=0.10, vmax=0.45,
        alpha=0.65, linewidths=0, zorder=4, rasterized=False)

    proj = pd.read_excel(PROJECTS, usecols=["lon", "lat", "Capacity (MW)"])
    ax.scatter(
        proj["lon"], proj["lat"],
        s=np.sqrt(proj["Capacity (MW)"].clip(upper=6000)) * 0.5,
        facecolor="none", edgecolor="#4D4D4D", linewidths=0.35,
        alpha=0.45, zorder=3)

    ax.set_xlim(73, 136)
    ax.set_ylim(17, 54)
    ax.set_aspect("auto")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.15, lw=0.3)
    ax.text(-0.06, 1.02, "a", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="left")
    ax.set_title("Capacity factor at wind farm sites (2025)",
                 loc="left", fontsize=9, fontweight="bold", pad=3)

    cb = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("Capacity factor (2025)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_linewidth(0.5)

    handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="none", markeredgecolor="#4D4D4D",
               markersize=np.sqrt(m) * 0.14, label=f"{m} MW")
        for m in (50, 500, 2000)
    ]
    ax.legend(
        handles=handles, loc="lower left", title="Installed capacity",
        title_fontsize=8, fontsize=8, frameon=True,
        facecolor="white", edgecolor="#CCCCCC", framealpha=0.85)

    # Small South China Sea inset, preserving the original point style.
    inset = fig.add_axes([0.70, 0.155, 0.13, 0.21])
    draw_outline(inset, china, color="#777777", lw=0.55, zorder=1)
    draw_outline(inset, jd_line, color="#888888", lw=0.55, zorder=1)
    sub = df[(df["lon"].between(105, 125)) & (df["lat"].between(3, 22))]
    inset.scatter(
        sub["lon"], sub["lat"], c=sub["cf"],
        cmap="viridis", s=1.4, vmin=0.10, vmax=0.45,
        alpha=0.65, linewidths=0, zorder=4, rasterized=False)
    inset.set_xlim(105, 125)
    inset.set_ylim(3, 22)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_facecolor("white")
    inset.set_title("South China Sea", fontsize=8, pad=2)
    for spine in inset.spines.values():
        spine.set_color("#777777")
        spine.set_linewidth(0.6)

    for ext in [".pdf", ".svg", ".png", ".tiff"]:
        fig.savefig(
            os.path.join(OUT, "fig_gen_cf_map_2025" + ext),
            dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
