#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CF 2025 map with China outline and South China Sea inset."""

import os
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.validation import make_valid

BASE = r"C:\Users\Administrator\Documents\风能"
OUT = os.path.join(BASE, "Wind_CF_Map_Outline")
os.makedirs(OUT, exist_ok=True)

CF_XLSX = os.path.join(
    BASE, "Wind_Generation_Impact_cf_fixed",
    "Wind_Generation_Impact_Data.xlsx")
FUTURE_CSV = os.path.join(BASE, "Wind_sites_future_climate_ssp585.csv")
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


def draw_outline(ax, geom, color="#666666", lw=0.8, zorder=2):
    for poly in polygon_list(geom):
        coords = np.asarray(poly.exterior.coords)
        ax.add_patch(MplPolygon(
            coords, closed=True, facecolor="none",
            edgecolor=color, linewidth=lw,
            joinstyle="round", zorder=zorder))


def style_map(ax, extent, ticks=True):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#FCFCFC")
    if ticks:
        ax.set_xticks([80, 90, 100, 110, 120, 130])
        ax.set_yticks([20, 30, 40, 50])
        ax.set_xticklabels(["80°E", "90°E", "100°E", "110°E", "120°E", "130°E"])
        ax.set_yticklabels(["20°N", "30°N", "40°N", "50°N"])
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.tick_params(length=2.5, width=0.5, pad=2, colors="#444444")
    ax.grid(color="#EAEAEA", lw=0.35, alpha=0.65)
    for spine in ax.spines.values():
        spine.set_color("#A6A6A6")
        spine.set_linewidth(0.6)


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

    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_axes([0.07, 0.10, 0.73, 0.82])
    cax = fig.add_axes([0.925, 0.25, 0.016, 0.45])

    draw_outline(ax, china, color="#666666", lw=0.85, zorder=2)
    draw_outline(ax, jd_line, color="#777777", lw=0.8, zorder=2)
    style_map(ax, (73, 136, 17, 54))

    vmin = float(np.percentile(df["cf"], 2))
    vmax = float(np.percentile(df["cf"], 98))
    sc = ax.scatter(
        df["lon"], df["lat"], c=df["cf"],
        cmap="YlGnBu", vmin=vmin, vmax=vmax,
        s=2.0, alpha=0.75, linewidths=0,
        zorder=5, rasterized=False)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Capacity factor at wind farm sites (2025)",
                 loc="left", fontsize=9, fontweight="bold", pad=7)

    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Capacity factor", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_linewidth(0.5)

    inset = fig.add_axes([0.805, 0.135, 0.105, 0.19])
    draw_outline(inset, china, color="#666666", lw=0.7, zorder=2)
    draw_outline(inset, jd_line, color="#777777", lw=0.7, zorder=2)
    sub = df[(df["lon"].between(105, 125)) & (df["lat"].between(3, 22))]
    inset.scatter(
        sub["lon"], sub["lat"], c=sub["cf"],
        cmap="YlGnBu", vmin=vmin, vmax=vmax,
        s=1.6, alpha=0.72, linewidths=0,
        zorder=5, rasterized=False)
    style_map(inset, (105, 125, 3, 22), ticks=False)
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
