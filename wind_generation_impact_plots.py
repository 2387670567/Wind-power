#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generation efficiency and extreme-weather impact figures (Nature style).

Uses 2025 daily site climate data and SSP585 future projections to quantify
capacity factors, stilling losses, and extreme-event risks for wind farms.
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import stats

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
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 2.5,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})

BASE = r"C:\Users\Administrator\Documents\风能"
OUT = os.path.join(BASE, "Wind_Generation_Impact")
os.makedirs(OUT, exist_ok=True)

DAILY = os.path.join(BASE, "Wind_sites_daily_climate_2025.csv")
FUTURE = os.path.join(BASE, "Wind_sites_future_climate_ssp585.csv")
MAP_CSV = os.path.join(BASE, "Wind_Climate_Renewed", "_site_region_map.csv")
PROJECTS = os.path.join(BASE, "China_Wind_Projects_2026.xlsx")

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
RATES = [0.12, 0.24, 0.36]


def power_curve(v):
    """Daily mean-wind capacity factor with 3/12/25 m/s cut-in/rated/cut-out."""
    v = np.maximum(np.asarray(v, dtype="float64"), 0.0)
    cf = np.zeros_like(v)
    ramp = (v >= 3.0) & (v < 12.0)
    cf[ramp] = (v[ramp] - 3.0) / 9.0
    cf[(v >= 12.0) & (v < 25.0)] = 1.0
    return cf


def savefigs(fig, base):
    for ext in [".svg", ".pdf", ".png", ".tiff"]:
        fig.savefig(os.path.join(OUT, base + ext), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved", base)


def add_panel_label(ax, label, x=-0.06, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="left")


def process_daily():
    site_region = pd.read_csv(MAP_CSV)
    region_map = dict(zip(site_region["site_name"], site_region["region"]))

    site_parts = []
    rm_parts = []
    ev_parts = []
    compound_parts = []
    seq_parts = []
    meta_parts = []
    total_used = 0

    reader = pd.read_csv(
        DAILY,
        usecols=["site_name", "date", "wind_speed_ms", "wind_speed_max_ms",
                 "temp_mean_C", "is_heatwave_day", "is_heavy_rain_day",
                 "is_high_wind_sand_day", "lat", "lon"],
        chunksize=200000,
        dtype={"site_name": str, "date": str, "wind_speed_ms": "float32",
               "wind_speed_max_ms": "float32", "temp_mean_C": "float32",
               "is_heatwave_day": "float32", "is_heavy_rain_day": "float32",
               "is_high_wind_sand_day": "float32", "lat": "float32", "lon": "float32"},
    )
    for i, chunk in enumerate(reader):
        n_before = len(chunk)
        chunk = chunk.dropna(
            subset=["wind_speed_ms", "wind_speed_max_ms", "temp_mean_C"]
        ).copy()
        n_after = len(chunk)
        if i == 0:
            print(f"dropna per chunk: {n_before} -> {n_after} rows")
        chunk["region"] = chunk["site_name"].map(region_map)
        chunk = chunk.dropna(subset=["region"]).copy()
        chunk["month"] = chunk["date"].str.slice(5, 7).astype("int8")
        total_used += len(chunk)

        wind = chunk["wind_speed_ms"].astype("float64")
        cf = power_curve(wind.to_numpy())
        low = (wind < 3.0).to_numpy(dtype="int8")
        maxw = chunk["wind_speed_max_ms"].to_numpy()
        temp = chunk["temp_mean_C"].to_numpy()
        high15 = (maxw > 15.0).astype("int8")
        high20 = (maxw > 20.0).astype("int8")
        high25 = (maxw > 25.0).astype("int8")
        frost = (temp <= 0.0).astype("int8")
        cold = (temp <= -10.0).astype("int8")
        heat = chunk["is_heatwave_day"].astype(bool).to_numpy()
        rain = chunk["is_heavy_rain_day"].astype(bool).to_numpy()
        sand = chunk["is_high_wind_sand_day"].astype(bool).to_numpy()

        chunk["cf"] = cf
        for k, rate in enumerate(RATES, 1):
            chunk[f"cf_r{k}"] = power_curve(wind.to_numpy() - rate)
        chunk["low"] = low
        chunk["high15"] = high15
        chunk["high20"] = high20
        chunk["high25"] = high25
        chunk["frost"] = frost
        chunk["cold"] = cold

        meta_parts.append(chunk[["site_name", "lat", "lon"]].drop_duplicates())

        agg_dict = {
            "n": ("cf", "size"),
            "wind_sum": ("wind_speed_ms", "sum"),
            "cf_sum": ("cf", "sum"),
            "low": ("low", "sum"),
            "high15": ("high15", "sum"),
            "high20": ("high20", "sum"),
            "high25": ("high25", "sum"),
            "frost": ("frost", "sum"),
            "cold": ("cold", "sum"),
            "cf_r1": ("cf_r1", "sum"),
            "cf_r2": ("cf_r2", "sum"),
            "cf_r3": ("cf_r3", "sum"),
        }
        site_parts.append(chunk.groupby("site_name", as_index=False).agg(**agg_dict))

        rm = chunk.groupby(["region", "month"], as_index=False).agg(
            cf_sum=("cf", "sum"), n=("cf", "size")
        )
        rm_parts.append(rm)

        for typ, mask in [("heat", heat), ("sand", sand), ("rain", rain)]:
            sub = chunk.loc[mask]
            if len(sub):
                g = sub.groupby("region", as_index=False).agg(
                    cf_sum=("cf", "sum"), n=("cf", "size")
                )
                g["type"] = typ
                ev_parts.append(g)
        normal_mask = ~(heat | rain | sand)
        sub = chunk.loc[normal_mask]
        g = sub.groupby("region", as_index=False).agg(
            cf_sum=("cf", "sum"), n=("cf", "size")
        )
        g["type"] = "normal"
        ev_parts.append(g)

        combos = [
            ("heat_low", heat & low.astype(bool)),
            ("rain_high", rain & high25.astype(bool)),
            ("sand_heat", sand & heat),
            ("heat_rain", heat & rain),
        ]
        for name, mask in combos:
            cnt = chunk.loc[mask].groupby("region").size().rename("count").reset_index()
            cnt["combo"] = name
            compound_parts.append(cnt)

        seq_parts.append(chunk[["site_name", "date"]].assign(low=low))
        if (i + 1) % 5 == 0:
            print(f"  daily chunks processed: {i + 1}, rows used: {total_used:,}")

    site = pd.concat(site_parts).groupby("site_name", as_index=False).agg(
        n=("n", "sum"), wind_sum=("wind_sum", "sum"), cf_sum=("cf_sum", "sum"),
        low=("low", "sum"), high15=("high15", "sum"), high20=("high20", "sum"),
        high25=("high25", "sum"), frost=("frost", "sum"), cold=("cold", "sum"),
        cf_r1=("cf_r1", "sum"), cf_r2=("cf_r2", "sum"), cf_r3=("cf_r3", "sum"),
    )
    meta = pd.concat(meta_parts).groupby("site_name", as_index=False).first()
    site = site.merge(meta, on="site_name", how="left")
    site["region"] = site["site_name"].map(region_map)
    site = site.dropna(subset=["region"]).copy()
    site["mean_wind"] = site["wind_sum"] / site["n"]
    site["cf"] = site["cf_sum"] / site["n"]
    site["cf_r1"] = site["cf_r1"] / site["n"]
    site["cf_r2"] = site["cf_r2"] / site["n"]
    site["cf_r3"] = site["cf_r3"] / site["n"]

    rm = pd.concat(rm_parts).groupby(["region", "month"], as_index=False).agg(
        cf_sum=("cf_sum", "sum"), n=("n", "sum")
    )
    rm["cf"] = rm["cf_sum"] / rm["n"]

    ev = pd.concat(ev_parts).groupby(["region", "type"], as_index=False).agg(
        cf_sum=("cf_sum", "sum"), n=("n", "sum")
    )
    ev["cf"] = ev["cf_sum"] / ev["n"]

    comp = pd.concat(compound_parts).groupby(
        ["region", "combo"], as_index=False
    )["count"].sum()
    n_sites = site.groupby("region", as_index=False)["site_name"].count().rename(
        columns={"site_name": "n_sites"}
    )
    comp = comp.merge(n_sites, on="region")
    comp["per_site"] = comp["count"] / comp["n_sites"]

    seq = pd.concat(seq_parts)
    seq = seq.sort_values(["site_name", "date"]).reset_index(drop=True)

    def max_run(values):
        best = cur = 0
        for v in values:
            cur = cur + 1 if v else 0
            if cur > best:
                best = cur
        return best

    runs = seq.groupby("site_name", sort=False)["low"].apply(max_run).rename("max_run")
    site = site.merge(runs, on="site_name", how="left")
    site["max_run"] = site["max_run"].fillna(0).astype(int)

    print(f"Daily processing done: {total_used:,} site-days, "
          f"{len(site):,} sites")
    return site, rm, ev, comp, region_map


def process_future(region_map, site):
    fut = pd.read_csv(
        FUTURE,
        usecols=["site_name", "time", "mean_sfcWind", "lat", "lon"],
        dtype={"site_name": str, "lat": "float32", "lon": "float32",
               "mean_sfcWind": "float32"},
    )
    n_before = len(fut)
    fut["region"] = fut["site_name"].map(region_map)
    fut = fut.dropna(subset=["region", "mean_sfcWind"]).copy()
    n_after = len(fut)
    print(f"Future dropna: {n_before} -> {n_after} rows")
    fut["cal_year"] = pd.to_datetime(fut["time"], unit="ms").dt.year

    # Calibrate CF(annual mean wind) on 2025 site data, then project future CF.
    bin_centers = np.arange(0.5, 9.5, 0.5)
    bin_edges = np.concatenate([[0.0], bin_centers + 0.25])
    bin_idx = np.clip(
        np.digitize(site["mean_wind"].to_numpy(), bin_edges) - 1,
        0, len(bin_centers) - 1,
    )
    cal = pd.DataFrame({"bin": bin_centers[bin_idx], "cf": site["cf"].to_numpy()})
    cal_medians = cal.groupby("bin", as_index=False)["cf"].median()
    med_map = dict(zip(cal_medians["bin"], cal_medians["cf"]))
    medians = np.array([med_map.get(c, np.nan) for c in bin_centers])
    medians = pd.Series(medians).interpolate(limit_direction="both").to_numpy()

    fut_sy = fut.groupby(["site_name", "region", "cal_year"], as_index=False).agg(
        mean_wind=("mean_sfcWind", "mean"),
        lat=("lat", "first"), lon=("lon", "first"),
    )
    fut_sy["cf"] = np.interp(
        np.clip(fut_sy["mean_wind"].to_numpy(), 0.25, 9.25),
        bin_centers, medians,
    )
    return fut_sy, pd.DataFrame({"bin": bin_centers, "median_cf": medians})


def fig_cf_map_2025(site):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sc = ax.scatter(site["lon"], site["lat"], c=site["cf"], cmap="viridis",
                    s=1.4, vmin=0.10, vmax=0.45, alpha=0.65, linewidths=0)
    proj = pd.read_excel(PROJECTS, usecols=["lon", "lat", "Capacity (MW)"])
    ax.scatter(proj["lon"], proj["lat"],
               s=np.sqrt(proj["Capacity (MW)"].clip(upper=6000)) * 0.5,
               facecolor="none", edgecolor="#4D4D4D", linewidths=0.35,
               alpha=0.45, zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("Capacity factor (2025)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    add_panel_label(ax, "a")
    ax.set_title("Capacity factor at wind farm sites (2025)", loc="left",
                 fontsize=8, pad=2)
    handles = [
        plt.Line2D([0], [0], marker="o", color="none",
                   markerfacecolor="none", markeredgecolor="#4D4D4D",
                   markersize=np.sqrt(m) * 0.14, label=f"{m} MW")
        for m in (50, 500, 2000)
    ]
    ax.legend(handles=handles, loc="lower right", title="Installed capacity",
              title_fontsize=6, fontsize=5.5, frameon=True,
              facecolor="white", edgecolor="#CCCCCC", framealpha=0.85)
    ax.grid(alpha=0.15, lw=0.3)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_gen_cf_map_2025")


def fig_cf_seasonal_dist(site, rm):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for r in REGIONS:
        sub = rm[rm["region"] == r].sort_values("month")
        a1.plot(sub["month"], sub["cf"], "o-", color=REGION_COLORS[r],
                lw=1.1, ms=2.2, label=REGION_LABELS[r])
    a1.set_xlabel("Month"); a1.set_ylabel("Capacity factor")
    a1.set_xticks(range(1, 13))
    a1.legend(ncol=2, loc="upper right", fontsize=5.5)
    a1.grid(axis="y", alpha=0.2, lw=0.4)
    add_panel_label(a1, "a")
    a1.set_title("Monthly capacity factor by region", loc="left", fontsize=8)

    data = [site[site["region"] == r]["cf"].values for r in REGIONS]
    vp = a2.violinplot(data, positions=np.arange(7), widths=0.78,
                       showmeans=False, showmedians=False)
    for j, body in enumerate(vp["bodies"]):
        body.set_facecolor(REGION_COLORS[REGIONS[j]])
        body.set_alpha(0.35)
        body.set_edgecolor(REGION_COLORS[REGIONS[j]])
        body.set_linewidth(0.8)
    for key in ("cbars", "cmins", "cmaxes", "cmedians"):
        if key in vp:
            vp[key].set_color("#666666")
            vp[key].set_linewidth(0.6)
    for j, r in enumerate(REGIONS):
        vals = site[site["region"] == r]["cf"].to_numpy()
        step = max(1, len(vals) // 400)
        sample = vals[::step]
        jitter = np.sin(np.linspace(0, 2 * np.pi, len(sample))) * 0.055
        a2.scatter(j + jitter, sample,
                   s=1.6, alpha=0.28, color=REGION_COLORS[r], linewidths=0,
                   zorder=2)
        mean = vals.mean()
        a2.scatter([j], [mean], marker="D", s=14, color="#D64B4B",
                   edgecolors="white", linewidths=0.3, zorder=5)
    a2.set_xticks(np.arange(7))
    a2.set_xticklabels([REGION_LABELS[r] for r in REGIONS], rotation=30,
                       ha="right", fontsize=6)
    a2.set_ylabel("Capacity factor")
    a2.grid(axis="y", alpha=0.2, lw=0.4)
    add_panel_label(a2, "b")
    a2.set_title("Site-level CF distribution", loc="left", fontsize=8)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_gen_cf_seasonal_dist")


def fig_cf_future(fut_sy):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    fut_ry = fut_sy.groupby(["region", "cal_year"], as_index=False)["cf"].mean()
    for r in REGIONS:
        sub = fut_ry[fut_ry["region"] == r].sort_values("cal_year")
        a1.plot(sub["cal_year"], sub["cf"], "o-", color=REGION_COLORS[r],
                lw=1.0, ms=2.0, label=REGION_LABELS[r])
        slope, intercept, _, _, _ = stats.linregress(sub["cal_year"], sub["cf"])
        a1.plot(sub["cal_year"], intercept + slope * sub["cal_year"], "--",
                color=REGION_COLORS[r], lw=0.7, alpha=0.7)
    a1.set_xlabel("Year"); a1.set_ylabel("Projected capacity factor")
    a1.set_xticks(np.arange(2026, 2047, 4))
    a1.legend(ncol=2, loc="lower left", fontsize=5.5)
    a1.grid(alpha=0.2, lw=0.4)
    add_panel_label(a1, "a")
    a1.set_title("SSP585 CF projection by region", loc="left", fontsize=8)

    early = fut_sy[fut_sy["cal_year"] <= 2030].groupby(
        "site_name", as_index=False)["cf"].mean()
    late = fut_sy[fut_sy["cal_year"] >= 2041].groupby(
        "site_name", as_index=False)["cf"].mean()
    change = early.merge(late, on="site_name", suffixes=("_early", "_late"))
    change["pct"] = (change["cf_late"] - change["cf_early"]) / change[
        "cf_early"] * 100
    meta = fut_sy.groupby("site_name", as_index=False)[["lat", "lon"]].first()
    change = change.merge(meta, on="site_name")
    lim = np.nanpercentile(np.abs(change["pct"]), 97)
    sc = a2.scatter(change["lon"], change["lat"], c=change["pct"],
                    cmap="RdBu_r", s=2, vmin=-lim, vmax=lim,
                    alpha=0.65, linewidths=0)
    cb = fig.colorbar(sc, ax=a2, shrink=0.85, pad=0.02)
    cb.set_label("CF change (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    a2.set_xlabel("Longitude"); a2.set_ylabel("Latitude")
    a2.grid(alpha=0.15, lw=0.3)
    add_panel_label(a2, "b")
    a2.set_title("Projected CF change (2041-2046 vs 2026-2030)",
                 loc="left", fontsize=8)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_gen_cf_future")
    return change


def fig_cf_loss_stilling(site):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(7)
    width = 0.26
    colors = ["#FDDBC7", "#FDAE61", "#D73027"]
    labels = [f"{r} m/s decline" for r in RATES]
    for k, (rate, c, lb) in enumerate(zip(RATES, colors, labels)):
        col = f"cf_r{k + 1}"
        losses = [
            (site[site["region"] == r]["cf"] - site[site["region"] == r][col]).mean()
            / site[site["region"] == r]["cf"].mean() * 100
            for r in REGIONS
        ]
        ax.bar(x + (k - 1) * width, losses, width, color=c, alpha=0.85,
               edgecolor="white", linewidth=0.3, label=lb)
    ax.set_xticks(x)
    ax.set_xticklabels([REGION_LABELS[r] for r in REGIONS], rotation=30,
                       ha="right", fontsize=6.5)
    ax.set_ylabel("Capacity factor loss (%)")
    ax.set_ylim(0, max(ax.get_ylim()[1], 100))
    ax.legend(loc="upper left", fontsize=5.5)
    ax.grid(axis="y", alpha=0.2, lw=0.4)
    add_panel_label(ax, "a")
    ax.set_title("Stilling impact on capacity factor", loc="left", fontsize=8)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_gen_cf_loss_stilling")


def fig_event_cf_anomaly(ev):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    normal = ev[ev["type"] == "normal"].set_index("region")["cf"]
    types = [("heat", "Heatwave", "#E14B4B"),
             ("sand", "Sand/high wind", "#E98A3E"),
             ("rain", "Heavy rain", "#4575B4")]
    x = np.arange(7)
    width = 0.26
    for k, (typ, label, color) in enumerate(types):
        sub = ev[ev["type"] == typ].set_index("region")["cf"].reindex(REGIONS)
        anomaly = (sub - normal.reindex(REGIONS)).to_numpy() * 100
        ax.bar(x + (k - 1) * width, anomaly, width, color=color, alpha=0.8,
               edgecolor="white", linewidth=0.3, label=label)
    ax.axhline(0, color="#666666", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([REGION_LABELS[r] for r in REGIONS], rotation=30,
                       ha="right", fontsize=6.5)
    ax.set_ylabel("CF anomaly (percentage points)")
    ax.legend(loc="upper left", fontsize=5.5)
    ax.grid(axis="y", alpha=0.2, lw=0.4)
    add_panel_label(ax, "a")
    ax.set_title("Capacity factor on extreme-event days vs normal days",
                 loc="left", fontsize=8)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_ext_event_cf_anomaly")


def fig_highwind_risk(site):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    sc = a1.scatter(site["lon"], site["lat"], c=site["high20"], cmap="YlOrRd",
                    s=1.4, vmin=0, vmax=np.percentile(site["high20"], 97),
                    alpha=0.65, linewidths=0)
    cb = fig.colorbar(sc, ax=a1, shrink=0.85, pad=0.02)
    cb.set_label("Days with max wind > 20 m/s (2025)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    a1.set_xlabel("Longitude"); a1.set_ylabel("Latitude")
    a1.grid(alpha=0.15, lw=0.3)
    add_panel_label(a1, "a")
    a1.set_title("High-wind cut-out risk days", loc="left", fontsize=8)

    x = np.arange(7)
    width = 0.35
    vals15 = [site[site["region"] == r]["high15"].mean() for r in REGIONS]
    vals20 = [site[site["region"] == r]["high20"].mean() for r in REGIONS]
    a2.bar(x - width / 2, vals15, width, color="#F46D43", alpha=0.8,
           edgecolor="white", linewidth=0.3, label="> 15 m/s")
    a2.bar(x + width / 2, vals20, width, color="#D73027", alpha=0.8,
           edgecolor="white", linewidth=0.3, label="> 20 m/s")
    a2.set_xticks(x)
    a2.set_xticklabels([REGION_LABELS[r] for r in REGIONS], rotation=30,
                       ha="right", fontsize=6.5)
    a2.set_ylabel("Mean risk days per site")
    a2.legend(loc="upper left", fontsize=5.5)
    a2.grid(axis="y", alpha=0.2, lw=0.4)
    add_panel_label(a2, "b")
    a2.set_title("Regional high-wind risk days", loc="left", fontsize=8)
    if max(max(vals15), max(vals20)) > 0:
        a2.set_ylim(0, max(max(vals15), max(vals20)) * 1.25)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_ext_highwind_risk")


def fig_wind_drought(site):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    x = np.arange(7)
    low_days = [site[site["region"] == r]["low"].mean() for r in REGIONS]
    max_runs = [site[site["region"] == r]["max_run"].mean() for r in REGIONS]
    a1.bar(x, low_days, 0.6, color=[REGION_COLORS[r] for r in REGIONS],
           alpha=0.75, edgecolor="white", linewidth=0.4)
    a1.set_xticks(x)
    a1.set_xticklabels([REGION_LABELS[r] for r in REGIONS], rotation=30,
                       ha="right", fontsize=6.5)
    a1.set_ylabel("Days below cut-in (< 3 m/s)")
    a1.grid(axis="y", alpha=0.2, lw=0.4)
    add_panel_label(a1, "a")
    a1.set_title("Low-wind days (2025)", loc="left", fontsize=8)

    a2.bar(x, max_runs, 0.6, color=[REGION_COLORS[r] for r in REGIONS],
           alpha=0.75, edgecolor="white", linewidth=0.4)
    a2.set_xticks(x)
    a2.set_xticklabels([REGION_LABELS[r] for r in REGIONS], rotation=30,
                       ha="right", fontsize=6.5)
    a2.set_ylabel("Longest low-wind spell (days)")
    a2.grid(axis="y", alpha=0.2, lw=0.4)
    add_panel_label(a2, "b")
    a2.set_title("Wind drought duration (2025)", loc="left", fontsize=8)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_ext_wind_drought")


def fig_compound_events(comp):
    combos = ["heat_low", "rain_high", "sand_heat", "heat_rain"]
    labels = ["Heatwave\n+ low wind", "Heavy rain\n+ high wind",
              "Sand\n+ heatwave", "Heatwave\n+ heavy rain"]
    matrix = np.full((7, 4), np.nan)
    for i, r in enumerate(REGIONS):
        for j, cname in enumerate(combos):
            row = comp[(comp["region"] == r) & (comp["combo"] == cname)]
            matrix[i, j] = row["per_site"].iloc[0] if len(row) else 0.0
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    cmap = plt.get_cmap("YlOrRd")
    norm = mpl.colors.Normalize(vmin=0, vmax=np.nanmax(matrix))
    im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto",
                   origin="upper", interpolation="nearest")
    for i in range(7):
        for j in range(4):
            rgba = cmap(norm(matrix[i, j]))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            color = "white" if lum < 0.5 else "black"
            ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center",
                    fontsize=6.2, color=color)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_yticks(range(7))
    ax.set_yticklabels([REGION_LABELS[r] for r in REGIONS], fontsize=6.5)
    ax.set_xlabel("Compound event type")
    ax.set_ylabel("Region")
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label("Mean events per site (2025)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    add_panel_label(ax, "a")
    ax.set_title("Compound extreme events by region", loc="left", fontsize=8)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_ext_compound_events")


def fig_cold_days(site):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    x = np.arange(7)
    frost = [site[site["region"] == r]["frost"].mean() for r in REGIONS]
    bars = a1.bar(x, frost, 0.6, color=[REGION_COLORS[r] for r in REGIONS],
                  alpha=0.75, edgecolor="white", linewidth=0.4)
    for bar, v in zip(bars, frost):
        if v > 0:
            a1.text(bar.get_x() + bar.get_width() / 2, v + max(frost) * 0.02,
                    f"{v:.0f}", ha="center", fontsize=5.5)
    a1.set_xticks(x)
    a1.set_xticklabels([REGION_LABELS[r] for r in REGIONS], rotation=30,
                       ha="right", fontsize=6.5)
    a1.set_ylabel("Frost days per site (≤ 0 °C)")
    a1.grid(axis="y", alpha=0.2, lw=0.4)
    add_panel_label(a1, "a")
    a1.set_title("Regional frost days (2025)", loc="left", fontsize=8)

    sc = a2.scatter(site["lon"], site["lat"], c=site["frost"], cmap="YlGnBu",
                    s=1.4, vmin=0, vmax=np.percentile(site["frost"], 97),
                    alpha=0.65, linewidths=0)
    cb = fig.colorbar(sc, ax=a2, shrink=0.85, pad=0.02)
    cb.set_label("Frost days (≤ 0 °C)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    a2.set_xlabel("Longitude"); a2.set_ylabel("Latitude")
    a2.grid(alpha=0.15, lw=0.3)
    add_panel_label(a2, "b")
    a2.set_title("Frost/icing-risk days map", loc="left", fontsize=8)
    fig.tight_layout(pad=0.8)
    savefigs(fig, "fig_ext_cold_icing")


def export_excel(site, rm, ev, comp, fut_sy, change, cal):
    path = os.path.join(OUT, "Wind_Generation_Impact_Data.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as wr:
        site_out = site[["site_name", "region", "mean_wind", "cf", "low",
                         "high15", "high20", "high25", "frost", "cold",
                         "max_run"]].copy()
        site_out["region_en"] = site_out["region"].map(REGION_LABELS)
        site_out.to_excel(wr, sheet_name="Site CF 2025", index=False)
        rm_out = rm.copy()
        rm_out["region_en"] = rm_out["region"].map(REGION_LABELS)
        rm_out.to_excel(wr, sheet_name="Region-month CF", index=False)
        ev_out = ev.copy()
        ev_out["region_en"] = ev_out["region"].map(REGION_LABELS)
        ev_out.to_excel(wr, sheet_name="Event-day CF", index=False)
        comp_out = comp.copy()
        comp_out["region_en"] = comp_out["region"].map(REGION_LABELS)
        comp_out.to_excel(wr, sheet_name="Compound events", index=False)
        fut_sy.to_excel(wr, sheet_name="Future site-year CF", index=False)
        change.to_excel(wr, sheet_name="Future CF change", index=False)
        cal.to_excel(wr, sheet_name="CF calibration", index=False)
    print("Excel exported:", path)


def main():
    print("Processing 2025 daily climate data...")
    site, rm, ev, comp, region_map = process_daily()
    print("Processing SSP585 future projections...")
    fut_sy, cal = process_future(region_map, site)

    fig_cf_map_2025(site)
    fig_cf_seasonal_dist(site, rm)
    change = fig_cf_future(fut_sy)
    fig_cf_loss_stilling(site)
    fig_event_cf_anomaly(ev)
    fig_highwind_risk(site)
    fig_wind_drought(site)
    fig_compound_events(comp)
    fig_cold_days(site)
    export_excel(site, rm, ev, comp, fut_sy, change, cal)
    print("ALL GENERATION-IMPACT FIGURES DONE")


if __name__ == "__main__":
    main()
