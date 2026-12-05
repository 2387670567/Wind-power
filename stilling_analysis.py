#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export Round 4 climate data + Stilling-themed analysis and plots
"""
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as ticker
from datetime import datetime

matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans","sans-serif"],
"font.size":7,"axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":0.8,
"axes.labelsize":8,"axes.titlesize":9,"xtick.labelsize":7,"ytick.labelsize":7,
"legend.fontsize":6.5,"legend.frameon":False,"lines.linewidth":1.2,"lines.markersize":3,
"figure.dpi":150,"savefig.dpi":600,"savefig.bbox":"tight"})

OUT = r"C:\Users\Administrator\Documents\风能"
DATA = r"C:\Users\Administrator\Documents\光伏发电"

# ── Load data ──
sites = pd.read_csv(os.path.join(DATA,"site_aggregated.csv"),
                    usecols=["site_name","region","mean_wind","mean_temp","total_precip",
                             "sand_days","heavy_rain_days","heatwave_days"])
rm = pd.read_csv(os.path.join(DATA,"region_monthly.csv"))

regions_order = ["东北","华北","西北","华东","华南","华中","西南"]
region_colors = {"东北":"#1F78B4","华北":"#E31A1C","西北":"#FF7F00",
                 "华东":"#33A02C","华南":"#6A3D9A","华中":"#FDBF6F","西南":"#B15928"}
region_labels = {"东北":"Northeast","华北":"North China","西北":"Northwest",
                 "华东":"East China","华南":"South China","华中":"Central China","西南":"Southwest"}

print("Data loaded. Sites:", len(sites))

# ═══════════════════════════════════════════════
# PART 1: Export Round 4 underlying data as Excel
# ═══════════════════════════════════════════════
writer = pd.ExcelWriter(os.path.join(OUT,"气候分析_底层数据.xlsx"), engine="openpyxl")

# Sheet 1: Site-level data for wind speed distribution and categories
sites_out = sites.copy()
sites_out.rename(columns={
    "site_name":"Site name","region":"Region","mean_wind":"Mean wind (m/s)",
    "mean_temp":"Mean temp (C)","total_precip":"Total precip (mm)",
    "sand_days":"Sand/high wind days","heavy_rain_days":"Heavy rain days",
    "heatwave_days":"Heatwave days"
}, inplace=True)
sites_out.to_excel(writer, sheet_name="Site data (wind dist + cat)", index=False)

# Sheet 2: Regional summaries
reg_summary = sites.groupby("region").agg(
    n_sites=("mean_wind","count"),
    mean_wind=("mean_wind","mean"),
    median_wind=("mean_wind","median"),
    std_wind=("mean_wind","std"),
    p25_wind=("mean_wind",lambda x: x.quantile(0.25)),
    p75_wind=("mean_wind",lambda x: x.quantile(0.75)),
    mean_temp=("mean_temp","mean"),
    total_precip=("total_precip","sum"),
    sand_days=("sand_days","sum"),
    heavy_rain_days=("heavy_rain_days","sum"),
    heatwave_days=("heatwave_days","sum")
).reset_index()
reg_summary["Region"] = reg_summary["region"].map(region_labels)
reg_summary.drop(columns=["region"], inplace=True)
reg_summary.to_excel(writer, sheet_name="Regional summaries", index=False)

# Sheet 3: Wind categories by region
def wcat(w):
    if w < 2: return "Low (<2)"
    if w < 4: return "Moderate (2-4)"
    if w < 6: return "Good (4-6)"
    return "Strong (>6)"
sites["wcat"] = sites["mean_wind"].apply(wcat)
cat_pivot = sites.groupby(["region","wcat"]).size().unstack(fill_value=0)
cat_pivot_pct = cat_pivot.div(cat_pivot.sum(axis=1), axis=0) * 100
cat_pivot_pct.index = [region_labels[r] for r in cat_pivot_pct.index]
cat_pivot_pct.to_excel(writer, sheet_name="Wind categories (%)")

# Sheet 4: Monthly data (sand events + temp)
rm_out = rm.copy()
rm_out["Region"] = rm_out["region"].map(region_labels)
rm_out.rename(columns={
    "month":"Month","heatwave":"Heatwave days","sand":"Sand/high wind days",
    "heavy_rain":"Heavy rain days","mean_temp":"Mean temp (C)"
}, inplace=True)
rm_out.drop(columns=["composite","region"], inplace=True)
rm_out.to_excel(writer, sheet_name="Monthly events + temp", index=False)

# Sheet 5: Extreme events summary
events_sum = sites.groupby("region")[["sand_days","heavy_rain_days","heatwave_days"]].sum()
events_sum.index = [region_labels[r] for r in events_sum.index]
events_sum.to_excel(writer, sheet_name="Extreme events total")

writer.close()
print("OK Part 1: Round 4 data exported to 气候分析_底层数据.xlsx")

# ═══════════════════════════════════════════════
# PART 2: Process daily CSV for monthly wind speed by region
# ═══════════════════════════════════════════════
print(" Reading daily CSV for monthly wind speed...")
# Build site_name -> region mapping
site_region = sites[["site_name","region"]].copy()
site_region.columns = ["site_name","region"]

# Read daily CSV in chunks
chunks = []
reader = pd.read_csv(os.path.join(DATA,"pv_sites_daily_climate_2025.csv"),
                     usecols=["site_name","wind_speed_ms","date"],
                     chunksize=200000,
                     dtype={"site_name":str,"wind_speed_ms":"float32","date":str})
for i, chunk in enumerate(reader):
    chunk["month"] = pd.to_datetime(chunk["date"]).dt.month
    chunk = chunk.merge(site_region, on="site_name", how="inner")
    # Aggregate by region and month
    agg = chunk.groupby(["region","month"])["wind_speed_ms"].agg(["mean","std","count"]).reset_index()
    chunks.append(agg)
    if (i+1) % 5 == 0:
        print(f"  Processed {i+1} chunks...")

monthly_wind = pd.concat(chunks, ignore_index=True)
monthly_wind_agg = monthly_wind.groupby(["region","month"]).agg(
    mean_wind=("mean","mean"),
    std_wind=("std","mean"),
    n_records=("count","sum")
).reset_index()
print(f" Daily CSV processed. Shape: {monthly_wind_agg.shape}")

# Save monthly wind data for Excel
monthly_wind_out = monthly_wind_agg.copy()
monthly_wind_out["Region"] = monthly_wind_out["region"].map(region_labels)
monthly_wind_out.rename(columns={
    "month":"Month","mean_wind":"Mean wind (m/s)","std_wind":"Std wind (m/s)","n_records":"N records"
}, inplace=True)
monthly_wind_out.drop(columns=["region"], inplace=True)

# ═══════════════════════════════════════════════
# PART 3: WPD calculations for Stilling analysis
# ═══════════════════════════════════════════════
rho = 1.225  # air density kg/m3
sites["wpd"] = 0.5 * rho * sites["mean_wind"]**3  # WPD in W/m2
sites["wpd_class"] = pd.cut(sites["wpd"], bins=[0,50,100,200,400,10000],
                            labels=["Very low","Low","Moderate","Good","Excellent"])

# Regional WPD stats
wpd_stats = sites.groupby("region")["wpd"].agg(["mean","median","std","min","max"]).reset_index()

# WPD loss from stilling
stilling_rates = [0, 0.12, 0.24, 0.36]  # m/s decline per decade; 0, 1, 2, 3 decades
for r in stilling_rates:
    sites[f"wpd_dec{r}"] = 0.5 * rho * np.maximum(sites["mean_wind"] - r, 0)**3

wpd_loss = sites.groupby("region").apply(
    lambda g: pd.Series({
        f"WPD_loss_{r}m_s": (g["wpd"].mean() - g[f"wpd_dec{r}"].mean()) / g["wpd"].mean() * 100
        for r in stilling_rates[1:]
    })
).reset_index()

# ═══════════════════════════════════════════════
# PART 4: Stilling-themed plots
# ═══════════════════════════════════════════════
print("\n Generating Stilling-themed plots...")

# ─── Plot a: WPD distribution by region (boxplot) ───
fig, ax = plt.subplots(figsize=(5.0,3.2))
positions = np.arange(len(regions_order))
data_wpd = [sites[sites["region"]==r]["wpd"].values / 1000 for r in regions_order]  # W/m2 -> kW/m2
bp = ax.boxplot(data_wpd, positions=positions, widths=0.65, patch_artist=True,
                showmeans=True, meanline=True,
                medianprops={"color":"black","linewidth":1.2},
                meanprops={"color":"red","linewidth":1.0,"linestyle":"--"})
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(region_colors[regions_order[i]])
    patch.set_alpha(0.5)
ax.set_xticks(positions)
ax.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6.5)
ax.set_ylabel("Wind power density (kW/m$^2$)")
ax.set_title("a  Wind power density by region (2025)\nWPD = \u00bd\u03c1v$^3$")
ax.grid(axis="y", alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_wpd_dist{ext}"), dpi=300)
print("  Plot a done: fig_still_wpd_dist")
plt.close(fig)

# ─── Plot b: Cubic relationship — wind speed vs WPD curve ───
fig, ax = plt.subplots(figsize=(5.0,3.2))
v_vals = np.linspace(0, 8, 200)
wpd_vals = 0.5 * rho * v_vals**3 / 1000  # kW/m2
ax.plot(v_vals, wpd_vals, "k-", lw=1.5, label="WPD = \u00bd\u03c1v$^3$")

# Mark regional mean positions
for r in regions_order:
    mv = sites[sites["region"]==r]["mean_wind"].mean()
    mw = 0.5 * rho * mv**3 / 1000
    ax.scatter([mv], [mw], c=region_colors[r], s=25, zorder=5, edgecolors="white", linewidths=0.5)
    ax.annotate(region_labels[r], (mv, mw), textcoords="offset points",
                xytext=(5,3), fontsize=5.5, color=region_colors[r])

# Annotate stilling impact
v_base = 4.0
v_still = v_base - 0.12
wpd_base = 0.5 * rho * v_base**3 / 1000
wpd_still = 0.5 * rho * v_still**3 / 1000
ax.annotate("", xy=(v_still, wpd_base), xytext=(v_base, wpd_base),
            arrowprops=dict(arrowstyle="->", color="#D73027", lw=1.5))
ax.annotate("", xy=(v_still, wpd_still), xytext=(v_still, wpd_base),
            arrowprops=dict(arrowstyle="->", color="#4575B4", lw=1.5))
ax.text(v_base-0.08, wpd_base*1.08, "\u0394v = \u22120.12 m/s/decade", fontsize=6, color="#D73027", ha="center")
ax.text(v_still+0.08, (wpd_base+wpd_still)/2, "\u0394WPD = {:.1f}%".format((wpd_base-wpd_still)/wpd_base*100),
        fontsize=6, color="#4575B4", ha="left", va="center", rotation=90)

ax.set_xlabel("Wind speed (m/s)")
ax.set_ylabel("Wind power density (kW/m$^2$)")
ax.set_title("b  Cubic nonlinearity: small wind speed change\ndrives large WPD change")
ax.legend(loc="upper left", fontsize=6)
ax.set_xlim(0, 7.5)
ax.grid(alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_cubic_curve{ext}"), dpi=300)
print("  Plot b done: fig_still_cubic_curve")
plt.close(fig)

# ─── Plot c: Low-wind vulnerability by region ───
fig, ax = plt.subplots(figsize=(5.0,3.2))
x = np.arange(len(regions_order))
width = 0.30
thresholds = [3.0, 4.0, 5.0]
colors_t = ["#D73027", "#FC8D59", "#FEE08B"]
labels_t = ["< 3 m/s (near cut-in)", "< 4 m/s (marginal)", "< 5 m/s (sub-optimal)"]
for i, (thr, c, lb) in enumerate(zip(thresholds, colors_t, labels_t)):
    pcts = [sites[sites["region"]==r]["mean_wind"].lt(thr).mean() * 100 for r in regions_order]
    ax.bar(x + (i-1)*width, pcts, width, color=c, alpha=0.8, label=lb, edgecolor="white", linewidth=0.3)
ax.set_xticks(x)
ax.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6.5)
ax.set_ylabel("Sites below threshold (%)")
ax.set_title("c  Wind resource vulnerability to stilling")
ax.legend(loc="upper left", fontsize=5.5)
ax.grid(axis="y", alpha=0.3, lw=0.5)
ax.set_ylim(0, 105)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_vulnerability{ext}"), dpi=300)
print("  Plot c done: fig_still_vulnerability")
plt.close(fig)

# ─── Plot d: Monthly wind speed pattern by region (from daily CSV) ───
fig, ax = plt.subplots(figsize=(5.0,3.2))
months = np.arange(1, 13)
for r in regions_order:
    sub = monthly_wind_agg[monthly_wind_agg["region"]==r]
    sub = sub.set_index("month").reindex(range(1,13))
    ax.plot(months, sub["mean_wind"].values, "o-", color=region_colors[r], lw=1.2, ms=3,
            label=region_labels[r])
ax.set_xlabel("Month")
ax.set_ylabel("Mean wind speed (m/s)")
ax.set_title("d  Seasonal wind speed patterns by region (2025)")
ax.set_xticks(months)
ax.legend(loc="upper left", fontsize=5.5, ncol=2)
ax.grid(alpha=0.3, lw=0.5)
# Highlight spring and winter seasons relevant to stilling mechanism
ax.axvspan(11.5, 13.5, alpha=0.06, color="#1F78B4")
ax.text(12.5, ax.get_ylim()[1]*0.95, "Winter (Siberian High)", fontsize=6, color="#1F78B4", ha="center")
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_monthly_pattern{ext}"), dpi=300)
print("  Plot d done: fig_still_monthly_pattern")
plt.close(fig)

# ─── Plot e: WPD loss sensitivity to cumulative stilling ───
fig, ax = plt.subplots(figsize=(5.0,3.2))
x = np.arange(len(regions_order))
for j, rate in enumerate(stilling_rates[1:]):
    losses = []
    for r in regions_order:
        sub = sites[sites["region"]==r]
        base = sub["wpd"].mean()
        dec = 0.5 * rho * np.maximum(sub["mean_wind"] - rate, 0)**3
        loss = (base - dec.mean()) / base * 100
        losses.append(loss)
    ax.bar(x + (j-1)*0.25, losses, 0.25, alpha=0.7,
           color=["#FDDBC7","#FDAE61","#D73027"][j],
           label=f"{rate} m/s decline ({rate/0.12:.0f} decades)", edgecolor="white", linewidth=0.3)
ax.set_xticks(x)
ax.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6.5)
ax.set_ylabel("WPD loss (%)")
ax.set_title("e  Cumulative stilling impact on wind power density")
ax.legend(loc="upper left", fontsize=5.5)
ax.grid(axis="y", alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_wpd_loss{ext}"), dpi=300)
print("  Plot e done: fig_still_wpd_loss")
plt.close(fig)

# ═══════════════════════════════════════════════
# PART 5: Export Stilling data as Excel
# ═══════════════════════════════════════════════
writer2 = pd.ExcelWriter(os.path.join(OUT,"静风效应_Stilling_数据.xlsx"), engine="openpyxl")

# Sheet 1: WPD by site
wpd_out = sites[["site_name","region","mean_wind","wpd","wpd_class"]].copy()
wpd_out.columns = ["Site name","Region","Mean wind (m/s)","WPD (W/m2)","WPD class"]
wpd_out.to_excel(writer2, sheet_name="WPD by site", index=False)

# Sheet 2: Regional WPD stats
wpd_stats_out = wpd_stats.copy()
wpd_stats_out["Region"] = wpd_stats_out["region"].map(region_labels)
wpd_stats_out.columns = ["Region_code","Mean WPD","Median WPD","Std WPD","Min WPD","Max WPD","Region"]
wpd_stats_out.to_excel(writer2, sheet_name="Regional WPD stats", index=False)

# Sheet 3: Low-wind vulnerability
vuln_data = []
for r in regions_order:
    sub = sites[sites["region"]==r]
    vuln_data.append({
        "Region": region_labels[r],
        "Sites < 3 m/s (%)": sub["mean_wind"].lt(3.0).mean() * 100,
        "Sites < 4 m/s (%)": sub["mean_wind"].lt(4.0).mean() * 100,
        "Sites < 5 m/s (%)": sub["mean_wind"].lt(5.0).mean() * 100,
        "N sites": len(sub)
    })
pd.DataFrame(vuln_data).to_excel(writer2, sheet_name="Low-wind vulnerability", index=False)

# Sheet 4: Monthly wind speed
monthly_wind_out.to_excel(writer2, sheet_name="Monthly wind speed", index=False)

# Sheet 5: WPD loss from cumulative stilling
wpd_loss_out = wpd_loss.copy()
wpd_loss_out["Region"] = wpd_loss_out["region"].map(region_labels)
wpd_loss_out.drop(columns=["region"], inplace=True)
wpd_loss_out.to_excel(writer2, sheet_name="WPD loss from stilling", index=False)

writer2.close()
print("OK Part 5: Stilling data exported to 静风效应_Stilling_数据.xlsx")

print("\nDONE All done!")
