#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2025年中国气候数据对风力发电影响分析
参考：《全球气候变化对全国风能电力系统的影响》
"""
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as ticker

matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans","sans-serif"],
"font.size":7,"axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":0.8,
"axes.labelsize":8,"axes.titlesize":9,"xtick.labelsize":7,"ytick.labelsize":7,
"legend.fontsize":6.5,"legend.frameon":False,"lines.linewidth":1.2,"lines.markersize":3,
"figure.dpi":150,"savefig.dpi":600,"savefig.bbox":"tight"})

OUT = r"C:\Users\Administrator\Documents\风能"

# ── Load data ──
sites = pd.read_csv(r"C:\Users\Administrator\Documents\光伏发电\site_aggregated.csv",
                    usecols=["site_name","region","mean_wind","mean_temp","total_precip",
                             "sand_days","heavy_rain_days","heatwave_days"])
rm = pd.read_csv(r"C:\Users\Administrator\Documents\光伏发电\region_monthly.csv")

regions_order = ["东北","华北","西北","华东","华南","华中","西南"]
region_colors = {"东北":"#1F78B4","华北":"#E31A1C","西北":"#FF7F00",
                 "华东":"#33A02C","华南":"#6A3D9A","华中":"#FDBF6F","西南":"#B15928"}
region_labels = {"东北":"Northeast","华北":"North China","西北":"Northwest",
                 "华东":"East China","华南":"South China","华中":"Central China","西南":"Southwest"}

# ════ Sheet 1: Wind speed distribution by region ════
fig, ax = plt.subplots(figsize=(5.0,3.2))
positions = np.arange(len(regions_order))
data = [sites[sites["region"]==r]["mean_wind"].values for r in regions_order]
bp = ax.boxplot(data, positions=positions, widths=0.65, patch_artist=True,
                showmeans=True, meanline=True,
                medianprops={"color":"black","linewidth":1.2},
                meanprops={"color":"red","linewidth":1.0,"linestyle":"--"})
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(region_colors[regions_order[i]])
    patch.set_alpha(0.5)
ax.set_xticks(positions)
ax.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right",fontsize=6.5)
ax.set_ylabel("Mean wind speed (m/s)")
ax.set_title("a  Wind speed distribution by region (2025)")
ax.grid(axis="y",alpha=0.3,lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_wind_dist{ext}"),dpi=300)
print("Plot a done")

# ════ Sheet 2: Monthly wind-related events ════
fig, ax = plt.subplots(figsize=(5.0,3.2))
months = np.arange(1,13)
bottom = np.zeros(12)
for r in regions_order:
    vals = rm[(rm["region"]==r) & (rm["sand"]>0)].set_index("month")["sand"]
    vals = vals.reindex(range(1,13),fill_value=0).values
    ax.bar(months, vals, bottom=bottom, label=region_labels[r], color=region_colors[r], alpha=0.7, width=0.8)
    bottom += vals
ax.set_xlabel("Month"); ax.set_ylabel("Sand/high wind days")
ax.set_title("b  Monthly sand/high wind event days by region")
ax.set_xticks(months); ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
ax.legend(loc="upper right",fontsize=5.5,ncol=2)
ax.grid(axis="y",alpha=0.3,lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_sand_monthly{ext}"),dpi=300)
print("Plot b done")

# ════ Sheet 3: Extreme events per region ════
fig, (a1,a2) = plt.subplots(1,2,figsize=(5.8,3.0))
x = np.arange(len(regions_order))
events_sum = sites.groupby("region")[["sand_days","heavy_rain_days","heatwave_days"]].sum()
a1.bar(x-0.2, events_sum.loc[regions_order,"sand_days"]/1000, 0.35,
       color="#D73027",alpha=0.7,label="Sand/high wind")
a1.bar(x+0.2, events_sum.loc[regions_order,"heavy_rain_days"]/1000, 0.35,
       color="#4575B4",alpha=0.7,label="Heavy rain")
a1.set_xticks(x); a1.set_xticklabels([region_labels[r] for r in regions_order],rotation=30,ha="right",fontsize=6)
a1.set_ylabel("Event days (x1000)"); a1.set_title("c  Extreme events (sand + rain)")
a1.legend(fontsize=6); a1.grid(axis="y",alpha=0.3,lw=0.5)

heat = events_sum.loc[regions_order,"heatwave_days"]/1000
a2.bar(x, heat, color="#FC4E2A",alpha=0.7,width=0.6)
a2.set_xticks(x); a2.set_xticklabels([region_labels[r] for r in regions_order],rotation=30,ha="right",fontsize=6)
a2.set_ylabel("Heatwave days (x1000)"); a2.set_title("d  Heatwave events")
a2.grid(axis="y",alpha=0.3,lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_extreme_events{ext}"),dpi=300)
print("Plot c,d done")

# ════ Sheet 4: Wind resource categories ════
def wcat(w):
    if w < 2: return "Low (<2)"
    if w < 4: return "Moderate (2-4)"
    if w < 6: return "Good (4-6)"
    return "Strong (>6)"
sites["wcat"] = sites["mean_wind"].apply(wcat)
cat_order = ["Low (<2)","Moderate (2-4)","Good (4-6)"]
cat_colors = {"Low (<2)":"#FDDBC7","Moderate (2-4)":"#FDAE61","Good (4-6)":"#1A9850","Strong (>6)":"#000000"}

fig, ax = plt.subplots(figsize=(5.0,3.2))
total = len(sites)
for r in regions_order:
    sub = sites[sites["region"]==r]
    pcts = [len(sub[sub["wcat"]==c])/len(sub)*100 for c in cat_order]
    ax.barh(r, pcts[0], left=0, color=cat_colors[cat_order[0]], edgecolor="white",height=0.6,label=cat_order[0] if r=="东北" else "")
    ax.barh(r, pcts[1], left=pcts[0], color=cat_colors[cat_order[1]], edgecolor="white",height=0.6,label=cat_order[1] if r=="东北" else "")
    ax.barh(r, pcts[2], left=pcts[0]+pcts[1], color=cat_colors[cat_order[2]], edgecolor="white",height=0.6,label=cat_order[2] if r=="东北" else "")
ax.set_yticks(range(len(regions_order)))
ax.set_yticklabels([region_labels[r] for r in regions_order],fontsize=7)
ax.set_xlabel("Share of sites (%)")
ax.set_title("e  Wind resource categories by region")
ax.legend(loc="lower right",fontsize=6)
ax.set_xlim(0,100); ax.grid(axis="x",alpha=0.3,lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_wind_categories{ext}"),dpi=300)
print("Plot e done")

# ════ Sheet 5: Wind vs Temperature scatter ════
fig, ax = plt.subplots(figsize=(5.0,3.2))
for r in regions_order:
    sub = sites[sites["region"]==r]
    ax.scatter(sub["mean_temp"], sub["mean_wind"], c=region_colors[r], s=1.5, alpha=0.3, label=region_labels[r])
ax.set_xlabel("Mean temperature (C)"); ax.set_ylabel("Mean wind speed (m/s)")
ax.set_title("f  Wind speed vs temperature by region")
ax.legend(loc="upper left",fontsize=5.5,markerscale=4)
ax.grid(alpha=0.3,lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_wind_vs_temp{ext}"),dpi=300)
print("Plot f done")

# ════ Sheet 6: Monthly temperature patterns + wind impact zone ════
fig, a1 = plt.subplots(figsize=(4.5,3.2))
for r in regions_order:
    sub = rm[rm["region"]==r]
    a1.plot(sub["month"], sub["mean_temp"], "o-", color=region_colors[r], lw=1.2, ms=2.5, label=region_labels[r])
a1.set_xlabel("Month"); a1.set_ylabel("Mean temperature (C)")
a1.set_title("g  Monthly temperature patterns (2025)")
a1.set_xticks(range(1,13)); a1.legend(loc="upper right",fontsize=5.5,ncol=2)
a1.grid(axis="y",alpha=0.3,lw=0.5)
# Highlight high wind season
a1.axvspan(2.5,4.5,alpha=0.08,color="#D73027")
a1.text(3.5,-18,"Spring sand\nseason",fontsize=6,color="#D73027",ha="center")
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_monthly_temp{ext}"),dpi=300)
print("Plot g done")

print("All climate analysis plots done!")
print(f"Plots saved to {OUT}")
print("New files: fig_clim_*.png/pdf/svg")
