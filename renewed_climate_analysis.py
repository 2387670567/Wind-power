#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Recalc all wind-climate & stilling plots from Wind_sites_daily_climate_2025.csv
Uses max wind speed where applicable. Output → Wind_Climate_Renewed/
"""
import os, numpy as np, pandas as pd, gc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as ticker
from datetime import datetime

# ── nature-figure style ──
matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans","sans-serif"],
"font.size":7,"axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":0.8,
"axes.labelsize":8,"axes.titlesize":9,"xtick.labelsize":7,"ytick.labelsize":7,
"legend.fontsize":6.5,"legend.frameon":False,"lines.linewidth":1.2,"lines.markersize":3,
"figure.dpi":150,"savefig.dpi":600,"savefig.bbox":"tight"})

BASE = r"C:\Users\Administrator\Documents\风能"
OUT = os.path.join(BASE, "Wind_Climate_Renewed")
os.makedirs(OUT, exist_ok=True)
DATA = r"C:\Users\Administrator\Documents\光伏发电"
NEW_CSV = os.path.join(BASE, "Wind_sites_daily_climate_2025.csv")

# ── 1. Load old site‑region mapping ──
old_sites = pd.read_csv(os.path.join(DATA,"site_aggregated.csv"),
                        usecols=["site_name","region","lat","lon"])
site_region = old_sites[["site_name","region"]].drop_duplicates()
print(f"Region mapping loaded: {len(site_region)} unique sites")

regions_order = ["东北","华北","西北","华东","华南","华中","西南"]
region_colors = {"东北":"#1F78B4","华北":"#E31A1C","西北":"#FF7F00",
                 "华东":"#33A02C","华南":"#6A3D9A","华中":"#FDBF6F","西南":"#B15928"}
region_labels = {"东北":"Northeast","华北":"North China","西北":"Northwest",
                 "华东":"East China","华南":"South China","华中":"Central China","西南":"Southwest"}
rho = 1.225

# ── 2. Process new daily CSV in chunks → site aggregates + monthly ──
print("Processing 837MB daily CSV in chunks...")
chunk_list = []
reader = pd.read_csv(NEW_CSV, usecols=["site_name","wind_speed_ms","wind_speed_max_ms",
                                        "temp_mean_C","temp_max_C","date",
                                        "is_heatwave_day","is_heavy_rain_day","is_high_wind_sand_day"],
                     chunksize=150000, dtype={"site_name":str,"wind_speed_ms":"float32",
                     "wind_speed_max_ms":"float32","temp_mean_C":"float32",
                     "temp_max_C":"float32","date":str,
                     "is_heatwave_day":"int8","is_heavy_rain_day":"int8","is_high_wind_sand_day":"int8"})

for i, chunk in enumerate(reader):
    chunk["month"] = pd.to_datetime(chunk["date"]).dt.month
    chunk = chunk.merge(site_region, on="site_name", how="inner")
    chunk_list.append(chunk)
    if (i+1) % 5 == 0:
        print(f"  Processed {i+1} chunks...")
    gc.collect()

df = pd.concat(chunk_list, ignore_index=True)
del chunk_list, reader; gc.collect()
print(f"Total rows after merge: {len(df)}")

# ── Site‑level aggregates ──
site_agg = df.groupby(["site_name","region"]).agg(
    mean_wind=("wind_speed_ms","mean"),
    max_wind=("wind_speed_max_ms","mean"),
    mean_temp=("temp_mean_C","mean"),
    max_temp=("temp_max_C","mean"),
    sand_days=("is_high_wind_sand_day","sum"),
    heavy_rain_days=("is_heavy_rain_day","sum"),
    heatwave_days=("is_heatwave_day","sum")
).reset_index()
print(f"Site-level aggregates: {len(site_agg)} sites")

# ── Region‑month aggregates ──
monthly = df.groupby(["region","month"]).agg(
    mean_wind=("wind_speed_ms","mean"),
    max_wind=("wind_speed_max_ms","mean"),
    mean_temp=("temp_mean_C","mean"),
    sand=("is_high_wind_sand_day","sum")
).reset_index()
print(f"Region-month aggregates done")

del df; gc.collect()

# ══════════════════════════════════════════════════════
#  PLOTS
# ══════════════════════════════════════════════════════

# ─── 1. fig_clim_wind_dist  (mean + max distribution) ───
fig, (a1, a2) = plt.subplots(1,2,figsize=(6.2,3.0))
positions = np.arange(len(regions_order))
for ax, col, title, ylab in [
    (a1,"mean_wind","a  Mean wind speed by region","Mean wind (m/s)"),
    (a2,"max_wind","b  Max wind speed by region","Max wind (m/s)")]:
    data = [site_agg[site_agg["region"]==r][col].values for r in regions_order]
    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                    showmeans=True, meanline=True,
                    medianprops={"color":"black","linewidth":1.0},
                    meanprops={"color":"red","linewidth":0.8,"linestyle":"--"})
    for j, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(region_colors[regions_order[j]])
        patch.set_alpha(0.5)
    ax.set_xticks(positions)
    ax.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6)
    ax.set_ylabel(ylab); ax.set_title(title)
    ax.grid(axis="y", alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_wind_dist{ext}"), dpi=300)
print("1/11 fig_clim_wind_dist done")
plt.close(fig)

# ─── 2. fig_clim_sand_monthly  ───
fig, ax = plt.subplots(figsize=(5.0,3.2))
months = np.arange(1,13)
bottom = np.zeros(12)
for r in regions_order:
    vals = monthly[monthly["region"]==r].set_index("month")["sand"]
    vals = vals.reindex(range(1,13), fill_value=0).values
    ax.bar(months, vals, bottom=bottom, label=region_labels[r], color=region_colors[r], alpha=0.7, width=0.8)
    bottom += vals
ax.set_xlabel("Month"); ax.set_ylabel("Sand/high wind days")
ax.set_title("a  Monthly sand/high wind event days by region (new data)")
ax.set_xticks(months); ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
ax.legend(loc="upper right", fontsize=5.5, ncol=2)
ax.grid(axis="y", alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_sand_monthly{ext}"), dpi=300)
print("2/11 fig_clim_sand_monthly done")
plt.close(fig)

# ─── 3. fig_clim_extreme_events  ───
fig, (a1,a2) = plt.subplots(1,2,figsize=(5.8,3.0))
x = np.arange(len(regions_order))
events_sum = site_agg.groupby("region")[["sand_days","heavy_rain_days","heatwave_days"]].sum()
a1.bar(x-0.2, events_sum.loc[regions_order,"sand_days"]/1000, 0.35,
       color="#D73027", alpha=0.7, label="Sand/high wind")
a1.bar(x+0.2, events_sum.loc[regions_order,"heavy_rain_days"]/1000, 0.35,
       color="#4575B4", alpha=0.7, label="Heavy rain")
a1.set_xticks(x); a1.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6)
a1.set_ylabel("Event days (x1000)"); a1.set_title("a  Extreme events (sand + rain)")
a1.legend(fontsize=6); a1.grid(axis="y", alpha=0.3, lw=0.5)
heat = events_sum.loc[regions_order,"heatwave_days"]/1000
a2.bar(x, heat, color="#FC4E2A", alpha=0.7, width=0.6)
a2.set_xticks(x); a2.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6)
a2.set_ylabel("Heatwave days (x1000)"); a2.set_title("b  Heatwave events")
a2.grid(axis="y", alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_extreme_events{ext}"), dpi=300)
print("3/11 fig_clim_extreme_events done")
plt.close(fig)

# ─── 4. fig_clim_wind_categories (mean + max) ───
def wcat(w, thr=[2,4,6]):
    if w < thr[0]: return f"Low (<{thr[0]})"
    if w < thr[1]: return f"Moderate ({thr[0]}-{thr[1]})"
    if w < thr[2]: return f"Good ({thr[1]}-{thr[2]})"
    return f"Strong (>{thr[2]})"

fig, (a1,a2) = plt.subplots(1,2,figsize=(6.2,3.0))
for ax, col, title in [(a1,"mean_wind","a  Mean wind categories"),
                        (a2,"max_wind","b  Max wind categories")]:
    cats = [f"Low (<2)","Moderate (2-4)","Good (4-6)","Strong (>6)"]
    cat_colors = {"Low (<2)":"#FDDBC7","Moderate (2-4)":"#FDAE61","Good (4-6)":"#1A9850","Strong (>6)":"#000000"}
    for r in regions_order:
        sub = site_agg[site_agg["region"]==r]
        pcts = [len(sub[sub[col].apply(lambda w: wcat(w))==c])/len(sub)*100 for c in cats]
        left = 0
        for ci, c in enumerate(cats):
            ax.barh(r, pcts[ci], left=left, color=cat_colors[c], edgecolor="white", height=0.6,
                    label=c if r=="东北" and ci==0 else "")
            left += pcts[ci]
    ax.set_yticks(range(len(regions_order)))
    ax.set_yticklabels([region_labels[r] for r in regions_order], fontsize=7)
    ax.set_xlabel("Share of sites (%)"); ax.set_title(title)
    ax.legend(loc="lower right", fontsize=5.5)
    ax.set_xlim(0,100); ax.grid(axis="x", alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_wind_categories{ext}"), dpi=300)
print("4/11 fig_clim_wind_categories done")
plt.close(fig)

# ─── 5. fig_clim_wind_vs_temp (mean + max) ───
fig, (a1,a2) = plt.subplots(1,2,figsize=(6.2,3.0))
for ax, col, title in [(a1,"mean_wind","a  Mean wind vs temperature"),
                        (a2,"max_wind","b  Max wind vs temperature")]:
    for r in regions_order:
        sub = site_agg[site_agg["region"]==r]
        ax.scatter(sub["mean_temp"], sub[col], c=region_colors[r], s=1.2, alpha=0.25, label=region_labels[r])
    ax.set_xlabel("Mean temperature (C)"); ax.set_ylabel("Wind speed (m/s)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=5.5, markerscale=4)
    ax.grid(alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_wind_vs_temp{ext}"), dpi=300)
print("5/11 fig_clim_wind_vs_temp done")
plt.close(fig)

# ─── 6. fig_clim_monthly_temp  ───
fig, a1 = plt.subplots(figsize=(4.5,3.2))
for r in regions_order:
    sub = monthly[monthly["region"]==r]
    a1.plot(sub["month"], sub["mean_temp"], "o-", color=region_colors[r], lw=1.2, ms=2.5, label=region_labels[r])
a1.set_xlabel("Month"); a1.set_ylabel("Mean temperature (C)")
a1.set_title("a  Monthly temperature patterns (new data)")
a1.set_xticks(range(1,13)); a1.legend(loc="upper right", fontsize=5.5, ncol=2)
a1.grid(axis="y", alpha=0.3, lw=0.5)
a1.axvspan(2.5,4.5, alpha=0.08, color="#D73027")
a1.text(3.5, a1.get_ylim()[0]+1, "Spring sand\nseason", fontsize=6, color="#D73027", ha="center")
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_clim_monthly_temp{ext}"), dpi=300)
print("6/11 fig_clim_monthly_temp done")
plt.close(fig)

# ══════════════════════════════════════════════════════
#  STILLING PLOTS
# ══════════════════════════════════════════════════════

# ─── 7. WPD distribution (mean + max) ───
site_agg["wpd_mean"] = 0.5 * rho * site_agg["mean_wind"]**3
site_agg["wpd_max"] = 0.5 * rho * site_agg["max_wind"]**3

fig, (a1,a2) = plt.subplots(1,2,figsize=(6.2,3.0))
for ax, col, title in [(a1,"wpd_mean","a  WPD from mean wind"),
                        (a2,"wpd_max","b  WPD from max wind")]:
    data = [site_agg[site_agg["region"]==r][col].values/1000 for r in regions_order]
    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                    showmeans=True, meanline=True,
                    medianprops={"color":"black","linewidth":1.0},
                    meanprops={"color":"red","linewidth":0.8,"linestyle":"--"})
    for j, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(region_colors[regions_order[j]])
        patch.set_alpha(0.5)
    ax.set_xticks(positions)
    ax.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("WPD (kW/m$^2$)"); ax.set_title(title)
    ax.grid(axis="y", alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_wpd_dist{ext}"), dpi=300)
print("7/11 fig_still_wpd_dist done")
plt.close(fig)

# ─── 8. Cubic curve + regional points (mean + max) ───
fig, (a1,a2) = plt.subplots(1,2,figsize=(6.2,3.0))
v_vals = np.linspace(0, 8, 200)
wpd_vals = 0.5 * rho * v_vals**3 / 1000
for ax, col, title in [(a1,"mean_wind","a  Mean wind points"),
                        (a2,"max_wind","b  Max wind points")]:
    ax.plot(v_vals, wpd_vals, "k-", lw=1.5, label="WPD = \u00bd\u03c1v\u00b3")
    for r in regions_order:
        mv = site_agg[site_agg["region"]==r][col].mean()
        mw = 0.5 * rho * mv**3 / 1000
        ax.scatter([mv], [mw], c=region_colors[r], s=20, zorder=5, edgecolors="white", linewidths=0.5)
        ax.annotate(region_labels[r], (mv, mw), textcoords="offset points",
                    xytext=(4,2), fontsize=5, color=region_colors[r])
    ax.set_xlabel("Wind speed (m/s)"); ax.set_ylabel("WPD (kW/m$^2$)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=5.5)
    ax.set_xlim(0, 7.5); ax.grid(alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_cubic_curve{ext}"), dpi=300)
print("8/11 fig_still_cubic_curve done")
plt.close(fig)

# ─── 9. Low-wind vulnerability ───
fig, ax = plt.subplots(figsize=(5.0,3.2))
x = np.arange(len(regions_order))
width = 0.30
thresholds = [3.0, 4.0, 5.0]
colors_t = ["#D73027", "#FC8D59", "#FEE08B"]
labels_t = ["< 3 m/s (near cut-in)", "< 4 m/s (marginal)", "< 5 m/s (sub-optimal)"]
for i, (thr, c, lb) in enumerate(zip(thresholds, colors_t, labels_t)):
    pcts = [site_agg[site_agg["region"]==r]["mean_wind"].lt(thr).mean()*100 for r in regions_order]
    ax.bar(x+(i-1)*width, pcts, width, color=c, alpha=0.8, label=lb, edgecolor="white", linewidth=0.3)
ax.set_xticks(x)
ax.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6.5)
ax.set_ylabel("Sites below threshold (%)")
ax.set_title("a  Wind resource vulnerability to stilling (new data)")
ax.legend(loc="upper left", fontsize=5.5)
ax.grid(axis="y", alpha=0.3, lw=0.5)
ax.set_ylim(0, 105)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_vulnerability{ext}"), dpi=300)
print("9/11 fig_still_vulnerability done")
plt.close(fig)

# ─── 10. Monthly wind pattern (mean + max) ───
fig, (a1,a2) = plt.subplots(1,2,figsize=(6.2,3.0))
for ax, col, title, ylab in [
    (a1,"mean_wind","a  Mean wind speed","Wind speed (m/s)"),
    (a2,"max_wind","b  Max wind speed","Wind speed (m/s)")]:
    for r in regions_order:
        sub = monthly[monthly["region"]==r].set_index("month").reindex(range(1,13))
        ax.plot(months, sub[col].values, "o-", color=region_colors[r], lw=1.2, ms=3, label=region_labels[r])
    ax.set_xlabel("Month"); ax.set_ylabel(ylab); ax.set_title(title)
    ax.set_xticks(months); ax.legend(loc="upper left", fontsize=5, ncol=2)
    ax.grid(alpha=0.3, lw=0.5)
    ax.axvspan(11.5, 13.5, alpha=0.06, color="#1F78B4")
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_monthly_pattern{ext}"), dpi=300)
print("10/11 fig_still_monthly_pattern done")
plt.close(fig)

# ─── 11. Cumulative WPD loss ───
fig, ax = plt.subplots(figsize=(5.0,3.2))
stilling_rates = [0.12, 0.24, 0.36]
x = np.arange(len(regions_order))
for j, rate in enumerate(stilling_rates):
    losses = []
    for r in regions_order:
        sub = site_agg[site_agg["region"]==r]
        base = sub["wpd_mean"].mean()
        dec = 0.5 * rho * np.maximum(sub["mean_wind"] - rate, 0)**3
        loss = (base - dec.mean())/base*100
        losses.append(loss)
    ax.bar(x+(j-1)*0.25, losses, 0.25, alpha=0.7,
           color=["#FDDBC7","#FDAE61","#D73027"][j],
           label=f"{rate} m/s decline ({rate/0.12:.0f} decades)", edgecolor="white", linewidth=0.3)
ax.set_xticks(x)
ax.set_xticklabels([region_labels[r] for r in regions_order], rotation=30, ha="right", fontsize=6.5)
ax.set_ylabel("WPD loss (%)")
ax.set_title("a  Cumulative stilling impact on WPD (new data)")
ax.legend(loc="upper left", fontsize=5.5)
ax.grid(axis="y", alpha=0.3, lw=0.5)
fig.tight_layout()
for ext in [".svg",".pdf",".png"]:
    fig.savefig(os.path.join(OUT,f"fig_still_wpd_loss{ext}"), dpi=300)
print("11/11 fig_still_wpd_loss done")
plt.close(fig)

# ══════════════════════════════════════════════════════
#  EXPORT EXCEL
# ══════════════════════════════════════════════════════
writer = pd.ExcelWriter(os.path.join(OUT,"Wind_Climate_Renewed_Data.xlsx"), engine="openpyxl")

# Sheet 1: site-level data
sout = site_agg.copy()
sout.columns = ["Site name","Region","Mean wind (m/s)","Max wind (m/s)",
                "Mean temp (C)","Max temp (C)","Sand days","Heavy rain days","Heatwave days",
                "WPD mean (W/m2)","WPD max (W/m2)"]
sout.to_excel(writer, sheet_name="Site aggregates", index=False)

# Sheet 2: region summaries
reg_sum = site_agg.groupby("region").agg(
    n_sites=("mean_wind","count"),
    mean_wind=("mean_wind","mean"),
    max_wind=("max_wind","mean"),
    mean_temp=("mean_temp","mean"),
    sand_total=("sand_days","sum"),
    heavy_rain_total=("heavy_rain_days","sum"),
    heatwave_total=("heatwave_days","sum"),
    mean_wpd=("wpd_mean","mean"),
    max_wpd=("wpd_max","mean")
).reset_index()
reg_sum["Region"] = reg_sum["region"].map(region_labels)
reg_sum.to_excel(writer, sheet_name="Regional summaries", index=False)

# Sheet 3: monthly data
mout = monthly.copy()
mout["Region"] = mout["region"].map(region_labels)
mout.columns = ["Region_code","Month","Mean wind (m/s)","Max wind (m/s)","Mean temp (C)","Sand days","Region"]
mout.to_excel(writer, sheet_name="Monthly aggregates", index=False)

# Sheet 4: vulnerability
vuln = []
for r in regions_order:
    sub = site_agg[site_agg["region"]==r]
    vuln.append({"Region": region_labels[r],
                 "< 3 m/s (%)": round(sub["mean_wind"].lt(3.0).mean()*100,2),
                 "< 4 m/s (%)": round(sub["mean_wind"].lt(4.0).mean()*100,2),
                 "< 5 m/s (%)": round(sub["mean_wind"].lt(5.0).mean()*100,2),
                 "N sites": len(sub)})
pd.DataFrame(vuln).to_excel(writer, sheet_name="Vulnerability", index=False)

# Sheet 5: WPD loss
loss_rows = []
for r in regions_order:
    sub = site_agg[site_agg["region"]==r]
    base = sub["wpd_mean"].mean()
    row = {"Region": region_labels[r]}
    for rate in stilling_rates:
        dec = 0.5 * rho * np.maximum(sub["mean_wind"] - rate, 0)**3
        row[f"Loss at {rate} m/s (%)"] = round((base - dec.mean())/base*100, 2)
    loss_rows.append(row)
pd.DataFrame(loss_rows).to_excel(writer, sheet_name="WPD loss from stilling", index=False)
writer.close()

print(f"\nAll done! Output in: {OUT}")
print("Excel: Wind_Climate_Renewed_Data.xlsx")
