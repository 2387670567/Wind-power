import os, numpy as np, pandas as pd, gc, warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as ticker
warnings.filterwarnings('ignore')
matplotlib.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans','sans-serif'],
'font.size':7,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':0.8,
'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,
'legend.fontsize':6.5,'legend.frameon':False,'lines.linewidth':1.2,'lines.markersize':3,
'figure.dpi':150,'savefig.dpi':600,'savefig.bbox':'tight'})

BASE = r'C:\Users\Administrator\Documents\风能'
OUT = os.path.join(BASE, 'Wind_Climate_Renewed')
NEW_CSV = os.path.join(BASE, 'Wind_sites_daily_climate_2025.csv')

R = ['东北','华北','西北','华东','华南','华中','西南']
RC = {'东北':'#3B7EA1','华北':'#D64B4B','西北':'#E98A3E',
      '华东':'#4CA96D','华南':'#8B5E9C','华中':'#D4A76A','西南':'#B55539'}
RL = {'东北':'Northeast','华北':'North China','西北':'Northwest',
      '华东':'East China','华南':'South China','华中':'Central China','西南':'Southwest'}
rho = 1.225; pos = np.arange(7); months = np.arange(1,13)

map_df = pd.read_csv(os.path.join(OUT,'_site_region_map.csv'))
site_region = dict(zip(map_df['site_name'], map_df['region']))

print('Loading data...')
chunks = []
reader = pd.read_csv(NEW_CSV, usecols=['site_name','wind_speed_ms','wind_speed_max_ms',
    'temp_mean_C','temp_max_C','date','is_heatwave_day','is_heavy_rain_day','is_high_wind_sand_day','latitude','longitude'],
    chunksize=150000)
for i,c in enumerate(reader):
    c['region'] = c['site_name'].map(site_region)
    c = c.dropna(subset=['region']).reset_index(drop=True)
    c['month'] = pd.to_datetime(c['date']).dt.month
    chunks.append(c)
    if (i+1)%5==0: print(f'Chunk {i+1}')
    gc.collect()
df = pd.concat(chunks, ignore_index=True)
del chunks, reader; gc.collect()
print(f'Total rows: {len(df)}')

site_agg = df.groupby(['site_name','region']).agg(
    mean_wind=('wind_speed_ms','mean'),max_wind=('wind_speed_max_ms','mean'),
    mean_temp=('temp_mean_C','mean'),max_temp=('temp_max_C','mean'),
    sand_days=('is_high_wind_sand_day','sum'),heavy_rain_days=('is_heavy_rain_day','sum'),
    heatwave_days=('is_heatwave_day','sum'),lat=('latitude','first'),lon=('longitude','first')
).reset_index()
print(f'Site agg: {len(site_agg)}')
monthly = df.groupby(['region','month']).agg(
    mean_wind=('wind_speed_ms','mean'),max_wind=('wind_speed_max_ms','mean'),
    mean_temp=('temp_mean_C','mean'),sand=('is_high_wind_sand_day','sum')).reset_index()
del df; gc.collect()
print('Done')
for r in R:
    n = len(site_agg[site_agg['region']==r])
    print(f'  {RL[r]}: {n}')

def sfx(base):
    for e in ['.svg','.pdf','.png']:
        plt.savefig(os.path.join(OUT, base + e), dpi=300)
    plt.close(plt.gcf())

# 1. FIX fig_clim_wind_dist
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.5,3.2))
for ax,col,tl,yl in [(a1,'mean_wind','a Mean wind by region','Mean wind (m/s)'),
                       (a2,'max_wind','b Max wind by region','Max wind (m/s)')]:
    d=[site_agg[site_agg['region']==r][col].values for r in R]
    bp=ax.boxplot(d,positions=pos,widths=0.55,patch_artist=True,showmeans=True,meanline=True,
                  medianprops={'color':'#2C2C2C','lw':1.0},meanprops={'color':'#D64B4B','lw':0.8,'linestyle':'--'})
    for j,p in enumerate(bp['boxes']):p.set_facecolor(RC[R[j]]);p.set_alpha(0.45);p.set_edgecolor(RC[R[j]]);p.set_lw(0.8)
    for j,wh in enumerate(bp['whiskers']):wh.set_color('#666666')
    for j,c in enumerate(bp['caps']):c.set_color('#666666')
    ax.set_xticks(pos);ax.set_xticklabels([RL[r] for r in R],rotation=25,ha='right',fontsize=6.5)
    ax.set_ylabel(yl);ax.set_title(tl);ax.grid(axis='y',alpha=0.2,lw=0.4)
fig.tight_layout();sfx('fig_clim_wind_dist');print('1 done')

# 2. FIX fig_clim_wind_categories - add legend, replace black
def wcat(w): return 'Low (<2)' if w<2 else ('Moderate (2-4)' if w<4 else ('Good (4-6)' if w<6 else 'Strong (>6)'))
ccol={'Low (<2)':'#FDDBC7','Moderate (2-4)':'#FDAE61','Good (4-6)':'#1A9850','Strong (>6)':'#386CB0'}
cl=['Low (<2)','Moderate (2-4)','Good (4-6)','Strong (>6)']
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.5,3.2))
for ax,col,tl in [(a1,'mean_wind','a Mean wind categories'),(a2,'max_wind','b Max wind categories')]:
    for r in R:
        sub=site_agg[site_agg['region']==r];l=0
        p=[len(sub[sub[col].apply(wcat)==c])/len(sub)*100 for c in cl]
        for ci,c in enumerate(cl):
            ax.barh(r,p[ci],left=l,color=ccol[c],ec='white',height=0.6,label=c if r=='东北' and ci==0 else '');l+=p[ci]
    ax.set_yticks(range(7));ax.set_yticklabels([RL[r] for r in R],fontsize=7)
    ax.set_xlabel('Share of sites (%)');ax.set_title(tl);ax.set_xlim(0,100);ax.grid(axis='x',alpha=0.2,lw=0.4)
    h=[plt.Rectangle((0,0),1,1,color=ccol[c],ec='white') for c in cl]
    ax.legend(h,cl,loc='lower right',fontsize=5.5,frameon=True,facecolor='white',edgecolor='#CCCCCC',framealpha=0.8)
fig.tight_layout();sfx('fig_clim_wind_categories');print('2 done')

# 3. FIX fig_still_wpd_dist
site_agg['wpd_mean']=0.5*rho*site_agg['mean_wind']**3;site_agg['wpd_max']=0.5*rho*site_agg['max_wind']**3
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.5,3.2))
for ax,col,tl in [(a1,'wpd_mean','a WPD from mean wind'),(a2,'wpd_max','b WPD from max wind')]:
    d=[site_agg[site_agg['region']==r][col].values/1000 for r in R]
    bp=ax.boxplot(d,positions=pos,widths=0.55,patch_artist=True,showmeans=True,meanline=True,
                  medianprops={'color':'#2C2C2C','lw':1.0},meanprops={'color':'#D64B4B','lw':0.8,'linestyle':'--'})
    for j,p in enumerate(bp['boxes']):p.set_facecolor(RC[R[j]]);p.set_alpha(0.45);p.set_edgecolor(RC[R[j]]);p.set_lw(0.8)
    for j,wh in enumerate(bp['whiskers']):wh.set_color('#666666')
    for j,c in enumerate(bp['caps']):c.set_color('#666666')
    ax.set_xticks(pos);ax.set_xticklabels([RL[r] for r in R],rotation=25,ha='right',fontsize=6.5)
    ax.set_ylabel('WPD (kW/m$^2$)');ax.set_title(tl);ax.grid(axis='y',alpha=0.2,lw=0.4)
fig.tight_layout();sfx('fig_still_wpd_dist');print('3 done')

# 4. NEW: Wind speed variability (CV)
fig,ax=plt.subplots(figsize=(5.0,3.2))
cv_data=[site_agg[site_agg['region']==r]['mean_wind'].std()/site_agg[site_agg['region']==r]['mean_wind'].mean()*100 for r in R]
ax.bar(pos,cv_data,color=[RC[r] for r in R],alpha=0.75,width=0.6,ec='white',lw=0.5)
ax.set_xticks(pos);ax.set_xticklabels([RL[r] for r in R],rotation=25,ha='right',fontsize=6.5)
ax.set_ylabel('Coefficient of variation (%)');ax.set_title('a Wind speed variability (CV) by region')
ax.grid(axis='y',alpha=0.2,lw=0.4)
for i,v in enumerate(cv_data):ax.text(i,v+0.3,f'{v:.1f}%',ha='center',fontsize=5.5)
fig.tight_layout();sfx('fig_novel_wind_variability');print('4 new')

# 5. NEW: Geographic wind resource map
fig,ax=plt.subplots(figsize=(5.5,3.5))
for r in R:
    sub=site_agg[site_agg['region']==r]
    sc=ax.scatter(sub['lon'],sub['lat'],c=sub['mean_wind'],s=1.5,cmap='YlOrRd',vmin=0.5,vmax=5,alpha=0.5)
ax.set_xlabel('Longitude');ax.set_ylabel('Latitude');ax.set_title('a Geographic wind resource distribution')
cbar=plt.colorbar(sc,ax=ax,shrink=0.75);cbar.set_label('Mean wind speed (m/s)',fontsize=6.5);cbar.ax.tick_params(labelsize=6)
ax.grid(alpha=0.15,lw=0.3)
fig.tight_layout();sfx('fig_novel_wind_map');print('5 new')

# 6. NEW: Productive range analysis
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.5,3.2))
for ax,col,tl in [(a1,'mean_wind','a Sites with mean wind 3-25 m/s'),(a2,'max_wind','b Sites with max wind 3-25 m/s')]:
    fracs=[(site_agg[site_agg['region']==r][col].between(3,25).mean()*100) for r in R]
    ax.bar(pos,fracs,color=[RC[r] for r in R],alpha=0.75,width=0.6,ec='white',lw=0.5)
    ax.set_xticks(pos);ax.set_xticklabels([RL[r] for r in R],rotation=25,ha='right',fontsize=6.5)
    ax.set_ylabel('Sites in productive range (%)');ax.set_title(tl);ax.grid(axis='y',alpha=0.2,lw=0.4);ax.set_ylim(0,105)
    for i,v in enumerate(fracs):ax.text(i,v+1.5,f'{v:.0f}%',ha='center',fontsize=5.5)
fig.tight_layout();sfx('fig_novel_productive_range');print('6 new')

# 7. NEW: Temperature-wind correlation
corrs=[]
for r in R:
    sub=site_agg[site_agg['region']==r];corrs.append(sub['mean_temp'].corr(sub['mean_wind']))
fig,ax=plt.subplots(figsize=(5.0,3.2))
colors_bar=['#D64B4B' if c<0 else '#4CA96D' for c in corrs]
ax.bar(pos,corrs,color=colors_bar,alpha=0.75,width=0.6,ec='white',lw=0.5)
ax.set_xticks(pos);ax.set_xticklabels([RL[r] for r in R],rotation=25,ha='right',fontsize=6.5)
ax.set_ylabel('Correlation (temp vs wind)');ax.set_title('a Temperature-wind correlation by region')
ax.grid(axis='y',alpha=0.2,lw=0.4);ax.axhline(0,color='#666666',lw=0.5)
for i,v in enumerate(corrs):ax.text(i,v+0.02 if v>=0 else v-0.07,f'{v:.3f}',ha='center',fontsize=5.5)
fig.tight_layout();sfx('fig_novel_temp_wind_corr');print('7 new')

print('ALL DONE!')
