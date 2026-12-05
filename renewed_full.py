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
os.makedirs(OUT, exist_ok=True)
NEW_CSV = os.path.join(BASE, 'Wind_sites_daily_climate_2025.csv')

# Load mapping
map_df = pd.read_csv(os.path.join(OUT,'_site_region_map.csv'))
site_region = dict(zip(map_df['site_name'], map_df['region']))
R = ['东北','华北','西北','华东','华南','华中','西南']
RL = {'东北':'Northeast','华北':'North China','西北':'Northwest',
      '华东':'East China','华南':'South China','华中':'Central China','西南':'Southwest'}
RC = {'东北':'#1F78B4','华北':'#E31A1C','西北':'#FF7F00',
      '华东':'#33A02C','华南':'#6A3D9A','华中':'#FDBF6F','西南':'#B15928'}
rho = 1.225; pos = np.arange(7); months = np.arange(1,13)

# Process CSV
chunks = []
reader = pd.read_csv(NEW_CSV, usecols=['site_name','wind_speed_ms','wind_speed_max_ms',
    'temp_mean_C','temp_max_C','date','is_heatwave_day','is_heavy_rain_day','is_high_wind_sand_day'],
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

# Site-level aggregates
site_agg = df.groupby(['site_name','region']).agg(
    mean_wind=('wind_speed_ms','mean'), max_wind=('wind_speed_max_ms','mean'),
    mean_temp=('temp_mean_C','mean'), max_temp=('temp_max_C','mean'),
    sand_days=('is_high_wind_sand_day','sum'),
    heavy_rain_days=('is_heavy_rain_day','sum'),
    heatwave_days=('is_heatwave_day','sum')).reset_index()
print(f'Site agg: {len(site_agg)}')

# Regional monthly aggregates
monthly = df.groupby(['region','month']).agg(
    mean_wind=('wind_speed_ms','mean'), max_wind=('wind_speed_max_ms','mean'),
    mean_temp=('temp_mean_C','mean'), sand=('is_high_wind_sand_day','sum')).reset_index()
del df; gc.collect()
print('Aggregates done')

# Site counts
for r in R:
    n = len(site_agg[site_agg['region']==r])
    print(f'  {RL[r]}: {n}')

# ════ PLOTS ════

def save_plots(base_name):
    for e in ['.svg','.pdf','.png']:
        plt.savefig(os.path.join(OUT, base_name + e), dpi=300)
    plt.close(plt.gcf())

# 1. wind_dist
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.2,3.0))
for ax,col,tl,yl in [(a1,'mean_wind','a Mean wind by region','Mean wind (m/s)'),
                       (a2,'max_wind','b Max wind by region','Max wind (m/s)')]:
    d = [site_agg[site_agg['region']==r][col].values for r in R]
    bp=ax.boxplot(d,positions=pos,widths=0.6,patch_artist=True,showmeans=True,meanline=True,
                  medianprops={'color':'black','lw':1.0},meanprops={'color':'red','lw':0.8,'linestyle':'--'})
    for j,p in enumerate(bp['boxes']):p.set_facecolor(RC[R[j]]);p.set_alpha(0.5)
    ax.set_xticks(pos);ax.set_xticklabels([RL[r] for r in R],rotation=30,ha='right',fontsize=6)
    ax.set_ylabel(yl);ax.set_title(tl);ax.grid(axis='y',alpha=0.3,lw=0.5)
fig.tight_layout();save_plots('fig_clim_wind_dist');print('1 done')

# 2. sand_monthly
fig,ax=plt.subplots(figsize=(5.0,3.2));bottom=np.zeros(12)
for r in R:
    v=monthly[monthly['region']==r].set_index('month')['sand'].reindex(range(1,13),fill_value=0).values
    ax.bar(months,v,bottom=bottom,label=RL[r],color=RC[r],alpha=0.7,width=0.8);bottom+=v
ax.set_xlabel('Month');ax.set_ylabel('Sand/high wind days');ax.set_title('a Monthly sand/high wind (new data)')
ax.set_xticks(months);ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
ax.legend(loc='upper right',fontsize=5.5,ncol=2);ax.grid(axis='y',alpha=0.3,lw=0.5)
fig.tight_layout();save_plots('fig_clim_sand_monthly');print('2 done')

# 3. extreme_events
fig,(a1,a2)=plt.subplots(1,2,figsize=(5.8,3.0));x=np.arange(7)
ev=site_agg.groupby('region')[['sand_days','heavy_rain_days','heatwave_days']].sum()
a1.bar(x-0.2,ev.loc[R,'sand_days']/1000,0.35,color='#D73027',alpha=0.7,label='Sand/high wind')
a1.bar(x+0.2,ev.loc[R,'heavy_rain_days']/1000,0.35,color='#4575B4',alpha=0.7,label='Heavy rain')
a1.set_xticks(x);a1.set_xticklabels([RL[r] for r in R],rotation=30,ha='right',fontsize=6)
a1.set_ylabel('Event days (x1000)');a1.set_title('a Extreme events (sand+rain)');a1.legend(fontsize=6);a1.grid(axis='y',alpha=0.3,lw=0.5)
a2.bar(x,ev.loc[R,'heatwave_days']/1000,color='#FC4E2A',alpha=0.7,width=0.6)
a2.set_xticks(x);a2.set_xticklabels([RL[r] for r in R],rotation=30,ha='right',fontsize=6)
a2.set_ylabel('Heatwave days (x1000)');a2.set_title('b Heatwave events');a2.grid(axis='y',alpha=0.3,lw=0.5)
fig.tight_layout();save_plots('fig_clim_extreme_events');print('3 done')

# 4. wind_categories
def wcat(w): return 'Low (<2)' if w<2 else ('Moderate (2-4)' if w<4 else ('Good (4-6)' if w<6 else 'Strong (>6)'))
ccol={'Low (<2)':'#FDDBC7','Moderate (2-4)':'#FDAE61','Good (4-6)':'#1A9850','Strong (>6)':'#000000'}
cl=['Low (<2)','Moderate (2-4)','Good (4-6)','Strong (>6)']
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.2,3.0))
for ax,col,tl in [(a1,'mean_wind','a Mean wind categories'),(a2,'max_wind','b Max wind categories')]:
    for r in R:
        sub=site_agg[site_agg['region']==r];l=0
        p=[len(sub[sub[col].apply(wcat)==c])/len(sub)*100 for c in cl]
        for ci,c in enumerate(cl):
            ax.barh(r,p[ci],left=l,color=ccol[c],ec='white',height=0.6,label=c if r=='东北' and ci==0 else '')
            l+=p[ci]
    ax.set_yticks(range(7));ax.set_yticklabels([RL[r] for r in R],fontsize=7)
    ax.set_xlabel('Share of sites (%)');ax.set_title(tl);ax.legend(loc='lower right',fontsize=5.5)
    ax.set_xlim(0,100);ax.grid(axis='x',alpha=0.3,lw=0.5)
fig.tight_layout();save_plots('fig_clim_wind_categories');print('4 done')

# 5. wind_vs_temp
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.2,3.0))
for ax,col,tl in [(a1,'mean_wind','a Mean wind vs temp'),(a2,'max_wind','b Max wind vs temp')]:
    for r in R:
        sub=site_agg[site_agg['region']==r]
        ax.scatter(sub['mean_temp'],sub[col],c=RC[r],s=1.2,alpha=0.25,label=RL[r])
    ax.set_xlabel('Mean temp (C)');ax.set_ylabel('Wind speed (m/s)');ax.set_title(tl)
    ax.legend(loc='upper left',fontsize=5.5,markerscale=4);ax.grid(alpha=0.3,lw=0.5)
fig.tight_layout();save_plots('fig_clim_wind_vs_temp');print('5 done')

# 6. monthly_temp
fig,ax=plt.subplots(figsize=(4.5,3.2))
for r in R:
    sub=monthly[monthly['region']==r];ax.plot(sub['month'],sub['mean_temp'],'o-',color=RC[r],lw=1.2,ms=2.5,label=RL[r])
ax.set_xlabel('Month');ax.set_ylabel('Mean temp (C)');ax.set_title('a Monthly temperature (new data)')
ax.set_xticks(range(1,13));ax.legend(loc='upper right',fontsize=5.5,ncol=2);ax.grid(axis='y',alpha=0.3,lw=0.5)
ax.axvspan(2.5,4.5,alpha=0.08,color='#D73027');ax.text(3.5,ax.get_ylim()[0]+1,'Spring sand\nseason',fontsize=6,color='#D73027',ha='center')
fig.tight_layout();save_plots('fig_clim_monthly_temp');print('6 done')

# ═══ STILLING ═══
site_agg['wpd_mean']=0.5*rho*site_agg['mean_wind']**3;site_agg['wpd_max']=0.5*rho*site_agg['max_wind']**3

# 7. WPD dist
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.2,3.0))
for ax,col,tl in [(a1,'wpd_mean','a WPD from mean wind'),(a2,'wpd_max','b WPD from max wind')]:
    d=[site_agg[site_agg['region']==r][col].values/1000 for r in R]
    bp=ax.boxplot(d,positions=pos,widths=0.6,patch_artist=True,showmeans=True,meanline=True,
                  medianprops={'color':'black','lw':1.0},meanprops={'color':'red','lw':0.8,'linestyle':'--'})
    for j,p in enumerate(bp['boxes']):p.set_facecolor(RC[R[j]]);p.set_alpha(0.5)
    ax.set_xticks(pos);ax.set_xticklabels([RL[r] for r in R],rotation=30,ha='right',fontsize=6)
    ax.set_ylabel('WPD (kW/m2$)');ax.set_title(tl);ax.grid(axis='y',alpha=0.3,lw=0.5)
fig.tight_layout();save_plots('fig_still_wpd_dist');print('7 done')

# 8. cubic
vv=np.linspace(0,8,200);wv=0.5*rho*vv**3/1000
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.2,3.0))
for ax,col,tl in [(a1,'mean_wind','a Mean wind points'),(a2,'max_wind','b Max wind points')]:
    ax.plot(vv,wv,'k-',lw=1.5,label='WPD='+chr(0x00BD)+chr(0x03C1)+'v'+chr(0x00B3))
    for r in R:
        mv=site_agg[site_agg['region']==r][col].mean();mw=0.5*rho*mv**3/1000
        ax.scatter([mv],[mw],c=RC[r],s=20,zorder=5,ec='white',lw=0.5)
        ax.annotate(RL[r],(mv,mw),textcoords='offset points',xytext=(4,2),fontsize=5,color=RC[r])
    ax.set_xlabel('Wind speed (m/s)');ax.set_ylabel('WPD (kW/m2$)');ax.set_title(tl)
    ax.legend(loc='upper left',fontsize=5.5);ax.set_xlim(0,7.5);ax.grid(alpha=0.3,lw=0.5)
fig.tight_layout();save_plots('fig_still_cubic_curve');print('8 done')

# 9. vulnerability
fig,ax=plt.subplots(figsize=(5.0,3.2));x=np.arange(7)
for i,(th,c,lb) in enumerate(zip([3.0,4.0,5.0],['#D73027','#FC8D59','#FEE08B'],['<3 m/s','<4 m/s','<5 m/s'])):
    p=[site_agg[site_agg['region']==r]['mean_wind'].lt(th).mean()*100 for r in R]
    ax.bar(x+(i-1)*0.3,p,0.3,color=c,alpha=0.8,label=lb,ec='white',lw=0.3)
ax.set_xticks(x);ax.set_xticklabels([RL[r] for r in R],rotation=30,ha='right',fontsize=6.5)
ax.set_ylabel('Sites below threshold (%)');ax.set_title('a Vulnerability to stilling (new data)')
ax.legend(loc='upper left',fontsize=5.5);ax.grid(axis='y',alpha=0.3,lw=0.5);ax.set_ylim(0,105)
fig.tight_layout();save_plots('fig_still_vulnerability');print('9 done')

# 10. monthly pattern
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.2,3.0))
for ax,col,tl in [(a1,'mean_wind','a Mean wind speed'),(a2,'max_wind','b Max wind speed')]:
    for r in R:
        sub=monthly[monthly['region']==r].set_index('month').reindex(range(1,13))
        ax.plot(months,sub[col].values,'o-',color=RC[r],lw=1.2,ms=3,label=RL[r])
    ax.set_xlabel('Month');ax.set_ylabel('Wind speed (m/s)');ax.set_title(tl)
    ax.set_xticks(months);ax.legend(loc='upper left',fontsize=5,ncol=2);ax.grid(alpha=0.3,lw=0.5)
    ax.axvspan(11.5,13.5,alpha=0.06,color='#1F78B4')
fig.tight_layout();save_plots('fig_still_monthly_pattern');print('10 done')

# 11. WPD loss
fig,ax=plt.subplots(figsize=(5.0,3.2));x=np.arange(7)
for j,rate in enumerate([0.12,0.24,0.36]):
    losses=[]
    for r in R:
        sub=site_agg[site_agg['region']==r];b=sub['wpd_mean'].mean()
        d=0.5*rho*np.maximum(sub['mean_wind']-rate,0)**3;losses.append((b-d.mean())/b*100)
    ax.bar(x+(j-1)*0.25,losses,0.25,alpha=0.7,color=['#FDDBC7','#FDAE61','#D73027'][j],
           label=f'{rate} m/s ({rate/0.12:.0f}dec)',ec='white',lw=0.3)
ax.set_xticks(x);ax.set_xticklabels([RL[r] for r in R],rotation=30,ha='right',fontsize=6.5)
ax.set_ylabel('WPD loss (%)');ax.set_title('a Cumulative stilling impact (new data)')
ax.legend(loc='upper left',fontsize=5.5);ax.grid(axis='y',alpha=0.3,lw=0.5)
fig.tight_layout();save_plots('fig_still_wpd_loss');print('11 done')

# ═══ EXCEL ═══
from openpyxl import Workbook
out_path=os.path.join(OUT,'Wind_Climate_Renewed_Data.xlsx')
with pd.ExcelWriter(out_path,engine='openpyxl') as wr:
    so=site_agg[['site_name','region','mean_wind','max_wind','mean_temp','max_temp','sand_days','heavy_rain_days','heatwave_days','wpd_mean','wpd_max']]
    so.columns=['Site','Region','Mean wind','Max wind','Mean temp','Max temp','Sand','Heavy rain','Heatwave','WPD mean','WPD max']
    so.to_excel(wr,sheet_name='Site aggregates',index=False)
    rs=site_agg.groupby('region').agg(N=('mean_wind','count'),MeanWind=('mean_wind','mean'),
        MaxWind=('max_wind','mean'),MeanTemp=('mean_temp','mean'),Sand=('sand_days','sum'),
        Rain=('heavy_rain_days','sum'),Heat=('heatwave_days','sum'))
    rs.index=[RL[i] for i in rs.index];rs.to_excel(wr,sheet_name='Regional summaries')
    mo=monthly.copy();mo['Region']=mo['region'].map(RL)
    mo.to_excel(wr,sheet_name='Monthly',index=False)
    vd=[]
    for r in R:
        s=site_agg[site_agg['region']==r];vd.append({'Region':RL[r],'<3m/s(%)':round(s['mean_wind'].lt(3).mean()*100,2),
            '<4m/s(%)':round(s['mean_wind'].lt(4).mean()*100,2),'<5m/s(%)':round(s['mean_wind'].lt(5).mean()*100,2),'N':len(s)})
    pd.DataFrame(vd).to_excel(wr,sheet_name='Vulnerability',index=False)
    lr=[]
    for r in R:
        s=site_agg[site_agg['region']==r];b=s['wpd_mean'].mean();row={'Region':RL[r]}
        for rate in [0.12,0.24,0.36]:row[f'Loss_{rate}m/s(%)']=round((b-0.5*rho*np.maximum(s['mean_wind']-rate,0)**3).mean()/b*100,2)
        lr.append(row)
    pd.DataFrame(lr).to_excel(wr,sheet_name='WPD loss',index=False)
print('Excel done!')
print(f'All done! Files in: {OUT}')
