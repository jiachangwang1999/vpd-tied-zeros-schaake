"""GPT 2026-12-18. Summarize daily scores and plot monthly skill relative to Random."""
from pathlib import Path
import csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config
p=Path(config.WORK_DIR)/'local_vs'
methods=['RND','NBR','VPD']
labels=['Random','Neighboring rainfall','VPD']
dates=np.arange('2024-01-01','2026-01-01',dtype='datetime64[D]').astype(str)
rows=list(csv.DictReader((p/'daily.csv').open()))
values={(r['date'],r['method']):[float(r['amount']),float(r['occurrence'])] for r in rows}
assert len(rows)==len(values)==2193 and {int(r['pairs']) for r in rows}=={1110013}
x=np.array([[values[d,m] for m in methods] for d in dates])
assert np.isfinite(x).all() and (x>=0).all()
months=sorted(set(d[:7] for d in dates))
with (p/'summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['period','score','method','days','mean_vs','reduction_vs_random_pct','days_below_random','reduction_vs_nbr_pct','days_below_nbr'])
 for period in ['','2024','2025']+months:
  y=x[np.char.startswith(dates,period)]
  for j,metric in enumerate(['amount','occurrence']):
   z=y[:,:,j];avg=z.mean(0)
   for i,m in enumerate(methods):
    row=[period or 'All',metric,m,len(z),avg[i],100*(1-avg[i]/avg[0]),int((z[:,i]<z[:,0]).sum()),100*(1-avg[i]/avg[1]),int((z[:,i]<z[:,1]).sum())]
    w.writerow(row)
    if not period:print(*row)
a=np.stack([x[np.char.startswith(dates,m)].mean(0) for m in months])
print('Months VPD below NBR:',(a[:,2]<a[:,1]).sum(0))
plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42})
fig,axes=plt.subplots(2,1,figsize=(8,4.6),sharex=True,layout='constrained')
for j,ax in enumerate(axes):
 ax.axhline(0,color='.4',lw=.8)
 for i,c,mk in [(1,'#ba6525','s'),(2,'#18649b','o')]:
  ax.plot(range(24),100*(1-a[:,i,j]/a[:,0,j]),color=c,marker=mk,ms=4,lw=1.4,label=labels[i])
 ax.set_title(['(a) Rainfall amount','(b) Rainfall occurrence'][j],loc='left',fontsize=11)
 ax.spines[['top','right']].set_visible(False)
 ax.axvline(11.5,ls='--',lw=.7,color='.65')
 ax.set_xlim(-.4,23.4)
axes[0].legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,1),borderaxespad=0)
axes[1].set_xticks(range(0,24,2),[('Jan\n'+m[:4]) if m.endswith('01') else ['Jan','Mar','May','Jul','Sep','Nov'][(int(m[-2:])-1)//2] for m in months[::2]])
fig.supylabel('VS reduction relative to Random (%)',fontsize=11)
for ext in ['png','pdf']:fig.savefig(p/('monthly.'+ext),dpi=220)
