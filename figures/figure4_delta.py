"""GPT 2026-12-23. Random: distribution of isolated wet cells paired with dry templates over daily grid-cell Delta. Input from diagnostics/delta_counts.py."""
from pathlib import Path
import json,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config
p=Path(config.WORK_DIR)/'delta_space'
out=Path(config.FIG_DIR)/'paper'
out.mkdir(parents=True,exist_ok=True)
a=np.genfromtxt(p/'shares.csv',names=True,delimiter=',')
x=a['delta'].astype(int);n=a['isolated_dry_pair'].astype('i8')
ref=json.loads((p.parent/'over_zeroed_contingency.json').read_text())['per_day']
assert np.array_equal(x,np.arange(51)) and n.sum()==sum(r['rnd']['niso0_ov'] for r in ref)
assert n[0]==0
print(100*n.sum()/sum(r["rnd"]["niso0"] for r in ref))
x,n=x[1:],n[1:]
share=n*100./n.sum()
assert np.isclose(share.sum(),100)
print(n.sum(),share[:6],share[:5].sum(),share[:10].sum(),x[share.argmax()])
cum=100*np.cumsum(n)/n.sum()
assert cum[-1]==100 and np.all(np.diff(cum)>=0)
ink='#25282c'
plt.rcParams.update({'font.size':12,'pdf.fonttype':42,'axes.linewidth':.75,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'xtick.color':ink,'ytick.color':ink})
for mode in ('direct',):
 fig,ax=plt.subplots(figsize=(8.5,4.05),layout='constrained')
 b=ax.twinx()
 ax.bar(x,share,width=.79,color='#5689ae')
 ax.set(xlim=(.15,50.85),ylim=(0,21),xticks=np.r_[1,np.arange(5,51,5)],yticks=np.arange(0,21,4),xlabel=r'Number of excess zeros ($\Delta$)',ylabel='Share of isolated wet cells\npaired with dry templates (%)')
 ax.grid(axis='y',lw=.5,color='#e3e6e9');ax.set_axisbelow(True)
 ax.spines[['right','top']].set_visible(False)
 b.spines[['left','top','bottom']].set_visible(False)
 b.set(ylim=(0,105),yticks=np.arange(0,101,20),ylabel='Cumulative share (%)')
 b.plot(x,cum,lw=1.8,color=ink)
 for k in (5,10):
  v=cum[k-1]
  b.plot(k,v,'o',color=ink,mec='white',mew=1,ms=6.5)
  if mode=='vertical':
   b.vlines(k,0,v,color='#273641',linestyle=(0,(3,2.5)),lw=1,zorder=1)
   label=f'{v:.1f}%'
  else:
   label=r'$\Delta \leq '+str(k)+r'$: '+f'{v:.1f}%'
  b.annotate(label,(k,v),xytext=(9,-5),textcoords='offset points',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=.5))
 for ext in ['pdf','png']:fig.savefig(out/('fig_4.'+ext),dpi=320)
 fig.savefig(out/'fig_4_preview.png',dpi=105)
 plt.close(fig)
