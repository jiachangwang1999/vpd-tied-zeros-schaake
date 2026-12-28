"""GPT 2026-12-22. Figure 7. Positive reductions vs Random in both panels."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

root = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(root))
import config
work=Path(config.WORK_DIR)
out = Path(config.FIG_DIR)/'paper'
out.mkdir(parents=True, exist_ok=True)
with (work / "fair_crps_scales/summary.csv").open(encoding="utf-8-sig") as f:
    scores = {(float(r["scale_deg"]),r["method"]):float(r["mean_fair_crps_mm"])
              for r in csv.DictReader(f)}
x = sorted({s for s,m in scores})
methods = ["RND","NBR","VPD"]
scale = np.array([[scores[s,m] for s in x] for m in methods])

# GPT 2026-12-23. Table 2 and panel b use 1 degree. Figure 6 stays at 0.5 degree.
with np.load(work/'block_scores.npz') as z:
    obs=z['obs20'].ravel()
    crps=np.stack([z[k+'20'].ravel() for k in ('rnd','trc','vpd')])
assert obs.size==731*635 and np.all(obs>=0)
np.testing.assert_allclose(crps.mean(1),scale[:,x.index(1)],atol=1e-10,rtol=0)
bins = np.digitize(obs,[1e-9,.5,1,2,5,10,20])
share = np.bincount(bins)*100/obs.size
rain = np.stack([crps[:,bins==i].mean(axis=1) for i in range(8)],axis=1)
np.testing.assert_allclose(rain@share/100,crps.mean(axis=1))
labels = ["0","0–0.5","0.5–1","1–2","2–5","5–10","10–20","≥20"]

with (out/'rainfall_1deg.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    w=csv.writer(fp)
    w.writerow(['rain_mm','block_days','share_pct',*methods,'NBR_reduction_pct','VPD_reduction_pct','VPD_gain_contribution_pct'])
    gain=np.bincount(bins)*(rain[0]-rain[2])
    for i,l in enumerate(labels):
        w.writerow([l,np.bincount(bins)[i],share[i],*rain[:,i],*(100*(1-rain[1:,i]/rain[0,i])),100*gain[i]/gain.sum()])
print(crps.mean(1),100*gain/gain.sum())
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42,
    "axes.linewidth":.5,"axes.edgecolor":"#444444","text.color":"#182c3d",
    "axes.labelcolor":"#182c3d","axes.labelsize":9,"axes.titlesize":10})
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.32),dpi=155)
fig.subplots_adjust(left=.071,right=.988,wspace=.26,bottom=.335,top=.89)
for ax,xx,values,title in [(a,x,scale,"(a) Spatial aggregation scale"),
                            (b,np.arange(8),rain,"(b) Observed rainfall categories at the 1° scale")]:
    y=100*(1-values[1:]/values[0])
    ax.axhline(0,color="#99a6b1",lw=.65,ls=(0,(3,2)))
    ax.plot(xx,y[0],color="#b75b1b",ls=(0,(4,2)),lw=1.1,marker="s",ms=3.5,
            mfc="white",mew=.9,label="Neighboring rainfall")
    ax.plot(xx,y[1],color="#155c98",lw=1.4,marker="o",ms=3.5,label="VPD")
    ax.set_title(title,loc="left",pad=7,x=-.15)
    ax.set_ylabel("Reduction in fair CRPS (%)")
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(length=2.4,width=.5,pad=3)
a.set_xscale("log")
a.set_xlim(.042,3.55)
a.set_xticks([.05,.1,.25,.5,1,2,3],["0.05","0.1","0.25","0.5","1","2","3"])
a.xaxis.set_minor_locator(NullLocator())
a.set_ylim(-.5,6.5)
a.set_xlabel("Block side length (°)")
b.set_ylim(-3, max(35,np.ceil(100*(1-rain[2]/rain[0]).max()/5)*5+1))
b.set_yticks(range(0,36,5))
b.set_xlim(-.5,7.5)
b.set_xticks(range(8),labels,fontsize=8)
for i,s in enumerate(share):
    b.text(i,-.137,f"{s:.1f}%",transform=b.get_xaxis_transform(),ha="center",
           va="top",fontsize=7.1,color="#536575")
b.set_xlabel("Observed block rainfall (mm)")
for ax in (a,b):
    ax.xaxis.set_label_coords(.5,-.255)
fig.legend(*a.get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,
           bbox_to_anchor=(.5,.012),handlelength=2.6,fontsize=9)
for ext,dpi in [(".pdf",600),(".png",600),("_preview.png",155)]:
    fig.savefig(out/("fig_7"+ext),dpi=dpi,facecolor="white")
