"""Extract the four selected members for Figure 5 and Figures S1-S3."""
import sys,csv,json
from pathlib import Path
from datetime import date
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from figure3_compare import count_isolated
root=Path(__file__).resolve().parents[1]
import config
out=Path(config.FIG_DIR)/'section42'
out.mkdir(exist_ok=True,parents=True)
work=Path(config.WORK_DIR)
names=['Random','Neighboring rainfall','VPD']
codes=['RND','NBR','VPD']
cases=json.loads((root/'figures/picks/pick_big_final.json').read_text())
def extract():
 import config,isolated_cells as ia
 import template_sampling as TS
 from scipy.ndimage import convolve
 G=ia.GX
 means=G.obs.mean(axis=1,dtype=float)

 fields=[]
 for p in cases:
  t,m=p['t'],p['mem']
  k,o,_,y=ia.calibrated_day(t)
  ys=np.sort(y.astype('f4'),axis=0);del y
  T0,V0=TS.templates(t)
  T=T0.astype(float);V=V0
  noise=np.random.default_rng(12345+t).random(T.shape)
  s=np.empty_like(T)
  for j in range(50):
   a=np.zeros(ia.H*ia.W);a[ia.LID]=T[j]
   s[j]=convolve(a.reshape(ia.H,ia.W),np.ones((3,3)),mode='constant').ravel()[ia.LID]
  grids=[]
  for key in (noise,s,-V.astype(float)):
   order=np.lexsort((np.where(T==0,key,0)+noise*1e-9,T),axis=0)
   rank=(order==m).argmax(0)
   grids.append(ia.to_grid(ys[rank,np.arange(ia.N)]))
  fields.append(grids)
  p.update(date=ia.date_of(t),mm=means[t],rank=int((means<=means[t]).sum()))
  print(p,[int(count_isolated(g).sum()) for g in grids],flush=True)
 np.savez_compressed(out/'figure5_fields.npz',rain=np.array(fields),metadata=json.dumps(cases))

if __name__=='__main__':
 extract()
 rows=[]
 with np.load(out/'figure5_fields.npz') as z:
  for p,grids in zip(cases,z['rain'],strict=True):
   r,c=p['R0'],p['C0']
   for name,g in zip(names,grids,strict=True):
    iso=count_isolated(g)
    rows.append([p['date'],p['q'],p['rank'],p['mm'],p['mem'],r,c,200,name,
                 int(iso.sum()),int(iso[r:r+200,c:c+200].sum())])
 with (out/'figure5_cases.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f)
  w.writerow('date nominal_percentile rank_of_731 observed_mean_mm member_index row col size method isolated_national isolated_regional'.split())
  w.writerows(rows)
