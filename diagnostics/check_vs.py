"""GPT 2026-12-18. Independent NumPy check with explicit grid slices, no shuf.dll."""
import sys,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config,isolated_cells as ia
G=ia.GX
t=0
k,o,_,y=ia.calibrated_day(t)
import template_sampling as TS
T0,V0=TS.templates(t)
T=T0.astype(float);V=V0
rnd=np.random.default_rng(12345+t).random(T.shape)
ys=np.sort(y.astype('f4'),axis=0)
grid=np.full((ia.H,ia.W),-1,int);grid.flat[ia.LID]=np.arange(ia.N)
pairs=[]
for a,b in [(grid[1:],grid[:-1]),(grid[:,1:],grid[:,:-1]),(grid[1:,1:],grid[:-1,:-1]),(grid[1:,:-1],grid[:-1,1:])]:
 ok=(a>=0)&(b>=0)
 pairs.append((a[ok],b[ok]))
s=np.zeros_like(T)
for a,b in pairs:
 s[:,a]+=T[:,b];s[:,b]+=T[:,a]
ref=list(csv.DictReader((Path(config.WORK_DIR)/'local_vs/daily.csv').open()))
for r,key in zip(ref,[rnd,s,-V]) :
 order=np.lexsort((np.where(T==0,key,0)+rnd*1.e-9,T),axis=0)
 x=np.empty_like(T);np.put_along_axis(x,order,ys,axis=0)
 z=np.zeros(2);n=0
 for a,b in pairs:
  for i,j in zip(np.array_split(a,16),np.array_split(b,16)):
   u=x[:,i];v=x[:,j]
   z[0]+=np.sum((np.sqrt(np.abs(u-v)).mean(0)-np.sqrt(np.abs(o[i]-o[j])))**2)
   z[1]+=np.sum((((u>0)!=(v>0)).mean(0)-((o[i]>0)!=(o[j]>0)))**2)
   n+=len(i)
 print(r['method'],z/n,n,flush=True)
 assert n==int(r['pairs']) and np.allclose(z/n,[float(r['amount']),float(r['occurrence'])],rtol=1e-10,atol=1e-12)
