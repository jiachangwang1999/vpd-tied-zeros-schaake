"""Count isolated wet cells paired with dry templates by excess-zero count."""
import os,sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
code=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(code))
import config
out=Path(config.WORK_DIR)/"delta_space"
out.mkdir(parents=True,exist_ok=True)
import config,isolated_cells as ia,template_sampling as ts
ref=json.loads((out.parent/'over_zeroed_contingency.json').read_text())['per_day']
sys.path.insert(0,str(code/'production'))
from common import lib,nb,ptr
N=ia.N
cache=out/'daily_window7'
cache.mkdir(exist_ok=True)
def replay(t):
 path=cache/f'{t:03}.npz'
 if not path.exists():
  y=ia.calibrated_day(t)[3].astype('f4')
  W=(y>0).sum(0,dtype='uint8')
  rain=y.mean(0,dtype='f8').astype('f4')
  Y=np.zeros((4,50,N),'f4');Y[3]=y;del y
  T,V=map(lambda a:np.ascontiguousarray(a,'f4'),ts.templates(t))
  D=np.maximum(W.astype('i2')-(T>0).sum(0,dtype='i2'),0).astype('u1')
  masks=np.zeros((7,N),'u8');alone=np.zeros(N,'u8')
  lib.shuf(N,1,*ptr(nb,np.full(N,-1,'i4'),T,V,np.random.default_rng(12345+t).random(T.shape),Y,np.zeros((6,1,50)),masks,np.zeros(N),np.zeros((4,N))))
  lib.iso(N,*ptr(nb,masks[3],alone))
  I=np.bitwise_count(alone);A=np.bitwise_count(alone&masks[6])
  assert np.array_equal(D,np.bitwise_count(masks[3]&masks[6]))
  assert np.array_equal(W,np.bitwise_count(masks[3]))
  row=ref[t]['rnd']
  assert [W.sum(),D.sum(),I.sum(),A.sum()]==[row[k] for k in ('nwet0','nov0','niso0','niso0_ov')],t
  np.savez(path,W=W,D=D,I=I,A=A,rain=rain)
 return t
if __name__=='__main__':
 start=time.time()
 with ProcessPoolExecutor(6) as pool:
  for j,t in enumerate(pool.map(replay,sorted(range(731),key=lambda t:ia.GX.mon[t]))):
   if j%50==0:print(j+1,round(time.time()-start,1),flush=True)
 print('731 days done',flush=True)

 # Aggregate integer counts directly. No inversion of rounded percentages.
 counts=np.zeros(51,dtype=np.int64)
 for t in range(731):
  with np.load(cache/f'{t:03}.npz') as z:
   counts+=np.bincount(z['D'],weights=z['A'],minlength=51).astype(np.int64)
 assert counts[0]==0 and counts.sum()==sum(r['rnd']['niso0_ov'] for r in ref)
 np.savetxt(out/'shares.csv',np.c_[np.arange(51),counts],fmt='%d',delimiter=',',
            header='delta,isolated_dry_pair',comments='')
