"""Local VS, one equally weighted pair per adjacent land-land edge.
Use the compiled shuffle library (production/shuf.c) with one block per cell to retain member identity.
"""
import os,sys,csv,ctypes as ct,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
import config,isolated_cells as ia
import template_sampling as TS
G=ia.GX
N=ia.N
work=Path(config.WORK_DIR)
dest=work/'local_vs'
ref=list(csv.DictReader((work/'daily.csv').open()))
lib=ct.CDLL(str(config.SHUF_DLL))
lib.shuf.restype=lib.iso.restype=None
def ptr(*xs):
 assert all(x.flags.c_contiguous for x in xs)
 return [x.ctypes.data_as(ct.c_void_p) for x in xs]
idx=np.full(ia.H*ia.W,-1,'i4')
bid=np.arange(N,dtype='i4')
idx[ia.LID]=bid
g=np.pad(idx.reshape(ia.H,ia.W),1,constant_values=-1)
nb=np.stack([g[i:i+ia.H,j:j+ia.W].ravel()[ia.LID] for i in range(3) for j in range(3) if (i,j)!=(1,1)],1)
a,d=np.where(nb>bid[:,None])
b=nb[a,d]
assert len(a)*2==(nb>=0).sum()
def score(x,m,o,t):
 assert np.isfinite(o).all() and o.min()>=0
 q=np.bitwise_count(m[a]^m[b])/50.
 occ=np.mean((q-((o[a]>0)!=(o[b]>0)))**2)
 total=0.
 for l in range(0,len(a),8192):
  i,j=a[l:l+8192],b[l:l+8192]
  u=x[i]-x[j]
  np.abs(u,out=u);np.sqrt(u,out=u)
  total+=np.sum((u.mean(1)-np.sqrt(abs(o[i]-o[j])))**2)
 if t==0:
  assert np.array_equal((x>0).sum(1),np.bitwise_count(m))
  assert np.allclose(q[::197],((x[a[::197]]>0)!=(x[b[::197]]>0)).mean(1))
 return total/len(a),occ
def day(t):
 k,o,_,y=ia.calibrated_day(t)
 Y=np.zeros((4,50,N),'f4');Y[3]=y
 del y
 # 2026-12-21 canonical seasonal +/-7-day template dates.
 T,v=TS.templates(t);T=np.ascontiguousarray(T,np.float32);v=np.ascontiguousarray(v,np.float32)
 rnd=np.random.default_rng(12345+t).random(T.shape)
 x=np.zeros((6,N,50));m=np.zeros((7,N),'u8');sc=np.zeros((4,N))
 lib.shuf(N,N,*ptr(nb,bid,T,v,rnd,Y,x,m,o,sc))
 if t==0:
  for z in x[3:]: assert np.array_equal(np.sort(z,1),np.sort(Y[3].T,1))
 del Y,T,v,rnd
 rows=[]
 for j,name in enumerate(['RND','NBR','VPD']):
  r=ref[3*t+j];mask=m[3+j];ii=np.zeros(N,'u8')
  lib.iso(N,*ptr(nb,mask,ii))
  assert r['date']==ia.date_of(t) and r['method']==name and int(r['iso'])==np.bitwise_count(ii).sum() and int(r['wet'])==np.bitwise_count(mask).sum(),(t,name)
  rows.append([r['date'],name,len(a),*score(x[3+j],mask,o,t)])
 return rows
if __name__=='__main__':
 dest.mkdir(exist_ok=True)
 start=time.time()
 ts=sorted(range(731),key=lambda t:G.mon[t])
 with (dest/'daily.csv').open('w',newline='') as f,ProcessPoolExecutor(7) as pool:
  w=csv.writer(f);w.writerow(['date','method','pairs','amount','occurrence'])
  for i,rows in enumerate(pool.map(day,ts),1):
   w.writerows(rows);f.flush()
   if i%50==0 or i in (1,731):print(i,time.time()-start,rows[0],flush=True)
