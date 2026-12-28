"""GPT 2026-12-19. Spatial diagnostics. Split cross-boundary pair losses equally between endpoints."""
from local_vs import *
dest=work/'spatial42'
ny,nx=ia.H//20,ia.W//20
B=ny*nx
rr,cc=np.divmod(ia.LID,ia.W)
cells=np.where((rr//20<ny)&(cc//20<nx),rr//20*nx+cc//20,B)
cnt=np.bincount(cells,minlength=B+1)
ok=np.flatnonzero(cnt[:B]>=360)
assert len(ok)==635
pairs=np.bincount(cells[a],minlength=B+1)+np.bincount(cells[b],minlength=B+1)
vsref={(r['date'],r['method']):float(r['amount']) for r in csv.DictReader((work/'local_vs/daily.csv').open())}
def scan(t):
 k,o,_,y=ia.calibrated_day(t)
 Y=np.zeros((4,50,N),'f4');Y[3]=y
 del y
 # 2026-12-21 canonical seasonal +/-7-day template dates.
 T,v=TS.templates(t);T=np.ascontiguousarray(T,np.float32);v=np.ascontiguousarray(v,np.float32)
 rnd=np.random.default_rng(12345+t).random(T.shape)
 x=np.zeros((6,N,50));m=np.zeros((7,N),'u8');sc=np.zeros((4,N))
 lib.shuf(N,N,*ptr(nb,bid,T,v,rnd,Y,x,m,o,sc))
 del Y,T,v,rnd
 losses=np.empty(len(a));target=np.sqrt(abs(o[a]-o[b]))
 out=np.empty((2,3,N))
 for j,name in enumerate(['RND','NBR','VPD']):
  r=ref[3*t+j];mask=m[3+j];ii=np.zeros(N,'u8')
  lib.iso(N,*ptr(nb,mask,ii))
  iso=np.bitwise_count(ii)
  assert r['date']==ia.date_of(t) and r['method']==name and int(r['iso'])==iso.sum()
  for l in range(0,len(a),4096):
   sl=slice(l,l+4096)
   u=x[3+j,a[sl]]-x[3+j,b[sl]]
   np.abs(u,out=u);np.sqrt(u,out=u)
   losses[sl]=(u.mean(1)-target[sl])**2
  sums=np.bincount(a,weights=losses,minlength=N)+np.bincount(b,weights=losses,minlength=N)
  assert abs(sums.sum()/(2*len(a))-vsref[r['date'],name])<1e-10
  out[0,j]=iso
  out[1,j]=sums
 return t,out

# GPT: retain spatial sums at native resolution for arbitrary aggregation. No reordering within pairs.
def batch(days):
 total=np.zeros((2,3,N))
 for t in days:total+=scan(t)[1]
 return len(days),total
if __name__=='__main__':
 start=time.time()
 ts=sorted(range(731),key=lambda t:G.mon[t])
 total=np.zeros((2,3,N));done=0
 with ProcessPoolExecutor(7) as pool:
  for n,z in pool.map(batch,[ts[i:i+8] for i in range(0,731,8)]):
   total+=z;done+=n
   if done%80==0 or done in [8,731]:print(done,time.time()-start,flush=True)
 deg=(nb>=0).sum(1)
 prev=np.load(dest/'blocks.npz')['scores'].mean(0)
 assert done==731
 for j in range(3):
  for k,div in enumerate([36550,731*pairs[ok]]):
   vals=np.bincount(cells,weights=total[k,j],minlength=B+1)[ok]/div
   np.testing.assert_allclose(vals,prev[k,j],rtol=1e-10,atol=1e-12)
 np.savez(dest/'native.npz',sums=total,degree=deg,lid=ia.LID)
 print('verified 635 blocks; no neighbors:',(deg==0).sum())
