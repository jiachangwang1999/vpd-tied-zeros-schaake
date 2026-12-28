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
 out=np.empty((2,3,len(ok)))
 for j,name in enumerate(['RND','NBR','VPD']):
  r=ref[3*t+j];mask=m[3+j];ii=np.zeros(N,'u8')
  lib.iso(N,*ptr(nb,mask,ii))
  iso=np.bincount(cells,weights=np.bitwise_count(ii),minlength=B+1)
  assert r['date']==ia.date_of(t) and r['method']==name and int(r['iso'])==iso.sum()
  for l in range(0,len(a),4096):
   sl=slice(l,l+4096)
   u=x[3+j,a[sl]]-x[3+j,b[sl]]
   np.abs(u,out=u);np.sqrt(u,out=u)
   losses[sl]=(u.mean(1)-target[sl])**2
  sums=np.bincount(cells[a],weights=losses,minlength=B+1)+np.bincount(cells[b],weights=losses,minlength=B+1)
  assert abs(sums.sum()/(2*len(a))-vsref[r['date'],name])<1e-10
  out[0,j]=iso[ok]/50
  out[1,j]=sums[ok]/pairs[ok]
 return t,out
if __name__=='__main__':
 dest.mkdir(exist_ok=True)
 start=time.time()
 ts=sorted(range(731),key=lambda t:G.mon[t])
 output=np.full((731,3,3,len(ok)),np.nan)
 with np.load(work/'block_scores.npz') as z:
  for j,key in enumerate(['rnd20','trc20','vpd20']):
   output[:,2,j]=z[key]
   assert np.allclose(output[:,2,j].mean(1),[float(r['block']) for r in ref[j::3]],atol=1e-10,rtol=0)
 with ProcessPoolExecutor(7) as pool:
  for i,(t,values) in enumerate(pool.map(scan,ts),1):
   output[t,:2]=values
   if i%100==0 or i in (1,731):print(i,time.time()-start,flush=True)
 assert np.isfinite(output).all()
 lat=(ok//nx*20+ia.I0+9.5)*.05-90
 lon=(ok%nx*20+ia.J0+9.5)*.05-180
 np.savez(dest/'blocks.npz',scores=output,lat=lat,lon=lon,land=cnt[ok],pairweight=pairs[ok]/2,coast=ia.LANDM,origin=[ia.J0*.05-180,ia.I0*.05-90])
