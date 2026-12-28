# GPT 2026-12-22: Figure 6 spatial fair CRPS. Reproduce window7_v1 and keep 10x10 block scores.
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
import fair_crps_scales as f
import numpy as np,json,time
dst=f.outdir.parent/'spatial42_050'
days=dst/'days'
days.mkdir(parents=True,exist_ok=True)
ny,nx,cnt,ok=f.LAY[10]
B=int(ok.sum())
assert B==2674
np.testing.assert_array_equal(ok,np.load(f.outdir.parent/'spatial42/scale_values.npz')['valid_10'])
grid=np.full((f.H,f.W),-1,'i4')
grid[:ny*10,:nx*10]=np.where(ok,ok.cumsum().reshape(ok.shape)-1,-1).repeat(10,0).repeat(10,1)
ids=grid.ravel()[f.LID].copy()
assert np.array_equal(np.bincount(ids[ids>=0]),cnt[ok])
def compute(t):
    _,o,_,y=f.ia.calibrated_day(t)
    Y=np.zeros((4,50,f.N),'f4')
    Y[3]=y
    del y
    T,V=f.TS.templates(t)
    T=np.ascontiguousarray(T,'f4')
    V=np.ascontiguousarray(V,'f4')
    noise=f.TS.jitter(t,f.N)
    sums=np.zeros((6,B,50),'f8')
    masks=np.zeros((7,f.N),'u8')
    sc=np.zeros((4,f.N),'f8')
    f.lib.shuf(f.N,B,*f.ptr(f.nb,ids,T,V,noise,Y,sums,masks,o,sc))
    del Y,T,V,noise,masks,sc
    obs=np.zeros(f.H*f.W,'f4')
    obs[f.LID]=o
    ob=obs.reshape(f.H,f.W)[:ny*10,:nx*10].reshape(ny,10,nx,10).sum((1,3))[ok]/cnt[ok]
    return np.stack([f.BC.crps_fair_vec(np.ascontiguousarray((v/cnt[ok,None]).T),ob)[0] for v in sums[3:]])
def job(t):
    path=days/f'{t:03d}.npy'
    a=np.load(path) if path.exists() else compute(t)
    ref=json.loads((f.daysdir/f'{t:03d}.json').read_text())
    assert ref['t']==t and ref['settings_hash']==f.SETTINGS_HASH
    exp=[ref['arms'][m]['10'] for m in f.METHODS]
    assert a.shape==(3,B) and np.isfinite(a).all()
    np.testing.assert_allclose(a.mean(1),exp,atol=1e-10,rtol=0)
    if not path.exists():
        tmp=path.with_suffix('.tmp.npy')
        np.save(tmp,a)
        tmp.replace(path)
    return np.max(np.abs(a.mean(1)-exp))
if __name__=='__main__':
    start=time.time()
    with ProcessPoolExecutor(int(os.getenv('NPROC','6'))) as pool:
        errors=[]
        for i,e in enumerate(pool.map(job,range(731)),1):
            errors.append(e)
            if i==1 or i%25==0:print(i,round(time.time()-start,1),max(errors),flush=True)
    data=sum(np.load(days/f'{t:03d}.npy') for t in range(731))/731
    scores=np.full((3,ny,nx),np.nan)
    scores[:,ok]=data
    assert np.all(data[0]>0)
    np.savez(dst/'crps.npz',scores=scores,valid=ok,means=data.mean(1),max_error=max(errors))
    print('verified',data.mean(1),max(errors))
    for diff in [data[0]-data[1],data[0]-data[2],data[1]-data[2]]:
        print((diff>0).sum(),(diff==0).sum(),(diff<0).sum(),100*(diff>0).mean())
