"""Exercise the production kernel with synthetic inputs and a NumPy reference."""
from pathlib import Path
import sys
import ctypes as ct
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config
from vpd_methods import deficit,es

def test():
    np.testing.assert_allclose(deficit(24.,14.,10.,15.), es(22.5)-1.4)
    assert deficit(10.,10.,20.,20.)==0.
    lib=ct.CDLL(config.SHUF_DLL)
    lib.shuf.restype=lib.iso.restype=None
    n=9
    idx=np.pad(np.arange(n,dtype='i4').reshape(3,3),1,constant_values=-1)
    nb=np.stack([idx[r:r+3,c:c+3].ravel() for r in range(3) for c in range(3)
                 if (r,c)!=(1,1)],axis=1)
    rng=np.random.default_rng(12345)
    T=rng.integers(0,4,(50,n)).astype('f4')
    T[:35,4]=0
    V=rng.integers(0,12,(50,n)).astype('f4')/4
    U=rng.random((50,n))
    Y=np.zeros((4,50,n),'f4')
    Y[3]=rng.integers(0,40,(50,n))
    Y[3,:10]=0
    Y[3,:,0]=0
    out=np.zeros((6,n,50))
    masks=np.zeros((7,n),'u8')
    ans=np.zeros((4,n))
    obs=np.zeros(n)
    bid=np.arange(n,dtype='i4')
    def args(*xs):
        assert all(x.flags.c_contiguous for x in xs)
        return [x.ctypes.data_as(ct.c_void_p) for x in xs]
    lib.shuf(n,n,*args(nb,bid,T,V,U,Y,out,masks,obs,ans))
    S=np.stack([T[:,row[row>=0]].sum(1) for row in nb],axis=1)
    expected=np.sort(Y[3],axis=0)
    def bits(x):
        return ((x[None,:] >> np.arange(50,dtype='u8')[:,None])&1).astype(bool)
    for j,key in enumerate([np.zeros_like(T),S,-V],3):
        order=np.lexsort((U,np.where(T==0,key,0),T),axis=0)
        np.testing.assert_array_equal(np.take_along_axis(out[j].T,order,axis=0),expected)
        w=out[j].T>0
        np.testing.assert_array_equal(w,bits(masks[j]))
        np.testing.assert_array_equal((w&(T==0)).sum(0),
            np.maximum(0,(T==0).sum(0)-(expected==0).sum(0)))
        isolated=np.zeros(n,'u8')
        lib.iso(n,*args(nb,masks[j],isolated))
        dry=np.stack([~w[:,row[row>=0]].any(1) for row in nb],axis=1)
        np.testing.assert_array_equal(bits(isolated),w&dry)
    assert not np.array_equal(out[3],out[5])
    print('PASS: VPD, three rankings, margins, dry pairings and isolation')
if __name__=='__main__':
    test()
