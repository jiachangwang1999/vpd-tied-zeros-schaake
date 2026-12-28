"""GPT 2026-12-19. VPD vs Random; fixed 0.05-degree 8-neighbor diagnostics.
Aggregation from spatial_native.py. Land coverage >=90%, no resampling of rain.
"""
from pathlib import Path
import csv,sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
import config
work=Path(config.WORK_DIR)/'spatial42'
out=Path(config.FIG_DIR)/'section42'
z=np.load(work/'native.npz')
data=np.load(work/'blocks.npz')
land=data['coast'];h,w=land.shape
oy,ox=data['origin'][::-1]
xx=ox+np.arange(w)*.05
yy=oy+np.arange(h)*.05
rr,cc=np.divmod(z['lid'],w)
sums=z['sums']
deg=z['degree']
assert np.array_equal(land.ravel().nonzero()[0],np.sort(z['lid']))
def aggregate(n):
 ny,nx=h//n,w//n
 ids=np.where((rr//n<ny)&(cc//n<nx),rr//n*nx+cc//n,ny*nx)
 def group(v):
  return np.bincount(ids,weights=v,minlength=ny*nx+1)[:-1].reshape(ny,nx)
 valid=group(None)>=.9*n*n
 weight=group(deg)
 raw=np.array([[group(x) for x in metric] for metric in sums])
 denom=np.stack([np.full_like(weight,36550),weight*731])
 rates=np.divide(raw,denom[:,None],out=np.full_like(raw,np.nan),where=valid&(denom[:,None]>0))
 ratio=np.divide(rates[:,0]-rates[:,2],rates[:,0],out=np.full_like(rates[:,0],np.nan),where=rates[:,0]>0)*100
 return valid,raw,rates,ratio
maps={}
for col,n in enumerate([1,5,10,20]):
 valid,raw,rates,ratio=aggregate(n)
 if n==20:
  assert valid.sum()==635
  np.testing.assert_allclose(rates[:,:,valid],data['scores'].mean(0)[:2],rtol=1e-10,atol=1e-12)
  common=valid
 maps[f'scores_{n}']=rates
 maps[f'change_{n}']=ratio
 maps[f'valid_{n}']=valid
np.savez_compressed(work/'scale_values.npz',**maps,lower_left_edge=[ox-.025,oy-.025])
