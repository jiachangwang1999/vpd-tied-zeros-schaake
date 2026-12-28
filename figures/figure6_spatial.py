# GPT 2026-12-22. 0.5 degree comparison, run diagnostics/fig5_crps050.py first.
from pathlib import Path
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.ticker import FuncFormatter
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import config
folder=Path(config.WORK_DIR)/'spatial42'
out=Path(config.FIG_DIR)/'paper'
z=np.load(folder/'scale_values.npz')
d=np.load(folder/'blocks.npz')
ox,oy=z['lower_left_edge']
coast=d['coast']
xx=ox+.050+np.arange(coast.shape[1])*.05
yy=oy+.050+np.arange(coast.shape[0])*.05
result=np.load(folder.parent/'spatial42_050/crps.npz')
np.testing.assert_array_equal(result['valid'],z['valid_10'])
crps=result['scores']
np.testing.assert_allclose(result['means'],[.7637435258539871,.7594672324034429,.723091452620902],atol=1e-10,rtol=0)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.weight':'normal','font.size':8,'pdf.fonttype':42,'axes.linewidth':.4,'axes.edgecolor':'#64717a','text.color':'#182c3d'})
fig,ax=plt.subplots(2,3,figsize=(7.2,5.06))
fig.subplots_adjust(left=.103,right=.988,bottom=.211,top=.929,hspace=.048,wspace=.045)
names=['Isolated wet cells','Variogram score','Fair CRPS']
grey='#d9dcdf'
colors=['#ab412a','#e98453','#fbd0a7','#f0f7fa','#d5eaf4','#b5d9eb','#8cc5e0','#63aed2','#4290bd','#246fa5','#134f85','#103d6a','#062647']
cm=ListedColormap(colors)
for k,x in enumerate([*z['scores_10'],crps]):
 step=.5
 h,w=x.shape[1:]
 red=(x[0]-x[1:])/x[0]*100
 if k<2:np.testing.assert_allclose(red[1],z['change_10'][k],atol=1e-10)
 assert np.isfinite(red).sum()==2*2674
 print(names[k],(red>0).sum((1,2)),(red<0).sum((1,2)))
 bounds=[-10,-5,0,2,5,10,20,30,40,50,60,70] if k<2 else [-1,-.25,0,.25,.5,1,2,4,6,8,10,15]
 norm=BoundaryNorm(bounds,len(colors),extend='both')
 for j in range(2):
  a=ax[j,k]
  a.contourf(xx,yy,coast.astype(float),levels=[.5,1.5],colors=[grey],zorder=-2)
  mesh=a.pcolormesh(ox+step*np.arange(w+1),oy+step*np.arange(h+1),red[j],cmap=cm,norm=norm,antialiased=False,rasterized=True)
  a.contour(xx,yy,coast.astype(float),levels=[.5],colors='#546776',linewidths=.27)
  a.set_aspect(1/np.cos(np.deg2rad(27)))
  a.set_xlim(111,155);a.set_ylim(-44.8,-9.6)
  a.set_xticks([120,135,150],['120°E','135°E','150°E'])
  a.set_yticks([-40,-30,-20],['40°S','30°S','20°S'])
  a.tick_params(labelsize=8.5,length=2,width=.4,pad=2,labelleft=k==0,labelbottom=j==1)
  a.text(.024,.964,'('+chr(97+j*3+k)+')',transform=a.transAxes,va='top',fontsize=9)
  if j==0:a.set_title(names[k],fontsize=10,pad=6)
  if k==0:a.set_ylabel(['Neighboring rainfall','VPD'][j],fontsize=9,labelpad=4)
 if k==0:continue
 pos=ax[1,k].get_position()
 left=ax[1,0].get_position().x0 if k==1 else pos.x0
 ca=fig.add_axes([left,.132,pos.x1-left,.024])
 cb=fig.colorbar(mesh,cax=ca,orientation='horizontal',spacing='uniform',extend='both',extendrect=True,ticks=([-10,-5,0,2,5,10,20,30,40,50,60,70] if k<2 else [-1,0,.5,2,6,10,15]),format=FuncFormatter(lambda v,pos:f'{v:g}'.replace('-','−')))
 cb.ax.tick_params(labelsize=8.5,length=2,pad=2)
 if k==2:
  # GPT: separate the last two labels without moving tick marks or changing bins.
  for lab,dx in zip(cb.ax.get_xticklabels()[-2:],[-2.0,2.0]):
   lab.set_transform(lab.get_transform()+mpl.transforms.ScaledTranslation(dx/72,0,fig.dpi_scale_trans))
fig.text(.545,.036,'Reduction relative to Random (%)',ha='center',va='center',fontsize=9)
import paper_style
paper_style.OUT=out
paper_style.export(fig,'6')
for k,name in enumerate(names):
 x=[*z['scores_10'],crps][k][:,z['valid_10']]
 for m,t in enumerate(['Neighboring rainfall','VPD'],1):
  diff=x[0]-x[m]
  print(name,t,'improved, tied, worse, percent',sum(diff>0),sum(diff==0),sum(diff<0),100*(diff>0).mean())
