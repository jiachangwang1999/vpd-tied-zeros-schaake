"""GPT: symbolic rank diagram for T0 > C0. The slots separated by ellipses are schematic."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
from paper_style import WIDTH,TITLE,LABEL,TICK
import config
# WorkBuddy 2026-12-21: write under VPD_FIG_DIR so staging runs stay isolated.
out=Path(config.FIG_DIR)/'methods'
out.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.weight':'normal','mathtext.fontset':'dejavusans','pdf.fonttype':42})
W=WIDTH*72;H=299
fig=plt.figure(figsize=(WIDTH,H/72))
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
ax.axis('off')
ink='#182e40';slate='#435d70';blue='#174e79';orange='#e8a33d';wet='#7ba5d4';green='#8fcc9c';forest='#1c603e'
def txt(x,y,s,size=LABEL,c=ink,align='center'):
 return ax.text(x,y,s,ha=align,va='center',fontsize=size,color=c,linespacing=1.22)
def box(x,y,w,h,fc,ec,lw=.7):
 ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw,joinstyle='miter'))
def line(xs,ys,c=slate,lw=.7,ls='-'):
 ax.plot(xs,ys,color=c,lw=lw,ls=ls,solid_capstyle='butt')
def arrow(x,y,u,v):
 ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',lw=.95,color=slate,mutation_scale=8,shrinkA=0,shrinkB=0))
from matplotlib.patches import Polygon
def heading(y,letter,title):
 txt(7,y,'('+letter+')',TITLE,blue,'left')
 txt(26,y,title,TITLE,ink,'left')
heading(13,'a','Ensemble precipitation post-processing')
# The two operations share the same visual treatment. Unboxed text denotes inputs/outputs.
for x,w,n,lab in [(87,86,'1','Probability\ncalibration'),(311,103,'2','Ensemble\nreconstruction')]:
 box(x,40,w,53,'#eaf2f8','none')
 txt(x+w/2,50,'Step '+n,TICK,blue)
 txt(x+w/2,72,lab,TITLE)
txt(38,66.5,'Raw\nforecasts')
# GPT 2026-12-24: Figure 1a names the conditional forecast output explicitly as predictive to avoid ambiguity.
txt(242,66.5,'Calibrated predictive\ndistributions at each\ngrid cell and lead time')
txt(470,66.5,'Reconstructed\nensemble\nforecasts')
for x,u in [(73,85),(175,187),(297,309),(416,426)]:arrow(x,66.5,u,66.5)
txt(362.5,13,'Templates',LABEL,blue)
arrow(362.5,21,362.5,37)
ax.add_patch(Polygon([(358,96),(367,96),(367,106),(373,106),(362.5,117),(352,106),(358,106)],closed=True,fc='none',ec='#567991',lw=.8,joinstyle='miter'))
line([7,511],[122,122],'#aabfcf',.65)
heading(136,'b',r'Tied zeros at one grid cell and lead time ($T_0>C_0$)')
txt(31,280.5,r'$M$ = ensemble size',LABEL,ink,'left')
x0=104;dx=407/13
def X(i):return x0+dx*i
def cap(i,j,y,h,lab,c):
 line([X(i)+.5,X(i)+.5,X(j)-.5,X(j)-.5],[y,y+h,y+h,y],c,.75)
 txt(X((i+j)/2),y+h+(9 if h>0 else -9),lab,LABEL,c)
amber='#895509'
cap(0,9,173,-5,r'$T_0$ tied zero values',amber)
cap(9,13,173,-5,r'$M-T_0$ positive values',blue)
# Positions in the sorted arrays, not unique rainfall ranks among tied zeros.
positions=['1','2','⋯',r'$C_0-1$',r'$C_0$',r'$C_0+1$','⋯',r'$T_0-1$',r'$T_0$',r'$T_0+1$','⋯',r'$M-1$',r'$M$']
for j,(label,y) in enumerate([('Template',176),('Calibrated forecast',214)]):
 txt(x0-8,y+12,label,LABEL,ink,'right')
 for i,s in enumerate(positions):
  col=orange if i<(9 if not j else 5) else green if i<9 else wet
  box(X(i),y,dx,24,col,'white',.8)
  txt(X(i+.5),y+12,s,13 if s=='⋯' else TICK)
for i in [5,9]:line([X(i)]*2,[200,214],forest,.8,(0,(2,1.6)))
cap(0,5,241,5,r'$C_0$ dry forecasts',amber)
cap(5,9,241,5,r'$\Delta = T_0 - C_0$',forest)
cap(9,13,241,5,'Paired with wet templates',blue)
for x,l,c in [(146,'Dry',orange),(206,'Wet',wet),(268,'Wet forecasts paired with dry templates',green)]:
 box(x,276,14,9,c,'none');txt(x+19,280.5,l,LABEL,ink,'left')
for ext,dpi in [('.pdf',600),('.png',600),('_preview.png',165)]:
 fig.savefig(out/('figure1_framework'+ext),dpi=dpi)
