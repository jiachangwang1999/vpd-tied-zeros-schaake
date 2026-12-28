"""GPT 2026-12-19. Figure 2. Schematic alternative orderings, not sequential operations.
As in Figure 1, numbers denote rank positions, not template-day identities.
Gradients indicate ordering direction only. Run python figures/figure2_tie_breaking.py.
"""
from pathlib import Path
import sys,shutil
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paper_style import WIDTH,LABEL,TICK,export,OUT
import config

W,H=WIDTH*72,252
fig=plt.figure(figsize=(WIDTH,H/72))
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
ax.axis('off')
ink='#182e40';slate='#435d70';blue='#174e79';dry='#e8a33d';wet='#7ba5d4';green='#8fcc9c';forest='#1c603e'
def txt(x,y,label,size=LABEL,color=ink,align='center'):
 ax.text(x,y,label,va='center',ha=align,fontsize=size,color=color)
def x(i):return 104+407*i/14
def box(left,top,width,height,fc,ec='white',lw=.8,ls='-'):
 ax.add_patch(Rectangle((left,top),width,height,fc=fc,ec=ec,lw=lw,ls=ls,joinstyle='miter'))
def ramp(c1,c2):
 cm=LinearSegmentedColormap.from_list('order',[c1,c2])
 return [cm(i/9) for i in range(10)]
def brace(a,b,y,dy,label,color):
 ax.plot([x(a)+.5,x(a)+.5,x(b)-.5,x(b)-.5],[y,y+dy,y+dy,y],color=color,lw=.75)
 txt(x((a+b)/2),y+dy+(9 if dy>0 else -9),label,LABEL,color)
positions=['1','2','⋯',r'$C_0-1$',r'$C_0$',r'$C_0+1$',r'$C_0+2$','⋯',r'$T_0-1$',r'$T_0$',r'$T_0+1$','⋯',r'$M-1$',r'$M$']
brace(0,10,23,-5,r'$T_0$ tied zero values','#895509')
brace(10,14,23,-5,r'$M-T_0$ positive values',blue)
rows=[('Template','',[dry]*10),
      ('Random','',['#d9e0e6']*10),
      ('Neighboring rainfall','',ramp('#fae2d4','#75301f')),
      ('VPD','',['#064e59','#185e68','#316f78','#7baab0','#8fbabe','#98c1c2','#a0c8ca','#b3d6d7','#c4e3e3','#d5f0ee']),
      ('Calibrated forecast','',[dry]*5+[green]*5)]
for j,(name,sub,colors) in enumerate(rows):
 y=[27,80,116,152,204][j]
 txt(96,y+12 if not sub else y+5.8,name,LABEL,ink,'right')
 if sub:txt(96,y+18.4,sub,TICK,slate,'right')
 for i,(pos,col) in enumerate(zip(positions,colors+([wet]*4 if j in (0,4) else []))):
  box(x(i),y,x(1)-x(0),24,col)
  light=(j==2 and 5<=i<10) or (j==3 and i<=2)
  txt(x(i+.5),y+12,pos,13 if pos=='⋯' else TICK,'white' if light else ink)
# GPT 2026-12-19: only tied zeros are reordered. Positive ranks remain unchanged.
for y in (67,190):
 ax.plot([7,511],[y,y],color='#b4c4cf',lw=.5)
ax.annotate('',xy=(x(5),79),xytext=(x(5),57),arrowprops=dict(arrowstyle='-|>',lw=1,color='black',mutation_scale=10))
ax.annotate('',xy=(x(5),203),xytext=(x(5),178),arrowprops=dict(arrowstyle='-|>',lw=1,color='black',mutation_scale=10))
brace(0,5,231,5,r'$C_0$ dry forecasts','#895509')
brace(5,10,231,5,r'$\Delta = T_0 - C_0$',forest)
for i,name in enumerate(['Random ordering','Increasing rainfall','Decreasing VPD'],1):
 y=80+36*(i-1)
 for j,col in enumerate(rows[i][2]):box(411+j*8.6,y+1,8.65,8,col,'none')
 txt(454,y+18,name,LABEL,ink)
export(fig,2)
shutil.copyfile(OUT/'fig_2.png',Path(config.FIG_DIR)/'figure2_tie_breaking.png')
