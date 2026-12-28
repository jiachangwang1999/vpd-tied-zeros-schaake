"""GPT 2026-12-19: agreed layouts, same physical width for Figures 1-5."""
from pathlib import Path
import matplotlib as mpl
from matplotlib.text import Text
import config
WIDTH=7.2
TITLE,LABEL,TICK=10,9,8.5
OUT=Path(config.FIG_DIR)/'paper'
def export(fig,n):
 OUT.mkdir(exist_ok=True,parents=True)
 mpl.rcParams.update({'pdf.fonttype':42,'savefig.bbox':None})
 if n==1:
  width,height=fig.get_size_inches()
  fig.set_size_inches(WIDTH,height*WIDTH/width)
  for t in fig.findobj(Text):
   s=t.get_fontsize()
   t.set_fontsize(13 if s>12 else TITLE if s>=9.7 else LABEL if s>=8.3 else TICK)
 for t in fig.findobj(Text):
  t.set_fontfamily('DejaVu Sans');t.set_fontweight('normal')
 for a in fig.axes:
  for spine in a.spines.values():spine.set_joinstyle('miter');spine.set_capstyle('butt')
  a.set_frame_on(a.get_frame_on())
 fig.canvas.draw()
 assert abs(fig.get_figwidth()-WIDTH)<.001
 for t in fig.findobj(Text):
  if t.get_visible() and t.get_text() and t.axes is not None and t.axes.axison:
   box=t.get_window_extent()
   if box.x0<0 or box.x1>fig.bbox.width or box.y0<0 or box.y1>fig.bbox.height:print('check',n,t.get_text())
 for ext,dpi in [('.pdf',600),('.png',600),('_preview.png',155)]:
  fig.savefig(OUT/f'fig_{n}{ext}',dpi=dpi,facecolor='white')
