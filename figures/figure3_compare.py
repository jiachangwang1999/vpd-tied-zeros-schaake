"""GPT 2026-12-18. Recreate the five-panel Section 4.1 case from production data.
Run python figures/figure3_compare.py --binary from the paper code directory.
Requires installed config.py inputs, the SCC parameters and the AWRA template pool.
Use --from-data to replot the supplied figure3_fields.npz with numpy, scipy and matplotlib only.
No previously rendered image is used. The stated indices are zero based.
"""
from datetime import date
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, ConnectionPatch
import numpy as np
from scipy.ndimage import convolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


sys.path.insert(0, str(ROOT))
import config
OUT = Path(config.FIG_DIR)
DAY = (date(2025, 10, 1) - date(2024, 1, 1)).days
MEMBER = 24
ROW, COL, SIZE = 521, 590, 40
WINDOW = np.s_[ROW:ROW+SIZE, COL:COL+SIZE]
EXPECTED_TEMPLATE_DATE = 19981001  # window7_v1 draw for 2025-10-01, member 24


def count_isolated(grid):
    # Determine isolation on the full grid before cropping, including diagonal contacts.
    wet = grid > 0
    total = convolve(wet.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant", cval=0)
    return wet & (total == 1)


def load_fields():
    archive = OUT / "figure3_fields.npz"
    if "--from-data" in sys.argv:
        if not archive.is_file():
            archive = Path(__file__).with_name("figure3_fields.npz")
        with np.load(archive) as data:
            return validate(*(data[key] for key in ("raw","obs","rnd","template","lat","lon")))
    import isolated_cells as cells
    import spatial_indices as spatial
    import template_sampling as TS
    g = cells.GX
    month, obs, raw, samples = cells.calibrated_day(DAY)
    templates, _ = TS.templates(DAY)
    draw = TS.sample_dates(DAY)
    assert int(draw[MEMBER]) == EXPECTED_TEMPLATE_DATE
    jitter = np.random.default_rng(12345 + DAY).random(templates.shape)
    order = spatial.order_key(templates, jitter, jitter)
    rank = (order == MEMBER).argmax(axis=0)
    values = np.sort(samples.astype("f4"), axis=0)[rank, np.arange(len(obs))]
    raw, obs, rnd, template = map(cells.to_grid, (raw, obs, values, templates[MEMBER]))
    lat = .05*(ROW+cells.I0+np.arange(SIZE))-90
    lon = .05*(COL+cells.J0+np.arange(SIZE))-180
    result = validate(raw, obs, rnd, template, lat, lon)
    np.savez_compressed(archive, raw=raw, obs=obs, rnd=rnd, template=template,
                        lat=lat, lon=lon, day_index=DAY, member_index=MEMBER,
                        template_date=draw[MEMBER], window=[ROW,COL,SIZE])
    return result


def validate(raw, obs, rnd, template, lat, lon):
    iso = count_isolated(rnd)
    paired = (rnd > 0) & (template == 0)
    assert np.isfinite(template[WINDOW]).all() and np.isfinite(rnd[WINDOW]).all()
    # Regression checks only. All plotted values come from the arrays above.
    counts = [int(count_isolated(x).sum()) for x in (raw, obs, rnd)]
    local = [int(z[WINDOW].sum()) for z in (rnd > 0, paired, iso, paired & iso)]
    assert counts == [3, 3, 4606] and local == [272, 49, 36, 35], (counts, local)
    print("National isolated counts", counts, "Window wet, dry-paired, isolated, both", local)
    return raw, obs, rnd, template, paired, iso, lat, lon


def main(binary):
    OUT.mkdir(exist_ok=True, parents=True)
    raw, obs, rnd, template, paired, iso, lat, lon = load_fields()
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.weight":"normal",
                         "axes.titleweight":"normal","axes.labelweight":"normal",
                         "font.size":8,"axes.linewidth":.4,"pdf.fonttype":42,
                         "axes.edgecolor":"#454545","xtick.major.width":.4,"ytick.major.width":.4})
    colors = ["#f8f2e4","#c9e3f6","#a7d1ef","#84bce6","#60a4d7","#408bc5",
              "#2472b2","#125a99","#0a447c","#062f5c","#031c3c"]
    cm = ListedColormap(colors)
    cm.set_bad("#e2e8eb")
    norm = BoundaryNorm([-1,np.nextafter(0.,1.),.1,.5,1,2,5,10,25,50,100,np.inf],len(colors))
    # GPT: use occurrence for the historical template in both comparison layouts.
    occurrence = ListedColormap([colors[0], colors[2]])
    occurrence.set_bad("#e2e8eb")
    def show_occurrence(ax, field):
        values = np.where(np.isfinite(field), field > 0, np.nan)
        ax.imshow(values, origin="lower", interpolation="none", cmap=occurrence, vmin=0, vmax=1)
    fig = plt.figure(figsize=(7.2,6.74))
    title_style = dict(fontsize=10, fontweight="normal", pad=4, loc="center")
    top = []
    for j,(v,title) in enumerate(zip((raw,obs,rnd),
            ("(a) Raw control forecast","(b) Observations","(c) SCC + Random"))):
        ax = fig.add_axes([.012+j*.329,.653,.318,.287])
        top.append(ax)
        if binary:
            show_occurrence(ax, v)
        else:
            ax.imshow(v, origin="lower",interpolation="none",cmap=cm,norm=norm)
        ax.set_xticks([])
        ax.set_yticks([])
        if binary:
            n_iso = int(count_isolated(v).sum())
            ax.set_title(f"{title}\n({n_iso:,} isolated cells)", **title_style)
        else:
            ax.set_title(title,**title_style)
    left, bottom = COL-.5, ROW-.5
    for edge,lw in (("white",1.7),("#131313",.8)):
        top[2].add_patch(Rectangle((left,bottom),SIZE,SIZE,fill=False,ec=edge,lw=lw))
    # Panel (e) encodes pairing, not intensity. Match the 0.1–0.5 mm template shade.
    dry, wet = "#36a183", colors[2]
    ring = "#ce242e"
    ticks = np.arange(5,SIZE,10)
    for j,title in enumerate(("(d) Paired rainfall template","(e) Forecast–template pairing")):
        ax = fig.add_axes([.078+j*.466,.135,.434,.434*7.2/6.74])
        if j==0:
            show_occurrence(ax, template[WINDOW])
        else:
            cls = (rnd[WINDOW]>0).astype(int)+paired[WINDOW].astype(int)
            ax.imshow(cls,origin="lower",interpolation="none",
                      cmap=ListedColormap([colors[0],wet,dry]),vmin=0,vmax=2)
            yy,xx=np.where(iso[WINDOW])
            # Diameter exceeds the cell diagonal. Keep edge markers intact.
            diameter = 1.62 * ax.get_position().width * fig.get_figwidth() * 72 / SIZE
            ax.scatter(xx,yy,s=diameter**2,facecolors="none",edgecolors=ring,
                       lw=.85,zorder=5,clip_on=False)
        ax.set_title(title,**title_style)
        ax.set_xticks(ticks,[f"{lon[i]:.1f}°E" for i in ticks])
        ax.set_yticks(ticks,[f"{-lat[i]:.1f}°S" for i in ticks] if j==0 else [])
        ax.tick_params(labelsize=8.5,pad=3,length=2)
        for z in np.arange(.5,SIZE-1,1):
            ax.axhline(z,color="white",lw=.25)
            ax.axvline(z,color="white",lw=.25)
    for side in (0,1):
        fig.add_artist(ConnectionPatch(xyA=(left+side*SIZE,bottom),coordsA="data",axesA=top[2],
                      xyB=(side,1),coordsB="axes fraction",axesB=ax,
                      linestyle=(0,(4,3)),lw=.55,color="#444444",clip_on=False,zorder=8))
    if binary:
        fig.legend(handles=[Patch(fc=colors[0],ec="#b9b4a6",lw=.35,label="Dry (0 mm)"),
                            Patch(fc=wet,label="Wet (> 0 mm)")],
                   loc="center",bbox_to_anchor=(.35,.067),frameon=False,ncol=2,
                   handlelength=1.3,handletextpad=.5,columnspacing=1.5,fontsize=9)
    else:
        bar=fig.add_axes([.211,.068,.45,.017])
        bar.imshow(np.arange(len(colors))[None,:],extent=(0,11,0,1),aspect="auto",cmap=cm,interpolation="none")
        bar.set_yticks([])
        bar.set_xticks(range(1,11),["0","0.1","0.5","1","2","5","10","25","50","100"])
        bar.tick_params(labelsize=6.6,length=1.8,pad=1.4)
        fig.text(.199,.075,"Rainfall (mm), (a–c)",ha="right",va="center",fontsize=7.1)
        fig.legend(handles=[Patch(fc=colors[0],ec="#b9b4a6",lw=.35,label="Dry (d)"),
                            Patch(fc=wet,label="Wet (d)")],loc="center",bbox_to_anchor=(.821,.071),
                   frameon=False,ncol=2,handlelength=1.2,handletextpad=.4,columnspacing=1,fontsize=7.1)
    if binary:
        fig.legend(handles=[Line2D([],[],ls="",marker="o",mfc="none",mec=ring,mew=.85,ms=7.4,label="Isolated wet grid cell")],loc="center",bbox_to_anchor=(.75,.067),frameon=False,fontsize=9)
        fig.legend(handles=[Patch(fc=dry,label="Wet forecast paired with a dry template"),Patch(fc=wet,label="Wet forecast paired with a wet template")],loc="center",bbox_to_anchor=(.5,.026),frameon=False,ncol=2,handlelength=1.15,handletextpad=.4,columnspacing=1.2,fontsize=9)
        from paper_style import export
        export(fig,3)
    else:
        fig.legend(handles=[Line2D([],[],ls="",marker="o",mfc="none",mec=ring,mew=.85,ms=7.4,
                        label="Isolated wet grid cell"),Patch(fc=dry,label="Wet forecast paired with a dry template"),
                        Patch(fc=wet,label="Wet forecast paired with a wet template")],
                   loc="center",bbox_to_anchor=(.5,.018),frameon=False,ncol=3,
                   handlelength=1.15,handletextpad=.4,columnspacing=1.2,fontsize=7.1)
    stem = "figure3_binary" if binary else "figure3_amount"
    for ext,dpi in [("pdf",600),("png",600),("preview.png",150)]:
        fig.savefig(OUT/f"{stem}.{ext}",dpi=dpi,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main("--binary" in sys.argv)
