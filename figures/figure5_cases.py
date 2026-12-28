"""Linked national and regional maps for Figures 5, S1, S2 and S3."""
import argparse
import csv
import json
from datetime import date
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, ConnectionPatch
import numpy as np

from figure3_compare import count_isolated

ROOT = Path(__file__).resolve().parents[1]
import config
SOURCE = Path(config.FIG_DIR) / "section42"
OUT = Path(config.FIG_DIR) / "paper"
METHODS = ("Random", "Neighboring rainfall", "VPD")
INK, EDGE = "#172534", "#596770"
DRY, WET, SEA, BAND = "#f8f2e4", "#408bc5", "#e2e8eb", "#fbe2c5"


def load_case(q):
    with np.load(SOURCE / "figure5_fields.npz") as src:
        meta = json.loads(str(src["metadata"]))
        i, = [k for k, p in enumerate(meta) if p["q"] == q]
        case, grids = meta[i], src["rain"][i]
    with (SOURCE / "figure5_cases.csv").open(encoding="utf-8-sig", newline="") as fp:
        records = {r["method"]: r for r in csv.DictReader(fp)
                   if int(r["nominal_percentile"]) == q}
    r, c = case["R0"], case["C0"]
    n = int(records["Random"]["size"])
    with (ROOT / "figures/picks/pick_big_final.json").open(encoding="utf-8") as fp:
        chosen, = [p for p in json.load(fp) if p["q"] == q]
    assert all(case[k] == v for k, v in chosen.items()) and n == 200
    window = np.s_[r:r+n, c:c+n]
    counts = []
    for name, grid in zip(METHODS, grids, strict=True):
        ref = records[name]
        assert ref["date"] == case["date"]
        assert [int(ref[k]) for k in ("member_index", "row", "col", "size")] == [case["mem"], r, c, n]
        # Neighbours outside the regional crop still determine isolation.
        mask = count_isolated(grid)
        pair = (int(mask.sum()), int(mask[window].sum()))
        assert pair == (int(ref["isolated_national"]), int(ref["isolated_regional"]))
        counts.append(pair)
        print(name, *pair)
    return case, n, (grids, grids[:, r:r+n, c:c+n]), counts


def main(q):
    case, n, maps, counts = load_case(q)
    tag = {100: "5", 75: "S1", 50: "S2", 25: "S3"}[q]
    stem = f"fig_{tag}"
    OUT.mkdir(parents=True, exist_ok=True)
    cm = ListedColormap([DRY, WET])
    cm.set_bad(SEA)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal",
                         "text.color": INK, "pdf.fonttype": 42, "savefig.bbox": None})
    width = 7.2
    margin, gap = 0.09, 0.135
    side = (width - 2*margin - 2*gap) / 3
    hnat = side * maps[0].shape[1] / maps[0].shape[2]
    band = 0.205
    top = 0.51
    regional = top + hnat + band + 0.32
    bottom = regional + side + band
    height = bottom + 0.415
    fig = plt.figure(figsize=(width, height), facecolor="white", dpi=180)

    def label(x, y, txt, size, ha="center"):
        fig.text(x / width, 1 - y / height, txt, fontsize=size, ha=ha, va="center")

    def rule(x1, x2, y):
        fig.add_artist(Line2D([x1 / width, x2 / width], [1 - y / height]*2,
                              lw=0.5, color="#9daeb9", solid_capstyle="butt"))

    for j, method in enumerate(METHODS):
        left = margin + j * (side + gap)
        middle = left + side / 2
        label(middle, 0.137, method, 10.5)
        rule(left, left + side, 0.267)
        for i, (kind, y, h) in enumerate((("National", top, hnat), ("Regional", regional, side))):
            label(middle, y - 0.122, f"({chr(97 + i * 3 + j)}) {kind}", 9)
            grid = maps[i][j]
            ax = fig.add_axes([left/width, 1-(y+h)/height, side/width, h/height], facecolor=SEA)
            ax.set_xticks([])
            ax.set_yticks([])
            binary = np.ma.array((grid > 0).astype("uint8"), mask=~np.isfinite(grid))
            ax.imshow(binary, origin="lower", interpolation="none", cmap=cm, vmin=0, vmax=1)
            for spine in ax.spines.values():
                spine.set(color=EDGE, linewidth=0.4, joinstyle="miter")
            if i == 0:
                roi = Rectangle((case["C0"]-0.5, case["R0"]-0.5), n, n,
                                fill=False, lw=0.95, ec="#112b40")
                roi.set_path_effects([pe.Stroke(linewidth=1.85, foreground="white"), pe.Normal()])
                ax.add_patch(roi)
                national = ax
            else:
                # Use the grid edges, not pixel centres. Each line links matching corners.
                for end in (0, 1):
                    guide = ConnectionPatch(
                        (case["C0"] - 0.5 + n * end, case["R0"] - 0.5),
                        (end, 1), "data", "axes fraction", axesA=national, axesB=ax,
                        color="#243c50", linewidth=0.58, linestyle=(0, (3.1, 2.25)),
                        clip_on=False, zorder=2.5, capstyle="butt")
                    guide.set_path_effects([pe.Stroke(linewidth=1.15, foreground="white",
                                                      alpha=0.87), pe.Normal()])
                    fig.add_artist(guide)
            fig.add_artist(Rectangle((left/width, 1-(y+h+band)/height), side/width, band/height,
                                     transform=fig.transFigure, fc=BAND, ec=EDGE, lw=0.4))
            label(middle, y+h+band/2, f"{counts[j][i]:,}", 10)

    rule(margin, width-margin, bottom+0.095)
    day = date.fromisoformat(case["date"]).strftime("%d %b %Y")
    label(margin+0.035, bottom+0.252, f"P{q}   {day}", 9, ha="left")
    keys = [(DRY,"Dry (0 mm)"), (WET,"Wet (> 0 mm)"), (BAND,"Isolated wet cells")]
    fig.legend(handles=[Patch(fc=color, ec=EDGE, lw=0.4, label=txt) for color, txt in keys],
               loc="center right", bbox_to_anchor=((width-margin-0.035)/width, 1-(bottom+0.252)/height),
               fontsize=9, ncol=3, frameon=False, columnspacing=1.65, handlelength=1.75,
               handletextpad=0.65, borderaxespad=0, borderpad=0)
    fig.canvas.draw()
    assert len(fig.axes) == 6
    for ax in fig.axes:
        assert np.isclose(ax.get_window_extent().width, side * fig.dpi)
    fig.savefig(OUT/f"{stem}.pdf", dpi=600)
    fig.savefig(OUT/f"{stem}.png", dpi=600)
    # Area resampling for the reduced national previews avoids skipping wet pixels.
    for ax in fig.axes[::2]:
        ax.images[0].set_interpolation("hanning")
        ax.images[0].set_interpolation_stage("rgba")
    fig.savefig(OUT/f"{stem}_preview.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("percentile", type=int, choices=(100, 75, 50, 25), default=100, nargs="?")
    main(parser.parse_args().percentile)
