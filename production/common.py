# -*- coding: utf-8 -*-
"""Shared handles for the daily replay of the calibrated members.

The grid, the eight-neighbour table, the 1-degree block table and the compiled
shuffle library are defined once here and imported by every replay script.
"""
import os
import sys
import time
import json
import csv
import ctypes as ct
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

base = Path(__file__).resolve().parents[1]
if str(base) not in sys.path:
    sys.path.insert(0, str(base))
import config
import isolated_cells as ia
import block_crps as bc
import spatial_indices as sa
import template_sampling as TS

G = ia.GX
N = ia.N
H, W = ia.H, ia.W
LID = ia.LID

lib = ct.CDLL(config.SHUF_DLL)
lib.shuf.restype = lib.iso.restype = None


def ptr(*xs):
    assert all(x.flags.c_contiguous for x in xs)
    return [x.ctypes.data_as(ct.c_void_p) for x in xs]


idx = np.full(H * W, -1, 'i4')
idx[LID] = np.arange(N)
g = np.pad(idx.reshape(H, W), 1, constant_values=-1)
nb = np.stack([g[i:i + H, j:j + W].ravel()[LID]
               for i in range(3) for j in range(3) if (i, j) != (1, 1)], 1)
bid = np.arange(N, dtype='i4')

ny, nx, cnt, ok = bc.BLKINFO[20]
B = int(ok.sum())
mapping = np.full((ny + 1, nx + 1), -1, 'i4')
mapping[:ny, :nx][ok] = np.arange(B)
bi = mapping[(LID // W) // 20, (LID % W) // 20]

folder = Path(config.WORK_DIR) / 'case41'
folder.mkdir(parents=True, exist_ok=True)


def blocks(a, n):
    """Block means of a (50, N) member field set on the n x n blocks."""
    ny_, nx_, cnt_, ok_ = bc.BLKINFO[n]
    x = np.empty((50, ok_.sum()))
    for m in range(50):
        gg = sa.griddify(a[m])
        x[m] = gg[:ny_ * n, :nx_ * n].reshape(ny_, n, nx_, n).sum((1, 3))[ok_] / cnt_[ok_]
    return x


records = []
if (Path(config.WORK_DIR) / 'daily.csv').is_file():
    with (Path(config.WORK_DIR) / 'daily.csv').open() as _f:
        records = list(csv.DictReader(_f))
