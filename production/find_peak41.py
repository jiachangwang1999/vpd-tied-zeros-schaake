# -*- coding: utf-8 -*-
"""Rank the single RND member fields by their number of isolated wet cells.

Writes work/case41/rnd_isolated_by_member.csv: one row per test day, one
column per member. The maximum locates the field shown in Figure 3 and is
checked by verify_peak41.py.
"""
from common import *

folder.mkdir(parents=True, exist_ok=True)
one = np.full(N, -1, 'i4')


def scan(t):
    k, o, raw, y = ia.calibrated_day(t)
    # Seasonal +/-7-day template dates.
    T, V = TS.templates(t)
    T = np.ascontiguousarray(T, np.float32); V = np.ascontiguousarray(V, np.float32)
    Y = np.zeros((4, 50, N), 'f4'); Y[3] = y
    del y
    rnd = np.random.default_rng(12345 + t).random(T.shape)
    sums = np.zeros((6, 1, 50)); masks = np.zeros((7, N), 'u8'); scores = np.tile(o, (4, 1))
    assert T.dtype == V.dtype == np.float32
    lib.shuf(N, 1, *ptr(nb, one, T, V, rnd, Y, sums, masks, o, scores))
    ii = np.zeros(N, 'u8')
    lib.iso(N, *ptr(nb, masks[3], ii))
    counts = np.unpackbits(ii[ii != 0].view('u1').reshape(-1, 8), axis=1, bitorder='little').sum(0)[:50]
    rec = records[t * 3]
    assert rec['method'] == 'RND' and counts.sum() == int(rec['iso']) and np.bitwise_count(masks[3]).sum() == int(rec['wet'])
    return [rec['date'], t, *counts.tolist()]


if __name__ == '__main__':
    start = time.time()
    days = sorted(range(731), key=lambda t: G.mon[t])
    file = folder / 'rnd_isolated_by_member.csv'
    with ProcessPoolExecutor(7) as pool, file.open('w', newline='') as stream:
        w = csv.writer(stream); w.writerow(['date', 'day_index'] + [str(i) for i in range(50)])
        for i, row in enumerate(pool.map(scan, days), 1):
            w.writerow(row)
            if i % 25 == 0 or i in [1, 731]:
                stream.flush(); print(i, round(time.time() - start, 1), flush=True)
