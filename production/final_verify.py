# -*- coding: utf-8 -*-
"""Independent check of the replay records at four days.

The three orderings are rebuilt in NumPy from the same calibrated members and
template pair, and their counts, block scores and cell-wise scores are
compared with the records of final_replay.py. The result is written to
work/production/validation.txt and read by final_summary.py.
"""
from final_replay import *
import table1_contingency as tb


def iso(a):
    """Isolated wet positions of a (50, N) boolean wet mask, per member."""
    grid = np.zeros((50, ia.H * ia.W), bool)
    grid[:, ia.LID] = a
    gg = grid.reshape(50, ia.H, ia.W)
    side = np.zeros_like(gg)
    side[:, :, 1:] = gg[:, :, :-1]
    side[:, :, :-1] |= gg[:, :, 1:]
    alone = gg & ~side
    side |= gg
    alone[:, 1:] &= ~side[:, :-1]
    alone[:, :-1] &= ~side[:, 1:]
    return alone.reshape(50, -1)[:, ia.LID]


with (run / 'validation.txt').open('w') as log:
    for t in [168, 153, 0, 730]:
        Y, T, V, rnd, o = prepare(t)
        x = Y[3]
        rows = json.loads((run / f'{t:03}.json').read_text())
        expected = bc.blockvals(sa.griddify(o), 20)
        point = bc.crps_fair_vec(x.copy(), o)[0].mean()
        for j, key in enumerate([rnd, tb.nbsum(T), -V]):
            y = np.empty_like(x)
            np.put_along_axis(y, sa.order_key(T, key, rnd), np.sort(x, axis=0), axis=0)
            actual = iso(y > 0).sum()
            score = bc.crps_fair_vec(blocks(y, 20), expected)[0].mean()
            row = rows[j]
            print(t, row['method'], actual - row['iso'], score - row['block'], point - row['point'],
                  file=log, flush=True)
            assert actual == row['iso'] and abs(score - row['block']) < 1e-6 and abs(point - row['point']) < 1e-6
    print('passed', file=log)
