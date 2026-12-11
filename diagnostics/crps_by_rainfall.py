# -*- coding: utf-8 -*-
"""
Block scores grouped by observed block rainfall.

Reads the block-level scores and reports, for each of eight rainfall classes,
the share of all blocks, the mean fair CRPS of the random, surrounding-
rainfall and VPD orderings, and the change of the last two relative to the
random ordering.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

Z = np.load(os.path.join(config.WORK_DIR, 'block_scores.npz'))
J = json.load(open(os.path.join(config.WORK_DIR, 'block_scores.json'),
                    encoding='utf-8'))
recs = J['recs']

ARMS = ['rnd', 'trc', 'vpd']
SCALES = [5, 10, 20]
EDGES = [-1e-9, 1e-9, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 1e9]
LABELS = ['=0', '0-0.5', '0.5-1', '1-2', '2-5', '5-10', '10-20', '>20']

R = {}          # R[n][k] = dict(frac, rnd, trc, vpd, nblk)
for n in SCALES:
    obs = Z['obs%d' % n]
    C = {a: Z['%s%d' % (a, n)] for a in ARMS}
    idx = np.digitize(obs.ravel(), EDGES) - 1
    tot = idx.size
    R[n] = {}
    for k in range(len(LABELS)):
        sel = idx == k
        c = int(sel.sum())
        if c == 0:
            continue
        R[n][k] = dict(frac=c / tot, nblk=c,
                       **{a: float(C[a].ravel()[sel].mean()) for a in ARMS})

print('=' * 100)
print('anchor: blocks of one cell (0.05 deg) -- every ordering must agree, since no marginal moves')
m1 = {a: np.mean([r['arms'][a]['crpsb1'] for r in recs]) for a in ARMS}
print('   rnd %.6f | trc %.6f | vpd %.6f   max difference %.1e'
      % (m1['rnd'], m1['trc'], m1['vpd'],
         max(abs(m1[a] - m1['rnd']) for a in ARMS)))

for n in SCALES:
    print()
    print('=' * 100)
    print('block side %d cells (%.2f deg)' % (n, n * 0.05))
    print('=' * 100)
    print('%-8s %7s %8s %8s %8s   %9s %9s   %s'
          % ('observed rain', 'share', 'rnd', 'trc', 'vpd', 'trc/rnd', 'vpd/rnd', 'order'))
    for k, lab in enumerate(LABELS):
        if k not in R[n]:
            continue
        d = R[n][k]
        s = sorted(ARMS, key=lambda a: d[a])
        print('%-10s %6.1f%% %8.3f %8.3f %8.3f   %+8.1f%% %+8.1f%%   %s'
              % (lab, 100 * d['frac'], d['rnd'], d['trc'], d['vpd'],
                 100 * (d['trc'] - d['rnd']) / d['rnd'],
                 100 * (d['vpd'] - d['rnd']) / d['rnd'],
                 ' < '.join(s)))
    fl = {a: np.mean([r['arms'][a]['crpsb%d' % n] for r in recs]) for a in ARMS}
    print('%-10s %6.1f%% %8.3f %8.3f %8.3f   %+8.1f%% %+8.1f%%'
          % ('all', 100, fl['rnd'], fl['trc'], fl['vpd'],
             100 * (fl['trc'] - fl['rnd']) / fl['rnd'], 100 * (fl['vpd'] - fl['rnd']) / fl['rnd']))

print()
print('=' * 100)
print('table 1: CRPS itself (rows = block side, columns = observed block rainfall)')
print('=' * 100)
print('%-8s' % 'side' + ''.join('%19s' % l for l in LABELS))
for n in SCALES:
    line = '%-8d' % n
    for k in range(len(LABELS)):
        if k in R[n]:
            d = R[n][k]
            line += '%19s' % ('%.2f/%.2f/%.2f' % (d['rnd'], d['trc'], d['vpd']))
        else:
            line += '%19s' % '—'
    print(line)

print()
print('=' * 100)
print('table 2: VPD relative to random, percent (negative is better)')
print('=' * 100)
print('%-8s' % 'side' + ''.join('%9s' % l for l in LABELS) + '%10s' % 'all')
for n in SCALES:
    line = '%-8d' % n
    for k in range(len(LABELS)):
        line += '%9s' % ('%+.1f' % (100 * (R[n][k]['vpd'] - R[n][k]['rnd']) / R[n][k]['rnd']) if k in R[n] else '—')
    fl = np.mean([r['arms']['vpd']['crpsb%d' % n] - r['arms']['rnd']['crpsb%d' % n] for r in recs])
    flr = np.mean([r['arms']['rnd']['crpsb%d' % n] for r in recs])
    line += '%10s' % ('%+.1f' % (100 * fl / flr))
    print(line)

print()
print('=' * 100)
print('table 3: surrounding rainfall relative to random, percent')
print('=' * 100)
print('%-8s' % 'side' + ''.join('%9s' % l for l in LABELS) + '%10s' % 'all')
for n in SCALES:
    line = '%-8d' % n
    for k in range(len(LABELS)):
        line += '%9s' % ('%+.1f' % (100 * (R[n][k]['trc'] - R[n][k]['rnd']) / R[n][k]['rnd']) if k in R[n] else '—')
    fl = np.mean([r['arms']['trc']['crpsb%d' % n] - r['arms']['rnd']['crpsb%d' % n] for r in recs])
    flr = np.mean([r['arms']['rnd']['crpsb%d' % n] for r in recs])
    line += '%10s' % ('%+.1f' % (100 * fl / flr))
    print(line)

print()
print('=' * 100)
print('stability: does the ranking of the orderings hold over all cells')
print('=' * 100)
cnt = {}
for n in SCALES:
    for k in R[n]:
        s = tuple(sorted(ARMS, key=lambda a: R[n][k][a]))
        cnt[s] = cnt.get(s, 0) + 1
for s, c in sorted(cnt.items(), key=lambda x: -x[1]):
    print('  %-24s  %d/24' % (' < '.join(s), c))
print()
print('  (< marks the better value)')
