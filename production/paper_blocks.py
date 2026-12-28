# -*- coding: utf-8 -*-
"""Daily block scores kept next to the replay records.

Re-evaluates each day with final_replay.evaluate and stores the 1-degree fair
CRPS of the three orderings and the observed block means in
work/production/paper_blocks/DDD.npz. The counts are checked against the
records written by final_replay.py. Run after final_replay.py:
    python production/paper_blocks.py
"""
from common import *
from final_replay import evaluate, run

names = ['RND', 'NBR', 'VPD']


def job(t):
    file = run / 'paper_blocks' / f'{t:03}.npz'
    if file.exists():
        return
    r = evaluate(t)
    rows = r['rows']
    results = dict(obs20=r['obs'])
    for j, name in enumerate(names):
        results[['rnd20', 'trc20', 'vpd20'][j]] = bc.crps_fair_vec(r['sums'][3 + j].T / cnt[ok], r['obs'])[0]
        results[name] = [np.bitwise_count(x).sum()
                         for x in (r['masks'][3 + j], r['iso'][j],
                                   r['masks'][3 + j] & r['masks'][6], r['iso'][j] & r['masks'][6])]
    assert rows == json.loads((run / f'{t:03}.json').read_text())
    np.savez(file, **results)


if __name__ == '__main__':
    ts = time.time()
    days = [168, 153, 0, 730] + sorted(set(range(731)) - {168, 153, 0, 730}, key=lambda t: G.mon[t])
    with ProcessPoolExecutor(7) as pool:
        for i, _ in enumerate(pool.map(job, days), 1):
            if i % 25 == 0 or i <= 4 or i == 731:
                print(i, round(time.time() - ts, 2), flush=True)
