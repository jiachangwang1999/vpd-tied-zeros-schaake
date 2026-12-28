# -*- coding: utf-8 -*-
"""Daily replay of the calibrated members and the three tie-breaking orderings.

One record per test day is written to work/production/DDD.json holding, for
each ordering, the number of isolated wet positions, the number of wet
positions, the 1-degree fair block CRPS and the cell-wise fair CRPS. The
calibrated members are drawn once per day with the model of
seasonal_calibration.sample_scc, and the same members are ordered by the three
methods. Run with:
    python production/final_replay.py
"""
from common import *

S = ia.F
run = Path(os.environ.get('VPD_PROD_DIR') or config.PROD_DIR)
run.mkdir(parents=True, exist_ok=True)
(run / 'paper_blocks').mkdir(exist_ok=True)

with np.load(Path(config.CALIB_DIR) / 'params.npz') as z:
    A = z['muo']; B0 = z['sdo']; p, q, h, d, r = z['par'].T
    assert z['cols'].size == N
assert S.RAIN_CAP_MM == 1000


def prepare(t):
    """Draw the day's calibrated ensemble and the shared template pair."""
    k = G.mon[t] - 1; o = np.asarray(G.obs[t], 'f8'); raw = np.asarray(G.fc[t], 'f8')
    a = A[k]; b = B0[k]; mf = p + q * a; sf = np.maximum(h + d * b, 1e-6)
    y = S.sample_scc(S.pw_fwd(raw, G.LAM_F), mf, sf, a, b, r,
                     S.Z_FC ** G.LAM_F, G.LAM_O, 50, np.random.default_rng(G.SEED + t), t)
    assert y.min() >= 0 and y.max() <= 1000
    Y = np.zeros((4, 50, N), 'f4'); Y[3] = y
    del y
    # Seasonal +/-7-day template dates shared by all cells and all orderings.
    T, V = TS.templates(t)
    T = np.ascontiguousarray(T, np.float32); V = np.ascontiguousarray(V, np.float32)
    assert T.shape == V.shape == (50, N) and T.dtype == V.dtype == np.float32
    rnd = np.random.default_rng(12345 + t).random(T.shape)
    return Y, T, V, rnd, o


def evaluate(t):
    """Run the three orderings and return the day's records and arrays."""
    Y, T, V, rnd, o = prepare(t)
    sums = np.zeros((6, B, 50)); masks = np.zeros((7, N), 'u8'); scores = np.tile(o, (4, 1))
    lib.shuf(N, B, *ptr(nb, bi, T, V, rnd, Y, sums, masks, o, scores))
    obs = bc.blockvals(sa.griddify(o), 20)
    rows = []
    iso = []
    for j, name in enumerate(['RND', 'NBR', 'VPD'], 3):
        wet = masks[j]; ii = np.zeros(N, 'u8')
        lib.iso(N, *ptr(nb, wet, ii))
        iso.append(ii)
        sc = bc.crps_fair_vec(sums[j].T / cnt[ok], obs)[0]
        rows.append(dict(date=ia.date_of(t), method=name,
                         iso=int(np.bitwise_count(ii).sum()),
                         wet=int(np.bitwise_count(wet).sum()),
                         block=float(sc.mean()), point=float(scores[3].mean()),
                         maxRain=float(Y[3].max())))
    assert len(set(a['wet'] for a in rows)) == 1
    return dict(rows=rows, sums=sums, masks=masks, iso=iso, obs=obs)


def job(t):
    file = run / f'{t:03}.json'
    if file.exists():
        return
    rows = evaluate(t)['rows']
    file.write_text(json.dumps(rows))


if __name__ == '__main__':
    ts = time.time()
    days = [168, 153, 0, 730] + sorted(set(range(731)) - {168, 153, 0, 730}, key=lambda t: G.mon[t])
    with ProcessPoolExecutor(7) as pool:
        for i, _ in enumerate(pool.map(job, days), 1):
            if i % 25 == 0 or i <= 4 or i == 731:
                print(i, round(time.time() - ts, 2), flush=True)
