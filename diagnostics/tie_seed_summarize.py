# -*- coding: utf-8 -*-
"""WorkBuddy 2026-12-22. Aggregate the tie-seed day cache into tables.

Run from the repository root after tie_seed_run.py:
    python diagnostics/tie_seed_summarize.py
Writes seeds.json, daily.csv, by_seed.csv, summary.csv, paired_nbr.csv,
rankings.csv and rank_reversals.csv under work/tie_seed_sensitivity/.
"""
import csv
import json
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import tie_seed_common as C  # noqa: E402

NF = C.NFIELD


def read_days():
    files = sorted(C.DAYS_DIR.glob('*.json'))
    assert len(files) == C.NDAY, len(files)
    seen = set()
    rows = []
    for f in files:
        d = C.read_json(f)
        assert d['settings_hash'] == C.HASH, f
        t = int(d['t'])
        assert t not in seen
        seen.add(t)
        assert f.name == '%03d.json' % t
        assert len(d['rows']) == len(C.ROUNDS) * len(C.METHODS)
        rows.extend(d['rows'])
    assert seen == set(range(C.NDAY)), 'missing days'
    tset = [(r['round'], r['date'], r['method']) for r in rows]
    assert len(tset) == len(set(tset)), 'duplicate round-date-method'
    for k in C.ROUNDS:
        for m in C.METHODS:
            rr = [r for r in rows if r['round'] == k and r['method'] == m]
            assert len(rr) == C.NDAY, (k, m, len(rr))
            assert len({r['date'] for r in rr}) == C.NDAY
    return rows


def aggregate(rows):
    agg = {}
    for k in C.ROUNDS:
        for m in C.METHODS:
            rr = [r for r in rows if r['round'] == k and r['method'] == m]
            iso = sum(r['iso_total'] for r in rr)
            iso_d = sum(r['iso_dry'] for r in rr)
            iso_w = sum(r['iso_wet'] for r in rr)
            wet = sum(r['wet_total'] for r in rr)
            p_d = sum(r['paired_dry_total'] for r in rr)
            p_w = sum(r['paired_wet_total'] for r in rr)
            assert iso == iso_d + iso_w
            assert wet == p_d + p_w
            a = dict(
                round=k, method=m,
                iso_total=iso, iso_dry=iso_d, iso_wet=iso_w,
                wet_total=wet, paired_dry_total=p_d, paired_wet_total=p_w,
                iso_total_per_field=iso / NF, iso_dry_per_field=iso_d / NF,
                iso_wet_per_field=iso_w / NF, wet_per_field=wet / NF,
                paired_dry_per_field=p_d / NF, paired_wet_per_field=p_w / NF,
                vs=float(np.mean([r['vs'] for r in rr])),
                block=float(np.mean([r['block'] for r in rr])),
                iso_dry_rate_pct=100.0 * iso_d / p_d if p_d else float('nan'),
                iso_wet_rate_pct=100.0 * iso_w / p_w if p_w else float('nan'),
                iso_dry_share_pct=100.0 * iso_d / iso if iso else float('nan'),
                iso_wet_share_pct=100.0 * iso_w / iso if iso else float('nan'),
            )
            a['iso_rate_ratio'] = a['iso_dry_rate_pct'] / a['iso_wet_rate_pct']
            agg[(k, m)] = a
    imp_metrics = ['iso_total_per_field', 'iso_dry_per_field', 'iso_wet_per_field', 'vs', 'block']
    for k in C.ROUNDS:
        rnd = agg[(k, 'RND')]
        for m in C.METHODS:
            a = agg[(k, m)]
            for met in imp_metrics:
                a['imp_%s_pct' % met] = 100.0 * (rnd[met] - a[met]) / rnd[met]
    return agg


def write_csv(path, fieldnames, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def formal_refs():
    import config
    w = Path(config.WORK_DIR)
    t1 = list(csv.DictReader((w / 'per_field/table1.csv').open(encoding='utf-8-sig')))
    t2 = list(csv.DictReader((w / 'per_field/table2.csv').open(encoding='utf-8-sig')))
    v1 = {r['Template']: r for r in t1}
    v2 = {r['Metric']: r for r in t2}
    ref = {}
    col = {'Random': 'RND', 'Neighboring rainfall': 'NBR_shared', 'VPD': 'VPD'}
    rowmap = [
        ('Isolated wet cells per field - dry templates', 'iso_dry_per_field'),
        ('Isolated wet cells per field - wet templates', 'iso_wet_per_field'),
        ('Isolated wet cells per field - total', 'iso_total_per_field'),
        ('Variogram score (mm)', 'vs'),
        ('Block fair CRPS (mm)', 'block'),
    ]
    for label, met in rowmap:
        for cname, m in col.items():
            ref[(m, met)] = float(v2[label][cname])
        for cname, m in col.items():
            if m == 'RND':
                continue
            ref[(m, 'imp_%s_pct' % met)] = -float(v2[label][cname + ' change (%)'])
    ref[('RND', 'imp_iso_dry_per_field_pct')] = 0.0
    ref[('RND', 'imp_iso_wet_per_field_pct')] = 0.0
    ref[('RND', 'imp_iso_total_per_field_pct')] = 0.0
    ref[('RND', 'imp_vs_pct')] = 0.0
    ref[('RND', 'imp_block_pct')] = 0.0
    # table 1 Random-derived values
    ref[('RND', 'paired_dry_per_field')] = float(v1['Dry']['Wet forecasts per field'])
    ref[('RND', 'paired_wet_per_field')] = float(v1['Wet']['Wet forecasts per field'])
    ref[('RND', 'wet_per_field')] = float(v1['All']['Wet forecasts per field'])
    ref[('RND', 'iso_dry_rate_pct')] = float(v1['Dry']['Isolation rate (%)'])
    ref[('RND', 'iso_wet_rate_pct')] = float(v1['Wet']['Isolation rate (%)'])
    ref[('RND', 'iso_dry_share_pct')] = float(v1['Dry']['Isolated share (%)'])
    ref[('RND', 'iso_wet_share_pct')] = float(v1['Wet']['Isolated share (%)'])
    ref[('RND', 'iso_rate_ratio')] = (float(v1['Dry']['Isolation rate (%)']) /
                                      float(v1['Wet']['Isolation rate (%)']))
    return ref


def main():
    rows = read_days()
    agg = aggregate(rows)

    # 1) daily.csv
    dcols = ['round', 't', 'date', 'method', 'iso_total', 'iso_dry', 'iso_wet',
             'wet_total', 'paired_dry_total', 'paired_wet_total', 'vs', 'block']
    drows = []
    for r in rows:
        drows.append(r)
    drows.sort(key=lambda r: (r['round'], r['t'], C.METHODS.index(r['method'])))
    write_csv(C.DEST / 'daily.csv', dcols, drows)

    # 2) by_seed.csv
    bcols = ['round', 'method', 'iso_total', 'iso_dry', 'iso_wet', 'wet_total',
             'paired_dry_total', 'paired_wet_total',
             'iso_total_per_field', 'iso_dry_per_field', 'iso_wet_per_field',
             'wet_per_field', 'paired_dry_per_field', 'paired_wet_per_field',
             'vs', 'block', 'iso_dry_rate_pct', 'iso_wet_rate_pct', 'iso_rate_ratio',
             'iso_dry_share_pct', 'iso_wet_share_pct',
             'imp_iso_total_per_field_pct', 'imp_iso_dry_per_field_pct',
             'imp_iso_wet_per_field_pct', 'imp_vs_pct', 'imp_block_pct']
    brows = [agg[(k, m)] for k in C.ROUNDS for m in C.METHODS]
    write_csv(C.DEST / 'by_seed.csv', bcols, brows)

    # 3) summary.csv (k=0 baseline, 10-round stats)
    ref = formal_refs()
    metrics = [c for c in bcols if c not in ('round', 'method')]
    srows = []
    for met in metrics:
        for m in C.METHODS:
            vals = np.array([agg[(k, m)][met] for k in range(1, 11)], float)
            base = agg[(0, m)][met]
            fv = ref.get((m, met))
            srows.append(dict(
                metric=met, method=m, baseline_k0=base,
                formal_reference=('' if fv is None else fv),
                baseline_minus_formal=('' if fv is None else base - fv),
                mean10=float(vals.mean()), std10=float(vals.std(ddof=1)),
                min10=float(vals.min()), max10=float(vals.max()),
                mean10_minus_baseline=float(vals.mean() - base),
                mean10_bias_pct_vs_baseline=float(100.0 * (vals.mean() - base) / base) if base else 0.0,
            ))
    scols = ['metric', 'method', 'baseline_k0', 'formal_reference', 'baseline_minus_formal',
             'mean10', 'std10', 'min10', 'max10', 'mean10_minus_baseline',
             'mean10_bias_pct_vs_baseline']

    # 4) paired_nbr.csv
    pcols = ['round',
             'nbr_shared_iso_total_pf', 'nbr_independent_iso_total_pf', 'd_iso_total_pf',
             'nbr_shared_iso_dry_pf', 'nbr_independent_iso_dry_pf', 'd_iso_dry_pf',
             'nbr_shared_iso_wet_pf', 'nbr_independent_iso_wet_pf', 'd_iso_wet_pf',
             'nbr_shared_vs', 'nbr_independent_vs', 'd_vs',
             'nbr_shared_block', 'nbr_independent_block', 'd_block',
             'imp_shared_iso_total_pct', 'imp_ind_iso_total_pct', 'd_imp_iso_total_pp',
             'imp_shared_iso_dry_pct', 'imp_ind_iso_dry_pct', 'd_imp_iso_dry_pp',
             'imp_shared_iso_wet_pct', 'imp_ind_iso_wet_pct', 'd_imp_iso_wet_pp',
             'imp_shared_vs_pct', 'imp_ind_vs_pct', 'd_imp_vs_pp',
             'imp_shared_block_pct', 'imp_ind_block_pct', 'd_imp_block_pp',
             'vpd_minus_nbr_ind_iso_total_pp', 'vpd_minus_nbr_ind_iso_dry_pp',
             'vpd_minus_nbr_ind_iso_wet_pp', 'vpd_minus_nbr_ind_vs_pp',
             'vpd_minus_nbr_ind_block_pp',
             'vpd_minus_nbr_shared_iso_total_pp', 'vpd_minus_nbr_shared_block_pp']
    prows = []
    for k in C.ROUNDS:
        s, i, v = agg[(k, 'NBR_shared')], agg[(k, 'NBR_independent')], agg[(k, 'VPD')]
        r = dict(round=k)
        for tag, m, pre in [('shared', s, 'nbr_shared'), ('ind', i, 'nbr_independent')]:
            r['%s_iso_total_pf' % pre] = m['iso_total_per_field']
            r['%s_iso_dry_pf' % pre] = m['iso_dry_per_field']
            r['%s_iso_wet_pf' % pre] = m['iso_wet_per_field']
            r['%s_vs' % pre] = m['vs']
            r['%s_block' % pre] = m['block']
            r['imp_%s_iso_total_pct' % tag] = m['imp_iso_total_per_field_pct']
            r['imp_%s_iso_dry_pct' % tag] = m['imp_iso_dry_per_field_pct']
            r['imp_%s_iso_wet_pct' % tag] = m['imp_iso_wet_per_field_pct']
            r['imp_%s_vs_pct' % tag] = m['imp_vs_pct']
            r['imp_%s_block_pct' % tag] = m['imp_block_pct']
        for tag in ('iso_total', 'iso_dry', 'iso_wet', 'vs', 'block'):
            r['d_%s_pf' % tag] = (i['%s_per_field' % tag] - s['%s_per_field' % tag]) if tag.startswith('iso') else None
        r['d_iso_total_pf'] = i['iso_total_per_field'] - s['iso_total_per_field']
        r['d_iso_dry_pf'] = i['iso_dry_per_field'] - s['iso_dry_per_field']
        r['d_iso_wet_pf'] = i['iso_wet_per_field'] - s['iso_wet_per_field']
        r['d_vs'] = i['vs'] - s['vs']
        r['d_block'] = i['block'] - s['block']
        for tag in ('iso_total', 'iso_dry', 'iso_wet', 'vs', 'block'):
            r['d_imp_%s_pp' % tag] = (i['imp_%s_per_field_pct' % tag] - s['imp_%s_per_field_pct' % tag]) \
                if tag.startswith('iso') else (i['imp_%s_pct' % tag] - s['imp_%s_pct' % tag])
        for tag in ('iso_total', 'iso_dry', 'iso_wet', 'vs', 'block'):
            vi = v['imp_%s_per_field_pct' % tag] if tag.startswith('iso') else v['imp_%s_pct' % tag]
            ii = i['imp_%s_per_field_pct' % tag] if tag.startswith('iso') else i['imp_%s_pct' % tag]
            si = s['imp_%s_per_field_pct' % tag] if tag.startswith('iso') else s['imp_%s_pct' % tag]
            r['vpd_minus_nbr_ind_%s_pp' % tag] = vi - ii
            if tag in ('iso_total', 'block'):
                r['vpd_minus_nbr_shared_%s_pp' % tag] = vi - si
        prows.append(r)
    write_csv(C.DEST / 'paired_nbr.csv', pcols, prows)

    # paired summary stats across the 10 rounds k=1..10
    dmetrics = ['d_iso_total_pf', 'd_iso_dry_pf', 'd_iso_wet_pf', 'd_vs', 'd_block',
                'd_imp_iso_total_pp', 'd_imp_iso_dry_pp', 'd_imp_iso_wet_pp',
                'd_imp_vs_pp', 'd_imp_block_pp',
                'vpd_minus_nbr_ind_iso_total_pp', 'vpd_minus_nbr_ind_iso_dry_pp',
                'vpd_minus_nbr_ind_iso_wet_pp', 'vpd_minus_nbr_ind_vs_pp',
                'vpd_minus_nbr_ind_block_pp']
    for tag, label in [('d_', 'NBR_independent - NBR_shared'),
                       ('vpd_minus_nbr_ind_', 'VPD - NBR_independent')]:
        for met in [x for x in dmetrics if x.startswith(tag)]:
            vals = np.array([prows[k][met] for k in range(1, 11)], float)
            base = float(prows[0][met])
            srows.append(dict(metric=met, method=label, baseline_k0=base,
                              formal_reference='', baseline_minus_formal='',
                              mean10=float(vals.mean()), std10=float(vals.std(ddof=1)),
                              min10=float(vals.min()), max10=float(vals.max()),
                              mean10_minus_baseline=float(vals.mean() - base),
                              mean10_bias_pct_vs_baseline=''))
    write_csv(C.DEST / 'summary.csv', scols, srows)

    # 5) rankings.csv and rank_reversals.csv
    groups = {
        'four': ['RND', 'NBR_shared', 'NBR_independent', 'VPD'],
        'three_new': ['RND', 'NBR_independent', 'VPD'],
        'three_old': ['RND', 'NBR_shared', 'VPD'],
    }
    rank_metrics = ['iso_total_per_field', 'iso_dry_per_field', 'iso_wet_per_field', 'vs', 'block']
    rk = []
    rev = []
    for met in rank_metrics:
        for gname, ms in groups.items():
            base_order = sorted(ms, key=lambda m: agg[(0, m)][met])
            for k in C.ROUNDS:
                order = sorted(ms, key=lambda m: agg[(k, m)][met])
                row = dict(metric=met, group=gname, round=k,
                           order=' < '.join(order),
                           values='; '.join('%s=%.12g' % (m, agg[(k, m)][met]) for m in order))
                for m in ms:
                    row['rank_' + m] = order.index(m) + 1
                rk.append(row)
            for ii in range(len(ms)):
                for jj in range(ii + 1, len(ms)):
                    a, b = ms[ii], ms[jj]
                    base_sign = np.sign(agg[(0, a)][met] - agg[(0, b)][met])
                    bad = [k for k in range(1, 11)
                           if np.sign(agg[(k, a)][met] - agg[(k, b)][met]) != base_sign]
                    rev.append(dict(metric=met, group=gname, pair='%s vs %s' % (a, b),
                                    baseline_order='%s < %s' % (a, b) if base_sign < 0 else '%s < %s' % (b, a),
                                    reversals_10=len(bad), rounds=','.join(map(str, bad))))
    rkcols = ['metric', 'group', 'round', 'order', 'values',
              'rank_RND', 'rank_NBR_shared', 'rank_NBR_independent', 'rank_VPD']
    write_csv(C.DEST / 'rankings.csv', rkcols, rk)
    write_csv(C.DEST / 'rank_reversals.csv',
              ['metric', 'group', 'pair', 'baseline_order', 'reversals_10', 'rounds'], rev)

    # 6) seeds.json
    dll_sha = hashlib.sha256(C.DLL.read_bytes()).hexdigest()
    seeds = dict(
        settings=C.SETTINGS, settings_hash=C.HASH, dll_sha256=dll_sha,
        environment=dict(python=sys.version.split()[0], numpy=np.__version__,
                         scipy=__import__('scipy').__version__,
                         platform=sys.platform,
                         compiler=__import__('os').environ.get('CC','cc')),
        baseline_definition=dict(
            k=0, U='default_rng(12345+t).random((50,N))', W='draw(0,t,1)'),
        round_streams={str(k): dict(stream_0='default_rng(SeedSequence([20261222,%d,t,0])).random((50,N))' % k,
                                    stream_1='default_rng(SeedSequence([20261222,%d,t,1])).random((50,N))' % k)
                       for k in range(0, 11)},
        metrics=dict(
            iso_total='national count of isolated wet member-cells (forecast > 0 mm, no valid wet land neighbour among 8); per field divides by 731 x 50 = 36550',
            iso_dry='isolated wet member-cells paired with a dry template (template rainfall = 0)',
            iso_wet='isolated wet member-cells paired with a wet template (template rainfall > 0)',
            vs='variogram score p=0.5 over all adjacent land pairs including diagonal, one weight per pair; daily mean over 731 days',
            block='fair CRPS of 1-degree block means, 20x20 non-overlapping, >=90% land, 635 blocks; daily mean over 731 days',
            improvement='100*(Random - method)/Random within the same round; positive = improvement'),
        commands=[
            'cc -O3 -march=native -shared diagnostics/tie_seed.c -o work/tie_seed_sensitivity/tie_seed.dll',
            'python diagnostics/tie_seed_run.py --day0',
            'NPROC=6 python diagnostics/tie_seed_run.py',
            'python diagnostics/tie_seed_summarize.py',
            'python diagnostics/tie_seed_verify.py',
        ],
        n_rows={name: sum(1 for _ in open(C.DEST / name, encoding='utf-8')) - 1
                for name in ('daily.csv', 'by_seed.csv', 'summary.csv', 'paired_nbr.csv',
                             'rankings.csv', 'rank_reversals.csv')},
    )
    C.write_json(C.DEST / 'seeds.json', seeds)
    print('summarized', len(rows), 'daily rows;', len(brows), 'by_seed rows;',
          len(srows), 'summary rows')


if __name__ == '__main__':
    main()
