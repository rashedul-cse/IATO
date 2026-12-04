"""Recompute the headline numbers of the manuscript from the CSV dataset alone.

Usage:  python verify_results.py [path/to/data]

Requires only numpy and scipy (no simulator run).  Prints each claim next to the value
recomputed from data/runs.csv, data/onoff_timeseries.csv and data/solver_*.csv, so that a
reader can check the tables and figures without re-running the simulation.
"""
import csv, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
DEFF_FALLBACK = 2.0


def read(name):
    with open(os.path.join(DATA, name), newline='') as f:
        return list(csv.DictReader(f))


def num(x, default=np.nan):
    return float(x) if x not in ('', None) else default


def sel(rows, **kw):
    return [r for r in rows if all(r[k] == str(v) for k, v in kw.items())]


def mean_ci(vals):
    v = np.asarray(vals, float); n = len(v)
    if n < 2:
        return v.mean(), 0.0
    return v.mean(), stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)


def cluster_interval(k, n, boot=20000, seed=0):
    """Pooled rate with the wider of a cluster bootstrap and a design-effect-adjusted
    Clopper-Pearson interval; runs are the clusters (Section VI-A of the manuscript)."""
    k = np.asarray(k, float); n = np.asarray(n, float)
    N, K, R = n.sum(), k.sum(), len(k)
    p = K / N if N else 0.0
    var_cl = R / (R - 1) * (((k - p * n) ** 2).sum()) / N ** 2 if R > 1 else np.nan
    var_bin = p * (1 - p) / N if 0 < p < 1 else np.nan
    deff = var_cl / var_bin if (var_bin and var_bin > 0) else np.nan
    if K > 0 and R > 1:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, R, size=(boot, R))
        ps = k[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
        blo, bhi = np.percentile(ps, [2.5, 97.5])
    else:
        blo = bhi = np.nan
    d = max(deff if np.isfinite(deff) and deff > 1 else (DEFF_FALLBACK if K == 0 else 1.0), 1.0)
    ke, ne = K / d, N / d
    clo = 0.0 if ke <= 0 else stats.beta.ppf(0.025, ke, ne - ke + 1)
    chi = 1.0 if ke >= ne else stats.beta.ppf(0.975, ke + 1, ne - ke)
    lo = 0.0 if K == 0 else np.nanmin([blo, clo])
    return p, lo, np.nanmax([bhi, chi]), int(K), int(N)


def corruption(rows, scheme, kind='crit'):
    rs = sel(rows, scheme=scheme)
    if kind == 'crit':
        k = [num(r['k_crit'], 0) for r in rs if r['n_crit'] not in ('', '0')]
        n = [num(r['n_crit'], 0) for r in rs if r['n_crit'] not in ('', '0')]
    else:
        k = [num(r['k_norm'], 0) for r in rs]
        n = [num(r['n_tasks']) - num(r['n_crit']) for r in rs]
    return cluster_interval(k, n)


def cost(rows, scheme):
    return mean_ci([num(r['cost']) for r in sel(rows, scheme=scheme)])


def main():
    runs = read('runs.csv')
    A = {c: [r for r in runs if r['experiment'] == 'A' and r['config'] == c] for c in ['10', '20', '30', '40', '50', '60']}
    print('== Table VI / Fig. 3: main sweep (16 runs per point) ==')
    print(f"{'N':>3} {'IATO':>8} {'BIN':>8} {'GR':>8} {'TRUST':>8} {'TU-IA':>8} {'MAXP':>8} {'LC':>8}   IATO critical corruption")
    rel = defaultdict(list)
    for N, rows in A.items():
        c = {s: cost(rows, s)[0] for s in ['IATO', 'IATO-BIN', 'IATO-GR', 'TRUST-TH', 'TU-IA', 'MAX-PROT', 'LC']}
        p, lo, hi, k, n = corruption(rows, 'IATO')
        print(f"{N:>3} " + ' '.join(f"{c[s]:8.3f}" for s in ['IATO', 'IATO-BIN', 'IATO-GR', 'TRUST-TH', 'TU-IA', 'MAX-PROT', 'LC'])
              + f"   {p:.2e} [{lo:.2e}, {hi:.2e}] (k={k}, n={n})")
        rel['TU-IA'].append(1 - c['IATO'] / c['TU-IA']); rel['IATO-BIN'].append(1 - c['IATO'] / c['IATO-BIN'])
        rel['LC'].append(1 - c['IATO'] / c['LC']); rel['MAX-PROT'].append(1 - c['IATO'] / c['MAX-PROT'])
        rel['TRUST-TH'].append(1 - c['TRUST-TH'] / c['IATO']); rel['IATO-GR'].append(c['IATO-GR'] / c['IATO'] - 1)
    for k_, v in rel.items():
        lab = 'TRUST-TH cheaper than IATO by' if k_ == 'TRUST-TH' else ('IATO-GR more expensive by' if k_ == 'IATO-GR' else f'IATO cheaper than {k_} by')
        print(f'  claim: {lab} {100*min(v):.1f}-{100*max(v):.1f}%')
    kk = [num(r['k_crit'], 0) for r in runs if r['experiment'] == 'A' and r['scheme'] == 'IATO' and r['n_crit'] not in ('', '0')]
    nn = [num(r['n_crit']) for r in runs if r['experiment'] == 'A' and r['scheme'] == 'IATO' and r['n_crit'] not in ('', '0')]
    print(f'  claim: {int(sum(kk))} corrupted critical results among {int(sum(nn))} critical tasks')

    print('\n== Table VII: trust-threshold baseline sensitivity (6 runs) ==')
    for cfg in ['0.85-2', '0.85-5', '0.9-2', '0.9-5', '0.95-2', '0.95-5']:
        rows = [r for r in runs if r['experiment'] == 'T' and r['config'] == cfg]
        if not rows:
            continue
        m, ci = cost(rows, 'TRUST-TH'); p, lo, hi, k, n = corruption(rows, 'TRUST-TH')
        met = np.mean([num(r['met']) for r in rows]); loc = np.mean([num(r['local']) for r in rows])
        flag = 'VIOLATES' if lo > 1e-3 else ('compliant' if hi < 1e-3 else 'inconclusive')
        print(f'  theta_th={cfg.split("-")[0]:>4} m={cfg.split("-")[1]}: cost {m:.3f}+-{ci:.3f}  met {100*met:4.1f}%  local {100*loc:5.1f}%  '
              f'critical {100*p:.3f}% [{100*lo:.3f}, {100*hi:.3f}] -> {flag}')
    ref = [r for r in runs if r['experiment'] == 'A' and r['config'] == '40']
    m, ci = cost(ref, 'IATO'); p, lo, hi, k, n = corruption(ref, 'IATO')
    print(f'  IATO reference (N=40): cost {m:.3f}+-{ci:.3f}, met {100*np.mean([num(r["met"]) for r in sel(ref, scheme="IATO")]):.1f}%, '
          f'critical {100*p:.4f}% [{100*lo:.3f}, {100*hi:.3f}]')

    print('\n== Fig. 6 / Section VI-H: bandwidth (12 runs) ==')
    for cfg in ['0.25', '0.5', '1.0', '2.0', '4.0']:
        rows = [r for r in runs if r['experiment'] == 'W' and r['config'] == cfg]
        m = cost(rows, 'IATO')[0]
        tr = np.mean([num(r['mode_tr']) for r in sel(rows, scheme='IATO')])
        loc = np.mean([num(r['local']) for r in sel(rows, scheme='IATO')])
        p, lo, hi, k, n = corruption(rows, 'IATO')
        print(f'  W={cfg:>4} MHz: IATO cost {m:.3f}  trace mode {100*tr:5.1f}%  local {100*loc:5.1f}%  critical {p:.2e} (k={k}) upper {hi:.2e}')
    pess = [r for r in runs if r['experiment'] == 'P']
    if pess:
        base = [r for r in runs if r['experiment'] == 'W' and r['config'] == '4.0']
        for s in ['IATO', 'MAX-PROT']:
            print(f'  int32-bias vs default at 4 MHz, {s}: cost {cost(pess, s)[0]:.3f} vs {cost(base, s)[0]:.3f}, '
                  f'trace mode {100*np.mean([num(r["mode_tr"]) for r in sel(pess, scheme=s)]):.1f}% vs '
                  f'{100*np.mean([num(r["mode_tr"]) for r in sel(base, scheme=s)]):.1f}%')

    print('\n== Section VI-K: robustness to stealthier attackers (6 runs) ==')
    for cfg in ['0.1', '0.25', '0.5', '0.75', '1.0']:
        rows = [r for r in runs if r['experiment'] == 'H' and r['config'] == cfg]
        pc = corruption(rows, 'IATO'); pn = corruption(rows, 'IATO', 'norm')
        print(f'  beta_true={cfg:>4}: IATO critical {100*pc[0]:.3f}% [{100*pc[1]:.3f}, {100*pc[2]:.3f}], '
              f'normal {100*pn[0]:.3f}% [{100*pn[1]:.3f}, {100*pn[2]:.3f}], cost {cost(rows, "IATO")[0]:.3f}')

    print('\n== Fig. 4: on-off attack (10 runs) ==')
    ts = read('onoff_timeseries.csv')
    by = defaultdict(lambda: defaultdict(list))
    for r in ts:
        by[r['scheme']][int(r['slot'])].append(r)
    for scheme in ['IATO:l0.95', 'IATO:l1.0', 'TRUST-TH']:
        slots = by[scheme]
        lower = np.array([np.mean([num(x['lower_trust_onoff_server']) for x in slots[t]]) for t in sorted(slots)])
        corr = np.array([np.mean([num(x['corruption_rate_slot']) for x in slots[t]]) for t in sorted(slots)])
        share = np.array([np.mean([num(x['offload_share_onoff_server']) for x in slots[t]]) for t in sorted(slots)])
        ma = np.convolve(corr, np.ones(10) / 10, mode='valid')
        after = np.where(lower[200:] < 0.9)[0]
        print(f'  {scheme:<11} lower estimate <0.9 after {after[0] if len(after) else "never"} slots, '
              f'peak 10-slot corruption {100*ma.max():.2f}%, post-switch mean {100*corr[200:].mean():.2f}%, '
              f'share before {100*share[150:200].mean():.1f}% -> last 100 slots {100*share[300:].mean():.1f}%')

    print('\n== Table V: solver optimality gap ==')
    g = read('solver_gap.csv')
    for m in ['BR', 'GR', 'R1', 'R4', 'R8']:
        v = np.array([num(r['relative_gap']) for r in g if r['method'] == m])
        print(f'  {m:<3} mean {100*v.mean():5.2f}%  p95 {100*np.percentile(v,95):6.2f}%  max {100*v.max():6.1f}%  '
              f'optimal in {100*np.mean(v < 1e-9):5.1f}% of {len(v)} instances')
    rt = read('solver_runtime.csv')
    for m in ['GR', 'R1', 'R4']:
        vals = {int(r['n_sensors']): [] for r in rt}
        for r in rt:
            if r['method'] == m:
                vals[int(r['n_sensors'])].append(num(r['runtime_s']))
        print(f'  {m:<3} runtime ms: ' + ', '.join(f'N={n}: {1e3*np.mean(v):.1f}' for n, v in sorted(vals.items())))


if __name__ == '__main__':
    main()
