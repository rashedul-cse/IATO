"""Cluster-aware interval estimation for rare-event rates, with runs as clusters.

For a set of runs with event counts k_r and task counts n_r, the pooled rate is the ratio
estimator p = sum_r k_r / sum_r n_r.  Tasks within a run are correlated (shared topology,
threats and an evolving trust estimate), so binomial intervals that treat tasks as
independent are too narrow.  We therefore report:

  * a cluster bootstrap percentile interval (runs resampled with replacement), which makes no
    independence assumption but cannot extrapolate beyond the observed runs; and
  * a design-effect-adjusted Clopper-Pearson interval, using the cluster-robust (linearized)
    variance of the ratio estimator to compute
        DEFF = Var_cluster(p) / [p(1-p)/N],
    and evaluating Clopper-Pearson at the effective counts (k/DEFF, N/DEFF).

We report the wider of the two limits.  When no run records an event, neither the bootstrap
nor DEFF is estimable; we then report the rule-of-three upper limit 3/N inflated by a
fallback design effect taken from configurations of the same scheme that do have events.
"""
import numpy as np
from scipy import stats


def cluster_stats(k, n, boot=20000, seed=0, deff_fallback=None, alpha=0.05):
    """k, n: per-run event and task counts. Returns a dict with the pooled rate and limits."""
    k = np.asarray(k, float); n = np.asarray(n, float)
    R = len(k); N = n.sum(); K = k.sum()
    p = K / N if N > 0 else 0.0
    out = dict(p=p, k=int(K), n=int(N), R=R, runs_with_events=int((k > 0).sum()))
    # cluster-robust (linearized) variance of the ratio estimator
    if R > 1:
        resid = k - p * n
        var_cl = R / (R - 1) * (resid ** 2).sum() / N ** 2
    else:
        var_cl = np.nan
    var_bin = p * (1 - p) / N if 0 < p < 1 else np.nan
    deff = var_cl / var_bin if (var_bin and var_bin > 0 and np.isfinite(var_cl)) else np.nan
    out['deff'] = deff
    # cluster bootstrap percentile interval
    if K > 0 and R > 1:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, R, size=(boot, R))
        ps = k[idx].sum(1) / n[idx].sum(1)
        out['boot_lo'], out['boot_hi'] = np.percentile(ps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    else:
        out['boot_lo'] = out['boot_hi'] = np.nan
    # design-effect-adjusted Clopper-Pearson
    d = deff if (np.isfinite(deff) and deff > 1) else (deff_fallback if K == 0 and deff_fallback else 1.0)
    d = max(d, 1.0)
    out['deff_used'] = d
    ke, ne = K / d, N / d
    lo = 0.0 if ke <= 0 else stats.beta.ppf(alpha / 2, ke, ne - ke + 1)
    hi = 1.0 if ke >= ne else stats.beta.ppf(1 - alpha / 2, ke + 1, ne - ke)
    out['cp_lo'], out['cp_hi'] = lo, hi
    # reported interval: the wider of the two
    out['lo'] = np.nanmin([out['boot_lo'], lo]) if K > 0 else 0.0
    out['hi'] = np.nanmax([out['boot_hi'], hi])
    return out


def fmt(s, pct=True):
    m = 100 if pct else 1
    if s['k'] == 0:
        return f"0 (<={m*s['hi']:.3f})"
    return f"{m*s['p']:.3f} [{m*s['lo']:.3f}, {m*s['hi']:.3f}] (k={s['k']}, {s['runs_with_events']}/{s['R']} runs)"
