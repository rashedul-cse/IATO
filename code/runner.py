import numpy as np, time
from iato import *


def run_episode(seed, N, P, schemes, T_slots, theta_sched=None, beta_true=None, trust_cfgs=None, log_trust=False):
    """One run; common random numbers for topology, channels and tasks across schemes.
    Returns per-scheme averages together with raw event counts."""
    rng_env = np.random.default_rng(seed)
    dnn = get_model(P['model'], P.get('bias_max'))
    topo = make_topology(rng_env, N, P)
    beta_true = P['beta'] if beta_true is None else beta_true
    names = list(schemes)
    trusts = {}
    for nm in names:
        cfg = (trust_cfgs or {}).get(nm, {})
        trusts[nm] = Trust(P['M'], cfg.get('a0', P['a0']), cfg.get('b0', P['b0']),
                           cfg.get('forget', P['forget']), cfg.get('z', P['z']))
    rngs = {nm: np.random.default_rng(seed * 1000 + 17 + h) for h, nm in enumerate(names)}
    K = len(P['XI']); S = len(dnn['flops'])
    acc = {nm: dict(T=0., E=0., cost=0., corr=0, met=0, det=0, n=0, time=0., rounds=0., nslot=0,
                    local=0, lvl=np.zeros(K), partial=0, crit_local=0, crit_n=0, mode_tr=0, mode_rx=0,
                    corr_slot=[], corr_crit=0, corr_norm=0, lvl_crit=np.zeros(K), lvl_norm=np.zeros(K),
                    share=[], split_hist=np.zeros(S + 1)) for nm in names}
    tlog = {nm: [] for nm in names}
    for t in range(T_slots):
        st = slot_state(rng_env, topo, P)
        theta = topo['theta'] if theta_sched is None else theta_sched(t, topo)
        for nm in names:
            scheme = nm.split(':')[0]
            if log_trust:
                mean, lcb = trusts[nm].estimates(); tlog[nm].append((mean.copy(), lcb.copy()))
            dec = decide(scheme, topo, st, P, dnn, trusts[nm])
            res = execute(dec, topo, st, P, rngs[nm], theta, beta_true)
            if scheme in LEARNING:
                trusts[nm].update(res['evA'], res['evB'])
            a = acc[nm]; x = dec['x']; k = dec['kidx'][x]; s = dec['sidx'][x]; off = x > 0
            crit = topo['crit']
            a['T'] += res['T'].sum(); a['E'] += res['E'].sum(); a['cost'] += res['cost'].sum()
            a['corr'] += int(res['corrupt'].sum()); a['met'] += int(res['met'].sum()); a['det'] += int(res['detected'].sum())
            a['n'] += N; a['time'] += dec['time']; a['rounds'] += dec['rounds']; a['nslot'] += 1
            a['local'] += int((~off).sum()); a['partial'] += int((off & (s > 0)).sum())
            a['mode_tr'] += int((off & (P['MODE'][k] == 1)).sum()); a['mode_rx'] += int((off & (P['MODE'][k] == 2)).sum())
            for kk in range(K):
                a['lvl'][kk] += (off & (k == kk)).sum()
                a['lvl_crit'][kk] += (off & (k == kk) & crit).sum()
                a['lvl_norm'][kk] += (off & (k == kk) & ~crit).sum()
            a['split_hist'] += np.bincount(np.where(off, s, S), minlength=S + 1)
            a['crit_local'] += int(((~off) & crit).sum()); a['crit_n'] += int(crit.sum())
            a['corr_slot'].append(res['corrupt'].mean())
            a['corr_crit'] += int((res['corrupt'] & crit).sum()); a['corr_norm'] += int((res['corrupt'] & ~crit).sum())
            srv = dec['srv'][x]
            a['share'].append(np.bincount(srv[off], minlength=P['M']) if off.any() else np.zeros(P['M']))
    out = {}
    for nm in names:
        a = acc[nm]; n = a['n']; cn = max(a['crit_n'], 1); nn = max(n - a['crit_n'], 1)
        out[nm] = dict(T=a['T'] / n, E=a['E'] / n, cost=a['cost'] / n, corr=a['corr'] / n, met=a['met'] / n,
                       det=a['det'] / n, time=a['time'] / a['nslot'], rounds=a['rounds'] / a['nslot'],
                       local=a['local'] / n, lvl=a['lvl'] / n, partial=a['partial'] / n,
                       mode_tr=a['mode_tr'] / n, mode_rx=a['mode_rx'] / n, split_hist=a['split_hist'] / n,
                       crit_local=a['crit_local'] / cn, lvl_crit=a['lvl_crit'] / cn, lvl_norm=a['lvl_norm'] / nn,
                       corr_crit=a['corr_crit'] / cn, corr_norm=a['corr_norm'] / nn,
                       n_tasks=n, n_crit=a['crit_n'], k_corr=a['corr'], k_crit=a['corr_crit'], k_norm=a['corr_norm'],
                       corr_slot=np.array(a['corr_slot']), share=np.array(a['share']))
    return out, topo, tlog
