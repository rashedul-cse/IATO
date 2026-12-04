"""Resumable experiment runner for the revised evaluation. Each job writes results/parts/<name>.pkl."""
import sys, os, time, pickle
import numpy as np
from iato import *
from runner import run_episode

os.makedirs('results/parts', exist_ok=True)
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
only = sys.argv[2:]
T0 = time.time()


def save(obj, path):
    tmp = path + '.tmp'
    pickle.dump(obj, open(tmp, 'wb')); os.replace(tmp, path)


def onoff_factory(t_switch):
    def sched(t, topo):
        th = topo['theta'].copy()
        if t >= t_switch:
            j = int(np.argsort(np.where(topo['mal'], -1, topo['theta']))[-1]); th[j] = 0.7
        return th
    return sched


def strip(out):
    for nm in out:
        out[nm].pop('share', None); out[nm].pop('corr_slot', None)
    return out


ALL = SCHEMES
NOGR = [s for s in SCHEMES if s != 'IATO-GR']
SENS = ['IATO', 'IATO-BIN', 'TRUST-TH', 'TU-IA', 'MAX-PROT', 'LC']
SENS_CFG = {
    'default': {},
    'eps1e-4': dict(eps_crit=1e-4), 'eps1e-2': dict(eps_crit=1e-2),
    'psi10': dict(psi_crit=10.0), 'psi250': dict(psi_crit=250.0),
    'F10': dict(F=10e9), 'F50': dict(F=50e9),
    'B4-8': dict(b_range=(4, 8)), 'B16-32': dict(b_range=(16, 32)),
    'prior1-1': dict(a0=1.0, b0=1.0), 'prior19-1': dict(a0=19.0, b0=1.0),
}

jobs = []
for N in [10, 20, 30, 40, 50, 60]:
    for seed in range(16):
        jobs.append(('A', f'A_{N}_{seed}', (N, seed)))
for W in [0.25, 0.5, 1.0, 2.0, 4.0]:
    for seed in range(12):
        jobs.append(('W', f'W_{W}_{seed}', (W, seed)))
for key in SENS_CFG:
    for seed in range(6):
        jobs.append(('S', f'S_{key}_{seed}', (key, seed)))
for W in [0.5, 1.0, 2.0, 4.0]:
    for seed in range(6):
        jobs.append(('M', f'M_{W}_{seed}', (W, seed)))
for mf in [0.0, 0.2, 0.4, 0.6, 0.8]:
    for seed in range(8):
        jobs.append(('B', f'B_{mf}_{seed}', (mf, seed)))
for seed in range(10):
    jobs.append(('C', f'C_{seed}', seed))
for N in [10, 20, 40, 60]:
    for seed in range(6):
        jobs.append(('X', f'X_{N}_{seed}', (N, seed)))
for bt in [0.1, 0.25, 0.5, 0.75, 1.0]:
    for seed in range(6):
        jobs.append(('H', f'H_{bt}_{seed}', (bt, seed)))
for th in [0.85, 0.90, 0.95]:
    for mm in [2, 5]:
        for seed in range(6):
            jobs.append(('T', f'T_{th}-{mm}_{seed}', (th, mm, seed)))
for seed in range(6):
    jobs.append(('P', f'P_4.0_{seed}', seed))
for label in ['static', 'onoff']:
    for seed in range(5):
        jobs.append(('D', f'D_{label}_{seed}', (label, seed)))

done = 0
for exp, name, arg in jobs:
    if only and exp not in only:
        continue
    path = f'results/parts/{name}.pkl'
    if os.path.exists(path):
        continue
    if time.time() - T0 > budget:
        break
    t1 = time.time()
    P = default_params()
    if exp == 'A':
        N, seed = arg
        out, _, _ = run_episode(seed, N, P, ALL, 150); save(strip(out), path)
    elif exp == 'W':
        W, seed = arg; P['W_up'] = P['W_dn'] = W * 1e6
        out, _, _ = run_episode(seed, 40, P, NOGR, 150); save(strip(out), path)
    elif exp == 'S':
        key, seed = arg; P.update(SENS_CFG[key])
        out, _, _ = run_episode(seed, 40, P, SENS, 150); save(strip(out), path)
    elif exp == 'M':
        W, seed = arg; P['model'] = 'mobilesep'; P['W_up'] = P['W_dn'] = W * 1e6
        out, _, _ = run_episode(seed, 40, P, NOGR, 150); save(strip(out), path)
    elif exp == 'B':
        mf, seed = arg; P['mal_frac'] = mf
        out, _, _ = run_episode(seed, 40, P, NOGR, 150); save(strip(out), path)
    elif exp == 'X':   # shared system bandwidth of 40 MHz split equally among the N sensors
        N, seed = arg; P['W_share'] = 40e6
        out, _, _ = run_episode(seed, N, P, NOGR, 150); save(strip(out), path)
    elif exp == 'C':
        P['mal_frac'] = 0.2; T = 400; ts = 200
        cfgs = {'IATO:l0.95': dict(forget=0.95, z=1.0), 'IATO:l1.0': dict(forget=1.0, z=1.0), 'TRUST-TH': {}}
        out, topo, tlog = run_episode(arg, 40, P, list(cfgs), T, theta_sched=onoff_factory(ts), trust_cfgs=cfgs, log_trust=True)
        j_on = int(np.argsort(np.where(topo['mal'], -1, topo['theta']))[-1])
        j_mal = int(np.where(topo['mal'])[0][0])
        j_h = [j for j in range(P['M']) if (not topo['mal'][j]) and j != j_on][0]
        rec = dict(T=T, t_switch=ts, j_on=j_on, j_mal=j_mal, j_h=j_h, theta=topo['theta'])
        for nm in cfgs:
            m = np.array([a for a, b in tlog[nm]]); l = np.array([b for a, b in tlog[nm]])
            rec[nm] = dict(mean=m, lcb=l, share=out[nm]['share'] / 40.0, corr=out[nm]['corr_slot'],
                           cost=out[nm]['cost'], corr_tot=out[nm]['corr'], k_corr=out[nm]['k_corr'], n_tasks=out[nm]['n_tasks'],
                           corr_crit=out[nm]['corr_crit'], met=out[nm]['met'])
        save(rec, path)
    elif exp == 'H':
        bt, seed = arg
        out, _, _ = run_episode(seed, 40, P, ['IATO', 'TRUST-TH', 'TU-IA', 'MAX-PROT'], 150, beta_true=bt); save(strip(out), path)
    elif exp == 'T':
        th, mm, seed = arg; P['theta_th'] = th; P['th_m'] = mm
        out, _, _ = run_episode(seed, 40, P, ['TRUST-TH'], 150); save(strip(out), path)
    elif exp == 'P':   # pessimistic int32-bias accumulator widths, wide sub-channels
        P['bias_max'] = 2 ** 31 - 1; P['W_up'] = P['W_dn'] = 4e6
        out, _, _ = run_episode(arg, 40, P, ['IATO', 'IATO-BIN', 'TRUST-TH', 'MAX-PROT'], 150); save(strip(out), path)
    elif exp == 'D':
        label, seed = arg
        cfgs = {f"IATO:l{lam}_z{z}": dict(forget=lam, z=z) for lam in [0.9, 0.95, 1.0] for z in [0.0, 1.0, 2.0]}
        sched = onoff_factory(150) if label == 'onoff' else None
        out, _, _ = run_episode(seed, 40, P, list(cfgs), 300, theta_sched=sched, trust_cfgs=cfgs)
        for nm in out:
            cs = out[nm]['corr_slot']
            out[nm]['post'] = cs[150:].mean()
        save(strip(out), path)
    done += 1
    print(time.strftime('%H:%M:%S'), name, '%.1fs' % (time.time() - t1), flush=True)
remaining = sum(1 for e, n, a in jobs if (not only or e in only) and not os.path.exists(f'results/parts/{n}.pkl'))
print('finished', done, 'remaining', remaining, flush=True)
