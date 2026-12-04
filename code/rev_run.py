"""Resumable driver for the revision experiments.  Each job writes one pickle under
results/rev/parts/<name>.pkl so the program can be stopped and resumed."""
import sys, os, time, pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iato import default_params, make_topology, slot_state, get_model, build_options, solve_ms, solve_greedy, Trust
from rev_exp import run_episode_rev

OUT = '/home/claude/results/rev/parts'
os.makedirs(OUT, exist_ok=True)
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
only = sys.argv[2:]
T0 = time.time()


def save(obj, path):
    tmp = path + '.tmp'
    pickle.dump(obj, open(tmp, 'wb')); os.replace(tmp, path)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def strip(out):
    for nm in out:
        out[nm].pop('share', None); out[nm].pop('corr_slot', None)
    return out


# ------------------------------------------------------------------ attacker processes
def static_sched(beta):
    def sched(t, topo):
        return topo['theta'], np.full(topo['M'], beta)
    return sched


def onoff_sched(t_switch, beta):
    """The paper's on-off attack: the most trustworthy honest server turns at t_switch."""
    def sched(t, topo):
        th = topo['theta'].copy()
        if t >= t_switch:
            j = int(np.argsort(np.where(topo['mal'], -1, topo['theta']))[-1]); th[j] = 0.7
        return th, np.full(topo['M'], beta)
    return sched


def bursty_sched(seed, duty, L_on, beta_burst, T):
    """Markov-modulated (non-i.i.d.) attacker.  Honest servers keep their drawn theta_j.
    A malicious server alternates between a quiescent phase, in which it behaves honestly,
    and a burst phase of mean length L_on slots (stationary duty cycle `duty`), in which it
    misbehaves on every task and corrupts each frame with probability beta_burst.  The
    long-run corrupted-frame rate of a malicious server is duty * beta_burst."""
    state = {}

    def build(topo):
        rng = np.random.default_rng(seed * 7919 + 13)
        p_off_on = duty / (L_on * (1.0 - duty))       # stationary duty cycle = duty
        p_on_off = 1.0 / L_on
        on = np.zeros((T, topo['M']), bool)
        cur = rng.random(topo['M']) < duty
        for t in range(T):
            on[t] = cur
            flip_up = (~cur) & (rng.random(topo['M']) < p_off_on)
            flip_dn = cur & (rng.random(topo['M']) < p_on_off)
            cur = (cur | flip_up) & ~flip_dn
        on &= topo['mal'][None, :]
        state['on'] = on

    def sched(t, topo):
        if 'on' not in state:
            build(topo)
        on = state['on'][min(t, T - 1)]
        th = np.where(on, 0.0, np.where(topo['mal'], 1.0, topo['theta']))
        bt = np.where(on, beta_burst, 0.0)
        return th, bt
    return sched


# ------------------------------------------------------------------ job list
SENS_SCHEMES = ['IATO', 'IATO-BIN', 'TRUST-TH', 'TU-IA', 'MAX-PROT', 'LC']
TTC_GRID = [(0.95, 5, 0.85, 2), (0.95, 2, 0.85, 2), (0.90, 5, 0.85, 2),
            (0.99, 5, 0.90, 3), (0.95, 5, 0.90, 5), (0.90, 3, 0.80, 2)]

jobs = []
# RQ: conservative q_i = 0 inside the risk constraint (R3 minor 3)
for N in [10, 20, 30, 40, 50, 60]:
    for seed in range(16):
        jobs.append(('RQ', f'RQ_{N}_{seed}', (N, seed)))
# RC: trust-estimate calibration (R3.1)
for lab in ['static', 'onoff']:
    for seed in range(12):
        jobs.append(('RC', f'RC_{lab}_{seed}', (lab, seed)))
# RB: robust design beta_i = 1/B_i (R3.2)
for seed in range(16):
    jobs.append(('RB', f'RB_{seed}', seed))
# RN2: bursty, non-i.i.d. attacker, with and without stealth (R3.2)
for duty, L, bb in [(0.25, 10, 0.5), (0.5, 10, 0.5), (0.25, 10, 1 / 12), (0.5, 10, 1 / 12)]:
    for seed in range(8):
        jobs.append(('RN2', f'RN2_{duty}-{L}-{bb:.4f}_{seed}', (duty, L, bb, seed)))
# RT: TU-IA tuning grid (R3.3)
for tau in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]:
    for seed in range(8):
        jobs.append(('RT', f'RT_{tau}_{seed}', (tau, seed)))
# RO: Oracle-IATO (R3.3)
for N in [20, 40, 60]:
    for seed in range(12):
        jobs.append(('RO', f'RO_{N}_{seed}', (N, seed)))
# RH: TRUST-TH-Class grid (R3.3)
for gi in range(len(TTC_GRID)):
    for seed in range(8):
        jobs.append(('RH', f'RH_{gi}_{seed}', (gi, seed)))
# RS: gamma / field-cost / xi_H sensitivity (R3.5)
for key, val in [('gamma', 1.0), ('gamma', 2.0), ('field_cost', 2.0), ('field_cost', 8.0),
                 ('xi_H', 2.5), ('xi_H', 10.0), ('base', 0.0)]:
    for seed in range(8):
        jobs.append(('RS', f'RS_{key}-{val}_{seed}', (key, val, seed)))
# RL: controller time in the latency, persistent arrivals and edge queues (R3.7)
for N in [20, 40, 60]:
    for seed in range(8):
        jobs.append(('RLd', f'RLd_{N}_{seed}', (N, seed)))
for N in [20, 40, 60]:
    for seed in range(8):
        jobs.append(('RLb', f'RLb_{N}_{seed}', (N, seed)))
for kappa in [2.0, 3.0]:
    for N in [20, 40, 60]:
        for seed in range(8):
            jobs.append(('RLc', f'RLc_{kappa}-{N}_{seed}', (kappa, N, seed)))
for N in [40, 100, 160, 240]:
    for seed in range(5):
        jobs.append(('RLq', f'RLq_{N}_{seed}', (N, seed)))
# RE: bootstrapping of unseen servers (R3.9)
for pr in ['flat', 'paper']:
    for seed in range(12):
        jobs.append(('RE', f'RE_{pr}_{seed}', (pr, seed)))
for pr in ['flat', 'paper']:
    for quota in [1, 2, 4]:
        for seed in range(12):
            jobs.append(('RE2', f'RE2_{pr}-{quota}_{seed}', (pr, quota, seed)))
# RG: do the tuned baselines' settings generalize?  Freeze the best TRUST-TH-Class pair
# found at N=40 and evaluate it, unchanged, across the sweeps of the main evaluation.
for N in [10, 20, 30, 40, 50, 60]:
    for seed in range(16):
        jobs.append(('RGn', f'RGn_{N}_{seed}', (N, seed)))
for mf in [0.0, 0.2, 0.4, 0.6, 0.8]:
    for seed in range(8):
        jobs.append(('RGb', f'RGb_{mf}_{seed}', (mf, seed)))
for W in [0.25, 0.5, 1.0, 2.0, 4.0]:
    for seed in range(12):
        jobs.append(('RGw', f'RGw_{W}_{seed}', (W, seed)))
# RGc / RGs: the same frozen setting under the paper's two adaptive-adversary scenarios,
# the on-off attack of Section 6.5 and the per-frame stealth mismatch of Section 6.11
for seed in range(10):
    jobs.append(('RGc', f'RGc_onoff_{seed}', seed))
for bt in [0.1, 0.25, 0.5, 0.75, 1.0]:
    for seed in range(8):
        jobs.append(('RGs', f'RGs_{bt}_{seed}', (bt, seed)))
# RQ2: the scaling experiment run with the controller-time reservation of Section 6.18,
# and with the restart count R used as the knob the solver-quality study characterizes
for N in [40, 100, 160, 240]:
    for seed in range(5):
        jobs.append(('RQ2', f'RQ2_{N}_{seed}', (N, seed)))
for N in [100, 160, 240]:
    for seed in range(5):
        jobs.append(('RQ2r', f'RQ2r_{N}_{seed}', (N, seed)))
# RM: sensor mobility (R4.2)
for v in [0.0, 1.0, 5.0, 15.0]:
    for seed in range(8):
        jobs.append(('RM', f'RM_{v}_{seed}', (v, seed)))

# ------------------------------------------------------------------ JIT warm-up
P = default_params(); dnn = get_model(P['model']); K = len(P['XI'])
rng = np.random.default_rng(1); topo = make_topology(rng, 20, P); st = slot_state(rng, topo, P)
mean = np.full(P['M'], 0.95); lcb = np.full(P['M'], 0.9)
U, A, Lb, adm, srv, si, ki, aux = build_options(topo, st, P, dnn, mean, lcb, topo['q'], True,
                                                range(K), splits=P['splits'])
Fv = np.full(P['M'], P['F']); Qv = np.full(P['M'], P['Q'], np.int64)
solve_ms(U, A, Lb, adm, srv, Fv, Qv, np.zeros((0, 20), np.int64))
solve_ms(U, A, Lb, adm, srv, Fv, Qv, np.array([rng.permutation(20) for _ in range(3)], np.int64))
solve_greedy(U, A, Lb, adm, srv, Fv, Qv)
log('warm-up done')

done = 0
for exp, name, arg in jobs:
    if only and exp not in only:
        continue
    path = f'{OUT}/{name}.pkl'
    if os.path.exists(path):
        continue
    if time.time() - T0 > budget:
        break
    t1 = time.time()
    P = default_params()

    if exp == 'RQ':
        N, seed = arg
        P['q_risk_zero'] = True
        out, _, _ = run_episode_rev(seed, N, P, ['IATO', 'IATO-BIN', 'IATO-GR', 'TU-IA'], 150)
        save(strip(out), path)

    elif exp == 'RC':
        lab, seed = arg
        T = 300
        P['mal_frac'] = 0.2
        sched = onoff_sched(150, P['beta']) if lab == 'onoff' else static_sched(P['beta'])
        cfgs = {'IATO': {}, 'IATO:flat': dict(a0=1.0, b0=1.0)}
        out, topo, tlog = run_episode_rev(seed, 40, P, list(cfgs), T, theta_sched=sched,
                                          scheme_cfg=cfgs, log_trust=True)
        j_on = int(np.argsort(np.where(topo['mal'], -1, topo['theta']))[-1])
        rec = dict(T=T, label=lab, mal=topo['mal'], theta=topo['theta'], j_on=j_on,
                   t_switch=150 if lab == 'onoff' else None)
        for nm in cfgs:
            mn = np.array([a for a, b, c, d in tlog[nm]])
            dp = np.array([b for a, b, c, d in tlog[nm]])
            Sj = np.array([c for a, b, c, d in tlog[nm]])
            th = np.array([d for a, b, c, d in tlog[nm]])
            rec[nm] = dict(mean=mn, disp=dp, S=Sj, theta_t=th,
                           cost=out[nm]['cost'], corr=out[nm]['corr'], met=out[nm]['met'])
        save(rec, path)

    elif exp == 'RB':
        out, _, _ = run_episode_rev(arg, 40, P, ['IATO', 'IATO-ROB', 'TRUST-TH', 'LC'], 150)
        save(strip(out), path)

    elif exp == 'RN2':
        duty, L, bb, seed = arg
        sched = bursty_sched(seed, duty, L, bb, 150)
        out, _, _ = run_episode_rev(seed, 40, P, ['IATO', 'TRUST-TH', 'TU-IA', 'MAX-PROT'], 150,
                                    theta_sched=sched)
        o = strip(out)
        for nm in o:
            o[nm]['attack'] = dict(duty=duty, L_on=L, beta_burst=bb)
        save(o, path)

    elif exp == 'RT':
        tau, seed = arg
        P['tau_tuned'] = tau
        out, _, _ = run_episode_rev(seed, 40, P, ['TU-IA-T'], 150)
        save(strip(out), path)

    elif exp == 'RO':
        N, seed = arg
        out, _, _ = run_episode_rev(seed, N, P, ['IATO', 'ORACLE'], 150)
        save(strip(out), path)

    elif exp == 'RH':
        gi, seed = arg
        thc, mc, thn, mn_ = TTC_GRID[gi]
        P.update(theta_th_crit=thc, th_m_crit=mc, theta_th_norm=thn, th_m_norm=mn_)
        out, _, _ = run_episode_rev(seed, 40, P, ['TRUST-TH-C'], 150)
        o = strip(out); o['TRUST-TH-C']['grid'] = (thc, mc, thn, mn_)
        save(o, path)

    elif exp == 'RS':
        key, val, seed = arg
        if key != 'base':
            P[key] = val
        out, _, _ = run_episode_rev(seed, 40, P, SENS_SCHEMES, 150)
        save(strip(out), path)

    elif exp == 'RLd':
        N, seed = arg
        P['decision_in_latency'] = True
        out, _, _ = run_episode_rev(seed, N, P, ['IATO', 'IATO-GR'], 150)
        save(strip(out), path)

    elif exp == 'RLb':
        N, seed = arg
        P.update(decision_in_latency=True, dec_budget=True)
        out, _, _ = run_episode_rev(seed, N, P, ['IATO', 'IATO-GR'], 150)
        save(strip(out), path)

    elif exp == 'RLc':
        kappa, N, seed = arg
        P.update(decision_in_latency=True, dec_budget=True, dec_budget_factor=kappa)
        out, _, _ = run_episode_rev(seed, N, P, ['IATO'], 150)
        save(strip(out), path)

    elif exp == 'RLq':
        N, seed = arg
        P.update(queueing=True, t_slot=2.0, decision_in_latency=True)
        out, _, _ = run_episode_rev(seed, N, P, ['IATO'], 60)
        save(strip(out), path)

    elif exp == 'RE':
        pr, seed = arg
        if pr == 'flat':
            P.update(a0=1.0, b0=1.0)
        P.update(boot_evid=20.0, boot_m=2)
        out, _, _ = run_episode_rev(seed, 40, P, ['IATO', 'IATO-BOOT'], 150)
        save(strip(out), path)

    elif exp == 'RE2':
        pr, quota, seed = arg
        if pr == 'flat':
            P.update(a0=1.0, b0=1.0)
        P.update(boot_evid=20.0, boot_m=2, boot_explore=True, boot_quota=quota)
        out, _, _ = run_episode_rev(seed, 40, P, ['IATO', 'IATO-BOOT'], 150)
        o = strip(out); o['IATO-BOOT']['quota'] = quota
        save(o, path)

    elif exp in ('RGn', 'RGb', 'RGw'):
        P.update(theta_th_crit=0.95, th_m_crit=5, theta_th_norm=0.85, th_m_norm=2)
        if exp == 'RGn':
            N, seed = arg
        elif exp == 'RGb':
            mf, seed = arg; N = 40; P['mal_frac'] = mf
        else:
            W, seed = arg; N = 40; P['W_up'] = P['W_dn'] = W * 1e6
        out, _, _ = run_episode_rev(seed, N, P, ['TRUST-TH-C', 'IATO'], 150)
        save(strip(out), path)

    elif exp == 'RGc':
        P.update(theta_th_crit=0.95, th_m_crit=5, theta_th_norm=0.85, th_m_norm=2, mal_frac=0.2)
        out, _, _ = run_episode_rev(arg, 40, P, ['IATO', 'TRUST-TH-C', 'TRUST-TH'], 400,
                                    theta_sched=onoff_sched(200, P['beta']))
        save(strip(out), path)

    elif exp == 'RGs':
        bt, seed = arg
        P.update(theta_th_crit=0.95, th_m_crit=5, theta_th_norm=0.85, th_m_norm=2)
        out, _, _ = run_episode_rev(seed, 40, P, ['IATO', 'TRUST-TH-C', 'TRUST-TH'], 150,
                                    beta_true=bt)
        save(strip(out), path)

    elif exp in ('RQ2', 'RQ2r'):
        N, seed = arg
        P.update(queueing=True, t_slot=2.0, decision_in_latency=True,
                 dec_budget=True, dec_budget_factor=2.0)
        if exp == 'RQ2r':
            P['R'] = 1
        out, _, _ = run_episode_rev(seed, N, P, ['IATO'], 60)
        save(strip(out), path)

    elif exp == 'RM':
        v, seed = arg
        P.update(mobility=v, t_slot=2.0, mob_turn=0.1)
        out, _, _ = run_episode_rev(seed, 40, P, ['IATO', 'TRUST-TH', 'TU-IA', 'LC'], 150)
        save(strip(out), path)

    done += 1
    log(name, '%.1fs' % (time.time() - t1))

remaining = sum(1 for e, n, a in jobs if (not only or e in only) and not os.path.exists(f'{OUT}/{n}.pkl'))
log('finished', done, 'remaining', remaining)
