"""Revision experiments for ADHOC-D-26-04155 (IATO).

Everything here is additive: `iato.py` keeps its original default behaviour, and the
original results remain reproducible with `runner.run_episode`.  This module adds the
schemes, instrumentation and scenarios requested by the reviewers:

  R3.1  trust-estimate calibration (fraction of slots with lower estimate above truth)
  R3.2  robust design beta_i = 1/B_i; bursty (Markov-modulated) attacker
  R3.3  TU-IA-Tuned, Oracle-IATO, TRUST-TH-Class
  R3.4  verification-mode break-even; trace compression
  R3.5  gamma / c_F / xi_H sensitivity; sensor memory accounting
  R3.6  deadline-miss decomposition; latency percentiles; cost-vs-risk trade-off
  R3.7  slot length; controller time inside the latency; persistent arrivals with edge queues
  R3.9  tolerant-task bootstrapping of unseen servers
  R3.m3 conservative q_i = 0 inside the risk constraint
  R4.1  empirical vs theoretical detection / undetected-corruption probabilities
  R4.2  sensor mobility
"""
import time
import numpy as np

from iato import (build_options, allocate, solve_ms, solve_greedy, get_model, make_topology,
                  slot_state, Trust, default_params)

REV_SCHEMES = ['IATO', 'IATO-ROB', 'ORACLE', 'TU-IA-T', 'TRUST-TH-C', 'IATO-BOOT']
LEARNING_REV = ('IATO', 'IATO-BIN', 'IATO-GR', 'TRUST-TH', 'IATO-ROB', 'IATO-BOOT',
                'TRUST-TH-C', 'ORACLE')


# ---------------------------------------------------------------------------- decisions
def decide_rev(scheme, topo, st, P, dnn, trust, ctx=None):
    """Per-slot decision.  Superset of iato.decide: adds ORACLE, TU-IA-T, TRUST-TH-C,
    IATO-ROB and IATO-BOOT, the conservative risk-q option and per-server capacities."""
    ctx = ctx or {}
    N, M = topo['N'], topo['M']
    K = len(P['XI'])
    Fv = np.asarray(ctx.get('F_vec', np.full(M, P['F'])), float)
    Qv = np.full(M, P['Q'], np.int64)
    mch = P['MCHK']
    crit = topo['crit']
    splits = P.get('splits')
    lamR = None; srv_mask = None; srv_mask_n = None; lvl_mask_n = None; nmk_mask = None
    beta_vec = None; eps_nm = None
    q_risk = np.zeros(N) if P.get('q_risk_zero', False) else None
    trace_div = float(P.get('trace_div', 1.0))

    def lv_with(msize):
        return [k for k in range(K) if mch[k] == msize]

    base = scheme.split(':')[0]
    if base in ('IATO', 'IATO-BIN', 'IATO-GR', 'IATO-ROB', 'IATO-BOOT'):
        mean, lcb = trust.estimates()
        args = (mean, lcb, topo['q'], True, range(K))
        if base == 'IATO-BIN':
            splits = [0]
        if base == 'IATO-ROB':
            beta_vec = 1.0 / np.maximum(st['b'], 1.0)          # one corrupted frame per batch
        if base == 'IATO-BOOT':
            # a server with little evidence is on probation: no critical task may go to it,
            # and a tolerant task may go to it only at a verification-bearing level
            S_j = trust.evidence_count()
            prob = S_j < P.get('boot_evid', 20.0)
            if prob.any():
                nmk_mask = np.ones((N, M, K), bool)
                nmk_mask[np.ix_(crit, prob, np.arange(K))] = False
                ver = mch >= P.get('boot_m', 2)
                nmk_mask[np.ix_(~crit, prob, np.arange(K))] = ver[None, None, :]
                ctx['probation'] = prob
                if P.get('boot_explore', False):
                    # explicit exploration: a bounded number of tolerant tasks may be sent to a
                    # server with too little evidence with the risk constraint waived for that
                    # pair, at the largest available challenge size, so that evidence can accrue
                    big = np.zeros(K, bool); big[lv_with(mch.max())] = True
                    nmk_mask[np.ix_(~crit, prob, np.arange(K))] = big[None, None, :]
                    eps_nm = np.tile(topo['eps'][:, None], (1, M))
                    nexp = int(P.get('boot_quota', 2))
                    cand = np.where(~crit)[0]
                    if len(cand):
                        rr = np.random.default_rng(P.get('order_seed', 0) * 131 + int(S_j.sum()))
                        pick = rr.permutation(cand)[:nexp * int(prob.sum())]
                        eps_nm[np.ix_(pick, prob)] = 1.0
                        ctx['explore_tasks'] = pick
    elif base == 'ORACLE':
        th = np.asarray(ctx['theta_true'], float)
        args = (th, th, topo['q'], True, range(K))
        bt = ctx.get('beta_true', P['beta'])
        beta_vec = np.full(N, float(np.mean(bt)))
    elif base == 'TRUST-TH':
        mean, lcb = trust.estimates()
        srv_mask = mean >= P['theta_th']
        args = (mean, mean, topo['q'], False, lv_with(P.get('th_m', 2)))
        lamR = 0.0
    elif base == 'TRUST-TH-C':
        mean, _ = trust.estimates()
        srv_mask_n = np.where(crit[:, None], mean[None, :] >= P['theta_th_crit'],
                              mean[None, :] >= P['theta_th_norm'])
        lvl_mask_n = np.zeros((N, K), bool)
        kc = lv_with(P['th_m_crit']); kn = lv_with(P['th_m_norm'])
        lvl_mask_n[np.ix_(crit, kc)] = True
        lvl_mask_n[np.ix_(~crit, kn)] = True
        args = (mean, mean, topo['q'], False, range(K))
        lamR = 0.0
    elif base == 'TU-IA':
        t = np.full(M, P['tau_fixed'])
        args = (t, t, topo['q'], True, range(K))
    elif base == 'TU-IA-T':
        t = np.full(M, P['tau_tuned'])
        args = (t, t, topo['q'], True, range(K))
    elif base == 'MAX-PROT':
        args = (np.ones(M), np.ones(M), np.zeros(N), False, lv_with(mch.max()))
    elif base in ('IU', 'LC'):
        args = (np.ones(M), np.ones(M), np.zeros(N), False, [0])
    else:
        raise ValueError(scheme)

    U, A, Lb, adm, srv, sidx, kidx, aux = build_options(
        topo, st, P, dnn, *args, splits=splits, lamR=lamR, srv_mask=srv_mask,
        q_risk=q_risk, beta_vec=beta_vec, lvl_mask_n=lvl_mask_n, srv_mask_n=srv_mask_n,
        nmk_mask=nmk_mask, eps_nm=eps_nm, trace_div=trace_div)
    t0 = time.perf_counter()
    rounds = 0
    if base == 'LC':
        x = np.zeros(N, np.int64)
    elif base == 'IATO-GR':
        x, _ = solve_greedy(U, A, Lb, adm, srv, Fv, Qv)
    else:
        R = P.get('R', 4)
        orng = np.random.default_rng(P.get('order_seed', 0) + N)
        orders = np.array([orng.permutation(N) for _ in range(R - 1)], np.int64).reshape(R - 1, N)
        x, _, rounds, _ = solve_ms(U, A, Lb, adm, srv, Fv, Qv, orders)
    f = allocate(x, A, Lb, srv, Fv, M)
    dt = time.perf_counter() - t0
    return dict(x=x, f=f, srv=srv, sidx=sidx, kidx=kidx, aux=aux, rounds=rounds, time=dt,
                U=U, A=A, Lb=Lb, adm=adm, F=Fv, Q=Qv)


# ---------------------------------------------------------------------------- execution
def execute_rev(dec, topo, st, P, rng, theta, beta_true, q_delay=None):
    """Outcome sampling.  `beta_true` may be a scalar or one value per server (bursty
    attacker).  `q_delay` adds a per-server queueing delay.  Returns per-task diagnostics."""
    N, M = topo['N'], topo['M']
    x, f, aux = dec['x'], dec['f'], dec['aux']
    dlt, mch = aux['dlt'], aux['m']
    bt = np.full(M, float(beta_true)) if np.isscalar(beta_true) else np.asarray(beta_true, float)
    qd = np.zeros(M) if q_delay is None else np.asarray(q_delay, float)
    T = np.zeros(N); E = np.zeros(N)
    corrupt = np.zeros(N, bool); detected = np.zeros(N, bool)
    nfrm_bad = np.zeros(N, int)
    srv_of = np.full(N, -1, int); k_of = np.zeros(N, int); s_of = np.zeros(N, int)
    evA = np.zeros(M); evB = np.zeros(M); edge_cyc = np.zeros(M)
    for i in range(N):
        o = x[i]
        if o == 0:
            T[i] = aux['TL'][i]; E[i] = aux['EL'][i]
            continue
        j, s, k = dec['srv'][o], dec['sidx'][o], dec['kidx'][o]
        srv_of[i] = j; k_of[i] = k; s_of[i] = s
        edge_cyc[j] += aux['Cedge'][i, s, k]
        T[i] = aux['T_rest'][i, j, s, k] + aux['Cedge'][i, s, k] / f[i] + qd[j]
        E[i] = aux['E_nom'][i, j, s, k]
        link = rng.random() < topo['q'][i]
        detA = link and (rng.random() < P['MU'][k])
        mis = rng.random() < (1.0 - theta[j])
        detB = False; nc = 0
        m = int(mch[i, k])
        if mis:
            bi = int(st['b'][i])
            cs = rng.random(bi) < bt[j]
            nc = int(cs.sum())
            if m > 0 and nc > 0:
                chk = rng.choice(bi, size=min(m, bi), replace=False)
                detB = bool(cs[chk].any())
        nfrm_bad[i] = nc
        if detA or detB:
            T[i] += aux['T_rec'][i, s]; E[i] += aux['E_rec'][i, s]; detected[i] = True
        else:
            corrupt[i] = link or (mis and nc > 0)
        if m > 0 and not detA:
            if detB:
                evB[j] += 1.0
            else:
                evA[j] += dlt[i, k]
    cost = P['lamT'] * T + P['lamE'] * E + P['lamR'] * topo['psi'] * corrupt
    return dict(T=T, E=E, corrupt=corrupt, detected=detected, met=T <= st['Tmax'] + 1e-12,
                cost=cost, evA=evA, evB=evB, srv_of=srv_of, k_of=k_of, s_of=s_of,
                edge_cyc=edge_cyc, nfrm_bad=nfrm_bad)


# ---------------------------------------------------------------------------- trust helper
def _evidence_count(self):
    return self.a0 + self.b0 + self.ea + self.eb


def _dispersion(self):
    a = self.a0 + self.ea; b = self.b0 + self.eb
    S = a + b; mean = a / S
    return mean, np.sqrt(mean * (1 - mean) / (S + 1)), S


Trust.evidence_count = _evidence_count
Trust.mean_disp_S = _dispersion


# ---------------------------------------------------------------------------- mobility
def _init_mobility(rng, topo, P):
    v = P['mobility']
    ang = rng.uniform(0, 2 * np.pi, size=topo['N'])
    topo['vel'] = np.stack([v * np.cos(ang), v * np.sin(ang)], axis=1)
    topo['sh'] = topo.get('sh_fixed')


def _move(rng, topo, P, dt):
    """Random-direction mobility with reflecting boundaries; path loss follows position."""
    pos = topo['pos'] + topo['vel'] * dt
    area = P['area']
    for d in (0, 1):
        lo = pos[:, d] < 0; hi = pos[:, d] > area
        pos[lo, d] = -pos[lo, d]; topo['vel'][lo, d] *= -1
        pos[hi, d] = 2 * area - pos[hi, d]; topo['vel'][hi, d] *= -1
    turn = rng.random(topo['N']) < P.get('mob_turn', 0.1)
    if turn.any():
        ang = rng.uniform(0, 2 * np.pi, size=int(turn.sum()))
        sp = np.linalg.norm(topo['vel'][turn], axis=1)
        topo['vel'][turn] = np.stack([sp * np.cos(ang), sp * np.sin(ang)], axis=1)
    topo['pos'] = pos
    ap = P['ap_pos'][:topo['M']]
    d = np.maximum(np.linalg.norm(pos[:, None, :] - ap[None, :, :], axis=2), 10.0)
    pl_db = 128.1 + 37.6 * np.log10(d / 1000.0)
    topo['g'] = 10.0 ** (-(pl_db + topo['sh_fixed']) / 10.0)


# ---------------------------------------------------------------------------- episode
def run_episode_rev(seed, N, P, schemes, T_slots, theta_sched=None, beta_true=None,
                    scheme_cfg=None, log_trust=False, log_tasks=False):
    """Instrumented run.  Common random numbers across schemes for topology, channels,
    tasks, attacker state and outcome draws."""
    rng_env = np.random.default_rng(seed)
    dnn = get_model(P['model'], P.get('bias_max'))
    topo = make_topology(rng_env, N, P)
    if P.get('mobility', 0.0) > 0:
        d0 = np.maximum(np.linalg.norm(
            topo['pos'][:, None, :] - P['ap_pos'][:P['M']][None, :, :], axis=2), 10.0)
        topo['sh_fixed'] = -10.0 * np.log10(topo['g']) - (128.1 + 37.6 * np.log10(d0 / 1000.0))
        _init_mobility(rng_env, topo, P)
    beta_true = P['beta'] if beta_true is None else beta_true
    names = list(schemes)
    cfgs = scheme_cfg or {}
    trusts, Ps = {}, {}
    for nm in names:
        c = dict(cfgs.get(nm, {}))
        Pn = dict(P); Pn.update({k: v for k, v in c.items() if k not in ('a0', 'b0', 'forget', 'z')})
        Ps[nm] = Pn
        trusts[nm] = Trust(P['M'], c.get('a0', P['a0']), c.get('b0', P['b0']),
                           c.get('forget', P['forget']), c.get('z', P['z']))
    rngs = {nm: np.random.default_rng(seed * 1000 + 17 + h) for h, nm in enumerate(names)}
    K = len(P['XI']); S = len(dnn['flops'])
    t_slot = float(P.get('t_slot', 2.0))
    arrivals = float(P.get('p_arrival', 1.0))
    queueing = bool(P.get('queueing', False))
    backlog = {nm: np.zeros(P['M']) for nm in names}
    dec_est = {nm: 0.0 for nm in names}
    prev_srv = {nm: np.full(N, -2, int) for nm in names}

    acc = {nm: dict(T=0., E=0., cost=0., corr=0, met=0, det=0, n=0, time=0., rounds=0., nslot=0,
                    local=0, lvl=np.zeros(K), partial=0, crit_local=0, crit_n=0,
                    corr_slot=[], corr_crit=0, corr_norm=0, mode_tr=0, mode_rx=0,
                    lat_c=[], lat_n=[], miss=np.zeros(4), switches=0, switch_opp=0,
                    qdelay=0., k_corr_batch=0, probation_use=0, share=[]) for nm in names}
    tlog = {nm: [] for nm in names}
    tasklog = {nm: [] for nm in names}

    for t in range(T_slots):
        if P.get('mobility', 0.0) > 0:
            _move(rng_env, topo, P, t_slot)
        st = slot_state(rng_env, topo, P)
        active = rng_env.random(N) < arrivals if arrivals < 1.0 else np.ones(N, bool)
        theta, bvec = (topo['theta'], beta_true) if theta_sched is None else theta_sched(t, topo)
        for nm in names:
            Pn = Ps[nm]
            ctx = dict(theta_true=topo['theta'], beta_true=beta_true)
            if queueing:
                F_eff = np.maximum(P['F'] - backlog[nm] / t_slot, 0.05 * P['F'])
                ctx['F_vec'] = F_eff
            if log_trust:
                mean, disp, Sj = trusts[nm].mean_disp_S()
                tlog[nm].append((mean.copy(), disp.copy(), Sj.copy(), np.asarray(theta).copy()))
            st_i = st
            if arrivals < 1.0:
                st_i = dict(st); st_i['Tmax'] = np.where(active, st['Tmax'], -1.0)
            if Pn.get('dec_budget', False):
                # reserve the controller's own decision time inside the deadline, using an
                # exponentially weighted estimate of the previous slots' measured times
                st_i = dict(st_i)
                st_i['Tmax'] = np.maximum(
                    st_i['Tmax'] - Pn.get('dec_budget_factor', 1.0) * dec_est[nm], 1e-3)
            dec = decide_rev(nm, topo, st_i, Pn, dnn, trusts[nm], ctx)
            if Pn.get('dec_budget', False):
                dec_est[nm] = 0.5 * dec_est[nm] + 0.5 * dec['time']
            qd = backlog[nm] / P['F'] if queueing else None
            res = execute_rev(dec, topo, st, Pn, rngs[nm], theta, bvec, q_delay=qd)
            # controller time is part of the end-to-end latency
            ctrl = dec['time'] if P.get('decision_in_latency', False) else 0.0
            T = res['T'] + ctrl
            met = T <= st['Tmax'] + 1e-12
            if arrivals < 1.0:
                met = np.where(active, met, True)
            if trusts[nm] is not None and nm.split(':')[0] in LEARNING_REV:
                trusts[nm].update(res['evA'], res['evB'])
            if queueing:
                served = P['F'] * t_slot
                backlog[nm] = np.maximum(0.0, backlog[nm] + res['edge_cyc'] - served)

            a = acc[nm]; x = dec['x']; k = dec['kidx'][x]; s = dec['sidx'][x]
            off = (x > 0) & active; loc = (~(x > 0)) & active
            crit = topo['crit']
            a['T'] += T[active].sum(); a['E'] += res['E'][active].sum()
            a['cost'] += (res['cost'][active] + P['lamT'] * ctrl).sum()
            a['corr'] += int((res['corrupt'] & active).sum())
            a['met'] += int(met[active].sum()); a['det'] += int((res['detected'] & active).sum())
            a['n'] += int(active.sum()); a['time'] += dec['time']; a['rounds'] += dec['rounds']
            a['nslot'] += 1
            a['local'] += int(loc.sum()); a['partial'] += int((off & (s > 0)).sum())
            a['mode_tr'] += int((off & (P['MODE'][k] == 1)).sum())
            a['mode_rx'] += int((off & (P['MODE'][k] == 2)).sum())
            for kk in range(K):
                a['lvl'][kk] += int((off & (k == kk)).sum())
            a['crit_local'] += int((loc & crit).sum()); a['crit_n'] += int((crit & active).sum())
            a['corr_crit'] += int((res['corrupt'] & crit & active).sum())
            a['corr_norm'] += int((res['corrupt'] & ~crit & active).sum())
            a['corr_slot'].append(float((res['corrupt'] & active).mean()))
            a['share'].append(np.bincount(res['srv_of'][off], minlength=P['M'])
                              if off.any() else np.zeros(P['M']))
            a['lat_c'].extend(T[active & crit].tolist())
            a['lat_n'].extend(T[active & ~crit].tolist())
            a['qdelay'] += float(np.sum(backlog[nm] / P['F'])) if queueing else 0.0
            miss = active & ~met
            if miss.any():
                m_loc = miss & loc
                m_rec = miss & off & res['detected']
                m_ctrl = miss & off & ~res['detected'] & (res['T'] <= st['Tmax'] + 1e-12)
                m_oth = miss & ~m_loc & ~m_rec & ~m_ctrl
                a['miss'] += np.array([m_loc.sum(), m_rec.sum(), m_ctrl.sum(), m_oth.sum()])
            sw = (prev_srv[nm] >= -1) & active & (res['srv_of'] != prev_srv[nm])
            a['switches'] += int(sw.sum()); a['switch_opp'] += int(active.sum())
            prev_srv[nm] = res['srv_of'].copy()
            if log_tasks:
                tasklog[nm].append(dict(slot=t, T=T[active].copy(), crit=crit[active].copy(),
                                        met=met[active].copy()))

    out = {}
    for nm in names:
        a = acc[nm]; n = max(a['n'], 1); cn = max(a['crit_n'], 1); nn = max(n - a['crit_n'], 1)
        lc = np.array(a['lat_c']); ln = np.array(a['lat_n'])
        pct = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')
        out[nm] = dict(
            T=a['T'] / n, E=a['E'] / n, cost=a['cost'] / n, corr=a['corr'] / n, met=a['met'] / n,
            det=a['det'] / n, time=a['time'] / max(a['nslot'], 1), rounds=a['rounds'] / max(a['nslot'], 1),
            local=a['local'] / n, lvl=a['lvl'] / n, partial=a['partial'] / n,
            mode_tr=a['mode_tr'] / n, mode_rx=a['mode_rx'] / n,
            crit_local=a['crit_local'] / cn, corr_crit=a['corr_crit'] / cn, corr_norm=a['corr_norm'] / nn,
            n_tasks=n, n_crit=a['crit_n'], k_corr=a['corr'], k_crit=a['corr_crit'], k_norm=a['corr_norm'],
            lat_c50=pct(lc, 50), lat_c95=pct(lc, 95), lat_c99=pct(lc, 99),
            lat_n50=pct(ln, 50), lat_n95=pct(ln, 95), lat_n99=pct(ln, 99),
            miss_local=a['miss'][0] / n, miss_recovery=a['miss'][1] / n,
            miss_ctrl=a['miss'][2] / n, miss_other=a['miss'][3] / n,
            switch_rate=a['switches'] / max(a['switch_opp'], 1),
            qdelay=a['qdelay'] / max(a['nslot'], 1) / P['M'],
            corr_slot=np.array(a['corr_slot']), share=np.array(a['share']))
    return out, topo, tlog
