"""
Integrity-Aware Task Offloading (IATO) for AI-enabled WSNs in MEC -- revised simulator (v3).

Changes w.r.t. v1:
  * generic layer-wise profiles of integer-quantized DNNs (SensorNet, MobileSep);
  * verification traces sized at the width of the pre-requantization integer accumulators;
  * two spot-checking modes: trace-based (Freivalds over F_p) and local re-execution;
  * commit-and-challenge overheads: Merkle root/paths, challenge message, hashing, extra access delay;
  * per-sensor challenge size capped at the batch size;
  * optional shared system bandwidth; trust-threshold and greedy baselines; event counts for statistics.
"""
import math
import time
import numpy as np
from numba import njit

W_BITS_MAX = 127     # symmetric int8 weights
A_MAX = 255          # uint8 activations (asymmetric, ReLU folded into clamp)
P_FIELD = 2 ** 61 - 1


def acc_bits(fan_in, bias_max=None):
    """Two's-complement accumulator width for y = sum_{fan_in} w*(x-z_x) + b.

    |sum| <= fan_in*127*255 =: Pmax and |b| <= bias_max, so |y| <= Pmax + bias_max and the
    signed width is ceil(log2(Pmax + bias_max)) + 1 (magnitude bits + sign bit).
    Default: bias_max = Pmax (a bias no larger than the largest representable product sum),
    which recovers ceil(log2(Pmax)) + 2.  Pass bias_max = 2**31 - 1 for a full int32 bias."""
    pmax = fan_in * W_BITS_MAX * A_MAX
    if bias_max is None:
        bias_max = pmax
    return int(math.ceil(math.log2(pmax + bias_max))) + 1


# ----------------------------------------------------------------------------
# Layer-wise model specifications
# ----------------------------------------------------------------------------
MODEL_SPECS = {
    # compact VGG-style network
    'sensornet': [
        [('conv', 24, 3, 2), ('maxpool',)],
        [('conv', 48, 3, 1), ('conv', 48, 3, 1), ('maxpool',)],
        [('conv', 96, 3, 1), ('conv', 96, 3, 1), ('maxpool',)],
        [('conv', 192, 3, 1), ('conv', 192, 3, 1), ('maxpool',)],
        [('gap',), ('fc', 128), ('fc', 10)],
    ],
    # MobileNetV1-style network with depthwise-separable convolutions (width multiplier 2)
    'mobilesep': [
        [('conv', 32, 3, 2), ('dw', 3, 1), ('pw', 64)],
        [('dw', 3, 2), ('pw', 128), ('dw', 3, 1), ('pw', 128)],
        [('dw', 3, 2), ('pw', 256), ('dw', 3, 1), ('pw', 256)],
        [('dw', 3, 2), ('pw', 512), ('dw', 3, 1), ('pw', 512)],
        [('gap',), ('fc', 10)],
    ],
}


def build_model(name='sensornet', H=128, W=128, C=3, act_bits=8, logit_bits=16, bias_max=None):
    """Returns dict with per-block FLOPs, activation bits (d_0..d_L), trace bits z_l,
    verification field operations v_l, and a per-layer description."""
    spec = MODEL_SPECS[name]
    h, w, c = H, W, C
    flops, out_bits, tbits, vops, desc = [], [H * W * C * act_bits], [], [], []
    layers = []
    for bi, block in enumerate(spec):
        f_b = 0.0; z_b = 0.0; v_b = 0.0
        for li, L in enumerate(block):
            kind = L[0]
            if kind in ('conv', 'dw', 'pw'):
                if kind == 'conv':
                    cout, k, s = L[1], L[2], L[3]; groups = 1
                elif kind == 'dw':
                    k, s = L[1], L[2]; cout = c; groups = c
                else:
                    cout = L[1]; k, s = 1, 1; groups = 1
                ho, wo = h // s, w // s
                fan_in = (c // groups) * k * k
                fl = ho * wo * fan_in * cout
                if groups == 1:
                    chk = cout * fan_in + ho * wo * fan_in + ho * wo * cout
                else:   # depthwise: no asymptotic saving from Freivalds, verify by recomputation
                    chk = fl
                ver = min(chk, fl) + 2 * ho * wo * cout          # + requantization of every element
                ab = acc_bits(fan_in, bias_max)
                elems = ho * wo * cout
                layers.append((bi + 1, kind, c, cout, k, s, ho, wo, fan_in, fl, ab, elems))
                f_b += fl; v_b += ver; z_b += elems * ab
                h, w, c = ho, wo, cout
            elif kind == 'maxpool':
                h, w = h // 2, w // 2
                v_b += 4 * h * w * c
            elif kind == 'gap':
                f_b += h * w * c; v_b += h * w * c
                h, w = 1, 1
            elif kind == 'fc':
                cout = L[1]; fan_in = c * h * w
                fl = fan_in * cout
                chk = cout * fan_in + fan_in + cout
                ab = acc_bits(fan_in, bias_max)
                layers.append((bi + 1, 'fc', fan_in, cout, 1, 1, 1, 1, fan_in, fl, ab, cout))
                f_b += fl; v_b += min(chk, fl) + 2 * cout; z_b += cout * ab
                c, h, w = cout, 1, 1
        flops.append(f_b); tbits.append(z_b); vops.append(v_b)
        last = (bi == len(spec) - 1)
        out_bits.append(c * h * w * (logit_bits if last else act_bits))
        desc.append((f'B{bi + 1}', block, f_b, (c, h, w)))
    return dict(name=name, flops=np.array(flops, float), out_bits=np.array(out_bits, float),
                trace_bits=np.array(tbits, float), vops=np.array(vops, float), desc=desc, layers=layers)


_MODELS = {}


def get_model(name, bias_max=None):
    key = (name, bias_max)
    if key not in _MODELS:
        _MODELS[key] = build_model(name, bias_max=bias_max)
    return _MODELS[key]


# ----------------------------------------------------------------------------
# Default parameters
# ----------------------------------------------------------------------------
def default_params():
    P = dict(
        model='sensornet',
        M=5, area=600.0,
        ap_pos=np.array([[150, 150], [450, 150], [150, 450], [450, 450], [300, 300]], float),
        W_up=1e6, W_dn=1e6, W_share=None, N0_dbm_hz=-174.0, NF_db=9.0, shadow_db=8.0,
        p_tx=0.1, p_ap=1.0, p_rx=0.05,
        fl_range=(0.8e9, 1.2e9), kappa=1e-27,
        F=25e9, Q=20,
        gamma=1.25,                          # CPU cycles per FLOP (int8 inference)
        field_cost=4.0,                      # cost of one F_p operation relative to one FLOP
        xi_H=5.0, hash_bits=256, nonce_bits=128, t_acc=0.005,
        b_range=(8, 16), T_range=(0.8, 1.8), Emax=2.5,
        q_range=(0.0, 0.05),
        critical_frac=0.4, eps_norm=1e-2, eps_crit=1e-3, psi_norm=5.0, psi_crit=50.0,
        theta_honest=(0.99, 1.0), theta_mal=(0.6, 0.8), mal_frac=0.4, beta=0.5,
        # integrity levels: 0 none | 1 MAC | 2-4 MAC+SC(2,3,5) trace-based | 5-7 MAC+SC(2,3,5) re-execution
        XI=np.array([0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        DEL=np.array([0.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0]),
        MU=np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        MCHK=np.array([0, 0, 2, 3, 5, 2, 3, 5]),
        MODE=np.array([0, 0, 1, 1, 1, 2, 2, 2]),
        splits=[0, 1, 2, 3],                 # the head-only split (s=4) offloads <0.05% of FLOPs and is excluded
        lamT=1.0, lamE=1.0, lamR=1.0, Gamma=10.0,
        a0=9.0, b0=1.0, forget=0.95, z=1.0, tau_fixed=0.9, theta_th=0.85, th_m=2,
        R=4,
    )
    return P


# ----------------------------------------------------------------------------
# Topology, per-slot state
# ----------------------------------------------------------------------------
def make_topology(rng, N, P):
    M = P['M']
    ap = P['ap_pos'][:M]
    pos = rng.uniform(0, P['area'], size=(N, 2))
    d = np.maximum(np.linalg.norm(pos[:, None, :] - ap[None, :, :], axis=2), 10.0)
    pl_db = 128.1 + 37.6 * np.log10(d / 1000.0)
    sh = rng.normal(0.0, P['shadow_db'], size=(N, M))
    g = 10.0 ** (-(pl_db + sh) / 10.0)
    crit = rng.random(N) < P['critical_frac']
    topo = dict(
        N=N, M=M, pos=pos, g=g,
        fl=rng.uniform(*P['fl_range'], size=N),
        q=rng.uniform(*P['q_range'], size=N),
        crit=crit,
        eps=np.where(crit, P['eps_crit'], P['eps_norm']),
        psi=np.where(crit, P['psi_crit'], P['psi_norm']),
    )
    n_mal = int(round(P['mal_frac'] * M))
    mal = np.zeros(M, bool)
    mal[rng.permutation(M)[:n_mal]] = True
    theta = np.where(mal, rng.uniform(*P['theta_mal'], size=M),
                     rng.uniform(*P['theta_honest'], size=M))
    topo['mal'] = mal
    topo['theta'] = theta
    return topo


def slot_state(rng, topo, P):
    N, M = topo['N'], topo['M']
    if P.get('W_share') is not None:
        W_up = W_dn = P['W_share'] / N
    else:
        W_up, W_dn = P['W_up'], P['W_dn']
    n_up = 10 ** ((P['N0_dbm_hz'] + P['NF_db'] - 30) / 10) * W_up
    n_dn = 10 ** ((P['N0_dbm_hz'] + P['NF_db'] - 30) / 10) * W_dn
    h_up = rng.exponential(1.0, size=(N, M))
    h_dn = rng.exponential(1.0, size=(N, M))
    r_up = W_up * np.log2(1 + P['p_tx'] * topo['g'] * h_up / n_up)
    r_dn = W_dn * np.log2(1 + P['p_ap'] * topo['g'] * h_dn / n_dn)
    b = rng.integers(P['b_range'][0], P['b_range'][1] + 1, size=N).astype(float)
    Tmax = rng.uniform(*P['T_range'], size=N)
    return dict(r_up=np.maximum(r_up, 1.0), r_dn=np.maximum(r_dn, 1.0), b=b, Tmax=Tmax)


# ----------------------------------------------------------------------------
# Option tables
# ----------------------------------------------------------------------------
def build_options(topo, st, P, dnn, tau_cost, tau_con, q_model, risk_on, levels, splits=None,
                  lamR=None, srv_mask=None, q_risk=None, beta_vec=None, lvl_mask_n=None,
                  srv_mask_n=None, nmk_mask=None, eps_nm=None, trace_div=1.0):
    """Flattened option tables of shape (N, 1+M*S*K). dnn is a model dict from get_model()."""
    lamR = P['lamR'] if lamR is None else lamR
    flops, out_bits, tbits, vops = dnn['flops'], dnn['out_bits'], dnn['trace_bits'], dnn['vops']
    gam = P['gamma']
    cyc = gam * flops
    S = len(cyc)
    cum = np.concatenate([[0.0], np.cumsum(cyc)])
    tot = cum[-1]
    Cloc_ps = cum[:S]
    Cedge_ps = tot - cum[:S]
    D_ps = out_bits[:S]
    Z_ps = np.array([tbits[s:].sum() for s in range(S)])
    Zc_ps = Z_ps / float(trace_div)          # bits actually transmitted/hashed after lossless coding
    Vc_ps = np.array([vops[s:].sum() for s in range(S)]) * gam * P['field_cost']
    XI, DEL, MU = P['XI'], P['DEL'], P['MU']
    MCHK, MODE = P['MCHK'].astype(float), P['MODE']
    K = len(XI)
    N, M = topo['N'], topo['M']
    b, fl, kap, p = st['b'], topo['fl'], P['kappa'], P['p_tx']
    Tmax, Emax = st['Tmax'], P['Emax']
    hb, nb, xiH = P['hash_bits'], P['nonce_bits'], P['xi_H']

    m = np.minimum(MCHK[None, :], b[:, None])                       # (N,K) capped challenge size
    bet = P['beta'] if beta_vec is None else np.asarray(beta_vec, float)[:, None]
    dlt = 1.0 - (1.0 - bet) ** m                                    # (N,K) design detection prob.
    lgB = np.ceil(np.log2(np.maximum(b, 2.0)))                       # (N,)
    is_tr = (MODE == 1).astype(float)[None, None, :]
    is_rx = (MODE == 2).astype(float)[None, None, :]
    mm = m[:, None, :]                                               # (N,1,K)

    Cloc = b[:, None] * Cloc_ps[None, :]
    Cdnn = b[:, None] * Cedge_ps[None, :]                            # offloaded DNN cycles (N,S)
    D = b[:, None] * D_ps[None, :]
    up_bits = D[:, :, None] + DEL[None, None, :]                     # (N,S,K)
    path_bits = lgB[:, None, None] * hb
    dn_bits = (b[:, None, None] * out_bits[-1] + DEL[None, None, :]
               + is_tr * (hb + mm * (Zc_ps[None, :, None] + path_bits)))
    chal_bits = is_tr * (nb + mm * lgB[:, None, None]) * (mm > 0)
    ver_cyc = (is_tr * (mm * Vc_ps[None, :, None] + xiH * mm * (Zc_ps[None, :, None] + 2 * path_bits)
                        + (trace_div > 1.0) * xiH * mm * Z_ps[None, :, None])
               + is_rx * mm * Cedge_ps[None, :, None])
    cyc_loc = Cloc[:, :, None] + XI[None, None, :] * (up_bits + dn_bits + chal_bits) + ver_cyc
    # edge workload: DNN + hashing of all traces into the Merkle tree (trace mode)
    Cedge_tot = Cdnn[:, :, None] + is_tr * (mm > 0) * xiH * (b[:, None, None] * Zc_ps[None, :, None] + (b[:, None, None] - 1) * 2 * hb)

    T_cpu = cyc_loc / fl[:, None, None]
    E_cpu = kap * fl[:, None, None] ** 2 * cyc_loc
    T_up = (up_bits + chal_bits)[:, None] / st['r_up'][:, :, None, None]
    T_dn = dn_bits[:, None] / st['r_dn'][:, :, None, None]
    T_acc = (P['t_acc'] * (chal_bits > 0))[:, None]
    T_rest = T_cpu[:, None] + T_up + T_dn + T_acc                    # (N,M,S,K)
    E_nom = E_cpu[:, None] + p * T_up + P['p_rx'] * T_dn
    T_rec = (Cdnn / fl[:, None])[:, None, :, None]
    E_rec = (kap * fl[:, None] ** 2 * Cdnn)[:, None, :, None]

    qm = q_model[:, None, None, None]
    MUk = MU[None, None, None, :]
    dk = dlt[:, None, None, :]
    tc = tau_cost[None, :, None, None]
    tk = tau_con[None, :, None, None]
    qk = qm if q_risk is None else np.asarray(q_risk, float)[:, None, None, None]
    Pdet = 1 - (1 - qm * MUk) * (1 - (1 - tc) * dk)
    Pund_c = np.maximum((1 - qm * MUk) * (1 - (1 - tc) * dk) - (1 - qm) * tc, 0.0)
    Pund_k = np.maximum((1 - qk * MUk) * (1 - (1 - tk) * dk) - (1 - qk) * tk, 0.0)

    Eexp = E_nom + Pdet * E_rec
    U = P['lamT'] * (T_rest + Pdet * T_rec) + P['lamE'] * Eexp + lamR * topo['psi'][:, None, None, None] * Pund_c
    slack = Tmax[:, None, None, None] - T_rest
    CE = np.broadcast_to(Cedge_tot[:, None, :, :], (N, M, S, K))
    A = P['lamT'] * CE
    with np.errstate(divide='ignore', invalid='ignore'):
        Lb = np.where(slack > 1e-9, CE / slack, np.inf)
    adm = (slack > 1e-9) & (Eexp <= Emax) & (Lb <= P['F'])
    if risk_on:
        epsv = (topo['eps'][:, None, None, None] if eps_nm is None
                else np.asarray(eps_nm, float)[:, :, None, None])
        adm &= (Pund_k <= epsv + 1e-15)
    if lvl_mask_n is not None:
        adm &= np.asarray(lvl_mask_n, bool)[:, None, None, :]
    else:
        lvl_mask = np.zeros(K, bool); lvl_mask[list(levels)] = True
        adm &= lvl_mask[None, None, None, :]
    if splits is not None:
        sp_mask = np.zeros(S, bool); sp_mask[list(splits)] = True
        adm &= sp_mask[None, None, :, None]
    if srv_mask is not None:
        adm &= srv_mask[None, :, None, None]
    if srv_mask_n is not None:
        adm &= np.asarray(srv_mask_n, bool)[:, :, None, None]
    if nmk_mask is not None:
        adm &= np.asarray(nmk_mask, bool)[:, :, None, :]

    O = 1 + M * S * K
    Uf = np.empty((N, O)); Af = np.zeros((N, O)); Lf = np.zeros((N, O)); admf = np.zeros((N, O), bool)
    TL = b * tot / fl
    EL = kap * fl ** 2 * b * tot
    Uf[:, 0] = P['lamT'] * TL + P['lamE'] * EL + P['Gamma'] * ((TL > Tmax) | (EL > Emax))
    admf[:, 0] = True
    Uf[:, 1:] = U.reshape(N, -1)
    Af[:, 1:] = A.reshape(N, -1)
    Lf[:, 1:] = np.where(np.isfinite(Lb), Lb, 0.0).reshape(N, -1)
    admf[:, 1:] = adm.reshape(N, -1)
    srv = np.full(O, -1, np.int64)
    sidx = np.full(O, S, np.int64)
    kidx = np.zeros(O, np.int64)
    jj, ss, kk = np.meshgrid(np.arange(M), np.arange(S), np.arange(K), indexing='ij')
    srv[1:] = jj.ravel(); sidx[1:] = ss.ravel(); kidx[1:] = kk.ravel()
    aux = dict(T_rest=T_rest, E_nom=E_nom, T_rec=T_rec[:, 0, :, 0], E_rec=E_rec[:, 0, :, 0],
               Cedge=Cedge_tot, Cdnn=Cdnn, TL=TL, EL=EL, S=S, K=K, dlt=dlt, m=m)
    return Uf, Af, Lf, admf, srv, sidx, kidx, aux
# ----------------------------------------------------------------------------
# Numba kernels
# ----------------------------------------------------------------------------
@njit(cache=True)
def wf_solve(a, l, n, F, f_out, want_alloc):
    """min sum a_i/f_i  s.t. sum f_i <= F, f_i >= l_i  (exact KKT water-filling)."""
    if n == 0:
        return 0.0
    suml = 0.0
    for i in range(n):
        suml += l[i]
    if suml > F * (1.0 + 1e-12):
        return np.inf
    sq = np.empty(n)
    g = np.empty(n)
    Ssq = 0.0
    for i in range(n):
        sq[i] = math.sqrt(a[i])
        Ssq += sq[i]
        g[i] = sq[i] / l[i] if l[i] > 0.0 else np.inf
    order = np.argsort(g)
    Sl = 0.0
    clampA = 0.0
    for c in range(n + 1):
        if c == n:
            if want_alloc:
                for i in range(n):
                    f_out[i] = l[i]
            return clampA
        rem = F - Sl
        if rem > 0.0 and Ssq > 0.0:
            mu = Ssq / rem
            ok = g[order[c]] > mu
            if c > 0 and g[order[c - 1]] > mu * (1.0 + 1e-10):
                ok = False
            if ok:
                if want_alloc:
                    for t in range(n):
                        i = order[t]
                        f_out[i] = l[i] if t < c else sq[i] / mu
                return clampA + mu * Ssq
        i = order[c]
        Sl += l[i]
        Ssq -= sq[i]
        clampA += a[i] / l[i]
    return np.inf


@njit(cache=True)
def total_cost(x, U, A, Lb, srv, F, M):
    N = x.shape[0]
    abuf = np.empty((M, N + 1)); lbuf = np.empty((M, N + 1))
    cnt = np.zeros(M, np.int64)
    tot = 0.0
    for u in range(N):
        o = x[u]
        tot += U[u, o]
        if o > 0:
            j = srv[o]
            abuf[j, cnt[j]] = A[u, o]; lbuf[j, cnt[j]] = Lb[u, o]; cnt[j] += 1
    fd = np.empty(N + 1)
    for j in range(M):
        tot += wf_solve(abuf[j], lbuf[j], cnt[j], F[j], fd, False)
    return tot


@njit(cache=True)
def solve_br(U, A, Lb, adm, srv, F, Q, max_rounds, tol):
    """Trust-driven best-response (Algorithm 1). Starts from all-local."""
    N, O = U.shape
    M = F.shape[0]
    x = np.zeros(N, np.int64)
    abuf = np.empty((M, N + 1)); lbuf = np.empty((M, N + 1))
    cnt = np.zeros(M, np.int64)
    fd = np.empty(N + 1)
    base = np.empty(M)
    trace = np.empty(max_rounds * N + 1)
    ntr = 0
    trace[ntr] = total_cost(x, U, A, Lb, srv, F, M); ntr += 1
    rounds = 0
    for rd in range(max_rounds):
        rounds += 1
        changed = False
        for i in range(N):
            for j in range(M):
                cnt[j] = 0
            for u in range(N):
                if u == i:
                    continue
                o = x[u]
                if o > 0:
                    j = srv[o]
                    abuf[j, cnt[j]] = A[u, o]; lbuf[j, cnt[j]] = Lb[u, o]; cnt[j] += 1
            for j in range(M):
                base[j] = wf_solve(abuf[j], lbuf[j], cnt[j], F[j], fd, False)
            cur = x[i]
            cur_v = np.inf
            best_v = np.inf
            best_o = cur
            for o in range(O):
                if not adm[i, o]:
                    continue
                if o == 0:
                    v = U[i, 0]
                else:
                    j = srv[o]
                    if cnt[j] + 1 > Q[j]:
                        continue
                    abuf[j, cnt[j]] = A[i, o]; lbuf[j, cnt[j]] = Lb[i, o]
                    c = wf_solve(abuf[j], lbuf[j], cnt[j] + 1, F[j], fd, False)
                    if c == np.inf:
                        continue
                    v = U[i, o] + c - base[j]
                if o == cur:
                    cur_v = v
                if v < best_v:
                    best_v = v; best_o = o
            if best_o != cur and best_v < cur_v - tol:
                x[i] = best_o
                changed = True
            trace[ntr] = total_cost(x, U, A, Lb, srv, F, M); ntr += 1
        if not changed:
            break
    return x, trace[:ntr], rounds


@njit(cache=True)
def allocate(x, A, Lb, srv, F, M):
    N = x.shape[0]
    f = np.zeros(N)
    for j in range(M):
        idx = np.empty(N, np.int64); n = 0
        for u in range(N):
            if x[u] > 0 and srv[x[u]] == j:
                idx[n] = u; n += 1
        if n == 0:
            continue
        a = np.empty(n); l = np.empty(n); fo = np.empty(n)
        for t in range(n):
            a[t] = A[idx[t], x[idx[t]]]; l[t] = Lb[idx[t], x[idx[t]]]
        wf_solve(a, l, n, F[j], fo, True)
        for t in range(n):
            f[idx[t]] = fo[t]
    return f


@njit(cache=True)
def exhaustive(U, A, Lb, adm, srv, F, Q):
    N, O = U.shape
    M = F.shape[0]
    opts = np.empty((N, O), np.int64); nopt = np.zeros(N, np.int64)
    for i in range(N):
        for o in range(O):
            if adm[i, o]:
                opts[i, nopt[i]] = o; nopt[i] += 1
    ptr = np.zeros(N, np.int64)
    x = np.empty(N, np.int64)
    best = np.inf
    bx = np.zeros(N, np.int64)
    cnt = np.zeros(M, np.int64)
    ncomb = 0
    while True:
        ok = True
        for j in range(M):
            cnt[j] = 0
        for i in range(N):
            x[i] = opts[i, ptr[i]]
            if x[i] > 0:
                cnt[srv[x[i]]] += 1
        for j in range(M):
            if cnt[j] > Q[j]:
                ok = False
        if ok:
            c = total_cost(x, U, A, Lb, srv, F, M)
            if c < best:
                best = c
                for i in range(N):
                    bx[i] = x[i]
        ncomb += 1
        k = 0
        while k < N:
            ptr[k] += 1
            if ptr[k] < nopt[k]:
                break
            ptr[k] = 0
            k += 1
        if k == N:
            break
    return bx, best, ncomb


# ----------------------------------------------------------------------------
# Enhanced solver: urgency-ordered best response + eviction (exchange) moves
# ----------------------------------------------------------------------------
@njit(cache=True)
def _br_pass(x, order, U, A, Lb, adm, srv, F, Q, tol, abuf, lbuf, cnt, fd, base):
    N, O = U.shape
    M = F.shape[0]
    changed = False
    for ii in range(N):
        i = order[ii]
        for j in range(M):
            cnt[j] = 0
        for u in range(N):
            if u == i:
                continue
            o = x[u]
            if o > 0:
                j = srv[o]
                abuf[j, cnt[j]] = A[u, o]; lbuf[j, cnt[j]] = Lb[u, o]; cnt[j] += 1
        for j in range(M):
            base[j] = wf_solve(abuf[j], lbuf[j], cnt[j], F[j], fd, False)
        cur = x[i]; cur_v = np.inf; best_v = np.inf; best_o = cur
        for o in range(O):
            if not adm[i, o]:
                continue
            if o == 0:
                v = U[i, 0]
            else:
                j = srv[o]
                if cnt[j] + 1 > Q[j]:
                    continue
                abuf[j, cnt[j]] = A[i, o]; lbuf[j, cnt[j]] = Lb[i, o]
                c = wf_solve(abuf[j], lbuf[j], cnt[j] + 1, F[j], fd, False)
                if c == np.inf:
                    continue
                v = U[i, o] + c - base[j]
            if o == cur:
                cur_v = v
            if v < best_v:
                best_v = v; best_o = o
        if best_o != cur and best_v < cur_v - tol:
            x[i] = best_o
            changed = True
    return changed


@njit(cache=True)
def _best_alt(u, x, U, A, Lb, adm, srv, F, Q, abuf, lbuf, cnt, fd):
    """Best option of u (value incl. marginal server cost) on servers other than its current one."""
    N, O = U.shape
    M = F.shape[0]
    cur_j = srv[x[u]] if x[u] > 0 else -1
    for j in range(M):
        cnt[j] = 0
    for w in range(N):
        if w == u:
            continue
        o = x[w]
        if o > 0:
            j = srv[o]
            abuf[j, cnt[j]] = A[w, o]; lbuf[j, cnt[j]] = Lb[w, o]; cnt[j] += 1
    best_v = U[u, 0]; best_o = 0
    for j in range(M):
        if j == cur_j or cnt[j] + 1 > Q[j]:
            continue
        b0 = wf_solve(abuf[j], lbuf[j], cnt[j], F[j], fd, False)
        for o in range(O):
            if o == 0 or srv[o] != j or not adm[u, o]:
                continue
            abuf[j, cnt[j]] = A[u, o]; lbuf[j, cnt[j]] = Lb[u, o]
            c = wf_solve(abuf[j], lbuf[j], cnt[j] + 1, F[j], fd, False)
            if c == np.inf:
                continue
            v = U[u, o] + c - b0
            if v < best_v:
                best_v = v; best_o = o
    return best_v, best_o


@njit(cache=True)
def solve_iato(U, A, Lb, adm, srv, F, Q, max_iter, tol, use_evict, use_order):
    """Algorithm 1 (TD-BRE). Returns decision, per-step cost trace, #BR rounds, #evictions."""
    N, O = U.shape
    M = F.shape[0]
    x = np.zeros(N, np.int64)
    abuf = np.empty((M, N + 1)); lbuf = np.empty((M, N + 1))
    cnt = np.zeros(M, np.int64); fd = np.empty(N + 1); base = np.empty(M)
    # urgency order: largest stand-alone gain first
    gain = np.zeros(N)
    for i in range(N):
        g = 0.0
        for o in range(1, O):
            if adm[i, o]:
                j = srv[o]
                a1 = np.empty(1); l1 = np.empty(1); a1[0] = A[i, o]; l1[0] = Lb[i, o]
                c = wf_solve(a1, l1, 1, F[j], fd, False)
                if c < np.inf and U[i, 0] - (U[i, o] + c) > g:
                    g = U[i, 0] - (U[i, o] + c)
        gain[i] = g
    if use_order:
        order = np.argsort(-gain)
    else:
        order = np.arange(N)
    trace = np.empty(4 * max_iter + 2); ntr = 0
    trace[ntr] = total_cost(x, U, A, Lb, srv, F, M); ntr += 1
    rounds = 0; nev = 0
    for it in range(max_iter):
        # --- best-response phase ---
        for rd in range(max_iter):
            rounds += 1
            ch = _br_pass(x, order, U, A, Lb, adm, srv, F, Q, tol, abuf, lbuf, cnt, fd, base)
            if ntr < trace.shape[0]:
                trace[ntr] = total_cost(x, U, A, Lb, srv, F, M); ntr += 1
            if not ch:
                break
        if not use_evict:
            break
        # --- eviction phase (steepest improving exchange for local sensors) ---
        altv = np.full(N, np.inf); alto = np.zeros(N, np.int64)
        for u in range(N):
            if x[u] > 0:
                altv[u], alto[u] = _best_alt(u, x, U, A, Lb, adm, srv, F, Q, abuf, lbuf, cnt, fd)
        for j in range(M):
            cnt[j] = 0
        for u in range(N):
            if x[u] > 0:
                j = srv[x[u]]
                abuf[j, cnt[j]] = A[u, x[u]]; lbuf[j, cnt[j]] = Lb[u, x[u]]; cnt[j] += 1
        Gj = np.empty(M)
        for j in range(M):
            Gj[j] = wf_solve(abuf[j], lbuf[j], cnt[j], F[j], fd, False)
        best_d = -tol; bi = -1; bo = -1; bu = -1
        a2 = np.empty(N + 1); l2 = np.empty(N + 1)
        for i in range(N):
            if x[i] != 0:
                continue
            for o in range(1, O):
                if not adm[i, o]:
                    continue
                j = srv[o]
                # members of j
                for uu in range(N):
                    if x[uu] <= 0 or srv[x[uu]] != j:
                        continue
                    n = 0
                    for w in range(N):
                        if w != uu and x[w] > 0 and srv[x[w]] == j:
                            a2[n] = A[w, x[w]]; l2[n] = Lb[w, x[w]]; n += 1
                    a2[n] = A[i, o]; l2[n] = Lb[i, o]; n += 1
                    if n > Q[j]:
                        continue
                    if alto[uu] > 0 and srv[alto[uu]] == j:
                        continue
                    c = wf_solve(a2, l2, n, F[j], fd, False)
                    if c == np.inf:
                        continue
                    d = (U[i, o] - U[i, 0]) + (c - Gj[j]) + (altv[uu] - U[uu, x[uu]])
                    if d < best_d:
                        best_d = d; bi = i; bo = o; bu = uu
        if bi < 0:
            break
        x[bu] = alto[bu]; x[bi] = bo; nev += 1
        if ntr < trace.shape[0]:
            trace[ntr] = total_cost(x, U, A, Lb, srv, F, M); ntr += 1
    return x, trace[:ntr], rounds, nev


@njit(cache=True)
def solve_iato_order(U, A, Lb, adm, srv, F, Q, max_iter, tol, order):
    """TD-BRE from a given processing order (used by multi-start)."""
    N, O = U.shape
    M = F.shape[0]
    x = np.zeros(N, np.int64)
    abuf = np.empty((M, N + 1)); lbuf = np.empty((M, N + 1))
    cnt = np.zeros(M, np.int64); fd = np.empty(N + 1); base = np.empty(M)
    for it in range(max_iter):
        for rd in range(max_iter):
            if not _br_pass(x, order, U, A, Lb, adm, srv, F, Q, tol, abuf, lbuf, cnt, fd, base):
                break
        altv = np.full(N, np.inf); alto = np.zeros(N, np.int64)
        for u in range(N):
            if x[u] > 0:
                altv[u], alto[u] = _best_alt(u, x, U, A, Lb, adm, srv, F, Q, abuf, lbuf, cnt, fd)
        for j in range(M):
            cnt[j] = 0
        for u in range(N):
            if x[u] > 0:
                j = srv[x[u]]
                abuf[j, cnt[j]] = A[u, x[u]]; lbuf[j, cnt[j]] = Lb[u, x[u]]; cnt[j] += 1
        Gj = np.empty(M)
        for j in range(M):
            Gj[j] = wf_solve(abuf[j], lbuf[j], cnt[j], F[j], fd, False)
        best_d = -tol; bi = -1; bo = -1; bu = -1
        a2 = np.empty(N + 1); l2 = np.empty(N + 1)
        for i in range(N):
            if x[i] != 0:
                continue
            for o in range(1, O):
                if not adm[i, o]:
                    continue
                j = srv[o]
                for uu in range(N):
                    if x[uu] <= 0 or srv[x[uu]] != j:
                        continue
                    if alto[uu] > 0 and srv[alto[uu]] == j:
                        continue
                    n = 0
                    for w in range(N):
                        if w != uu and x[w] > 0 and srv[x[w]] == j:
                            a2[n] = A[w, x[w]]; l2[n] = Lb[w, x[w]]; n += 1
                    a2[n] = A[i, o]; l2[n] = Lb[i, o]; n += 1
                    if n > Q[j]:
                        continue
                    c = wf_solve(a2, l2, n, F[j], fd, False)
                    if c == np.inf:
                        continue
                    d = (U[i, o] - U[i, 0]) + (c - Gj[j]) + (altv[uu] - U[uu, x[uu]])
                    if d < best_d:
                        best_d = d; bi = i; bo = o; bu = uu
        if bi < 0:
            break
        x[bu] = alto[bu]; x[bi] = bo
    return x, total_cost(x, U, A, Lb, srv, F, M)


@njit(cache=True)
def solve_ms(U, A, Lb, adm, srv, F, Q, orders):
    """Multi-start TD-BRE: urgency-ordered start + rows of `orders` as extra starts."""
    x, tr, rounds, nev = solve_iato(U, A, Lb, adm, srv, F, Q, 50, 1e-9, True, True)
    M = F.shape[0]
    bestJ = total_cost(x, U, A, Lb, srv, F, M)
    bx = x.copy()
    for r in range(orders.shape[0]):
        xr, J = solve_iato_order(U, A, Lb, adm, srv, F, Q, 50, 1e-9, orders[r])
        if J < bestJ - 1e-12:
            bestJ = J
            bx = xr.copy()
    return bx, bestJ, rounds, nev


@njit(cache=True)
def br_trace_run(U, A, Lb, adm, srv, F, Q, order, max_rounds):
    """Per-visit cost trace of the best-response phase followed by eviction steps."""
    N, O = U.shape
    M = F.shape[0]
    x = np.zeros(N, np.int64)
    abuf = np.empty((M, N + 1)); lbuf = np.empty((M, N + 1))
    cnt = np.zeros(M, np.int64); fd = np.empty(N + 1); base = np.empty(M)
    tr = np.empty(max_rounds * N * 4 + 1); ntr = 0
    tr[ntr] = total_cost(x, U, A, Lb, srv, F, M); ntr += 1
    single = np.empty(N, np.int64)
    for rd in range(max_rounds):
        changed = False
        for ii in range(N):
            # visit one sensor: order rotated so that this sensor is processed alone
            i = order[ii]
            for j in range(M):
                cnt[j] = 0
            for u in range(N):
                if u == i:
                    continue
                o = x[u]
                if o > 0:
                    j = srv[o]
                    abuf[j, cnt[j]] = A[u, o]; lbuf[j, cnt[j]] = Lb[u, o]; cnt[j] += 1
            for j in range(M):
                base[j] = wf_solve(abuf[j], lbuf[j], cnt[j], F[j], fd, False)
            cur = x[i]; cur_v = np.inf; best_v = np.inf; best_o = cur
            for o in range(O):
                if not adm[i, o]:
                    continue
                if o == 0:
                    v = U[i, 0]
                else:
                    j = srv[o]
                    if cnt[j] + 1 > Q[j]:
                        continue
                    abuf[j, cnt[j]] = A[i, o]; lbuf[j, cnt[j]] = Lb[i, o]
                    c = wf_solve(abuf[j], lbuf[j], cnt[j] + 1, F[j], fd, False)
                    if c == np.inf:
                        continue
                    v = U[i, o] + c - base[j]
                if o == cur:
                    cur_v = v
                if v < best_v:
                    best_v = v; best_o = o
            if best_o != cur and best_v < cur_v - 1e-9:
                x[i] = best_o; changed = True
            tr[ntr] = total_cost(x, U, A, Lb, srv, F, M); ntr += 1
        if not changed:
            break
    return x, tr[:ntr]

# ----------------------------------------------------------------------------
# Detection-weighted Beta reputation (trust) estimate with forgetting
# ----------------------------------------------------------------------------
class Trust:
    def __init__(self, M, a0, b0, forget, z):
        self.a0, self.b0, self.lam, self.z = a0, b0, forget, z
        self.ea = np.zeros(M); self.eb = np.zeros(M)

    def estimates(self):
        a = self.a0 + self.ea; b = self.b0 + self.eb
        mean = a / (a + b)
        disp = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        return mean, np.clip(mean - self.z * disp, 0.0, 1.0)

    def update(self, evA, evB):
        self.ea = self.lam * self.ea + evA
        self.eb = self.lam * self.eb + evB


# ----------------------------------------------------------------------------
# Greedy baseline solver: one pass in urgency order, no revisits, no exchanges
# ----------------------------------------------------------------------------
@njit(cache=True)
def solve_greedy(U, A, Lb, adm, srv, F, Q):
    N, O = U.shape
    M = F.shape[0]
    x = np.zeros(N, np.int64)
    abuf = np.empty((M, N + 1)); lbuf = np.empty((M, N + 1))
    cnt = np.zeros(M, np.int64); fd = np.empty(N + 1); base = np.empty(M)
    gain = np.zeros(N)
    for i in range(N):
        g = 0.0
        for o in range(1, O):
            if adm[i, o]:
                j = srv[o]
                a1 = np.empty(1); l1 = np.empty(1); a1[0] = A[i, o]; l1[0] = Lb[i, o]
                c = wf_solve(a1, l1, 1, F[j], fd, False)
                if c < np.inf and U[i, 0] - (U[i, o] + c) > g:
                    g = U[i, 0] - (U[i, o] + c)
        gain[i] = g
    order = np.argsort(-gain)
    _br_pass(x, order, U, A, Lb, adm, srv, F, Q, 1e-9, abuf, lbuf, cnt, fd, base)
    return x, total_cost(x, U, A, Lb, srv, F, M)


# ----------------------------------------------------------------------------
# Schemes: one decision + execution slot
# ----------------------------------------------------------------------------
SCHEMES = ['IATO', 'IATO-BIN', 'IATO-GR', 'TRUST-TH', 'TU-IA', 'MAX-PROT', 'IU', 'LC']
LEARNING = ('IATO', 'IATO-BIN', 'IATO-GR', 'TRUST-TH')


def decide(scheme, topo, st, P, dnn, trust):
    N, M = topo['N'], topo['M']
    K = len(P['XI'])
    Fv = np.full(M, P['F']); Qv = np.full(M, P['Q'], np.int64)
    splits = P.get('splits'); lamR = None; srv_mask = None
    mch, mode = P['MCHK'], P['MODE']
    lv_min = [k for k in range(K) if mch[k] == P.get('th_m', 2)]
    lv_max = [k for k in range(K) if mch[k] == mch.max()]
    if scheme in ('IATO', 'IATO-BIN', 'IATO-GR'):
        mean, lcb = trust.estimates()
        args = (mean, lcb, topo['q'], True, range(K))
        if scheme == 'IATO-BIN':
            splits = [0]
    elif scheme == 'TRUST-TH':
        mean, lcb = trust.estimates()
        srv_mask = mean >= P['theta_th']
        args = (mean, mean, topo['q'], False, lv_min)
        lamR = 0.0
    elif scheme == 'TU-IA':
        t = np.full(M, P['tau_fixed'])
        args = (t, t, topo['q'], True, range(K))
    elif scheme == 'MAX-PROT':
        args = (np.ones(M), np.ones(M), np.zeros(N), False, lv_max)
    elif scheme in ('IU', 'LC'):
        args = (np.ones(M), np.ones(M), np.zeros(N), False, [0])
    else:
        raise ValueError(scheme)
    U, A, Lb, adm, srv, sidx, kidx, aux = build_options(topo, st, P, dnn, *args, splits=splits, lamR=lamR, srv_mask=srv_mask)
    t0 = time.perf_counter()
    rounds = 0
    if scheme == 'LC':
        x = np.zeros(N, np.int64)
    elif scheme == 'IATO-GR':
        x, J = solve_greedy(U, A, Lb, adm, srv, Fv, Qv)
    else:
        R = P.get('R', 4)
        orng = np.random.default_rng(P.get('order_seed', 0) + N)
        orders = np.array([orng.permutation(N) for _ in range(R - 1)], np.int64).reshape(R - 1, N)
        x, J, rounds, nev = solve_ms(U, A, Lb, adm, srv, Fv, Qv, orders)
    f = allocate(x, A, Lb, srv, Fv, M)
    dt = time.perf_counter() - t0
    return dict(x=x, f=f, srv=srv, sidx=sidx, kidx=kidx, aux=aux, rounds=rounds, time=dt,
                U=U, A=A, Lb=Lb, adm=adm, F=Fv, Q=Qv)


def execute(dec, topo, st, P, rng, theta, beta_true):
    N, M = topo['N'], topo['M']
    x, f, aux = dec['x'], dec['f'], dec['aux']
    dlt, mch = aux['dlt'], aux['m']
    T = np.zeros(N); E = np.zeros(N); corrupt = np.zeros(N, bool); detected = np.zeros(N, bool)
    evA = np.zeros(M); evB = np.zeros(M)
    for i in range(N):
        o = x[i]
        if o == 0:
            T[i] = aux['TL'][i]; E[i] = aux['EL'][i]
            continue
        j, s, k = dec['srv'][o], dec['sidx'][o], dec['kidx'][o]
        T[i] = aux['T_rest'][i, j, s, k] + aux['Cedge'][i, s, k] / f[i]
        E[i] = aux['E_nom'][i, j, s, k]
        link = rng.random() < topo['q'][i]
        detA = link and (rng.random() < P['MU'][k])
        mis = rng.random() < (1.0 - theta[j])
        detB = False; nc = 0
        m = int(mch[i, k])
        if mis:
            bi = int(st['b'][i])
            cs = rng.random(bi) < beta_true
            nc = cs.sum()
            if m > 0 and nc > 0:
                chk = rng.choice(bi, size=min(m, bi), replace=False)
                detB = bool(cs[chk].any())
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
                cost=cost, evA=evA, evB=evB)
