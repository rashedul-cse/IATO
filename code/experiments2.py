"""Solver experiments for the revised model: F = optimality gap vs exhaustive search, G = runtime scaling."""
import sys, time, pickle, os
import numpy as np
from iato import *

os.makedirs('results', exist_ok=True)
which = sys.argv[1:] or ['F', 'G']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


if 'F' in which:
    P = default_params(); P['M'] = 2; P['mal_frac'] = 0.5
    dnn = get_model(P['model']); K = len(P['XI'])
    res = {}
    for Fg in [6e9, 10e9]:
        P['F'] = Fg
        for N in [4, 5, 6, 7, 8, 9]:
            keys = ['BR', 'GR', 'R1', 'R4', 'R8']
            g = {k: [] for k in keys}; tm = {k: [] for k in keys}; tes = []; ncombs = []
            for seed in range(40):
                rng = np.random.default_rng(100 + seed)
                topo = make_topology(rng, N, P); st = slot_state(rng, topo, P)
                mean = np.array([0.99, 0.78]); lcb = np.array([0.98, 0.72])
                U, A, Lb, adm, srv, sidx, kidx, aux = build_options(topo, st, P, dnn, mean, lcb, topo['q'], True, range(K), splits=P['splits'])
                Fv = np.full(2, P['F']); Qv = np.full(2, P['Q'], np.int64)
                t0 = time.perf_counter(); bx, best, nc = exhaustive(U, A, Lb, adm, srv, Fv, Qv); tes.append(time.perf_counter() - t0); ncombs.append(nc)
                t0 = time.perf_counter(); x, tr, r, ne = solve_iato(U, A, Lb, adm, srv, Fv, Qv, 50, 1e-9, False, False)
                tm['BR'].append(time.perf_counter() - t0); g['BR'].append((total_cost(x, U, A, Lb, srv, Fv, 2) - best) / best)
                t0 = time.perf_counter(); x, J = solve_greedy(U, A, Lb, adm, srv, Fv, Qv)
                tm['GR'].append(time.perf_counter() - t0); g['GR'].append((J - best) / best)
                orng = np.random.default_rng(seed)
                all_orders = np.array([orng.permutation(N) for _ in range(7)], np.int64)
                for R, key in [(1, 'R1'), (4, 'R4'), (8, 'R8')]:
                    orders = np.ascontiguousarray(all_orders[:R - 1]).reshape(R - 1, N)
                    t0 = time.perf_counter(); x, J, r, ne = solve_ms(U, A, Lb, adm, srv, Fv, Qv, orders)
                    tm[key].append(time.perf_counter() - t0); g[key].append((J - best) / best)
            res[(Fg, N)] = dict(gap={k: np.array(v) for k, v in g.items()}, time={k: np.array(v) for k, v in tm.items()},
                                es_time=np.array(tes), ncomb=np.array(ncombs))
            log('F', Fg / 1e9, N, 'profiles med %d' % np.median(ncombs), {k: (round(np.mean(v) * 100, 2), round(np.mean(np.array(v) < 1e-9), 2)) for k, v in g.items()},
                'es %.2fms' % (1e3 * np.median(tes)))
    pickle.dump(res, open('results/expF.pkl', 'wb'))

if 'G' in which:
    P = default_params(); res = {}
    dnn = get_model(P['model']); K = len(P['XI'])
    # warm-up: trigger JIT compilation of every kernel specialization before timing
    rng = np.random.default_rng(1); topo = make_topology(rng, 20, P); st = slot_state(rng, topo, P)
    mean = np.full(P['M'], 0.95); lcb = np.full(P['M'], 0.9)
    U, A, Lb, adm, srv, sidx, kidx, aux = build_options(topo, st, P, dnn, mean, lcb, topo['q'], True, range(K), splits=P['splits'])
    Fv = np.full(P['M'], P['F']); Qv = np.full(P['M'], P['Q'], np.int64)
    solve_ms(U, A, Lb, adm, srv, Fv, Qv, np.zeros((0, 20), np.int64)); solve_ms(U, A, Lb, adm, srv, Fv, Qv, np.array([rng.permutation(20) for _ in range(3)], np.int64)); solve_greedy(U, A, Lb, adm, srv, Fv, Qv)
    for N in [20, 40, 60, 80, 100]:
        tR1 = []; tR4 = []; tGR = []; rounds = []
        for seed in range(3):
            rng = np.random.default_rng(900 + seed)
            topo = make_topology(rng, N, P)
            trobj = Trust(P['M'], P['a0'], P['b0'], P['forget'], P['z'])
            trobj.ea = np.array([80., 80., 60., 60., 60.]); trobj.eb = np.array([0.5, 0.5, 15., 0.6, 0.6])
            for t in range(10):
                st = slot_state(rng, topo, P)
                mean, lcb = trobj.estimates()
                U, A, Lb, adm, srv, sidx, kidx, aux = build_options(topo, st, P, dnn, mean, lcb, topo['q'], True, range(K), splits=P['splits'])
                Fv = np.full(P['M'], P['F']); Qv = np.full(P['M'], P['Q'], np.int64)
                t0 = time.perf_counter(); x, J, r, ne = solve_ms(U, A, Lb, adm, srv, Fv, Qv, np.zeros((0, N), np.int64)); tR1.append(time.perf_counter() - t0)
                orders = np.array([rng.permutation(N) for _ in range(3)], np.int64)
                t0 = time.perf_counter(); x, J, r, ne = solve_ms(U, A, Lb, adm, srv, Fv, Qv, orders); tR4.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); solve_greedy(U, A, Lb, adm, srv, Fv, Qv); tGR.append(time.perf_counter() - t0)
                rounds.append(r)
        res[N] = dict(R1=np.array(tR1), R4=np.array(tR4), GR=np.array(tGR), rounds=np.array(rounds))
        log('G', N, 'R1 %.2f ms' % (np.mean(tR1) * 1e3), 'R4 %.2f ms' % (np.mean(tR4) * 1e3), 'GR %.3f ms' % (np.mean(tGR) * 1e3), 'rounds %.2f' % np.mean(rounds))
    pickle.dump(res, open('results/expG.pkl', 'wb'))
log('done', which)
