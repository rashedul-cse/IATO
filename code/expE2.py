import pickle, time, numpy as np
from iato import *
from iato_trace import tdbre_trace
from runner import run_episode
P = default_params(); res = {}
dnn = get_model(P['model']); K = len(P['XI'])
for N in [20, 40, 60]:
    items = []
    for seed in range(5):
        rng = np.random.default_rng(500 + seed)
        topo = make_topology(rng, N, P)
        tr_obj = Trust(P['M'], P['a0'], P['b0'], P['forget'], P['z'])
        for t in range(100):
            st = slot_state(rng, topo, P)
            dec = decide('IATO', topo, st, P, dnn, tr_obj)
            r = execute(dec, topo, st, P, rng, topo['theta'], P['beta'])
            tr_obj.update(r['evA'], r['evB'])
        st = slot_state(rng, topo, P)
        mean, lcb = tr_obj.estimates()
        U, A, Lb, adm, srv, sidx, kidx, aux = build_options(topo, st, P, dnn, mean, lcb, topo['q'], True, range(K), splits=P['splits'])
        Fv = np.full(P['M'], P['F']); Qv = np.full(P['M'], P['Q'], np.int64)
        fd = np.empty(2)
        gain = np.zeros(N)
        for i in range(N):
            g = 0.0
            for o in range(1, U.shape[1]):
                if adm[i, o]:
                    c = wf_solve(np.array([A[i, o]]), np.array([Lb[i, o]]), 1, Fv[srv[o]], fd, False)
                    if c < np.inf: g = max(g, U[i, 0] - (U[i, o] + c))
            gain[i] = g
        order = np.argsort(-gain).astype(np.int64)
        x, tr, kind = tdbre_trace(U, A, Lb, adm, srv, Fv, Qv, order, 50)
        orng = np.random.default_rng(seed)
        orders = np.array([orng.permutation(N) for _ in range(3)], np.int64)
        xb, Jb, _, _ = solve_ms(U, A, Lb, adm, srv, Fv, Qv, orders)
        items.append(dict(trace=tr, kind=kind, final_ms=Jb, J_local=tr[0]))
        print(time.strftime('%H:%M:%S'), 'E2', N, seed, len(tr), int(kind.sum()), round(tr[-1], 2), round(Jb, 2), flush=True)
    res[N] = items
pickle.dump(res, open('results/expE2.pkl', 'wb'))
