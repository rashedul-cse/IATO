"""Per-move cost trace of TD-BRE (best-response visits + exchange moves) for convergence plots."""
import numpy as np
from numba import njit
from iato import wf_solve, total_cost, _br_pass, _best_alt


@njit(cache=True)
def _visit(i, x, U, A, Lb, adm, srv, F, Q, tol, abuf, lbuf, cnt, fd, base):
    N, O = U.shape
    M = F.shape[0]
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
        return True
    return False


@njit(cache=True)
def tdbre_trace(U, A, Lb, adm, srv, F, Q, order, max_iter):
    N, O = U.shape
    M = F.shape[0]
    x = np.zeros(N, np.int64)
    abuf = np.empty((M, N + 1)); lbuf = np.empty((M, N + 1))
    cnt = np.zeros(M, np.int64); fd = np.empty(N + 1); base = np.empty(M)
    tr = np.empty(200000); kind = np.zeros(200000, np.int64); ntr = 0
    tr[ntr] = total_cost(x, U, A, Lb, srv, F, M); ntr += 1
    for it in range(max_iter):
        for rd in range(max_iter):
            changed = False
            for ii in range(N):
                ch = _visit(order[ii], x, U, A, Lb, adm, srv, F, Q, 1e-9, abuf, lbuf, cnt, fd, base)
                changed = changed or ch
                tr[ntr] = total_cost(x, U, A, Lb, srv, F, M); kind[ntr] = 0; ntr += 1
            if not changed:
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
        best_d = -1e-9; bi = -1; bo = -1; bu = -1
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
        tr[ntr] = total_cost(x, U, A, Lb, srv, F, M); kind[ntr] = 1; ntr += 1
    return x, tr[:ntr], kind[:ntr]
