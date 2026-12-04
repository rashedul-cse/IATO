"""Figures and LaTeX table rows for the revised evaluation.
Statistics: run-level Student-t 95% CIs for means (runs are the independent samples);
pooled Clopper-Pearson 95% intervals for rare-event rates (tasks treated as independent: approximate)."""
import os, glob, pickle, sys
import numpy as np
from scipy import stats
from clusterstats import cluster_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, FormatStrFormatter

OUT = os.environ.get('FIGDIR', 'figs')
TAB = os.environ.get('TABDIR', 'tables')
R = os.environ.get('RESDIR', 'results')
os.makedirs(OUT, exist_ok=True); os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8,
    'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'lines.linewidth': 1.1, 'lines.markersize': 3.5, 'axes.linewidth': 0.6,
    'grid.linewidth': 0.4, 'grid.alpha': 0.5, 'legend.frameon': True, 'legend.framealpha': 0.9,
    'legend.edgecolor': '0.8', 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
COL = 3.5
SCH = ['IATO', 'IATO-BIN', 'IATO-GR', 'TRUST-TH', 'TU-IA', 'MAX-PROT', 'IU', 'LC']
STY = {
    'IATO': dict(color='#c0392b', marker='o', ls='-'),
    'IATO-BIN': dict(color='#e67e22', marker='v', ls='--'),
    'IATO-GR': dict(color='#d98880', marker='P', ls=':'),
    'TRUST-TH': dict(color='#16a085', marker='*', ls='-', markersize=5),
    'TU-IA': dict(color='#2471a3', marker='s', ls='-'),
    'MAX-PROT': dict(color='#7d3c98', marker='^', ls='-'),
    'IU': dict(color='#229954', marker='D', ls=':'),
    'LC': dict(color='#555555', marker='x', ls='-.'),
}
FLOOR = 1e-5


def parts(prefix):
    d = {}
    for f in sorted(glob.glob(f'{R}/parts/{prefix}_*.pkl')):
        key = os.path.basename(f)[len(prefix) + 1:-4].rsplit('_', 1)
        d.setdefault(key[0], []).append(pickle.load(open(f, 'rb')))
    return d


def tci(v):
    v = np.asarray(v, float); n = len(v)
    if n < 2:
        return 0.0
    return stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)


def cp(k, n):
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def agg(outs, nm, key):
    return np.array([o[nm][key] for o in outs])


DEFF_FALLBACK = 2.0   # largest design effect observed for IATO's own corruption events


def per_run(outs, nm, kind):
    if kind == 'crit':
        return [o[nm]['k_crit'] for o in outs], [o[nm]['n_crit'] for o in outs]
    if kind == 'norm':
        return [o[nm]['k_norm'] for o in outs], [o[nm]['n_tasks'] - o[nm]['n_crit'] for o in outs]
    return [o[nm]['k_corr'] for o in outs], [o[nm]['n_tasks'] for o in outs]


def pooled(outs, nm, kind):
    """Pooled rate with a cluster-aware interval (runs are the clusters).
    Returns (rate, lo, hi, k, n, deff, runs_with_events)."""
    k, n = per_run(outs, nm, kind)
    s = cluster_stats(k, n, deff_fallback=DEFF_FALLBACK)
    return s['p'], s['lo'], s['hi'], s['k'], s['n'], s['deff_used'], s['runs_with_events']


def logcost_axis(ax, hi=7.5):
    ax.set_yscale('log'); ax.set_ylim(1.3, hi)
    ax.yaxis.set_major_locator(FixedLocator([1.5, 2, 3, 4, 6])); ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def sweep_fig(D, keys, xs, xlabel, fname, schemes, xlog=False, xticklabels=None, eps_crit=1e-3):
    fig, axs = plt.subplots(1, 4, figsize=(COL * 2 * 0.99, 1.65))
    for nm in schemes:
        m = np.array([agg(D[k], nm, 'cost').mean() for k in keys]); c = np.array([tci(agg(D[k], nm, 'cost')) for k in keys])
        axs[0].errorbar(xs, m, yerr=c, capsize=1.5, label=nm, **STY[nm])
        pc = [pooled(D[k], nm, 'crit') for k in keys]
        r = np.array([p[0] for p in pc]); lo = np.array([p[1] for p in pc]); hi = np.array([p[2] for p in pc])
        rr = np.maximum(r, FLOOR)
        if nm in ('IATO', 'TRUST-TH', 'MAX-PROT'):
            span = (max(xs) - min(xs)) if not xlog else 0.0
            jit = {'IATO': -0.015, 'TRUST-TH': 0.0, 'MAX-PROT': 0.015}[nm] * span
            axs[1].errorbar(np.array(xs) + jit, rr, yerr=[np.maximum(rr - np.maximum(lo, FLOOR * 0.7), 0), np.maximum(np.maximum(hi, FLOOR) - rr, 0)], capsize=1.2, elinewidth=0.6, **STY[nm])
        else:
            axs[1].plot(xs, rr, **STY[nm])
        pa = [pooled(D[k], nm, 'all') for k in keys]
        axs[2].plot(xs, np.maximum([p[0] for p in pa], FLOOR), **STY[nm])
        m = np.array([agg(D[k], nm, 'met').mean() for k in keys]); c = np.array([tci(agg(D[k], nm, 'met')) for k in keys])
        axs[3].errorbar(xs, m, yerr=c, capsize=1.5, **STY[nm])
    logcost_axis(axs[0])
    for ax in axs[1:3]:
        ax.set_yscale('log'); ax.set_ylim(FLOOR * 0.6, 0.5)
    axs[1].axhline(eps_crit, color='k', ls='--', lw=0.7)
    axs[1].text(xs[-1], eps_crit * 0.68, r'$\epsilon_{\mathrm{crit}}$', fontsize=6.5, ha='right', va='top',
                bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
    labs = ['Average cost per task', 'Undetected corruption\n(critical tasks)', 'Undetected corruption\n(all tasks)', 'Deadline satisfaction ratio']
    for i, ax in enumerate(axs):
        ax.set_xlabel(xlabel); ax.set_ylabel(labs[i]); ax.grid(True, which='major')
        if xlog:
            ax.set_xscale('log')
        ax.set_xticks(xs)
        if xticklabels:
            ax.set_xticklabels(xticklabels)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f'({"abcd"[i]})', pad=2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(schemes), bbox_to_anchor=(0.5, 1.1), columnspacing=1.0, handlelength=2.0)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(f'{OUT}/{fname}'); plt.close(fig)


def print_sweep(tag, D, keys, schemes):
    for k in keys:
        row = {}
        for nm in schemes:
            pc = pooled(D[k], nm, 'crit'); pa = pooled(D[k], nm, 'all')
            row[nm] = 'c%.3f±%.3f crit %.5f[%.5f] (%d/%d) all %.4f met %.3f loc %.3f tr %.3f rx %.3f' % (
                agg(D[k], nm, 'cost').mean(), tci(agg(D[k], nm, 'cost')), pc[0], pc[2], pc[3], pc[4], pa[0],
                agg(D[k], nm, 'met').mean(), agg(D[k], nm, 'local').mean(), agg(D[k], nm, 'mode_tr').mean(), agg(D[k], nm, 'mode_rx').mean())
        print(tag, k)
        for nm in schemes:
            print('    %-9s %s' % (nm, row[nm]))


# ----------------------------------------------------------------------------- solver
def table_F():
    res = pickle.load(open(f'{R}/expF.pkl', 'rb'))
    lines = []
    for Fg in [6e9, 10e9]:
        Ns = sorted({k[1] for k in res if k[0] == Fg})
        for N in Ns:
            r = res[(Fg, N)]
            row = [f'{Fg/1e9:.0f}' if N == Ns[0] else '', f'{N}']
            for k in ['BR', 'GR', 'R1', 'R4', 'R8']:
                g = r['gap'][k]
                row.append(f'{100*g.mean():.2f} / {100*np.mean(g < 1e-9):.0f}')
            row.append(f"{1e3*np.median(r['time']['R4']):.2f}")
            row.append(f"{1e3*np.median(r['es_time']):.1f}")
            lines.append(' & '.join(row) + r' \\')
        if Fg == 6e9:
            lines.append(r'\midrule')
    open(f'{TAB}/tab_gap.tex', 'w').write('\n'.join(lines) + '\n')
    allg = {k: np.concatenate([res[key]['gap'][k] for key in res]) for k in ['BR', 'GR', 'R1', 'R4', 'R8']}
    for k, v in allg.items():
        print('F %s mean %.2f%% p95 %.2f%% max %.1f%% opt %.1f%% within1 %.1f%% n=%d' % (k, 100 * v.mean(), 100 * np.percentile(v, 95), 100 * v.max(), 100 * np.mean(v < 1e-9), 100 * np.mean(v < 0.01), len(v)))
    for key in sorted(res):
        print('F', key, 'profiles median', int(np.median(res[key]['ncomb'])), 'es ms %.2f' % (1e3 * np.median(res[key]['es_time'])))


def fig_conv_runtime():
    E = pickle.load(open(f'{R}/expE2.pkl', 'rb'))
    G = pickle.load(open(f'{R}/expG.pkl', 'rb'))
    fig, axs = plt.subplots(1, 2, figsize=(COL * 2 * 0.98, 1.75), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    cols = {20: '#2471a3', 40: '#c0392b', 60: '#229954'}
    for N in [20, 40, 60]:
        for s, it in enumerate(E[N]):
            tr = it['trace']; kind = it['kind']
            x = np.arange(len(tr)) / N; y = tr / it['final_ms']
            ax.plot(x, y, color=cols[N], lw=0.8, alpha=0.85, label=f'$N={N}$' if s == 0 else None)
            ex = np.where(kind == 1)[0]
            if len(ex):
                ax.plot(x[ex], y[ex], ls='none', marker='*', ms=4.5, color=cols[N], mec='k', mew=0.3,
                        label='exchange move' if (N == 60 and s == 0) else None)
    ax.axhline(1.0, color='k', lw=0.6, ls='--')
    ax.set_ylim(0.97, 1.45); ax.set_xlim(-0.2, None)
    ax.set_xlabel('Sensor visits / $N$ (best-response rounds)')
    ax.set_ylabel(r'$J(\mathbf{x})/J_{\mathrm{TD\text{-}BRE}}^{R=4}$')
    ax.grid(True); ax.legend(loc='upper right', ncol=2, columnspacing=0.8)
    ax.set_title('(a) Convergence of TD-BRE', pad=3)
    ax = axs[1]
    Ns = sorted(G)
    for key, lab, st in [('GR', 'Greedy', dict(color='#d98880', marker='P')), ('R1', 'TD-BRE, $R=1$', dict(color='#2471a3', marker='s')), ('R4', 'TD-BRE, $R=4$', dict(color='#c0392b', marker='o'))]:
        m = [1e3 * G[n][key].mean() for n in Ns]; c = [1e3 * tci(G[n][key]) for n in Ns]
        ax.errorbar(Ns, m, yerr=c, capsize=2, label=lab, **st)
    ax.set_yscale('log'); ax.set_ylim(0.15, 5000); ax.set_xlabel('Number of sensors $N$'); ax.set_ylabel('Solver runtime per slot (ms)')
    ax.grid(True, which='major'); ax.legend(loc='upper left', ncol=3, fontsize=6, columnspacing=0.8, handlelength=1.5)
    ax.set_title('(b) Runtime (single CPU core)', pad=3)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(f'{OUT}/fig_conv_runtime.pdf'); plt.close(fig)
    for N in [20, 40, 60]:
        its = E[N]
        print('E2', N, 'visits/N', np.round([len(it['trace']) / N for it in its], 1), 'exch', [int(it['kind'].sum()) for it in its],
              'gap to R4 %', np.round([100 * (it['trace'][-1] / it['final_ms'] - 1) for it in its], 2),
              'J0 ratio', np.round([it['trace'][0] / it['final_ms'] for it in its], 2),
              'BR plateau max ratio', np.round([np.max((it['trace'] / it['final_ms'])[np.argmax(it['kind'] == 1) - 1]) if it['kind'].sum() else 1.0 for it in its], 3))
    for n in Ns:
        print('G', n, 'GR %.3f ms R1 %.2f ms R4 %.2f ms rounds %.1f' % (1e3 * G[n]['GR'].mean(), 1e3 * G[n]['R1'].mean(), 1e3 * G[n]['R4'].mean(), G[n]['rounds'].mean()))


# ----------------------------------------------------------------------------- main comparison
def fig_A():
    D = parts('A'); keys = sorted(D, key=float); xs = [int(k) for k in keys]
    sweep_fig(D, keys, xs, 'Number of sensors $N$', 'fig_vsN.pdf', SCH)
    print_sweep('A', D, keys, SCH)
    outs = D['40']
    lines = []
    for nm in SCH:
        g = lambda k: agg(outs, nm, k).mean()
        pc = pooled(outs, nm, 'crit'); pn = pooled(outs, nm, 'norm')
        lvl_c = np.mean([o[nm]['lvl_crit'] for o in outs], axis=0); lvl_n = np.mean([o[nm]['lvl_norm'] for o in outs], axis=0)
        fmt_rate = lambda p: (f"{100*p[0]:.3f} [{100*p[1]:.3f}, {100*p[2]:.3f}]" if p[3] > 0 else f"0 [0, {100*p[2]:.3f}]")
        # level groups: MAC-only, SC2, SC3, SC5 (both modes) and mode split
        def grp(lv):
            return '/'.join(f'{100*v:.0f}' for v in [lv[0] + lv[1], lv[2] + lv[5], lv[3] + lv[6], lv[4] + lv[7]])
        row = [nm, f"{g('cost'):.3f}$\\pm${tci(agg(outs, nm, 'cost')):.3f}", f"{g('T'):.2f}", f"{g('E'):.2f}", f"{100*g('met'):.1f}",
               fmt_rate(pc), fmt_rate(pn), f"{100*g('det'):.1f}", f"{100*g('local'):.1f}", f"{100*g('mode_tr'):.1f}", f"{100*g('mode_rx'):.1f}",
               grp(lvl_c), grp(lvl_n)]
        lines.append(' & '.join(row) + r' \\')
        print('A40', nm, row, 'crit_local %.3f' % g('crit_local'), 'time %.1f ms' % (1e3 * g('time')), 'partial %.3f' % g('partial'),
              'split hist', np.round(np.mean([o[nm]['split_hist'] for o in outs], 0), 3))
    open(f'{TAB}/tab_n40.tex', 'w').write('\n'.join(lines) + '\n')


def fig_B():
    D = parts('B'); keys = sorted(D, key=float); xs = [float(k) for k in keys]
    sch = [s for s in SCH if s != 'IATO-GR']
    sweep_fig(D, keys, xs, 'Fraction of malicious servers', 'fig_vsmal.pdf', sch)
    print_sweep('B', D, keys, sch)


def fig_bandwidth():
    DW = parts('W'); kw = sorted(DW, key=float); xw = [float(k) for k in kw]
    DX = parts('X'); kx = sorted(DX, key=float); xx = [int(k) for k in kx]
    sch = [s for s in SCH if s != 'IATO-GR']
    fig, axs = plt.subplots(1, 4, figsize=(COL * 2 * 0.99, 1.7))
    for nm in sch:
        m = [agg(DW[k], nm, 'cost').mean() for k in kw]; c = [tci(agg(DW[k], nm, 'cost')) for k in kw]
        axs[0].errorbar(xw, m, yerr=c, capsize=1.5, label=nm, **STY[nm])
        pc = [pooled(DW[k], nm, 'crit')[0] for k in kw]
        axs[1].plot(xw, np.maximum(pc, FLOOR), **STY[nm])
        m = [agg(DX[k], nm, 'cost').mean() for k in kx]; c = [tci(agg(DX[k], nm, 'cost')) for k in kx]
        axs[2].errorbar(xx, m, yerr=c, capsize=1.5, **STY[nm])
    # IATO decision mix vs bandwidth
    loc = np.array([agg(DW[k], 'IATO', 'local').mean() for k in kw])
    rx = np.array([agg(DW[k], 'IATO', 'mode_rx').mean() for k in kw])
    tr = np.array([agg(DW[k], 'IATO', 'mode_tr').mean() for k in kw])
    oth = 1 - loc - rx - tr
    xpos = np.arange(len(kw))
    ax = axs[3]
    ax.bar(xpos, loc, color='#888888', label='local')
    ax.bar(xpos, rx, bottom=loc, color='#c0392b', label='re-execution')
    ax.bar(xpos, tr, bottom=loc + rx, color='#2471a3', label='trace')
    if oth.max() > 1e-3:
        ax.bar(xpos, oth, bottom=loc + rx + tr, color='#f5cba7', label='MAC only')
    ax.set_xticks(xpos); ax.set_xticklabels([f'{x:g}' for x in xw])
    ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel('IATO decisions (share)'); ax.set_xlabel('Sub-channel bandwidth (MHz)')
    ax.legend(loc='upper center', fontsize=5.8, framealpha=0.95, ncol=3, columnspacing=0.6, handlelength=1.2)
    logcost_axis(axs[0]); logcost_axis(axs[2])
    axs[1].set_yscale('log'); axs[1].set_ylim(FLOOR * 0.6, 0.5); axs[1].axhline(1e-3, color='k', ls='--', lw=0.7)
    for ax, xl, yl, xs_, xlog in [(axs[0], 'Sub-channel bandwidth (MHz)', 'Average cost per task', xw, True),
                                  (axs[1], 'Sub-channel bandwidth (MHz)', 'Undetected corruption\n(critical tasks)', xw, True),
                                  (axs[2], 'Sensors sharing 40 MHz', 'Average cost per task', xx, False)]:
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(True, which='major')
        if xlog:
            ax.set_xscale('log')
        ax.set_xticks(xs_); ax.set_xticklabels([f'{x:g}' for x in xs_]); ax.xaxis.set_minor_formatter(NullFormatter())
    for i, ax in enumerate(axs):
        ax.set_title(f'({"abcd"[i]})', pad=2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(sch), bbox_to_anchor=(0.5, 1.1), columnspacing=1.0, handlelength=2.0)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(f'{OUT}/fig_bandwidth.pdf'); plt.close(fig)
    print_sweep('W', DW, kw, sch)
    print_sweep('X', DX, kx, sch)


def table_S():
    D = parts('S')
    order = ['default', 'eps1e-4', 'eps1e-2', 'psi10', 'psi250', 'F10', 'F50', 'B4-8', 'B16-32', 'prior1-1', 'prior19-1']
    labels = {'default': 'Default', 'eps1e-4': r'$\epsilon_{\mathrm{crit}}=10^{-4}$', 'eps1e-2': r'$\epsilon_{\mathrm{crit}}=10^{-2}$',
              'psi10': r'$\psi_{\mathrm{crit}}=10$', 'psi250': r'$\psi_{\mathrm{crit}}=250$', 'F10': r'$F_j=10$~GHz', 'F50': r'$F_j=50$~GHz',
              'B4-8': r'$B_i\in\{4,\dots,8\}$', 'B16-32': r'$B_i\in\{16,\dots,32\}$', 'prior1-1': r'$(a_0,b_0)=(1,1)$', 'prior19-1': r'$(a_0,b_0)=(19,1)$'}
    sch = ['IATO', 'IATO-BIN', 'TRUST-TH', 'TU-IA', 'MAX-PROT', 'LC']
    lines = []
    for key in order:
        if key not in D:
            continue
        outs = D[key]
        costs = {nm: agg(outs, nm, 'cost').mean() for nm in sch}
        best_ok = min([nm for nm in sch], key=lambda nm: costs[nm])
        row = [labels[key]]
        for nm in sch:
            c = f"{costs[nm]:.2f}"
            row.append(c)
        eps = 1e-4 if key == 'eps1e-4' else (1e-2 if key == 'eps1e-2' else 1e-3)
        for nm in ['IATO', 'TRUST-TH', 'MAX-PROT']:
            p = pooled(outs, nm, 'crit')
            s = f"{100*p[0]:.3f}" if p[3] > 0 else "0"
            if p[1] > eps:
                s = r"\textbf{" + s + "}"
            row.append(s)
        lines.append(' & '.join(row) + r' \\')
        print('S', key, {nm: round(costs[nm], 3) for nm in sch}, {nm: '%.5f(%d) up %.5f' % (pooled(outs, nm, 'crit')[0], pooled(outs, nm, 'crit')[3], pooled(outs, nm, 'crit')[2]) for nm in ['IATO', 'TRUST-TH', 'MAX-PROT', 'TU-IA', 'IATO-BIN']},
              'IATO met %.3f local %.3f critlocal %.3f' % (agg(outs, 'IATO', 'met').mean(), agg(outs, 'IATO', 'local').mean(), agg(outs, 'IATO', 'crit_local').mean()),
              'TRUST-TH met %.3f' % agg(outs, 'TRUST-TH', 'met').mean())
    open(f'{TAB}/tab_sens.tex', 'w').write('\n'.join(lines) + '\n')


def table_M():
    D = parts('M'); keys = sorted(D, key=float)
    sch = ['IATO', 'IATO-BIN', 'TRUST-TH', 'TU-IA', 'MAX-PROT', 'IU', 'LC']
    lines = []
    for k in keys:
        outs = D[k]
        row = [f'{float(k):g}']
        for nm in sch:
            row.append(f"{agg(outs, nm, 'cost').mean():.2f}")
        pc = pooled(outs, 'IATO', 'crit')
        def bold(p):
            s_ = f"{100*p[0]:.3f}" if p[3] > 0 else '0'
            return r"\textbf{" + s_ + "}" if p[1] > 1e-3 else s_
        row += [f"{100*agg(outs, 'IATO', 'local').mean():.0f}", f"{100*agg(outs, 'IATO', 'mode_tr').mean():.1f}",
                bold(pc), bold(pooled(outs, 'TRUST-TH', 'crit')), bold(pooled(outs, 'MAX-PROT', 'crit'))]
        lines.append(' & '.join(row) + r' \\')
    open(f'{TAB}/tab_mobile.tex', 'w').write('\n'.join(lines) + '\n')
    print_sweep('M', D, keys, sch)
    for k in keys:
        print('M split hist IATO', k, np.round(np.mean([o['IATO']['split_hist'] for o in D[k]], 0), 3))


def fig_trust():
    recs = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f'{R}/parts/C_*.pkl'))]
    T = recs[0]['T']; ts = recs[0]['t_switch']; t = np.arange(T)
    fig, axs = plt.subplots(3, 1, figsize=(COL, 3.8), sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1, 1]))
    ax = axs[0]
    for nm, col, lab in [('IATO:l0.95', '#c0392b', r'$\lambda=0.95$'), ('IATO:l1.0', '#2471a3', r'$\lambda=1$')]:
        mean = np.mean([r[nm]['mean'][:, r['j_on']] for r in recs], axis=0)
        lcb = np.mean([r[nm]['lcb'][:, r['j_on']] for r in recs], axis=0)
        ax.plot(t, mean, color=col, lw=1.1, label=f'{lab}: estimate')
        ax.plot(t, lcb, color=col, lw=0.9, ls='--', label=f'{lab}: lower est.')
    true = np.mean([np.where(t < ts, r['theta'][r['j_on']], 0.7) for r in recs], axis=0)
    ax.plot(t, true, color='k', lw=0.8, ls=':', label=r'true $\theta_j$')
    ax.axvline(ts, color='0.4', lw=0.6)
    ax.set_ylabel('Trust'); ax.set_ylim(0.42, 1.02); ax.grid(True)
    ax.legend(loc='lower left', ncol=3, fontsize=5.6, handlelength=1.6, columnspacing=0.7)
    ax.set_title('(a) Trust estimates of the on-off server (IATO)', pad=2)
    w = 10
    ax = axs[1]
    for nm, col, lab in [('IATO:l0.95', '#c0392b', r'IATO, $\lambda=0.95$'), ('IATO:l1.0', '#2471a3', r'IATO, $\lambda=1$'), ('TRUST-TH', '#16a085', 'TRUST-TH')]:
        sh = np.mean([r[nm]['share'][:, r['j_on']] for r in recs], axis=0)
        ax.plot(t, sh, color=col, lw=1.0, label=lab)
    ax.axvline(ts, color='0.4', lw=0.6)
    ax.set_ylabel('Share of sensors'); ax.grid(True); ax.set_ylim(0, 0.3)
    ax.legend(loc='center right', ncol=1, fontsize=5.8, bbox_to_anchor=(1.0, 0.6))
    ax.set_title('(b) Fraction of sensors offloading to the on-off server', pad=2)
    ax = axs[2]
    for nm, col, lab in [('IATO:l0.95', '#c0392b', r'IATO, $\lambda=0.95$'), ('IATO:l1.0', '#2471a3', r'IATO, $\lambda=1$'), ('TRUST-TH', '#16a085', 'TRUST-TH')]:
        cr = np.mean([r[nm]['corr'] for r in recs], axis=0)
        sm = np.convolve(cr, np.ones(w) / w, mode='valid')
        ax.plot(t[w - 1:], 100 * sm, color=col, lw=1.0, label=lab)
    ax.axvline(ts, color='0.4', lw=0.6)
    ax.set_xlabel('Time slot $t$'); ax.set_ylabel('Corruption (%)'); ax.grid(True); ax.set_ylim(0, None)
    ax.legend(loc='upper right', ncol=1, fontsize=5.8)
    ax.set_title(f'(c) Undetected corruption, all tasks ({w}-slot moving average)', pad=2)
    fig.tight_layout(h_pad=0.3)
    fig.savefig(f'{OUT}/fig_trust.pdf'); plt.close(fig)
    for nm in ['IATO:l0.95', 'IATO:l1.0', 'TRUST-TH']:
        pre = np.mean([r[nm]['corr'][:ts].mean() for r in recs]); post = np.mean([r[nm]['corr'][ts:].mean() for r in recs])
        cr = np.mean([r[nm]['corr'] for r in recs], axis=0); sm = np.convolve(cr, np.ones(w) / w, mode='valid')
        sh_pre = np.mean([r[nm]['share'][ts - 50:ts, r['j_on']].mean() for r in recs])
        sh_post = np.mean([r[nm]['share'][ts + 100:, r['j_on']].mean() for r in recs])
        l = np.mean([r[nm]['lcb'][:, r['j_on']] for r in recs], axis=0); mn = np.mean([r[nm]['mean'][:, r['j_on']] for r in recs], axis=0)
        idx = np.where(l[ts:] < 0.9)[0]; idxm = np.where(mn[ts:] < 0.85)[0]
        cost = np.mean([r[nm]['cost'] for r in recs]); met = np.mean([r[nm]['met'] for r in recs])
        crit = np.sum([r[nm]['corr_crit'] for r in recs]) / len(recs)
        lh = np.mean([r[nm]['lcb'][150:200, r['j_h']].mean() for r in recs])
        print('C %-10s pre %.4f post %.4f peakMA %.4f share pre %.3f late %.3f cost %.3f met %.3f crit %.5f lower<0.9 after %s mean<0.85 after %s honest lower %.4f' % (
            nm, pre, post, sm.max(), sh_pre, sh_post, cost, met, crit, idx[0] if len(idx) else None, idxm[0] if len(idxm) else None, lh))


def fig_robust():
    D = parts('H'); keys = sorted(D, key=float); xs = [float(k) for k in keys]
    sch = ['IATO', 'TRUST-TH', 'TU-IA', 'MAX-PROT']
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.65), sharey=True)
    for ax, kind, eps, lab in [(axs[0], 'crit', 1e-3, r'(a) Critical tasks ($\epsilon_i=10^{-3}$)'), (axs[1], 'norm', 1e-2, r'(b) Normal tasks ($\epsilon_i=10^{-2}$)')]:
        for nm in sch:
            pc = [pooled(D[k], nm, kind) for k in keys]
            r = np.maximum([p[0] for p in pc], FLOOR); lo = np.array([p[1] for p in pc]); hi = np.array([p[2] for p in pc])
            ax.errorbar(xs, r, yerr=[np.maximum(r - np.maximum(lo, FLOOR * 0.7), 0), np.maximum(np.maximum(hi, FLOOR) - r, 0)], capsize=1.2, elinewidth=0.6, label=nm, **STY[nm])
        ax.axhline(eps, color='k', ls='--', lw=0.7); ax.axvline(0.5, color='0.5', ls=':', lw=0.8)
        ax.set_yscale('log'); ax.set_ylim(FLOOR * 0.6, 0.2); ax.grid(True)
        ax.set_xticks(xs); ax.set_xticklabels(['0.1', '0.25', '0.5', '0.75', '1'])
        ax.set_xlabel(r'True attack intensity $\beta^{\mathrm{true}}$'); ax.set_title(lab, pad=2, fontsize=7)
    axs[0].set_ylabel('Undetected corruption')
    axs[0].legend(loc='upper right', fontsize=5.4, handlelength=1.5, borderpad=0.3, labelspacing=0.25)
    fig.tight_layout(w_pad=0.3)
    fig.savefig(f'{OUT}/fig_robust.pdf'); plt.close(fig)
    for k in keys:
        print('H', k, {nm: 'c%.3f crit %.5f(%d)[%.5f,%.5f] norm %.5f(%d) loc %.3f' % (agg(D[k], nm, 'cost').mean(), *pooled(D[k], nm, 'crit')[:1], pooled(D[k], nm, 'crit')[3], pooled(D[k], nm, 'crit')[1], pooled(D[k], nm, 'crit')[2], pooled(D[k], nm, 'norm')[0], pooled(D[k], nm, 'norm')[3], agg(D[k], nm, 'local').mean()) for nm in sch})


def table_D():
    res = {label: [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f'{R}/parts/D_{label}_*.pkl'))] for label in ['static', 'onoff']}
    lines = []
    for lam in [0.9, 0.95, 1.0]:
        for z in [0.0, 1.0, 2.0]:
            nm = f'IATO:l{lam}_z{z}'
            s = res['static']; o = res['onoff']
            pcs = pooled(s, nm, 'crit'); pco = pooled(o, nm, 'crit')
            row = [f'{lam}' if z == 0.0 else '', f'{z:.0f}',
                   f"{np.mean([x[nm]['cost'] for x in s]):.3f}", f"{100*np.mean([x[nm]['corr'] for x in s]):.3f}", (f"{100*pcs[0]:.3f}" if pcs[3] else '0'), f"{100*np.mean([x[nm]['met'] for x in s]):.1f}",
                   f"{np.mean([x[nm]['cost'] for x in o]):.3f}", f"{100*np.mean([x[nm]['post'] for x in o]):.3f}", (f"{100*pco[0]:.3f}" if pco[3] else '0'), f"{100*np.mean([x[nm]['met'] for x in o]):.1f}"]
            lines.append(' & '.join(row) + r' \\')
            print('D', row, 'crit counts static %d onoff %d' % (pcs[3], pco[3]), 'static critlocal %.3f' % np.mean([x[nm]['crit_local'] for x in s]))
        if lam != 1.0:
            lines.append(r'\midrule')
    open(f'{TAB}/tab_ablation.tex', 'w').write('\n'.join(lines) + '\n')


def table_models():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from iato import get_model
    P_gamma = 1.25
    for name in ['sensornet', 'mobilesep']:
        mdl = get_model(name)
        lines = []
        for i, d in enumerate(mdl['desc']):
            S = len(mdl['flops'])
            Zs = mdl['trace_bits'][i:].sum(); Vs = mdl['vops'][i:].sum()
            accs = [L[10] for L in mdl['layers'] if L[0] == i + 1]
            lines.append(f"B{i+1} & {mdl['flops'][i]/1e6:.2f} & {mdl['out_bits'][i+1]/1e3:.1f} & {min(accs)}--{max(accs)} & {mdl['trace_bits'][i]/1e3:.0f} & {mdl['vops'][i]/1e6:.2f} \\\\")
        open(f'{TAB}/tab_model_{name}.tex', 'w').write('\n'.join(lines) + '\n')
        print(name, 'total', mdl['flops'].sum() / 1e6, 'Z_s kb', [round(mdl['trace_bits'][s:].sum() / 1e3, 1) for s in range(4)],
              'V_s M', [round(mdl['vops'][s:].sum() / 1e6, 2) for s in range(4)], 'offl M', [round(mdl['flops'][s:].sum() / 1e6, 2) for s in range(4)],
              'mem16 MB', [round(16 * mdl['trace_bits'][s:].sum() / 8e6, 2) for s in range(4)], 'd_s kb', [mdl['out_bits'][s] / 1e3 for s in range(5)])


def table_T():
    D = parts('T')
    lines = []
    for th in ['0.85', '0.9', '0.95']:
        for m in ['2', '5']:
            key = f'{th}-{m}'
            if key not in D:
                continue
            o = D[key]
            g = lambda k: agg(o, 'TRUST-TH', k).mean()
            pc = pooled(o, 'TRUST-TH', 'crit'); pn = pooled(o, 'TRUST-TH', 'norm')
            def cell(p, eps):
                t = f"{100*p[0]:.3f} [{100*p[1]:.3f}, {100*p[2]:.3f}]" if p[3] > 0 else f"0 [0, {100*p[2]:.3f}]"
                return r"\textbf{" + t + "}" if p[1] > eps else t
            row = [th if m == '2' else '', m, f"{g('cost'):.3f}$\\pm${tci(agg(o, 'TRUST-TH', 'cost')):.3f}",
                   f"{100*g('met'):.1f}", f"{100*g('local'):.1f}", cell(pc, 1e-3), cell(pn, 1e-2)]
            lines.append(' & '.join(row) + r' \\')
            print('T', th, m, row)
        if th != '0.95':
            lines.append(r'\midrule')
    open(f'{TAB}/tab_trustth.tex', 'w').write('\n'.join(lines) + '\n')
    # IATO reference from the main sweep at N=40
    A = parts('A')['40']
    print('T ref IATO N=40: cost %.3f met %.3f' % (agg(A, 'IATO', 'cost').mean(), agg(A, 'IATO', 'met').mean()),
          'crit', pooled(A, 'IATO', 'crit')[:3])


def table_P():
    Dp = parts('P'); Dw = parts('W')
    o, b = Dp['4.0'], Dw['4.0']
    for nm in ['IATO', 'IATO-BIN', 'TRUST-TH', 'MAX-PROT']:
        f = lambda d, k: agg(d, nm, k).mean()
        print('P', nm, 'int32-bias: cost %.3f trace %.3f reexec %.3f local %.3f met %.3f | default: cost %.3f trace %.3f local %.3f met %.3f' % (
            f(o, 'cost'), f(o, 'mode_tr'), f(o, 'mode_rx'), f(o, 'local'), f(o, 'met'),
            f(b, 'cost'), f(b, 'mode_tr'), f(b, 'local'), f(b, 'met')))
    print('P IATO crit', pooled(o, 'IATO', 'crit')[:5])


if __name__ == '__main__':
    which = sys.argv[1:] or ['MOD', 'F', 'EG', 'A', 'B', 'W', 'S', 'M', 'C', 'H', 'D', 'T', 'P']
    fns = {'MOD': table_models, 'F': table_F, 'EG': fig_conv_runtime, 'A': fig_A, 'B': fig_B, 'W': fig_bandwidth,
           'S': table_S, 'M': table_M, 'C': fig_trust, 'H': fig_robust, 'D': table_D, 'T': table_T, 'P': table_P}
    for w_ in which:
        fns[w_]()
