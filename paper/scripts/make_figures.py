"""Build every manuscript figure from the archived CSVs of the repository root.

Usage:  python make_figures.py REPO_ROOT  OUTPUT_DIR
Only Figure 1 runs new computations (one continuous and two discrete traces with
the locked algorithm of basin_trace.py); every other panel reads archived results.
Figure 6 reads smallbox.json written by small_box_limit.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

PKG, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(PKG))
from basin_trace import Model, disc_separatrices, ref_separatrices, section_mismatch  # noqa: E402
from theory.leading_order import coefficient, trace_integrals  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
RES = PKG / 'results'
ev = pd.read_csv(RES / 'publication_evidence.csv')
grid = pd.read_csv(RES / 'publication_theta_grid.csv')

INK, MUTED, GRIDC = '#1f1f1f', '#6b6b6b', '#e3e3e3'
CAT = ['#257de0', '#f47230', '#00b894', '#f2a600']          # validated categorical slots 1-4
BLUES = ['#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#0e3d7e']  # ordinal ramp for h
MARKERS = ['o', 's', '^', 'D', 'v']
HS = [0.1, 0.2, 0.3, 0.4, 0.5]

plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9.5,
    'axes.labelsize': 10, 'axes.titlesize': 9.5, 'legend.fontsize': 8,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'axes.edgecolor': INK, 'axes.linewidth': 0.8,
    'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': False, 'ytick.minor.visible': False,
    'axes.grid': False, 'axes.spines.top': True, 'axes.spines.right': True,
    'lines.linewidth': 1.4, 'legend.frameon': False, 'savefig.dpi': 300,
})


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: separatrices
def fig_separatrices():
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from basin_trace import crossings, label_ref
    eps, c, h, R = 0.0, 0.15, 0.4, 2.0
    M = Model(c, eps)
    ref = ref_separatrices(M, R)
    # flow basins on a grid (reference labels), shown as pale tints
    g = np.linspace(-R, R, 161)
    X, Y = np.meshgrid(g, g)
    lab = label_ref(M, X.ravel(), Y.ravel()).reshape(X.shape)
    tint = ListedColormap(['#f3f3f3', '#dbe8f7', '#fbe5d3'])        # unresolved, left (-1), right (+1)
    MISS = '#b3262e'
    fig = plt.figure(figsize=(7.2, 3.9), layout='constrained')
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1))
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
    store = {}
    for ax, theta, tag in zip(axes[:2], (1.0, 0.25), ('(a)', '(b)')):
        disc = disc_separatrices(M, h, theta, R)
        sec = section_mismatch(M, h, theta, R, 400, 0, ref, disc, collect_intervals=True)
        assert sec['bad_lines'] == 0
        store[theta] = (disc, sec)
        ax.pcolormesh(X, Y, np.where(lab < 0, 1, np.where(lab > 0, 2, 0)), cmap=tint, vmin=0, vmax=2,
                      shading='auto', rasterized=True)
        x, lo, hi = zip(*sec['intervals'])
        ax.vlines(x, lo, hi, color=MISS, linewidth=1.1, alpha=0.9)
        for i, P in enumerate(ref):
            ax.plot(P[:, 0], P[:, 1], color=INK, lw=0.9)
        for P in disc:
            ax.plot(P[:, 0], P[:, 1], color='#1d4ed8', ls=(0, (4, 2)), lw=0.9)
        ax.plot([M.xl, M.xr], [0, 0], 'o', color=INK, ms=4, zorder=5)
        ax.plot([M.xs], [0], 'D', color='white', mec=INK, ms=4.5, zorder=5)
        ax.set(xlim=(-R, R), ylim=(-R, R), aspect='equal', xlabel='$x$')
        ax.set_title(rf'{tag} $\theta={theta:g}$:  $M_h={100*sec["mismatch"]:.2f}\%$', loc='left')
    axes[0].set_ylabel('$v$')
    axes[1].set_yticklabels([])
    # zoom window with one section line (theta = 1)
    disc, sec = store[1.0]
    iv = [t for t in sec['intervals'] if abs(t[0]) < 1.6 and abs(0.5 * (t[1] + t[2])) < 1.5]
    x0, ylo, yhi = max(iv, key=lambda t: t[2] - t[1])
    mine = [(ll, hh) for q, ll, hh in sec['intervals'] if q == x0]
    half = max(2.4 * (yhi - ylo), 0.22)
    yc = 0.5 * (ylo + yhi)
    win = (x0 - half, x0 + half, yc - half, yc + half)
    axes[0].add_patch(Rectangle((win[0], win[2]), win[1] - win[0], win[3] - win[2], fill=False,
                                ec='black', lw=0.9, ls='-'))
    axes[0].text(win[1] + 0.06, win[3], '(c)', fontsize=9, ha='left', va='top')
    ax = axes[2]
    xs_ = np.linspace(win[0], win[1], 60)
    ys_ = np.linspace(win[2], win[3], 60)
    XX, YY = np.meshgrid(xs_, ys_)
    labz = label_ref(M, XX.ravel(), YY.ravel()).reshape(XX.shape)
    ax.pcolormesh(XX, YY, np.where(labz < 0, 1, np.where(labz > 0, 2, 0)), cmap=tint, vmin=0, vmax=2,
                  shading='auto', rasterized=True)
    for P in ref:
        ax.plot(P[:, 0], P[:, 1], color=INK, lw=1.3)
    for P in disc:
        ax.plot(P[:, 0], P[:, 1], color='#1d4ed8', ls=(0, (4, 2)), lw=1.3)
    cr_ref = np.concatenate([crossings(P, 0, x0, R) for P in ref])
    cr_dsc = np.concatenate([crossings(P, 0, x0, R) for P in disc])
    ax.axvline(x0, color='0.35', lw=0.7, ls=':')
    for ll, hh in mine:
        ax.plot([x0, x0], [ll, hh], color=MISS, lw=4.0, solid_capstyle='butt', zorder=6)
    ax.plot(np.full(cr_ref.size, x0), cr_ref, 'o', color=INK, ms=4.2, mfc='white', mew=1.1, zorder=7)
    ax.plot(np.full(cr_dsc.size, x0), cr_dsc, 's', color='#1d4ed8', ms=3.8, mfc='white', mew=1.1, zorder=7)
    ax.set(xlim=win[:2], ylim=win[2:], xlabel='$x$')
    ax.set_title(r'(c) zoom: one section $x=x_j$', loc='left')
    ax.text(x0 + 0.08 * half, yc, r'$L_j$', color=MISS, fontsize=11, va='center', ha='left', zorder=8,
            bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.8))
    handles = [Line2D([], [], color=INK, lw=1.2, label=r'$W^s$: flow separatrix'),
               Line2D([], [], color='#1d4ed8', lw=1.2, ls=(0, (4, 2)), label=r'$W^s_h$: scheme separatrix'),
               Line2D([], [], color=MISS, lw=3, label='wrong-well set (label XOR), length $L_j$'),
               Patch(fc='#dbe8f7', ec='0.6', label='flow basin: left well'),
               Patch(fc='#fbe5d3', ec='0.6', label='flow basin: right well'),
               Line2D([], [], marker='o', color=INK, ls='none', ms=4, label='wells'),
               Line2D([], [], marker='D', mfc='white', mec=INK, color=INK, ls='none', ms=4.5, label='saddle'),
               Line2D([], [], marker='o', mfc='white', mec=INK, color=INK, ls='none', ms=4.5, label=r'crossing of $W^s$'),
               Line2D([], [], marker='s', mfc='white', mec='#1d4ed8', color='#1d4ed8', ls='none', ms=4.2, label=r'crossing of $W^s_h$')]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, handlelength=2.2, columnspacing=1.6)
    save(fig, 'fig1_separatrices')


# ---------------------------------------------------------------- Fig 2: trace vs Sobol
def fig_trace_vs_sobol():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.0), layout='constrained',
                               gridspec_kw=dict(width_ratios=(1.15, 1)))
    for h, col, mk in zip(HS, BLUES, MARKERS):
        d = ev[ev.h == h]
        a.errorbar(d.mc_mean, d.trace_mean, xerr=d.mc_se, fmt=mk, ms=3, mfc=col, mec='white',
                   mew=0.3, ecolor=col, elinewidth=0.5, label=f'$h={h:g}$')
    lim = (5e-7, 0.5)
    a.plot(lim, lim, color=MUTED, lw=0.8, ls='--', zorder=0)
    a.set(xscale='log', yscale='log', xlim=lim, ylim=lim, aspect='equal',
          xlabel='Scrambled Sobol estimate', ylabel='Trace estimate (direction mean)')
    a.set_title('(a) 660 cells', loc='left')
    a.legend(loc='upper left')
    z = ev.original_or_c5_followup_z.astype(float)
    bins = np.arange(-3, 3.01, 0.25)
    b.hist(z, bins=bins, color=CAT[0], edgecolor='white', linewidth=0.6)
    xs = np.linspace(-3, 3, 300)
    b.plot(xs, len(z) * 0.25 * np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1,
           label=r'$N(0,1)$ reference')
    b.set(xlabel='$z$ (C5 statistic)', ylabel='Cells', xlim=(-3, 3))
    b.set_title('(b) C5 $z$-scores', loc='left')
    b.legend(loc='upper left')
    save(fig, 'fig2_trace_vs_sobol')


# ---------------------------------------------------------------- Fig 3: M/h^2 vs theta
def fig_theta_curves():
    rows = [(0.0, 0.15), (0.1, 0.60)]
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.6), layout='constrained')
    for i, (eps, c) in enumerate(rows):
        for j, R in enumerate((1.0, 1.5, 2.0)):
            ax = axes[i, j]
            d = ev[(ev.eps == eps) & (ev.c == c) & (ev.R == R)].sort_values('theta')
            branches = trace_integrals(Model(c, eps), R)
            tt = np.linspace(0, 1, 201)
            ax.plot(tt, [coefficient(branches, t, R) for t in tt], color=INK, lw=1.1,
                    label=r'$K_R(\theta)$ (leading order)', zorder=3)
            K = d[d.h == 0.1]
            assert np.allclose([coefficient(branches, t, R) for t in K.theta], K.predicted / 0.01, rtol=1e-6)
            for h, col, mk in zip(HS, BLUES, MARKERS):
                dh = d[d.h == h]
                ax.plot(dh.theta, dh.trace_mean / h**2, mk, color=col, ms=3.6, mec='white', mew=0.3,
                        ls='none', label=f'trace, $h={h:g}$')
            th = grid[(grid.eps == eps) & (grid.c == c) & (grid.R == R) & (grid.h == 0.1)].theta_theory.iloc[0]
            ax.axvline(th, color=CAT[1], lw=0.8, ls=':')
            ax.set_title(rf'$\epsilon={eps:g}$, $c={c:g}$, $R={R:g}$', loc='left')
            ax.set_xlim(-0.05, 1.05)
            if i == 1:
                ax.set_xlabel(r'$\theta$')
            if j == 0:
                ax.set_ylabel(r'$M_h/h^2$')
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc='outside lower center', ncol=6, fontsize=7, handlelength=1.5)
    save(fig, 'fig3_theta_curves')


# ---------------------------------------------------------------- Fig 4: error vs h
def fig_error_vs_h():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), layout='constrained')
    data = [ev[ev.h == h].relative_abs_error.values * 100 for h in HS]
    bp = a.boxplot(data, positions=range(5), widths=0.5, patch_artist=True, showfliers=True,
                   flierprops=dict(marker='.', ms=2, mfc=MUTED, mec=MUTED),
                   medianprops=dict(color=INK, lw=1))
    for patch, col in zip(bp['boxes'], BLUES):
        patch.set(facecolor=col, edgecolor=MUTED, lw=0.6)
    a.set_xticks(range(5), [f'{h:g}' for h in HS])
    a.set(yscale='log', xlabel='$h$', ylabel=r'$|h^2K_R/M_h-1|$ (%)')
    a.set_title('(a) relative error, all 660 cells', loc='left')
    for k, (col, c) in enumerate(zip(CAT, (0.05, 0.15, 0.30, 0.60))):
        med = [ev[(ev.h == h) & (ev.c == c)].relative_abs_error.median() * 100 for h in HS]
        b.plot(HS, med, MARKERS[k] + '-', color=col, ms=4, mec='white', mew=0.3, label=f'$c={c:g}$')
    med = [ev[ev.h == h].relative_abs_error.median() * 100 for h in HS]
    b.plot(HS, med, 'o-', color=INK, ms=4, lw=1.6, label='all')
    ref = med[0] * (np.array(HS) / 0.1) ** 2
    b.plot(HS, ref, color=MUTED, ls='--', lw=0.8, label=r'slope 2')
    b.set(xscale='log', yscale='log', xlabel='$h$', ylabel='median relative error (%)')
    b.set_xticks(HS, [f'{h:g}' for h in HS]); b.minorticks_off()
    b.set_title('(b) medians by damping', loc='left')
    b.legend(loc='upper left', ncol=2)
    save(fig, 'fig4_error_vs_h')


# ---------------------------------------------------------------- Fig 5: theta selection
def fig_selection():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), layout='constrained',
                           gridspec_kw=dict(width_ratios=(1, 1)))
    g = grid[grid.h == 0.1]
    for k, R in enumerate((1.0, 1.5, 2.0)):
        for eps, ls, fill in ((0.0, '-', CAT[k]), (0.1, ':', 'white')):
            d = g[(g.R == R) & (g.eps == eps)].sort_values('c')
            a.plot(d.c, d.theta_theory, MARKERS[k], ls=ls, color=CAT[k], mfc=fill, ms=4.5,
                   label=rf'$R={R:g}$, $\epsilon={eps:g}$')
    cs = np.linspace(0.04, 0.62, 100); s = np.sqrt(cs**2 + 4)
    a.plot(cs, (2*s - cs) / (2*s + cs), color=MUTED, lw=0.8, ls='--', label=r'$\theta_*(c)$')
    a.set(xlabel='$c$', ylabel=r'selected $\theta$ (theory, $h=0.1$)', ylim=(-0.06, 1.06))
    a.set_title('(a) leading-order choice', loc='left')
    a.legend(fontsize=6.3, ncol=1, loc='center left', bbox_to_anchor=(1.0, 0.5))
    for k, R in enumerate((1.0, 1.5, 2.0)):
        d = grid[grid.R == R].groupby('h').reduction_vs_theta_1
        med, lo, hi = (100 * d.median(), 100 * d.min(), 100 * d.max())
        b.fill_between(HS, lo.values, hi.values, color=CAT[k], alpha=0.15, lw=0)
        b.plot(HS, med.values, MARKERS[k] + '-', color=CAT[k], ms=4, mec='white', mew=0.3,
               label=f'$R={R:g}$ (median, range)')
    b.set(xlabel='$h$', ylabel=r'reduction vs. $\theta=1$ (%)', ylim=(-3, 100))
    b.set_xticks(HS, [f'{h:g}' for h in HS])
    b.set_title(r'(b) trace mismatch at chosen $\theta$', loc='left')
    b.legend(loc='upper left', bbox_to_anchor=(0, 0.93))
    save(fig, 'fig5_selection')


# ---------------------------------------------------------------- Fig 6: small-box limit
def fig_small_box():
    data = json.loads((OUT.parent / 'scripts' / 'smallbox.json').read_text())
    fig, ax = plt.subplots(figsize=(4.6, 3.0), layout='constrained')
    ax.axhspan(0, 1, color=GRIDC, alpha=0.5, lw=0)
    for k, (c, d) in enumerate(sorted(data.items(), key=lambda t: float(t[0]))):
        R = [r['R'] for r in d['rows']]; lo = [r['lo'] for r in d['rows']]
        ax.plot(R, lo, MARKERS[k] + '-', color=CAT[k], ms=2.6, lw=1, label=f'$c={float(c):g}$')
        ax.axhline(d['theta_star'], color=CAT[k], lw=0.7, ls='--', xmax=0.18)
    ax.set(xlabel='$R$', ylabel=r'weighted median of $-I_A/I_B$', ylim=(-0.6, 5.2), xlim=(0, 2.02))
    ax.set_title(r'Unrestricted leading-order optimum ($\epsilon=0$); dashes: $\theta_*$', loc='left')
    ax.legend(loc='upper right', ncol=2)
    save(fig, 'fig6_small_box')


for f in (fig_separatrices, fig_trace_vs_sobol, fig_theta_curves, fig_error_vs_h, fig_selection, fig_small_box):
    f(); print('done', f.__name__, flush=True)
