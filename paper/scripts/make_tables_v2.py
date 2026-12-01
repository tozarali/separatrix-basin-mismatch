"""New tables of version 2, written from the archived CSVs (no hand-typed numbers).
Usage: python make_tables_v2.py REPO_ROOT OUTPUT_DIR"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PKG, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
ev = pd.read_csv(PKG / 'results' / 'publication_evidence.csv')
rem = pd.read_csv(PKG / 'results' / 'theory_remainder_check.csv')


def write(name, body):
    (OUT / f'{name}.tex').write_text(body, encoding='utf-8')


def pct(x):
    return f'{100 * x:.1f}'


# ---- fixed theta versus the K_R rule (excess of the traced rate over the best tested candidate in the group)
def fixed():
    rows = []
    five = [0, 0.25, 0.5, 0.75, 1]
    ev5 = ev[np.isin(np.round(ev.theta, 6), five)]          # common candidate set: no theta_* for any rule
    for key, d in ev5.groupby(['eps', 'c', 'h', 'R']):
        assert len(d) == 5
        best = d.trace_mean.min()
        r = dict(h=key[2], R=key[3], rule=d.loc[d.predicted.idxmin()].trace_mean / best - 1)
        for th in (0, 0.25, 0.5, 0.75, 1):
            r[th] = d[np.isclose(d.theta, th)].trace_mean.iloc[0] / best - 1
        rows.append(r)
    G = pd.DataFrame(rows)
    print(G.groupby('R')[['rule', 0, 0.25, 0.5, 0.75, 1]].median().round(4))
    lines = []
    for label, sub in (('all 120 groups', G), ('$h\\le0.2$ (48 groups)', G[G.h <= 0.2])):
        lines.append(f'\\multicolumn{{4}}{{l}}{{\\emph{{{label}}}}} \\\\')
        for name, col in (('$K_R$ rule', 'rule'), ('fixed $\\theta=0$', 0), ('fixed $\\theta=0.25$', 0.25),
                          ('fixed $\\theta=0.5$', 0.5), ('fixed $\\theta=0.75$', 0.75), ('fixed $\\theta=1$', 1)):
            x = sub[col]
            lines.append(f'{name} & {pct(x.median())} & {pct(x.quantile(0.9))} & {pct(x.max())} \\\\')
        lines.append('\\addlinespace')
    body = ('\\begin{tabular}{lrrr}\n\\toprule\n & median & 90th pct. & maximum \\\\\n\\midrule\n'
            + '\n'.join(lines[:-1]) + '\n\\bottomrule\n\\end{tabular}\n')
    write('tab_fixed', body)


# ---- scaling of the absolute error with h
def scaling():
    d = ev.assign(a4=(ev.trace_mean - ev.predicted).abs() / ev.h ** 4)
    q = d.groupby('h').a4.quantile([0.5, 0.9, 1.0]).unstack()
    slopes = []
    for _, g in ev.groupby(['eps', 'c', 'R', 'theta']):
        g = g.sort_values('h')
        e = (g.trace_mean - g.predicted).abs().values
        slopes.append(np.polyfit(np.log(g.h.values), np.log(e), 1)[0])
    s = np.array(slopes)
    rows = [f'{h:g} & {r[0.5]:.3f} & {r[0.9]:.3f} & {r[1.0]:.3f} \\\\' for h, r in q.iterrows()]
    body = ('\\begin{tabular}{rrrr}\n\\toprule\n$h$ & median & 90th pct. & maximum \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    write('tab_scaling', body)
    stats = (f'\\newcommand{{\\slopeMedian}}{{{np.median(s):.2f}}}\n'
             f'\\newcommand{{\\slopeLo}}{{{np.percentile(s, 25):.2f}}}\n'
             f'\\newcommand{{\\slopeHi}}{{{np.percentile(s, 75):.2f}}}\n'
             f'\\newcommand{{\\slopeFrac}}{{{100 * ((s > 3) & (s < 5)).mean():.0f}}}\n'
             f'\\newcommand{{\\slopeN}}{{{len(s)}}}\n')
    write('stats_scaling', stats)


# ---- small-h remainder check
def remainder():
    lines = []
    for th, d in rem.groupby('theta'):
        for _, r in d.iterrows():
            lines.append(f"{th:g} & {r.h:g} & {r.M:.6f} & {r.h**2 * r.K:.6f} & {(r.M - r.h**2 * r.K) / r.h**4:+.3f} \\\\")
        lines.append('\\addlinespace')
    body = ('\\begin{tabular}{rrrrr}\n\\toprule\n$\\theta$ & $h$ & $M_h$ & $h^2K_R$ & $(M_h-h^2K_R)/h^4$ \\\\\n\\midrule\n'
            + '\n'.join(lines[:-1]) + '\n\\bottomrule\n\\end{tabular}\n')
    write('tab_remainder', body)


fixed(); scaling(); remainder()
print('tables written to', OUT)
