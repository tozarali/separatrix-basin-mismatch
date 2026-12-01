"""Write the LaTeX tables of the manuscript directly from the archived CSVs.

Usage:  python make_tables.py REPO_ROOT  OUTPUT_DIR
No number in tables/*.tex is typed by hand.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
RES = PKG / 'results'
ev = pd.read_csv(RES / 'publication_evidence.csv')
grid = pd.read_csv(RES / 'publication_theta_grid.csv')
st = pd.read_csv(RES / 'study_completed.csv')
c4 = pd.read_csv(RES / 'c4_followup.csv')
c5 = pd.read_csv(RES / 'c5_followup_p18.csv')
a2 = pd.read_csv(RES / 'a2_small_box.csv')
HS = [0.1, 0.2, 0.3, 0.4, 0.5]


def sci(x, d=2):
    if x == 0:
        return '$0$'
    m, e = f'{x:.{d}e}'.split('e')
    return f'${m}\\times10^{{{int(e)}}}$'


def write(name, body):
    (OUT / f'{name}.tex').write_text(body, encoding='utf-8')


# ------------------------------------------------------------ acceptance checks
def checks():
    rows = []
    desc = {
        'C1': ('round-trip $\\|\\Phi_h(\\Phi_{-h}(z))-z\\|_\\infty$', '$<10^{-10}$', sci(st.roundtrip.max())),
        'C2': ('parity of crossings vs.\\ end labels', '0 bad lines', f"{int(st.bad_lines.max())} bad lines"),
        'C3': ('vertical vs.\\ horizontal sections (400)', '$<5\\times10^{-4}$', sci(st.c3_delta.max())),
        'C4': ('400 vs.\\ 1000 sections', '$<2\\times10^{-4}$', sci(st.c4_delta.max())),
        'C5': ('trace vs.\\ scrambled Sobol', '$|z|<3$',
               f"${st[st.C5 == 'PASS'].z.abs().max():.2f}$ (passing); "
               f"{int(((st.C5 == 'FAIL') & (st.mc_mean == 0)).sum())} zero-event cells"),
        'C6': ('reference $\\Delta t$, RK4 step, horizon', '$<10^{-4}$, no label change', sci(st.c6_delta.max())),
        'C7': ('branch symmetry ($\\epsilon=0$)', '$\\le10^{-4}$', sci(st.c7_delta.max())),
    }
    for c, (d, tol, worst) in desc.items():
        vc = st[c].value_counts()
        n = int(vc.get('PASS', 0)); tot = int(vc.sum()) if c != 'C7' else int(vc.get('PASS', 0) + vc.get('FAIL', 0))
        rows.append(f'{c} & {d} & {tol} & {n}/{tot} & {worst} \\\\')
    body = ('\\begin{tabular}{l>{\\raggedright\\arraybackslash}p{4.3cm}>{\\raggedright\\arraybackslash}p{2.7cm}r>{\\raggedright\\arraybackslash}p{3.3cm}}\n\\toprule\n'
            'Check & Quantity & Tolerance & Pass & Worst value \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    write('tab_checks', body)


# ------------------------------------------------------------ follow-ups
def followups():
    lines = [
        f"Cells failing C4 at baseline & {len(c4)} \\\\",
        f"\\quad of which also failing C3 & {int((c4.C3_original == 'FAIL').sum())} \\\\",
        f"\\quad 2500-section check passed & {int((c4.dense_trace_check == 'PASS').sum())}/{len(c4)} \\\\",
        f"\\quad max.\\ vertical--horizontal gap at 2500 & {sci(c4.axis_delta_2500.max())} \\\\",
        f"\\quad max.\\ 1000 vs.\\ 2500 difference & {sci(c4.resolution_delta.max())} \\\\",
        f"\\quad invalid sections / unresolved labels & {int(c4.bad_lines_2500.sum() + c4.bad_lines_1000.sum())} / "
        f"{int(c4.unresolved_ref_2500.sum() + c4.unresolved_disc_2500.sum())} \\\\",
        "\\midrule",
        f"Cells failing C5 at baseline & {len(c5)} \\\\",
        f"\\quad rerun with $8\\times2^{{18}}$ points, C1--C7 passed & {int((c5.flag == 'OK').sum())}/{len(c5)} \\\\",
        f"\\quad mismatch events per cell & {int((c5.mc_mean * 8 * 2**18).round().min())}--"
        f"{int((c5.mc_mean * 8 * 2**18).round().max())} \\\\",
        f"\\quad max.\\ $|z|$ & ${c5.z.abs().max():.2f}$ \\\\",
    ]
    write('tab_followups', '\\begin{tabular}{lr}\n\\toprule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')


# ------------------------------------------------------------ theory accuracy by h
def accuracy():
    rows = []
    for h in HS:
        d = ev[ev.h == h]; g = grid[grid.h == h]
        match = np.isclose(g.theta_theory, g.theta_trace_mean).sum()
        rows.append(
            f"{h:g} & {d.h.size} & {100*d.relative_abs_error.median():.2f} & {100*d.relative_abs_error.quantile(0.9):.2f} & "
            f"{100*d.relative_abs_error.max():.2f} & {(d.predicted/d.trace_mean).mean():.4f} & "
            f"{match}/{len(g)} & {100*g.reduction_vs_theta_1.median():.2f} & {100*g.relative_loss_vs_grid_best.max():.2f} \\\\")
    body = ('\\begin{tabular}{rrrrrrrrr}\n\\toprule\n'
            ' & & \\multicolumn{4}{c}{$h^2K_R$ vs.\\ trace (cells)} & \\multicolumn{3}{c}{$\\theta$ selection (groups)} \\\\\n'
            '\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}\n'
            '$h$ & cells & med.\\ \\% & 90th \\% & max \\% & mean ratio & agree & red.\\ \\% & loss \\% \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    write('tab_accuracy', body)


# ------------------------------------------------------------ rare events
def rare():
    rows = []
    for _, r in c5.iterrows():
        ev_n = int(round(r.mc_mean * 8 * 2**18))
        rows.append(f"{r.eps:g} & {r.c:g} & {r.h:g} & {r.theta:.4f} & {r.R:g} & {sci(r.trace_v)} & "
                    f"{sci(r.mc_mean)} & {sci(r.mc_se)} & {ev_n} & ${r.z:+.2f}$ \\\\")
    body = ('\\begin{tabular}{rrrrrllllr}\n\\toprule\n'
            '$\\epsilon$ & $c$ & $h$ & $\\theta$ & $R$ & trace (v, 400) & Sobol mean & s.e. & events & $z$ \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    write('tab_rare', body)


# ------------------------------------------------------------ A2
def a2tab():
    rows = []
    for _, r in a2.iterrows():
        rows.append(f"{int(r.nlines)} & {'vertical' if r.axis == 0 else 'horizontal'} & {sci(r.mismatch, 3)} & "
                    f"{sci(r.local_or_mixed, 3)} & {sci(r.returning_only, 3)} & {100*r.returning_only/r.mismatch:.3f} \\\\")
    body = ('\\begin{tabular}{rlllll}\n\\toprule\n'
            'Sections & Direction & $M_h$ & local/mixed & returning only & returning \\% \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    write('tab_a2', body)


# ------------------------------------------------------------ timings
def timing():
    keys = [('t_ref_curve', 'continuous separatrix (per group)'),
            ('t_ref_sections', 'reference labels of section endpoints (per group)'),
            ('t_trace', 'discrete separatrix, scheme labels, XOR (per cell)'),
            ('t_ref_mc', 'reference labels of $8\\times2^{14}$ Sobol points (per group)'),
            ('t_mc', 'scheme labels of Sobol points (per cell)'),
            ('t_checks', 'checks C3--C7 (per cell)')]
    rows = [f"{lab} & {st[k].median():.2f} & {st[k].min():.2f} & {st[k].max():.2f} \\\\" for k, lab in keys]
    body = ('\\begin{tabular}{lrrr}\n\\toprule\nStage & median (s) & min (s) & max (s) \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    write('tab_timing', body)


# ------------------------------------------------------------ appendix: full theta grid at h=0.1 and 0.2
def appendix():
    rows = []
    for _, r in grid[grid.h <= 0.2].iterrows():
        mark = '' if np.isclose(r.theta_theory, r.theta_trace_mean) else '$^\\dagger$'
        rows.append(f"{r.eps:g} & {r.c:g} & {r.h:g} & {r.R:g} & {r.theta_theory:.4f}{mark} & {r.theta_trace_mean:.4f} & "
                    f"{r.runner_up_theta:.4f} & {sci(r.runner_up_gap)} & {sci(r.trace_minimum)} & {100*r.reduction_vs_theta_1:.1f} \\\\")
    body = ('\\begin{longtable}{rrrrrrrlll}\n'
            '\\caption{Per-group candidate selection for $h\\in\\{0.1,0.2\\}$ (source: \\texttt{publication\\_theta\\_grid.csv}). '
            'Trace values are direction means; ``gap'' is the trace difference between the best and second-best candidate; '
            '``red.'' is the reduction of the trace mismatch at the theory-selected $\\theta$ relative to $\\theta=1$.}'
            '\\label{tab:appendix}\\\\\n\\toprule\n'
            '$\\epsilon$ & $c$ & $h$ & $R$ & $\\theta$ (theory) & $\\theta$ (trace) & runner-up & gap & $M_h$ at best & red.\\ \\% \\\\\n'
            '\\midrule\\endfirsthead\n\\toprule\n'
            '$\\epsilon$ & $c$ & $h$ & $R$ & $\\theta$ (theory) & $\\theta$ (trace) & runner-up & gap & $M_h$ at best & red.\\ \\% \\\\\n'
            '\\midrule\\endhead\n\\bottomrule\\endfoot\n'
            + '\n'.join(rows) + '\n\\end{longtable}\n')
    write('tab_appendix', body)


for f in (checks, followups, accuracy, rare, a2tab, timing, appendix):
    f()
print('tables written to', OUT)
