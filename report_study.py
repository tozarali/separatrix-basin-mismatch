"""Build the plots and tables in SPEC.md section 6 from one result cohort."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from basin_trace import Model, disc_separatrices, ref_separatrices, section_mismatch
from parallel import add_workers_argument, process_pool
from run_study import CHECK_IDS, study_thetas


PARAMETERS = ('eps', 'c', 'h', 'theta', 'R')
TIMINGS = ('t_ref_curve', 't_ref_sections', 't_trace', 't_ref_mc', 't_mc', 't_ref_checks', 't_checks')


def load_rows(path, preview):
    with path.open(encoding='utf-8', newline='') as source:
        rows = [row for row in csv.DictReader(source)
                if row['trace_v'] and row['mc_mean'] and row['bad_lines'] == '0'
                and all(math.isfinite(float(row[key])) for key in ('trace_v', 'mc_mean', 'mc_se'))
                and (preview or (
                    row['mode'] == 'study' and row['flag'] == 'OK'
                    and all(row.get(check) == ('N/A' if check == 'C7' and float(row['eps']) != 0 else 'PASS')
                            for check in CHECK_IDS)))]
    settings = {tuple(row[key] for key in ('mode', 'mc_power', 'reps', 'nlines', 'nseed')) for row in rows}
    if len(settings) > 1:
        raise ValueError('Use a CSV with a single mode, Sobol budget, section count, and seed count')
    return [{**row, **{key: float(row[key]) for key in (*PARAMETERS, 'trace_v', 'mc_mean', 'mc_se')}}
            for row in rows]


def boxed_subplots(figsize):
    figure, ax = plt.subplots(figsize=figsize, layout='constrained')
    ax.grid(False, which='both', axis='both')
    ax.spines[:].set_visible(True)
    ax.tick_params(axis='both', which='both', bottom=True, top=True, left=True, right=True)
    return figure, ax


def save(figure, path):
    figure.savefig(path, bbox_inches='tight')
    plt.close(figure)


def separatrix_plot(row, out, suffix):
    eps, c, h, theta, R = (row[key] for key in PARAMETERS)
    model = Model(c=c, eps=eps)
    ref = ref_separatrices(model, R)
    disc = disc_separatrices(model, h, theta, R, nseed=int(row['nseed']))
    nlines = int(row['nlines'])
    sections = section_mismatch(model, h, theta, R, nlines, ref=ref, disc=disc, collect_intervals=True)
    if sections['bad_lines']:
        raise ValueError('The selected separatrix figure has invalid sections')
    figure, ax = boxed_subplots((5, 5))
    intervals = sections['intervals']
    if intervals:
        x, lo, hi = zip(*intervals)
        ax.vlines(x, lo, hi, color='#dca865', linewidth=0.8, label='Mismatch sections')
    for curves, color, title in ((ref, '#172c44', 'Continuous'), (disc, '#a64532', 'Discrete')):
        for i, (x, v) in enumerate(curve.T for curve in curves):
            ax.plot(x, v, color=color, linewidth=1, label=title if i == 0 else None)
    ax.set(xlim=(-R, R), ylim=(-R, R), xlabel='$x$', ylabel='$v$', aspect='equal',
           title=f'ε={eps:g}, c={c:g}, h={h:g}, θ={theta:.5g}, R={R:g}{suffix}')
    ax.legend(loc='upper right')
    save(figure, out / 'separatrices.pdf')


def scatter_plot(rows, out, suffix):
    figure, ax = boxed_subplots((5, 5))
    ax.errorbar([100 * r['mc_mean'] for r in rows], [100 * r['trace_v'] for r in rows],
                xerr=[100 * r['mc_se'] for r in rows], fmt='.', color='#225577', alpha=0.7)
    limit = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, limit], [0, limit], linestyle='--', color='#555555', linewidth=1)
    ax.set(xlim=(0, limit), ylim=(0, limit), aspect='equal', xlabel='Scrambled Sobol mismatch (%)',
           ylabel='Vertical-section mismatch (%)', title=f'Trace versus Sobol{suffix}')
    save(figure, out / 'trace_vs_sobol.pdf')


def theta_report(rows, out, suffix):
    panels = defaultdict(lambda: defaultdict(list))
    for row in rows:
        panels[row['eps'], row['c'], row['R']][row['h']].append(row)
    minima = []
    with PdfPages(out / 'mismatch_vs_theta.pdf') as pdf:
        for (eps, c, R), by_h in sorted(panels.items()):
            figure, ax = boxed_subplots((6, 4))
            for h, cases in sorted(by_h.items()):
                cases.sort(key=lambda row: row['theta'])
                line, = ax.plot([r['theta'] for r in cases], [100 * r['trace_v'] for r in cases],
                                '-o', markersize=3, label=f'h={h:g}')
                if {r['theta'] for r in cases} == set(study_thetas(eps, c)):
                    minimum = min(r['trace_v'] for r in cases)
                    for row in cases:
                        if row['trace_v'] == minimum:
                            ax.plot(row['theta'], 100 * minimum, '*', color=line.get_color(), markersize=10)
                            minima.append(row)
            ax.set(xlabel='θ', ylabel='Vertical-section mismatch (%)',
                   title=f'ε={eps:g}, c={c:g}, R={R:g}{suffix}', xlim=(-0.03, 1.03))
            ax.legend()
            pdf.savefig(figure)
            plt.close(figure)
    write_table(out / 'argmin_theta.csv', PARAMETERS + ('trace_v', 'flag'), minima)


def write_table(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def cost_report(rows, out):
    measured = []
    for row in rows:
        if not all(row.get(key) for key in TIMINGS):
            continue
        t = {key: float(row[key]) for key in TIMINGS}
        measured.append(dict(row, **t,
                             t_trace_uncached=t['t_ref_curve'] + t['t_ref_sections'] + t['t_trace'],
                             t_mc_uncached=t['t_ref_mc'] + t['t_mc']))
    write_table(out / 'cost.csv', PARAMETERS + ('mc_power', 'reps', 'nlines', 'nseed', 'flag')
                + TIMINGS + ('t_trace_uncached', 't_mc_uncached'), measured)
    return len(measured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--preview', action='store_true', help='show provisional rows, labelled Preview')
    parser.add_argument('--case', type=float, nargs=5, metavar=('EPS', 'C', 'H', 'THETA', 'R'))
    add_workers_argument(parser)
    args = parser.parse_args()
    try:
        rows = load_rows(args.csv, args.preview)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    if not rows:
        parser.error('No eligible rows. Use --preview for preliminary work.')
    selected = rows[0]
    if args.case:
        selected = next((row for row in rows if all(abs(row[k] - v) < 1e-12
                                                     for k, v in zip(PARAMETERS, args.case))), None)
        if selected is None:
            parser.error('Selected separatrix case is absent from the report rows')
    out = args.output_dir or Path('results') / ('preview' if args.preview else 'report')
    out.mkdir(parents=True, exist_ok=True)
    suffix = ' (preview)' if args.preview else ''
    figures = ((separatrix_plot, selected), (scatter_plot, rows), (theta_report, rows))
    with process_pool(args.workers, len(figures)) as pool:
        if pool is None:
            for render, data in figures:
                render(data, out, suffix)
            measured = cost_report(rows, out)
        else:
            jobs = [pool.submit(render, data, out, suffix) for render, data in figures]
            measured = cost_report(rows, out)
            for job in jobs:
                job.result()
    print(f'{len(rows)} result rows, {measured} timed rows -> {out.resolve()}')


if __name__ == '__main__':
    main()
