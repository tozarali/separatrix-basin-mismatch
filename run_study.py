"""Run the pilot, the two-case preflight, or the SPEC.md section 6 study grid."""
import argparse
from concurrent.futures import as_completed
import csv
import itertools
from pathlib import Path
import time

import numpy as np
from scipy.stats import qmc

from basin_trace import (
    DiscreteTraceError, Model, NewtonConvergenceError, brute_force,
    disc_separatrices, label_ref, label_scheme, ref_separatrices, reference_label_changes,
    roundtrip_error, section_endpoints, section_mismatch,
)
from parallel import add_workers_argument, map_jobs, process_pool


KEY_FIELDS = ('mode', 'eps', 'c', 'h', 'theta', 'R', 'mc_power', 'reps', 'nlines', 'nseed')
FIELDS = KEY_FIELDS + (
    'h_abs_lam_s', 'c_over_sqrt_abs_Vpp', 'trace_v', 'trace_h',
    'bad_lines_v', 'bad_lines_h', 'bad_lines', 'endpoint_unresolved_ref',
    'endpoint_unresolved_disc', 'mc_unresolved_ref', 'mc_unresolved_disc', 'mc_unresolved',
    'newton_failed', 'mc_mean', 'mc_sd', 'mc_se_binom', 'mc_se', 'z',
    'roundtrip', 't_trace', 't_mc', 'flag', 'error',
)
CHECK_IDS = tuple(f'C{i}' for i in range(1, 8))
RESULTS_DIR = Path('results')
STUDY_GRID = ([0.0, 0.1], [0.05, 0.15, 0.30, 0.60], [0.1, 0.2, 0.3, 0.4, 0.5], [1.0, 1.5, 2.0])
VALIDATION_FIELDS = CHECK_IDS + (
    'c3_delta', 'c4_trace_v_1000', 'c4_trace_h_1000', 'c4_delta', 'c4_bad_lines',
    'c4_endpoint_unresolved_ref', 'c4_endpoint_unresolved_disc',
    'c6_trace_v_fine', 'c6_trace_h_fine', 'c6_delta', 'c6_bad_lines',
    'c6_end_label_changes_h', 'c6_end_label_changes_2T', 'c6_mc_label_changes_h', 'c6_mc_label_changes_2T',
    'c7_v_plus', 'c7_v_minus', 'c7_h_plus', 'c7_h_minus', 'c7_delta', 'c7_bad_lines',
    't_ref_curve', 't_ref_sections', 't_ref_mc', 't_ref_checks', 't_checks',
)

def study_thetas(eps, c):
    thetas = [0.0, 0.25, 0.5, 0.75, 1.0]
    if eps == 0:
        s = np.sqrt(c*c + 4)
        thetas.append((2*s - c) / (2*s + c))
    return thetas


def case_key(row):
    return (row['mode'], *(float(row[name]) for name in KEY_FIELDS[1:6]),
            *(int(row[name]) for name in KEY_FIELDS[6:]))


def reference_sections(M, R, nlines, pool=None):
    endpoints = [section_endpoints(R, nlines, axis) for axis in (0, 1)]
    return list(zip(endpoints, map_jobs(pool, label_points, itertools.repeat(M), endpoints)))

def label_points(M, points):
    return label_ref(M, points[:, 0], points[:, 1])


def sobol_chunks(points, workers):
    # RK4 advances each initial state independently. Keep replicate boundaries
    # for Monte Carlo statistics while distributing reference work within them.
    count = (workers + len(points) - 1) // len(points)
    return [np.array_split(p, min(count, len(p))) for p in points]


def sobol_labels(pool, M, chunks):
    results = map_jobs(pool, label_points, itertools.repeat(M), itertools.chain.from_iterable(chunks))
    return [np.concatenate(list(itertools.islice(results, len(parts)))) for parts in chunks]


def sobol_label_changes(pool, M, chunks, labels):
    label_pieces = (np.split(lr, np.cumsum([len(p) for p in parts[:-1]], dtype=int))
                    for parts, lr in zip(chunks, labels))
    return sum(map_jobs(pool, reference_label_changes, itertools.repeat(M),
                        itertools.chain.from_iterable(chunks), itertools.chain.from_iterable(label_pieces)))


def finished_cases(pool, pending, M, ref, points, labels, context):
    if pool is None or len(pending) == 1:
        for row in pending:
            yield run_case(row, M, ref, points, labels, context, pool)
        return
    jobs = [pool.submit(run_case, row, M, ref, points, labels, context) for row in pending]
    try:
        for job in as_completed(jobs):
            yield job.result()
    finally:
        for job in jobs:
            job.cancel()


def evaluate_sections(M, h, theta, R, ref, disc, sections, discrete_labels, check_symmetry=False):
    return [section_mismatch(M, h, theta, R, len(lr) // 2, axis, ref, disc, lr, ld, check_symmetry)
            for axis, ((_, lr), ld) in enumerate(zip(sections, discrete_labels))]


def scheme_section_labels(M, h, theta, sections):
    return [label_scheme(M, p[:, 0], p[:, 1], h, theta) for p, _ in sections]


def validation_row(row, M, h, theta, R, ref, disc, baseline, discrete_labels, context):
    rv, rh = baseline
    row['C1'] = 'PASS' if row['roundtrip'] < 1e-10 else 'FAIL'
    row['C2'] = 'PASS' if row['bad_lines'] == 0 else 'FAIL'
    row['c3_delta'] = abs(rv['mismatch'] - rh['mismatch'])
    row['C3'] = 'PASS' if row['C2'] == 'PASS' and row['c3_delta'] < 5e-4 else 'FAIL'
    if row['nlines'] != 400:
        row['C3'] = 'NOT_RUN'

    if context['dense_sections'] is not None:
        dense_sections = context['dense_sections']
        dense = evaluate_sections(M, h, theta, R, ref, disc, dense_sections,
                                  scheme_section_labels(M, h, theta, dense_sections))
        row.update(c4_trace_v_1000=dense[0]['mismatch'], c4_trace_h_1000=dense[1]['mismatch'],
                   c4_delta=max_delta(baseline, dense),
                   c4_bad_lines=sum(r['bad_lines'] for r in dense),
                   c4_endpoint_unresolved_ref=sum(r['unresolved_ref'] for r in dense),
                   c4_endpoint_unresolved_disc=sum(r['unresolved_disc'] for r in dense))
        row['C4'] = 'PASS' if row['bad_lines'] + row['c4_bad_lines'] == 0 and row['c4_delta'] < 2e-4 else 'FAIL'

    # Label changes alone fail C6. Keep the baseline labels to isolate the trace-dt effect.
    refined = evaluate_sections(M, h, theta, R, context['fine_ref'], disc, context['sections'], discrete_labels)
    end_h, end_long = context['end_changes']
    mc_h, mc_long = context['mc_changes']
    row.update(c6_trace_v_fine=refined[0]['mismatch'], c6_trace_h_fine=refined[1]['mismatch'],
               c6_delta=max_delta(baseline, refined), c6_bad_lines=sum(r['bad_lines'] for r in refined),
               c6_end_label_changes_h=end_h, c6_end_label_changes_2T=end_long,
               c6_mc_label_changes_h=mc_h, c6_mc_label_changes_2T=mc_long)
    row['C6'] = ('PASS' if row['bad_lines'] + row['c6_bad_lines'] + end_h + end_long + mc_h + mc_long == 0
                 and row['c6_delta'] < 1e-4 else 'FAIL')

    if M.eps == 0:
        (vp, vm), (hp, hm) = (r['branch_mismatch'] for r in baseline)
        row.update(c7_v_plus=vp, c7_v_minus=vm, c7_h_plus=hp, c7_h_minus=hm,
                   c7_delta=np.maximum(abs(vp - vm), abs(hp - hm)),
                   c7_bad_lines=sum(r['symmetry_bad_lines'] for r in baseline))
        row['C7'] = 'PASS' if row['bad_lines'] + row['c7_bad_lines'] == 0 and row['c7_delta'] <= 1e-4 else 'FAIL'


def max_delta(baseline, alternate):
    return np.max([abs(a['mismatch'] - b['mismatch']) for a, b in zip(baseline, alternate)])


def case_sample(M, h, theta, R, points, labels):
    return brute_force(M, h, theta, R, pts=points, Lref=labels)[0]


def run_case(row, M, ref, points, labels, context=None, pool=None):
    h, theta, R = (row[name] for name in ('h', 'theta', 'R'))
    row['newton_failed'] = 0
    row['flag'] = 'CHECK'
    if context is not None:
        row.update(dict.fromkeys(CHECK_IDS, 'NOT_RUN'))
        if M.eps != 0:
            row['C7'] = 'N/A'
    try:
        row['roundtrip'] = roundtrip_error(M, h, theta, R=R)
        t0 = time.perf_counter()
        disc = disc_separatrices(M, h, theta, R, nseed=row['nseed'], diagnostics=row)
        if context is None:
            rv, rh = (section_mismatch(M, h, theta, R, row['nlines'], axis, ref, disc)
                      for axis in (0, 1))
        else:
            sections = context['sections']
            discrete_labels = scheme_section_labels(M, h, theta, sections)
            rv, rh = evaluate_sections(M, h, theta, R, ref, disc, sections, discrete_labels, M.eps == 0)
        row.update(
            trace_v=rv['mismatch'], trace_h=rh['mismatch'],
            bad_lines_v=rv['bad_lines'], bad_lines_h=rh['bad_lines'],
            bad_lines=rv['bad_lines'] + rh['bad_lines'],
            endpoint_unresolved_ref=rv['unresolved_ref'] + rh['unresolved_ref'],
            endpoint_unresolved_disc=rv['unresolved_disc'] + rh['unresolved_disc'],
            t_trace=time.perf_counter() - t0,
        )
        t0 = time.perf_counter()
        samples = list(map_jobs(pool, case_sample, itertools.repeat(M), itertools.repeat(h),
                                itertools.repeat(theta), itertools.repeat(R), points, labels))
        mean, sd = np.mean([b['mismatch'] for b in samples]), np.std([b['mismatch'] for b in samples], ddof=1)
        binom = np.mean([b['se'] for b in samples])
        se = np.maximum(sd, binom) / np.sqrt(row['reps'])
        diff = rv['mismatch'] - mean
        z = diff / se if se != 0 else (0.0 if diff == 0 else np.copysign(np.inf, diff))
        row.update(
            mc_unresolved_ref=sum(b['unresolved_ref'] for b in samples),
            mc_unresolved_disc=sum(b['unresolved_disc'] for b in samples),
            mc_unresolved=sum(b['unresolved_count'] for b in samples),
            mc_mean=mean, mc_sd=sd, mc_se_binom=binom, mc_se=se, z=z,
            t_mc=time.perf_counter() - t0,
        )
        if context is None:
            if (row['roundtrip'] < 1e-10 and row['bad_lines'] == 0
                    and abs(rv['mismatch'] - rh['mismatch']) < 5e-4 and abs(z) < 3):
                row['flag'] = 'PILOT_OK'
        else:
            t0 = time.perf_counter()
            validation_row(row, M, h, theta, R, ref, disc, (rv, rh), discrete_labels, context)
            row['t_checks'] = time.perf_counter() - t0
            if not abs(z) < 3:
                row['C5'] = 'FAIL'
            elif row['mc_power'] >= 14 and row['reps'] >= 8:
                row['C5'] = 'PASS'
            else:
                row['C5'] = 'LIMITED'
            checks = {row[name] for name in CHECK_IDS}
            if 'FAIL' not in checks:
                row['flag'] = 'OK' if checks <= {'PASS', 'N/A'} and row['nseed'] == 4000 else 'LIMITED_OK'
    except NewtonConvergenceError as exc:
        row.update(newton_failed=exc.count, error=str(exc))
    except DiscreteTraceError as exc:
        row['error'] = str(exc)
    if context is not None and 'roundtrip' in row and not row['roundtrip'] < 1e-10:
        row['C1'] = 'FAIL'
    return row


def print_case(row):
    identity = ' '.join(f'{name}={row[name]:g}' for name in KEY_FIELDS[1:6])
    diagnostics = f"Newton_failed={row['newton_failed']}"
    if 'bad_lines' in row:
        diagnostics += (f" bad_lines={row['bad_lines_v']}+{row['bad_lines_h']}"
                        f" endpoints_unresolved={row['endpoint_unresolved_ref']}+{row['endpoint_unresolved_disc']}")
    if 'mc_mean' in row:
        diagnostics += f" MC_unresolved={row['mc_unresolved']}"
        identity += (f" trace_v={100*row['trace_v']:.4f}% trace_h={100*row['trace_h']:.4f}%"
                     f" MC={100*row['mc_mean']:.4f}% +/- {100*row['mc_se']:.4f} pp z={row['z']:+.3f}")
    error = f": {row['error']}" if 'error' in row else ''
    print(f"{identity} {diagnostics} {row['flag']}{error}", flush=True)
    if 'C1' in row:
        print('  ' + ' '.join(f'{name}={row[name]}' for name in CHECK_IDS), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode_args = ap.add_mutually_exclusive_group()
    mode_args.add_argument('--quick', action='store_true', help='low-sample pilot, two cases')
    mode_args.add_argument('--preflight', action='store_true', help='two cases with the full acceptance checks')
    ap.add_argument('--output', type=Path, help='append to this CSV')
    ap.add_argument('--case', type=float, nargs=5, metavar=('EPS', 'C', 'H', 'THETA', 'R'),
                    help='run one case from the study grid')
    ap.add_argument('--mc-power', type=int, help='Sobol points per replicate as a power of two')
    ap.add_argument('--reps', type=int, help='number of scrambled Sobol replicates')
    ap.add_argument('--nlines', type=int, help='number of sections per axis')
    ap.add_argument('--nseed', type=int, default=4000, help='number of discrete seeds per branch')
    add_workers_argument(ap)
    args = ap.parse_args()
    if args.case and (args.quick or args.preflight):
        ap.error('--case selects a case from the study grid')

    if args.quick:
        eps_values, cs, hs, thetas, radii = [0.0], [0.15], [0.2], [0.0, 1.0], [2.0]
        mode, power, reps, nlines, default_out = 'pilot', 12, 2, 200, 'quick.csv'
    elif args.preflight:
        eps_values, cs, hs, thetas, radii = [0.0, 0.1], [0.15], [0.2], [0.0, 1.0], [2.0]
        mode, power, reps, nlines, default_out = 'preflight', 14, 8, 400, 'preflight.csv'
    else:
        eps_values, cs, hs, radii = STUDY_GRID
        mode, power, reps, nlines, default_out = 'study', 14, 8, 400, 'study.csv'
    if args.case:
        eps, c, h, theta, R = args.case
        if (eps not in eps_values or c not in cs or h not in hs or R not in radii
                or not any(abs(theta - t) < 1e-12 for t in study_thetas(eps, c))):
            ap.error('--case must match the study grid')
    settings = dict(mode=mode, mc_power=power if args.mc_power is None else args.mc_power,
                    reps=reps if args.reps is None else args.reps,
                    nlines=nlines if args.nlines is None else args.nlines, nseed=args.nseed)
    if not 1 <= settings['mc_power'] <= 30 or settings['reps'] < 2 or min(settings['nlines'], args.nseed) < 1:
        ap.error('require 1 <= --mc-power <= 30, --reps >= 2, --nlines >= 1 and --nseed >= 1')
    out = args.output or RESULTS_DIR / default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = FIELDS if args.quick else FIELDS + VALIDATION_FIELDS

    with process_pool(args.workers) as pool, out.open('a+', encoding='utf-8', newline='') as fh:
        fh.seek(0)
        reader = csv.DictReader(fh)
        if reader.fieldnames is not None and tuple(reader.fieldnames) != fields:
            ap.error(f'{out} has an incompatible CSV header. Choose a different --output path.')
        done = {case_key(row) for row in reader}
        writer = csv.DictWriter(fh, fieldnames=fields)
        if reader.fieldnames is None:
            writer.writeheader()
            fh.flush()
        mode_title = {'pilot': 'Low-sample pilot', 'preflight': 'Preflight', 'study': 'Study'}[mode]
        print(f"{mode_title}: {settings['reps']} x "
              f"{2**settings['mc_power']} Sobol points, {settings['nlines']} lines per axis, "
              f"{settings['nseed']} seeds per branch, workers={args.workers} -> {out.resolve()}", flush=True)

        for eps, c, R in itertools.product(eps_values, cs, radii):
            M = Model(c, eps)
            case_thetas = study_thetas(eps, c) if mode == 'study' else thetas
            if args.preflight:
                case_thetas = [0.0] if eps == 0 else [1.0]
            pending = []
            for h, theta in itertools.product(hs, case_thetas):
                if args.case and (tuple(args.case[:3]) != (eps, c, h)
                                  or abs(args.case[3] - theta) >= 1e-12 or args.case[4] != R):
                    continue
                row = dict(settings, eps=eps, c=c, h=h, theta=theta, R=R,
                           h_abs_lam_s=h * abs(M.lam_s), c_over_sqrt_abs_Vpp=c / np.sqrt(abs(M.Vpp_s)))
                if case_key(row) not in done:
                    pending.append(row)
            if not pending:
                continue
            print(f'  Reference preparation for eps={eps:g}, c={c:g}, R={R:g}', flush=True)
            t0 = time.perf_counter()
            ref = ref_separatrices(M, R)
            t_ref_curve = time.perf_counter() - t0
            t0 = time.perf_counter()
            points = [R * (2 * qmc.Sobol(2, scramble=True, seed=100 + k).random_base2(settings['mc_power']) - 1)
                      for k in range(settings['reps'])]
            chunks = sobol_chunks(points, args.workers)
            labels = sobol_labels(pool, M, chunks)
            t_ref_mc = time.perf_counter() - t0
            context = None
            if not args.quick:
                print(f'  Reference checks for eps={eps:g}, c={c:g}, R={R:g}', flush=True)
                t0 = time.perf_counter()
                sections = reference_sections(M, R, settings['nlines'], pool)
                t_ref_sections = time.perf_counter() - t0
                t0 = time.perf_counter()
                context = dict(
                    sections=sections,
                    dense_sections=reference_sections(M, R, 1000, pool) if settings['nlines'] == 400 else None,
                    fine_ref=ref_separatrices(M, R, dt=0.001),
                    end_changes=sum(map_jobs(pool, reference_label_changes, itertools.repeat(M), *zip(*sections))),
                    mc_changes=sobol_label_changes(pool, M, chunks, labels),
                )
                timings = dict(t_ref_curve=t_ref_curve, t_ref_mc=t_ref_mc, t_ref_sections=t_ref_sections,
                               t_ref_checks=time.perf_counter() - t0)
            for row in pending:
                if context is not None:
                    row.update(timings)
            for row in finished_cases(pool, pending, M, ref, points, labels, context):
                writer.writerow(row)
                fh.flush()
                print_case(row)


if __name__ == '__main__':
    main()
