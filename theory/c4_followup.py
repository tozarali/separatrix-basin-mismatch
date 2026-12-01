"""Compare recorded 1000-section estimates with a 2500-section trace."""

import argparse
from concurrent.futures import FIRST_COMPLETED, wait
import csv
from itertools import groupby
from pathlib import Path

from basin_trace import (
    DiscreteTraceError, Model, NewtonConvergenceError, disc_separatrices,
    label_ref, ref_separatrices, section_endpoints, section_mismatch,
)
from parallel import add_workers_argument, process_pool
from .snapshots import read_rows


PARAMETERS = ('eps', 'c', 'h', 'theta', 'R')
MEASUREMENTS = ('trace_v_1000', 'trace_h_1000', 'trace_v_2500', 'trace_h_2500',
                'bad_lines_1000', 'bad_lines_2500', 'unresolved_ref_2500', 'unresolved_disc_2500',
                'roundtrip', 'axis_delta_2500', 'resolution_delta', 'dense_trace_check')
FIELDS = PARAMETERS + ('nseed', 'C3_original', 'C4_original') + MEASUREMENTS + ('error',)


def identity(row):
    return (*map(float, (row[name] for name in PARAMETERS)), int(row['nseed']))


def group_key(row):
    return tuple(float(row[name]) for name in ('eps', 'c', 'R'))


def refine(row, model, ref, labels):
    eps, c, h, theta, radius, nseed = identity(row)
    diagnostics = {}
    disc = disc_separatrices(model, h, theta, radius, nseed=nseed, diagnostics=diagnostics)
    v, horizontal = (section_mismatch(model, h, theta, radius, 2500, axis, ref, disc, lab_ref=lr)
                     for axis, lr in enumerate(labels))
    prior_v, prior_h = (float(row[name]) for name in ('c4_trace_v_1000', 'c4_trace_h_1000'))
    prior_bad = int(row['c4_bad_lines'])
    current_bad = v['bad_lines'] + horizontal['bad_lines']
    axis_delta = abs(v['mismatch'] - horizontal['mismatch'])
    delta = max(abs(v['mismatch'] - prior_v), abs(horizontal['mismatch'] - prior_h))
    passed = prior_bad + current_bad == 0 and axis_delta < 5e-4 and delta < 2e-4
    return dict(eps=eps, c=c, h=h, theta=theta, R=radius, nseed=nseed,
                C3_original=row['C3'], C4_original=row['C4'], trace_v_1000=prior_v, trace_h_1000=prior_h,
                trace_v_2500=v['mismatch'], trace_h_2500=horizontal['mismatch'],
                bad_lines_1000=prior_bad, bad_lines_2500=current_bad,
                unresolved_ref_2500=v['unresolved_ref'] + horizontal['unresolved_ref'],
                unresolved_disc_2500=v['unresolved_disc'] + horizontal['unresolved_disc'],
                roundtrip=diagnostics['roundtrip'], axis_delta_2500=axis_delta, resolution_delta=delta,
                dense_trace_check='PASS' if passed else 'FAIL')


def reference(key):
    eps, c, radius = key
    model = Model(c, eps)
    ref = ref_separatrices(model, radius)
    endpoints = (section_endpoints(radius, 2500, axis) for axis in (0, 1))
    labels = [label_ref(model, *points.T) for points in endpoints]
    return model, ref, labels


def refine_case(row, model, ref, labels):
    try:
        return refine(row, model, ref, labels)
    except (DiscreteTraceError, NewtonConvergenceError) as exc:
        result = {name: row[name] for name in (*PARAMETERS, 'nseed')}
        result.update(C3_original=row['C3'], C4_original=row['C4'],
                      dense_trace_check='ERROR', error=str(exc))
        return result


def finished_cases(pool, pending):
    if pool is None:
        for key, group in groupby(pending, key=group_key):
            shared = reference(key)
            for row in group:
                yield refine_case(row, *shared)
        return

    groups = {key: list(group) for key, group in groupby(pending, key=group_key)}
    jobs = {pool.submit(reference, key): key for key in groups}
    try:
        while jobs:
            completed, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for job in completed:
                key = jobs.pop(job)
                result = job.result()
                if key is None:
                    yield result
                else:
                    for row in groups[key]:
                        jobs[pool.submit(refine_case, row, *result)] = None
    finally:
        for job in jobs:
            job.cancel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path, help='completed baseline study CSV')
    parser.add_argument('--output', type=Path, required=True)
    add_workers_argument(parser)
    args = parser.parse_args()
    if args.output.resolve() == args.study.resolve():
        parser.error('choose a separate output file')

    try:
        rows = [row for row in read_rows(args.study) if row['mode'] == 'study' and row['C4'] == 'FAIL']
        cases = {identity(row) for row in rows}
        if len(cases) != len(rows) or any(row['nlines'] != '400' for row in rows):
            parser.error('expected unique cases from the 400-section baseline')
        exists = args.output.exists()
        previous = read_rows(args.output) if exists else []
        if exists:
            with args.output.open(encoding='utf-8', newline='') as source:
                if tuple(next(csv.reader(source), ())) != FIELDS:
                    parser.error('incompatible follow-up output; choose a separate output file')
        done = {identity(row) for row in previous}
        if len(done) != len(previous) or not done <= cases:
            parser.error('existing follow-up rows do not match the baseline cases')
        pending = sorted((row for row in rows if identity(row) not in done), key=group_key)
        print(f'C4 follow-up: {len(pending)} remaining of {len(rows)}', flush=True)
        if not pending:
            return
        with process_pool(args.workers, len(pending)) as pool, \
                args.output.open('a' if exists else 'x', encoding='utf-8', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=FIELDS)
            if not exists:
                writer.writeheader()
            for result in finished_cases(pool, pending):
                writer.writerow(result)
                target.flush()
                delta = result.get('resolution_delta', float('nan'))
                print(f'{identity(result)[:5]}: {result["dense_trace_check"]} '
                      f'delta={delta:.3g}', flush=True)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
