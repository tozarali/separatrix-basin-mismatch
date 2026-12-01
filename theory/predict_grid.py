"""Generate a new, separately named leading-order prediction CSV."""

import argparse
import csv
from itertools import groupby
from pathlib import Path

from basin_trace import Model
from parallel import add_workers_argument, map_jobs, process_pool
from .leading_order import coefficient, trace_integrals
from .snapshots import PREDICTIONS, PREDICTIONS_SHA256, read_rows


FIELDS = ('eps', 'c', 'R', 'theta', 'h', 'K', 'pred_first_order')


def group_predictions(cases):
    eps, c, radius = cases[0][:3]
    branches = trace_integrals(Model(c, eps), radius)
    rows = []
    for theta, theta_group in groupby(cases, key=lambda case: case[3]):
        k = coefficient(branches, theta, radius)
        rows.extend((eps, c, radius, theta, h, k, h**2 * k) for *_, h in theta_group)
    return rows


def prediction_rows(pool=None):
    # The snapshot defines the fixed SPEC grid. Only its parameter columns are inputs.
    cases = [tuple(float(row[name]) for name in FIELDS[:5])
             for row in read_rows(PREDICTIONS, PREDICTIONS_SHA256)]
    groups = [list(group) for _, group in groupby(cases, key=lambda case: case[:3])]
    for rows in map_jobs(pool, group_predictions, groups):
        yield from rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    add_workers_argument(parser)
    args = parser.parse_args()
    if args.output.resolve() == PREDICTIONS.resolve():
        parser.error('the frozen prediction CSV is reserved')
    try:
        with process_pool(args.workers) as pool:
            rows = list(prediction_rows(pool))
        with args.output.open('x', encoding='utf-8', newline='') as target:
            writer = csv.writer(target)
            writer.writerow(FIELDS)
            writer.writerows(rows)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
