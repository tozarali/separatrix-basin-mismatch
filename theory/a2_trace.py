"""Explore returning-branch contributions at the A2 small-box trace case."""

import argparse
import csv
from itertools import repeat
from pathlib import Path

import numpy as np

from basin_trace import Model, crossings, disc_separatrices, ref_separatrices, section_mismatch
from parallel import add_workers_argument, map_jobs, process_pool


def first_visit(curve, radius):
    outside = np.flatnonzero(np.any(np.abs(curve) > radius, axis=1))
    return curve[:outside[0] + 1] if outside.size else curve


def measure(model, h, theta, radius, nlines, axis, ref, disc):
    trace = section_mismatch(model, h, theta, radius, nlines, axis, ref, disc,
                             collect_intervals=True)
    local_curves = [first_visit(curve, radius) for curve in (*ref, *disc)]
    local_by_section = {}
    totals = dict(local_or_mixed=0.0, returning_only=0.0, box_to_box=0.0)
    valid = nlines - trace['bad_lines']
    for section, low, high in trace['intervals']:
        if section not in local_by_section:
            local_by_section[section] = {value for curve in local_curves
                                         for value in crossings(curve, axis, section, radius)}
        local = local_by_section[section]
        if low in local or high in local:
            kind = 'local_or_mixed'
        elif low == -radius and high == radius:
            kind = 'box_to_box'
        else:
            kind = 'returning_only'
        totals[kind] += (high - low) / (2 * radius * valid)
    return {name: trace[name] for name in ('mismatch', 'bad_lines', 'unresolved_ref', 'unresolved_disc')} | totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    add_workers_argument(parser)
    args = parser.parse_args()
    model = Model(c=0.05, eps=0.0)
    h, theta, radius = 0.1, 1.0, 0.5
    try:
        with process_pool(args.workers, 4) as pool, args.output.open('x', encoding='utf-8', newline='') as target:
            ref = ref_separatrices(model, radius)
            diagnostics = {}
            disc = disc_separatrices(model, h, theta, radius, diagnostics=diagnostics)
            settings = [(nlines, axis) for nlines in (400, 1000) for axis in (0, 1)]
            measurements = map_jobs(pool, measure, repeat(model), repeat(h), repeat(theta), repeat(radius),
                                    *zip(*settings), repeat(ref), repeat(disc))
            rows = [dict(eps=model.eps, c=model.c, h=h, theta=theta, R=radius,
                         nlines=nlines, axis=axis, roundtrip=diagnostics['roundtrip'],
                         **measurement)
                    for (nlines, axis), measurement in zip(settings, measurements)]
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except FileExistsError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
