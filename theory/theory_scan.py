"""Inspect the formal optimum and the contributions of returning branches."""

import argparse
from itertools import repeat

from basin_trace import Model
from parallel import add_workers_argument, map_jobs, process_pool
from .leading_order import optimum_interval, trace_integrals, visit_coefficients


def scan_radius(model, radius, dt, theta):
    branches = trace_integrals(model, radius, dt)
    unrestricted = optimum_interval(branches)
    restricted = optimum_interval(branches, 0.0, 1.0)
    visits = visit_coefficients(branches, theta, radius, dt)
    formatted = [tuple(round(value, 9) for value in branch) for branch in visits]
    return (f'R={radius:g}  argmin={unrestricted}  argmin on [0, 1]={restricted}  '
            f'K by branch and box visit={formatted}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eps', type=float, choices=(0.0, 0.1))
    parser.add_argument('c', type=float)
    parser.add_argument('R', type=float, nargs='+')
    parser.add_argument('--dt', type=float, default=0.002)
    parser.add_argument('--theta', type=float, default=1.0, help='evaluate box visits at this theta')
    add_workers_argument(parser)
    args = parser.parse_args()
    if min(args.c, args.dt, *args.R) <= 0:
        parser.error('c, R, and dt must be positive')

    model = Model(args.c, args.eps)
    print(f'eps={args.eps:g}, c={args.c:g}, dt={args.dt:g}, visits at theta={args.theta:g}')
    with process_pool(args.workers, len(args.R)) as pool:
        for line in map_jobs(pool, scan_radius, repeat(model), args.R, repeat(args.dt), repeat(args.theta)):
            print(line)


if __name__ == '__main__':
    main()
