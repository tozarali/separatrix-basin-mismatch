"""Compare one scheme step with the original and modified flows."""

import argparse
from itertools import product, repeat

import numpy as np

from basin_trace import Model, step
from parallel import add_workers_argument, map_jobs, process_pool
from .leading_order import modified_terms


def flow(model, initial, h, theta, modified, nsteps=200):
    def field(z):
        f, a, b = modified_terms(model, *z)
        return f + h**2 * (a + theta * b) if modified else f

    z = initial.copy()
    dt = h / nsteps
    for _ in range(nsteps):
        k1 = field(z)
        k2 = field(z + dt / 2 * k1)
        k3 = field(z + dt / 2 * k2)
        k4 = field(z + dt * k3)
        z += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


def step_errors(model, initial, theta, h):
    endpoint = np.array(step(model, *initial, h, theta))
    return [np.linalg.norm(endpoint - flow(model, initial, h, theta, modified))
            for modified in (False, True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workers_argument(parser)
    args = parser.parse_args()
    model = Model(c=0.15, eps=0.1)
    initial = np.array([0.7, 0.4])
    thetas, steps = (0.0, 0.5, 1.0), (0.4, 0.2, 0.1, 0.05)
    cases = list(product(thetas, steps))
    with process_pool(args.workers, len(cases)) as pool:
        errors_by_case = list(map_jobs(pool, step_errors, repeat(model), repeat(initial), *zip(*cases)))
    for theta, errors in zip(thetas, np.array_split(errors_by_case, len(thetas))):
        orders = np.log2(errors[:-1] / errors[1:])
        print(f'theta={theta:g}  original orders={orders[:, 0].round(2)}  '
              f'modified orders={orders[:, 1].round(2)}')


if __name__ == '__main__':
    main()
