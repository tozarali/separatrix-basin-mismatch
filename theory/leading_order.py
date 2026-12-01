"""Uniform-square leading coefficient K in mismatch ≈ h² K."""

from dataclasses import dataclass

import numpy as np

from basin_trace import ref_separatrices


def modified_terms(model, x, v):
    """Return F and the theta-independent and theta-linear corrections."""
    acceleration = -model.c * v - model.dV(x)
    curvature = 3 * x**2 - 1
    acceleration_rate = -curvature * v - model.c * acceleration
    quartic_term = x * v**2 / 4
    field = np.stack((v, acceleration), axis=-1)
    a = np.stack((acceleration_rate / 12,
                  (-curvature * acceleration - model.c * acceleration_rate) / 12
                  + quartic_term), axis=-1)
    b = np.stack((np.zeros_like(quartic_term), -quartic_term), axis=-1)
    return field, a, b


@dataclass(frozen=True)
class Branch:
    integrals: np.ndarray
    visits: tuple[slice, ...]


def trace_integrals(model, radius, dt=0.002):
    """Integrate both adjoint forcings on the locked continuous trace."""
    branches = []
    growth = np.exp(model.c * dt)
    for points in ref_separatrices(model, radius, dt=dt):
        # The explicit saddle vertex is a geometric endpoint, not an RK4 sample.
        x, v = points[1:].T
        field, a, b = modified_terms(model, x, v)
        fx, fv = field.T
        forcing = np.column_stack((fx * a[:, 1] - fv * a[:, 0],
                                   fx * b[:, 1] - fv * b[:, 0]))
        integrals = np.zeros_like(forcing)
        increments = dt / 2 * (growth * forcing[:-1] + forcing[1:])
        for i, increment in enumerate(increments, start=1):
            integrals[i] = growth * integrals[i - 1] + increment
        inside = (np.abs(x) <= radius) & (np.abs(v) <= radius)
        edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
        visits = tuple(slice(start, stop) for start, stop in zip(edges[::2], edges[1::2]))
        branches.append(Branch(integrals, visits))
    return branches


def visit_coefficients(branches, theta, radius, dt=0.002):
    """Contributions to K, grouped by branch and successive box visit."""
    scale = dt / (2 * radius)**2
    contributions = []
    for branch in branches:
        a, b = branch.integrals.T
        strip = np.abs(a + theta * b)
        contributions.append(tuple(float(scale * strip[visit].sum()) for visit in branch.visits))
    return contributions


def coefficient(branches, theta, radius, dt=0.002):
    return sum(map(sum, visit_coefficients(branches, theta, radius, dt)))


def optimum_interval(branches, lower=-np.inf, upper=np.inf):
    """Return the weighted-median interval, clipped to the allowed domain."""
    if lower > upper:
        raise ValueError('lower must be at most upper')
    samples = [branch.integrals[visit] for branch in branches for visit in branch.visits]
    if not samples:
        return float(lower), float(upper)
    a, b = np.concatenate(samples).T
    mask = b != 0
    if not np.any(mask):
        return float(lower), float(upper)
    roots = -a[mask] / b[mask]
    order = roots.argsort()
    roots = roots[order]
    cumulative = np.cumsum(np.abs(b[mask][order]))
    half = cumulative[-1] / 2
    ends = [roots[np.searchsorted(cumulative, half, side=side)] for side in ('left', 'right')]
    return tuple(float(end) for end in np.clip(ends, lower, upper))
