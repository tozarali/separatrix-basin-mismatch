"""
basin_trace.py  --  basin-mismatch of a time integrator from separatrix tracing (1-DOF bistable).

Model:   x'' + c x' + V'(x) = 0,   V = x^4/4 - x^2/2 - eps*x      (eps=0 symmetric, eps>0 tilted)
Scheme:  (x1-x0)/h = vbar,  (v1-v0)/h = -c*vbar - [V'(m) + theta*m*dx^2/4],  m=(x0+x1)/2, vbar=(v0+v1)/2
         theta=0 implicit midpoint, theta=1 discrete gradient.  The scheme is symmetric, so
         Phi_{-h} = Phi_h^{-1} EXACTLY (a round-trip test enforces this numerically).

Pipeline (no basin map):
  1. continuous W^s : backward RK4 from the saddle along its stable eigenvector (both branches)
  2. discrete  W_h^s: grow a fundamental segment with the INVERSE map Phi_{-h} (both branches)
  3. mismatch on [-R,R]^2: exact label-XOR along straight sections (see section_mismatch)
  4. validation: independent brute-force Monte Carlo (reference RK4 vs scheme)

Stop rule for tracing is ENERGY, never a box: E is non-decreasing backwards for the ODE and for
the scheme (E_{n+1}-E_n = h*vbar^2*(-c + (1-theta)/4*h^2*m*vbar) <= 0 in the tested regime), and the
square lies inside {E <= E_cut}.  A box stop is WRONG: separatrix arms leave and re-enter the box.
"""
import time

import numpy as np

# ------------------------------------------------------------------ model
class Model:
    def __init__(self, c=0.15, eps=0.0):
        self.c, self.eps = c, eps
        r = np.sort(np.real(np.roots([1, 0, -1, -eps])))      # roots of V'(x)=x^3-x-eps
        self.xl, self.xs, self.xr = r
        self.Es = self.V(self.xs)
        self.Vpp_s = 3 * self.xs**2 - 1
        d = np.sqrt(c * c - 4 * self.Vpp_s)
        self.lam_s, self.lam_u = (-c - d) / 2, (-c + d) / 2
    def V(self, x):  return 0.25 * x**4 - 0.5 * x**2 - self.eps * x
    def dV(self, x): return x**3 - x - self.eps
    def E(self, x, v): return 0.5 * v * v + self.V(x)
    def E_cut(self, R, margin=0.3):
        xs = np.array([-R, R]); return 0.5 * R * R + self.V(xs).max() + margin

# ------------------------------------------------------------------ one-step map (signed h allowed)
class NewtonConvergenceError(RuntimeError):
    def __init__(self, count):
        self.count = count
        super().__init__(f"Newton failed to converge for {count} state(s) in one step")

    def __reduce__(self):
        return type(self), (self.count,)


class DiscreteTraceError(RuntimeError):
    pass


def step(M, x0, v0, h, theta, tol=1e-14, maxit=60):
    x1 = x0 + h * v0
    for _ in range(maxit):
        D = x1 - x0; m = x0 + D / 2
        F = 2 * D / h - 2 * v0 + M.c * D + h * (M.dV(m) + theta * m * D**2 / 4)
        dF = 2 / h + M.c + h * ((3 * m**2 - 1) / 2 + theta * (D**2 / 2 + 2 * m * D) / 4)
        dx = F / dF; x1 = x1 - dx
        if np.max(np.abs(dx)) < tol: break
    else:
        failed = np.size(x1) if maxit == 0 else np.count_nonzero(~(np.abs(dx) < tol))
        raise NewtonConvergenceError(failed)
    return x1, 2 * (x1 - x0) / h - v0

def inverse_roundtrip(M, x, v, h, theta):
    xb, vb = step(M, x, v, -h, theta)
    xf, vf = step(M, xb, vb, h, theta)
    error = float(max(np.abs(xf - x).max(), np.abs(vf - v).max()))
    return xb, vb, error

def roundtrip_error(M, h, theta, n=2000, R=2.0, seed=0):
    """max |Phi_h(Phi_{-h}(z)) - z|: must be ~1e-12; larger => Newton picked a wrong root."""
    rng = np.random.default_rng(seed); x = rng.uniform(-R, R, n); v = rng.uniform(-R, R, n)
    return inverse_roundtrip(M, x, v, h, theta)[2]

# ------------------------------------------------------------------ continuous separatrix
def ref_separatrices(M, R, dt=0.002, seed_eps=1e-7, max_steps=600000):
    Ecut = M.E_cut(R); out = []
    f = lambda x, v: (v, -M.c * v - M.dV(x))
    for sgn in (+1.0, -1.0):
        x, v = M.xs + sgn * seed_eps, M.lam_s * sgn * seed_eps
        pts = [(M.xs, 0.0)]; hh = -dt
        for _ in range(max_steps):
            k1 = f(x, v); k2 = f(x + hh/2*k1[0], v + hh/2*k1[1])
            k3 = f(x + hh/2*k2[0], v + hh/2*k2[1]); k4 = f(x + hh*k3[0], v + hh*k3[1])
            x += hh/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); v += hh/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            pts.append((x, v))
            if M.E(x, v) > Ecut: break
        else: raise RuntimeError("reference trace did not reach E_cut")
        out.append(np.array(pts))
    return out

# ------------------------------------------------------------------ discrete separatrix (grow with inverse map)
def disc_separatrices(M, h, theta, R, nseed=4000, seed_eps=1e-7, max_iter=None, diagnostics=None):
    Ecut = M.E_cut(R); out = []
    mu = (1 + h * M.lam_s / 2) / (1 - h * M.lam_s / 2)        # linear multiplier of the scheme on e_s
    if mu <= 0: raise ValueError("h too large: mu<=0, manifold branch flips side (h*|lam_s|>=2)")
    if max_iter is None:
        max_iter = int(np.ceil(1200 / h)) + 1  # same time budget as the default continuous trace
    t = np.arange(nseed) / nseed
    for sgn in (+1.0, -1.0):
        e = sgn * seed_eps * mu ** (-t)                        # one fundamental segment, geometric spacing
        Z = np.c_[M.xs + e, M.lam_s * e]
        chunks = [np.array([[M.xs, 0.0]])]
        for _ in range(max_iter):
            chunks.append(Z.copy())
            if M.E(Z[:, 0], Z[:, 1]).min() > Ecut: break
            x, v, error = inverse_roundtrip(M, Z[:, 0], Z[:, 1], h, theta)
            if diagnostics is not None:
                diagnostics['roundtrip'] = max(diagnostics.get('roundtrip', 0.0), error)
            if not error < 1e-10:
                raise DiscreteTraceError(f"inverse trace round-trip error {error:.3g} exceeded C1")
            Z = np.c_[x, v]
        else: raise DiscreteTraceError("discrete trace did not reach E_cut")
        out.append(np.vstack(chunks))
    return out

# ------------------------------------------------------------------ labels
def _ref_advance(M, x, v, h, T):
    f = lambda x, v: (v, -M.c * v - M.dV(x))
    for _ in range(int(round(T / h))):
        k1 = f(x, v); k2 = f(x+h/2*k1[0], v+h/2*k1[1]); k3 = f(x+h/2*k2[0], v+h/2*k2[1]); k4 = f(x+h*k3[0], v+h*k3[1])
        x = x + h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); v = v + h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    return x, v

def _trapped_labels(M, x, v):
    return np.where(M.E(x, v) < M.Es - 1e-9, np.sign(x - M.xs), 0.0)

def label_ref(M, x, v, h=0.01, T=60.0):
    return _trapped_labels(M, *_ref_advance(M, x, v, h, T))

def reference_label_changes(M, points, baseline):
    """Compare identical initial states at h=0.005, T=60 and T=120 to baseline."""
    x, v = _ref_advance(M, points[:, 0], points[:, 1], 0.005, 60.0)
    fine = np.count_nonzero(_trapped_labels(M, x, v) != baseline)
    x, v = _ref_advance(M, x, v, 0.005, 60.0)
    long = np.count_nonzero(_trapped_labels(M, x, v) != baseline)
    return np.array([fine, long])

def label_scheme(M, x, v, h, theta, T=60.0):
    x, v = x.copy(), v.copy()
    for _ in range(int(round(T / h))): x, v = step(M, x, v, h, theta)
    return _trapped_labels(M, x, v)

# ------------------------------------------------------------------ exact mismatch along sections
def crossings(P, ax, c0, R):
    g = P[:, ax] - c0
    idx = np.flatnonzero((g[:-1] >= 0) != (g[1:] >= 0))
    tt = g[idx] / (g[idx] - g[idx + 1]); y = P[idx, 1 - ax] + tt * (P[idx + 1, 1 - ax] - P[idx, 1 - ax])
    return y[np.abs(y) <= R]

def xor_length(a, b, labL_a, labR_a, labL_b, labR_b, R):
    """Length of {y in [-R,R]: label_a(y) != label_b(y)}; a,b = crossing positions of the two boundaries
    (every crossing flips the label).  Returns (length, valid).  valid=False if the parity of the crossing
    counts disagrees with the end labels (=> incomplete trace or unresolved endpoint)."""
    ok = (len(a) % 2 == int(labL_a != labR_a)) and (len(b) % 2 == int(labL_b != labR_b))
    return float(np.diff(xor_intervals(a, b, labL_a, labL_b, R), axis=1).sum()), ok

def xor_intervals(a, b, labL_a, labL_b, R):
    """Intervals on a section where the reconstructed labels disagree."""
    ev = np.sort(np.concatenate([a, b])); pts = np.concatenate([[-R], ev, [R]])
    differ = (labL_a != labL_b) != (np.arange(len(ev) + 1) % 2 == 1)
    return np.column_stack((pts[:-1][differ], pts[1:][differ]))

def section_endpoints(R, nlines, axis):
    cs = R * (2 * np.arange(nlines) + 1 - nlines) / nlines
    bound = np.full(nlines, R)
    if axis == 0:
        return np.column_stack((np.tile(cs, 2), np.r_[-bound, bound]))
    return np.column_stack((np.r_[-bound, bound], np.tile(cs, 2)))

def _section_length(a, b, lr, ld, j, nlines, R):
    labels = (lr[j], lr[nlines + j], ld[j], ld[nlines + j])
    if 0.0 in labels:
        return np.nan
    length, valid = xor_length(a, b, *labels, R)
    return length if valid else np.nan

def _mirrored_branch_mismatch(ref, disc, lr, ld, R):
    """Measure each traced branch with its own central reflection.

    Use the same endpoint labels and XOR on the completed symmetric trace.
    Divide the resulting fraction by two for the single-branch measure.
    """
    nlines = len(ref)
    fractions, bad = [], 0
    for branch in (0, 1):
        lengths = []
        for j in range(nlines):
            opposite = nlines - 1 - j
            a = np.concatenate((ref[j][branch], -ref[opposite][branch]))
            b = np.concatenate((disc[j][branch], -disc[opposite][branch]))
            lengths.append(_section_length(a, b, lr, ld, j, nlines, R))
        bad += np.count_nonzero(np.isnan(lengths))
        fractions.append(np.mean(lengths) / (4 * R))
    return fractions, bad

def section_mismatch(M, h, theta, R=2.0, nlines=400, axis=0, ref=None, disc=None,
                     lab_ref=None, lab_disc=None, check_symmetry=False, collect_intervals=False):
    """Mismatch fraction on uniform [-R,R]^2 from the area between the two separatrices.
    axis=0: vertical lines x=const, section variable v;  axis=1: horizontal lines."""
    ref = ref if ref is not None else ref_separatrices(M, R)
    disc = disc if disc is not None else disc_separatrices(M, h, theta, R)
    points = section_endpoints(R, nlines, axis)
    lr = lab_ref if lab_ref is not None else label_ref(M, points[:, 0], points[:, 1])
    ld = lab_disc if lab_disc is not None else label_scheme(M, points[:, 0], points[:, 1], h, theta)
    ref_crossings, disc_crossings, lengths, intervals = [], [], [], []
    for j, c0 in enumerate(points[:nlines, axis]):
        a = [crossings(P, axis, c0, R) for P in ref]
        b = [crossings(P, axis, c0, R) for P in disc]
        a_all, b_all = np.concatenate(a), np.concatenate(b)
        length = _section_length(a_all, b_all, lr, ld, j, nlines, R)
        lengths.append(length)
        if collect_intervals and np.isfinite(length):
            intervals.extend((c0, lo, hi) for lo, hi in xor_intervals(a_all, b_all, lr[j], ld[j], R) if hi > lo)
        if check_symmetry:
            ref_crossings.append(a)
            disc_crossings.append(b)
    valid = np.asarray(lengths)[np.isfinite(lengths)]
    result = dict(mismatch=np.mean(valid) / (2 * R) if valid.size else np.nan,
                  bad_lines=nlines - valid.size, nlines=nlines,
                  unresolved_ref=np.count_nonzero(lr == 0), unresolved_disc=np.count_nonzero(ld == 0))
    if check_symmetry:
        result['branch_mismatch'], result['symmetry_bad_lines'] = _mirrored_branch_mismatch(
            ref_crossings, disc_crossings, lr, ld, R)
    if collect_intervals:
        result['intervals'] = intervals
    return result

# ------------------------------------------------------------------ independent brute force
def brute_force(M, h, theta, R=2.0, N=16384, seed=1, Lref=None, pts=None):
    if pts is None:
        pts = np.random.default_rng(seed).uniform(-R, R, (N, 2))
    Lr = Lref if Lref is not None else label_ref(M, pts[:, 0], pts[:, 1])
    Ld = label_scheme(M, pts[:, 0], pts[:, 1], h, theta)
    ok = (Lr != 0) & (Ld != 0)
    resolved = int(ok.sum())
    m = float(np.mean(Lr[ok] != Ld[ok])) if resolved else float('nan')
    se = float(np.sqrt(m * (1 - m) / resolved)) if resolved else float('nan')
    return dict(mismatch=m, se=se, unresolved=float(1 - ok.mean()), unresolved_count=len(ok) - resolved,
                unresolved_ref=int(np.count_nonzero(Lr == 0)), unresolved_disc=int(np.count_nonzero(Ld == 0))), pts, Lr

# ------------------------------------------------------------------ pilot
def pilot_reference(eps, c, R):
    M = Model(c, eps)
    ref = ref_separatrices(M, R)
    t0 = time.perf_counter()
    points = np.random.default_rng(1).uniform(-R, R, (16384, 2))
    labels = label_ref(M, *points.T)
    return M, ref, points, labels, time.perf_counter() - t0


def pilot_case(M, ref, points, labels, R, h, theta, ref_mc_time):
    rt = roundtrip_error(M, h, theta)
    t0 = time.perf_counter()
    disc = disc_separatrices(M, h, theta, R)
    vertical = section_mismatch(M, h, theta, R, 400, 0, ref, disc)
    t_trace = time.perf_counter() - t0
    horizontal = section_mismatch(M, h, theta, R, 400, 1, ref, disc)
    t0 = time.perf_counter()
    sample, _, _ = brute_force(M, h, theta, R, Lref=labels, pts=points)
    t_mc = time.perf_counter() - t0 + ref_mc_time
    return (f"h={h} th={theta:4.2f} | trace(v-lines)={100*vertical['mismatch']:.2f}% "
            f"(h-lines {100*horizontal['mismatch']:.2f}%, bad {vertical['bad_lines']}+{horizontal['bad_lines']}) "
            f"| MC={100*sample['mismatch']:.2f}+-{100*sample['se']:.2f}% | roundtrip={rt:.1e} "
            f"| t_trace={t_trace:.1f}s t_MC={t_mc:.1f}s")


def main():
    import argparse
    from itertools import product, repeat

    from parallel import add_workers_argument, map_jobs, process_pool

    parser = argparse.ArgumentParser(description=__doc__)
    add_workers_argument(parser)
    args = parser.parse_args()
    R, c = 2.0, 0.15
    eps_values = (0.0, 0.1)
    cases = list(product((0.2, 0.4), (0.0, 0.25, 1.0)))
    with process_pool(args.workers, len(eps_values) * len(cases)) as pool:
        references = list(map_jobs(pool, pilot_reference, eps_values, repeat(c), repeat(R)))
        inputs = [(M, ref, points, labels, R, h, theta, ref_time if index == 0 else 0.0)
                  for M, ref, points, labels, ref_time in references
                  for index, (h, theta) in enumerate(cases)]
        results = map_jobs(pool, pilot_case, *zip(*inputs))
        for M, *_ in references:
            print(f"\n=== eps={M.eps}: saddle x_s={M.xs:.5f}, lam_s={M.lam_s:.4f}", flush=True)
            for _ in cases:
                print(next(results), flush=True)


if __name__ == "__main__":
    main()
