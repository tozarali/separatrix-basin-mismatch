# SPEC: Basin mismatch of a time integrator from separatrix tracing (1-DOF bistable)

Status: algorithm LOCKED. Files: `basin_trace.py` (library + pilot), `run_study.py` (study grid), this file.
Do not "improve" the algorithm; implement/extend exactly this, then run the checks in section 5.

## 1. Problem statement (one sentence for the paper)
For x'' + c x' + V'(x) = 0, V = x^4/4 - x^2/2 - eps*x, and a one-step integrator Phi_h, compute the fraction of
initial conditions in [-R,R]^2 whose final well differs from the continuous system, WITHOUT simulating a basin map:
trace the stable manifold of the saddle for the ODE and for Phi_h, and measure the area between them.

## 2. Objects
- Saddle (x_s,0): x_s = middle root of x^3 - x - eps. lam_{s,u} = (-c -/+ sqrt(c^2 - 4 V''(x_s)))/2.
- Energy E = v^2/2 + V(x); saddle energy E_s = V(x_s). Trapped label: E < E_s, label = sign(x - x_s).
- Scheme family (theta=0 midpoint, theta=1 discrete gradient):
  x1-x0 = h*vbar;  v1-v0 = h*(-c*vbar - [V'(m) + theta*m*(x1-x0)^2/4]);  m=(x0+x1)/2; vbar=(v0+v1)/2.
  Symmetric => Phi_{-h} = Phi_h^{-1}. (A state-dependent theta evaluated at the start point BREAKS this; do not use it here.)

## 3. Algorithm
1. E_cut = R^2/2 + max(V(+-R)) + 0.3.
2. Continuous W^s: for sign in {+1,-1}: start (x_s + sign*1e-7, lam_s*sign*1e-7); backward RK4 (dt=0.002) until E > E_cut.
3. Discrete W_h^s: mu = (1+h*lam_s/2)/(1-h*lam_s/2) (must be > 0). Seed segment e_j = sign*1e-7*mu^(-j/n), j=0..n-1 (n=4000),
   Z0 = (x_s+e_j, lam_s*e_j). Iterate Z_{k+1} = Phi_{-h}(Z_k) (implicit scalar Newton), stack all Z_k, stop when min E(Z_k) > E_cut.
4. Labels of section endpoints by forward integration to T=60: ref RK4 h=0.01; scheme with its own h.
5. For each straight section (vertical x=c_j, variable v in [-R,R]; midpoint rule over n_lines):
   a = sorted crossings of continuous W^s with the line, b = same for discrete W_h^s (|y|<=R).
   Every crossing flips the label. Mismatch length = measure{y: label_ref(y) != label_disc(y)}
   = XOR of the two parity functions (exact; NO arm matching needed, robust to large displacement).
   mismatch = mean_j(length_j)/(2R).
6. Repeat with horizontal lines; the two results must agree.

## 4. Hard rules (each one was a real bug or near-bug)
- Stop tracing by ENERGY, never by a box: arms leave and re-enter the box (verified: box stop at 2.3 lowered DG estimate 2.43 -> 2.39).
- Trace BOTH branches (+/- e_s) separately; never concatenate them into one polyline. For eps != 0 they are not mirror images.
- Never use grid-label counts as truth; truth = independent Sobol/uniform Monte Carlo with a reference RK4 (h<=0.01, T=60).
- Do not use the "sum of |one-step residual|" as a mismatch proxy (Spearman 0.00 at R=2). The weighted recursion
  (separatrix_predictor.py) is a first-order comparator only: good at h<=0.2, fails for theta>=0.5 at h=0.4.
- Unresolved labels (E >= E_s - 1e-9 at T) invalidate that section; report the count, never treat as a third basin.
- Newton root must be verified by the round-trip Phi_h(Phi_{-h}(z)) = z (tolerance 1e-10).
- mu <= 0 (h*|lam_s| >= 2) => stop with an error.

## 5. Mandatory self-checks (all must pass before any number goes into the paper)
| id | check | tolerance |
|----|-------|-----------|
| C1 | round-trip error | < 1e-10 |
| C2 | parity validity (crossing parity = end-label difference) for ref and disc, every line | 0 bad lines |
| C3 | vertical-line vs horizontal-line mismatch | |diff| < 5e-4 (400 lines) |
| C4 | n_lines 400 vs 1000 | |diff| < 2e-4 |
| C5 | trace vs Monte Carlo (>= 8 scrambled-Sobol replicates, 2^14 points) | |z| < 3 with se = max(sd, binomial)/sqrt(reps) |
| C6 | reference quality: dt 0.002 vs 0.001, and RK4 h 0.01 vs 0.005 / 2T | no label change; mismatch change < 1e-4 |
| C7 | symmetry (eps=0): mismatch of branch + equals branch - | within 1e-4 |
Pilot status (c=0.15, R=2, uniform square), trace vs independent MC, all within 1.3 sigma:
eps=0: h=0.4 theta=0/0.25/1 -> 4.13/3.25/6.04 % vs 4.33/3.28/5.98 (+-0.15); h=0.2 -> 1.10/0.91/1.66 vs 1.11/0.91/1.53.
eps=0.1: h=0.4 -> 4.16/3.32/6.07 vs 4.29/3.44/5.89; h=0.2 -> 1.10/0.92/1.67 vs 1.13/0.92/1.54.
65,536-point Sobol, eps=0, h=0.2: theta=1 trace 1.655 vs MC 1.694+-0.05; theta=0 trace 1.098 vs MC 1.115+-0.04.

## 6. Study matrix for the paper
eps in {0, 0.1}; c in {0.05, 0.15, 0.30, 0.60}; h in {0.1,...,0.5} (also report dimensionless h*|lam_s|, c/sqrt(|V''(x_s)|));
theta in {0, 0.25, 0.5, 0.75, 1} (+ theta_* = (2s-c)/(2s+c), s=sqrt(c^2+4), eps=0 only);
R in {1, 1.5, 2}; p = uniform (other densities: weight lines by p).
Outputs per row: trace mismatch, MC mean/sd, z, flags. Figures: (1) the two separatrices + strip between them;
(2) trace vs MC scatter with y=x; (3) mismatch vs theta per (c,h), argmin theta; (4) cost table.

## 7. Claims policy (what the data supports today)
SUPPORTED: trace reproduces MC within sampling error for eps=0 and eps=0.1 (c=0.15, h=0.2, 0.4); the argmin theta depends on R
(theta ~0.25 at R=2, ~1 at R=1); theta_* (local cubic match) is nearly the discrete gradient and is not globally optimal.
NOT YET SUPPORTED (do not claim): end-to-end speed-up (measured: trace 2-3 s per scheme vs ~1 s for 16k-point MC with cached
reference labels; the saving is in REFERENCE cost: ~800 endpoint integrations vs 16k-65k, and in deterministic noise-free output);
other c, other h grid points, higher-dimensional models, generality beyond this scheme family.
