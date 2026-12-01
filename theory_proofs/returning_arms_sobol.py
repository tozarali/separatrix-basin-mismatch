"""Independent scrambled-Sobol check for the returning-arm boxes (eps=0, c=0.15, R=0.85, h=0.1).
Compares theta=4.6549 (leading-order optimum) with theta=1; 8 replicates of 2^15 points.
Run from the repository root: python3 theory_proofs/returning_arms_sobol.py   (about 9 minutes)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import qmc

from basin_trace import Model, label_ref, label_scheme

M = Model(c=0.15, eps=0.0)
R, h, reps, n = 0.85, 0.1, 8, 2 ** 15
mis = {4.6549: [], 1.0: []}
for r in range(reps):
    pts = (2 * qmc.Sobol(2, scramble=True, seed=100 + r).random(n) - 1) * R
    ref = label_ref(M, pts[:, 0], pts[:, 1])
    for theta in mis:
        lab = label_scheme(M, pts[:, 0], pts[:, 1], h, theta)
        ok = (ref != 0) & (lab != 0)
        mis[theta].append(np.mean((ref != lab)[ok]))
    print('replicate', r, flush=True)
for theta, v in mis.items():
    print(f'theta={theta}: mean {np.mean(v):.4e}  se {np.std(v, ddof=1) / np.sqrt(reps):.2e}')
