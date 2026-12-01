"""H2 check: crossing angles of the continuous separatrix with the box boundary, all (eps,c,R) of the study.
Writes results/h2_crossing_angles.csv. Usage (from makale_paketi): python3 theory_proofs/h2_angles.py"""
import sys, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from basin_trace import Model, ref_separatrices

rows = []
for eps in (0.0, 0.1):
    for c in (0.05, 0.15, 0.3, 0.6):
        M = Model(c=c, eps=eps)
        for R in (1.0, 1.5, 2.0):
            curves = ref_separatrices(M, R)
            best = (9, None); ncross = 0; corner = 9
            for P in curves:
                d = np.diff(P, axis=0); tn = np.linalg.norm(d, axis=1) + 1e-300
                for axis in (0, 1):            # edges x=+-R (axis 0), v=+-R (axis 1)
                    for s in (-R, R):
                        f = P[:, axis] - s
                        idx = np.flatnonzero(f[:-1] * f[1:] < 0)
                        for i in idx:
                            lam = f[i] / (f[i] - f[i + 1]); pt = P[i] + lam * d[i]
                            other = pt[1 - axis]
                            if abs(other) > R: continue
                            ncross += 1
                            sinphi = abs(d[i, axis]) / tn[i]      # |sin| of angle with the edge
                            corner = min(corner, R - abs(other))
                            if sinphi < best[0]: best = (sinphi, (axis, s))
            rows.append(dict(eps=eps, c=c, R=R, crossings=ncross, min_sin_angle=best[0], min_dist_to_corner=corner))
out = Path(__file__).resolve().parents[1] / 'results' / 'h2_crossing_angles.csv'
w = csv.DictWriter(open(out, 'w', newline=''), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
