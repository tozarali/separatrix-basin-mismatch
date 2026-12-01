"""Finite-h optimum when returning arms dominate K_R (eps=0). Writes results/returning_arms_finite_h.csv.
Usage (from makale_paketi): python3 theory_proofs/returning_arms_finite_h.py"""
import sys, csv, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from basin_trace import Model, section_mismatch, ref_separatrices
from theory.leading_order import trace_integrals, coefficient, optimum_interval

cases = [(0.05, 0.5), (0.15, 0.85)]
thetas = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
hs = [0.1, 0.05]
rows = []
for c, R in cases:
    M = Model(c=c, eps=0.0)
    ref = ref_separatrices(M, R)
    br = trace_integrals(M, R)
    lo, hi = optimum_interval(br)
    print(f'c={c} R={R}: K-median {lo:.4f}', flush=True)
    for h in hs:
        for th in thetas + [round(lo, 4)]:
            t = time.time()
            try:
                r = section_mismatch(M, h, th, R=R, nlines=1000, ref=ref)
                m, bad = r['mismatch'], r['bad_lines']
            except Exception as e:
                m, bad = float('nan'), -1
                print('  fail', c, R, h, th, type(e).__name__, flush=True)
            K = coefficient(br, th, R)
            rows.append(dict(eps=0.0, c=c, R=R, h=h, theta=th, M=m, hK=h * h * K, bad_lines=bad, K_median=lo))
            print(f'  h={h} th={th}: M={m:.3e} h2K={h*h*K:.3e} bad={bad} ({time.time()-t:.0f}s)', flush=True)
out = Path(__file__).resolve().parents[1] / 'results' / 'returning_arms_finite_h.csv'
w = csv.DictWriter(open(out, 'w', newline=''), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('wrote', out)
