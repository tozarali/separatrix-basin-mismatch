"""Small-step remainder (M_h - h^2 K_R)/h^4 for c=0.15, eps=0.1, R=1.5; writes results/theory_remainder_check.csv.
Run from the repository root: python3 theory_proofs/remainder_numeric.py   (about 3 minutes)"""
import sys,time; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, csv
from basin_trace import Model, section_mismatch, ref_separatrices
from theory.leading_order import trace_integrals, coefficient
c,eps,R=0.15,0.1,1.5
M=Model(c=c,eps=eps)
ref=ref_separatrices(M,R)
br=trace_integrals(M,R)
rows=[]
for th in (0.0,0.5,1.0):
    K=coefficient(br,th,R)
    print(f'theta={th} K={K:.5f}',flush=True)
    for h in (0.4,0.2,0.1,0.05,0.025):
        t=time.time()
        r=section_mismatch(M,h,th,R=R,nlines=400,ref=ref)
        m=r['mismatch']
        rows.append(dict(eps=eps,c=c,R=R,theta=th,h=h,M=m,K=K,bad_lines=r['bad_lines'],nlines=400))
        print(f'  h={h}: M={m:.6f}  M/h^2={m/h**2:.5f}  (M-h^2K)/h^4={(m-h*h*K)/h**4:+.3f} bad={r["bad_lines"]} ({time.time()-t:.0f}s)',flush=True)

out=Path(__file__).resolve().parents[1]/'results'/'theory_remainder_check.csv'
w=csv.DictWriter(open(out,'w',newline=''),fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);print('wrote',out)
