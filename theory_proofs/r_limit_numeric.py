"""Weighted median of K_R versus box size R (eps=0) and convexity check on a theta grid.
Run from the repository root: python3 theory_proofs/r_limit_numeric.py"""
import sys,time; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from basin_trace import Model
from theory.leading_order import trace_integrals, optimum_interval, coefficient
for c in (0.15,0.6):
    s=np.sqrt(c*c+4); ts=(2*s-c)/(2*s+c)
    print('c',c,'theta*',round(ts,5))
    for R in (2,1,0.5,0.25,0.1,0.05):
        t=time.time(); M=Model(c=c,eps=0.0)
        br=trace_integrals(M,R,dt=0.002 if R>=0.25 else 0.002)
        lo,hi=optimum_interval(br)
        ths=np.linspace(-1,2,13)
        K=[coefficient(br,th,R) for th in ths]
        conv=all(K[i-1]+K[i+1]-2*K[i]>=-1e-12 for i in range(1,len(K)-1))
        print(f' R={R}: median interval [{lo:.5f},{hi:.5f}]  diff to theta*={0.5*(lo+hi)-ts:+.2e}  convex={conv}  ({time.time()-t:.1f}s)',flush=True)
