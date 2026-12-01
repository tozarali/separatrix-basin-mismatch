"""Quick end-to-end check (about 15 seconds): round trip of the inverse step, a traced wrong-well rate against the
values reported in the paper (Figure 1), and the leading-order coefficient K_R against the reported value.
Run from the repository root:  python3 tests/smoke.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from basin_trace import Model, roundtrip_error, section_mismatch
from theory.leading_order import coefficient, trace_integrals

ok = True


def check(name, value, target, tol):
    global ok
    good = abs(value - target) <= tol
    ok &= good
    print(f'{"PASS" if good else "FAIL"}  {name}: {value:.6g} (expected {target:g} +- {tol:g})')


M = Model(c=0.15, eps=0.0)
for theta in (0.0, 0.25, 1.0):
    check(f'round trip, theta={theta:g}', roundtrip_error(M, 0.4, theta), 0.0, 1e-10)
# Figure 1 values of the paper (400 vertical sections, eps=0, c=0.15, R=2, h=0.4)
for theta, target in ((1.0, 0.0604), (0.25, 0.0325)):
    r = section_mismatch(M, 0.4, theta, R=2.0, nlines=400)
    check(f'M_h, theta={theta:g}, h=0.4, R=2', r['mismatch'], target, 5e-4)
    assert r['bad_lines'] == 0
# leading-order coefficient in the returning-arm case of the paper (eps=0, c=0.05, R=0.5, theta=1): h^2 K = 5.72e-4 at h=0.1
br = trace_integrals(Model(c=0.05, eps=0.0), 0.5)
check('K_R(1), c=0.05, R=0.5', coefficient(br, 1.0, 0.5), 0.0572, 5e-5)
print('ALL PASS' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
