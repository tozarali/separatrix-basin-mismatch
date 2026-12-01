"""Identity check (sympy): det(F, F'F'F) = -c v^3 v'' on the stable graph v(x), through x^4,
modulo the invariance relations lambda^2 + c*lambda - 1 = 0 and a = -1/(4*lambda + c).
Run: python3 theory_proofs/identity_sympy.py   (expected output: [0, 0, 0, 0, 0])"""
import sympy as sp
x,c,lam,a,b5=sp.symbols('x c lambda a b5')
X,V=sp.symbols('X V'); Z=sp.Matrix([X,V])
F=sp.Matrix([V,-c*V-(X**3-X)]); J=lambda g:g.jacobian(Z)
F1=J(F)*F; F2=J(F)*F1
d=V*F2[1]-F[1]*F2[0]
vg=lam*x+a*x**3+b5*x**5
lhs=d.subs({X:x,V:vg})
vpp=sp.diff(vg,x,2)
rhs=-c*vg**3*vpp
diff=sp.expand(lhs-rhs)
# impose invariance: v v' = -c v + x - x^3 to O(x^5): solve for lam,a,b5 relations
inv=sp.expand(vg*sp.diff(vg,x)-(-c*vg+x-x**3))
sol_a=-1/(4*lam+c)
# series check of diff up to x^4 using lam^2=1-c lam, a=sol_a
diff4=sp.series(sp.expand(diff.subs(a,sol_a)),x,0,5).removeO()
print([sp.simplify(sp.rem(sp.numer(sp.together(diff4.coeff(x,k))),lam**2+c*lam-1,lam)) for k in range(0,5)])
