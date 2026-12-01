"""Theorem 3 check (sympy): x^4 coefficient of det(F, A+theta*B) on the stable graph, and the zero theta_0 of
the coefficient compared with theta_* = (2s-c)/(2s+c). Run: python3 theory_proofs/limit_sympy.py"""
import sympy as sp
x,c,th=sp.symbols('x c theta'); lam,a,b5=sp.symbols('lambda a b5')
V1=lambda X: X**3-X
vg=lam*x+a*x**3+b5*x**5
f=-c*vg-V1(x)           # acceleration on graph
v=vg
Z=sp.symbols('X V')
Xs,Vs=Z
Fv=sp.Matrix([Vs,-c*Vs-(Xs**3-Xs)]); Zm=sp.Matrix([Xs,Vs])
J=lambda g: g.jacobian(Zm)
F1=J(Fv)*Fv; F2=J(Fv)*F1; FF=J(F1)*Fv-F2
A=F2/12-FF/24; B=sp.Matrix([0,-Xs*Vs**2/4])
G=A+th*B
det=(Vs*G[1]-Fv[1]*G[0])
sub={Xs:x,Vs:vg}
d=sp.expand(det.subs(sub))
# stable-graph relations: lam^2+c lam-1=0, a=-1/(4lam+c)
d=sp.expand(d.subs(a,-1/(4*lam+c)))
lead=sp.simplify(sp.series(d,x,0,5).removeO().coeff(x,4))
print('coefficient of x^4 (before using lam^2+c lam-1=0):',sp.factor(lead))
# reduce modulo lam^2 = 1 - c lam
lead_red=sp.simplify(sp.rem(sp.numer(sp.together(lead)),lam**2+c*lam-1,lam)/sp.denom(sp.together(lead)))
print('reduced:',sp.factor(lead_red))
kB=sp.Rational(-1,4)*lam**3
kA=sp.simplify(lead.subs(th,0))
th0=sp.simplify(-kA/kB)
s=sp.sqrt(c**2+4)
print('theta0 numeric check, c=0.15,0.6:')
for cv in (0.15,0.6):
    lv=(-cv-(cv**2+4)**0.5)/2
    print(cv, float(th0.subs({c:cv,lam:lv})), (2*(cv**2+4)**0.5-cv)/(2*(cv**2+4)**0.5+cv))
