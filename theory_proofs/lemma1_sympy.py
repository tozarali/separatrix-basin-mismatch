"""Lemma 1 check (sympy): one step of the scheme and the time-h flow of F+h^2(A+theta*B) agree through h^4,
for symbolic c, epsilon, theta. Run: python3 theory_proofs/lemma1_sympy.py (expected: difference through h^4: [0, 0])"""
import sympy as sp
x,v,h,c,eps,th=sp.symbols('x v h c epsilon theta')
dV=lambda X: X**3-X-eps
# scheme: Dx=h*vbar, Dv=h*(-c*vbar - dV(m) - th*m*Dx^2/4); unknown w1=Dx/h, w2=Dv/h
w1,w2=v,-c*v-dV(x)
N=6
for _ in range(N):  # fixed point iteration in series
    vb=v+h*w2/2; m=x+h*w1/2
    n1=vb; n2=-c*vb-dV(m)-th*m*(h*w1)**2/4
    w1=sp.series(sp.expand(n1),h,0,N).removeO(); w2=sp.series(sp.expand(n2),h,0,N).removeO()
Phi=[sp.expand(x+h*w1), sp.expand(v+h*w2)]
# flow of F + h^2 G, time h, Taylor series
F=sp.Matrix([v,-c*v-dV(x)]); Z=sp.Matrix([x,v])
J=lambda f: f.jacobian(Z)
Fp=J(F)*F  # F'F
F1=Fp  # F'F
F2=J(F)*F1  # F-prime F-prime F
# F''(F,F) = d/dt (F'F) - F'F'F  -> compute via D(F'F)F - F'(F'F)
FF=J(F1)*F - J(F)*F1  # = F''(F,F)
A=F2/12-FF/24
B=sp.Matrix([0,-x*v**2/4])
G=A+th*B
Fh=F+h**2*G
# Lie series for flow of Fh to time h
def lie(f,vec,order):
    out=f; term=f
    res=[f]
    for k in range(1,order+1):
        term=(term.jacobian(Z)*vec) if hasattr(term,'jacobian') else term
        res.append(term)
    return res
terms=[Z]; cur=Z
for k in range(1,6):
    cur=cur.jacobian(Z)*Fh
    terms.append(cur)
psi=sum((terms[k]*h**k/sp.factorial(k) for k in range(6)),sp.zeros(2,1))
d=[sp.simplify(sp.series(sp.expand(Phi[i]-psi[i]),h,0,5).removeO()) for i in range(2)]
print('difference through h^4:',d)

