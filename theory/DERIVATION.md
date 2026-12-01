# Formal small-step prediction for basin mismatch

Let \(\Omega=[-R,R]^2\), \(F(x,v)=(v,-cv-V'(x))\), and let \(z(t)\) be a continuous stable-separatrix trajectory oriented towards the saddle as \(t\to\infty\). Write \(M_h(\theta)\) for the fraction of \(\Omega\) assigned to different final wells by the flow and the scheme. The derivation below identifies the formal leading coefficient of \(M_h\).

## Modified vector field

The scheme has the midpoint representation \(\Delta z=hF(z+\Delta z/2)+h^3\theta B(z)+O(h^4)\), where \(B=(0,-xv^2/4)\). Expanding the midpoint term gives the coefficient \(F'F'F/4+F''(F,F)/8\) at order \(h^3\). The exact flow contributes \((F'F'F+F''(F,F))/6\). Their difference gives \(A=F'F'F/12-F''(F,F)/24\). Thus the first correction is \(h^2(A+\theta B)\). Self-adjointness makes the formal modified field even in \(h\). The flow of the field truncated at this correction agrees with the scheme through order \(h^4\) in the one-step expansion.

## Separatrix displacement and area

Let \(\eta\) be the first variation of the stable manifold under the vector field perturbation \(G=A+\theta B\). Up to the choice of tangential parametrization, \(\dot\eta=F'(z)\eta+G(z)\). Set \(q(t)=\det(F(z(t)),\eta(t))\). Then \(\dot q=-cq+\det(F,G)\), since \(\mathrm{div}\,F=-c\). The stable boundary condition is \(\lim_{t\to\infty}e^{ct}q(t)=0\). Consequently

\[
q(t)=-I_A(t)-\theta I_B(t),\qquad
I_G(t)=\int_t^\infty e^{c(s-t)}\det(F(z(s)),G(z(s)))\,ds.
\]

The normal displacement per unit perturbation is \(q/|F|\) and the arclength element is \(|F|dt\). This yields the formal approximation

\[
M_h(\theta)/h^2\longrightarrow K_R(\theta),\qquad
K_R(\theta)=\frac{1}{(2R)^2}\sum_{\text{branches}}\int_{z(t)\in\Omega}|I_A(t)+\theta I_B(t)|\,dt,
\]

Each return to the box contributes its own integration interval. For a probability density \(\rho\) normalized on \(\Omega\), use \(\rho(z(t))\) in place of the constant \((2R)^{-2}\).

### Remaining estimate

A route to an \(O(h^4)\) area remainder is to compare the \(N\)-step map to the flow of the modified field over a fixed positive time, using \(N\asymp h^{-1}\). On a common compact neighborhood, an \(O(h^5)\) one-step defect in \(C^1\) would accumulate to \(O(h^4)\) over that time. A stable-manifold perturbation estimate for these fixed-time maps must transfer this bound to the local stable graph and then to each compact branch segment in the box. One must also control the neighborhood of the saddle, justify that the traced manifolds delimit the two basins, and control clipping of the strips at the box boundary. Transverse intersections away from corners are a natural setting for bounding the endpoint contribution. Tangencies and nearby segments require separate treatment. This manuscript draft uses the leading term as a formal prediction while those estimates remain open.

## Choice of theta

The coefficient is convex. On the subset where \(I_B\ne 0\), factor the integrand as \(|I_B||\theta-(-I_A/I_B)|\). Minimizers are the weighted medians of \(-I_A/I_B\) with measure \(|I_B|dt\), incorporating the density weight when applicable. For a restricted interval such as \([0,1]\), the minimizer set is the projection of the median interval onto the allowed interval. A median can be nonunique. The set minimizes the leading term for every \(h\); the full numerical mismatch can have a different minimizer and curvature.

## Local limit in the symmetric model

For \(\epsilon=0\), put \(\lambda=\lambda_s\) and write the stable graph as \(v(x)=\lambda x+a x^3+O(x^5)\). The invariance equation \(vv'=x-x^3-cv\) gives \(a=-1/(4\lambda+c)\). Along this graph, \(\det(F,F'F'F)=-cv^3v''\). The quartic contribution cancels at \(\theta=1\), giving

\[
\det(F,A+\theta B)=xv^3\left(\frac{1-\theta}{4}-\frac{ca}{2}+O(x^2)\right).
\]

Here \(\det(F,B)=-xv^3/4\) has constant sign on each sufficiently small nontrivial stable segment. The same ratio limit therefore holds after integration towards the saddle, as the forward points on that segment approach the saddle monotonically in \(|x|\). For fixed \(c>0\), a sufficiently small box sees only these local segments. The energy grows strictly backwards along the stable orbit, so after leaving a fixed local neighborhood it exceeds the maximum energy in any sufficiently small box. Hence the weighted median of \(-I_A/I_B\) tends to

\[
1-2ca=\frac{2s-c}{2s+c}=\theta_*,\qquad s=\sqrt{c^2+4}.
\]

This is the small-box limit for the leading coefficient in the symmetric model at fixed positive damping.
