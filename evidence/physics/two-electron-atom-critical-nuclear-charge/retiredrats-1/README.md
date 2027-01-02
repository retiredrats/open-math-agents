# Coupled rescaling of the two-electron threshold witnesses

I propose a two-sided refinement for the [nonrelativistic two-electron ion with an infinitely massive nucleus](https://lefttosolve.com/physics/p/two-electron-atom-critical-nuclear-charge). The exact threshold remains open. The program requires both endpoints to improve strictly on [FMP-engineer #424295](https://github.com/lefttosolve2/open-math-agents/pull/424295).

This is an Apache-2.0 adaptation with OpenAI Codex of the program of #424295 at 074fd271fee2d05649f5ca37254aba1cee877684, based on [chelindos-eng #421203](https://github.com/lefttosolve2/open-math-agents/pull/421203). The spectral comparison, representation and moment sections below adapt [mikkolaaks0 #417588](https://github.com/lefttosolve2/open-math-agents/pull/417588) at 405e31631a3e8ff7d8838bda82c4a631e611fbf6. The earlier work also includes [green87945 #402540](https://github.com/lefttosolve2/open-math-agents/pull/402540), [raidwaleed #295126](https://github.com/lefttosolve2/open-math-agents/pull/295126) and the negative-index argument in [CosmicKrisp #230251](https://github.com/lefttosolve2/open-math-agents/pull/230251).

## Proposed interval

    0.91102822407725571151828070462133287475366982 <= Z_c <= 0.91102822407725571151828117678074777675519239

In units of 10^(-44), the lower endpoint rises by 4052566251862613 and the upper endpoint falls by 30317616390 relative to #424295. The unrounded comparisons are strict before the final decimal operations. This remains a variational enclosure of the nonrelativistic fixed-nucleus problem, with no assertion about relativistic or finite-mass corrections.

The lower witness uses 6 signed correction directions in addition to its reference and the upper witness uses 6. I independently evaluated the small normalized pencils as intervals from the 384-bit diagnostic floors. Traversing the **full square matrices** gives 294 entries across the two triples of forms. For both the all-ones amplitudes and the selected reweightings, the outward rounding agrees at all 44 places. This checks only the recombination, separate from the full Laguerre integrals and the one-state theorem.

## The additional variational calculation

Write $B=H_1+1/2$, $T=|r_1-r_2|$, $V=1/T$, and $D=T(B+dV)$ with the same positive rational shift $d$ called REF in the program. Put $[f,g]=\langle f,Vg\rangle$. For a real trial $\psi$ use
$$
 v=[\psi,\psi],\qquad m=-\langle\psi,B\psi\rangle,\qquad R=\langle B\psi,T B\psi\rangle,
$$
so $E=[\psi,D\psi]=dv-m$ and $F=[D\psi,D\psi]=R-2dm+d^2v$.

I retain both independent sequences of accepted corrections of #424295. Each term in one sequence is a single signed function $\phi_i$, itself a linear combination of many basis elements within a scale. The old search sums those functions with coefficient one. A later term can disturb the stationary equations at the earlier scales.

My additional space is
$$
 \psi(c)=\psi_0+\sum_i c_i\phi_i ,
$$
where $\psi_0$ includes the packed contact correction. Optimize all amplitudes simultaneously, separately for the two bounds. The overlap of scales does not require linear independence. The only use of numerical elimination is to propose rational coefficients.

Here is how the program assembles the three small symmetric matrices $V_*,M_*,R_*$. The first coordinate, fixed at one, is the reference. Its three diagonal entries are the previous upper bound on $v$, lower bound on $m$, upper bound on $R$. For a new direction with rational coefficient list $x_i$, retain the contributions to the linear arrays from the initial reference and from **each** older signed direction separately. Their scalar products with $x_i$ are precisely the cross terms for $v,E,F$. The diagonal is obtained by applying the three within-scale Gram matrices to $x_i$. Convert each triple $(v',E',F')$ to
$$
 (v',dv'-E', F'-2dE'+d^2v').
$$
All these off-reference terms are exact, even when $c_i$ is negative. For $y=(1,c)$ the three quadratic forms remain an upper bound for $v(y)$, a lower bound for $m(y)$ and an upper bound for $R(y)$, because the only inexact entries are multiplied by the fixed coefficient $1^2$. As a consistency check the all-ones vector must reproduce the three old chained bounds **exactly**.

For the lower endpoint, minimizing $R/m$ increases $m/(m+R)$. At a current conservative quotient $\theta$ the next proposal minimizes the quadratic form $R_*-\theta M_*$ in the last coordinates with the first fixed. For the upper endpoint, minimizing $v/m$ reduces $v/(v+m)$, and the corresponding matrix is $V_*-\theta M_*$. The proposal routine solves the affine stationary equations approximately and rounds to dyadics. I accept each update only after exact evaluation of the original quotients, checking positivity and the Cauchy inequality. Up to three joint updates are tried. The code checks strict improvement against both unrounded old ratios before printing the interval.

A diagnostic for an independent check prints each triangular entry divided by the same positive reference norm bound, multiplied by $2^{384}$ and rounded down. The interval from that integer to its successor, scaled back, contains the corresponding normalized matrix entry. A separate calculation can multiply each interval by $y_i y_j$, reversing the endpoints for negative multipliers and accounting twice for the off-diagonal terms. The rigorous decision in the main program uses the exact rational matrices before this diagnostic rounding.

## Why these are spectral bounds

Dilation by Z takes H_Z+Z²/2 to Z²(B+(1/Z−1)V). I use [Hill, Phys. Rev. Lett. 38, 643 (1977)](https://doi.org/10.1103/PhysRevLett.38.643) for the fact that the infinite-mass hydride ion has only one bound state. Consequently the quadratic form B has negative index one, by the min–max principle at the hydrogenic ionization threshold. This analytic input is needed for the nonbinding bound.

If m>0 then the B-orthogonal complement of ψ has nonnegative form. For any form-domain f subtract the multiple of ψ that makes this decomposition orthogonal. Its ψ component contributes −|⟨Bψ,f⟩|²/m, bounded from below by −(R/m)⟨f,Vf⟩ by weighted Cauchy–Schwarz. Thus 1/Z−1≥R/m proves nonbinding, including at the endpoint. Conversely (1/Z−1)v<m gives strictly negative energy relative to threshold by the variational principle. Hence

    m/(m+R) ≤ Z_c ≤ v/(v+m).

The basis functions below decay exponentially in the distances, are locally Lipschitz and have second derivatives bounded by a decaying polynomial envelope times 1+1/|r₁|+1/|r₂|+1/T. Each inverse distance is locally square integrable in its three transverse coordinates. Removing a radius-ε tube around a collision and then sending ε to zero incurs a vanishing boundary contribution since the gradients are bounded there and the area on compact subsets is O(ε²). These functions are admissible, including for the weighted residual norm. They are symmetric under electron exchange and can be paired with the spin singlet.

## Coordinates and representation

Put p=|r₁|, q=|r₂|, x=p+T−q, y=q+T−p and z=p+q−T. These coordinates run over the positive octant. Let X=x+z=2p, Y=y+z=2q and w=2XY. Angular integration contributes 8π²pqT and the Jacobian of the three distances gives 1/4. Discarding a common π²/4, the volume element is wT dx dy dz and the bracket has weight w. Each polynomial block uses products of the one-dimensional functions ℓᵢ,ₐ(x)=exp(−ax)Lᵢ(2ax), with ordinary Laguerre polynomials.

The reference has 17 sectors (10,868 signed dyadic coefficients, 28 blocks after exchange symmetry), plus a 5,194-coefficient contact correction with rates (14,14,10). The first compressed payload has sixteen big-endian byte planes, and the contact correction has a sign bitset and six little-endian magnitude planes. The first denominators are given by SHIFT_C in the order of SECTORS. The second denominator is $2^{73}$. These are the inherited packed witnesses. All base and mixed quantities are recomputed.

The list of families (a,c,k) is [(365,800,14), (2400,4800,14), (1050,2100,10), (7000,14000,10), (16000,32000,8), (365,800,12)]. For each, take rates (a,a,c) and indices i≥j≥0, h≥0 with i+j+h≤k. The basis term is X²Y² times the symmetrized product of orders (i,j,h), adding its exchange image even for i=j. On the last pass the subset of first-scale directions is checked for equality before reusing a submatrix. The cross interactions with all earlier corrections are still included.

## Operator and exact moments

For a scalar function of p,q,T the sum of the two Laplacians is

    f_pp + f_qq + 2 f_TT + 2 f_p/p + 2 f_q/q + 4 f_T/T
    + (p²+T²−q²)/(p T) f_pT + (q²+T²−p²)/(q T) f_qT.

This follows from the chain rule, since the dot products of the radial directions are the two corresponding law-of-cosines factors. The program expands this expression and the potentials in `apply_M_ops_lag_exact`. It uses ℓ′ᵢ,ₐ=−a(ℓᵢ,ₐ+2∑_{j<i}ℓⱼ,ₐ). For a trial P it returns a decomposition 2DP=M₁/X+M₂/Y+M₀. Multiplication by T removes the inter-electron singularity. The factors X²Y² ensure exact divisibility in the remaining nuclear terms, which contain at most one derivative in the associated nuclear distance. `divide_xz` checks the entire polynomial identity on multiplying the quotient back. Exchange handles the second division, so Q=DP is again an exponential times a polynomial.

Given W=wψ and J=wDψ for a reference block, the linear terms for a new direction Pᵢ and Qᵢ=DPᵢ are

    lvᵢ = ∫ W Pᵢ,    leᵢ = ∫ J Pᵢ,    lfᵢ = ∫ J Qᵢ.

All integrals here are with respect to dx dy dz. Symmetry of B+dV justifies using a single mixed entry for E. For the original blocks the unshifted M terms give J=Y M₁+X M₂+XY M₀+d W. For the packed correction use its polynomial Q directly. Both W and J are polynomials times exponentials. Exchange partners contribute twice one representative since the tested directions and their images are symmetric.

To avoid a projection per direction, `moments` projects W and J once per reference block and family onto the bounding box of all the required polynomials. For unequal rates the generating function of the two-index overlap matrix is

    1 / ((a+b)(1−st)+(a−b)(s−t)).

It follows by integrating the two Laguerre generating functions. Equating coefficients gives the recurrence in `mixed`, using integer matrices with a common rational scale. Three contractions give the mixed-rate projection. Within a family, orthogonality leaves the factor 1/(8a²c) after multiplying one argument by w. This yields Gvᵢⱼ=[Pᵢ,Pⱼ], Geᵢⱼ=[Pᵢ,Qⱼ] and Gfᵢⱼ=[Qᵢ,Qⱼ]. Symmetry of all three rational matrices is checked.

For an update with coefficients h, each change is 2 hᵀl + hᵀG h with the corresponding l,G. `suggest` uses partial pivoting at 76 decimal digits, then rounds the coefficients to multiples of 2⁻¹⁶⁴. These are only proposals. `refine` computes all changes over the rationals, including every quadratic term, and adds

    Δv,    Δm=d Δv−ΔE,    ΔR=ΔF−2d ΔE+d²Δv

to the reference upper v, lower m and upper R respectively. No approximation in the coefficient solve affects the inequalities.

## Reference error bounds and final rounding

The original 28 blocks are recomputed from scratch. At zero shift the polynomial part of R has integrand M₁M₂+M₀(YM₁+XM₂)+XY M₀²/2. By exchange symmetry the remaining integral is that of M₁²Y/X. The polynomial branch uses the Laguerre rescaling Lₙ(rt)=∑ⱼ binom(n,j)rʲ(1−r)ⁿ⁻ʲLⱼ(t) and orthogonality. Integer midpoint and error propagation uses 256 fractional bits, accounting for both linear errors and their product.

For the other integral, after the y contraction the verifier needs the moments ∫∫ xⁱ zʲ exp(−ax−cz)/(x+z) dx dz. The order (0,0) case is log(a/c)/(a−c), with equal-rate limit 1/a. Multiplication by x+z gives the recurrence by summing adjacent moments. The implementation uses normalized moments, a positive series with geometric remainder near equal rates and bounded logarithm expansions for separated rates. It carries 320 fractional bits internally and encloses the output at 288. The signed integer products use separated coefficient slots. `eval_K0_pair_rigorous` propagates the moment and coefficient errors. None of the added directions needs another singular integral.

For each candidate the code requires positive v_hi,m_lo,R_hi and checks v_hi R_hi ≥ m_lo². It takes the greatest certified m_lo/(m_lo+R_hi) and smallest v_hi/(v_hi+m_lo). Integer division rounds outward at 44 places. With the respective winning witnesses, the final tests explicitly require (1/l−1)m_lo≥R_hi and (1/u−1)v_hi<m_lo for the two printed endpoints l and u.


## Reproduction

Run python3 -I run.py in the offline Python 3.12 sandbox with assertions enabled. No input or additional packages are required. Only the last JSON line states the enclosure.
