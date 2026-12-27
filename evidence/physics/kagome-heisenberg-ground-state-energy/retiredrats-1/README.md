# A scaled entropy certificate and a four-gate kagome trial state

This is a bound for the spin-half model at exchange one in the thermodynamic limit. The exact local replay lower endpoint is −111516621/250000000. The rational upper endpoint is below −0.421290. The declared enclosure [−0.446080, −0.421290] leaves room for variation among numerical proposals on different BLAS builds. Run `python3 -I run.py` with Python 3.12 and NumPy 2.2.6. The final JSON gives the actual outward bound as fractions. Assertions must be enabled. The mathematical checker requires the error model below.

## Attribution and scope

The geometry of the 16-site lower witness, its compressed coefficients, basis conversion, fixed-point proposal, polynomial elementary functions, construction of the local Hamiltonian and Cholesky verification were adapted from jjoshua2 and their Claude collaboration in [LTS PR 359114](https://github.com/lefttosolve2/open-math-agents/pull/359114). The input file has SHA-256 `97f82f98abce73c93c1a72fafcbc9b838cef7fba206505db10aac17e0f802604`. Original credit and the repository's licensing terms apply to the adapted portions. This version replaces the part after the exponential eigensystem by a bound on scaled rectangular factors, changes the iteration schedule and memory use, and adds a separate exact rational variational calculation. The large research witness at [d976b0a](https://github.com/lefttosolve2/open-math-agents/commit/d976b0a231cf08ae7b95e62f0f55e8519d516ae0) has a stronger lower endpoint. The explicit upper state here improves its own ungated tile, and stronger strip bounds have been proposed in [PR 355117](https://github.com/lefttosolve2/open-math-agents/pull/355117). The compact lower endpoint is the progress over the problem's thresholds.

## Symmetry and entropy

Represent kagome by integer axial coordinates except the even-even pairs. Edges have difference in ±{(1,0),(0,1),(1,−1)}. Consider the period-(2L,2L) rhombic tori, for arbitrarily large L. The even translations and the dihedral symmetries of the triangular lattice give one orbit of edges. Rotate any edge to horizontal. Its row is odd. Inversion exchanges the two possible starting-column parities for the undirected edge, after which even translations suffice. Average a ground density matrix over this finite symmetry group and over global SU(2), preserving energy. Every bond then has expectation half the energy per site.

Let C be `SITES`, c its last site and B=C without c. All congruences and the separation of B and its half-turn image B' about c are checked by integer coordinates. Finite coordinate sets have no additional collisions for all sufficiently large periods. Weak monotonicity of von Neumann entropy gives S(Bc)+S(B'c) ≥ S(B)+S(B'). This follows by purifying the state and applying strong subadditivity. Half-turn symmetry gives S(C) ≥ S(B). See [Poulin and Hastings](https://arxiv.org/abs/1012.2050) for related use of conditional entropy.

Let [·] denote mirror averaging on C. The exact K is the mirror average of the following operators, each extended by identity to C.

* Add the 24 nearest-neighbor terms of `bonds()` with weights totaling 2. Some terms are moved by the mirror to fit PLACE.
* For overlap 0 or 1 add an arbitrary real symmetric spin-invariant operator and subtract its successive group averages over the listed isometries of that overlap. For overlap 2 subtract the copy carried by the listed isometry in place of the group average. No common fixed-point property of the several averages is necessary.

Thus the averaged state's expectation of K is exactly the per-site energy e. Every finite symmetric overlap matrix is allowed. Its construction from compressed numbers is solely a proposal.

For any positive T and self-adjoint L on B embedded by identity on c, set D=−K/T+[L]. The Gibbs variational principle applied to the marginal on C gives

    −e/T ≤ log tr exp(D−L+log(ρ_B ⊗ I_c)).

The entropy remainder S(C)−S(B) is nonnegative. For singular ρ_B, insert ρ_B+εI on the right and let ε decrease to zero after applying the bound below. The extra log term in the expectation has the requisite limit by spectral calculus.

For any replacement D' with operator-norm error at most δ, one can add δ to the log-trace computed using D'. This follows by the minimax theorem for ordered eigenvalues. The function s ↦ tr exp(D'−L+log(s ⊗ I_c)) is concave by [Lieb's theorem](https://tropp.caltech.edu/papers/Tro12-Joint-Convexity.pdf) and positively homogeneous. Its tangent at s=exp L has no constant term. Let h be the largest eigenvalue of D' and M=tr_c exp(D'−hI). In the L eigenbasis with eigenvalues ℓ, the tangent divided by exp h is tr(Ys), where

    X = diag(exp(−ℓ/2)) M diag(exp(−ℓ/2))
    Y_ij = X_ij / sinhc((ℓ_i−ℓ_j)/2),     sinhc(z)=sinh(z)/z,  sinhc(0)=1.

This is the divided-difference formula for the derivative of log. The Schur map from X to Y is positive since it is the derivative of log at exp L applied to exp(L/2) X exp(L/2). The derivative is the integral of congruences by (exp L+tI)⁻¹ for t≥0. It fixes I and is therefore a contraction on Hermitian inputs in operator norm. As tr ρ_B=1,

    e ≥ −T (h+δ+log λ_max(Y)).

## Spin blocks

Each path consists of nonnegative doubled spins starting at 0 and changing by ±1 as each spin half is added. Clebsch–Gordan decomposition gives one copy of the (S+1)-dimensional irrep per path ending at S. A scalar operator acts on these multiplicities and identically on magnetic indices. In Young's orthogonal representation a neighbor transposition is +1 when both steps agree, −1 on an up-down pair starting at spin zero, and otherwise has rows (−1/d,√(1−1/d²)) and (√(1−1/d²),1/d), with d one plus the entering doubled spin, in up-down and down-up order. These coefficients also follow from the contents of the two boxes of the two-row Young tableau. The two-spin energy is half a transposition minus one quarter of the identity.

For contiguous coupled prefixes an embedded operator repeats on each allowed path suffix. Site moves use adjacent swaps. Diagonalizing the seven mirror pairs gives sectors according to parity of the number of singlets. Mirror averaging discards off-diagonal sectors. The last pair alone is rotated back for the partial trace. For a path sector S of C extending a sector r of B, the diagonal r subblock contributes with factor (S+1)/(r+1). Testing against arbitrary embedded operators gives this rule immediately from the magnetic multiplicities. The factors in `certify` use the square root of this ratio.

## Rounding audit

Only the final matrices in the search are trusted as input numbers. They may be arbitrary finite matrices. The proof uses ordinary IEEE binary64 arithmetic with unit roundoff u=2⁻⁵³, conventional dot products (possibly fused), correctly rounded square root, and no overflow. No assumption on the accuracy of LAPACK eigensolvers, Cholesky, the starting state or the optimizer enters. All residuals are evaluated separately. The finite-size checks and the input magnitudes keep intermediate products in range. Errors below the subnormal scale are subsumed in the absolute margins. The Frobenius norm estimates `nf` include a 10⁻⁷ inflation for at most 10⁸ squared terms, with floor 10⁻¹⁴⁰. For ordinary sums of n terms, `gam(n)=1.01nu` dominates nu/(1−nu) here. Matrix product error in Frobenius norm is bounded by this factor times the two Frobenius norms. Factors above 1 in the error accumulations allow rounding of those accumulations.

For the entries of a transposition or singlet rotation, d≤17 and each nonzero 1−1/d is at least one half. One-sided rotations use two-term dot products and have Frobenius error below 16u times the operand norm per step. The budget for a two-sided step is 128u. The construction in `exponent` sums the overlap averaging, subtraction, division, permutation, embedding and addition errors. A bond transposition has at most 26 adjacent steps. The 1024u allowance per weighted term, times the square root of block dimension and divided by T, also covers the accumulation of the 24 weighted bonds. Distinct total-spin blocks combine by maximum operator error. Within each block distinct additions accumulate by sum.

For a numerical eigenvector matrix V let V₀ be the orthogonal factor from its polar decomposition. The singular values give ‖V−V₀‖_F ≤ ‖VᵀV−I‖_F. `polar_gap` evaluates this defect in chunks of 64 rows, adding the dot-product and chunk accumulation error. Defects are checked below 0.01. The exact L and D' use orthogonal factors and the stored eigenvalues. The product residual, its rounding error and at most 2.1 times the polar error times the maximal absolute eigenvalue bound each spectral replacement. `delta` adds the errors for K/T, L, its mirror embedding and the eigensystem of the exponent, including a further 5% plus 10⁻⁶.

For |z|≤64, `exp_poly` uses degree 16 on z/256, followed by eight squarings. The Taylor tail is at most exp(1/4)(1/4)¹⁷/17! < 3·10⁻²⁵. Horner's rounding error relative to the exponential before squaring is below 1.2·10⁻¹⁴ from the absolute series and 34 operations. A relative allowance of 10⁻¹¹ after squaring covers argument formation. For 0≤d≤32 the 65 nonnegative terms used for sinhc leave tail ≤32¹³⁰/131! divided by (1−1024/(132·133)). The positive-term recurrence, summation and input rounding are covered by the 10⁻⁹ Frobenius allowance in the Schur step, including division and symmetrization.

The content of the new error estimate is the order of operations. For each full orthogonal block O of D' use F=O diag(exp((m−h)/2)) with **all** eigenvalues m. Its rectangular computed approximation has Frobenius error bounded by the polar defect plus 3·10⁻¹¹ times its norm, with an additional 128u for undoing the last pair rotation. Next restrict to r, rotate by V₀ᵀ, multiply by √((S+1)/(r+1)), and scale rows by exp(−ℓ/2). The resulting exact factor A has approximation H. The bound ε on ‖A−H‖_F adds the preceding factor error, V's polar error times the restricted factor norm, and the error of the basis-changing dot products. These are multiplied by the largest row scale, with 4% extra, then the row-scaling error is added. No inverse occupation multiplies an already formed Gram matrix error.

For P=fl(HHᵀ) with product error pe, ‖H‖₂≤√(‖P‖_F+pe). Therefore

    ‖AAᵀ−P‖₂ ≤ ε (2√(‖P‖_F+pe)+ε) + pe.

The contributions are added per r, including addition errors. The exact sum is X in that sector. The positive contraction proved above transfers this error directly to Y. `largest_residual` chooses a trial shift t and computes any finite lower-triangular F. Then λ_max(Y_computed) ≤ t+‖tI−Y_computed−FFᵀ‖_F by positivity. The residual is enlarged by its matrix-product, diagonal and subtraction errors. Each sector receives its own explicit reserve. Finally Decimal.ln at 80 digits and the 10⁻⁴⁵ and 10⁻⁴⁰ guards precede exact fraction rounding down.

## Independent upper construction

The 18 integer coordinate pairs in `tile18` give one representative of every kagome class modulo (12,0) and (4,2), as checked by the residue labels. This defines a periodic tiling, compatible in particular with tori where L is a multiple of six. The 36 edges listed from positive directions count the energy once per tile. The trial vector is any nonzero integer vector in the sector with nine up spins. A short Lanczos computation proposes it. Its entries are bounded by 2²⁰ in absolute value. The normalized tensor product over tiles is acted on by all translations of the four gates in the source. Disjointness follows since no tile index occurs twice among the gate triples.

For a triple let K=[P₁₂,P₂₃] and D=10000. Then Kᵀ=−K and K³=−3K by the permutation relations. The gate is

    U = I + 2p (D K + p K²)/(D²+3p²).

It is orthogonal exactly. The energy of a bond needs at most the two gates meeting its endpoints. For these sites the reduced state is a product of the corresponding tile partial traces. Each is a Gram matrix of a reshaped integer wave function divided by its squared norm. A dot product has at most 2¹⁸ products of size below 2⁴⁰, safely within signed 64-bit integers. Further tensor products and gate numerators use Python arbitrary-precision integers and exact fractions. The trace is computed as ⟨U R,(2P−I) U⟩_F divided by four and the scale factors. Summation and division by 18 give the per-site upper bound. No clipping of inter-tile energy or assumption of vanishing boundary magnetization is involved. The thermodynamic limit transfers both the uniform lower estimate and the periodic subsequence upper estimate.
