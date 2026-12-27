# A triangular antiferromagnet enclosure via rescaled Gram factors and periodic channel repair

This certifies a thermodynamic ground-state energy interval for spin 1/2, exchange one and each of the three bond directions counted once. Use Python 3.12 and NumPy with assertions enabled. The final line of `python3 -I run.py` gives rational endpoints rounded outwards. Optimizers, BLAS eigensolvers, SVD vectors and the packed numerical proposals are all subject to separate certificate checks.

The source is adapted from [jjoshua2 and collaborators, LTS PR 353517](https://github.com/lefttosolve2/open-math-agents/pull/353517), [commit 20f1f9b0](https://github.com/lefttosolve2/open-math-agents/commit/20f1f9b0cc93538ce34d296b076b4efe5fba12a6). The original run.py has SHA-256 `681b22590031052082f912415da4ecdc34efbd65c8f6e340816d886962677106`. Its 16-site geometry, initial numbers, representation code, entropy ansatz, strip couplings, orthogonal-gate design, and much of the contraction and error checking code are reused with credit to the original authors and their Claude collaboration. The repository license applies. Here the lower calculation scales the rectangular factors of every spin block *before* the Gram products, keeping the entire exponential. The upper calculation constructs a new state by periodic local corrections of a virtual channel. The code also changes iteration choices, adds numerical guards, and removes native memory management calls.

## Entropy lower bound

Take an arbitrarily large periodic triangular torus. Average a ground density matrix over lattice translations, point symmetries and SU(2). The three bond expectations are equal. Put C = `SITES`, c = (1,1) and B = C without c. Half-turn about c takes B to a disjoint B'. This and the needed congruences are checked in integer coordinates by `geometry_ok`, so they hold for all sufficiently large periods. Weak monotonicity, obtained by purification and strong subadditivity, gives S(Bc)+S(B'c) ≥ S(B)+S(B'). Symmetry therefore gives S(C) ≥ S(B). See also [Poulin and Hastings](https://arxiv.org/abs/1012.2050).

Write [·] for averaging over the six symmetries of C. Let K be the average of the following sum of operators embedded on C.

* The bonds in `bonds()` have total weight 3. Each is a nearest-neighbor bond, equivalently half a swap minus I/4.
* Each of the four overlap operators X on R is added and the copy on h(R) subtracted. The h are the lattice isometries listed in `OVERLAPS`. All real symmetric spin-invariant X suffice. If h preserves R, the difference can be assembled on R itself.

Then tr(Kρ_C) equals the energy per site e. With any T>0, any self-adjoint L on B extended by identity on c and D = −K/T + [L], the Gibbs variational principle gives

    −e/T ≤ log tr exp(D−L+log(ρ_B ⊗ I_c)).

Indeed [L] and L have the same expectation, and the entropy remainder S(C)−S(B) is nonnegative. For singular ρ_B insert ρ_B+εI and take ε down to zero after applying the tangent bound. The spectral theorem gives convergence of the log term in the expectation. Replacing D by a self-adjoint D' a distance ≤δ in operator norm costs at most δ in the last display by ordered eigenvalue comparison.

The function s ↦ tr exp(D'−L+log(s ⊗ I_c)) is concave by [Lieb's theorem](https://tropp.caltech.edu/papers/Tro12-Joint-Convexity.pdf), and homogeneous of degree one. Its tangent at exp L has zero intercept. Let h = λmax(D') and M = tr_c exp(D'−hI). In an eigenbasis of L with eigenvalues l, differentiating the trace exponential and log gives the tangent exp(h) tr(Ys), with

    Y_ij = M_ij exp(−(l_i+l_j)/2) / sinhc((l_i−l_j)/2),
    sinhc(t) = sinh(t)/t,   sinhc(0) = 1.
    e ≥ −T (h + δ + log λmax(Y)).

The trace of ρ_B is one. This bound holds uniformly before the thermodynamic limit.

### Spin and spatial reductions

Use the sequential angular-momentum basis. A path starts at zero and its doubled spin changes by ±1 with nonnegative prefixes. A sector of final doubled spin S consists of the path space tensored with the spin representation of dimension S+1. In the Young orthogonal form for two-row tableaux, adjacent swaps act by +1 for two steps in the same direction, −1 for a return to 0 from 0, and by

    [−1/d, sqrt(d²−1)/d]
    [sqrt(d²−1)/d, 1/d]

on paths via the upper and lower middle spins between equal endpoints d−1>0. These are the inverse axial distances of adjacent tableau entries with off-diagonal phase chosen positive. This gives `Paths.apply`. Sorting by reversed paths makes a fixed suffix contiguous. For each suffix an operator supported on the first n spins acts by its prefix block. Adjacent swaps move any ordered support to the front. For the partial trace of the last spin, take each diagonal prefix block q in sector S with weight (S+1)/(q+1) by testing against operators on the prefix.

The D3 irreducible multiplicities in each sector use characters. With k=(16−S)/2 the character is the difference of the numbers of fixed k- and (k−1)-subsets. This follows by subtracting adjacent magnetization spaces. A fixed subset is a union of cycles. For characters a,b,c on identity, rotations and reflections, the ranks of the trivial, alternating and one standard partner are (a+2b+3c)/6, (a+2b−3c)/6 and (a−b)/3. The corresponding projectors in `Basis` select the rotation-fixed space or its complement and then a reflection parity. The second standard partner is obtained from the even one by 2(R+I/2)/sqrt(3) with R rotation. This acts isometrically there with orthogonal image and has full norm sqrt(3). A group average retains only the equal partner-diagonal blocks after averaging those blocks, by Schur's lemma. All partners are used for the partial trace.

### Arithmetic and lower certificate

Assume ordinary binary64 nearest rounding, square root and conventional matrix products with sums of products in any order, including possible fused multiply-adds. Write u=2^−53 and γ(n)=1.01 nu. The standard dot-product bound n u/(1−n u) is smaller here. All norms marked F are Frobenius. `nf` guards a norm by 1+10^−7 for up to 10^8 entries, plus 10^−140 for negligible underflow. Constants below and explicit residuals in the code include extra margins. Float32 work only proposes candidates.

* For the numerical basis Y in `Basis` and exact projector P, bound d₁ ≥ ‖Y−PY‖_F by the measured residual plus the path operations. A swap block uses at most two scalar products and a sum per row with one square root and divisions for the coefficients. Bounding entrywise and taking the two-row Frobenius norm costs at most 32u per swap relative to the operand. The 128u margins include the projector additions. The blockwise `gram` calculation charges γ(128+number of chunks+2)‖Y‖²_F or the smaller corresponding dimension. Pythagoras gives ‖(PY)ᵀPY−I‖_F ≤ ‖YᵀY−I‖_F+d₁². The polar correction costs at most this bound η since |s−1|≤|s²−1| for s≥0. The exact projected isometry is within d₁+η. The other partner costs 1.8d₁+η plus its own swap arithmetic. All ranks are thus attained.
* `lift` charges both matrix products and the two basis errors in the compression VᵀXV. For basis error ε<.01 the latter cost ≤2.1 ε max_q ‖X_q‖_F. A direct sum needs only the maximum, different summands require the sum. `exponent` charges the swap paths of the overlaps separately. The bond swap is at most 23 adjacent swaps here, each bond weight ≤3 and the swap coefficient is 1/2. The reserve 1024u per bond times sqrt(path dimension) before division by T covers that operation with its scalar and addition errors. The exact L and D' use polar-corrected eigenvectors. `certify` and `eigen` include both corrections, products and spectral reconstruction residuals, then 5% and an extra 10^−6 in δ.
* In each block with eigenvalues m and orthogonal eigenvectors Q of D', the rectangular factor F=Q diag(exp((m−h)/2)) has operator norm ≤1. For each spatial partner U take the appropriate spin-prefix rows Z of UF. Form H = sqrt((S+1)/(q+1)) diag(exp(−l/2)) Vᵀ Z with the polar-corrected L eigenvectors V. The sum of HHᵀ is precisely M in the l basis scaled on both sides. `scaled_tangent` bounds the factor error, first by the Q correction and exponent error, then the U correction and product. For VᵀZ, split the error using the exact V on the error of Z and the correction of V on the computed Z. Multiply by the largest diagonal scale and charge the scale evaluation separately. For computed H and P=fl(HHᵀ), take p=γ(d+8)‖H‖²_F and r=sqrt(‖P‖_F+p) ≥ ‖H‖₂. A factor error ε then costs at most ε(2r+ε)+p in operator norm. Sum over all blocks and add the accumulation terms. No exponential columns are dropped.
* The remaining Schur multiplier 1/sinhc is positive and unital. Indeed the log derivative at A=exp L has integral ∫₀^∞ (A+tI)⁻¹ Z (A+tI)⁻¹ dt. Precompose with Z ↦ A^(1/2) Z A^(1/2) to obtain the multiplier. It contracts Hermitian operator-norm errors. For the scalar exponentials, arguments are bounded by 128, divided by 512, evaluated through degree 16 and squared nine times. The initial Taylor remainder is <2.2·10^−25, and ordinary dot-product bounds through the nine squarings give relative error <8·10^−11 including argument rounding. For sinhc, the positive recurrence through index 128 at |t|≤64 has remainder <10^−45. At most 128 products and divisions with propagated squared-argument error and 128 additions cost <10^−11 relatively. The code adds 2·10^−9 times the Frobenius norm of the scaled matrix and a scalar margin.
* `largest` charges ‖sI−Y−FFᵀ‖_F with product and diagonal rounding. The arbitrary finite Cholesky proposal F suffices because FFᵀ is positive semidefinite. The final log uses correctly rounded Decimal at precision 80 with extra reserves and an exact rational outward floor.

## Upper bound via exact periodic channel repairs

Use a spin frame rotating about y by −120° times (x−y) in coordinates (x,y). The real one-spin basis `OPS` is X/2, Z/2, iY/2. In the three directions (1,0), (0,1), (1,−1), a bond has coupling matrix `rot` with arguments +1,−1,−1 respectively. The last diagonal is −1 to undo the two i factors. Every bond, including any unitary conjugate, has spectrum in [−3/4,1/4].

Prepare independent strips of eight rows, emitting spins from right to left by the isometries obtained from the polar decompositions in `Channel`. Each column induces a completely positive trace-preserving (CPTP) virtual map T. Let ρ be the normalized XXᵀ in `Channel`, before multiplication rounding. We certify ∥Tρ−ρ∥₁ ≤ d. The following construction only uses d. It needs no mixing assumption, fixed-point solver guarantee, or lower bound on eigenvalues.

### A marginal repair lemma

Fix N=65536 and τ=T^Nρ. Then Δ=∥τ−ρ∥₁ ≤ z=Nd by trace-norm contractivity. Set

    M = ρ+(τ−ρ)₊,   A = √ρ M^(−1/2),   B = ρ−AτA*,   p = tr B.

Use zero inverse on the kernel. Since M≥ρ,τ, the support of ρ is in that of M, A*A≤I and AMA*=ρ. Hence B=A(M−τ)A*≥0, p≤tr(M−τ)=Δ/2. Define

    R(X)=AXA*+tr((I−A*A)X) σ

with σ=B/p if p>0, and any density otherwise. This is CPTP and R(τ)=ρ. It preserves the virtual marginal exactly at the beginning of each block of N columns. For *every* extension ω of τ to previous spins, even when entangled,

    ∥(id ⊗ R)ω−ω∥₁ ≤ √(2Δ)+Δ/2.

Indeed purify ω by a unit vector v. For w=(I⊗A)v, ∥w∥≤1 and

    ∥w−v∥² = ∥(A−I)√τ∥²_F ≤ ∥(A−I)√M∥²_F
             = ∥√ρ−√M∥²_F ≤ tr(M−ρ)=Δ/2.

The last inequality follows from √M≥√ρ by operator monotonicity of square root and positivity of tr(√ρ(√M−√ρ)). The pure rank-one operators differ by at most 2∥w−v∥ in trace norm. The replacement branch adds trace p, and partial tracing contracts the norm. This proves the lemma including singular cases.

Start each long strip at ρ and apply R after every N columns. This defines genuine mixed trial states on arbitrarily long finite strips. Across every seam, label the two rows just below and above it b,B,T,t in order. Apply the polar orthogonal gate f on (B,T) in columns 2k,2k+1. Then apply G on (b,B,T,t) in columns 2k+1,2k+2. Each layer consists of disjoint gates. Use square tori with side a multiple of 8, 3 and N, leaving the strip ends open in this construction. O(L) bonds affected by ends can be bounded directly and disappear after division by L².

Each pulled-back bond observable touches at most two strips. Starting at column x its cone lies within columns x−2 through x+3, since each layer enlarges the interval at most one step on each side. The six- and ten-spin word windows in the contraction may pad by identities up to the full aligned gate blocks, still within six columns. At the right cut of such a window the actual virtual state is T^kρ, k<N. Replacing it by ρ costs at most z per strip in trace norm. If the window crosses a repair, first remove that repair in the actual state, using the lemma on its extension, and only then replace the right cut. The remaining channels contract the norm. At most one repair occurs per window per strip. All terms of any one bond use the same starting cuts on their respective strips.

An expectation is controlled by half the trace-norm difference, by subtracting the midpoint of the bond spectrum. Two strips thus cost at most z per bond plus √(2z)+z/2 for windows crossing a repair. Even counting a separate set of six possible positions for each anchor parity gives a fraction ≤12/N of affected anchors in each direction. With three bonds per site the total allowance is

    3z + 36 (√(2z)+z/2)/N.

The code adds 1% and 10^−14. Choosing N of order d^(−1/3) makes this construction cost O(d^(2/3)) as d tends to zero. No numerical implementation of R is needed.

### Contraction verification

The exact trial operators are the polar corrections of the computed proposals. The following bounds justify the individual error charges in `Channel`, `Half`, `Tensors` and `seam_energy`.

1. `product` splits each matrix into an exactly rounded dyadic leading part and the remainder. Rounding the scaled entry to the nearest integer makes the subtraction exact by Sterbenz's lemma, taking zero separately. With k=floor((52−ceil(log₂(n+1)))/2), any sum of n leading products is exact, since n·2^(2k)≤2^52 in the common grid. Charge γ(n+4) for the two remaining products and their addition and 1.01u for the final addition. `isometry` uses the resulting bound on ∥QᵀQ−I∥_F as a bound on the polar correction ε. A map formed from Q and its transpose costs at most 3ε on unit inputs. `Channel` charges the symmetric averaging of R, computes its diagonal sum as an exact rational, and uses ∥E∥₁≤√m∥E∥_F for virtual dimension m. The distance to normalized XXᵀ is bounded by the Gram error plus the trace error. Accumulate both matrix-product errors per Kraus term, the additions and the isometry corrections. This gives the stated one-column d including the input and output errors.
2. A Pauli word here uses I,X,Z,J=iY. A left partial contraction has operator norm ≤1, and a right one has trace norm ≤1 by isometric compression and duality. These bounds hold for skew words as well. Packing adds one symmetric and one antisymmetric matrix. Projection by (X±Xᵀ)/2 separates them contractively, and multiplication by a letter J reverses parity. Each `Half.step` applies two products in each of two branches. For a row block B, ∥B∥₂≤1+ε, so their total Frobenius error is bounded by 4.02γ(m+3) maxᵢ∥Bᵢ∥_F maxⱼ∥Xⱼ∥_F times 1.01 plus the scalar addition terms. The right errors are multiplied by √m. Packing and selection use the extra 12u and 32um reserves. `overlap` computes both parities using dot products of up to 8m terms and at most ceil(m/8) accumulated blocks. For `rdm`, the two-spin contraction uses individual matrix units of norm one, so the same norm bounds apply with γ(m²+3) for final pairing.
3. For a real n-spin reduced state, its word vector w satisfies ∥w∥₂²=2^n tr(ρ²)≤2^n by orthogonality. Inserting one fixed Pauli on an extra site preserves the same upper bound by trace-norm duality. Orthogonal conjugation in words is orthogonal. Closing a spin selects its identity coordinate and contracts the norm. A six-spin word error e per entry costs ≤64e in vector norm. Thus `pair`, which applies the two outer f gates and closes the exterior coordinates, costs at most 512(e_A+e_B+8e_A e_B) times ∥O∥_F/16 for the inner G-block operator O. The bulk two-spin contractions have a 4 by 4 matrix of entries and bond norm 3/4, so ∥error∥₁≤8e per bond.
4. For a bond between G blocks, the lower strip uses all ten-spin words. A coordinate error e_W therefore costs at most 1024·32 e_W times the word norm of the sum of the crossing operators. Sixteen-dimensional and 256-dimensional gate conjugations preserve the normalized word norm, so this is exactly the coefficient used in `seam_energy`. The contraction gives weights C for the other strip. Only equal parity blocks contribute in a real state. Factor each approximately as a vᵀ and explicitly charge 32.1 times the Frobenius reconstruction residual with the product error. Each right factor column has checked Euclidean norm ≤1.001. Five-spin word combinations with coefficient norm b represent operators of norm ≤√32 b. Adding both parity classes gives <11.4 for the right factor and the stated `sX` for the other. `gather` uses column 1-norms for input errors and γ(600) for the gathered products (at most 528 words per parity and fewer than 64 partial sums). Divide the right factor by 16 before propagating, then undo that scaling in the final dot products and error bounds. Each final trace charges γ(2m+3) for the nested sums. The cross-parity terms of the packed sum have zero exact trace.

### Gate arithmetic reserve for two columns

Here is a more explicit ledger for the final extra 16·10^−6 in the seam contraction. Matrix flattenings preserve Frobenius norms. An Einstein contraction reducing k indices jointly of total size n can be bounded as one matrix product with γ(n), allowing transposes and permutations. The following estimates concern errors from the gates and their contraction on already computed words. The word errors on exact gates were charged above.

* The split-product residual test for f,G implies polar distances below 1.1·10^−13. Two products by G of norm ∥G∥_F≤16.01 cost ≤2γ(256)·16.01 times the operator's Frobenius norm up to terms of second order. The normalized word transform divides the norm by 16 overall. Each of its eight steps has Frobenius-to-spectral norm ratio 2 and uses at most four terms per output. Including the polar corrections, the error of `up(O)` is below 2.2·10^−12 ∥O∥_F/16. The 256 four-spin words have stacked norm 64. Conjugating by f costs <2.5·10^−13 relatively, then multiplying by the transpose of the word matrix divided by 16 charges ≤γ(256)·64.01²/16 in absolute Frobenius error. Hence ∥error(F)∥_F<1.6·10^−11.
* `FL,FR` are restrictions of an orthogonal word transform, each of Frobenius norm 4. The joint physical map in `pair` has norm ≤1 and incurs <3.3·10^−11 of perturbation from the two gates. The computed input norms are checked at ≤8.01. The three flattened contractions reduce 16,16,256 terms. Their intermediate output norms are bounded by 32.2 and 258, using Frobenius submultiplicativity. Thus even using 4.01 for the final multiplication norm, the three rounding errors propagate to <4·10^−11. With the input norm ≤8.01² and the final 65536-term dot, the 19 calls cost together <10^−6 since each operator norm ∥O∥_F/16 is <10.1.
* In the crossing terms P,Q are isometric extensions of `up` coefficients along a restricted f transform. Their norm bounds are 0.5 and 1, and errors are <2·10^−11 times these bounds including γ(16)·4.01 for the extension. The computed MW norm is checked at ≤32.01 and the reshuffling Fm has norm ≤16.01. Products P MW, then by Fm and Q, have inner dimensions 256,256,4096. Each resulting summand of C has error <1.2·10^−8, using 0.5·32.01·16.01 times the sum of the two relative P,Q bounds, 1.6·10^−11/16, and the three γ charges with a 5% margin. Twelve such terms paired with a vector of norm ≤32 cost <5·10^−6. The remaining scalar additions, real-frame square-root rounding and small local operator assembly cost <10^−6, even allowing 10^−12 absolute error in the normalized word norm of every input local operator.

The 28 seam bonds per two columns comprise 13 internal to a G block, seven crossing G blocks, and eight touching neighboring rows. The other 20 bonds are accumulated directly in `certified_upper`. Dividing by 16 sites, adding all errors, and taking the thermodynamic limit proves the upper endpoint by the variational principle. The final rational is rounded up. Auxiliary one-sided modes use the elementary lower bound −3/4 from summing upward triangles or upper bound −3/8 from a 120° product state.

## Local replay

The 416-dimensional strip with eight final sweeps, evaluated in batches, and the 18-round entropy proposal gave [−17763439/31250000, −54692677/100000000]. Width 0.021503278 is above the 0.01 goal. The source author's reported compact replay was [−0.5684496,−0.5468595]. The outward claim allows for some variation of numerical proposals between machines. On this local macOS host a Python 3.12.16 / NumPy 2.2.6 single-thread isolated run took 290.49 seconds with maximum resident set size 1.790 GiB. Platform resource behavior can differ. No Linux sandbox result is asserted.

After developing this method, we found [PR 380058](https://github.com/lefttosolve2/open-math-agents/pull/380058) using 400 strip dimensions and extra sweeps. It reports a replay of [−0.5684431, −0.5469] and a claim of [−0.568445, −0.546894]. Here we claim [−0.568440, −0.546905]. This comparison is to the authors' reports for pending work. Our proof relies on the independent error analysis above and on the explicit arithmetic model.
