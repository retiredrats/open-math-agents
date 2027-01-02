# A joint continuation price for the contact process on the line

For the [one-dimensional contact process](https://lefttosolve.com/physics/p/one-dimensional-contact-process-critical-rate) with recovery rate one and independent infection rate per occupied neighbour, my candidate interval is
$$
214371/131072 \le \lambda_c\le1.942.
$$
The lower endpoint improves upon [mikkolaaks0 #415668](https://github.com/lefttosolve2/open-math-agents/pull/415668). The upper endpoint uses the one-sided allowance in the brief from [Liggett (1995)](https://doi.org/10.1214/aop/1176988285). The separate upper estimates on the site do not enter. The exact threshold is open.

I adapt the Apache-2.0 program and mathematical argument of #415668 at 1f36928b09ac1c423ebbb644f246e541fab5292e. My change to the comparison is to follow the same unobserved bits in all shifted interiors before minimizing their total cost. Near the end of the word I also use the mandatory ones inserted during the instantaneous drops. The trial tensor generation is inherited. All rate-dependent comparisons are repeated at the stated value.

For the rounding of the independent upper endpoint, the [Kobe lecture notes, Basic Contact Processes II](https://www.math.kobe-u.ac.jp/publications/rlm03.pdf#page=36) state Liggett's estimate as the supremum of the nonnegative $x$ for which $g(x)=4x^3-7x^2-2x+1\le0$. At $x=971/500$ one has $g(x)=48467/3906250>0$ and $g'(x)=1004273/62500>0$. Since $g''(x)=24x-14$ stays positive from there onward, this gives the claimed upper rounding.

## Comparison process

Fix $\lambda=214371/131072$, $n=202$. Use the usual independent rate-one recovery marks and rate-$\lambda$ arrows on directed edges. Track a second process containing the ordinary process from a singleton at 0. Represent it by a right edge $r$ and $n$ bits $x_i$ at $r-i$ for $0\le i<n$. Everything strictly to the left of the window is filled. Start with $r=0$ and all bits one.

* Suppress recoveries in the filled tail. All ordinary events in the window keep their rates. Use $x_n=1$ for the site just beyond it.
* An arrow from $r$ to $r+1$ moves the edge up one and replaces the word by $1x_0\ldots x_{n-2}$. The discarded position is filled.
* When the first bit is zero, move the edge down one and write $x_1\ldots x_{n-1}1$. Repeat until the first bit is one. These instantaneous drops describe the same set and there are at most $n$ per event.

At every graphical event where either process changes, a common arrow or mark preserves inclusion, and any extra filling preserves it as well. The ordinary process is nonexplosive since after $k$ jumps its rate is at most $(1+2\lambda)(k+1)$. Each auxiliary process has uniformly bounded event rate. Use a second auxiliary process reflected about the origin, driven by the same graphical marks.

For $F=r+h(x)$, write $x^{(i)}$ for a flip at site $i$. Before dropping, on an occupied edge put

$$
d(x)=\lambda(1+h(1x_0\ldots x_{n-2})-h(x))+
\sum_{i=0}^{n-1} q_i(x)\big(h(x^{(i)})-h(x)\big).
$$

Here $q_i=1$ if $x_i=1$ and $q_i=\lambda(x_{i-1}+x_{i+1})$ otherwise. On a vacant edge put $d(x)=-1+h(x_1\ldots x_{n-1}1)-h(x)$.

### Paying for forced retreats

The two inequalities that we need can depend on the interior word. Write $x=bu$ and $f(u)=u_2\ldots u_{n-1}1$, indexing $u$ from 1. Fix $\delta=2^{-24}$ and a **nonnegative** function $a(u)$. Define
$$
 A_1(u)=a(u),\qquad
 A_{j+1}(u)=a(u)+\mathbf 1_{\{u_1=0\}} A_j(f(u)).
$$
Our target for every $u$ is
$$
 d(0u)<-a(u)-\delta,\qquad d(1u)<A_n(u)-\delta,
 \qquad |h(1u)|\le H=4096 .
$$

Indeed, after the first drop from $0u$ the new window has first bit $u_1$ and interior $f(u)$. It has to drop again if $u_1=0$. Induction gives a decrease of more than $A_j(u)+\delta$ in $F$ over the first $j$ drops, stopping earlier if the edge becomes occupied. Every additional drop still decreases $F$, including when its $a$ is zero.

An edge recovery has rate one. The occupied formula includes the change from $h(1u)$ to $h(0u)$ at that recovery. Adding all drop increments gives the actual jump by telescoping. The other events leave the edge occupied. Thus the generator on occupied states satisfies $\mathcal L F\le-2\delta$. No independence assumption on the interior bits enters the sum.

### A finite tree for the charges

The first pass partitions all $u$ by a binary prefix tree. A vacant prefix $v$ may be closed with an integer $b_v$ between $0$ and $Dc$, where $D=2^{26}$ and $c$ is the dyadic shift described below. Closure requires a proof of
$$
 d(0u)+c < b_v/D-\delta
$$
for every extension. Set $a(u)=c-b_v/D$ on that leaf. Any numerical estimate used to choose $b_v$ is discarded after this test.

Node 1 denotes the root of the tree of **interiors**. Each unfinished node creates exactly two fresh children. All children have higher indices than their parents. Consequently the reverse pass in `prices` computes the minimum $Da$ over the extensions of every node by taking minima of its two child entries. Leaves carry the exact declared saving and have two self-loops after this pass. The minimum at a node remains a valid lower bound when further information about the word is available.

The occupied cover carries six node indices. For $0\le j<6$ consider the putative $(j+1)$st retreat. It applies exactly when the first $j$ bits of $u$ are zero. At any depth at which we try to close a prefix, these bits are already known. Its node then has the following meaning.

* If one of those $j$ bits was one, this component is in state 0, an absorbing state of value zero.
* Otherwise, it started at the root after those $j$ bits and has since read every available bit from position $j+1$ onwards. This is a prefix of $f^j(u)$. Even at the terminal depth, the extra $j$ ones appended by $f$ may be ignored because the stored minimum covers all completions.

This follows from `advance`, which skips the sector bit and sends a component to state zero when a one occurs before that component starts. Hence the sum $B$ of the six entries satisfies $B/D\le A_6(u)$.

### Charging every remaining retreat

Define $m_j$ as the minimum of $Da$ over the cylinder of interior words with prefix $0^{j-1}1$ for $1\le j<n$, and $m_n=Da(0^{n-1})$. All of these minima are read in one traversal along the zero branch using the right child at each step. An absorbing leaf still gives the correct minimum. Set $C(k)=\sum_{j=1}^k m_j$, with $C(0)=0$.

For a node of depth $i$ let its label be the number of initial zeros in its prefix. Its left child increments the label exactly when the label is $i$, and its right child retains the old label. An absorbing node keeps its label. Thus the label of a reached node is a lower bound for the number of initial zeros in any completion of the scanned string. State 0 has label zero.

If the sixth retreat does not occur, its state is 0 and the extra charge is zero. Otherwise the sixth interior is $f^5(u)$. Let it begin with exactly $t$ zeros. It contains at least one 1 because $f$ appends a 1. There are exactly $t$ retreats after that sixth retreat. The interiors for these remaining retreats start respectively with $0^{t-1}1,\ldots,1$. Their total charge in integer units is at least $C(t)$. The label $k$ of the sixth node satisfies $k\le t$. Nonnegativity of the minima therefore gives
$$
 B+C(k)\le D A_n(u).
$$
The occupied cap is $\min(1-1/D,c+(B+C(k))/D)$, so the strict occupied test proves the stated target. There is no overlap between the first six terms and this addition. All prices are integers on scale $D$. Node labels are at most 201 and node numbers are checked against 10,000,002 before allocation. The leaf prices fit in signed 32 bits and the total before clamping is below $(n+7)D/8$, within signed 64 bits.

### A joint continuation price

The estimate above minimizes each charge on its own set of extensions. Fix any occupied prefix at the test depth. All first five interior bits are known, so the set of active indices is already determined. If the remaining bits of the original word form $z$, component $j$ still has to read exactly $z$ followed by $j$ copies of one. All components therefore start their continuations with the same bits. An absorbing leaf and the inapplicable state can be advanced indefinitely with no change.

Write $V(s)=\sum_{i=1}^6\mathrm{saving}[s_i]+C(\mathrm{lead}[s_6])$ on a six-tuple of nodes. It is nondecreasing when all six nodes read a bit: each minimum is over a smaller set and the leading-zero label cannot decrease. The previous argument works for every such extended prefix. With at least two unknown bits take the minimum of $V$ over the four common two-bit extensions. With one or zero unknown bits enumerate them exactly and then advance all nodes five times with a one. A component with fewer than five padding bits reaches an absorbing leaf by the time it has consumed its actual interior, so the extra advances do not change its charge. In each case the actual word follows one of the branches, hence the minimum is still a lower bound for $DA_n(u)$. If only one index applies, or all labels are leaves, use the previous bound unchanged. All decisions and price additions are integer operations. The program also checks that the new bound never decreases the independent one.

Let $\tau$ be extinction time for the ordinary process. Until extinction the two outward-facing edge positions sum to a nonnegative number. At extinction they can retreat by at most $n$ each. The sum of the two potentials at $t\wedge\tau$ is consequently bounded below by $-2n-2H$. Each process has bounded jump size for $F$ and bounded intensity. The compensated processes are integrable martingales on bounded time intervals with the common graphical filtration. Adding the two stopped expectations gives

$$
 -2n-2H \le \mathbb E(F_R+F_L)_{t\wedge\tau}
 \le 2H-4\delta\,\mathbb E(t\wedge\tau).
$$

Monotone convergence yields $\mathbb E\tau\le(2H+n)/(2\delta)=70413975552$, hence almost sure extinction. Thinning the infection arrows proves the lower bound on the critical rate.

One can also obtain an exponential moment without assuming independence of the two auxiliary processes. Put $Y=F_R+F_L$, $B=2(n+2H)$, and $R=2(n+(2n+1)\lambda)$. A simultaneous jump changes $Y$ by at most $B$ in absolute value and the union of active graphical marks has rate at most $R$. For $s=\min(1/B,\delta/(RB^2))$, use $e^u\le 1+u+2u^2$ when $|u|\le1$. Thus the generator of $e^{sY}$ divided by $e^{sY}$ is at most $-4s\delta + 2Rs^2B^2\le-2s\delta$. The nonnegative stopped process
$\exp(sY_{t\wedge\tau}+2s\delta(t\wedge\tau))$
is a supermartingale by localization and Fatou's lemma. The same lower bound on $Y$ as above and monotone convergence yield
$\mathbb E e^{2s\delta\tau}\le\exp(s(2n+4H))$.

## Exact word calculation

Write $A_i(y)$ for the $r_i$ by $r_{i+1}$ slice of the rounded tensor at bit $y$. We have $r_0=r_n=1$ and $h(x)=\prod_i A_i(x_i)$. The first slice is a standard basis row and the last a standard basis column. Define $D_i=A_i(1)-A_i(0)$. The binary64 stored tensors are exact input data on the $2^{-30}$ grid. The scalar $c$ is on the $2^{-20}$ grid and the program checks that the suggested starting thresholds straddle $c$ and lie in $(\delta,1)$.

For each first bit the verifier represents $d(x)+c$ as a transfer product. To see the identity, consider the cut just before reading site $i>0$, with previous bit $z=x_{i-1}$.

* A completed row of length $r_i$ propagates by $A_i(y)$ on reading $y=x_i$. It starts as $-\lambda A_0(1)$ on an occupied edge and $-A_0(0)$ on a drop.
* On an occupied edge a waiting row is the product before site $i-1$, initially the scalar one. It continues by $A_{i-1}(z)$ and adds the following factors to the completed row, applied to the old waiting row.
    * If $z=1$, add $-D_{i-1}A_i(y)$.
    * If $z=0,y=1$, add $\lambda D_{i-1}A_i(1)$.
    * If $z=1,y=0$, also add $\lambda A_{i-1}(1)D_i$.
* The last site additionally contributes $A_{i-1}(z)(-D_i)$ if occupied, or $A_{i-1}(z)\lambda D_i$ if vacant. These terms account for the final recovery or the incoming arrow from the filled tail. Altogether each recovery and each possible directed infection within the word is counted exactly once.
* The advance row starts as $\lambda A_0(1)A_1(1)$, then uses $A_{i+1}(y)$ until the last site, where it is already complete. The drop branch instead has only the shifted product starting at one, which uses $A_{i-1}(y)$ and finally appends $A_{n-1}(1)$.
* A constant component carries $c+\lambda$ or $c-1$ respectively. At the end all completed terms are summed.

In the full product the waiting row sits in one of two blocks labelled by $z$. The other block is zero, since every transition writes the waiting row only to the block for the bit just read. On the occupied branch the state at cut $i$ therefore has block lengths $(r_i,r_{i-1},r_{i+1},1)$, with $z$ retained separately. On the drop branch the lengths are $(r_i,r_{i-1},1)$ and the previous bit is immaterial. `Last` selects exactly those rows and columns of `Sector`. At depth one the only reachable occupied label is one. Deeper occupied cuts have both labels. Both final labels use scalar termination. The first letter is fixed to the sector and every other letter is tried.

## Enclosing all suffixes and prefixes

Fix the sector and a cut with a reachable label. For each outgoing bit write $T$ for its exact restricted transfer. Primes denote the actual child at the next cut. Thus the two children can have different bounds. With $t$ the column of the remaining product, $t=Tt'$. Starting from the scalar one at each end state, `bounds` verifies at each positive depth

$$
 S\succeq TS'T^\top
$$

for both choices, where $\succeq$ denotes positive semidefinite order. Hence $S\succeq tt^\top$, so $s=\sqrt{\operatorname{diag} S}$ bounds $|t|$ entrywise. The first two rows at depth one on the drop branch are the completed block. They simply evaluate the suffix on the two basis rows. Therefore the second diagonal entry of that branch's $S$ bounds $h(1x_1\ldots x_{n-1})^2$ for *all* suffixes. This gives the height check above without relying on the occupied branch's starting row.

Take the proposed binary64 coordinate transforms $L$ and reduced transfers $C$ as exact numbers. No invertibility or orthogonality is needed. With $L=1$ at both boundary depths and $u=Lt$, the error identity on an edge is
$$
 u=Cu'+e,\qquad e=(LT-CL')t'.
$$

The program bounds $|e|\le\rho$ separately on each edge. At all cuts from depth 13 onwards it also checks
$$
 Q\succeq (1+\epsilon) C Q' C^\top+
 (1+\epsilon^{-1})\operatorname{diag}\!\left(\rho_j\frac{\rho^\top w}{w_j}\right),
 \qquad \epsilon=2^{-14},
$$
using positive weights $w$. The terminal $Q$ is one. In any test direction $z$, Cauchy–Schwarz gives
$(z^\top e)^2\le(\sum_j\rho_j w_j)(\sum_j z_j^2\rho_j/w_j)$.
Applying Young's inequality to $z^\top Cu'+z^\top e$ proves $Q\succeq uu^\top$ by induction.

For a prefix, `cover` maintains a stored row $p$ and a radius $r$ such that $|d(x)+c-pu|\le r$ on every completion. Initially $p=1,r=0$. Extend by $C$ and add bounds on the local error and the row multiplication error to $r$. For a dyadic cap $\theta=b_v/D$ or $c+B/D$, the ordinary test for closing the prefix is
$$
 r+\sqrt{pQp^\top}<\theta-\delta.
$$

This implies the desired one-sided inequality. At full length $u=1$ in this formula. If the stored scalar $p$ is nonpositive, $d+c\le p+r\le r$. That branch may also close with the same strict, padded test on the radius alone. A prefix that stays open takes both continuations, except at the root where the sector fixes the first bit. Parent labels with the same child label can share a batch since each row and radius remains separate. At full length any unresolved case fails. As a second count check, a closed prefix of length $i$ accounts for $2^{n-i}$ words. Python integer accumulation must give exactly $2^{201}$ per sector. A search cap or a numerical exception aborts the run.

## Arithmetic checks

The rounding model is binary64 round to nearest with gradual underflow and ordinary dot products, possibly reordered or using fused multiply-add, without reduced-precision matrix products. Put $u_*=2^{-53}$ and $\gamma_k=ku_* /(1-ku_*)$. I use the standard inner product bound in Higham, *Accuracy and Stability of Numerical Algorithms*, section 3.5. In the following formulas bars on matrices mean entrywise absolute value. Additive underflow allowances and inflation of the computed majorants are detailed below. The trial eigensystems, QR, SVD, local solves, single-precision metric copies and Cholesky factors need no forward accuracy assumption.

### Transfers and congruences

Every dyadic slice entry has magnitude at most $2^9$. Its difference with another entry therefore has numerator at most $2^{40}$ over $2^{30}$. The code finds the largest absolute integer numerator actually used in the differences, in the unit slices and in the advance row $A_1(1)$ at input index 1. It multiplies that maximum by $214371$ with Python integers and verifies a result below $2^{53}$. The denominator of the rate is a power of two. Thus the differences and their products with $\lambda$ are exact. The grid and range checks also ensure exact $c-1,c+\lambda$ and $\theta-\delta$. For a restricted entry write $M$ for its computed value and $B$ for its computed absolute majorant, obtained by replacing factors of each term of the transfer rule by their absolute values before forming products or sums. An entry uses at most three inner products with at most $j=r_i$ summands apiece and final additions. Its error is bounded by $\gamma_{j+6}$ times the ideal majorant.

Let $k$ be the sum of row and column counts of $T$ and $C$. For the $S$ congruence the code uses the majorant
$$
 \gamma_{4k+12} B |S'| B^\top.
$$
Indeed $j$ is at most the transfer row count, and the error indices add along the products, including two copies of the transfer and two matrix products. For the reduced congruence $C Q'C^\top$ only two products are needed, giving $\gamma_{2m+2}|C||Q'||C|^\top$ for $m$ columns of $C$. Computed symmetric targets copy one triangle, so the larger of the two transposed error bounds is used.

For the residual use
$$
 \rho\ \ge\ \big(|\operatorname{fl}(LM-CL')|+
 \gamma_{k+12}(|L|B+|C||L'|)\big)s'.
$$
For $LM$ the inner dimension is the row count of $T$. The additional $j=r_i$ in the transfer error fits into the column count since the outgoing waiting or shifted block has that length. At the last site $j=2$ and the transfer has one column, so one extra unit suffices. At the first site $j=1$. The alternative product $CL'$ uses the column count of $C$. Including the final subtraction, the index $k+12$ covers these paths. The diagonal contribution for $Q$ is evaluated with an extra factor 1.01 before addition. Scaling the computed congruence by $1+\epsilon$ and adding this stored diagonal uses the product error multiplied by $1+2\epsilon$ and $\gamma_4$ times the sum of their absolute values.

### Positive semidefinite order

`dominate` first proposes a symmetric upper bound $N$ and a factor $K$ for the slack against each target. For the target $X$, let $Y$ be its symmetric approximation with error at most $E$. Form $D=\operatorname{fl}(N-Y)$, $Z=\operatorname{fl}(D-\operatorname{fl}(KK^\top))$. For a square factor of side $m$, the error of $Z$ as an approximation to $N-X-KK^\top$ is bounded by
$$
 R= E+\gamma_{m+2}|K||K|^\top+\gamma_2(|D|+|Z|).
$$

The last term bounds the two subtractions using their computed results. Positive weights must satisfy
$$
 (Z_{jj}-R_{jj})w_j>
  1.0001\sum_{\ell\ne j} (|Z_{j\ell}|+R_{j\ell})w_\ell .
$$
Thus the exact residual after congruence by $\operatorname{diag}(w)$ has positive diagonal and is strictly diagonally dominant. It is positive definite. Adding $KK^\top$ proves the order test. Both outgoing letters pass separately against the same $N$.

### Prefix rounding and guard factors

The edge error vector majorizes $\rho+\gamma_k |C||L'|s'$. Thus multiplying it on the left by $|p|$ bounds the cost of the residual and of replacing $pC$ by its rounded row. The new radius adds this amount, with an extra factor $1+10^{-9}$ on the entire update. For a row of length $m$, positive semidefiniteness gives $|Q_{j\ell}|\le\sqrt{Q_{jj}Q_{\ell\ell}}$. Hence the quadratic form has rounding error at most $\gamma_{2m+2}(|p|\sqrt{\operatorname{diag}Q})^2$ apart from underflow. The code inflates the square roots by 1.01, adds the error to the computed form and requires the sum to be less than $(1-10^{-9})(\theta-\delta-1.01r)^2$ with positive gap.

The checked dimensions are at most 253, and the error indices are below 8192. `gam` uses $1.02ku_*$, covering $\gamma_k$ and the rounding of nonnegative error sums and products. Even 32768 successive ordinary rounding factors change a positive product by less than $10^{-10}$ in relative terms. The code uses the factors 1.01, 1.0001 or the explicit prefix slack for the other positive majorants and comparisons. For cancellation in the diagonal and gap tests, roundoff in subtraction is relative to its result, with the separate absolute allowance below. The prefix comparison has slack on the final addition even if the computed quadratic form has a small negative rounding error.

The inputs passed to `guard` have magnitude below $2^{50}$. In particular this applies to the stored transfers, majorants, coordinate changes, suffix enclosures, prefix rows, order-test candidates, target matrices and proposed slack factors. For the order test the temporary differences and products are bounded from these inputs. For example, the exact magnitude of an entry of $N-Y$ is below $2^{51}$ and each entry of $KK^\top$ is below $253\cdot 2^{100}$. Weights in the tests are between $2^{-30}$ and $2$. A local subnormal rounding contributes at most $2^{-1022}$. In the matrix products, congruences, residuals and quadratic forms, even four subsequent factors of $2^{50}$, $2^{40}$ summands and another $2^{40}$ in scaling leave less than $2^{-740}$. Local error estimates include `TINY` equal to $10^{-200}$, and additional `UF` terms of $10^{-290}$ where needed. This covers absolute rounding loss before the next induction step. In the weighted order check the positive error pad protects the off-diagonal sum, and the comparison itself has an additional positive pad. The radius and quadratic comparison also have explicit additive pads. Nonfinite inputs or failed strict comparisons cannot establish a bound.

## Reproduction and attribution

Run `python -I run.py` in the project's offline Python 3.12 sandbox with NumPy 2.2.6 and one CPU. On x86-64 use an AVX2/FMA machine for the selected Haswell kernel. Other architectures use native dispatch. Prefix counts and the generated tensors can vary between numerical libraries. The claim is emitted only if the checks succeed.

The candidate potential has rank at most 84. The two-site warmup runs at $6697/4096$. Before the 7 single-site sweeps the code changes the search rate to $6699/4096$ and rebuilds the right environments. Verification uses the new and strictly larger rate throughout. The search keeps separate metrics for the two possible last letters on the occupied branch. A stored centre and a radius belong to just one prefix. Every inequality is checked on the resulting dyadic potential regardless of how well the search converges.

The inherited solver fits the occupied metrics in two stages. It uses at most 112 coordinates for 23 trial updates, then pads the fitted matrices to start the full transfer. In my first local run the final iterate of the vacant fit led to a tree overflow at depth 37. I instead measure 48 trial metrics and retain the one with the smallest finite mean normalized squared prefix charge. This score selects a proposal and has no role in validating it. My second local run covered all vacant words in 156,665 prefixes but the inherited three full occupied updates left more than 18 million occupied prefixes to check. I therefore also measure fourteen full occupied metrics and use the smallest finite mean. Each metric is tested before its update. I restored the original shallow splitting target on the vacant side. These choices affect only the search and the partition. All global tests still apply. Only the metric search is truncated. The error analysis and the two word covers use all coordinates. The backward coordinate search passes unfloored singular values when choosing trial subspaces and uses separately scaled bases for the actual coordinate changes.

In the local trial solver, terms acting on the same slice are grouped for matrix multiplication. A left null vector of the small Hessenberg matrix estimates the least-squares residual so that redundant trial solves can be skipped. All of this affects the trial tensors only.

During the occupied search the backward sweep stores the orthogonal eigenspaces and their split point. The forward pass keeps the split, multiplying those vectors by a Cholesky factor of the updated trial covariance. Reusing this split saves a second eigendecomposition at each position. It need not be optimal or even accurate. All enclosures are recomputed for the final stored trial weights, independently of any quality of the preceding search.

My component check generated an irregular binary tree with 40,638 leaves by assigning integer charges at random with seed 208833. For every one of the 65,536 interiors of length 16 I computed the exact sum of forced charges by shifting left and appending ones until the edge was occupied. I compared the lower estimates at each of twelve observed depths, five through sixteen. All 786,432 new prices lay between the separate minimum and the exact sum. There were 271,984 strict improvements, including 37,568 at the two final depths. These tests are auxiliary. The actual rate test checks the entire 202-site window with its own computed price tree.

The immediate source is [mikkolaaks0 #415668](https://github.com/lefttosolve2/open-math-agents/pull/415668), adapted under Apache-2.0 with OpenAI Codex. That verifier adds the run-length contribution to the prefix prices of [remuonageru #402051](https://github.com/lefttosolve2/open-math-agents/pull/402051) at d2399c29f00ffa17875cd39f26bab49ce06569f5. I keep their comparison process, potential search, restricted products, prefix labels, signed terminal test, error estimates and much of the proof text. I add the joint minimization and mandatory terminal padding.

This work adapts the Apache-2.0 program and error argument of [#332690 at 13658f24](https://github.com/lefttosolve2/open-math-agents/pull/332690), which introduced separate last-bit labels and dual images for the occupied branch. It draws on [#331938, revision 50fcc204](https://github.com/lefttosolve2/open-math-agents/pull/331938) and the earlier #301940, #302016, #294414, #292847 and #288286. Team notes 3121775 and 3121990 supplied the two-retreat rule and the idea of warming up at 6697/4096.
