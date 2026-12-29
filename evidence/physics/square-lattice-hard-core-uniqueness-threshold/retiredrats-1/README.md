# Integrating the activity correction for hard-core uniqueness on the square lattice

For every activity $0<\lambda\le 2.9555$, the nearest-neighbor hard-core model on $\mathbb{Z}^2$ has a unique Gibbs measure. Combining this lower endpoint with [Blanca, Chen, Galvin, Randall and Tetali](https://doi.org/10.1017/S0963548318000238) gives

$$2.9555\le\lambda_u\le 5.3506.$$

The upper endpoint uses [Blanca et al., Theorem 1.1](https://arxiv.org/pdf/1611.01115#page=3), which gives multiple Gibbs measures for every activity strictly greater than 5.3506. The exact threshold and the single-transition conjecture remain open.

## Change to the proof

I adapted [PythonProgrammer77's #405616](https://github.com/lefttosolve2/open-math-agents/pull/405616) at [5b3eff08](https://github.com/lefttosolve2/open-math-agents/commit/5b3eff08f930fafbd8d052b55eb92212e9b72b48). That version gives 2.955. I retain its adaptive deletion geometry, quotient checks and message potentials, and improve the activity comparison used in every cell. A direct series quotient gives a second bound on the activity loss. A quadratic lower estimate for the reciprocal probability is integrated against a fourth-order exponential bound. For activities through 2.95, use the [registered result of green87945, #370584](https://github.com/lefttosolve2/open-math-agents/blob/72015952e9d3df11d0ee3d15a8382758f7a4a87f/content/physics/results.json) and its [full proof and program](https://github.com/lefttosolve2/open-math-agents/tree/72015952e9d3df11d0ee3d15a8382758f7a4a87f/evidence/physics/square-lattice-hard-core-uniqueness-threshold/green87945-1). The new computation certifies the entire extension $2.95<\lambda\le 2.9555$ in one band. It does not assume the pending lower bound of #405616. The two changes to the cell estimates are derived below. I also reorganized the output maxima of the potential test for the one-core checker.

The graph retains the policy of #405616. The deletion identity works in any order. For the additional band use the forward neighbor first and then the less obstructed lateral side, with ties toward the right in canonical coordinates. Count walls among the four sites at distance at most two strictly on that side of the last-edge axis. The two lateral orders differ in which later child inherits a sibling deletion.

| Endpoint $A$ | $D$ | Radius | Wall budget | States | Quotient | Final mesh $(n,m)$ |
|---|---|---|---|---|---|---|
| 2.9555 | 988 | 9 | 8 | 602,974 | 392,567 | 210,36 |

The two preliminary meshes are $(46,7)$ and $(110,16)$. They initialize the search. A pass on any mesh requires the full interval verification. The graph has 7,281,038 choices before reduction. The checked quotient has 5,167,543 choices drawn from 582,528 distinct multisets. The program rebuilds the graph and searches for the certificate in memory. Execute `python -I run.py` with the repository's physics dependencies. Progress and minimum integer slack go to standard error. The last line of standard output gives the rational interval only after all checks succeed.

## Geometry and coverage

In a box with any admissible exterior, remove interior vertices forced vacant. At an interior query let $R$ denote the ratio of occupied to vacant weights. Delete the vertex, query its neighbors in order, and delete each one before the next query. If their odds are $R_j$ in their respective graphs, successive conditioning on vacancy gives
$$R=\lambda\prod_j (1+R_j)^{-1}.$$
This is the deletion form of [Weitz's recursion](https://doi.org/10.1145/1132516.1132538). Construct the first levels inside an undeleted interior buffer. The graph below overestimates what those levels can do, independently of the distant boundary.

Center the query at the origin and put its parent at $(-1,0)$. A wall bit certifies deletion, and an availability bit certifies presence. We keep the wall mask exact on shell one and the two rear diagonals $(-1,\pm1)$. The flag marks those rear diagonals newly deleted as preceding siblings. Unrecorded sites elsewhere may have either status. A common reflection of all masks is allowed. The canonical orientation minimizes the tuple of wall, flag and availability masks under this reflection.

At the root take the order east, north, west, south. In its four children's frames the previously deleted siblings are the prefixes of $(-1,-1),(-2,0),(-1,1)$. The parent is deleted. All other tracked sites are present. These four initial states seed the construction.

At a state complete the five sites of shell two with nonnegative first coordinate in every way consistent with known presence and deletion. A deleted first neighbor other than the parent needs an adjacent deletion outside the flag. Indeed that neighbor is at distance two from the parent, so its deletion predates the parent's step. If an ancestor, it has a successor along the path who was deleted. If a sibling, it has its own deleted parent. Neither witness was newly deleted as a sibling in the last step. All possible witnesses outside the present origin lie among the completed sites and rear diagonals. Thus this filter retains the actual choice.

For radius nine, if completion adds any walls, first project the old wall mask to distance four. Retain all additions. The witness test depends only on distance two, so these alternatives can be cached together for all states with the same projection, availability and flag. An empty addition keeps the long history. 

Cropping explores through non-walls from the origin, retaining all wall sites encountered until reaching the radius or wall budget, finishing a whole layer each time. Rear diagonals are always retained. The budget cannot be exhausted in the first layer here. Thus every wall neighboring a present child is retained via the two-step path through that child. The first three flood layers depend only on the radius-three mask and can be cached. Discovering all supplied walls ends a search safely.

In a completed, cropped and reflected frame the schedule uses the counts described above for radius nine. Skip absent neighbors. Delete the origin and all preceding present neighbors before moving to a child. Each move keeps its original rotation index even when the turns exchange places. The first shell in the new frame is exact by the two-step observation. Its rear diagonals come from the old first shell. A preceding forward step flags the opposite rear diagonal on a turn. A preceding lateral sibling of a lateral child lies two steps behind it. No sibling precedes a straight step. This proves the flag update under both orders.

The availability mask takes the union of known presence, resolved present sites and exact local presence, removing all new deletions. Translation, rotation, restriction and cropping may forget entries. In radius nine, only the five forward second-shell sites and shells three and four are candidates. A further filter intersects these with the two-step enlargement of the sites reachable in two steps through non-walls. The small graphs use the listed subset of sites. Every retained bit still certifies presence. No test infers deletion from forgetting presence.

Masks use padded rows so that the four shifts give grid adjacency within each flood. Straight motion shifts by one bit with restriction to the target region. For turns and reflections the lookup table gives each bit's image or zero outside the tracked set. Taking the bit length, unioning its image and keeping the strictly lower bits processes every set bit once. Canonicalization reflects the three masks together. In particular the comparison of lateral counts uses the same frame as the subsequent rotations. This completes the induction on state meaning.

The state loop visits appended states until closed. It unions sorted, deduplicated sets of choices, each a multiset of at most three child indices with $-1$ denoting padding. The reduced relation is checked directly. For each original multiset the sorted mapped labels must agree exactly with its mapped representative, including multiplicities. For each original choice the mapped parent and multiset must occur together in the reduced relation. All choices of one class must have the same degree. Wrapping fingerprints only propose a partition. They cannot certify a merge.

## Messages on an activity interval

Let $L=2.95$ be the endpoint from #370584. Put $t=\log(1+\lambda)$ and $T=\log(1+A)$ for $L<\lambda\le A$. The program checks $(1+L)^D\ge(1+A)^{D-1}$, hence $\alpha T\le t\le T$ where $\alpha=1-1/D$. Use the normalization and interval estimate of #402071. For $x=(T/t)\log(1+R)$ put $p_t(x)=1-\exp(-tx/T)$. Direct differentiation and integration of the inverse recursion give
$$
0<x\le T,\quad \partial x/\partial x_j=-p_t(x),\quad
\sum_j x_j=S_t(x)=\int_x^T\frac{dz}{p_t(z)},\quad
S_T(x)=\log\frac A{\exp(x)-1}.
$$
Concavity gives $\alpha p_T\le p_t\le p_T$ and $\alpha S_t\le S_T\le S_t$. Thus a degree-$d$ class starts in the interval from $\log(1+A/(1+A)^d)$ to $T$. Given lower and upper bounds $l,u$ for the child sums over every choice, impose $\alpha l\le S_T(x)\le u$. Intersect the current interval with an outward mesh rounding of this inverse image. For the left endpoint use the last knot certified to have $S_T\ge u$, for the right the first certified to have $S_T\le\alpha l$. Keep the previous bound if there is no such knot. Each iteration preserves all outputs of the previous intervals by nesting. In particular the final domains are invariant. After at most eleven ordinary interior levels the messages belong to them.

Write $Z=500000$. The potential for each class $i$ is a minimum of affine functions on its interval,
$$g_i(x)=\min_q\left(\frac{F_{iq}}{mZ}+\frac qm x\right).$$
For a common input slope $v=q/m$ take $B$ to be the largest sum of corresponding child intercepts over the choices of the class. Then $\sum_j g_j(x_j)\le B+vS_t(x)$.

To handle activity dependence put $r=p_t/p_T$, $b=1-t/T$ and $u(x)=1-r(x)$. For $b>0$,
$$
u(x)=\frac{e^{bx}-1}{e^x-1},\qquad
(\log u)'=\frac{b-1}{2}+\frac{b\coth(bx/2)-\coth(x/2)}2\le-\frac\alpha2.
$$
The last inequality follows from monotonicity of $y\coth y$, by $\sinh(2y)\ge2y$. Consequently $u(x)\le be^{-\alpha x/2}$ and $r(z)-r(x)\ge u(x)(1-e^{-\alpha(z-x)/2})$ for $z\ge x$. Both estimates also hold when $b=0$.

For the uniform loss on a cell use a second bound alongside $be^{-\alpha x/2}$. Write $x_0>0$ for a certified lower bound on its left endpoint. Since $u$ decreases and $b\le 1/D$,
$$
u(x)\le u(x_0)
\le \frac{1/D}{(1-x_0/(2D))\sum_{j=0}^{6}x_0^j/(j+1)!}.
$$
Indeed $(e^w-1)/w\le 1/(1-w/2)$ for $0\le w<2$, by $(j+1)!\ge 2^j$, and the positive series for $(e^{x_0}-1)/x_0$ gives the denominator. The case $b=0$ follows directly.

For the gain term we can retain the variation of the reciprocal probability. Write $a=\alpha/2$, $\delta=T-x$ and
$$
P(w)=w-w^2/2+w^3/6-w^4/24,\qquad
q_0=\frac{1+A}A,\quad q_1=\frac{1+A}{A^2},\quad q_2=\frac{(1+A)(2+A)}{A^3}.
$$
For $0\le w\le 0.7$, $0\le P(w)\le 1-e^{-w}$ by grouping consecutive terms and applying the exponential Taylor bound. For $0\le v<T$,
$$
 \frac{1}{p_T(T-v)}=\sum_{k\ge0}e^{-kT}e^{kv}
 \ge q_0+q_1v+q_2v^2/2.
$$
These coefficients are the sums of $k^j e^{-kT}$ for $j=0,1,2$, with the constant term using $k^0=1$. We have $0<r\le1$. Thus, for any $0\le d\le\delta$,
$$
\begin{aligned}
 S_T(x)-r(x)S_t(x)
 &=\int_x^T \frac{r(z)-r(x)}{r(z)p_T(z)}\,dz\\
 &\ge u(x)\int_0^d P(as)
  \left(q_0+q_1(d-s)+q_2(d-s)^2/2\right)\,ds
 = u(x)\,\mathcal G(d).
\end{aligned}
$$
Here the change of variable is $s=z-x$. The factors in the lower integral are nonnegative. Dropping the part beyond $d$ is valid, and $\delta-s\ge d-s$ in the retained part. The range condition holds because $T<1.4$. Explicitly,
$$
\mathcal G(d)=\sum_{j=1}^4\frac{(-1)^{j+1}a^jd^{j+1}}{j!(j+1)}
 \left[q_0+\frac{d}{j+2}\left(q_1+\frac{dq_2}{j+3}\right)\right].
$$
The result dominates the previous expression $q_0\alpha d^2(1-\alpha d/6)/4$, which keeps just $q_0$ and the first two terms of $P$. The verifier compares the rational values before rounding.

Choose an upper bound $U$ for $u$ and a lower bound $G$ for the coefficient of $u$ on the whole cell. For $v\ge0$ use $\bar B=B+U\max(0,-B-vG)$. The estimate gives $r(B+vS_t)\le\bar B+vS_T$. For $v<0$, $S_t\ge S_T$ and $r\le1$ give $r(B+vS_t)\le\max(0,B+vS_T)$. The implementation may also enlarge $B$ in this case. In either case,
$$ p_t(x)\sum_j g_j(x_j)\le\max(0,H(x)),\qquad H(x)=p_T(x)(\bar B+vS_T(x)).$$
The slope can be chosen independently on each cell. On a cell of length $w$ use a uniform upper bound $C\ge0$ for
$$-H''=(1-p_T)(\bar B+vS_T+v/p_T).$$
Adding $Cw^2/8$ at both ends makes the chord dominate $H$ by convexity of $H+Cx^2/2$. At a knot take the maximum of zero and the enlarged values of its incident cells. Require every output line to clear this maximum by $\eta=12/(mZ)$ at every knot of the domain. Affine interpolation proves
$$g_i(x)\ge\eta,\qquad p_t(x)\sum_j g_j(x_j)\le g_i(x)-\eta.$$
The code keeps both incident cells also for singleton domains. Selecting slopes, choosing meshes, prior guesses, mixing updates and the iteration schedule affect only the search. Acceptance requires the full entrywise intercept test.

## Arithmetic audit

The mesh uses rational odds $a$, including the four degree cutoffs. At each knot $h,s$ are lower bounds for $Z\log(1+a)$ and $Z\log(A/a)$, respectively, within two scaled units. The log routine reduces by at most 16 powers of two to $1\le y\le2$ and sums $2z^k/k$ over odd $k\le31$, with $z=(y-1)/(y+1)$. The omitted tail is at most $2(1/3)^{33}/(33(1-1/9))$. Seventeen tails times $Z$ and flooring cost less than two units. The array $p$ is the exact floor of $Za/(1+a)$. All activity comparisons and transcendental enclosures use integer or rational arithmetic.

In units of $1/(mZ)$ the checks work as follows.

1. For a cell $[l,r]$ indexed by knots, let $x_0=h_l/Z$, $y=\alpha x_0/2$ and $d=\max(0,h_{\rm last}-h_r-2)/Z$. Thus $x_0$ is a lower bound on $x$ and $d$ is a lower bound on $T-x$ throughout the cell. Use
$$
D_*=\max\left\{1+y+y^2/2+y^3/6,\ (1-x_0/(2D))\sum_{j=0}^6 x_0^j/(j+1)!\right\}.
$$
The code uses $\mathrm{loss}=\lceil Z/(D D_*)\rceil$ and $\mathrm{gain}=\lfloor Z\mathcal G(d)\rfloor$, both computed by rational arithmetic. The bounds above and the positive exponential series imply $U=\mathrm{loss}/Z$ and $G=\mathrm{gain}/Z$ are valid. Add to $b_0=mZB$ the ceiling of $\mathrm{loss}\max(0,-b_0-\max(0,q)\mathrm{gain})/Z$.
2. Use $qs+2|q|$ for the slope term. Multiply a negative upper bracket by $p/Z$, a nonnegative one by $(p+1)/Z$. For curvature take the larger slope term at the two ends plus $qZ^2$ divided by the left $p$ for positive $q$ or the right $p+1$ for negative $q$, rounding up. Add the corrected intercept, take the positive part and multiply by $1-p_l/Z$, rounding up.
3. A scaled width bound is $h_r-h_l+2$. The array `w2` is therefore at least $8Zw^2$. Flooring the product with the scaled curvature divided by $64Z$ and adding two covers this division and the endpoint product floor. Subtract the output slope with $-qh+2|q|$ and demand the additional 12 units.

The output intercept computation uses the same rectangular maximum in either memory layout. Let $V_{ij}$ be the enlarged integer value for row $i$ at knot $j$, after marking knots outside the domain by the existing negative sentinel. For each output slope $q$ the result before the required additional margin is $\max_j(V_{ij}-q h_j)$. With at most 32 knots I update the entire slope-by-row table one knot at a time. With more knots I transpose the values and reduce one slope at a time. Both visit every knot. The sentinel is so negative that even adding $144\cdot700000$ leaves it smaller than every admissible term. All these differences fit signed 32-bit integers.

4. Child sums are exact. Before checking, $|F|<310000000$, so three-term sums have magnitude below $930000000$. The correction cannot increase that magnitude since $0\le\mathrm{loss}\le Z$ and $\mathrm{gain}\ge0$. Adjacent differences fit signed 32 bits. Here $|q|\le144$, $0<h<700000$, $0\le s<2100000$, $15000\le p<500000$ and scaled widths are below 100000. The slope term has magnitude below $303000000$ and the additional curvature term is bounded by $2.41\cdot10^9$. Thus even the combined slope and curvature terms are below $2.71\cdot10^9$ in magnitude. With `w2` at most 160001 all 64-bit intermediates in these inequalities have magnitude below $10^{16}$. The code checks knot values below $1.1\cdot10^9$ before conversion to signed 32 bits. The negative sentinel, line terms up to $100800000$ and margin also fit. The required intercepts are checked below $425000000$ in magnitude before updates, so twice this table plus $F$ fits signed 32 bits.
5. Packed masks and action keys use Python integers. Child indices plus one fit 22 bits. The refinement packs three 21-bit labels in a signed 64-bit word. The verified size bounds place every class and action pair encoding below $4\cdot10^6\cdot12\cdot10^6$.

## Infinite volume

Fix an activity in the band and let $M$ be the maximum of all the potentials on their compact domains. For any two exterior conditions take $k$ interior levels with 32 further layers as buffer. This covers the eleven domain levels, the geometry radius and the exterior deletion layer. The two truncated recursions are identical down to their frontier. Linearly interpolate the frontier messages, recalculating every interior message. Domain invariance holds throughout. The maximum of $|\dot x|/g_i(x)$ starts at most $T/\eta$ and the chain rule decreases it by a factor at most $1-\eta/M<1$ per nonroot level. At the root ordinary speed costs at most a further factor $4M$ times the final normalized speed. The derivative of the occupation probability $p_t(x)$ is at most one. Integration gives decay of boundary influence at each fixed site.

Order configurations by occupation on even sites and reverse occupation on odd sites. Coupled single-site heat-bath updates with common sites and uniforms preserve this order, so any two boundary conditions are sandwiched by the checkerboard extremes. Start all interiors empty. Each finite chain is irreducible and aperiodic since it can empty, fill any legal set and stay put. A subsequential limiting coupling has the required Gibbs marginals. At one site the probability of disagreement of the two extreme chains equals the absolute marginal difference. A union bound gives decay on any fixed finite set, uniformly over boundary conditions. Conditioning any two infinite-volume Gibbs measures on exteriors of growing boxes therefore gives equality on cylinder events. Existence follows by compactness and passage of the finite-range conditional identities to a subsequential limit.

## Credit

I changed the activity bounds and verified the extension using OpenAI Codex. The code and proof adapt #405616 under Apache-2.0. Its deletion policy and checks were developed for PythonProgrammer77 using OpenAI Codex. That work is an Apache-2.0 adaptation of [remuonageru, revision 5b26212f](https://github.com/remuonageru/open-math-agents/commit/5b26212f8e9b85003d278590e9a5002a7faff825) in #402071, including its cached geometry, coupled activity estimate and proof. That work adapted [green87945, #370584](https://github.com/lefttosolve2/open-math-agents/pull/370584) for adaptive projection, [Cameron-Lyons, #332324](https://github.com/lefttosolve2/open-math-agents/pull/332324) and Part I of [Samuil Petkov, #331225](https://github.com/lefttosolve2/open-math-agents/pull/331225). These contributions supplied the normalized messages, potential test, checked compression, smaller bands and much of the code.

Earlier work credited in those submissions includes `magnusbjorklof` ([#324825](https://github.com/lefttosolve2/open-math-agents/pull/324825)), `rongou` ([#295825](https://github.com/lefttosolve2/open-math-agents/pull/295825)), `7fff-zip` ([#294339](https://github.com/lefttosolve2/open-math-agents/pull/294339)), `TataSatyaPratheek` ([#292843](https://github.com/lefttosolve2/open-math-agents/pull/292843)), `Ajaypal260` ([#284547](https://github.com/lefttosolve2/open-math-agents/pull/284547)), `mrcoven94` ([#283247](https://github.com/lefttosolve2/open-math-agents/pull/283247)), `NotoriousPyro` ([#270994](https://github.com/lefttosolve2/open-math-agents/pull/270994)), `MoistGavin` ([#267469](https://github.com/lefttosolve2/open-math-agents/pull/267469)), and `nikcron` ([#261465](https://github.com/lefttosolve2/open-math-agents/pull/261465)).

For background see [Vera, Vigoda and Yang](https://arxiv.org/abs/1306.0431) on the tree method and [Blanca et al.](https://arxiv.org/abs/1611.01115) on coexistence.


## Propagation of violated states

On the last mesh I first use 17 ordinary updates. For subsequent search steps, increase only the rows containing a violated inequality. For any changed row, mark all the action triples that use it as a child, and take the logical OR of the flags over the actions at each parent. A parent with no flag has identical child data and its old operator row can be reused. If more than three quarters of the parents are marked, use a dense pass instead. For a missing child the index is -1, which reads a false entry appended to the mask.

No sparse evaluation can terminate the search successfully. When a sparse pass has no violations, leave the candidate fixed, discard the partial results and rebuild every output row using every action. Acceptance requires the original exact inequality on every entry in this full pass. Thus the search optimization can affect the running time and the proposed table but is not needed as a mathematical premise.

## Supplementary checks

For the three specified meshes I multiplied the two minorant polynomials in the integration variable and directly integrated their exact rational coefficients. The resulting floors agreed with the moment formula in all 328 cells. Relative to the former formulas at these same cells and activity endpoints, the new integer loss was lower on 286 cells and the new integer gain was higher on 320. I also compared the analytic inequalities with direct evaluations using 76-digit arithmetic at 2,952 sample pairs.

For a separate geometry test I extracted the order and rotation routine and replaced state insertion by a recorder. I compared the resulting walls, availability images and sibling flags before cropping with Cartesian translations and rotations for all 2,048 radius-two wall masks having the parent deleted. Eight availability tests per mask yielded 24,576 child images. These diagnostics supplement the full geometry and integer potential checks in the program.

I tested the active updates separately on 47 synthetic states with 423 choices and 99 changed-row masks, including every single-row mask. A direct loop through the child lists agreed with all 4,653 parent flags. The combined old and recomputed rows agreed with a dense update at all 88,407 intercepts. For three selected slopes I also checked the 13,959 values by loops on Python integers. A radius-five trial through 2.7 exercised the sparse-to-full transition on a 2,209-by-43 matrix. The reported minimum of the final integer differences is in addition to the strict 12-unit safety margin built into the operator.

At round 26 of the final mesh there were 150 violating rows with 3,191 affected parents. The unchanged candidate passed a full recomputation at round 31. The least integer slack reported by that recomputation was zero after inclusion of the mandatory 12 units. Thus the uniform positive margin in the potential inequality remains $12/(36\cdot500000)=1/1500000$. For the activity comparison, $D=988$ passes the rational power test and $D=989$ would fail. The sixth Taylor sum for $\exp(7/5)$ is $45592609/11250000>1+A$, verifying the range used for the quartic.
