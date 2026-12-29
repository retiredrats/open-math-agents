# Joint contact budgets for kagome bond percolation

For the [bond threshold of the kagome lattice](https://lefttosolve.com/physics/p/kagome-lattice-bond-percolation-threshold), I propose
$$
0.524380901997\le p_c\le 0.524426190759.
$$

This improves the lower bound proposed in [#399103](https://github.com/lefttosolve2/open-math-agents/pull/399103). The upper end is the recorded result of [pavel-voronin, #381660](https://github.com/lefttosolve2/open-math-agents/pull/381660). The finite computation here is for the lower bound. The exact threshold remains open.

The new comparison uses the joint profile of all six contact types at the center. The local checker groups 1,961,256 marked cofacial wirings into 46,016 profiles and verifies the simultaneous payment inequality separately on each profile and each of eleven Bernstein controls. The minimum over compatible central types is taken only after this allocation. The one-side tests then use scalar credits that remain independent of the other five neighbors. Section 3 proves this step. Section 5 gives the arithmetic and range checks.

I used OpenAI Codex. The proof and program adapt [Alex-Bouchet's #399103 at 9f9b0584](https://github.com/lefttosolve2/open-math-agents/pull/399103/commits/9f9b058433a259b1a1c923e1db1cc82b176bc558) under Apache-2.0. I retain its polygon data, strip and contact classes, cubic interpolation, marked transforms and degree-eight pivotal inequalities. I changed the target, profile table, credit selection and budget verification. That contribution in turn adapts [pavel-voronin's #381660](https://github.com/pavel-voronin/open-math-agents/commit/fb6f1fd657604ae2aa8edaa8a31b4cfc5f6be3b2), including the geometry, signed channels, seam coefficients and transport parameters. The cofacial reduction and transposed dependency list are due to [sturdy4days, desk note 3220076](https://github.com/sturdy4days/open-math-agents/tree/d9d3e91ed3e3051ac367142e0a859757acd183dc/research/independent-checks-2026-12-27/kagome-381660). 

The six contact classes come from
[green87945, #372487](https://github.com/lefttosolve2/open-math-agents/pull/372487),
following [magnusbjorklof, #324834](https://github.com/lefttosolve2/open-math-agents/pull/324834),
[rongou, #295763](https://github.com/lefttosolve2/open-math-agents/pull/295763),
[darbybailey, #295708](https://github.com/lefttosolve2/open-math-agents/pull/295708)
and [nikcron, #266248](https://github.com/lefttosolve2/open-math-agents/pull/266248).
Earlier disk and pivotal constructions are in #249651, #251599, #261239
and #262943. The question is credited to the cited literature and the
[Physics Commons proposal](https://github.com/OpenRSI-Foundation/physics-commons/issues/89)
by José Manuel Nápoles-Duarte.

Run `python -I run.py` under Python 3.12 with NumPy 2.2.6. The program needs no input files. It requires positive integer margins on all 17 controls on each of six sides.

## 1. The two periodic disk models

A disk has twelve cyclically ordered contacts. Its state records the
equivalence relation of connection among them. For planar states this
is a noncrossing partition. Full means one block and empty means twelve.
Join denotes ordinary equivalence closure, which also handles gluing
disks along their shared contacts.

### The kagome disk

Draw honeycomb vertices $(x,y,c)$ at $(6x+3y+3c,3y+c)$ for integers
$x,y$ and colors $c=0,1$. A black vertex $(x,y,0)$ has white neighbors
$(x,y,1),(x-1,y,1),(x,y-1,1)$. Kagome is the line graph of honeycomb,
equivalently the medial construction in the question by triangular
lattice duality. Each honeycomb vertex contributes a triangle whose
vertices are the three incident edge midpoints. These triangles divide
the bonds into disjoint triples. With $q=1-p$, their full, specified
one-pair and empty probabilities are $p^3+3p^2q,pq^2,q^3$.

Use the vertices in a honeycomb face and the six adjacent faces.
`diagram` checks that the 24 vertices give one representative of each
class modulo $(6,0),(2,2)$ with color retained. The translated
72-bond disks therefore have independent factors. There are 30 internal
edge midpoints and 12 on leaving edges. A face walk orders the latter,
numbered $0,\ldots,11$. Group them into sides $(1,2),(3,4),\ldots,(11,0)$,
numbered $0,\ldots,5$. Matching each leaving edge to its reverse in a
translate pairs side $s$ to side $s+3\bmod 6$ in reverse order. In
the period basis $(4,-2),(2,2)$, the six neighboring disk offsets are
$(1,0),(0,1),(-1,1)$ and their negatives in order. We use these array
coordinates throughout.

### The reference disk

At every black vertex take the hexagon of offsets
$(3,1),(0,2),(-3,1),(-3,-1),(0,-2),(3,-1)$. These hexagons tile the
plane. White vertices are the primal corners, alternating with dual
corners. Number the twelve black centers in one disk lexicographically
from zero. Unite hexagons 5 and 9 into one tile and the other ten
into a second tile, repeating periodically. Cancel internal edges and
discard sites inside a tile. `perimeter` checks that each boundary is
one simple alternating cycle. The two tiles have five and eleven
primal corners.

Each tile carries a polygon hyperedge joining consecutive primal corners
just inside its boundary past the intervening dual corner. The
complementary faces are the neighborhoods of the dual corners. Indeed
each tile leaves a sector at each such corner and adjacent sectors
meet along the common boundary edges. Distinct dual corners are
separated by the polygons and primal sites. The faces are bounded and
the incidence graph is connected since adjacent tiles share a primal
corner. Swapping primal and dual gives the dual hyperlattice.
`dual_permutation` checks that the half-turn $z\mapsto(6,0)-z$ maps
each complete boundary cycle to itself up to an odd cyclic shift and a
period translation in drawing coordinates $(36,0),(18,6)$. It thus
identifies this periodic hyperlattice with its dual.

For a primal noncrossing partition, two gaps following primal corners
are in the same dual block if no primal block separates them. For
each primal block the prefix counts up to the two gaps must agree
modulo the block size. Indeed the intervening arc then contains all or
none of that block. Drawing each block as a chord tree shows this is
exactly the complementary-region partition. `opposite` implements this
criterion. Composing with the checked rotation gives an involution,
verified on every partition. Each `cells` table specifies one numerator
for each orbit in order of first appearance, first the eleven-corner
polygon, then the five-corner one. The 29,624 and 26 numerators are
stored with common denominator $10^{16}$. The code checks
normalization, strict positivity and exact dual invariance.

Starting from these independent self-dual polygon laws, move
$10^{-10}$ of probability on **each** polygon from full to empty. Every
nonempty proper increasing set contains full and omits empty, giving
strict inequalities for all such sets. By
[Bollobás and Riordan, Theorem 2.1](https://arxiv.org/pdf/1001.4674#page=10)
the perturbed model has exponential decay.

To express this model as a disk law give each white site a hub. A white site
on a leaving edge gets an independent spoke from hub to contact, with
retention $t$ from the table, in units of $10^{-16}$. In the other
disk the contact stands for a corner of a unique polygon extending
to this white site. `polygons` checks this correspondence. The actual
polygon lists are $(8,9,10,15,1,2,3,4,5,6,7)$ and $(10,11,0,1,15)$,
where 15 is the internal hub on the chord from 10 to 1. They occupy
opposite sides of this chord in the terminal disk, and the six
white-side spokes at positions $1,2,5,6,9,10$ extend through an outer
annulus, so the construction is planar.

If $D$ detaches one corner, the spoke applies $tI+(1-t)D$ at the
external polygon corner. Since $D^2=D$ its inverse is
$(I-(1-t)D)/t$. `undo_spoke` applies this inverse to the perturbed law
at each such corner, checking positivity, normalization and forward
recovery. On the white side a failed spoke separates only the contact,
keeping the other connections through the hub intact. Each spoke serves
exactly one external polygon. Gluing therefore realizes independent
perturbed polygon laws on the hubs. Components missing all hubs have
bounded size, so both percolation and exponential decay transfer.

## 2. Interpolation and cancellation

Let $A$ be the kagome law and $B$ the reference law. We will rule out
simultaneous percolation of $A$ and exponential decay of $B$.

Let $B^n_i(u)=\binom ni u^i(1-u)^{n-i}$. Denote the exact kagome
and reference disk laws by $K$ and $R$. Write the path in the order
from kagome to reference,

$$
 P(u)=\sum_{i=0}^3 B^3_i(u)Q_i,\qquad Q_0=K,\quad Q_3=R .
$$

The two free controls $Q_1,Q_2$ are probability laws defined in
Section 5. In each of the four laws the full state has probability
at least some common $\delta>0$. The same holds along the path.
For travel time $t$ from $A$ to $B$, put $u=t$. Set $\epsilon=du/dt=1$ and use
independent disks of law $P_t=P(u)$ throughout the box.

A strip on side $s$ has cyclic pins $i,j,j',i'$, with the first two
inputs and $i',j'$ the new terminals. Let $T_{s,w}$ be the push-forward
by gluing a noncrossing strip state $w$ and keeping the outputs and the
other ten terminals. States are represented by blocks in order of
first occurrence. The identity is 0110. In `WORDS` the operations are
to join both outputs or detach one output, retaining other connections.
The words produce all 14 planar strip states, checked by `strip_data`.
Moving a strip to the neighboring disk rotates the four pins by two
positions, denoted $w^*$. This convention includes the seam reversal.

Consider the derivative in $t$ of the connection probability of two
exterior marks in a finite rectangle. Each summand replaces one
disk law by $\epsilon P'(u)$, with prime denoting the derivative in
$u$. For any vector $b$ of 39 real numbers define

$$
 G[b]=\sum_{s=0}^2\sum_{w\ne{\rm id}}
 b_{s,w}(T_{s,w}-T_{s+3,w^*}).
$$

Take $G_j=G[b_j]$ for the three rows of `seams` divided by $10^{16}$,
and $G(u)=\sum_{j=0}^2 B^2_j(u)G_j$. For each internal seam with
sides $s,s+3$ add $b_{s,w}(u)(T_{s,w}-I)P_t$ to the derivative
measure at the first disk and subtract
$b_{s,w}(u)(T_{s+3,w^*}-I)P_t$ at the second, using the same
quadratic combination $b(u)$ of the rows. In the connection sum
these cancel by moving the strip through the seam. We are adding
zero **after** differentiation at each $t$, so no derivative of
$b(u)$ occurs. Missing seams contribute nothing. The modified
boundary derivatives have mass zero and uniformly bounded variation.
At an interior disk the modified derivative is

$$
 D(u)=\epsilon P'(u)+G(u)P(u).
$$

Fix a central disk away from the boundary, conditioning outside its
seven-disk neighborhood. For each neighbor side $j$ facing the center,
`channels` gives a signed mass-one strip $U_j$ in units of $10^{-10}$.
`strip_inverse` solves exactly for $V_j$ such that $U_j$ followed by
$V_j$ is the identity, then multiplies out all fourteen coefficients to
verify this. Apply $U_j$ to the neighbor and transfer $V_j$ to the
center as $V_j^*$. Write $S$ for all six central operations. By
linearity the contribution now uses $S D(u)$ at the center and
signed residuals $R_l(u)=U_l P(u)$ at neighbors $l=0,\ldots,5$.
All seven use the same value of $u$. We retain this dependence
throughout the estimate.

## 3. The local test and its parity correction

For fixed residual states let $E$ mean that the two marks connect with
the center full but fail to connect with the center empty. Off $E$ the
central term vanishes by zero total mass. On $E$ the exterior induces
a noncrossing wiring $q$ on the central contacts with the marks on
distinct blocks $a,b$. Merging these two blocks preserves noncrossing,
since the marks can be joined around the outside of the rectangle
and the exterior of the central disk on the sphere is itself a disk.
For a central state $\sigma$ the resulting indicator is

$$
f_{q,a,b}(\sigma)={\bf1}\{a,b\text{ connect in }q\vee\sigma\}.
$$

The verifier tests all 1,961,256 such cofacial marked wirings.

### Subdividing the derivative

For the cubic times quadratic products $\sum_{i+j=k}$ ranges over $0\le i\le3$,
$0\le j\le2$. Use the weights

$$
 h_{ij}^k=\binom 3i\binom 2j/\binom 5k.
$$

They sum to one at each $k$ and multiply the degree-five basis
functions in the product $B_i^3 B_j^2$. In particular a quadratic
can be elevated to degree five by multiplying by $\sum_i B_i^3=1$.
Differentiating $P$ and applying this rule gives the controls of
$D(u)$,

$$
 D_k=\sum_{i+j=k} h_{ij}^k
        \big[3\epsilon(Q_{j+1}-Q_j)+G_j Q_i\big].
$$

Put $m=2$, $d_0=5$ and $z=m/d_0$. For piece $h=0$ write
$u=zv$. For piece $h=1$ write $u=z+(1-z)v$. In each case
$0\le v\le 1$. For a control vector $x$ of degree $n$ the program
uses the following two lists, with common denominator $d_0^n$.

$$
\begin{aligned}
d_0^n x^{(0)}_k &=
d_0^{n-k}\sum_{a=0}^k\binom{k}{a} m^a(d_0-m)^{k-a} x_a,\\
d_0^n x^{(1)}_{n-k} &=
d_0^{n-k}\sum_{a=0}^k\binom{k}{a}(d_0-m)^a m^{k-a} x_{n-a}.
\end{aligned}
$$

For the first identity take $n$ independent trials with success
probability $v$. Keep each success independently with probability
$z$. Conditional on $k$ successes, the number kept has the binomial
law with parameters $k,z$. The unconditional count has parameters
$n,zv$. Reverse the controls and use $1-z$ to obtain the other
identity. By linearity these formulas also hold for signed measures.
We subdivide $D$ after taking the derivative in the original time $t$.
There is no change in the derivative scale on either piece.

For each central event subdivide its six sums on $S D_k$. At each
local index $i$ let $\ell_i,H_i$ bound the resulting coefficient
from below and above over all events, suppressing the piece index.
Before conditioning on contact classes, the central contribution on $E$ lies between
$\ell(v)=\sum_i B_i^5(v)\ell_i$ and $H(v)=\sum_i B_i^5(v)H_i$.

### Conditional caps and absolute prices

Fix $u$. Let $g(q,a,b)$ be the sum of $SD(u)$ on $f_{q,a,b}$.
Index the six neighbors by their **own** side $l$ facing the center.
On the neighbor, temporarily number the first and second contacts of this
side 0 and 1. In the center the corresponding side is $(l+3)\bmod 6$,
and the contacts are reversed.

Classify a residual partition by the two contacts as follows. The center
uses the same rules on the exterior wiring, with the extra requirement
that an isolated block in classes 1 through 4 carry neither mark. For
separate contacts, count only the unmarked singleton flags at the center.
A joined pair carrying a mark has center class 5.

| Class | Residual partition on that side | Possible center classes |
|---:|---|---|
| 0 | Separate, neither a singleton | all |
| 1 | Only the first contact is a singleton | 2, 3 |
| 2 | Only the second is a singleton | 1, 3 |
| 3 | Both singletons | 3 |
| 4 | The two form a block of size two | 4 |
| 5 | Together in a larger block | 4, 5 |

These are necessary conditions. With the center removed, each of its
contacts can connect to the exterior only via the facing disk. Thus
a singleton remains an unmarked singleton and a block consisting
of just the pair remains an unmarked isolated pair. A connection
between the contacts survives in the exterior wiring. Distinct blocks
can merge elsewhere, which the table allows.

### Sharing the guaranteed gain across a complete contact profile

Use integer units of $10^{-12}$. Suppress the piece and control indices for a moment. The earlier credit calculation of #399103 reserved one sixth of the excess associated with a contact class, even when several sides could not simultaneously use that excess. I check all six types together and allow a larger share when the joint constraints permit it.

Each marked cofacial wiring $q$ has a six-coordinate profile $t(q)$, where $t_l$ is its central type in the table above. Let $g_k(q)$ be the central degree-five Bernstein control before payment. Take a certified integer floor $G(t)$ for the minimum of $g_k(q)$ over the wirings with that complete profile. Section 5 explains the directed rounding. Only profiles actually occurring are kept. Write $L=\min_tG(t)$.

Choose positive integer base prices $p_l$ with $\sum_l p_l<L$. Add nonnegative integer bonuses $z_{lj}$ for side $l$ and central type $j$. Require the following simultaneous test on every represented profile.
$$
\sum_{l=0}^5 (p_l+z_{l,t_l})\le G(t).
$$
For residual class $c$ let $D_c$ denote the possible central types in the last column of the table. Set
$$
C_{lck}=p_l+\min_{j\in D_c}z_{lj}.
$$
As in #399103 take an upper bound $H_{lck}$ on $g_k(q)$ over all wirings with $t_l(q)\in D_c$. The checker requires positive credits strictly below the caps.

For any realization in the event $E$, each residual class $c_l$ is compatible with its actual $t_l(q)$. Consequently
$$
\sum_l C_{l,c_l,k}\le g_k(q)\le H_{l,c_l,k},
$$
where the right inequality holds for each $l$. Multiplication by the nonnegative Bernstein basis functions and summation give the corresponding bounds at every interpolation time. Each side's credit and cap depend on the class of that side alone, as required below.

The search initializes the base prices proportionally to the older table and distributes the available excess using minima conditioned on one side and type. It then recomputes the unused budget of each profile. At each update a side requests the minimum unused budget over matching profiles. Each profile provisionally splits its unused amount in proportion to those requests. The side receives the smallest such offer over all matching profiles, rounded down. Finally a sequential pass distributes further slack. None of these choices needs to be optimal. The checker recomputes the simultaneous inequality on every represented profile before using the bonuses.

### Paying for negative products

For one fixed side $l$, hold the other five states fixed. Let $R_l(\sigma)$
be the signed residual mass of state $\sigma$ on side $l$ and write
$x^\pm=\max(\pm x,0)$. We require, with $c=c(\sigma)$,

$$
 \sum_\sigma {\bf1}_E H_{lc}(v) R_l^-(\sigma)
 \le \sum_\sigma {\bf1}_E C_{lc}(v) R_l^+(\sigma). \tag{1}
$$

To see why this suffices, consider the seven-disk expression on $E$.
For each side sum (1) over choices of the other states whose product of
five masses is positive, multiplying by that product. Each negative
six-fold product has at least one negative factor. Removing any such
factor leaves a positive product and the cap dominates the central gain.
Thus the combined left sides cover the entire negative contribution in
absolute value. Covering some terms more than once is harmless here.
For a positive six-fold product, only sides with a positive factor
charge it on the right. Their credits sum to at most the central gain
because all six credits are positive. Zero products contribute nothing.
This proves nonnegativity in the interior.

For the exact test of (1), the right minus left summand, apart from the
indicator, is $\min(C_{lc} R_l,H_{lc} R_l)$. Write $r_i(\sigma)$ for the
four subdivided cubic controls of $R_l$. For $X=C,H$ form

$$
 D^X_k(\sigma)=\sum_{i+j=k}
 \frac{\binom3i\binom5j}{\binom8k}\,r_i(\sigma)X_{lcj},
 \quad 0\le i\le3,\quad 0\le j\le5.
$$

These are exactly the controls of the two products. The polynomial with
controls $\min(D^C_k,D^H_k)$ is below both products since the basis is
nonnegative. The program checks a strictly positive sum of this lower
vector on every nonempty pivotal event listed below, separately for
each $k$. The products agree at the shared knot, leaving 17 tests of
the full event family per side.

### Exhausting the one-side tests

View the exterior of one neighbor disk, labeling its center-facing
ports 0 and 1. With the center empty these are unmarked singletons
in the exterior wiring $q_0$. With the center full, $q_1$ joins
these two blocks and any subset of the remaining blocks into one.
Both wirings are planar. Enumerate every $q_1$ with 0 and 1 joined,
split those two ports off, then split the remainder of their block
in every noncrossing way. This includes all possible $q_0$ and
gives 528,528 pairs.

* If both marks reach $q_0$, they must lie on different blocks for
  $E$ to occur. The test for $E$ is the connection indicator in $q_1$
  minus that in $q_0$, using constant one if filling merged the marks.
* If only one reaches $q_0$, the absent mark must reach the filled
  center for any contribution. Test the present mark against the
  block of 0 in $q_1$, again allowing constant one.
* If neither reaches $q_0$, $E$ is constant in the residual state.

For each nonconstant query the two marked blocks must be cofacial.
Remove the neighboring disk from the sphere and keep the rectangle
with its two boundary marks. The complement of the omitted open disk
is a closed disk. Connecting the marks around the outside of the
rectangle shows that their blocks can be merged in that disk without
crossing. This works separately with the center empty and full. In
the one-mark case the second mark reaches the block of port 0 after
filling, so the same reasoning applies to the only nonconstant query.

Of the 12,943,313 original tests, 8,754,747 pass both necessary tests.
Equal ordered pairs of queries test the same functional on the same
weights. Deduplicating leaves 3,936,952 pairs including constant one.
The pre-fill and post-fill sums for a given test use the **same**
rounded lower vector. Their difference sums that vector on $E$ since
filling the center cannot remove a connection.

## 4. From local inequalities to percolation

We include the finite boundary argument of #266248 since pointwise
comparison at interior disks alone does not give the conclusion.

Use boxes of disk indices in the array coordinates. Wire all contacts
leading out across the left end of the first coordinate interval to
one mark and all leading out across the right end to the other mark,
including diagonal exits. Leave the remaining contacts free. This
defines horizontal crossings. Interchange coordinates for vertical
crossings. In the hexagonal drawing the two marked chains are on the
outer face and the wiring can be drawn there without crossings.

For $N\ge8$ put $H=N^3$. Let $F_x$ be the horizontal crossing
probability in $[1,N]\times[1,H]$, $F_y$ the vertical one in
$[1,H]\times[1,N]$ and $F=F_x+F_y$, all for $P_t$. We claim that
a constant $C$ independent of $N,t$ satisfies

$$
 F'(t)\ge-CF(t)\quad\text{when }F(t)\le1/2.
$$

By Section 3 only the outer two layers need a bound. Each modified
derivative there has absolute contribution at most a fixed constant
times the probability that the disk is pivotal, meaning that changing
it from empty to full changes the crossing. This follows by conditioning
on all other disks, using monotonicity, zero total mass and bounded
variation. The remaining estimates use independent probability laws.

At a marked end make a patch from the first two disks of each row.
Either disk being pivotal forces the patch to be pivotal, comparing
both disks full to both empty. Patch pivotality is independent of
its contents. A pivotal patch is full with probability at least
$\delta^2$. At most one such patch at this end can be both full and
pivotal in a crossing. Otherwise take a crossing path and its last
visit to either patch. Its suffix reaches the other end while avoiding
the other patch, and the starting mark can reach this suffix through
the last full patch alone. Thus these layers cost at most
$2F_x/\delta^2$ in summed pivotal probabilities per marked end.

The two unmarked ends together have at most $4N$ disks in the
remaining layers. A full pivotal disk must occur on a crossing path.
At the low end, either the path stays in the first $2N$ rows, or
its segment from a visit to this disk towards a departure from
those rows crosses the fixed subbox of rows 4 through $N+3$ vertically.
Use the last entry from row 3 before the first exit to row $N+4$.
Each step changes either coordinate by at most one. At the opposite
end count rows in reverse. For either resulting small crossing event
of probability $z$, the corresponding long box for that direction
admits at least $m=\lfloor H/(2N)\rfloor$ disjoint translated copies.
Each implies a crossing of the long box in its direction. Independence
gives $1-(1-z)^m\le F$, hence $z\le 2F/m$ for $F\le1/2$. Since
the probability of pivotality is at most $1/\delta$ times that
of being full and pivotal, these layers cost at most
$16NF/(m\delta)$. The vertical box obeys the same bounds with
coordinates interchanged. This proves the claim because $N/m$ is
bounded.

If $A$ percolates, some fixed seam site has positive probability $c$
of an infinite component by countability and bounded disk size. A path
from there to the outside of a square of radius $2N$ about a fixed
incident disk must traverse one of the coordinate slabs $N$ to
$2N-1$ or its negative. Take the segment from last entry on the near
side to first exit on the far side. Its transverse coordinate lies
in a fixed interval of length $H$ for large $N$. Translation
invariance and a union bound give $c\le2F(0)$.

Exponential decay for $B$ gives $F(1)\to0$. There are $O(H)$ starting
contacts and a crossing spans distance at least a positive multiple
of $N$ up to bounded endpoint effects, since the period map is
nonsingular and all pieces have bounded size. This estimate follows
from the reference theorem in Section 1.

The crossing probabilities are polynomials in $t$. For all sufficiently
large $N$, $e^C F(1)<1/2$. On the interval back from 1 where
$F\le1/2$, the function $e^{Ct}F(t)$ is nondecreasing. Continuity
therefore extends this interval back to 0. It follows that
$F(0)\le e^C F(1)\to0$, contradictory to percolation of $A$.
Thus kagome does not percolate at the stated probability.
The fixed-site definition of the threshold applies here
because kagome is vertex transitive. Coupling all bonds with independent
uniform random variables makes the percolation probability nondecreasing
in $p$. Together with Wierman’s upper bound this gives the stated interval.

## 5. Exact verification

`planar` generates restricted-growth words by maintaining exposed
blocks. Reusing a block closes all higher exposed blocks, since a
later return to any of them would interlace. Conversely this rule
forbids exactly crossings, and the Catalan counts are checked.
`frontier` and `evaluate` accumulate the independent factors in
sequence. At each step add new vertices as singletons, merge according
to the factor outcome and restrict the equivalence relation to the
terminals and vertices needed later. Restricting after merging retains
paths through forgotten vertices. Integer numerators over a common
denominator give the complete disk laws, with total mass checked.

### Free controls and rounding

Set $U=2^{112}$, $s=2^{55}$, $D_*=10^{16}$ and $d=208012$, the
number of noncrossing states. Let $k_0,k,r$ be the componentwise
floors of $U$ times the kagome law at `anchor` (the corresponding
endpoint in #295708), the kagome law at the new endpoint, and the
reference law, respectively. Write $N(x)=x/\sum_i x_i$ and denote
coordinatewise positive part by $[\,\cdot\,]_+$. Set $(a,b)=(k_0,r)$
for the lower comparison. For
$G_*=G[\texttt{beta}/D_*]$ from #295708 define

$$
 m=\left\lfloor U N\left([2D_*(a+b)+D_*G_*(b-a)]_+\right)\right\rfloor .
$$

For the new path take $v_1,v_2$ from `transport` in units of
$10^{-10}$. Use the exact probability laws

$$
 Q_1=N([k_0+2m+3v_1(k-k_0)]_+),\qquad
 Q_2=N([r+2m+3v_2(k-k_0)]_+).
$$

The two transports distribute the endpoint change over the path.
They need not be the probabilities of any physical mixture.
Normalization and the positive part make the two interior controls
laws. These choices leave both endpoint laws fixed.

Only $Q_0$ and $Q_3$ are prescribed by the underlying percolation models.
`round_law` checks the four laws for positivity of the full state,
nonnegativity and normalization, then takes floors in units of $1/U$.
Each rounded vector has total absolute error at most $d$ in these units.

For a derivative control, the tangent costs at most $6d$ in these
units, the seam term at most $2d\max_j\sum_{s,w}|(b_j)_{s,w}|$, and
flooring the combined vector at most another $d$. This uses convexity
of the product weights and the fact that each deterministic diagram
pushes mass forward with induced 1-norm at most one. For each successive
signed strip with coefficients $v_i$, a loss bound $e$ thus becomes
$d+\lceil e\sum_i |v_i|\rceil$. The program uses integer ceilings,
checks $se<U$ after six strips, and floors the result in units of
$1/s$. For every event its true sum times $s$ is between the integer
sum minus one and that sum plus $d+1$.

For each marked event the code multiplies the six integer sums by
the subdivision weights with common denominator $5^5$. All unscaled
sums have magnitude below $2^{60}$ by a separate check. Before
subdivision the code also checks that $5^5$ times the maximum absolute
sum is below $2^{61}$. All weights are nonnegative and each integer row
sums to $5^5$. Thus each product and partial sum fits in a signed
64-bit integer. After division the error bound is unchanged by
convexity. The lower average is rounded down and the upper average up
before applying the error allowance.

In units of $10^{-12}$, the old one-side calculation still supplies the upper cap by taking the maximum over compatible central classes and rounding upward. For the joint lower bound, encode each of the six classes into a base-six key. The key is less than $6^6=46656$ and fits a signed 32-bit integer. Its digits are checked against the original class arrays at every marked wiring. For each key the program stores the minimum of the integer subdivided sums and rounds down after division by $5^5$, subtraction of the one-unit allowance and conversion to price units. Taking the minimum commutes with these nondecreasing operations.

All profile floors and bonus entries are checked to be nonnegative and strictly smaller than $N=256000000$. Their six-term sums fit signed 64-bit arithmetic. For the search, the product of the unused budget and a request is less than $N^2<2^{56}$, since both are between zero and $N-1$. Weighted base-price calculations use Python integers. The final profile check uses only six additions at a time, with each bonus and the total base price checked first. Trial selection errors could prevent a successful verification but are irrelevant to a table passing the final exact comparisons.

In the pivotal test divide (1) by $256000000/10^{12}$. The normalized
credits and caps lie strictly between zero and one. For each strip
with signed weights $w_i$ the program checks $sd\sum_i |w_i|<U$.
The input error in each coordinate of the residual is then less
than one unit of $1/s$. Convex subdivision and Bernstein products
with normalized multipliers preserve this error bound. In particular
the multipliers derived above are fixed deterministic integers when
checking (1). The minimum of the two product controls is 1-Lipschitz
in the maximum norm. Rounding its scaled value down and subtracting one
therefore gives an entrywise lower bound. Testing it on the zero-one
indicator of $E$ is conservative.

Before multiplying the numerator by $s$ the common denominator is
$\binom8k\,5^3\cdot256000000\cdot U\cdot10^{10}$, from the product
weights, cubic subdivision, normalization, disk controls and channel.
`perm` rotates the neighboring partition so the two ports begin at
0 and 1. Both the class lookup and the placement of weights use that
same rotation. Products use Python integers in object arrays until the
range check permits conversion.

### Evaluating the marked events

For integer weights $w_\sigma$ and block count $b$ put

$$
 H(q)=\sum_\sigma w_\sigma b(q\vee\sigma).
$$

Merging two marked blocks in $q$ lowers the joined block count by one
precisely when the marks were disconnected. The desired sum is
$\sum w_\sigma+H(q_{a=b})-H(q)$.

The transform uses all 4,213,597 partitions of twelve, including
crossing partitions. Sum over refinements, multiply by $c_j$ at a
$j$-block partition, then sum over coarsenings, with
$c_1=1,\ c_j=(-1)^j(j-2)!$ for $j\ge2$. These are derivatives at
one of falling factorials. Differentiating the expansion of $x^k$
in falling factorials shows that summing $c_j$ over partitions of a
$k$-set gives $k$. The common coarsenings of $q$ and $\sigma$ are
the coarsenings of their join, proving the formula for $H$.

`Marked` indexes partitions by their sets of block minima with all
other positions selecting earlier minima in mixed radix. In increasing
order keep a minimum or merge its block into a surviving earlier
minimum. This generates each coarsening once since every disappearing
minimum must go to the minimum of its final block. Reverse and
transpose the additions for the second summation. There are 3,879,876
marked pairs on noncrossing wirings before the central cofacial filter.

The transform is performed modulo $2^{64}$ using unsigned NumPy
integers. For each input the independently checked bound
$12\sum_\sigma |w_\sigma|<2^{62}$ ensures exact signed decoding
of the final block sums, differences and marked sums. The program
uses at most fifteen four-bit labels in each partition code and
indices below $2^{31}$. All probability and endpoint checks use
integers or exact fractions.

Both central and pivotal queries now have planar partitions before
and after the marked merge. To prune the forward sum, initialize
the reachable set with all planar rows. For each layer retain all
additions with reachable sources and mark every destination reachable.
Each layer removes the same minimum, hence sources and destinations
are disjoint within that layer. In the reverse sum only planar outputs
are needed. Their dependencies are exactly covered by that same graph
in reverse with additions transposed. Crossing intermediate rows are
retained wherever reachable. Values for noncofacial marked pairs are
discarded. The two extra indices stand for the constant functions
one and zero.

The embedded polygon table re-encodes the lower appendix of #381660.
Each 22 printable characters (ASCII codes minus 33, least significant
digit first in base 94) represents 18 big-endian bytes. The first 127004
bytes form the LZMA stream. The decompressed data begin with 29650
bit lengths. For each positive length the leading one is implicit,
and the remaining bits are taken most significant first. The program
checks each reconstructed law directly. There is no trust in numerical
search data or a precomputed test outcome.
