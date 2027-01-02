# Fixed polyiamonds via a two-neighbour cycle estimate

For triangular cells connected across edges, identified only by translations, I propose the one-sided bound
$$
\frac{57}{20}\le \lambda_T\le \frac{3094177487557}{10^{12}}=3.094177487557.
$$
The lower endpoint is the weakening of [Bui, EJC 30 (2023), P4.38](https://arxiv.org/abs/2304.10077) permitted by the [problem](https://lefttosolve.com/physics/p/growth-constant-polyiamonds-honeycomb-site-animals). Other lower-bound proposals are not needed. The upper endpoint decreases the 3.0941775 of [Francisco Perez, #430834](https://github.com/lefttosolve2/open-math-agents/pull/430834) by 0.000000012443. The value remains open.

I adapt the Apache-2.0 code and argument of [#430834 at 18993c66](https://github.com/lefttosolve2/open-math-agents/commit/18993c6642cb84ae73b9088fcc37e83e26c74ca6) with OpenAI Codex. The changes are the restrictions at the two marked neighbours, the simple-block suffix comparison, one Picard step for the deletion ratios, the two discounted charges, and the final row-by-row scaling test. I keep the exact short-cycle enumeration, memory-five transition rule, seven-port tile recurrence, unscaled site table and compact witness. The lift and arrow argument are from [Cameron-Lyons, #330187](https://github.com/lefttosolve2/open-math-agents/pull/330187) and its predecessors. The precise corner states and compatibility tests are from [#430577](https://github.com/lefttosolve2/open-math-agents/pull/430577).

## 1. Arrow prescriptions on the coarse triangular lattice

Give each vertex of a finite set $S$ a uniform independent arrow to one of its six neighbours, including those outside. Write $Z(S)$ for the probability of no directed cycle of length at least three in $S$. Opposite pairs are allowed. Positivity follows by pointing all arrows east. For $v\in S$ put
$$
r(S,v)=Z(S\setminus\{v\})/(6Z(S)).
$$
The forbidden cycles through $v$ are mutually exclusive, and specifying one excludes any other cycle intersecting it. Subtract their probabilities from the probability of no forbidden cycle outside $v$. Dividing by $Z(S\setminus\{v\})$ and telescoping the ratios gives
$$
1/r(S,v)=6-\sum_{C\ni v}\prod_{i=1}^{|C|-1}r(S\setminus\{v_0,\ldots,v_{i-1}\},v_i),
$$
where $v=v_0,v_1,\ldots,v_{|C|-1},v$ is an oriented simple cycle of length at least three.

### Short cycles and the inductive comparison

A mask $M$ specifies any subset of neighbours already absent, with bits in the order $(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)$. Use the 13 rotation representatives through popcount five in the code. Two mirror representatives have equal values. Degree zero and one use the same upper bound because no cycle is possible. The induction hypothesis on smaller sets uses the 13 old rational numbers in "x_int" divided by $10^8$. They are verified within this computation.

For lengths 3 through 15 the code enumerates simple cycles with first neighbour east, imposing the masks after rotation. A path whose axial distance exceeds the remaining number of steps cannot close. For each later vertex use the absent mask consisting of earlier adjacent cycle vertices and the prescribed missing neighbours of $v$ adjacent to this vertex. A cycle hitting a missing neighbour is discarded, so the masks added this way do not count any vertex twice. The product may first be summed over all paths with a common list of modifications. The factors to be replaced divide every summand as a product, hence divide the sum. This yields the short upper sum $S_M$ in integer units of $10^{-112}$. The inherited digest checks the census for regression. The enumeration itself supplies the bound.

### Middle lengths with two marked neighbours

Put $a=17827990/10^8$ and $b=17492525/10^8$. These bound the old table when at least one, respectively two, neighbours are absent. Every product for a cycle of length $n$ is bounded by $a^{n-2}b$, since each vertex lacks its predecessor and the last also lacks the origin.

For $16\le n\le36$ fix the first neighbour $E=(1,0)$ and count walks by endpoint and the last five directions. Do not return to any vertex of the preceding six edges. Read closures at $O=(0,0)$ and remove them before the next step. **Also remove every later arrival at $E$**, even after it has left the short memory. These restrictions retain all simple cycles under consideration. For a closure with final step in direction $d$, the penultimate neighbour of $O$ has direction $j=d+3$ modulo six. It differs from the first. Write $L_{n,j}$ for this count. The upper sum is
$$
M_M=\sum_{n=16}^{36}a^{n-2}b\sum_{j=1}^5 L_{n,j}\,
 \#\{i\in\mathbb Z/6:i,i+j\notin M\}.
$$
In the last set, a bit set in $M$ denotes a forbidden direction. Both neighbours must be available. We relax all other visits to the masked sites in this part. The dynamic program uses low and high unsigned 64-bit limbs with a carry precisely at low-limb wrap. All entries and their sums are at most $6\cdot5^{35}<2^{128}$. The square of indices extends beyond every reachable coordinate.

### Longer suffixes

The maximum multiplicity at any endpoint after 36 steps with the first direction fixed is $E_{36}=63261070939482194860$. For $n=36+k$ with $k\ge1$, specify an ordered pair of distinct available first and last neighbours. Read the last $k$ steps **backwards** from the origin. The first reversed step is fixed. Each such suffix fixes the endpoint of the prefix, giving at most $E_{36}$ prefixes by rotation.

Let $c_j$ count simple $j$-step walks with first step fixed. The independent vertex-set recursion "block" finds
$$
(c_1,\ldots,c_8)=(1,5,23,103,455,1991,8647,37355).
$$
Write $k=j+7s$ with $1\le j\le7$. After the first $j$ steps, take each block of seven extra steps together with the edge immediately preceding it. Those eight edges form a simple walk with fixed first step, so there are at most $c_8$ choices irrespective of the earlier blocks. Dropping other avoidance conditions only increases this count. The remaining sum is therefore bounded by
$$
T_M=(6-|M|)(5-|M|)E_{36}a^{34}b
     \frac{\sum_{j=1}^7 c_j a^j}{1-c_8a^7}.
$$
The denominator is checked positive. The ordered-pair factor accounts for rotations already.

For each mask the program rounds $1/(6-S_M-M_M-T_M)$ upward on a $10^{-11}$ grid, checking positivity first. Degree zero or one uses $1/6$ rounded upward. The resulting entries are
~~~
18651799926 17826783765 17489487509 17183447926 17121513768
17173915674 16890107585 16890107585 16676314022 16885255676
16669875475 16667455857 16666666667
~~~
in units of $10^{-11}$. They are at most the old entries, which closes the induction on the size of $S$ and proves the refined entries as well.

### Joint bound

Let $y$ be the first refined entry and $x$ the maximum of the others. For $t=18234626515/10^{11}$ the program checks $x\le y$, $x\le t$, $xy\le t^2$, $17y\le18t$. For a set $P$ of prescribed arrows the conditional probability is at most $6^{-|P|} Z(S\setminus P)/Z(S)$ by enforcing the cycle restriction only off $P$. Telescope by deleting each connected component of $P$ with connected prefixes. A component of size $j\ge2$ costs at most $yx^{j-1}\le t^j$. An isolated vertex with a missing neighbour costs at most $x$.

For each remaining isolated vertex $v$ its arrow $v\to u$ has two potential triangle closings $u\to w\to v$. Both choices of $w$ and $u$ lie outside $P$. Reimpose the cycle conditions on these isolated vertices one at a time. Before adding $v$, overwriting the arrows at $u,w$ as indicated preserves earlier restrictions because the new path exits the current set. The map has at most 36 preimages for each choice, and its two images are disjoint. Thus at least $2/36$ of the allowed assignments now fail, reducing the cost to at most $17y/18\le t$. All other restrictions only decrease the probability. This proves the joint bound $t^{|P|}$.

## 2. The lift and its weights

Use a periodic tiling by equilateral triangles of side seven. Each tile has 28 U-cells and 21 D-cells indexed by triples of nonnegative integers summing to six or five. A U-cell sees the D-cells obtained by decreasing a positive coordinate, and across a zero coordinate it has a crossing bond. Factors for sites, bonds, pairs of incident bonds (wedges), stars, and completely occupied hexagons are one except as specified in the tables. Divide the tabulated local integer weights by $D=10^{13}$. The wedge and star roles at U are listed in "motifs". At a D of type $(0,0,5)$ use $R/D$ for each wedge involving the corner bond. There are six such wedges per tile. Put $\tau=\mathrm{TAU}/D$ on the three interior hexagons indexed by permutations of $(1,1,2)$ and $G=\tau^{-6}$ on the hexagons about the large tile vertices. Each interior index $p$ identifies the three D-cells $p+e_i$ and three U-cells $p+e_i+e_j$ with $i<j$. There is half a large vertex per tile, giving product $G\tau^6=1$ per two tiles.

Average a fixed animal over the point symmetries and translations in a period. These act transitively on each kind of motif. The products checked by "verify_averages" are precisely the geometric-mean conditions. For bonds, multiply each internal multiplicity by four and each listed crossing multiplicity by three because two sides are listed and each of the three sides is shared by two tiles. This gives 294 entries per tile at four times the actual multiplicities. The nonneutral D-wedges supplement the 84 U-wedges. The 28 U-star factors have product at least one and the D-stars are neutral. If the site product is at least $U^{-49}$, AM–GM now gives average animal weight at least $U^{-n}$. Below we apply this to the **scaled** sites.

Fix a root cell per translation class. Contract the occupied components internal to each tile, retain all crossing bonds, and take a spanning tree of the component multigraph. Lift that tree from the root to the universal covering tree of the tile adjacency graph. Each tile copy has all seven contacts to each neighbouring copy. Projection recovers the animal, since every cell is placed exactly once. Retain all bonds in this lift, even when absent in the chosen spanning tree. The internal weights do not change. A deleted noncorner crossing has factor at most one and no nonneutral incident external motif. For a corner crossing with factor $q$ the incident wedge and star rewards give the checked inequality
$$
q \max(1,a,b,abc)^2\le1,
$$
where $a,b,c$ are now the three entries returned by "corner_rewards" after division by $D$. These local names are independent of the cycle variables in Section 1. Write $M=\max(a,abc)$. At a full coarse vertex at least one of the six crossing bonds is missing since the six successive tile positions lift to a line. If two or more are missing, remove two first. When disjoint they cost at most $q^2M^4$. When adjacent their two nonshared endpoints cost at most $M$ each, and the shared endpoint costs $a$ or $ab^2c$. Hence the checked bound $Gq^2M^2\max(M^2,a,ab^2c)\le1$ suffices. Use the single-bond comparison for further deletions. Distinct coarse vertices have disjoint sets of corner cells.

Exactly one deletion leaves a run of six consecutive corner cells. Conversely the projection cannot repeat a cell, so every such run accounts for exactly this case at a distinct coarse vertex. Its lost factors cost at most $GqM^2$, or $GqaM$ when a specified endpoint lacks its inner D-cell. There are at most three runs whose closest tile to the root is the root. Their costs are bounded by a fixed constant.

Use the arrow law above on the full vertices and put each chosen side after the other five at that vertex. A shortest cycle of precedence constraints would use distinct vertices because each vertex has a unique chosen side. It cannot have length two on the simple triangular lattice. A longer one would give a forbidden arrow cycle. Thus a total order exists. Process the crossings in side order by Kruskal's algorithm, breaking ties deterministically. For any six-cell run the missing bond was rejected. Its endpoints were already joined by earlier bonds whose lifted path must traverse the five-edge geodesic between the endpoint tiles. The other five sides therefore precede the missing side, forcing the arrow there. A particular lift with $j$ nonroot charges consequently has probability at most $t^j$.

Multiply the comparison for each lift by its probability and sum. It suffices to charge $tGqM^2$ or $tGqaM$ per nonroot run, up to the fixed root constant. Over $10^{10}$ the corresponding upward-rounded integer numerators are 1129290256 and 939510749. The former $t=0.1823621$ does not justify either new numerator, as checked in the code.

## 3. Inherited improved port transfer and inherited compact witness

As in #430577, the seven-port noncrossing partition records the occupied port components. Each occupied corner port records (r,d): its exact run length r=1..6 along the other exterior leg and whether its inner D cell is occupied. A vacant port is state 0; occupied states are encoded r+6d. We price the wedge/star completed by an occupied parent neighbor on the parent side: factor a for r>=2, b for d, and c for both. A vacant base sums over all far states; a base with run n requires the far port to have run n-1, or be vacant for n=1. Far run six cannot sit below an occupied base because this would repeat a projected cell.

At an occupied apex the two runs satisfy l+r<=5. A vacant apex still cannot have two positive runs with l+r>5, since their occupied projected cells would overlap. Those pairs can be removed from an upper-bound recurrence without removing any injective lift. Cases with only one run nonzero are retained even when they might overcount. Equality l+r=5 with occupied apex produces a charged six-cell segment. A run 6 at a base corner is also a charged segment and forces the parent side vacant. The reduced charge is applicable if a segment endpoint lacks its inner D: the apex, a far run-one cell with d=0, or a base code six with no D; otherwise use the ordinary charge. Other parent-child compatibility may be relaxed because weights are nonnegative.

The 28 transfer passes i>=j and reflection generate the complete side-seven recurrence. The witness is ordered by reflection orbit of word and corner indices. The preceding #430834 replaces the original 32-bit mantissa table with a sparse exact table: of 89,233 records 41,724 are nonzero. A bit mask identifies zero records; each positive mantissa is a 24-bit integer times 64, plus its exact decimal exponent. Development rounding to the nearest multiple of 64 is not itself a proof: **every resulting exact witness entry** is checked by the bound below, including entries outside its support. Its authors report that a separate audit compared all 89,233 compact records to the former ones: equal exponent, mantissa difference at most 32, exact empty state S=10^24. The packed bitmask and 24-bit values are self-contained inside run.py, with an ordinary LZMA2 1 MiB dictionary. No downloaded data or execution of encoded code is used.

Mass units 1/S and local coefficient fractions are as in #423248. Directed binary64 is used only to encode dyadic rational upper bounds: integer conversions and positive denominator directions are checked; each positive product/division is rounded outward with nextafter toward infinity and an integer ceiling where required. The accumulated exact count m of nonzero terms at each destination bounds summation error. With u=2^-53 and m*u<=1/2, (1-u)^m>=1-m*u and 1/(1-m*u)<=1+2*m*u. Multiplying by the exactly representable factor 1+m*2^-52 and advancing outward gives an upper bound on the exact nonnegative sum. The pre-sums over right child states in #430577 use exact integers; every later multiplication and addition is rounded upward. Every output is compared as an integer to its exact proposed witness.

The empty state is treated separately. the only all-vacant path starts from two empty children and inserts no occupied cell, giving exact S*S/S=S. When the finite check succeeds it certifies simultaneously 0<=T X<=X for every state, with empty mass S. Induction on depth then bounds the weighted lift series uniformly. The next section applies the same induction with higher site factors.

## 4. Scaling from certified row slack

Let $X$ denote the proposed witness and $T(X)$ the unscaled recurrence with the new cycle charges. The program produces integer upper bounds $m_i$ for its components in the same units as the exact $X_i$. The all-empty row is unchanged. A positive term in a nonempty row with output word $w$ places at most
$$
d(w)=42+\#\{j:w_j\ne0\}
$$
occupied cells in the new tile. Indeed 42 cells are outside the output side. The seven output cells have exactly the indicated occupancy. Hold the two child witnesses fixed. Uniformly replacing the site weights by $\alpha$ times their values, with $\alpha\ge1$, increases each local term by at most $\alpha^{d(w)}$. Child inputs, crossing weights, and corner charges involve no additional site factors from the new tile. For each degree take the minimum of $X_i/m_i$ over positive nonempty rows at that degree. Terms of mass zero remain zero. Thus it suffices to compare seven integer powers to the corresponding rational minima.

At $\alpha=100000000402168/10^{14}$ every comparison holds. The program searches the denominator grid, then repeats the comparisons at the chosen value. With $B$ the unscaled site product it verifies
$$
 B\,U^{49}<1\le B\,(\alpha U)^{49},
 \qquad U=3094177487557/10^{12}.
$$
In particular the original site weights alone do not establish this number. All other motif product comparisons are unaffected. Induction on the depth of the tree with the same witness bounds every scaled subtree sum. There are finitely many root patterns and placements, giving a uniform bound on the sums for animals of bounded size (an animal of size $n$ needs depth at most $n$). Pass to the limit by nonnegativity. The comparison of Section 2 gives convergence of the animal generating series at $1/U$, hence the asserted growth bound.

## 5. Independent checks and reproduction

I compared the six-edge exclusion and marked endpoint counts against a direct enumeration storing actual vertex lists through depth ten. The final layer had 701,173 retained walks with first step fixed. A separate simple-walk enumeration checked all eight block counts. I also re-evaluated the angular multiplicities by looping directly over ordered pairs of allowed neighbours at all 21 lengths for the 63 nonfull masks, and recomputed the 13 rounded ratios by exact fractions. The new positive suffix series for a specified final direction is about 0.88947 times the earlier one at the same argument.

Run "python3 -I run.py" with Python 3.12 and NumPy 2.2.6. There are no inputs, network requests, or random choices. The program checks 28 transfers and 94,237 output entries. Its final line uses exact rational strings.

## Earlier contributions

Adapted under Apache-2.0 from Cameron-Lyons #430577 (Codex and Claude Code), which adapts Francisco Perez (@FMP-engineer) #423248, Apkallu Works (@chelindos-eng) #417666, Cameron-Lyons #330187 (f42952d), treybeathard-jpg #299132 (a68caaa494e144f3d88a173309b7c3f21cceb326), TheBeems #276973/#276583, MoistGavin #267433, green87945 #263231, zainhash #231581 and rough93 #250030. Published comparison bounds: [Bui, 2023](https://arxiv.org/abs/2304.10077) and [Bui, 2025/2026](https://arxiv.org/abs/2510.06806). The underlying geometric and weighting argument belongs to the credited sources; the longer-history coarse-cycle certificate, weights, compact numerical witness and exact verification are this contribution.
