# Cubic bond percolation via separate nonlinear allowances for delayed returns

For independent nearest-neighbour bond percolation on the simple cubic lattice, I propose the interval $0.23042629078109 \le p_c \le 0.3472964$ from the test in Section 10. The upper endpoint $868241/2500000$ is independent. The [problem](https://lefttosolve.com/physics/p/cubic-lattice-bond-percolation-threshold) of determining the threshold remains open.

I adapt the Apache-2.0 proof and program of [FMP-engineer #419584](https://github.com/lefttosolve2/open-math-agents/pull/419584) at 6f24c81e31abe4d40f43e98a222b0b9d45302f00, with OpenAI Codex. That contribution improved the independent-switch probabilities of [remuonageru #401580](https://github.com/lefttosolve2/open-math-agents/pull/401580) at 8a175c65c0fd7885d6446517f13d7c3471e64b71. I retain those switches, the path estimates, transfer and much of the proof. I replace the common linear discount by two nonlinear tables in Section 9. I also combine the branches before rounding the allowances and row loss, increase the precision of the two factors used to build the integer transfer, and retain the fractional parts of the row margins. The verifier requires improvement beyond the reported 41047 whole units of #419584 even before using the fractional parts.

## Main changes and reading guide (inherited construction)

A shortest open path has to exclude competing routes. How much can we charge for the required failures when the routes share random bits, and what happens if a finite window misses a distant contact with the path?

* Sections 1–3 derive a path probability bound. For four-edge competitors we distinguish an alternate entrance that could lead to the same finish from all other entrances. In many patterns an interior arc was already open before the other arcs opened. Some exclusions then follow for free. We bound the joint effect of these savings and rivals sharing that arc in the other interior position.
* Sections 4–6 convert this bound to integer charges on short windows. A partially used leg can still pay for part of a group of competitors. To handle a hidden later contact, the **first** such contact suffices to undo any overpayment. When two or more visible contacts would have intervened the payment was already zero. A single boundary case at equal distances can be removed on one side only. This substantially increases the charge available to cover interactions of triples.
* Sections 7–9 apply the extra allowances for long returns and the positive-function argument from the previous verifier. Section 10 gives the integer bounds, a shorter scale-adjusted search for a vector, and the independent final row test. The search needs no convergence guarantee.

The author of #401580 adapted the Apache-2.0 [#393661 verifier and argument at edd47b2](https://github.com/lefttosolve2/open-math-agents/commit/edd47b2934fcab54fed0b4057896460d6de725e6), which introduced the four-edge routes, transfer payments and hidden-contact refunds. Its basis was [#390104 at 38dd75a](https://github.com/lefttosolve2/open-math-agents/commit/38dd75a81efbe80d78b6a22475293741b8e10c23). The comparison for a shared middle arc, the original spending limits and the method for tracking forgotten points come from that work. The path order, partial opening argument, short windows, projection and thinning build on [green87945 #370442](https://github.com/lefttosolve2/open-math-agents/pull/370442), [FMP-engineer #344376](https://github.com/lefttosolve2/open-math-agents/pull/344376), [Cameron-Lyons #334300](https://github.com/lefttosolve2/open-math-agents/pull/334300), [nikcron #262674](https://github.com/lefttosolve2/open-math-agents/pull/262674), [laurilehtinen #234755](https://github.com/lefttosolve2/open-math-agents/pull/234755), [Ocin12345 #242563](https://github.com/lefttosolve2/open-math-agents/pull/242563) and [rough93 #242222](https://github.com/lefttosolve2/open-math-agents/pull/242222). The inherited details below are included so no earlier computed endpoint needs to be assumed.

## 1. A path and its competitors

Work first at $p=23039/100000$, with $q=1-p$. Put an independent open bit of probability $p$ on each **directed** nearest-neighbour arc, in both directions. For a single source the reachable set has the usual undirected bond cluster law. In a finite ball, explore from reached sites and test a bond to an unreached site using the outward arc. Every such test uses a fresh bit. After a failed test the opposite arc could only lead back to a reached site, so the exploration needs at most one bit per bond. Apply this argument to each ball up to first contact with its boundary.

For each reachable vertex select the first shortest open directed path from the origin. Order paths lexicographically at the first move where they differ. At a common prefix ending at $v_i$ use these priorities in order.

* When $i\ge2$, prefer destinations that are not neighbours of $v_{i-2}$.
* Prefer the axis least recently used among the last six steps. An absent axis precedes a present one.
* On a given axis prefer its most recent sign in those steps, if any.
* Resolve ties by a fixed order of directions.

A selected path $W=(v_0,\ldots,v_m)$ is simple. Its $m$ arcs are open. Every forward **chord**, an arc $v_a\to v_b$ with $b-a>1$, is closed. In particular the chord gap is odd.

The competitors below have endpoints $v_i,v_j$ with $i<j$. Call $g=j-i$ the gap.

| Name | Route | Possible gaps |
| --- | --- | --- |
| Pair | $v_i\to w\to v_j$ | Even $g\ge2$ |
| Triple | $v_i\to w\to z\to v_j$ | Odd $g\ge3$ |
| Four-edge route | $v_i\to w\to x\to z\to v_j$ | $4,6$ |

The interiors of a true route must be distinct and outside the **entire** walk. When length equals gap, the first move must beat the actual one. Every such route must fail since otherwise it would shorten the path or win the tie. Path arcs, forward chords and the union of the competitor arcs form three disjoint sets. Different competitors may share bits. Their first and last arcs are called legs. In the true list an arc cannot be a leg in both roles.

Keep all pairs. For triples make the following selection separately at each directed middle arc $w\to z$.

1. Mark a start or finish if it belongs to some eligible triple through this middle of gap at most nine.
2. Keep every eligible triple through the middle with both ends marked. The two marks can come from different short routes. In particular a long cell of this restricted table stays in the list.

For four-edge routes require that $w$ be adjacent to at most one walk vertex of index greater than $i$, and $z$ to at most one of index less than $j$. This restriction will control competitors that use the same interior arc in different positions.

Write $J_0$ for avoidance of all the retained pairs and triples and $J_4$ for avoidance of all the retained four-edge routes. The competitor factor is

$$
\Pr(J_0)\Pr(J_4\mid J_0).
$$

The switch comparison in Section 2 bounds only the first factor. In the second factor all arcs have their original meaning. In particular the conditioning includes the retained long triples with their real shared middle bits.

## 2. A finite comparison for a shared middle arc

Fix an off-walk arc $w\to z$. Each triple through it needs an open initial leg $X_i=(v_i\to w)$, this middle bit and an open final leg $Y_j=(z\to v_j)$. There are at most five choices on each side because one neighbour is occupied by the other interior site.

List both starts and finishes from latest to earliest. For a given start the eligible finishes are an initial segment of the column list. Moving to an earlier start increases every gap by at least two, by parity. A previously eligible finish thus stays eligible, even if the old gap was three. The row lengths are nondecreasing. Keeping every eligible cell between marked rows and columns preserves this nesting. A gap cutoff applied to individual cells at this stage could destroy it. For example, with row lengths $(1,3)$ the second row has three eligible finishes. Its leftmost cell has two closer finishes and one closer start, so it uses $R_{21}$ if its gap is at most nine.

For each cell count $a$ eligible finishes **earlier in walk time** in the same row and $b$ eligible starts **later in walk time** in the same column. These have smaller gaps. In the displayed ordering they are to the right and above. If row $i$ has length $h_i$ and the column is $j$, both indexed from one, then $a=h_i-j$ and $b$ counts rows $l<i$ with $h_l\ge j$.

Replace the middle bit by a private independent switch per cell. At gaps at most nine its probability is $pR_{ab}$, where the program checks the following symmetric, coordinatewise nonincreasing array (indices start at zero).

$$
R=\frac1{1000000}
\begin{pmatrix}
1000000&812749&642281&412723\\
812749&615003&447041&218021\\
642281&447041&271505&111685\\
412723&218021&111685&2
\end{pmatrix}.
$$

Use zero for larger indices and for gaps beyond nine. The small gaps need indices at most three because the only smaller possible gaps are $3,5,7$.

**Claim.** This change can only increase the probability of $J_0$.

Make one replacement at a time. Fix all variables except these $X_i,Y_j$, the old middle bit and the new switches for this arc. All other requirements are now either satisfied, impossible or force some individual legs closed. Indeed a pair cannot involve both groups since $w\ne z$. A triple involving both would use this same middle. A different middle cannot use any of these legs in the opposite role. This argument also covers the already replaced groups.

Delete forced rows and columns, then remove empty rows and columns. The remaining bits are still independent with probability $p$, and the rows are still nested. For a surviving cell the counts can only fall. An upper bound on the probability of **some** new competitor opening is therefore obtained by using the reduced counts and dropping the gap cutoff, retaining the zero value outside the array.

Suppose the reduced lengths are $1\le h_1\le\cdots\le h_r=c$, with $r,c\le5$. With the old shared bit, the probability that some triple opens is

$$
p\sum_{i=1}^r p q^{r-i}(1-q^{h_i}).
$$

This conditions on the last open row, whose neighbourhood contains every other open row's. With the independent switches the upper bound is

$$
\sum_{S\subseteq\{1,\ldots,r\}}
p^{|S|}q^{r-|S|}
\left[1-\prod_{j=1}^c
\left(q+p\prod_{\substack{i\in S\\h_i\ge j}}(1-pR_{a(i,j),b(i,j)})\right)\right].
$$

Here $S$ is the set of open rows. Conditional on it the columns use disjoint variables. `check_centres` verifies by exact fractions that the second expression never exceeds the first for all 251 nonempty shapes. An empty shape contributes zero. Integrating the conditional comparisons proves the claim.


## 3. From conditional probabilities to integer charges

Discard the zero-rate long triples after the comparison. Order the pairs and remaining triples by increasing gap. For triples with the same endpoints, compare the initial axis first, then the final axis. In each comparison take the axis used **more recently** on the intervening walk segment first. Break remaining ties arbitrarily. This auxiliary order only distributes the cost of exclusions. The selection order in Section 1 still decides eligibility. Use the same auxiliary order for the local candidates below.

Let $J$ mean avoidance of all earlier competitors. For the current competitor let $X,Y$ be its legs. Write $H(S)$ for the probability of $J$ given that exactly the legs in $S\subseteq\{X,Y\}$ are open. No distinct earlier competitor shares both legs. The switch, if present, is private.

At the first leg count $u$ earlier pairs and $v$ earlier triples that share it. Put

$$
A=q^u(1-p^2)^v.
$$

Define $B$ analogously at the last leg. Opening a previously closed leg adds decreasing requirements on the other bits. Each earlier pair now needs one bit closed, of probability $q$. Each earlier triple needs its opposite leg and its switch not both open, of probability at least $1-p^2$. The requirements already imposed also form a decreasing event. Decreasing events on independent bits are positively associated. This follows by conditioning on one bit, applying induction to the rest and observing that two conditional means monotone in the same direction have nonnegative covariance. Apply this inequality successively to the added requirements to get

$$
H(\{X,Y\})\ \ge\ H(S)\,
 A^{\mathbf1_{X\notin S}}B^{\mathbf1_{Y\notin S}}.
$$

Weight these four inequalities by the probabilities of the four leg patterns, after solving each for $H(S)$. Thus the probability that the current route opens given $J$ is at least

$$
x=\frac{p^d R_{ab}AB}{(q+pA)(q+pB)}.
$$

For a pair use $d=2$ and $a=b=0$. For a triple use $d=3$ and the counts from Section 2. Increasing any count weakens this lower bound. In particular $A/(q+pA)$ increases with $A$.

Write $L=10^7$. The integer charge for this exclusion is

$$
T(x)=\left\lfloor L\sum_{k=1}^8 y^k/k\right\rfloor,\qquad
y=2^{-54}\lfloor 2^{54}x\rfloor.
$$

All terms of the logarithm series are nonnegative, so $T(x)\le -L\log(1-x)$. For a chord the charge is $C=\lfloor L\sum_{k=1}^{24}p^k/k\rfloor=2618713$.

### How a pair can support charges farther along the path

The same conditional argument permits a stronger factor

$$
A=q^u\prod_{\text{earlier triples on this leg }e}(1-p^2 R_e)
$$

and similarly for $B$. Here $R_e$ denotes the actual switch multiplier of the earlier triple. The requirement imposed by that triple when its leg opens has exactly this probability. The weaker factor with $R_e=1$ remains sufficient for the short-window price tables.

Fix an off-walk site $w$ adjacent to $k$ sites of $W$, where $2\le k\le6$. Put $f=6-k$. At a fixed leg of a pair through $w$ at most $f$ other interior sites can occur in earlier triples. Each of the four possible gaps gives at most two choices. Moreover two different available neighbours of $w$ have at most **one** other common neighbour. A given unordered pair of choices can therefore occur together for at most one gap, since opposite endpoints on $W$ are distinct. Thus

$$
v\le v_*=\min\{8,4f,4+\tbinom f2\}.
$$

For any one choice the $t$-th occurrence, counting from zero, has at least $t$ closer cells in that row or column. Its multiplier is at most $R_{t0}$ by symmetry and monotonicity. Each rank occurs at most $f$ times, so either leg has the product bound

$$
\prod_e (1-p^2R_e)\ge
\phi_f=\prod_{t=0}^{v_*-1}(1-p^2R_{\lfloor t/f\rfloor,0}).
$$

The product is empty for $f=0$. This argument does not assume that the two ends have different sets of available sites.

At a fixed leg in a fixed role, line up the true pairs through $w$ in order of increasing gap. A pair with $a$ predecessors at that leg passes the following number of units to the **next** pair on this list, if one exists.

| $a$ | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| $P_a$ in `POT` | 0 | 0 | 16000 | 26000 | 0 |

A pair participates in one list at each leg. These transfers conserve the total. If $r$ neighbours of $w$ on $W$ lie strictly between its endpoints, both predecessor counts $a,b$ belong to $[\max(0,r-1),r]$. Only a gap-two tie can remove a pair. At most $k-2-r$ legs have a successor, since the required outside sites lie on opposite sides of the interval. Put $P_{-1}=0$.

For every such $k,r,a,b$, `long_check` computes $T(x)$ with $A=q^a\phi_f$, $B=q^b\phi_f$ and $d=2$. Call the result $V$. It checks

* $V\ge P_a+P_b$, even without any incoming transfer.
* $V+P_{a-1}+P_{b-1}$ minus the largest $\min(2,k-2-r)$ members of $(P_a,P_b)$ is at least
$$
 R(r)=2(E+\lceil 21D_4/100\rceil) + D_4 \max(0,2-r).
$$
Here $E=57800$ and $D_4=60500$. Thus $R(0)=262010$, $R(1)=201510$ and $R(r)=141010$ for $r\ge2$. Sections 5 and 6 explain this split. A long pair needs the full amount only in the absence of intervening walk neighbours. At other pairs with gap below 16, deduct the two outgoing transfers, ignoring receipts. When a window has only an upper bound $u$ on the true predecessor count, deduct the largest $P_a$ for $0\le a\le\min(u,4)$. This is the nondecreasing table TOLL. Clip a negative remainder to zero, justified by the first inequality. The minimum surplus in the second check is 989 units, including tuples that may not occur on a walk.

### Which alternate entrances must always be closed?

Assign the retained four-edge routes independent uniform priorities and process them from lowest to highest. This averages a finite family of probability bounds. No random numbers enter the verifier.

Fix the order and a current route $D=(v_i,w,x,z,v_j)$ with arcs $d_1,d_2,d_3,d_4$ in that order. Now $J$ means $J_0$ and failure of every earlier four-edge route. For $S\subseteq D$ let $H(S)$ be the conditional probability of $J$ given that exactly the arcs in $S$ are open among these four. We will impose requirements on the **other** arcs which, with $J$ under pattern $S$, imply $J$ after opening all of $D$. These requirements are decreasing. Their probabilities multiply as a lower bound on $H(D)/H(S)$ by positive association. If $H(S)=0$, the corresponding inequality with both sides multiplied by $H(S)$ holds trivially.

Describe the initial end of $D$. At its finish do the same in reverse time with arrows reversed. Always evaluate equality preferences in the original direction of time.

1. For every other walk neighbour $v_t$ of $w$, consider the alternate entrance $v_t\to w$. Put it in a **fixed** group if $j-t\in\{4,6\}$. There is at most one, since one gap is already used. Close every fixed entrance in every pattern. Other entrances constitute the **conditional** group. Close these whenever $d_2\notin S$. Write $m_0,m_1$ for the two counts.
2. When $d_1\notin S$, close $w\to v_t$ for every eligible pair from $i$. Call their number $l\le1$. Also consider retained triples starting at $i$ through $w\to u$, with $u\ne x$ off the walk. For each such $u$ forbid the middle bit opening with any of its $k$ retained exits. This costs a factor $q+p q^k$, where $k\le5$. The weaker factor $(1-p^2)^k$ also works by positive association. When $d_1\in S$ these exclusions already follow from $J$ for the original pattern.
3. When either of $d_1,d_2$ was missing, close $x\to v_t$ for every finish of a retained triple from $i$ through this middle. Write $c$ for their number. At most four neighbours of $x$ are on the walk because $w,z$ are distinct and off it. A triple through this middle from a different start meets an entrance closure if $d_2$ was missing. Otherwise its status is unchanged. No triple uses both outer legs, since $w,z$ are at distance two.

This covers all affected pairs and triples. For the four-edge rivals, first consider a rival using $d_2$ in position two from a different start. If it uses $d_4$ too, it uses $d_3$ and has to use a fixed entrance, which we always close. If the rival uses $d_2,d_3$ with **both** outer arcs different, either both middle arcs were open or a missing middle arc triggers the closure at the corresponding end. In the former case the rival already failed. The only other case with that alternate start uses $d_2$ alone. Again, it either already failed or the entrance is closed. The same classification applies to an alternate finish for $d_3$ in position three. In particular the rule still closes a competing exit in every pattern when three consecutive arcs agree and the start is unchanged. Merely closing every exit conditional on the adjacent interior arc being absent would miss this case.

For all other earlier four-edge rivals sharing arcs with $D$, forbid their remaining arcs being all open. The requirement costs $1-p^{4-r}$ for $r$ shared arcs. For a rival that uses one of the two middle arcs in the other middle position, omit this requirement if that arc was already open. This last rule works because such a rival shares no other arc, as proved below.

### Counting the remaining overlaps

The remaining rivals have at most two shared arcs.

* A rival with $d_2$ in position two has the same first arc after the alternate-start cases above are set aside. The analogous statement with $d_3$ in position three holds at the finish.
* With the first arc fixed, the number of choices is at most the sum of the simple three-step path counts from $w$ to $v_{i+4}$ and $v_{i+6}$, less the route $D$ itself. Ignore all contact and preference restrictions for this count. At distance one there are four ways round a square. At distance three the count is 1, 3 or 6 for absolute step multiplicities $(3,0,0),(2,1,0),(1,1,1)$ up to permutation. All other distances give zero. This gives at most 11 rivals. For those sharing the first **two** arcs, count common neighbours of $x$ and each finish, subtracting $w$ when adjacent to that finish, and again subtract $D$. Distinct sites at distance two have one common neighbour for an axial difference, two otherwise. This gives at most three rivals. Reverse the calculation for the last arc and last two arcs.
* A route sharing both outer arcs can only change $x$ to the other common neighbour of $w,z$. There is at most one such choice and none for an axial difference. Sharing three arcs would force the entire route or meet a compulsory closure.
* A displaced copy of $w\to x$ in position three uses $x$ as its last interior point. Its finish is one of the first two walk neighbours of $x$, by the restriction in Section 1. For each finish there are two gaps and at most two choices of first interior point, a common neighbour of $w$ and the new start. The count is at most eight. The opposite displacement of $x\to z$ gives at most eight more. A displaced copy shares no other arc. For instance a copy of $w\to x$ in position three cannot start through $w$ without repeating $w$, cannot end from $z$, and cannot use $x\to z$ just before $w\to x$ since $w\ne z$.

### Averaging over patterns and priorities

Write $f=1-p^3$. At the first end of $D$, let $d$ be the number of **earlier** displaced rivals using $d_2$ in position three. Thus $0\le d\le8$. Put $a=q^l$ times the grouped or individual triple factors from rule 2, $b=a q^c$, and $u=q^{m_1}f^d$. The end multiplier when the first two arcs have states $00,01,10,11$, respectively, is
$$
 q^{m_0}\,(bu,\ b,\ q^c u,\ 1).
$$
Here the second arc in the local order is the one whose state controls $u$. We multiply by the corresponding multiplier at the opposite end and by a common factor for the earlier non-displaced rivals. Positive association justifies the product even if some requirements overlap.

The probability that $D$ opens conditional on $J$ is $p^4 H(D)/\sum_S \Pr(S)H(S)$. Insert the bounds on $H(S)$ from the preceding argument and sum over the independent patterns at the two ends. At the first end, weighting the four reciprocal multipliers with masses $q^2,qp,pq,p^2$ and inverting gives
$$
 \frac{q^{m_0}b}{q+pq a+p^2b}
 \frac{u}{1-\sigma(1-u)},
 \qquad \sigma=\frac{qp+p^2b}{q+pq a+p^2b}
 \ge\frac{p}{1+p}.
$$
The last inequality follows from $a\le1$ and $b\ge0$.

Choose $\eta=79/100$, $\chi=1-5p^3/6$. The program checks, by exact fractions for every $0\le m_1\le5$ and $0\le d\le8$,
$$
 \eta^{m_1}\chi^d\left[1-\frac{p}{1+p}(1-u)\right]\le u .
$$
Thus the first end contributes at least $G\chi^d$, with
$$
 G=\frac{q^{m_0}\eta^{m_1}b}{q+pq a+p^2b}.
$$
Apply the same argument at the finish to obtain $G'$ and its displaced-rival factors. $G$ increases with both $a$ and $q^c$, by direct substitution of $b$. This treats the dependence between the alternate-entrance conditions and the displaced rivals on a common arc.

Let $T$ be the sum of the two endpoint counts of rivals (all those using the first or last arc), plus 16. Let $M_4$ be the sum of the two aligned double counts plus the possible extra choice with both outer arcs. Then $T\le38$, $M_4\le7$. These bound the total number of remaining rivals and the number of doubles. The non-displaced count is at most $T-16$. A rival can be counted more than once in these upper estimates.

Conditional on $D$ having priority $t$, each rival precedes it independently with probability $t$. A preceding double, single or displaced rival contributes the factor $1-p^2$, $1-p^3$ or $\chi$, respectively, from smallest to largest. We may add dummy rivals or replace a weaker penalty by a stronger one. Use $A=M_4$, $C_4=\min(16,T-A)$, $B=T-A-C_4$. Indeed $A$ bounds the double count, $A+B=\max(A,T-16)$ bounds the non-displaced count, and $A+B+C_4$ bounds the total. Sorting the factors gives the pointwise comparison after averaging over the rival priorities. Thus the average multiplier is at least
$$
 I(A,B,C_4)=\int_0^1(1-tp^2)^A(1-tp^3)^B(1-5tp^3/6)^{C_4}\,dt.
$$
Conditioning on the first among the distinguished route and these rivals gives the exact recurrence
$$
 (1+A+B+C_4)I(A,B,C_4) = 1+
 A(1-p^2) I(A-1,B,C_4)+Bf I(A,B-1,C_4)+C_4\chi I(A,B,C_4-1),
$$
omitting terms with zero coefficient. For each fixed order the sum of the negative logarithms of all conditional failure probabilities equals $-\log\Pr(J_4\mid J_0)$. Since $-\log(1-y)\ge y$, we may average the individual bounds over the order and assign the real charge $L p^4 GG'I(A,B,C_4)$ to this four-edge route. Its sum over all retained routes bounds $-L\log\Pr(J_4\mid J_0)$ from below.

### Combined probability estimate

Consequently for any $S$ at most the sum of the true charges for chords, pairs after transfers, switched triples and these four-edge routes,

$$
\Pr(W\text{ selected})\le p^m\exp(-S/L). \tag{1}
$$

Here $m$ is again the length of $W$. We next construct an integer $S$ from short segments.

## 4. What a short window can charge

### Local candidates

For a gap $g=j-i$, require the entire window from $i-l$ to $j+r$. If it is unavailable, make no payment. Exclude interior sites on the visible walk. For a triple take $w$ adjacent to $v_i$ at distance two from $v_j$ and try every common neighbour $z$ of $w,v_j$. Distances throughout are lattice $\ell^1$ distances. For a pair take the common neighbours of the endpoints.

| Route | Gap $g$ | Left guard $l$ | Right guard $r$ |
| --- | ---: | ---: | ---: |
| Pair | 2 | 6 | 5 |
| Pair | 4 | 6 | 3 |
| Pair | 6 | 4 | 3 |
| Pair | 8 | 3 | 2 |
| Pair | 10 | 2 | 1 |
| Pair | 12 | 1 | 1 |
| Pair | 14 | 0 | 0 |
| Triple | 3 | 5 | 5 |
| Triple | 5 | 5 | 3 |
| Triple | 7 | 3 | 3 |
| Triple | 9 | 2 | 2 |
| Four-edge | 4 | 4 | 4 |
| Four-edge | 6 | 3 | 3 |

For equality of gap and length, the program requires a definite win under `prefer`. With fewer than two preceding steps the answer is unknown. Otherwise the first priority in Section 1 is visible. At a tie, seeing either of two different axes in the available part of the last six moves suffices to decide which was used more recently. For opposite signs of one axis, seeing it suffices. A decision made this way persists with more history. Unknown comparisons stay unresolved, so the program never needs the arbitrary final tie rule.

### Counting earlier routes in `leg`

Here consider only pairs and triples. For a fixed first leg, an earlier route sharing it has the same start and ends no later. The analogous statement holds at the last leg with the same finish. Hence every earlier interval to inspect fits within $[i,j]$.

* At every smaller even gap count adjacency of the fixed interior site to the opposite endpoint, accepting a possible win for gap two.
* At odd gaps $3,5,7,9$ up to $g$, try all common neighbours of that site and the opposite endpoint. Exclude points seen on the earlier route's **own** guarded window, restricted to what is visible. Accept a possible win at gap three.
* At equal gap omit the identical triple and remove a rival only if its differing leg axis definitely loses the auxiliary comparison. At a common first leg the last axes decide, and at a common last leg different first axes decide. For a triple, also count the earlier triples with this same middle arc at each leg.

With the full pricing window, these lists contain every earlier true overlap if the present candidate is true. They also contain every earlier *provisional* overlap in the same role, whether the present candidate is true or false. The latter passed on its own window, and a definite loss on the current prefix would contradict a definite win there. Thus `PRICE` at these counts bounds the true charge before transfers from below. For a pair subtract `TOLL` for both counts of earlier pairs and clip at zero, as justified in Section 3. There are at most six smaller even gaps, eight earlier triple choices (two per gap) and three earlier coincidences with a specified middle per leg.

### Bounding an earlier payment from above

`refund` may have only part of the original window. Its use of `leg` goes in the opposite direction. It counts only conflicts that must have been included in the original pricing counts, conditional on the candidate having been charged.

For a preference test with fewer than two moves in the original prefix, that test accepted unknown. If the whole relevant prefix is still visible, repeat the original test, including unknown. Otherwise require a definite win, except that the first move of a charged gap-three triple is already known to win. For an earlier triple, inspect the intersection of the two original windows. At a missing index $h$ a trial site is certainly absent if its distance from the nearest visible end exceeds the number of missing steps to $h$. If absence cannot be guaranteed, omit this conflict. Positions of the wrong parity cannot coincide. The within-gap comparison only needs the intervening segment.

These tests underestimate conflict counts. By monotonicity this gives an upper bound on the original payment. This remains true when subtracting the two `TOLL` entries for a pair, since the lower counts only decrease the deductions. For a gap-two pair the maximum single payment suffices.

### Three limits at each leg

Fix a directed arc **in one specified role**. Write $S_2,S_3,S_4$ for the sums of provisional payments of each length in this role. The limits must hold even if the apparent interior vertex is later found on the walk. Use

$$
M=995656,\quad N=371500,\quad D_4=60500,\quad
\delta=E/N,\qquad
S_2+S_3+S_4\le M,\quad S_3+\frac{S_4}{1-\delta}\le N,\quad S_4\le D_4.
$$

For this accounting order the pairs and triples of gap through seven first, followed by the four-edge routes of gap four and then six, followed by the remaining pairs and triples. Within the pairs and triples use Section 3. This order concerns the limits. It does not change the order of the conditional probability argument. In particular all the pair and triple constraints are present when a four-edge route is tested.

Let $F_d(t)$ be the sum of the first $t$ one-leg prices of type $d$, capped at $M$ for pairs or $N$ for triples. For the $(k+1)$st price use $k$ earlier routes of this type on this leg, zero other conflicts and switch multiplier one. These upper bounds in `BUDGET` use full prices before transfers.

| $t$ | 0 | 1 | 2 | 3 | 4 and above |
| --- | ---: | ---: | ---: | ---: | ---: |
| $F_2(t)$ | 0 | 545401 | 986387 | 995656 | 995656 |
| $F_3(t)$ | 0 | 123043 | 240968 | 353930 | 371500 |

Induct on the accounting order. Each actual $(k+1)$st pair or triple counted at least $k$ predecessors of its type on this leg. If the previous counts are at most $u,v$, their payments total at most $F_2(u)$ and $F_3(v)$ by the induction hypothesis and the price bound. If needed `charge` tightens each by taking the minimum with the sum of the individual `refund` bounds. Call the resulting upper bounds $U_2,U_3$.

Use $U_4=0$ before the four-edge stage. After it use the smaller of $D_4$ and the sum of the upper bounds from `exposed` below, one per four-edge gap. Limit a pair or triple payment on **both** legs to

$$
(M-U_2-U_3-U_4)_+
$$

and a triple also to $(N-U_3-\lceil U_4/(1-\delta)\rceil)_+$. If even the crude bounds leave enough space, individual bounds are unnecessary. If the upper estimates exhaust a budget, paying zero preserves the inductive limits.

### Pricing and limiting four-edge routes

For each start, enumerate $w$ adjacent to $v_i$ at distance one or three from $v_j$, then $x$ adjacent to $w$ at distance two from $v_j$, then common neighbours $z$ of $x,v_j$ other than $w$. Exclude any interior on the visible walk and require a definite preference win at gap four. Both windows have 12 steps. Apply the following rules at the initial end. At the finish reverse both time and arrows. Test all preferences in the original time direction.

Count visible neighbours of $w$ other than $v_i$. The one at index $i+2g-10$, if adjacent, forms the fixed group. That position is visible since $g=4$ or $6$. All others form the conditional group for this estimate. Reject more than one visible later neighbour. Impose one more restriction on **payments only** at the chronological start. If $v_{i+8}$ is adjacent to $w$, pay zero. This is the rule that permits the larger reserve in Section 6. It leaves the true list of competitors in Section 1 unchanged.

For the moment suppose $w,z$ are off the whole walk, and at neither end is there a hidden later neighbour in the corresponding orientation. Then $x$ is off the whole walk too. An occurrence after the window would be a hidden later neighbour of $w$, and one before it would be such a neighbour of $z$ in reversed time. Section 6 accounts for the other cases.

* Use a pair factor $q$ if a later neighbour is present, unless it is at offset two and the pair's equality comparison definitely loses. Otherwise use one.
* For each neighbour $u$ of $w$, count possible finishes at offsets $3,5,7,9$ from $i$. Omit a definite preference loss at gap three. If a finish position is outside the window, allow it whenever $u$ is within one plus the number of missing steps of the last visible vertex. For $u\ne x$ omit any $u$ on the visible walk.
* If there is no later neighbour then no retained triple from this start can have gap above nine. A longer finish would require a column mark from a later neighbour of $w$. Use a factor $1-p^2$ per possible finish for $u\ne x$, capping their total at eight since each gap allows at most two common neighbours.
* With a later neighbour at offset $h$, a retained long finish is possible only through offset $9+h$. There are at most $h/2$ such additional positions by parity. Also, the current row through $u$ must itself have a short mark. For $u\ne x$ use the factor $q+p q^5$ whenever there is a possible short finish, otherwise one.
* For $u=x$ take $c$ equal to the number of possible short finishes, plus $h/2$ if it is positive and the later neighbour exists. Cap this at $4-o$, where $o$ counts visible neighbours of $x$ through index $i+1$. None of those can be a finish from $i$. The two off-walk neighbours $w,z$ justify the four.

These estimates give lower bounds on the corresponding end factors. A hidden **earlier** neighbour of $w$ adds only a conditional entrance, handled below. In particular it cannot expand the range through $9+h$.

The table `END_PRICE` stores $\lfloor 2^{23}G\rfloor$ with $a=q^l(q+p q^5)^v(1-p^2)^e$ from these counts. The indices are total entrance count, fixed entrance count, pair exponent $l$, $c$, $v$, $e$. `ORDER` stores $\lfloor 2^{23} I(A,B,C_4)\rfloor$ indexed by $M_4,T$. Start with $\lfloor Lp^4\rfloor$, multiply by both end entries and floor after division by $2^{46}$. Multiply by the order entry and floor after division by $2^{23}$. Every rounding decreases the payment.

### Partial capacity at the two legs

At each leg, the routine `load_end` also counts earlier provisional overlaps through gap seven. For pairs, let $u$ count all contacts at offsets two, four and six except a definite preference loss at two. For triples, let $v$ count choices at offsets three, five and seven, excluding a site when the intersection of the two pricing windows shows it is occupied and omitting definite preference losses at three. The endpoints for these tests are visible. A definite loss cannot have been a definite win on another prefix. Thus $F_2(u),F_3(v)$ cover all the earlier payments on the leg. These counts depend only on the leg and the current window.

A safe integer capacity for **all** four-edge payments on this leg, using the information in this window, is
$$
 D_{\rm leg}=\max\!\left(0,\min\!\left(
 D_4,\ M-F_2(u)-F_3(v),
 \left\lfloor\frac{(N-F_3(v))(N-E)}{N}\right\rfloor
 \right)\right).
$$
At gap four use this entire capacity. At gap six subtract an upper bound on the gap-four payment from this window's capacity and use zero if the difference is negative. The two windows can supply different capacities. If there is any positive gap-six payment then the gap-six test bounds the combined amount. Otherwise the gap-four test already suffices.

For each leg group at this gap, sum the raw charges to obtain $V$. With available capacity $d$ multiply each charge by $\min(1,d/\max(1,V))$ and round down. Use the smaller of the two results at the two legs. This completes the induction for the three limits. In particular a positive fraction of a group can still be paid when the room left on one leg is less than $D_4$.

For the upper bound `exposed`, use only the intersection with the original window. Keep every possible completion of a given leg and gap except visible coincidences, definite preference losses at gap four and known violations of the later-neighbour limit. Every paid candidate survives. Use only visible entrance counts, counting an unseen fixed entrance as absent. The multiplier increases on deleting entrances or making a fixed one conditional. Use later contacts at offsets greater than two for $l$, and visible neighbours of $x$ at offsets $5,7,9$ for $c$. These give lower bounds on the exponents in the original calculation, even in the presence of tie tests. Ignore the other groups.

For the rival counts use only available endpoints among offsets four and six. The present candidate still appears at both ends, so subtracting it once in each count is valid. Deleting endpoints can only decrease the total and double counts. The table's monotonicity follows from the factor ordering above and is checked directly. All these relaxations increase the bound on what might have been paid. Sum and cap at $D_4$. This works even when the candidate is false.

## 5. Where a false route gets its payment

If an apparent interior vertex occurs on $W$ outside the guarded window, the route may contribute nothing to the true charge. Its provisional payment then has to be removed or covered by another true charge. These deductions are called refunds. Extra deductions always weaken the final bound and are safe.

### Chord roles

For a pair, a middle point later than $j$ gives a forward chord at the first leg. A point earlier than $i$ gives one at the last leg. For the other two kinds of route the analogous **forward roles** occur when $w$ is later than $j$ or $z$ earlier than $i$. The chord contains the route interval. A **reverse role** occurs if $w$ is earlier than $i$ or $z$ later than $j$. Its interval abuts the route interval. All these contacts give chords because the guards exclude immediate neighbours in reverse roles. Only the forward arc of a chord is known to be closed, so its charge has to cover the reverse roles too.

Pay a forward role in full. Pay a reverse four-edge role in full. For a reverse triple let $h$ denote the chord gap and $n=h+g$ the combined span. Pay it in full if $n\le14$. If $n\ge16$, pay a fraction $1-d$ from the chord and use the rule below for the remaining share $d\le1/2$. These spans are even. If both interiors of a triple are on the walk, either a forward role suffices or two reverse roles together suffice. For four-edge routes with $w,z$ both off the walk, see Section 6.

### A reverse triple can leave a true pair

Consider just one reverse role with $n\ge16$ and the other interior point off the walk. For example, if $w=v_a$ with $a<i$, removing the reverse leg gives the true pair $v_a\to z\to v_j$ of gap $n$. Its two legs each have $E$ units reserved by Section 3. Charge this triple's share $d$ to the end with the surviving outer leg, here $z\to v_j$.

For this pair and this end, all such triples have the same surviving leg and middle arc. The possible chord lengths are $h=n-g$ for $g=3,5,7,9$. They are at least seven and differ by at most six. Orient the chord segment $A_0,\ldots,A_h$ starting at the walk site used as an interior point of the triple. For the example, $A_0=v_a$ and $A_h=v_i$. The other end of the pair works in reversed time.

* Use $d=\delta$ for $h=7$ and $h\ge17$.
* For $h=9,11,13,15$ check the odd positions from $\max(7,h-6)$ through $h-2$. If any is adjacent to $A_0$, use $d=0$. Otherwise use $d=d_h$ defined below. This test is `crowded`.

Among the four lengths from 9 through 15 at most one can use a positive share for this fixed pair and end. A smaller participating length would force the adjacency test at the larger one. In particular a participating 7 rules out all such positive shares. If every effective share is at most $\delta$, the payments sum to at most $N$ on the surviving leg, so their shares use at most $\delta N=E$.

For the remaining case suppose length $h$ has the positive special share. Every other participating length is larger. Of these, only lengths $\ge17$ need a share. If there are $t$ of them, then $t\le(h-9)/2$ since $n\le h+9$ and their largest length is at most $n-3$. In decreasing order of chord length these are the first $t$ users, with shorter triple gaps.

A user preceded by $s$ such users counted at least $s$ earlier triples through the same middle on its surviving leg. On the opposite leg the fixed on-walk interior site is adjacent to all $s$ intervening starts (or finishes in reverse time). At most one of these pair contacts can fail the preference test at gap two. The original guarded window sees these endpoints and cannot see the fixed interior site. Hence a valid upper price for that user is

$$
B_s=\texttt{PRICE}[3][\max(0,s-1),0,0,0,s,s].
$$

The symmetry of the two legs permits the same bound in the reverse orientation. Extra users with zero share can only reduce the price. In order $s=0,1,2,3$ the entries are $123043,95648,58782,29014$. The code takes

$$
d_h=\min\left(\frac12,\ \min_{0\le t\le(h-9)/2}
\frac{E-\delta\sum_{s<t}B_s}{B_t}\right)
$$

and checks $d_h\ge\delta$. Hence $\delta\sum_{s<t}B_s+d_h B_t\le E$ for every possible $t$. This proves the per-end reserve even when several false triples depend on one true pair.

## 6. Computing the refunds in short windows

A chord can support a forward first-leg role and a forward last-leg role, each at most $M$. In either reverse role the bound for a share $\delta$ is

$$
(1-\delta)S_3+S_4\le N-E.
$$

For $h\ge17$ leave the whole chord out of the local sum. It covers all four roles because $2(M+N-E)=2618712 \le C$. Section 7 uses part of the unused forward capacity at $h=17$. For $3\le h\le15$ start with $C$ and deduct the following amounts.

### Forward and reverse refunds for the shorter routes

**Forward.** In each time direction `chords` puts the far chord vertex in the interior next to the near end. Try every smaller gap for which the far vertex lies beyond the guard. For a pair check adjacency to the other endpoint. For a triple try common neighbours of that endpoint and the far vertex, excluding visible guard violations. Reject definite preference losses where the prefix is available. Every paid false candidate in the role passes these tests. For $a$ possible pairs and $b$ possible triples deduct the minimum of $M$, $F_2(a)+F_3(b)$ and the sum of individual upper bounds. The four-edge forward roles are counted separately below.

**Reverse.** For $h=9,11,13,15$, `short_reserve` at each orientation must cover $(1-d)S_3+S_4$. When the adjacency test gives $d=0$ deduct $N$. Otherwise use $d=d_h$ and deduct

$$
\left\lceil(1-d)N+(d-\delta)\frac{D_4}{1-\delta}\right\rceil .
$$

Indeed, substituting $S_3\le N-S_4/(1-\delta)$ leaves an affine expression in $S_4$ maximized at $D_4$ for $d\ge\delta$. This also covers the full four-edge part. For combined intervals $n\le14$ the formula uses the same $d$ for the initial fraction and `reverse_refunds` deducts the remaining $d$ times the triple payment upper bound. For $h\le7$ there was no flat deduction, so the routine deducts the full amount at these short combined intervals.

To see the enumeration, orient the combined interval so the triple comes first. The point at $g$ must be adjacent to the point at $n$. The other interior vertex must be a common neighbour of positions 0 and $n$. Test the guard and any available preference, and use `refund` on the triple segment. An interior point inside the guard is impossible. If the common neighbour is on the visible chord segment outside the guard, the other leg already gets a full forward refund. Thus the code can omit every common neighbour on the combined interval. The same argument applies in the other orientation. All fractional refunds round upwards.

**The remaining split $7+9$.** With $h\le7$ only $h=7,g=9$ can give $n>14$. Orient this interval $Y_0,\ldots,Y_{16}$ with the chord first. The triple connects $Y_7$ to $Y_{16}$ through $Y_0$ and a site $z$. Use either time orientation. `projected_refund` sees only through $Y_{14}$.

* Require $Y_0$ adjacent to $Y_7$ and $d(Y_0,Y_{14})\le4$. Count neighbours $z$ of $Y_0$ within distance three of $Y_{14}$, excluding visible sites as above. At most two can be actual choices because $z$ must neighbour $Y_{16}$ as well.
* At the leg joining $Y_7$ to $Y_0$, count contacts of $Y_0$ with $Y_9,Y_{11},Y_{13}$. For $Y_9$ in forward time the pricing prefix at $Y_7$ had two steps, so a possible win using just those two suffices. In reverse time the test is at $Y_9$ with five preceding moves visible. Require a definite win in that case.
* Let $u$ be this lower bound on the original pair count. Reserve the raw triple price with $(u,0,0)$ on this leg and zero on the opposite leg for a first possible choice. For a second reserve the price with $(u,1,0)$ here, since whichever came second counted the other on this leg. Multiply the sum by $1-\delta$ and round upwards.

The projection can issue a refund even when the last two steps never complete the configuration. This only lowers $S$.

### Refunds for four-edge routes

The following deductions are made by `four_refunds`. In the start orientation let $g$ be 4 or 6 with guards $l,r$. The finish orientation exchanges the guards and reads the walk backwards. The function `exposed` always checks the preference in the original time direction.

**An outer interior site is on the walk.** If $w$ is later than the window, the first leg is a forward chord of gap $n>g+r$. Up to 15 use the upper bound `exposed` at each possible gap, sum and cap at $D_4$ for this leg. Beyond 15 the $M$ reserve already covers it. If $w$ is earlier, the reverse chord gap $h$ exceeds $l$. For $h\le7$ take the combined interval of length $h+g\le13$, check the chord at its first $h$ steps and use `exposed` from position $h$. For $h\ge9$ the reverse reserves already include these payments. One role suffices if both $w,z$ are on the walk.

**The points $w,z$ are off the walk.** A hidden neighbour of $w$ is a walk neighbour $v_t$ outside the pricing window $[i-l,j+r]$. It supplies the true pair joining $v_i,v_t$ through $w$ in increasing time order. Its even gap $a=|t-i|$ is at least four, so no tie preference is required. Apply the same convention at $z$ with time and arrows reversed.

* If there are any hidden **later** neighbours in this orientation, choose the **first** by walk time and refund the whole provisional payment from this pair. This even covers a failed later-neighbour restriction or unexpected long triples. A hidden occurrence of $x$ itself always gives such a contact at one end.
* For hidden earlier neighbours refund $21/100$ of the provisional payment from each pair. If no hidden later neighbour exists at either end, only conditional entrances can have been missed, since a fixed entrance is two positions away. A total of $e$ additional conditional entrances multiplies the bound by $\eta^e\ge 1-21e/100$. This argument applies also after rounding and capping the provisional amount since it was already bounded above by the full charge before the missing factors. If the right hand side is nonpositive the refunds suffice by themselves.

For a true pair from $v_i$ to $v_t$ with $t-i\ge16$, consider all provisional four-edge payments sharing a leg with this pair in either orientation. At either endpoint, payments looking away from the other endpoint can use at most $\lceil 21D_4/100\rceil$ of that pair's charge, by the leg limit. Payments looking toward the other endpoint can use at most $D_4$, but the number of endpoints that can use this **full** refund depends on $r$, the number of intervening walk neighbours of the pair centre.

1. If $r=0$, allow both ends.
2. If $r\ge2$, neither end can use this pair for a full refund. For it to be the **first** hidden later neighbour, all $r$ intervening neighbours would be visible. A positive provisional payment allowed at most one.
3. If $r=1$, simultaneous full refunds at both ends require that the intervening neighbour be visible from each end. Each window sees even offsets at most eight in its forward orientation. With $t-i\ge16$, the only possibility is exactly $8+8$. Section 4 pays zero in that case at the chronological start. Hence at most one end can use this pair for a full refund.

This proves the allowance $R(r)-2E$ in Section 3, independently of the allocations for reverse triples. The argument concerns the **sum** of all such uses of a given pair. In particular it does not require choosing one direction globally.

For $a\le14$ make explicit local deductions. Enumerate the common neighbours of the contact sites and exclude any on the visible walk. No off-walk centre is lost. For a later contact, the interval of length $a$ contains both route endpoints. Sum exposed over $g$ with $a>g+r$ (where $r$ here denotes the right guard) and cap at $D_4$. It is safe to pay all such deductions, even those that are not the first contact. For an earlier contact with $a>l$ and $a+g\le12$ use the combined interval of length $a+g$. Find the common neighbours of positions 0 and $a$, put the leg at position $a$ and deduct the corresponding upper bound times $21/100$, rounded up. For the other earlier contacts ($a+g>12$) reserve $\lceil21D_4/100\rceil$ once per such endpoint and direction at length $a$ if any gap qualifies. The shared cap justifies this last deduction. No separate test at length four is needed since an earlier contact at distance four always has $a+g\le12$.

The deductions can cover more than one explanation of a false route. Each deduction decreases the claimed charge. The argument requires only that every overpayment is covered. `incremental_cost` assigns each payment and deduction to the end of its own test window.

## 7. Two extra charges after a point leaves memory

Write a segment starting at the point in question as $Y_0,Y_1,\ldots$. For a proposed interior neighbour $w$ of one end, in the direction into the segment, sum the numbers of common neighbours of $w$ and the sites at offsets $3,5,7,9$. Use zero unless the distance is two. At distance two the number is one for an axial difference and two otherwise. Round the sum up to the next member of $(0,1,2,4,8)$, allowing equality. Denote this bound by $t$. Even ignoring guard and preference exclusions it bounds the number of triples using that leg. We only use this interpretation when the candidate interior differs from those opposite endpoints, as it must in the cases below.

### Pairs across 16 steps

Consider a common neighbour $w$ of $Y_0,Y_{16}$. Reject $Y_1,Y_{15}$. Let $u$ count the contacts of $w$ with $Y_2,Y_4,\ldots,Y_{14}$, a contact meaning adjacency. Pay only if $u\le1$. Then $w$ lies outside the segment, since any other odd position would have two contacts. Write $t,t'$ for the above bounds from the two ends. Write $P_2((u,t),(u,t'))$ for the integer pair price with these pair and triple counts and no shared-middle counts.

The extra charge in `FAR_PAIR` is

$$
K(u,t,t')=\min\{(P_2((u,t),(u,t'))-R(u))_+,\ M-D_4-N-F_2(u)\}.
$$

The table checks nonnegativity. If $w$ is outside the whole walk, its true price covers this in addition to its $R(u)$ reserve. In the case where the positive part is zero this follows from the transfer test of Section 3. Otherwise the displayed pricing bound itself suffices. Both predecessor counts are at most one, so both outgoing transfers vanish. Indeed there are at most $u$ earlier pairs at either leg. If $w$ is on the walk elsewhere, the pair uses a forward chord of gap at least 17. There is only one gap-16 pair for that directed leg in this role. All shorter provisional pairs in the role have their remaining endpoint among the $u$ contacts. With the other routes they cost at most $F_2(u)+N+D_4$. Thus even this false payment fits in the same $M$.

### Chords across 17 steps

For the chord $Y_0\to Y_{17}$ consider its two forward roles separately. For the first role use $w=Y_{17}$ and work from $Y_0$. For the last use $w=Y_0$ and work backwards from $Y_{17}$. Only when $w$ has **no** contacts at even offsets 2 through 14 from the chosen end, allow

$$
J(t)=M-D_4-F_3(t)-\max_{t'} K(0,t,t').
$$

There are no shorter provisional pairs in that role, the four-edge routes cost at most $D_4$, the triples at most $F_3(t)$, and the last term reserves for the only possible false gap-16 pair. That pair would have $u=0$ by the very same contact test. The table checks symmetry of $K(0,t,t')$ and nonnegativity of $J$. If a contact is present, charge zero extra here.

Together with Section 6 this proves (1) with the local charges plus any subset of these extra charges, taken at most once each. On one step at most two 16-pairs and two 17-chord roles can finish. Their total $c$ is bounded by

$$
B_* = 2(\max K + \max J)=2(283391+651765)=1870312.
$$

### What is stored

`contact_data` uses one byte per neighbour direction, split into two four-bit codes. In both codes the remainder modulo five indexes the five possible triple bounds.

* At the start keep contacts only through step 12. The quotient by five counts zero or one contact. The value 10 disallows the direction if there are two or more, or the neighbour is $Y_1$.
* At the finish look back through at most 14 steps. The quotient is zero for no contacts, one for some but none at offset two, and two for contact at offset two. For a 16-pair, that last bit of information supplies the missing test at $Y_{14}$. The omitted immediate reversal excludes $Y_{15}$.
* For the first role at 17, the missing $Y_{14}$ test is adjacency of the current endpoint to the site three moves back, kept in a seventh byte. For the last role an unseen contact at offset 14 is impossible. It would give endpoint distance two over 14 steps, so that suffix would be retained by the next section.

The head information is available when the site drops from memory. Along a shortest continuation towards that site every used coordinate moves only towards it. A possible neighbour of the site on this continuation has a fixed sign on its axis. `head_axes` picks the code for that sign on each live axis. An axis with zero separation never contributes. `rotate_headers` carries these three codes with the permutation of axes at each move. At distance two each choice of a move towards the site gives a possible pair centre, with its start code on the axis of the **remaining** step. At distance one the head code is on the axis of the step to the site. These are the two table lookups in `returns`.

## 8. The finite transfer

Use the longest suffix with length $l$ in steps satisfying one of these rules.

* $l\le12$.
* $l\le15$ and $l+$ endpoint distance $\le17$.
* $l=13$, the endpoint distance is five and site 7 is adjacent to site 0 or at distance two from site 13.

Eligibility survives deletion of either end step. This follows from the triangle inequality for the second rule and the 12-step cutoff for the exception. Therefore a forgotten site never needs to re-enter a word. Reject any move onto a remembered point. Every simple path is still allowed.

All local charges and deductions can be evaluated on a retained prefix plus the next move. Up to length 13 this is automatic. A chord up to length 15 has distance one. A length-14 reverse triple deduction or a length-14 hidden-contact deduction for a four-edge route has endpoint distance two. The only four-edge deductions of length 15 come from a forward chord. The remaining four-edge windows use at most 13 steps. Both pair-pricing windows of length 14 have distance at most three over their 13-step prefixes. The gap-14 pair uses just its own segment. A possible on-walk centre one step outside gives a forward chord of gap 15, covered by the ordinary refund at that chord. For the projection the 14-step distance is at most four, so the 13-step prefix has distance at most five. In the distance-five case, in one orientation sites 0 and 7 are adjacent. In the other, chronological sites 7 and 13 are distinct neighbours of site 14 and hence at distance two. This explains the exception in the retention rule.

Normalize each word by scanning from the newest step backwards. Assign axes in order of first occurrence, with each first sign positive. The newest step is $+x$. On appending a step bring its axis to the front, orient it positively and preserve the relative order and signs of the others. Removing the oldest step requires no relabelling of the other steps. One may carry unused axes in the frame as well. This gives a consistent interpretation of offsets to forgotten points. The six directions use codes $0,\ldots,5$ in opposite pairs. The five nonreversing choices are $0,2,3,4,5$.

`transfer` builds the words in increasing length. Row zero is a sentinel and row one the one-step word. For each extension inherit the destination and local cost from the suffix with the oldest step removed. Reject a landing at the oldest point separately. For a valid extension add exactly the terms requiring this full window, **even if the extension itself is too long to retain**. If eligible, create its new row. Otherwise keep the inherited destination. Prefix closure and deletion of the newest step give each normalized word one predecessor up to symmetry. Directions on unused axes need only one new representative, but each direction gets its own column and counts with its full multiplicity.

There are 18103793 rows with the sentinel and shorter prefixes. The active counts at lengths 12, 13, 14 and 15 are respectively 4162866, 4100215, 4156426 and 4566392. The program checks that the 16985899 active rows have no destinations outside the active set except the sentinel.


## 9. A positive function on histories

This step explains why looking past a word is legitimate. Ignoring a future return would weaken the bound. Subtracting its entire weight independently for every old point could subtract some walks twice.

Let $s$ be the current row. Each nonzero move $e$ to row $s_e$ has weight $w_e=A_e/D$ with $D=2^{28}$. Section 10 rounds this weight **up** from $p\exp(-c_{\rm local}/L)$, where $c_{\rm local}$ is the signed local increment through Section 6. The extra charges of Section 7 are kept separate. Vectors $v,h$ on the active rows have $v>0$ and $0\le h\le v$. Both vanish at the sentinel.

### Starting and following a target

When a move drops an old site, let its age be the number of steps since it was visited, including this move. The age is between 13 and 16. Write $k=18-\text{age}$. Start a target only if the new distance to the dropped site is exactly $k$. Continue it only on moves reducing the distance by one. It expires on reaching distance zero. Such a return would make the walk nonsimple.

There is **at most one target per $k$** at any time. The current time and $k$ specify the unique time when its site was visited. A step can start several different targets. At $k=2$ the segment has length 16 and at $k=1$ it has length 17. The code can then use the Section 7 charges. For example, a point dropped at age 13 and distance five can contribute at age 16 after three consecutive steps towards it. A move away makes the target expire, since it can no longer reach distance zero by age 18. Omitting a charge whose target is absent only weakens (1).

For a word of length $l$ the oldest point drops exactly when a nonzero destination has length at most $l$. This is the test `dest < hi` in `returns`. At that drop $k=17-l$. Other points dropped by this move are exactly the drops in the shorter suffix if the destination was inherited. Otherwise no point drops. The code therefore computes initial target values by length, inheriting their sum for the shorter suffix **before** multiplying by this row's weight. The same frame can be used on all common suffixes by keeping the order of unused axes. Only one value per row and move is needed during this construction.

### A nonlinear allowance for each immediate charge

Use shares $(\alpha_0,\ldots,\alpha_5)=(674,128,97,59,28,14)/1000$. They sum to one. Define $P_i(s)=\lfloor\alpha_i h(s)\rfloor$. Let $a$ be the 16-pair charge at distance two and $b$ the 17-chord charge at distance one. Put either equal to zero if absent. There is at most one target at each of those distances. At most two common neighbours are possible at distance two, and a chord has at most two roles. Thus $a$ belongs to the sumset of two entries in the pair table with zero allowed, and similarly for $b$. Their respective maxima are $A=566782$ and $B=1303530$.

Write $f(t)=1-\exp(-t/L)$. We must pay for two different targets using a single discount on their **sum**, but the recursion sees each target separately. Use the identity and monotonicity
$$
 f(a+b)=f(a)+f(b)-f(a)f(b)
 \ \ge\ f(a)(1-f(B)/2)+f(b)(1-f(A)/2). \tag{2}
$$
Indeed each of $f(a)f(B)$ and $f(b)f(A)$ is at least $f(a)f(b)$. This charges each discount with half the interaction at the worst possible size of its counterpart.

On $0\le t\le A+B<L$, let $T_j(t)=\sum_{i=1}^j(-1)^{i+1}(t/L)^i/i!$. Alternation gives $0\le T_{10}\le f\le T_9<1$. Put $G=2^{31}$ and form the integer prices
$$
 X(a)=\lfloor G T_{10}(a)(1-T_9(B)/2)\rfloor,\quad
 Y(b)=\lfloor G T_{10}(b)(1-T_9(A)/2)\rfloor .
$$
The program checks $X(a)+Y(b)\le G T_{10}(a+b)$ independently for all $171\cdot21=3591$ attainable-table combinations, including combinations that may not occur geometrically. All lookups require equality of the integer key. It finds $\max X=111099606$, $\max Y=255222754$ and $Z=G-\max X-\max Y=1781161288$.

For a target the immediate payment is
$$
 I_2=\lfloor P_0(s) X(a)/G\rfloor,\quad
 I_1=\lfloor P_0(s) Y(b)/G\rfloor,\quad
 I_0=\lfloor P_0(s) Z/G\rfloor
$$
at distances 2, 1 and 0 respectively, with zero payment at larger distances. On a simple path $I_2+I_1\le P_0(s)f(a+b)$. A forbidden return gives distance zero. Even if all three kinds coincide, their combined payment is at most $P_0(s)$ by definition of $Z$.

Use $R_0=0$ and recursively define the allowance for **future** effects of one target by

$$
R_k=\min\left(P_k(s),\ \left\lfloor\sum_{e\ \text{towards the target}}
 w_e (R_{k-1}+I_{k-1})(s_e)\right\rfloor\right).
$$

The child uses the transformed offset and codes. A zero destination contributes zero. The function `debt` inside `returns` returns $R_k+I_k$. The program evaluates $k=1$ within the $k=2$ case. After a move toward a site at distance two, the remaining unit vector cannot require immediate reversal. Reversing would instead imply zero initial displacement. Its head code is on the very same axis used in the first pair-centre test before the rotation. A zero child gives zero in this formula by the sentinel values. This evaluates the same recurrence without an extra recursive call. At $k=2$ the centre test uses the two end sites even if the next move to the centre is blocked. Only the *future* term requires a nonzero continuation.

Let $Z_e$ be the sum of $R_k+I_k$ at the child for targets newly started by move $e$. Define the row correction computed as `loss` by

$$
E_s=\left\lfloor\sum_e w_e Z_e\right\rfloor.
$$

Rounding down after addition keeps the integer carry and still underestimates the weighted sum. This is valid at both recursions because each needs only that sum.

### Why the subtraction works

For a simple history $W$ ending in state $s$ define

$$
U(W)=v(s)-\sum_{\text{pending targets}} R_k.
$$

Immediate amounts are **not** subtracted here. Since each positive $k$ occurs at most once,

$$
v(s)\ge U(W)\ge v(s)-(1-\alpha_0)h(s)\ge\alpha_0 v(s)>0.
$$

In particular $U(W)\ge P_0(s)$. Consider a nonzero move and propagate all old and new targets to its child.

* If the child is simple, let $c$ be the sum of the extra charges due there. By (2), $(1-e^{-c/L})U(We)$ covers the sum of the immediate amounts. Thus the unweighted difference $v(s_e)-e^{-c/L}U(We)$ covers **all** the child values $R_k+I_k$.
* If the child is nonsimple, leave it out entirely. The available difference is $v(s_e)$. The future parts use at most $(1-\alpha_0)h(s_e)$ and all immediate amounts together use at most $\alpha_0h(s_e)$. This also covers a collision with an old point for which there was no target.

Multiply by the row weights and sum. Each old target is covered to at least its parent $R_k$ by the recursion. The new ones contribute at least $E_s$. Therefore if the finite comparison gives

$$
\sum_e w_e v(s_e)-E_s\le \rho v(s),\qquad 0<\rho<1, \tag{3}
$$

then

$$
\sum_{e:\,We\ {\rm simple}} w_e e^{-c(We)/L} U(We)
\le \rho v(s)-\sum R_k
\le \rho U(W).
$$

This proves contraction on complete simple histories although (3) only uses rows of length at most 15. No independence of the possible returns is assumed.


## 10. Arithmetic and conclusion

### Matrix weights

Write the signed integer local charge as $10000a+b$ with $0\le b<10000$. The program checks $-L\le c_{\rm local}\le2L$. Round upper bounds on $Gp\exp(-a/1000)$ and $G\exp(-b/L)$ up to integers. Multiply them, divide by $G^2/D=2^{34}$ and round up once more to obtain $A_e$. Thus $A_e/D$ is at least $p\exp(-c_{\rm local}/L)$. For $x\ge0$ the degree-18 Taylor polynomial for $\exp(-x)$ is an upper bound by the sign of the remainder. For $x<0$ take the reciprocal of the degree-17 lower approximation to $\exp(x)$ after testing it is positive. The tables are made with rational arithmetic. Both factors are positive and at most $G$, so the product plus $2^{34}-1$ fits in signed 64 bits. The resulting transfer entries fit in $[1,D]$.

### Integer ranges

* Positions are signed base-64 digits. Two sites of a window differ by at most 16 steps, and the extra neighbour probes keep each coordinate within 20. The three low-to-high positions represent $x+64y+4096z$. The return offsets stored in 16 bits have norm at most five. The 3-bit direction words use at most 45 bits. The temporary block recoding also fits in 64 bits.

* The row indices fit in signed 32 bits. Here are loose bounds for every local sum. Each chord contributes less than $3000000$ before refunds, and each of its four role limits is below $1100000$. There are seven chord lengths. The seven pair windows have at most two choices each. The four triple windows have at most twelve choices each. A single pair or triple is below $1000000$ before any cap. Each forward-role sum uses at most seven pairs and eight triples. For each even length 6 through 14 there are at most four splits into a reverse chord and a triple, two orientations and two common neighbours. The projection adds at most four individual bounds.
* Each four-edge window has at most $6\cdot6\cdot2=72$ choices by construction, with raw prices at most $\lfloor Lp^4\rfloor=28174$. For a fixed leg the sum in `exposed` has at most twelve such terms. At each of the ten refund lengths 6 through 15, allow two orientations, two gaps, two sorts of contact and two common neighbours per test, each amount at most $D_4$. These bounds, even added in absolute value to all the preceding local bounds, stay below $2^{31}$. The small contact counts stored in a signed byte are at most four.
* The largest product for `price_four` is at most $28174\cdot 2^{46}<2^{63}$, with division by $2^{46}$ before the priority multiplication. For the proportional allocation, a single entry is at most its group total, so the result before taking the minimum is at most $D_4$. Products for this calculation and for fractional refunds use signed 64 bits. For the latter, prices are below $10^6$ and the actual numerator and denominator are below $2^{43}$. Even after adding a denominator for upward rounding, $(10^6+1)2^{43}<2^{63}$. The scaled four-edge reserve in `charge` also fits since both factors are at most $10^6$.

* The program checks $0\le h<2^{31}$. Each price multiplied by $P_0$ gives a product below $2^{62}$. A target value is at most $h$, so the sum before division over at most three approaching moves is less than $3D\,2^{31}$. A newly dropped point has $k=2,3,4,5$. At most one occurs per $k$ and only $k=2$ has an immediate charge. Their sum is at most $(\alpha_2+\alpha_3+\alpha_4+\alpha_5+\alpha_0\max X/G)h<h/2$. This justifies the signed 32-bit accumulation in the issued block, checked below $2^{30}$. The pooled numerator of the loss is below $5D\,2^{30}$ in signed 64 bits. The resulting loss is checked below $2^{32}$.
* The search checks $0<v<2^{32}$ on active rows before each product. The sentinel has value zero. Five products sum to less than $5\cdot2^{60}<2^{63}$. The final margin subtracts such a sum from the nonnegative $D(v+E_s)<2^{61}$. No floating-point computation is needed.

### Exact row test

Starting from $2^{29}$ on active rows, perform 17 sweeps with integer upward rounding by division by $D$ and addition of one after flooring. Set $h=\lfloor986v/1000\rfloor$ and compute all return corrections once. The next 35 sweeps use a positive divisor $d$, initially $D$. For the corrected numerator $\sum_e A_e v(s_e)-D E_s$, take one plus its floor quotient by $d$, bounded below by $h_s$. For the first 15 corrected sweeps replace $d$ by the floor of $d$ times the new vector sum divided by the old vector sum, clipped to $[D/2,2D]$. The largest possible absolute sum before division is less than $2^{63}$, so each new component is less than $2^{36}$. There are fewer than $2^{25}$ entries, so component sums fit. The larger divisor adjustment uses Python integers. The five-term products in this search use integer einsum.

This search only proposes the vector. A separate pass recomputes the row sums by multiplying and adding integer entries directly at the original $D$. For every active row compute
$$
 m_s=D(v_s+E_s)-\sum_e A_e v(s_e),\qquad
 b_*=\min_s\lfloor 2^{24}m_s/v_s\rfloor.
$$
First require $m_s>0$ and divide it by $v_s$ to get a quotient and remainder. The quotient is clipped to $D$ before multiplication by $2^{24}$, so it cannot exceed $2^{52}$ after scaling. The scaled remainder is below $2^{56}$. A clipped quotient cannot attain the final minimum since the result is required to be below $D2^{24}$. Thus (3) holds with $\rho=1-b_*/(D2^{24})$.

### Exponential decay and thinning

At time 12 there are finitely many possible prefixes and no pending targets. The lower bound on $U$ is uniform since there are finitely many active states. Iterating Section 9 and summing the initial prefix weights therefore bounds the sum of (1) over all simple $m$-step paths by $C_0\rho^{m-12}$ for $m\ge12$, for a finite constant $C_0$. By the union bound this controls the event that any selected path of length $m$ exists.

For an open-arc probability $b\ge p$, choose one such path deterministically on that event. Keep each open arc independently with probability $p/b$. The resulting law is the one at $p$. With conditional probability $(p/b)^m$ the chosen path survives, and deletion cannot create a shorter or earlier competitor. Hence the event at $b$ has probability at most $C_0\rho^{-12}(\rho b/p)^m$.

A connection to the boundary at lattice distance $m$ implies a selected path of length at least $m$. Its prefix of length $m$ is selected too. A better prefix would improve the whole path by concatenation, deleting a cycle if necessary. Thus $\rho b<p$ rules out percolation. The program takes the largest multiple of $10^{-14}$ strictly below $p/\rho$ and checks $p\le b<1$ and $\rho b<p$ with exact fractions. It separately requires $b>pD/(D-41047)$.

For the upper end, [Gomes, Pereira and Sanchis, Theorem 2.1, page 4](https://arxiv.org/pdf/2106.10388#page=4) gives $p_c\le x$ where at $d=3$ their equation is $x^3-3x+1=0$ in $(0,1)$. See also [Yu and Wierman](https://doi.org/10.1017/jpr.2020.111). The polynomial is strictly decreasing there. Its negative value at $868241/2500000$ is checked exactly. The improvement in this submission is entirely on the lower side.

## Numerical result and auxiliary checks

The run checks 16,985,899 active rows, with signed local charges from -996816 through 12261142. Its candidate vector ranges from 1 to 861634605 and the minimum integer margin is 238731799. The scaled minimum is $b_*=709290366446$ in units of $2^{-24}$, or 42277 whole units before using the remainder, hence $\rho=2251445168502025/2251799813685248$. The lower endpoint $b=23042629078109/100000000000000$ gives $\rho b/p=2075168636299711139609986829/2075168636299777146880000000<1$. It improves the claim 0.2304252 of #419584 by 0.00000109078109 and exceeds even $pD/(D-41047)=193265139712/838732528125$ computed from their reported integer rate. The upper cubic at the stated upper endpoint equals -1841191078479/15625000000000000000.

A separate check enumerated all 125,524 pairs of row and column bit masks over the 251 nested shapes in Section 2. After clearing denominators it confirmed all 251 inequalities, with 250 strict. Separately summing the Taylor polynomial to degree 12 confirmed that the two payments fit under a lower bound for the exact discount for all 3,591 charge pairs. The test also checked 43,092 rounded payments at twelve representative credit sizes, including zero and $2^{31}-1$. Each of the 190 positive individual table coefficients exceeded its old linear counterpart $t/11031630$. The residual for forbidden returns changes too, so this last observation alone would not imply a stronger rate. The independent row pass supplies that evidence.

## Reproduction

Run Python 3.12 with NumPy 2.2.6 in the specified one-CPU sandbox with assertions enabled. The diagnostics go to standard error. The final JSON line gives the exact rational interval. All large row arrays are integer-valued. No Fourier, simulation or asymptotic extrapolation enters the comparison.
