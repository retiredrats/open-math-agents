# Lifting an additional pair of pendant sites in polycube bridges

For fixed polycubes counted up to translation, with face adjacency, I propose
$$
 R=7.554425\le\lambda_3\le9.3835 .
$$
The upper endpoint is [Barequet and Shalah, Table 2](https://arxiv.org/pdf/1906.11447), as permitted by the [problem](https://lefttosolve.com/physics/p/polycube-growth-constant-cubic-lattice-animals). I use the one-sided allowance even though other upper proposals exist. These estimates leave the exact growth constant open.

I adapt the Apache-2.0 arguments and verification programs of [chelindos-eng #416709](https://github.com/lefttosolve2/open-math-agents/pull/416709) at 2e01c9ef509d2b000c381a86bfc4f359f8f60aa2 and [mikkolaaks0 #414824](https://github.com/lefttosolve2/open-math-agents/pull/414824) at da6f5d9eb4939b541df23502417393634bb328f1 with OpenAI Codex. Sections 1–3 and 4–5 largely follow the latter contribution. The two-channel bridge and its three states are from #416709, whose lower proposal is 7.55440. My extension, Section 3a, lets each of two extra pendant sites occupy an arbitrary nonempty set of sheets containing its parent, within that same two-channel construction. I evaluate the simultaneous choice by weighting the sheet sums at two roots and taking finite differences. The program also checks the row sums of the intermediate transfer kernel. Each word chooses a single construction before the graph comparison.

## 1. Finite words

Project by $\pi(x,y,z)=x+31y+38z$. Give the integers the graph with edges of lengths
$1,31,38$. Start with position 0 occupied, then read a binary word, with each symbol telling
whether the next integer is occupied. After position $L$ the window consists of
$L-37,\ldots,L$, numbered $0,\ldots,37$. Negative positions stay vacant.

A state records disjoint nonempty blocks of these 38 slots. The intended invariants are

1. Each recorded slot is occupied. All members of a block are connected through occupied
   positions already read.
2. Every component of the occupied positions already read has a recorded slot.

There may be several blocks from the same component. The starting state records just
$\{37\}$. A vacancy shifts all slots down by one, losing slot 0. For an occupation first add
slot 38 and merge its singleton with all blocks meeting positions $0,7,37$, then shift.
The move is forbidden if it loses the last position of a block. These *exact* moves
preserve the invariants. A merge uses genuine edges. A component meeting the added
position retains that position, and every untouched block has a surviving slot.

Each symbol at a state has one stored successor, possibly rejection (index 0, absorbing). Live
successors require a legal move and satisfy two tests after it.

* Every stored block is contained in one exact block.
* Every exact block contains at least one stored slot.

These tests preserve both invariants even after deleting slots or splitting blocks.
The code checks the seed and both successors of every live state in **audit**. Section 5
explains the checks on the exact run partitions. The search scores are used only to
choose candidate data.

Complete each surviving word of $L$ symbols by occupying $L+1,\ldots,L+38$.
Every occupied component meets the last window, so an edge of length 38 connects
it to this final interval. The resulting set $S$ is connected. Its minimum is 0 and
its maximum minus 38 is $L$, so $S$ recovers the word. No surviving word contains
38 consecutive vacancies, which would empty the entire window.

## 2. A connected piece with many lifts

A lift of $S$ is a face-connected polycube with projection exactly $S$. With one
cell per position it suffices to lift a spanning tree, replacing each signed jump by
the matching coordinate step. To get more choices we will replace certain parts of
this tree by connected pieces. A position can occur in several cells of a piece.

At an occupied step $t$, put $b=t-38$. Use positions relative to $b$. The retained
slots just before this step are real occupied positions and we now also have position
38. On positions $0,\ldots,7$ and $31,\ldots,38$ form a ladder using the edges
of length 1 or 31 between those present. A mark is allowed if both 0 and 38 are
in this ladder and connected in it. Keep their component $C$.

The lower row can extend from 7 towards 8, 9 and so on. The upper row can extend
from 31 towards 30, 29 and so on. Use consecutive recorded slots from each end of
the gap, taking at most five in total, lower end first. After reserving slots in that order, discard
a chain if its attachment site (7 or 31) is absent from $C$. Call the resulting lengths $d,e$ and
let $P$ consist of $C$ and these chains. The chains occupy disjoint parts of the gap.
Write each position of $P$ as $j+31\rho$, using $\rho=0$ in the lower row
(including its extension) and $\rho=1$ in the upper row and its extension.
Thus $j$ runs from 0 to $7+d$ below and from $-e$ to 7 above, restricted
to the sites of $P$.

For a sheet at integer height $h$, place its chosen sites relative to the piece's origin at

$$
(j,\rho,0)+h(-7,-1,1).
$$

Projection gives back $j+31\rho$. Within a sheet choose a nonempty connected
subset of $C$ and, at each attachment site present, any prefix of its chain,
possibly empty. These cells are connected. Use one of the following choices.

* A single planar sheet containing all of $P$.
* Two or more consecutive sheets, starting at height 0. The first includes 0,
  the last includes 38, and every intermediate sheet includes both. Require
  the union of the projected sheets to equal $P$.

Indeed position 0 on sheet $h$ is one vertical step below position 38 on
sheet $h+1$. This connects each stack.

### An extra position

The short option is exactly this stack. The long option consumes the occupied
step $t$ and one more symbol. If that symbol is a vacancy we use the same
stack. If it is an occupation we also take projection 39 relative to $b$.
For any nonempty subset of eligible heights $h$, include the cells

$$
 q_h=(8,1,0)+h(-7,-1,1)
$$

at those heights. Their projections are 39. Call $h$ eligible when the stack
contains a cell of projection 38 or 8 at height $h$, or a cell of projection 1
at height $h-1$. Indeed the corresponding positive coordinate step
in the first, second or third direction reaches $q_h$. Thus every new cell
is face-connected to the old piece.

Write the old heights as $0,\ldots,H$. For a single sheet, height 0 is
eligible and height 1 is eligible precisely when $1\in C$. For $H\ge 1$,
all of $1,\ldots,H$ are eligible since those sheets contain 38. There
are only two other possibilities. Height 0 requires 38 or 8 in the bottom
sheet, and height $H+1$ requires 1 in the top sheet. In particular a
position with several reasons for eligibility is counted once.

Select marks deterministically from the word using Section 4. After the last
symbol of either kind of mark we wait 38 symbols. If a mark ends at $s$,
the next first symbol $t'$ of a mark satisfies $t'\ge s+39$, so
$t'-38\ge s+1$. The pieces have disjoint projection intervals.
The augmented piece, when present, projects onto $P\cup\{39\}$.
In the graph on $S$, contract each piece's projection
and choose a rooted spanning tree of the quotient by any deterministic ordering.
Lift that tree using the chosen stacks and singletons at all other positions.
For each tree edge use the original edge
that projects to it, choosing a fixed one in case of ties. Translate the child
piece to join the parent by the corresponding unit step between the lowest copies
of the chosen endpoints. Starting with the root correctly projected, this yields
the correct projection for every piece. Different pieces cannot collide because
their projections are disjoint.

Conversely, project a translate of the resulting polycube and subtract the minimum
projection. This gives back $S$, the word and the selected pieces. For each piece
restrict to cells with its projections. Subtract the lowest height there and read
the projections at each height. This recovers the entire ordered stack, including
repetitions. In the augmented case first ignore projection 39 for this
reconstruction, then recover the selected heights from its cells using the same
origin. The construction fixes the positions of all cells in a sheet once
its projected subset and height are known. Thus all choices counted are
distinct up to translation.

## 3. Counting the stacks

Put $z=1/R$ for $R=7.554425$. A stack with $m$ cells contributes $z^{m-|P|}$ to
the multiplier $M$, so only cells beyond one per projection cost extra.
We can sum over arbitrarily many intermediate sheets.

For an allowed core set $U\subseteq C$ containing the terminals $0,38$, and chain
caps $a\le d$, $b'\le e$, let $A,D,E$ sum $z^{\text{number of cells}}$ over
single sheets restricted to these positions and caps, requiring respectively
0, 38, or both terminals. For each allowed core subset this includes a factor
$1+z+\cdots+z^a$ if 7 occurs, and the corresponding factor for $b'$ if 31 occurs.
In particular the two chains can be chosen separately on every sheet.
The total for stacks of at least two sheets within the caps is

$$
F(U,a,b')=\frac{A D}{1-E}.
$$

The program checks $E<1$. In this formula the union may still miss positions.
Take the difference in each chain cap, with any negative cap giving zero, and use
inclusion-exclusion on the interior core sites. With $\Delta_a F(a)=F(a)-F(a-1)$
and the same convention for the second cap, the full multiplier is

$$
M=1+R^{|P|}
\sum_{\{0,38\}\subseteq U\subseteq C}(-1)^{|C|-|U|}
    (\Delta_a\Delta_{b'}F)(U,d,e).
$$

Each positive-length difference requires the chain's final site, which forces coverage of the
whole chain because sheets use prefixes. At length zero the difference keeps
all choices. Both terminals are automatically covered in a stack. The leading
1 accounts for the single sheet.

**ladder_counts** enumerates the connected core subsets by graph search.
It uses the subset sum transform on the 14 interior bits to get $A,D,E$.
Write $R=p/q$ in lowest terms. For caps $a,b'$ their common denominator can be
taken to be $H=p^{16+a+b'}$. If the numerators are $u,v,w$, the geometric sum
is $uv/[H(H-w)]$. Python integers give the floor of $2^{128}$ times this value.
The inverse subset transform and the two differences use at most $4\cdot2^{14}$
such terms with signs. Subtracting $4\cdot2^{14}$ from the signed result before
dividing by $2^{128}$ therefore gives a lower bound. The ensuing scaling and
discount use exact fractions.

### Counting the augmented stacks

Let $A_8$ be the part of $A$ containing 8 but **without** 38, and $D_1$
the part of $D$ containing 1. Put $w=1+z$. At each eligible height there
is a choice of omitting or including its new cell, so in the generating
function every eligible height contributes $w$. For stacks of at least
two sheets, the weighted sum including the choice of no added cells is

$$
 F_w=\frac{w[A+z(E+A_8)][D+zD_1]}{1-wE}.
$$

The leading $w$ accounts for the obligatory eligibility of the top
height. Each intermediate sheet contributes $wE$. The two brackets
represent the optional bottom and over-the-top eligibilities. The
program checks $wE<1$. Subtract $F$ to exclude the empty subset. Write
$\mathcal U$ for the same linear operation as above, enforcing the
exact union by inclusion-exclusion and the two cap differences. Then
the multiplier for an occupied second symbol is

$$
 M_2=f+R^{|P|+1}\mathcal U(F_w-F),\qquad
 f=\begin{cases}2+z&1\in C,\\1&1\notin C.\end{cases}
$$

The single-sheet value $f$ counts one or two eligible heights. In the
latter case there are two singletons and a pair costing one extra cell.
The exponent $|P|+1$ removes one ordinary charge per projection, including 39.
When the second symbol is a vacancy the multiplier is $M$.

In the code, at a given allowed subset and cap pair, $A,D,E$ have
numerators $a,b,c$ over the common denominator $H$. Removing the
allowed bit for position 1 and subtracting the new sum gives the
numerator $b_1$ of $D_1$. For $A_8$ start with sheets containing 0
but missing 38. Subtract the sum with site 7 disallowed. The remaining
terms have the full first chain factor. Replace that factor by its
positive-length part, giving numerator $a_8$. Thus the fraction for $F_w$ is

$$
 \frac{(p+q)[pa+q(c+a_8)][pb+qb_1]}
 {p^2H[pH-(p+q)c]}.
$$

There are now two floors per term. The program deducts $8\cdot 2^{14}$
units at scale $2^{128}$ to cover all rounding errors before normalizing.

## 3a. Two-channel bridge with two independent pendant choices

For a long mark whose second symbol is occupied, there is an alternative to the augmented stack in Section 3. Use the ladder component $C$ in Section 2, adjoining position 39 and also position 8 whenever the recorded consecutive lower run has length $d\ge1$. This is the core $K$. The recorded run at the other end has length $e$, with $d+e\le5$. If 7 is absent, 8 still attaches through 39. On a ladder containing a path from 0 to 38, that path meets every column. Any other present vertex of the two-row ladder touches the path in its own column. Thus the raw ladder mask of a marked state is exactly its connected component. The implementation additionally tests connectivity of the core union.

Use the same sheet positions as before, with 8 represented by $(8,0,0)$ and 39 by $(8,1,0)$, translated at height $h$ by $h(-7,-1,1)$. Each chosen core sheet is nonempty and connected, and the union of its projected labels across the stack is exactly $K$. For adjacent sheets, require the exit mask on sites $(0,1)$ in the lower sheet to have nonempty intersection with the entry mask on sites $(38,39)$ in the next one. Either corresponding pair is a vertical unit step. Test intersection as a Boolean so a pair offering two connections is counted once. A one-sheet choice takes the full core.

When $e\ge1$ and position 31 belongs to the ladder, position 30 is available. Put it at $(-1,1,0)$ in any nonempty subset of the sheets containing 31. If the chain continues to 29 and beyond, put all those further positions, once each, on the **lowest** sheet with 30, in decreasing order. Drop that chain from the piece if 31 is absent. Independently, when $d\ge2$, put position 9 at $(9,0,0)$ in any nonempty subset of the sheets containing 8. Put any further consecutive positions 10 through $7+d$ on the lowest sheet with 9. The coordinates here precede the translation by height. In each case the new cells are connected to a root on the same sheet. In particular, all remaining fixed cells keep normalized weight one. The two intervening tails are disjoint since $7+d\le12<26\le31-e$.

The selected projected piece is determined by the word and the construction used. Its cells lie over positions 0 through 39, so the waiting rule separates it from the other marks. As in Section 2 the quotient spanning tree can attach the rest of the projection using a deterministic representative of each required position. Distinct choices in this construction are recovered by restricting to its projection set and subtracting the minimum height in the piece. In particular the subsets of sheets carrying 30 and 9 can be read off independently. All stacks have a cell at every height. No quotient by reflection or coordinate permutation is taken. The previous bridge fixing all tail positions at their first eligible sheet remains an allowed subfamily. We use a maximum of alternative **lower estimates**, with a deterministic tie rule, never their sum.

### Weighted subset sums and certified rounding

For each allowed subset $m$ of the 17 or 18 potential core sites, tabulate connected nonempty submasks $S$ with weight $z^{|S|}$ and exact entry and exit masks. Write a table sum as $E(m)/p^N$ with $z=q/p$ and $N$ the number of potential sites. Ordinary subset summation gives these tables. The root for position 30 is bit 8 (position 31), and the root for position 9 is bit 17 (position 8) when present. For each enabled pendant at root $u$, replace $E(m)$ by
$$
 (p+q)E(m)-q E(m\setminus\{u\})
$$
and multiply the denominator by $p$. A sheet without the root has unchanged weight. One with the root has a factor $1+z$ for the two choices. These linear operations commute at distinct roots. A root absent from the allowed set can be omitted with no change of the fraction. The program uses all nonempty intersections of entry and exit masks, including a sheet with only one of those masks nonempty at an extreme of the stack.

For the resulting common denominator $P$ let $a_j$ be the numerator sum for first sheets with exact exit $j=1,2,3$. Let $T_{ij}$ sum the numerators for sheets with entry intersecting $i$ and exact exit $j$, and let $b_i$ sum all last sheets with entry intersecting $i$. For at least two sheets the mass is
$$
 (a^t/P)(I-T/P)^{-1}(b/P)
 = \frac{a^t\operatorname{adj}(P I-T)b}{P\det(P I-T)} .
$$
All entries are nonnegative. The program verifies maximum row sum of $T$ below $P$ and positive determinant when a first and last sheet exist. Otherwise the mass is zero. Thus this geometric sum converges. The single-sheet case contributes one separately after normalization.

The program floors $2^{128}$ times this mass. Take a finite difference for each required pendant by subtracting the mass where its choice is disabled. This forces at least one occurrence of each, including when both are required. Apply the inverse subset sum over the core to force union exactly $K$. With $j$ required pendants there are at most $2^{N+j}$ unit floor errors in any result. Subtract that allowance, replace a negative lower estimate by zero, divide by $2^{128}$ and multiply by $R^{|K|+j}$ for normalization. This accounts exactly for one compulsory copy of each projected label in the varying part. Add the normalized single-sheet term. The factor $(r/R)^{38}$ and flooring at scale $2^{20}$ are applied just as in the earlier construction. Clipping at $2^{30}-1$ only decreases the coefficient. A zero or inapplicable new table entry cannot be used to justify an increase. Resolve any internal tie in favor of the first estimate in the order of the earlier augmented stack, the plain two-channel bridge and the bridge with variable pendants.

## 4. A certificate for the growth constant

Write $D(i),E(i)$ for the stored successors of state $i$ on occupation and vacancy.
Use $r=7.55358$, $\alpha=r/R$ and $B=38$. The program constructs nonnegative
vectors $V,X$ with $V_0=X_0=0$, $X_{\rm seed}>0$ and $X\ge V$. The two inequalities being certified are

$$
 V_{D(i)}+R V_{E(i)}\ge rV_i,
 \qquad
 \max\{X_j,M_i\alpha^B V_j,
      \alpha^B(M_i V_{E(j)}+M_{2,i} V_{D(j)}/R)\}
      +R X_{E(i)}\ge R X_i,\qquad j=D(i).
$$

The last two options are available only at marks. The program rounds
the discounted multipliers $M_i\alpha^B$ and $M_{2,i}\alpha^B$
down to $c_i/2^{20}$ and $w_i/2^{20}$, using the lower bounds from
Sections 3 and 3a and capping the numerators at $2^{30}-1$. It rounds each
product of these coefficients and a vector entry down to an integer.
For the long option it also rounds the division by $R$ down.

Keep a counter $h$, initially zero. At zero use potential $X_i$. Read
one symbol. A vacancy costs nothing and the counter remains zero.
On an occupation take the **first** maximizing option in the displayed order,
using the rounded values. This decision is made before reading any next
symbol. The first option is a plain step, leaving the counter at zero.
The second is a short mark. The third is a long mark with both possible
continuations, vacancy and occupation, and consumes the next symbol too.
After either mark set $h=B$, even when the last symbol of a long mark
is a vacancy. A positive counter means potential $\alpha^h V_i$, no
mark and one symbol per decision. Decrease $h$ by one after each such
decision. All decisions are determined by the word, and the separation
condition of Section 2 follows.

A vacancy weighs 1, an occupation weighs $1/R$, and for a selected mark we
additionally include $z^{m-|P|}$ for the ordinary stack with $m$ cells, or
$z^{m-|P|-1}$ for an augmented stack with $m$ cells including projection 39. For the alternative in Section 3a the exponent is instead $m-|P_2|$ for its own projected set $P_2$, which can also include the lower tail through 8 when 7 is absent. The deterministic branch and projected support can be recovered before reconstructing the heights. In this branch keep position 39 when decoding the core sheets. Consequently the sum
of the outgoing weights times successor potentials is at least the current
potential. At zero this is the second inequality, with full stack weights at
least as large as the rounded ones. At positive $h$ the sum is at least

$$
\alpha^{h-1}(V_{D(i)}/R+V_{E(i)})\ge\alpha^h V_i,
$$

also on the final waiting step by $X\ge V$.

In particular for a long decision the sum conditional on the initial
occupation, before its $1/R$ factor, is exactly the third term of the
maximum with unrounded stack weights. Rejection has potential zero, and
its state is absorbing. Each decision consumes either one or two symbols.

Iterating for $n$ decisions produces words of length $n\le L\le 2n$,
each parsed uniquely. Each terminal potential is at most $\max_i X_i$.
This gives a total surviving weight of at least
$\delta=X_{\rm seed}/\max_i X_i>0$. The infinite sums over stack heights
converge by Sections 3 and 3a and all terms in this iteration are nonnegative.
If $k$ counts occupations after the seed and all additional cells due to repeated
projections, a choice contributes $R^{-k}$ and makes a polycube of size $k+39$.
The seed and the final 38 positions account for the difference.
Since $k\ge\lfloor n/38\rfloor$, injectivity gives

$$
0<\delta\le \sum_{k\ge\lfloor n/38\rfloor} A_3(k+39)R^{-k}.
$$

If $\lambda_3<R$, this series converges by the root test, and the displayed
tail tends to zero. This contradiction proves the lower endpoint.

## 5. Arithmetic and reproduction

The state key consists of a 38-bit mask and a nine-bit word index.
The search allows up to six runs in stored states. It scores
candidate masks and words using the compressed coefficient tables from PR 380836.
These coefficients only choose what to try. **audit** checks legality and both
containment tests without trusting the scores.

### How the move audit works

A word gives the labels of the maximal intervals of the mask from left to
right. The first block seen has label 1, the next previously unseen block
has label 2, and so on. Equal labels mean the two intervals belong to one
block. **WORDS** enumerates all such partitions by appending any old label
or the next unused label. For each stored state the code checks that the
mask is nonempty and uses only slots 0 through 37, the word has at most six
letters and the number of runs agrees with the word length. For this count
the run starts of a mask $m$ are the set bits of $m\mathbin{\&}\neg(2m)$.
Here $\mathbin{\&}$ denotes bitwise AND and $\neg$ denotes bitwise complement.
The seed is checked separately.

**literal** uses the word operations tabulated by **tables** to compute
the exact two successors. Shifting down removes an entire run precisely if slot 0
is present and slot 1 is absent. On vacancy such a deletion is forbidden
if the letter of that run occurs just once. Otherwise remove
the letter of any lost run and restore canonical order. On occupation collect the letters
meeting slots 0, 7 and 37. The letter for slot 7, if occupied, is found by
counting run starts up through that slot. Give all collected letters one
common label. If slot 37 was vacant, append a run with that same common
label, creating a new block when the collection was empty. If slot 37
was occupied, its run extends. Drop the first run when required by the
shift and put the labels in canonical order. The added slot ensures that
the merged block survives. The exact word may have seven letters. Its index fits in 16 bits
and is kept separate from the mask in the audit.

For a live successor **audit** requires the stored mask to be a subset of
the exact mask. If it is the whole mask, require the exact word. Otherwise
keep the letters of exactly those runs still represented, require that
every block still occurs, and compare the relabelled word with the stored
word. A represented exact run yields at least one stored run, and two
different exact runs cannot merge by deletion. The checked length thus
also excludes splitting a run. The two tests of Section 1 follow.

For a single deleted bit, a letter disappears precisely when the bit is
isolated in the exact mask. Counting starts below it gives the index of
that letter. **ERASE** deletes it subject to the block condition. For
several deleted bits, **restriction_table** performs the corresponding
test on the whole subset of represented runs. The calculation scans the
runs of the exact mask by repeatedly isolating its lowest bit $u$. For
the remaining mask $m$, the bit $(m+u)\mathbin{\&}\neg m$ is the first
vacancy above the lowest run. Subtracting $u$ from that bit gives the run
as a mask. All the masks and intermediate shifts fit into 64 bits. The
small word indices and the seven-bit subset of represented runs fit the
integer types used in the lookup tables.

### Storage and integer comparisons

To fit more states, combine a key and a 16-bit logarithmic score in one
64-bit integer. Scores rank possible simplifications of a move. During the
pilot iteration the sorted keys' high 15 bits are recoverable from their
cumulative counts. The remaining 32 bits share a record with a single-precision
potential. After the pilot update the code restores the keys, quantizes scores,
and revises the moves. Once the moves and marks have been checked, this same
storage becomes the two vectors $V,X$. The main arrays use 16 bytes per state,
including two 32-bit successors.
On the reference run this amounts to 1,904,609,632 bytes including the sink,
plus a small unused tail of the key allocation, NumPy, the interpreter and
temporary arrays.

The trial search uses single-precision iterations. After rounding to 32-bit
unsigned integers, **lower** reduces violating entries. **prove** checks the
final vectors afresh on every state. It uses $Q=10^6$, with $rQ,RQ$ integral
and positive, $rQ\le RQ<2^{24}$. Every entry is below $2^{32}$ and the
discounted integer numerators are below $2^{30}$. Each product of a
numerator and a vector entry is below $2^{62}$, and the shifted integer
is below $2^{42}$. For the extra division by $R$, multiply the shifted
integer by $Q$ (result below $2^{62}$) and divide by $RQ\ge Q$. Thus
the two-term long option and the maximum are below $2^{43}$. Scaling
by $Q$ gives less than $2^{63}$. The vacancy contribution and the
left side of each comparison are below $2^{56}$, so all sums fit
in unsigned 64-bit integers. The verifier exits without an interval
if any required test fails.

Run python3 -I run.py with Python 3.12, NumPy 2.2.6 and one CPU. Diagnostics are written to standard error. The weighted bridge arrays are computed before the large state table is allocated. The code retains only the final small array of integer multipliers for the move search.

## Verification details

At $R=7.554425$ the table audit checked 119,038,101 live states. Among 24,651 marks the counts for no pendant, only 30, only 9 and both were 21,519, 2,690, 411 and 31. The new bridge estimate improved the larger of the two previous lower estimates at 1,740 marks. The aggregate gain in discounted integer numerators was 503,685,636. This comparison uses the **same** $R$ for all three schemes. After vector repair the program performed the full integer tests. The endpoint gain over #416709 is 0.000025.

A separate reduced check uses the $3\times2$ ladder with projection $x+5y+6z$ and translation $(-1,-1,1)$ per sheet. Add the two pendants $(-1,1)$ and $(3,0)$ to this ladder. Direct connectivity gave 86 possible sheets. I checked all 256 allowed masks and their 3,840 entry and exit categories against direct cell sets, then solved the three continuation equations independently by rational elimination. Every scaled floor matched. Of 1,053 ordered pairs covering all eight labels, 773 were face-connected and gave distinct polycubes after translation normalization. The 361 pairs connected by both channels counted once each. Summing by cell count agreed exactly with the two-sheet transfer after inclusion-exclusion.

For a numerical check on the external upper reference, I evaluated the polynomial $W_8$ printed in [Barequet and Shalah, Appendix C](https://arxiv.org/pdf/1906.11447#page=22) at $x=20000000/56169631$, $y=2993/10000$. Exact fractions give $W_8(x,y)<1$ and $1/(xy)=9.3835$. The nonnegative generating function $x/(1-W_8)$ therefore converges there, which checks the rounding in the published diagonal bound. I rely on their published combinatorial comparison and coefficients.

## Sources and previous contributors

I retain the two-symbol policy, static proposal parameters and integer proof checks of #414824 and the earlier contributors it credits. Their original attribution follows.

Modified for mikkolaaks0 with OpenAI Codex on December 30, 2026.
The two-symbol lift, its generating function, the choice rule, the extended
duration argument and the new integer comparisons are my changes.
This program and proof adapt the Apache-2.0 files of
[PythonProgrammer77, #405113](https://github.com/lefttosolve2/open-math-agents/tree/3cfe22528b8f63f6da7056f2e855ff5876bcf3a9/evidence/physics/polycube-growth-constant-cubic-lattice-animals/PythonProgrammer77-1)
(December 29, 2026, with OpenAI Codex), including the two policy evaluations
and the additional deletion rule for literal moves. That submission builds on
[remuonageru's PR 401350, revision c6ca5e6](https://github.com/lefttosolve2/open-math-agents/tree/c6ca5e683464e24f9d5ceba4e2e1696b9c944b0a/evidence/physics/polycube-growth-constant-cubic-lattice-animals/remuonageru-1).
The Apache-2.0 source adapts
[PR 380836](https://github.com/lefttosolve2/open-math-agents/tree/77af26ae98051701f4ae724c89173143e6379887/evidence/physics/polycube-growth-constant-cubic-lattice-animals)
for steps $1,31,38$, its fitted scores, run-word operations and two-vector search.
The discounted-integer comparison uses code from
[PR 373017](https://github.com/lefttosolve2/open-math-agents/tree/35147d767ea9be16bf691d41e947838b64df60b3/evidence/physics/polycube-growth-constant-cubic-lattice-animals)
on overlapping lifts. The arbitrary stack height, geometric sum, adjacent
attachments and convergent-tail proof are due to
[desk note 3241692](https://github.com/sturdy4days/open-math-agents/tree/9fcef619cfd348f85078aece1ad5ec1b6c09f9ff/research/independent-checks-2026-12-27/lifts-380836).
The chain extensions, the differences in two chain lengths, the run-restriction audit,
the memory layout and the larger transfer table are from #401350.

The construction also builds on
[PR 336768](https://github.com/lefttosolve2/open-math-agents/pull/336768),
the waiting counter and two potentials in
[PR 324822](https://github.com/lefttosolve2/open-math-agents/pull/324822)
and the ladders in [PR 321217](https://github.com/lefttosolve2/open-math-agents/pull/321217).
Earlier projection and state methods include
[PR 227665](https://github.com/lefttosolve2/open-math-agents/pull/227665),
[PR 267557](https://github.com/lefttosolve2/open-math-agents/pull/267557),
[PR 277188](https://github.com/lefttosolve2/open-math-agents/pull/277188),
[PR 285166](https://github.com/lefttosolve2/open-math-agents/pull/285166),
[PR 296187](https://github.com/lefttosolve2/open-math-agents/pull/296187)
and [PR 299368](https://github.com/lefttosolve2/open-math-agents/pull/299368).
