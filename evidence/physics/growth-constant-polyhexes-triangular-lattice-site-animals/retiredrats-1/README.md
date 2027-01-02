# A finite-horizon certificate for the growth of fixed polyhexes

For the [number of connected triangular-lattice site sets up to translation](https://lefttosolve.com/physics/p/growth-constant-polyhexes-triangular-lattice-site-animals), I propose a stronger lower bound. The higher end 5.9047 is the Vöge–Guttmann allowance. A stronger pending upper proposal is not used. The exact growth constant is unknown.

I adapt the Apache-2.0 program of [chelindos-eng #419296](https://github.com/lefttosolve2/open-math-agents/pull/419296) at 710195ef6940bc28018dfe4ae7c8cb708434b723 with OpenAI Codex. The geometric and machine-check sections adapt [mikkolaaks0 #415197](https://github.com/lefttosolve2/open-math-agents/pull/415197) at 3526f1cf1d0e886dcc1e3945b84e80ef46c0bec6. The proposal generator, mask compression, graph audit and trial vector of #419296 are retained. My change is to certify exceptional rows by considering all vacancy and occupation continuations for several decisions, with the option to stop at each child. After leaving the fast sieve these tests use unbounded integer arithmetic. A common monotone iterate ties together the different horizons without storing another full vector.

## Why the paths count animals

Take triangular lattice directions $\pm(1,0),\pm(0,1),\pm(-1,1)$ and put $w=26$. The map $(x,y)\mapsto x+wy$ sends the six directions to six distinct jumps $\pm1,\pm w,\pm(w-1)$. Every finite set of integers connected by these jumps, with minimum 0, yields a fixed polyhex. Choose a spanning tree deterministically and lift its edges from the origin, each by its unique direction. Different integers lift to distinct sites. Edges of the tree guarantee connectivity. Translation of the polyhex only translates its image, so subtracting the minimum projection recovers the integer set.

Start with 0 occupied. For each integer $t$ starting at 1 choose vacancy or occupation. The state before that decision has $w$ slots. A positive label at slot $j$ guarantees that the component named by the label has a neighbor at every future position in

$$
I_t(j)=\{t+j\}\cup\{t+j-1\mid j\ge1\}\cup\{t\mid j=w-1\}.
$$

Here a neighbor at a position means an already occupied site joined to that position by an allowed jump. Different positions may use different witnesses. Every occupied component must be represented. Distinct labels are allowed to name the same component. Neither an exact partition of components nor actual occupancy at each marked slot is required.

The seed has just slot $w-1$ marked, which gives precisely the promised positions adjacent to 0. On occupation join the new site to labels at slots $0,1,w-1$ if present. Each promises adjacency at $t$. Give their union and the new site a fresh parent. Every untouched label remains a distinct parent. On vacancy keep all labels as parents. Form the parent list **before** shifting. Shift down one slot and insert the new contact, if any, at the newest end. Every inherited contact still has its required witnesses.

For each nonrejecting edge the program verifies three conditions.

1. Each new mark is inherited from this shifted row, or fills an interior one-slot gap supported by equal parents on both sides before discards. At a gap $j$, the supports cover $t+j$ and $t+1+j$ at time $t+1$.
2. All occurrences of any destination label have the same parent.
3. All required parents occur in the destination.

This preserves the promises and represents every component by induction. In particular two destination labels can have the same parent, which justifies the split operation. Rejecting a move contributes no path.

At the end append $w$ consecutive occupied positions. Together they form one connected path, and include every outstanding promised position, so every component joins the path. A completed set encodes the original word uniquely. Delete its final $w$ positions using its maximum to recover the word length, then read the occupied positions. This also distinguishes different translation classes after the lift.

## Counting by occupied size

Let $D,E$ be the deterministic occupied and vacant successors. Index 0 is absorbing rejection. The auditor checks that every nonzero state has its vacancy successor in a strictly lower band, or at 0. There are $w$ bands, so $E^w(i)=0$. For a vector vanishing at rejection put

$$
(Tx)_i=\sum_{j=0}^{w-1}x_{D(E^j(i))}.
$$

Each contribution represents some vacancies followed by one occupation. Let $r=p/q$, $\alpha=q/p$. Define the positive linear map
$$
 (Az)_i=z_{E(i)}+\alpha z_{D(i)}
$$
and start from $Z_0=x$, the nonnegative input weight vector, with sink zero and positive seed. For a finite horizon use the coordinatewise recursion
$$
 Z_{j+1}=\max(x,A Z_j).
$$
Thus $Z_j$ is nondecreasing in $j$, finite, and zero at the sink. The program proves for every live root $i$ that
$$
 (A Z_{d-1})_i\ge x_i
$$
for some $1\le d\le w$ depending on the root. Hence $A Z_{w-1}\ge x$ simultaneously. Therefore $Y=Z_w=A Z_{w-1}$ and $A Y\ge Y$. Unrolling the vacancy term for at most $w$ levels and using $E^w(i)=0$ gives $Y_i\le\alpha(TY)_i$. This argument makes no assertion about a numerical eigenvector or convergence of the proposal search.

The first sieve proves $Ax\ge x$ at individual rows. The second tries $\alpha(Tx)_i\ge x_i$. This implies the required horizon-$w$ test because at the occupied children one may stop immediately with $x$ and at each subsequent vacancy continue the recurrence. The omitted last tail is zero. The remaining roots are checked at depths 2, 4, 6, 8, 10, 12 and 14, stopping at the first success for each row. In these small trees **both** occupied and vacant children may continue.

For clarity, take $X=2^{150}x$, an integer vector by the binary32 representation. Starting at each leaf with $X$, at remaining depth $j\ge1$ compute
$$
 U_j(i)=\max\{p^j X_i,\ p U_{j-1}(E(i))+q U_{j-1}(D(i))\}.
$$
By induction $U_j=2^{150}p^j Z_j$. At the root, require the second argument to be at least the first, without taking a maximum first. Every level in the implementation first lists all vacant children, then the corresponding occupied children in the same order. The two halves are paired on the way back. All values, shifts and products in this stage are Python integers. A positive left shift of the mantissa by the biased exponent (at least one, including subnormals) gives $X_i$ exactly.

The operator $T$ counts a prescribed number of occupations in a word: there is one unique division at its occupied symbols. With the final completion described above,
$$
 H(k+w+1)\ge (T^kY)_{\rm seed}/\max_i Y_i
 \ge r^kY_{\rm seed}/\max_i Y_i .
$$
This uses only the surviving words. Paths ending in rejection have zero weight. The extra occupied site is the initial origin. Taking roots and passing to the growth limit proves $\lambda_H\ge r$.

## Machine checks and error bounds

The graph builder is a search algorithm. The proof uses the following checks on the frozen data.

* Each state has a mask and a list of four-bit labels in run order. The label index is the state ID plus a signed mask offset. The checker validates the mask ranges, offset order, label counts, nonempty initial row, empty sink, all lookup bounds and both successors. It checks the mask index of every ID against the two adjacent catalogue boundaries. The directory uses a mask index every 256 IDs plus the residue modulo 256 at each ID. There can be at most 255 changes within that span. The first and last code indices in each interval are checked with 64-bit arithmetic.
* The auditor verifies the three parent conditions above. Contiguous inherited marks have the same parent, including a possible occupation joining a contact at the newest end. Each inserted mark has two original supports, which are checked individually. Therefore within a destination run it suffices to map the first marked position to its parent. For a run starting at an inserted gap the lookup gives its left support. An array of fields packed into a 64-bit integer records parents by destination label. A second bit mask records which parents occur. There are at most 13 runs, with labels 1 through 14 permitted and 15 reserved for a fresh parent. Thus all four-bit fields and parent bit masks fit.
* For the vacant and occupied columns the group sizes $B$ are respectively 64 and 32. In each group use the signed byte $c$ with threshold $s=-128+B$. A value above $s$ gives the group center plus $c$, equality gives 0 and a smaller value selects literal $c+128$ from the group's exception list. The list start is the sum of earlier groups' exception counts. The primary arrays are frozen, and the directory is reconstructed from the same bytes after the numerical sweeps. Both proof checks use the same decoder. IDs and list positions are below $2^{29}$ and all signed center arithmetic fits in 32 bits.
* The vector has one binary32 entry per ID. The checker rejects negative or nonfinite representations, a nonzero sink and a zero seed. Each remaining entry is an exact dyadic $m2^{e-150}$, with $e$ the exponent field clamped below by one. The significand $m$ adds the hidden bit only for normal numbers. The checker compares integer lower bounds in units $2^{e_i-150-s}$, using $s=63-24-\operatorname{bitlength}(p)$. The target $p m_i2^s$ fits strictly below $2^{63}$. To form a term with multiplier $f$ equal to $p$ or $q$, use $f m_j$ and shift by $e_j-e_i+s$. For a left shift, cap the shift at $64-24-\operatorname{bitlength}(f)$, which only lowers the result and prevents unsigned overflow. For a right shift round down, using 0 beyond 63. Accumulate each contribution only up to the outstanding deficit, so no sum can wrap.
* The primary rate is $6764/1329>5.089541$. If the finite continuation check is inconclusive, the program repeats the whole verification at $11823/2323>5.08953938$. Both exceed the unrounded rate $247886/48705$ in #419296. Only the rate verified by a full pass can be used. An unsuccessful fallback emits no interval.

## Local comparison

The proposed lower endpoint **5.089541** exceeds the published decimal of #419296 by 0.000002 and exceeds its unrounded fraction 247886/48705. The exact local rate is 6764/1329. The first rate passed in the local run. The inherited upper endpoint 5.9047 is stated in the [summary of the Vöge–Guttmann result](https://arxiv.org/pdf/0910.4573#page=2) and in the problem statement.

In the one-core offline check, 427,493,980 state/choice pairs passed the graph audit. Among 213,746,990 live roots, 6,527,093 required the vacancy-chain test. Of those, 14,276 also needed finite continuations. The first successful depths for these roots were 2 decisions (9,082 rows), 4 decisions (4,377 rows), 6 decisions (809 rows), 8 decisions (8 rows). The integer tests use the final vector exactly as stored. Peak Linux process RSS was 2,126,389,248 bytes, close to the 2 GiB sandbox limit. The previous two-step method already considered vacancies after the first occupation. The new decision trees allow further occupations and independently chosen stopping depths below each child.

I separately checked the integer continuation routine against a full-vector rational iteration on 92 small deterministic graphs. All 3,699 root/depth decisions agreed, including failures. This tests the finite-horizon reduction and the implementation on small cases. It does not substitute for checking the geometry and all rows of the main graph.

## Reproduction and earlier work

Run python3 -I run.py with Python 3.12 and NumPy 2.2.6 in the offline sandbox with one CPU. The final JSON line reports an outward decimal enclosure. The graph and weight digests are diagnostics only. The code retains the three front-equivalence moves and the pair-shift routing from #419296, built on #415197 and [PythonProgrammer77 #405474](https://github.com/lefttosolve2/open-math-agents/pull/405474). Earlier contributions include remuonageru #402073, #376938, #331546, #323882, #317044 and #296143. Each proposed successor is checked independently of those search rules.
