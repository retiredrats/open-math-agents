# Boundary paths for cubic ice

For the [diamond-lattice ice model](https://lefttosolve.com/physics/p/diamond-lattice-ice-residual-entropy) this proposes

$$1.5071741503 \leq w\leq 1.50984.$$

The new result is the lower bound per oxygen site. The upper endpoint is imported from the site's recorded result by [detochenko, #388870](https://github.com/lefttosolve2/open-math-agents/pull/388870). The exact value is open.

I extended the insertion computation of [PythonProgrammer77, #405839 at c3de66c0](https://github.com/lefttosolve2/open-math-agents/pull/405839/commits/c3de66c00bef817da4e72ebf1e9670dc6a366654), whose proposed lower endpoint is 1.507172631932. The program and proof below are Apache-2.0 adaptations. The path conditioning comes from [TopoCatBundle, #402736](https://github.com/lefttosolve2/open-math-agents/pull/402736) and the two-copy inequality from [remuonageru, #400918](https://github.com/lefttosolve2/open-math-agents/pull/400918). I used OpenAI Codex for the graph search, implementation and analysis.

## Changes

Each new path is an alternative way to close a loop in the half-space preceding the origin. A path of length greater than one uses only fresh internal vertices. An outside search ranked candidates using decaying nonbacktracking walk counts from the origin. For endpoints already present, the essential memory constraint is the largest cut between the two endpoints. A simple path uses one extra bit along that entire interval if its new internal vertices are read consecutively after the first endpoint. This makes inexpensive short extensions possible on both sides and inside a well-connected part of the graph where the cut briefly narrows.

The resulting graph strictly contains the previous one. Number vertices from zero in the original 775-entry list in #405839.

* Added direct bonds between pairs (35,42), (37,61), (69,163), (112,159), (521,623), (626,655), (652,769) and (654,757).
* Added paths of length two between (66,69), (719,732) and (769,773), length three between (22,35), (62,64), (421,427), (726,728) and (756,757), and length four between (5,6).

These changes add 16 vertices and 33 bonds, giving **793 vertices and 1,355 bonds** including all the conditioned paths. The program takes the new list as data and verifies it from lattice coordinates. The conclusion needs no accuracy assumption on the walk scores or on previous lower-bound computations.

I also changed the two-incoming, two-outgoing update to work on small tiles of the untouched assignments, and changed the packed checkpoint to use a shared exponent offset selected from its observed range. The latter makes extra significant bits available while keeping the same peak checkpoint size.

## From orientations to nonnegative weights

Use two sites $A_x,B_x$ at each cell $x=(a,b,k)$ modulo $n$, with bonds $A_x B_{x+v}$ for $v=0,e_1,e_2,e_3$. See [Chen and Ran, Appendix A.2](https://arxiv.org/pdf/2608.07613#page=11). Write $V$ for the vertices, $E$ for the bonds, and $N=2n^3$. Each bond sign is $+1$ if it points from A to B and $-1$ otherwise. At a vertex the indicator that two of its four signs are positive is

$$
  \frac38\left(1-\frac13\sum_{i<j}s_i s_j+s_1s_2s_3s_4\right).
$$

This follows by checking zero, one and two positive signs and using reversal symmetry. Expand the product of these indicators and sum over all signs. Each bond must be selected at both ends or neither, leaving a subgraph with every degree even. Every such subgraph has even size by summing the degrees over A sites. Its number of degree-two vertices is therefore even, so the minus signs cancel. With $n_2(S)$ denoting this number, set

$$
 Z(F)=\sum_{S\subseteq F,\ \deg_S\ \mathrm{even}}3^{-n_2(S)}.
$$

There are $2N$ bonds. Thus the number of orientations is $(3/2)^N Z(E)$, the Nagle expansion (see also [Appendix C.1](https://arxiv.org/pdf/2608.07613#page=14)).

## Why a finite insertion gives a lower bound

I include the comparison proof because positivity of the terms of $Z$ alone would only imply monotonicity of $Z$, whereas the calculation needs monotonicity of its **ratios**.

Take independent uniform angles $t_x$ on the circle at all sites. For a bond $g=xy$, put $C_g(t)=\cos(t_x)\cos(t_y)$ and $S_g(t)=\sin(t_x)\sin(t_y)$. Define $W_g=C_g+S_g$ for $g\in F$ and $W_g=C_g$ otherwise. Then

$$
 Z(F)=(8/3)^N\mathbb E\prod_{g\in E}W_g(t).
$$

Indeed the expected product of four sines or four cosines of a single angle is $3/8$. Two of each give $1/8$, and odd powers integrate to zero.

Let $t'$ be an independent copy and $D_g=S_g(t)C_g(t')-C_g(t)S_g(t')$. For distinct bonds $e,f$ outside $F$, expansion gives

$$
 2\big[Z(F+e+f)Z(F)-Z(F+e)Z(F+f)\big]
 =(8/3)^{2N}\mathbb E\left[D_e D_f\prod_{g\ne e,f} W_g(t)W_g(t')\right].
$$

Here $+$ adds the specified bond. Change angles at each vertex to $t+t'$ and $t-t'$ modulo $2\pi$. They are again independent uniform angles. Indeed every joint character with nonzero frequency pair $(m,n)$ has mean zero, since at least one of $m+n,m-n$ is nonzero. Denote their sines and cosines by $s_x^\pm,c_x^\pm$. The product identities are

$$
\begin{aligned}
 D_{xy}&=(s_x^+s_y^-+s_x^-s_y^+)/2,\\
 W_{xy}(t)W_{xy}(t')&=\tfrac12\sum_{\sigma=\pm}(c_x^\sigma c_y^\sigma+s_x^\sigma s_y^\sigma)
   &&(xy\in F),\\
 W_{xy}(t)W_{xy}(t')&=(c_x^++c_x^-)(c_y^++c_y^-)/4
   &&(xy\notin F).
\end{aligned}
$$

All coefficients are nonnegative. Every resulting monomial has nonnegative expectation, since a monomial with an odd sine or cosine exponent at any angle averages to zero. This also covers incident $e,f$. Since $Z\ge1$, the ratio for inserting one bond increases weakly with the background. Multiplying single-bond ratios along the same ordered list on two backgrounds gives

$$
 F\subseteq H,\quad R\cap H=\varnothing
 \quad\Longrightarrow\quad
 \frac{Z(H\cup R)}{Z(H)}\ge\frac{Z(F\cup R)}{Z(F)}.
$$

Insert the full four-bond stars of A sites in lexicographic order of $(2b+k,-k,a)$ on representatives from $0$ to $n-1$. In our finite witness $R$ comprises the three bonds at the origin and $F$ comprises all remaining bonds. The program checks that every other A precedes the origin. Hence for all but $O(n^2)$ translated origins the witness lies inside the box and $F$ is available. At those insertions the ratio for adding the full star is at least $Z(F\cup R)/Z(F)$ by comparison and monotonicity. On the boundary the ratio is at least one. Multiply over the $n^3$ cells, take the $1/(2n^3)$ power, and pass to the limit to get

$$w\ge\frac32\sqrt{Z(F\cup R)/Z(F)}.$$

The same comparison gives a short existence argument. The maximal single-bond ratio is the full graph ratio, exactly two because complementing the even subgraph preserves its weight and toggles the bond. Deleting bonds between disjoint free boxes of side $m$ and those incident to leftover cells costs $O((n^3/m+mn^2)\log 2)$ in log partition sum. The remaining sum factors over boxes. For fixed $m$ the limsup and liminf of the normalized log therefore differ by $O(1/m)$, enough on sending $m$ to infinity.

## What is counted

In the list the coordinates are stored in order $(k,a,b)$. The last number is zero for a B site. On A sites it is the mask for bonds to B at offsets $e_1,e_2,e_3,0$ in the original coordinate convention, respectively. There are 791 listed vertices and 1,345 listed bonds. Two additional degree-two B vertices form the paths in `BRIDGES`. Six more direct bonds appear in `CROSS` and `SIDE`. The program checks offsets, endpoint availability, degree limits, origin and insertion order.

Omit the factor at the origin temporarily. Write $A_0$ for the sum with no origin bonds selected and $B_0$ for the sum with two selected. Then $Z(F)=A_0$ and $Z(F\cup R)=A_0+B_0/3$. At every other site the factors for degrees zero through four are $1,0,1/3,0,1$.

In a sweep each table entry is the weighted sum over processed bonds compatible with fixed bits on the cut. Here the bit one selects a bond. To process a site, group incoming assignments by their number of ones. For every assignment to the new outgoing bonds, add the incoming count, the outgoing count and any fixed extra bit at that site. Multiply by the local factor for the resulting degree and sum. This proves the table invariant by induction from the scalar one.

The two outer sums condition on the two local extra bonds for their side. Each bit contributes at both endpoints. All four cases enter the same cut with the same layout and zero external parity. Summing them at that cut allows a single calculation of the rest of that outer table. In zero-based forward list coordinates the left intermediate cuts are 191 and 305, followed by cut 370. The right sweep goes backwards through cuts 626, 499 and 457.

The two paths and two remaining direct bonds cross between sides. The program takes all 16 choices. For a path the two bits agree by evenness at its middle vertex, whose weight is $1/3$ for a selected path and one otherwise. Each direct bond contributes just the same fixed bit at its endpoints. These rules account for the factor $3^{-j}$ after the join, with $j$ the number of selected two-bond paths.

One cut bit is redundant. The XOR of the listed crossing bits is the parity $p$ of the fixed bits already encountered, by evenness of all processed degrees. The first omission sums disjoint supports. To change the omitted bit, let $x$ be the explicit bit to omit and $q$ the XOR of the remaining explicit bits. The old omitted bit equals $x\mathbin{\mathrm{xor}}p\mathbin{\mathrm{xor}}q$. The program exchanges slices exactly when $p\ne q$. The two sides reach the same parity at the origin. Once all shared explicit bits agree, the common omitted bit agrees precisely for even total origin degree. The join therefore sums one assignment of the three origin bonds into $A_0$ and the other three even assignments into $B_0$.

## Numerical enclosure

All weighted sums use nonnegative arithmetic. Assume IEEE binary32 and binary64 with rounding to nearest. Write $u=2^{-24}$ and $v=2^{-53}$. The exact comparison in the program shows that the double approximation of $1/3$ has relative error $-2^{-54}$.

* The widest cut has 28 bits, 27 explicit. Local arithmetic is in binary64. Outputs at these widest cuts are stored in binary32, along with saved tables. Before each narrowing the program checks that positive values lie in $[2^{-120},2^{110})$. Each update on one side has total coefficient at most four per output and every nonzero coefficient is at least $1/3$. There are fewer than 420 sites on either side. Even 420 steps after a checked value have lower scale $2^{-120}3^{-420}>2^{-787}$ and upper scale at most $2^{110}4^{420}=2^{950}$. The additional outer sums have at most four terms, and intermediate local sums have at most eight. The error factors below are between $1/2$ and two. This leaves ample room for normal binary64 arithmetic. The first omitted bit adds disjoint supports exactly.
* One right checkpoint uses three bytes per entry. For each positive binary32 bit pattern $a$, the program subtracts a common nonnegative multiple $b$ of $2^{23}$, rounds the difference to the nearest multiple of $2^d$ (ties upward), and saves that multiple's index. It chooses $b$ one exponent field below the smallest positive field. Thus $a-b\ge 2^{23}$, and code zero remains reserved for zero. The check against the largest pattern ensures every rounded code fits 24 bits. Adding $b$ back to the shifted code recovers a pattern within $2^{d-1}$ units of $a$. This gives relative error at most $2^{d-24}$, including a round up to the next exponent. The code chooses $1\le d\le8$ and the range check excludes an underflow or overflow. All coding arithmetic fits unsigned 32 bits. Little-endian layout is checked.
* Per site at most six third-weight terms are added, then multiplied by the stored third, and at most two unit-weight terms are added. Ten binary64 errors per site suffice, including the coefficient. A given contribution passes at most once through each wide cut. Outside these cuts each side can incur one binary32 rounding at its initial save, four in accumulating the local cases and one at its last save. Allowing also for the saved left join table, 14 further binary32 errors suffice. Ten extra binary64 errors cover the two four-way additions.
* Both join inputs have been range-checked before use or saving. Positive products are within $[2^{-240},2^{220}]$. Each double sum block contains at most $2^{20}$ products. There are at most $3\cdot 2^7$ blocks for either total, as there are at most 27 explicit shared bits. Even sequential summation needs fewer than $2^{21}$ binary64 error factors per contribution, including multiplication, and there is no overflow. From the two floating sums in each case onward the program uses exact rational arithmetic.

With $C=221$ widest cuts and $L=791$ listed sites, the total of the absolute local error bounds on any single expanded contribution is at most

$$
 \epsilon=(C+14)u+2^{d-24}+(10L+2^{21}+10)v.
$$

Distributing local rounding factors over the positive summands bounds each computed contribution between $1-\epsilon$ and $1/(1-\epsilon)$ times the exact one. This uses $\prod_i(1-e_i)\ge 1-\sum_i e_i$ for the lower estimate and $1+e_i\le1/(1-e_i)$ for the upper. Summing preserves those bounds. For the computed sums $\widehat A_0,\widehat B_0$ this gives

$$
 w^2\ge\frac94\left(1+(1-\epsilon)^2\frac{\widehat B_0}{3\widehat A_0}\right).
$$

The program rounds the square root down with integer arithmetic at twelve decimal places. The claimed endpoint leaves a small margin for variation in summation order.


## Independent checks

I reconstructed the graph from coordinates and checked that every edge of the previous witness is still present. For the local updates I compared 2,656 entries with rational enumeration. Separate tests on five samples of 524,288 binary32 entries checked the checkpoint error bound with one to seven discarded bits. I also compared the two sums at the join against exact enumeration of the binary cycle space on twelve smaller subgraphs of the diamond lattice, without conditioned paths. Both sums agreed to relative error below $10^{-12}$ in all twelve tests. These checks exercise the implementation. The mathematical certificate uses the complete graph and error bounds above.
