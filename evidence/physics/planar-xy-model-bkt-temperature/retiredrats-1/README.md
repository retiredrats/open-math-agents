# A lower bound for the square-lattice XY transition by subdividing the comparison polynomials

With unit coupling and one interaction per undirected edge, define $\beta_c$ as the supremum of inverse temperatures with exponential decay of the spin two-point function in the free-box limit. For $T_c=1/\beta_c$ I propose
$$
 \boxed{\quad 0.576056\le T_c\le 1.1346 .\quad}
$$

The lower endpoint gains 0.000006 over 0.57605 in [#375744](https://github.com/lefttosolve2/open-math-agents/pull/375744). The exact transition remains unknown. I use the published upper allowance from the problem. The stronger upper bound proposed separately in Part II of #375744 is not used here.

I adapt the lower proof and program of [chelindos-eng, #375744 at e23301ce](https://github.com/lefttosolve2/open-math-agents/commit/e23301ce3bbd5c0737425cbc7a8d6d2fccfe90e0), under Apache-2.0. That work extends [0thomas, #352652 at 82d05362](https://github.com/lefttosolve2/open-math-agents/commit/82d05362ed0810b266ba9c629c10a4f708004b21) by using three distinct target clocks. Sections 1–8 adapt those proofs. Section 8 lists the earlier contributions.

I used OpenAI Codex to check the Fourier cubic and the two derivative differences by exact midpoint subdivision. In particular, an individual derivative difference has a negative control in the original degree-eight basis at this endpoint. Its nonnegativity on the entire time interval is verified on a subdivision, so the same 145 adverse wirings suffice. I also recomputed the diagonal parameters and reflection masses at the new inverse temperature, updated the clock tables in the proof, and retained a direct integer test on all 717,750 cases.

Run `python3 -I run.py` with assertions enabled. No input files or network are needed. The last line gives the exact rational interval.

## Upper allowance

[Aizenman and Simon](https://doi.org/10.1016/0375-9601(80)90493-4) and the square-lattice Ising critical point give the comparison $T_c\le 1/\log(1+\sqrt2)$ used by the [problem statement](https://lefttosolve.com/physics/p/planar-xy-model-bkt-temperature). To enclose this by a decimal with integer arithmetic, take $a=141421356/10^8$ and $x=a/(2+a)$. Check $a^2<2$ and
$$
 1.1346\cdot 2\sum_{j=0}^{12}\frac{x^{2j+1}}{2j+1}>1 .
$$
The sum times two is strictly below $\log(1+a)<\log(1+\sqrt2)$.

# Lower endpoint by comparison of planar connections

The aim is to rule out exponential decay for all inverse temperatures at least $`125000/72007`$. Assume such decay. It would give a bound on the height variance, and then a high probability of long connections for each of two colours. We change the probabilities of bonds in such a way that these connections survive and the two colours can be drawn without crossings. The last step is to show that this is impossible.

The starting points are [#335607](https://github.com/lefttosolve2/open-math-agents/pull/335607), the original version of [#352652](https://github.com/lefttosolve2/open-math-agents/pull/352652) and [#352762](https://github.com/lefttosolve2/open-math-agents/pull/352762). The latter introduced a flexible choice of the diagonal interaction, and a joint estimate when two cells share a site. Here the diagonal weights are eventually geometric. The main change is to put the required loss of connectivity on a triangle with one **negative** end. The loss is then restricted to a configuration where both corner pairs would separately make the desired connection. This allows a local comparison by changing the other end's height. It is enough to enumerate ordinary partitions of six sites with two terminals. Conditional on the heights the new marginal laws still use independent triangles.

## 1. Triangles and heights

Fix $`\beta=125000/72007`$. Suppose that at this $`\beta`$ the two-point function of the question is bounded by $`C\exp(-c|x-y|)`$ with positive $`C,c`$. The same bound holds on finite square-lattice subgraphs with bond strengths in $`[0,\beta]`$. Indeed, complete a finite box, increase strengths to $`\beta`$ using Ginibre monotonicity and pass to the free limit.

On the dual square lattice use cells $`(C,N,E)=(v,v+e_2,v+e_1)`$, including the diagonal from $`N`$ to $`E`$. Each edge belongs to one cell. Each site is the corner of one and an end of two. Put

```math
u(j)=\frac{I_{|j|}(\beta)}{I_0(\beta)},\qquad
s(j)=\prod_{i=0}^{|j|-1}\tau_i,\qquad
F(h)=u(h_C-h_N)u(h_C-h_E)s(h_N-h_E).
```

The parameters are
```math
\begin{aligned}
\rho_j&=u(j+1)/u(j), & r&=\rho_0, & f&=r^2,\\
s_1=\tau_0&=1/r-r, & g&=rs_1=1-f,&
(\tau_1,\tau_2,\tau_3)&=(0.718607,0.606745,0.557987).
\end{aligned}
```
Use $`\tau_j=\tau_3`$ for all $`j\ge3`$. All terminating decimals in Part I are exact.

On a finite square $`H`$ take integer heights, zero off $`H`$. Let $`\mu_H`$ have density proportional to $`\prod_c F(h_c)`$ over all triangles meeting $`H`$. Let $`\nu_H`$ be the law obtained by omitting the diagonals. The latter is the law of face heights in the current expansion on the graph of spin bonds dual to the square edges meeting $`H`$. Indeed, the Fourier expansion of $`\exp(\beta\cos\theta)`$ and integration over spins give integer currents with zero divergence. These are precisely oriented differences of integer heights. To recover the heights, integrate across a dual path from outside. Zero divergence gives path independence, and the exterior is connected. Normalising edge weights at zero gives $`\nu_H`$.

### 1.1. Properties of the weights

For both sequences $`\omega=\rho,\tau`$ we use

```math
0<\omega_0<1,\qquad
\frac{j}{j+1}\omega_{j-1}\le\omega_j\le\omega_{j-1}\quad (j\ge1),
\qquad \rho_j\le\tau_j.
```

For $`\rho`$ the first assertion follows from the integral and series. For the second, the coefficient of $`(\beta/2)^{2j+2k}`$ in $`I_{j-1}I_{j+1}`$ divided by that in $`I_j^2`$ is $`(j+k)/(j+k+1)`$ by binomial convolution. We also use the Bessel recurrence

```math
\rho_j=\beta/(2(j+1)+\beta\rho_{j+1}).
```

The assertions for $`\tau`$ and the comparison of the two sequences follow from the first ratios, since $`\rho_1<\tau_3`$.

We need the even sequence $`s`$ to be positive definite on the integers. Write $`a,b,c,t`$ for its first four ratios. With $`x=\cos\theta`$, multiplying $`1+2\sum_{j\ge1}s(j)\cos(j\theta)`$ by $`1-2tx+t^2`$ gives the cubic

```math
(1-2tx+t^2)\big[1+2ax+2ab(2x^2-1)\big]
 +2abc\big[4x^3-3x-t(2x^2-1)\big].
```

This follows by summing the geometric series starting at index three. The function **check_diagonal** checks strict positivity of the cubic on $[-1,1]$. If its power coefficients in increasing order are $A,B,C,D$, its degree-three Bernstein controls on this interval multiplied by three are
$$
3(A-B+C-D),\quad 3A-B-C+3D,\quad 3A+B-C-3D,\quad 3(A+B+C+D).
$$
These follow by putting $x=2z-1$ and matching coefficients. Start with lower endpoints of outward rational intervals. For controls $p,q,v,w$ split into the left and right controls
$$
(8p,4(p+q),2(p+2q+v),u),\qquad
(u,2(q+2v+w),4(v+w),8w),\qquad u=p+3q+3v+w.
$$
These are midpoint de Casteljau subdivisions multiplied by eight. All operations preserve lower bounds. Require all four values strictly positive on every leaf, failing if 25 levels do not suffice. Bernstein basis functions are nonnegative and sum to one. The multiplier $1-2tx+t^2$ is positive. Thus $s(j)$ is the characteristic function at integer $j$ of a probability measure on the circle, with density given by the Fourier series relative to normalised Haar measure.

## 2. What exponential decay implies

We need the uniform bound
```math
\mathbb E_H\left(\sum_{a\in A} h_a\right)^2\le K|A|
\tag{1}
```
for finite $`A\subset H`$ under $`\mu_H`$, with $`K`$ independent of both sets. We first prove the bound for $`\nu_H`$ using the two signs of each planar spin. This works at the stated coupling itself.

Orient the spin bonds, write $`\theta_e=\theta_i-\theta_j`$ for $`e=ij`$, and insert angles $`a_e`$ by replacing $`\cos\theta_e`$ by $`\cos(\theta_e+a_e)`$. The ratio of partition functions is the characteristic function of the currents $`n_e`$. By differentiation at zero and reflection symmetry,
```math
\begin{aligned}
 \mathbb E(n_e n_f)&=-\beta^2\langle\sin\theta_e\sin\theta_f\rangle
                      && (e\ne f),\\
 \mathbb E n_e^2&=\beta\langle\cos\theta_e\rangle
            -\beta^2\langle\sin^2\theta_e\rangle\le\beta .
\end{aligned}
```
Here the spin expectations are on the finite graph of Section 1 with free boundary. The Fourier sums admit all these derivatives, for instance by the factorial decay of their coefficients.

Write $`(\cos\theta_i,\sin\theta_i)=(\epsilon_i x_i,\sigma_i y_i)`$ with $`x_i,y_i\ge0`$. Conditional on the magnitudes, the signs $`\epsilon`$ and $`\sigma`$ form independent zero-field ferromagnetic Ising systems with respective couplings $`\beta x_i x_j,\beta y_i y_j`$. This follows by expanding the scalar products and using the four equiprobable quadrants under Haar measure. For any one of the four terms in the product of the sine differences, let $`p,q`$ denote the sine endpoints and $`r,s`$ the cosine endpoints. Its conditional expectation in absolute value is
```math
 y_p y_q\,\mathbb E(\sigma_p\sigma_q\mid x)\,
 x_r x_s\,|\mathbb E(\epsilon_r\epsilon_s\mid x)|
 \le y_p y_q\,\mathbb E(\sigma_p\sigma_q\mid x).
```
We used nonnegativity of the Ising pair correlation. The mean of the right side is $`\langle\sin\theta_p\sin\theta_q\rangle`$, half the finite-volume spin correlation by rotation invariance. This holds for repeated endpoints too. Section 1 therefore gives exponential decay of $`|\mathbb E n_e n_f|`$ in the distance between the bonds, uniformly in the square.

For $`a,b\in H`$ write each height as a sum of increments on a coordinate ray to the exterior. Use a coordinate of maximal separation and send the rays away from each other. When $`a=b`$ use either coordinate. The distance between crossed bonds at steps $`i,j`$ is at least $`\|a-b\|_\infty+i+j-O(1)`$. Summing the exponential bounds gives a uniform exponential bound on $`|\mathbb E_{\nu_H}h_a h_b|`$, hence (1) for $`\nu_H`$.

### 2.1. Inserting the diagonals

We give the characteristic-function argument of [#352762](https://github.com/lefttosolve2/open-math-agents/pull/352762). For $`\chi(t)=\mathbb E_{\nu_H}\cos(t\cdot h)`$ we have
```math
2\chi(t)\chi(z)\ \le\ \chi(t+z)+\chi(t-z).
```

First consider weights $`\exp(-Q(x)/2)`$ on a subgroup $`M`$ of an integer lattice, with $`Q`$ a positive definite quadratic form. In the product of two unnormalised Fourier transforms change variables to $`p=x+y`$ and $`q=x-y`$. They vary independently within the same class $`\gamma`$ of $`M/2M`$. Write

```math
B_\gamma(w)=\sum_{p\in\gamma}\exp(-Q(p)/4+iw\cdot p/2).
```

The product is $`\sum_\gamma B_\gamma(t+z)B_\gamma(t-z)`$. Each term uses real factors since the classes are invariant under negation. Twice the product is at most the sum of squares. Taking the second frequency zero in the same identity evaluates each sum of squares, proving the inequality upon normalisation.

To recover $`\nu_H`$, replace each increment by a sum of $`n`$ independent integer variables of weight $`(\beta/(2n))^{j^2}`$. Requiring the sums to be gradients of heights with exterior value zero defines a subgroup. The heights are linear tests on it. Before conditioning, the characteristic functions of the sums tend to $`\exp(\beta(\cos\theta-1))`$ by taking the $`n`$th power of the one-variable transform. Fourier inversion gives pointwise convergence of the mass functions, hence total variation convergence since the limit has mass one. The number of edges is fixed. The probability of the conditioning event stays bounded away from zero by considering the all-zero sums. Thus the inequality persists in the limit.

The entire product $`W(h)`$ of the diagonal factors is an average of $`\cos(z\cdot h)`$ with a random frequency $`z`$ obtained from independent circle variables, one for each diagonal, by Section 1.1. Average the inequality over $`z`$ and use the cosine addition formula. This gives
```math
\mathbb E_{\nu_H}[W(h)\cos(t\cdot h)]\ \ge\
\mathbb E_{\nu_H}W(h)\,\chi(t).
```
Divide by the positive mean weight. The two sides agree at zero. Comparing second derivatives along a line gives
$`\mathbb E_{\mu_H}(v\cdot h)^2\le\mathbb E_{\nu_H}(v\cdot h)^2`$ for every real $`v`$. All moments exist in finite volume, for instance by retaining only a tree of square edges to the boundary. This proves (1).

## 3. Reflection partitions

Write $`h_i=1/2+\sigma_i k_i`$, with $`\sigma_i=\pm1`$ and
$`k_i\in\{1/2,3/2,\ldots\}`$. Thus negative sign means $`h_i\le0`$.
In a cell let $`w_{jl}`$ denote $`u`$ or $`s`$ on the edge $`jl`$. When
$`\{i,j,l\}=\{C,N,E\}`$ put
```math
x_i=\frac{w_{jl}(k_j+k_l)}{w_{jl}(k_j-k_l)},\qquad
B_i=x_jx_l,\qquad d=\min_i B_i.
```
Relative to the weight with signs equal, a single different sign at $`i`$
has weight $`B_i`$. Assign weights to partitions as follows.

| Partition | Weight |
| --- | --- |
| Empty (three singletons) | $`d`$ |
| Pair $`jl`$ only | $`B_i-d`$ |
| All three together | $`1-\sum B_i+2d`$ |

These sum to one. If $`x_i`$ is largest, the last weight is
$`1-x_i(x_j+x_l)+x_jx_l\ge(1-x_j)(1-x_l)>0`$.
Summing only over partitions with signs constant on each block gives
the required relative weight. Thus, given the heights, draw these
partitions independently using only compatible ones and renormalising.
Conversely, given the magnitudes and partitions, signs on connected
components are independent and fair, except that components meeting the
exterior have negative sign.

Erase links between positive signs, obtaining a law $`L^\circ`$ of minus
links. Each nonsingleton block supplies all its edges. For all heights
nonpositive this is the table. For one positive height $`h_i=n`$ it links
the other two sites with probability
```math
q^\circ=1-\frac{d}{B_i}
=\left(1-\frac{x_i}{\max(x_j,x_l)}\right)_+ .
\tag{2}
```
For two or more positive heights it is empty. With $`\mathcal A`$ the event
that a finite set $`A\subset H`$ connects to the exterior, erasing the
positive links has no effect on $`\mathcal A`$. On its complement, conditional
on the magnitudes and partitions before erasure, the conditional mean of
$`\sum_A h`$ is $`|A|/2`$. Consequently
```math
\Pr_{L^\circ}(\mathcal A)\ge 1-4K/|A|
\tag{3}
```
by (1).

## 4. An interpolation on a triangle with one negative end

A second colour will use the reflected heights $`-h`$. The two colours should have disjoint links except for certain simultaneous uses of the corner at all zeros. This motivates an extra probability of **emptiness** in a nonpositive cell. Here are the marginal laws that deliver this probability.

Use the partition order given by inclusion of the equivalence relations. We label its five elements by $`0,1,2,3,4`$ in the order empty, $`NE,CE,CN`$, all. For a mixed triple with exactly one positive site, write $`q`$ for its probability of linking the two nonpositive sites. With at least two positive sites the law is always empty. Everywhere in the construction one may exchange the roles of the two ends.

Set
```math
 Q_1=1-r/s_1,\qquad Q_2=1-r/\tau_1,\qquad
 H_*=Q_1-u(2)>0.
```
With a zero corner and one zero end, a positive height $`n`$ on the other end gives $`q^\circ=Q_1,Q_2,0`$ according as $`n=1,2,\ge3`$, by (2). The reflected law at $`(0,-1,0)`$ initially has empty probability only $`u(2)`$. We need the extra $`H_*`$ to cover $`Q_1`$.

### 4.1. The target and the interpolation time

The common time is $`\alpha\in[0,1]`$. A probability with displayed endpoints $`a\to b`$ takes the value $`(1-\eta)a+\eta b`$. Normally $`\eta=\alpha`$. Four triples, and their images by exchanging ends, use the following clocks. For the indicated row, put $`h_0=0`$, $`h_9=1`$ and take $`h_1,\ldots,h_8`$ to be the displayed integers divided by $`100000`$. The target uses three additional rows, labeled by transition rather than triple.

```math
\begin{array}{c|rrrrrrrr}
\text{triple or label}&1&2&3&4&5&6&7&8\\ \hline
(0,-1,-1)&9432&17062&25055&32861&46656&46855&64514&67865\\
(0,-1,1)&9233&18500&30583&33055&57181&57381&79340&79890\\
(0,-2,-1)&15068&40310&55131&67021&72902&74149&80811&95579\\
(0,-1,2)&13398&43565&83847&96511&98850&99498&99676&99800\\
\eta_0&11112&22224&33335&44585&55558&66669&77830&88890\\
\eta_2&10094&20000&31609&42740&53857&64799&76481&87588\\
\eta_3&11111&22222&33333&44444&55556&66667&77778&88889
\end{array}
```

Use the Bernstein polynomial
```math
 \eta=\sum_{i=0}^9 h_i\binom9i\alpha^i(1-\alpha)^{9-i}.
```
The ordinary clock uses $`h_i=i/9`$. Each list increases strictly from zero to one. The distinct clocks let us move gains between the beginning and the end of the interpolation. The residual probability at a nonpositive triple always goes to all-together. For the target use $\eta_0$ on the empty mass, $\eta_2$ on $CE$ and $\eta_3$ on $CN$, interchanging the ends when appropriate. The residual mass of the all-together partition is checked to be nonnegative at each degree-nine control.

**Target $`(0,-1,0)`$.** Its empty, $`CE`$ and $`CN`$ probabilities are
```math
\begin{array}{c|ccc}
 & 0\text{ (empty)} & CE & CN\\ \hline
 \alpha=0&u(2)&0.0269&0.21462\\
 \alpha=1&Q_1&0.00534&0.02872
\end{array}                                                        \tag{4}
```
The $`NE`$ probability is zero. Reserve a transfer of $`0.006`$ from $`CN`$ to all-together for the **negative end**. If the **zero end** belongs to either of our terminal sets $`A`$ and $`H^c`$, run only the reserved transfer. Thus for this boundary law the empty and $`CE`$ probabilities stay at their time-zero values while $`CN`$ decreases by $`0.006`$. The reserved transfer always follows $\eta_3$. This convention applies only to (4).

Write $`F_i`$ for an increasing indicator evaluated at partition $`i`$ of this triangle, with everything else fixed. The rest of the derivative in (4), assigned to the zero end when it lies outside the terminals, is
```math
 -H_*\eta_0'(F_4-F_0)+0.02156\eta_2'(F_4-F_2)+0.17990\eta_3'(F_4-F_3). \tag{5}
```
Set $A_0=0.0269$, $B_0=0.21462$, $A_1=0.00534$, $B_1=0.02872$. The positive rates in (5) use $A_0-A_1$ and $B_0-B_1-0.006$. We need the two inequalities
$$
 (A_0-A_1)\eta'_2-H_*\eta'_0\ge0,\qquad
 (B_0-B_1-0.006)\eta'_3-H_*\eta'_0\ge0
$$
at every common time. For each difference form its nine degree-eight Bernstein controls by using $9(h_{j+1}-h_j)$ in place of the corresponding derivative. Each difference is formed with outward interval rounding. The test **certify_comparison** starts at the lower endpoints. If some control is negative, replace the list successively by its adjacent sums. At step $j=0,\ldots,8$, including the initial list, multiply the first and last entries by $2^{8-j}$. The first entries in order and the last entries in reverse order give the two half-interval control lists on a common scale $2^8$. This is midpoint subdivision, with only nonnegative combinations of the old lower bounds. Require nonnegative controls on every leaf, failing at depth 18 if unresolved.

It follows that an adverse contribution in (5) requires $F_0=0$ and $F_2=F_3=1$. Indeed $F_4$ must be one for a loss, and either missing corner connection would give a compensating positive term. Thus each corner pair must suffice on its own.

### 4.2. The remaining laws

All rules allow exchange of the ends. Unmarked probabilities are constant in time.

**Nonpositive triples.** At all zeros use Section 3. At zero corner and one strictly negative end, other than the target, use only empty and all-together. The empty mass at $`(0,-m,0)`$ changes as $`0.16552\to0.15514`$ if $`m=2`$, changes as $`0.91008\rho_m\tau_m\to0`$ if $`3\le m\le16`$, and is zero if $`m\ge17`$.

At $`(0,-m,-1)`$ with $`m\ge1`$ use only empty and all-together, except for $`m=2`$. Let $`d(h)`$ be the empty probability in Section 3, and write $`d_*=d(0,-1,-1)`$. Use the following empty masses.

| $`m`$ | Empty mass |
| --- | --- |
| $`1`$ | $`d_*\to0.01673`$ |
| $`2`$ | $`0.06637\to0.00093`$ |
| $`3\le m\le16`$ | $`3d(h)/4\to7d(h)/20`$ |
| $`m\ge17`$ | $`0`$ |

At $`(0,-2,-1)`$ also retain each proper pair mass from Section 3, then decrease those masses to zero. At $`(0,-2,-2)`$ take half of each Section 3 mass other than all-together, then decrease those masses to zero. At other nonpositive triples apply only the first matching rule.

1. With any height at most $`-3`$, use all-together.
2. At $`(-1,-2,0)`$ move the fraction $`0.976`$ of the Section 3 mass of $`CN`$ to all-together.
3. Otherwise use Section 3.

**Mixed triples.** Denote the unique positive height by $`n`$ and write $`-m`$ for the minimum. With two zeros use the probabilities $`Q_1,Q_2,0`$ above for a positive end. For a positive corner set $`q`$ to $`0.11\to0.149`$ if $`n=1`$, and zero otherwise.

With one zero and $`m,n\ge1`$ put
```math
\begin{aligned}
 (J_1,J_2,J_{\ge3})&=(0.12,0.14,0.19),\\
 (U_1,U_2,U_{\ge3})&=(0.435,0.530,0.600),\\
 (D_1,D_2,D_{\ge3})&=(0.565,0.465,0.400).
\end{aligned}
```
Here and below the subscript $`\ge3`$ denotes a constant tail. The rules are as follows.

* At $`(n,0,-m)`$ take $`J_m\to U_m`$ if $`n=1`$ and zero otherwise.
* At $`(-m,0,n)`$ use $`q^\circ`$ when $`\max(m,n)\le2`$. Outside this range take $`D_{\ge3}`$ for $`m=1`$ and one for $`m\ge2`$.
* At $`(0,-m,n)`$ with $`m=n=1`$ take $`q^\circ\to1/2`$. For $`(m,n)=(1,2)`$ take $`0.01274\to0.42014`$, for $`(2,1)`$ take $`q^\circ\to0.57986`$, and for $`(2,2)`$ use $`q^\circ`$. Outside this range take zero for $`m<n`$ and $`1/2`$ for $`m=n`$. For $`m>n`$, $`m\ge3`$, take $`1-A(x)\to1`$, where
```math
 x=\rho_n/\rho_{m-1},\qquad
 A(x)=\begin{cases}
 0.15805&1\le x\le2.9,\\
 0.033&2.9<x\le10,\\
 0&x>10 .
 \end{cases}
```

With two strictly negative sites and $`\max(m,n)\le2`$ use $`q^\circ`$ except when the corner is $`1`$. For corner $`1`$ take $`0.25\to0.92`$ if both ends are $`-1`$, and $`q^\circ\to0.76`$ otherwise. For $`\max(m,n)\ge3`$ use the following list.

* With positive corner and one negative end equal to $`-1`$, set $`q=0.69`$ if $`n=1`$ and zero otherwise. With positive corner and both ends at most $`-2`$, set $`q=1`$ if $`n=1,2`$, and use $`q^\circ`$ otherwise.
* With corner $`-1`$ and ends $`-m,n`$ take $`1`$ for $`m>n`$, $`0.913`$ for $`m=n`$, $`0.76`$ for $`1=m<n`$ and $`0.86`$ for $`2\le m<n`$.
* With corner at most $`-2`$ take $`1`$.

The kernels at time zero all dominate $`L^\circ`$. We verify that fact next before using the interpolation.


### 4.3. Checks of the starting law

Probabilities and inequalities on bounded sets stated here are checked in **first_checks**. In the nonpositive region, all changes at time zero are upward transfers from Section 3. In particular at the target the Section 3 empty mass is $`u(2)`$, with $`CE`$ and $`CN`$ masses
$`\rho_1(\tau_1-r)`$ and $`r(\tau_1-\rho_1)`$ respectively. These cover the first row of (4). At $`(0,-1,-1)`$ move all the original pairs to all-together. At $`(0,0,-2)`$ the original empty mass is at least $`0.16552`$. At $`(0,-m,-1)`$ with $`m=2`$ it is at least $`0.06637`$. At $`(0,-m,0)`$ for $`3\le m\le16`$ it is at least $`0.91008\rho_m\tau_m`$. The other nonpositive rules plainly move mass upwards at the start. All displayed residual masses are nonnegative. At two zeros the only new mixed case is a positive corner, for which $`q^\circ=0`$.

Here are details of the unbounded comparisons for the mixed cases. The finite one-zero comparisons through $`m,n\le2`$ use (2) directly. With one zero and $`\max(m,n)\ge3`$ consider the three possible positions of the corner.

1. For $`(0,-m,n)`$ and $`m<n`$, the two ratios competing with $`\rho_m`$ in (2) are $`\rho_{n-1}`$ and $`s(n+m)/s(n-1-m)`$. The first is at most $`\rho_m`$. For $`m=1`$ the second is at most $`s(4)/s_1\le\rho_1`$ since $`n\ge3`$. For $`m\ge2`$ it is at most $`s(2m+1)\le\rho_m`$. The last bound starts at $`m=2`$ and propagates since the left ratio is $`\tau_3^2`$ while the right ratio is at least $`m/(m+1)`$ for the step to $`m+1`$. Thus $`q^\circ=0`$. For $`m=n\ge3`$ the competitors are $`\rho_{m-1}`$ and $`s(2m)/s_1`$. Both are at most $`2\rho_m`$ by Section 1.1 and the same induction starting at three. This gives $`q^\circ\le1/2`$.
   For $`m>n`$, $`m\ge3`$, the larger competing ratio is $`\rho_{n-1}`$. In fact $`s(n+m)/s(m-n+1)\le\rho_{n-1}`$. For $`n=1`$ the left side is $`\tau_m\le r`$. For $`n\ge2`$ its maximum over $`m>n`$ occurs at $`m=n+1`$, giving $`\tau_2\tau_3^{2n-2}`$. Start at $`\tau_2\tau_3^2\le\rho_1`$ and use $`\tau_3^2\le n/(n+1)`$. Write $`c_i=\rho_i/\rho_{i-1}`$, nondecreasing as shown in Section 5.2. Then
```math
 1-q^\circ=\rho_m/\rho_{n-1}=c_mc_n/x\ge c_3c_1/x\ge A(x)
```
   by the two breakpoint tests. This proves initial domination throughout the three ranges.
2. At $`(n,0,-m)`$ the link ratio in the numerator of (2) is $`\tau_m`$, compared against $`\rho_{n-1}`$ and $`u(n+m)/u(|n-1-m|)`$. For $`n\ge2`$ the latter is a product of at least three consecutive ratios, at most $`u(3)`$. Both competitors are smaller than $`\tau_3`$. For $`n=1`$ we have $`m\ge3`$, and the competitors are at most $`r`$. So $`q^\circ\le1-\tau_3/r\le J_{\ge3}`$.
3. At $`(-m,0,n)`$ it suffices to check $`m=1,n\ge3`$. The competing ratios for $`\rho_1`$ are $`\tau_{n-1}`$ and $`u(n+1)/u(n-2)`$, at most $`\tau_2`$. Thus $`q^\circ\le 1-\rho_1/\tau_2\le D_{\ge3}`$.

With two strictly negative sites we only have to consider the larger range. At $`(n,-1,-k)`$ the numerator ratio is $`s(k+2)/s(k-1)\ge\tau_3^3`$. For $`n\ge2`$ each competitor is a product of at least three consecutive $`\rho`$'s so is at most $`u(3)<\tau_3^3`$. For $`n=1`$ each competitor is at most $`\rho_1`$, and $`\tau_3^3\ge0.31\rho_1`$ suffices.

Finally at $`(-1,-m,n)`$ it remains to consider $`n\ge m`$ and $`n\ge3`$. Now the numerator and its competitors are
```math
 L_m=\frac{u(m+2)}{u(m-1)},\qquad
 \frac{u(n+1)}{u(n-2)},\qquad \frac{s(n+m)}{s(|n-1-m|)}.
```
For $`n>m`$ the first competitor is at most $`L_m`$. For $`m=1`$, the second is at most $`s(4)/s_1`$, and $`L_1\ge 0.24\,s(4)/s_1`$. For $`m\ge2`$ it is at most $`s(2m+1)`$ and $`L_m\ge0.14\,s(2m+1)`$. The latter starts at two and propagates since $`L_{m+1}/L_m=\rho_{m+2}/\rho_{m-1}\ge m/(m+3)\ge2/5>\tau_3^2`$. For $`m=n\ge3`$, the ratio to the first competitor is $`\rho_{m+1}/\rho_{m-2}\ge\rho_4/\rho_1\ge0.087`$, by the increasing consecutive ratios proved below. Against the second competitor use $`L_m\ge0.087\,s(2m)/s_1`$, starting at three and propagating as before. This completes the checks.

## 5. The pivotal comparison

Take nested lattice squares $`A\subset H`$. Identify each of $`A`$ and the exterior of $`H`$ to a terminal. We show the probability of connecting the terminals is nondecreasing during the interpolation. Given the heights, partition choices are independent. Differentiating gives a sum over cells of derivatives acting on their own law with the other laws held at their current values. This is a finite polynomial calculation after conditioning on heights. Differentiation commutes with the height average since finitely many cells and bounded slopes give a uniform bound.

### 5.1. Grouping contributions at a single site

Fix $`v\in H\setminus A`$ and all heights except $`j=h_v`$. Call a cell containing $`v`$ as an end eligible if its corner has height zero and its other end has height $`-1`$. There are at most two such cells. If neither is eligible we assign no contribution to $`v`$.

To specify the groups, split the derivative in each changing triangle among its three sites. The split uses the actual heights. At the target $`(0,-1,0)`$ assign the reserved transfer to the negative end and (5) to the zero end. If the zero end belongs to a terminal, (5) is absent by definition. For other triangles use the fractions below. Apply the same fraction to every changing entry of the law. Coordinates always follow the displayed order, with an exchange of ends allowed.

| Heights | Corner | First end | Second end |
| --- | --- | --- | --- |
| $`(0,-1,-1)`$ | $`0`$ | $`1/2`$ | $`1/2`$ |
| $`(0,-2,-1)`$ | $`0.08420`$ | $`0.91580`$ | $`0`$ |
| $`(0,-m,-1),\ 3\le m\le16`$ | $`0.88`$ | $`0`$ | $`0.12`$ |
| $`(0,-2,0)`$ | $`0.30`$ | $`0`$ | $`0.70`$ |
| $`(0,-m,0),\ 3\le m\le16`$ | $`0.77445`$ | $`0`$ | $`0.22555`$ |
| $`(0,-1,n),\ n=1,2`$ | $`0`$ | $`0`$ | $`1`$ |
| $`(0,-2,1)`$ | $`1/4`$ | $`0`$ | $`3/4`$ |
| All other changes | $`1`$ | $`0`$ | $`0`$ |

In the last line the varying triples are $`(0,-2,-2)`$, $`(0,-m,n)`$ with $`m>n>0`$ and $`m\ge3`$ in the two nonzero bands, and those with a positive corner of height one. Every assigned site in the table has height in $`[-2,2]`$.

When at least one cell is eligible, the group at $`v`$ takes the indicated fractions from **all three incident cells**, including both eligible cells if present. A transfer assigned to a site in either terminal or to a site with no eligible cell may be discarded, since every possibly adverse term (5) is assigned to a nonterminal site with an eligible cell. We can also discard any part at $`|j|=2`$, for the same reason. No derivative is used twice, since each row sums to one. The choice of whether to use the terms with $`|j|=2`$ will depend only on the other heights at this stage. We prove that the sum for each remaining group, averaged over $`j`$, is nonnegative.

Exchange axes as needed to call an eligible cell $`C`$ with $`v`$ its east end. Label its sites and those of the two remaining cells containing $`v`$ as
```math
 C=(0,1,6),\qquad Y=(6,2,3),\qquad Z=(4,6,5).
```
Site $`6`$ is $`v`$ and the fixed heights at sites $`0,1`$ are $`0,-1`$ respectively. Write $`y_1,y_2`$ for the heights at $`2,3`$ and $`z_1,z_2`$ for those at $`4,5`$. Thus $`Z`$ is eligible exactly when $`(z_1,z_2)=(0,-1)`$.

Freeze the partitions of all cells outside $`C,Y,Z`$. Their conditional probabilities are independent of $`j`$. Together with the terminal identifications they give an equivalence relation, or wiring, on $`0,\ldots,5,7,8`$, where $`7,8`$ label the two terminals. Site $`6`$ is free since it has no other incident cells and is in neither terminal. If the terminals are already joined all contributions vanish.

**Planarity of the wiring.** The six sites around $`v`$ are a hexagon with cyclic order $`0,1,2,3,5,4`$. All the links of the frozen cells are in its closed exterior. To implement each terminal identification we may add all square-lattice edges within that terminal set, since both sets are nearest-neighbour connected. These added edges are also in the closed exterior. In fact no square-lattice edge enters the open hexagon without having $`v`$ as an endpoint. This follows directly by drawing the six incident edges of the triangulation. Thus two distinct classes of the wiring cannot alternate at four positions around this ring. Otherwise they would give disjoint paths joining alternating pairs in a closed disc on the sphere, contrary to planar separation. Paths on the boundary can be moved slightly into the disc while keeping different classes disjoint. Only finitely many edges are needed to witness either connection, including through the exterior terminal.

The function **planar** tests this necessary condition, also allowing the exchange $`2\leftrightarrow3`$ so that the two end heights in $`Y`$ may be sorted. It imposes no restrictions on where a terminal may occur.

**The local calculation.** For a fixed wiring let $`F(i,k,l)`$ be the indicator of a terminal connection when the partitions of $`C,Y,Z`$ are $`i,k,l`$. Adjoin those partitions to the wiring and take the equivalence relation they generate. For a transfer $`a\to b`$ in cell $`D`$ write $`\Delta_D^{ab}F`$ for the difference between $`F`$ at $`b`$ and at $`a`$, keeping the other two arguments fixed. This is always zero or one for transfers under consideration.

Let $`p_D(j)`$ be the vector of the five current probabilities in cell $`D`$ at height $`j`$. For any of the three cells define
```math
 r_D(j)=F(h_D(j))/F(h_D(0)),\qquad D_j=r_D(j)p_D(j).
```
Here $`F`$ on height triples denotes the weight in Section 1. Dividing by the common conditional weight at zero leaves the ratio $`r_C(j)r_Y(j)r_Z(j)`$. In particular $`C`$ contributes $`r/s_1`$ at $`-1`$ and $`r\tau_1`$ at $`1`$.

Write $`\lambda_D^{ab}(j)`$ for the signed rate of the assigned transfer $`a\to b`$, before multiplying by $`\eta'`$. A decreasing empty mass going to all-together is represented by its drop as $`\lambda_D^{04}`$. At $`(0,-2,-1)`$ and $`(0,-2,-2)`$ also move each decreasing pair to all-together. All changes of mixed pairs are from empty to that pair. For (5) take rates $`-H_*,0.02156,0.17990`$ from $`0,2,3`$ to $`4`$, with the end exchange if appropriate. Use the stated fractions of the full rates. In the half assignment the rate is $`(d_*-0.01673)/2`$. The reserved rate is $`0.006`$. Thus **transfers** is specified directly by Section 4 and the grouping rule.

Put $`R_D^{ab}(j)=r_D(j)\lambda_D^{ab}(j)\eta'_D(\alpha)`$, using the clock specific to this transfer in the target case and otherwise the interpolation clock of $`D`$ at height $`j`$. The assertion for the group is
```math
 \sum_{j\in J}\sum_{D}\sum_{a\to b} R_D^{ab}(j)
 \sum_{k,l=0}^4 (D'_j)_k (D''_j)_l\,\Delta_D^{ab}F(k,l)\ \ge\ 0.       \tag{6}
```
In each term $`D',D''`$ are the other two cells in their order of appearance in $`(C,Y,Z)`$. The inner sum is just expectation over their independent partitions, times their two weight ratios. All terms at nonzero $`j`$ are nonnegative. We use $`J=\{0,-1,1,-2,2\}`$ when both side profiles below are exact and $`J=\{0,-1,1\}`$ otherwise. The uncounted transfers are nonnegative.

If neither eligible cell can have a loss in (5), the group is nonnegative. Otherwise choose the axes so an eligible cell allowing that loss is $`C`$. Exchanging the axes and relabelling the two ends of each cell respects the geometry, all laws and the transfer rules. Thus **masks** need only keep tables in which for some $`k,l`$
```math
 F(0,k,l)=0,\qquad F(2,k,l)=F(3,k,l)=1 .
```
If both cells can lose, both derivatives are included in (6). From 3,263 initial wirings, removing crossings, applying the loss condition and keeping one copy of each full table gives 145 cases.

### 5.2. Profiles for arbitrary heights

Each profile records the probabilities and signed rates in a side cell $`D=Y,Z`$ for the required choices of $`j`$, together with the factors $`w_0=1,w_-,w_+`$ and a range for a **positive** number $`x`$. To cover an actual choice of heights we require the recorded probabilities and rates to agree and
```math
 r_D(-1)\ge x w_-,\qquad r_D(1)\ge w_+/x .                           \tag{7}
```
These are the correct directions because all terms at nonzero $`j`$ in (6) are nonnegative. An exact row uses $`x=1`$ and the actual ratios at all five heights, including $`-2,2`$. Use exact rows for both fixed heights in $`[-2,2]`$. Sort the end heights in $`Y`$ since transposing those sites just permutes the wiring labels already allowed. Include a second version for $`Y`$ at $`(-1,0)`$ and $`Z`$ at $`(0,0)`$ for the boundary law in (4). These are the only cases in a side cell in which the zero end of (4) can be in a terminal, since $`v`$ is in neither.

In $`Y`$ also use exact rows for $`(-m,0)`$ and $`(-m,-1)`$ with $`3\le m\le16`$. In $`Z`$ take exact rows when $`|z_1|\le2`$, $`z_2=\pm3,\pm4,\pm5`$. For $`z_1=0`$ add $`z_2=-6,\ldots,-36`$. The last magnitude for each sign and fixed $`z_1`$ covers all larger magnitudes of that sign. Here is why.

* At $`|z_2|\ge5`$ the diagonal weight ratios from height zero to any of the four other heights are constant, since all the factors have index at least three. The square bond used in the ratio has other height $`z_1`$.
* For $`z_1=0,z_2=-m`$, the $`j=0,-1,-2`$ laws stabilise by $`m=17`$. For $`j=1,2`$ the parameter $`\rho_j/\rho_{m-1}`$ of Section 4.2 exceeds ten when $`m\ge36`$, since $`\rho_2>10\rho_{35}`$. All assigned rates have then stabilised too.
* In the remaining cases the larger magnitude beats both $`|j|`$ and $`|z_1|`$. For $`z_1=1,2`$ with negative $`z_2`$, a negative $`j`$ selects the large positive-corner rule, including $`q=1`$ for $`j=-2`$. For $`z_1=-1,-2`$ with positive $`z_2`$, a negative $`j`$ selects the large negative-corner rule with positive height larger than both negative magnitudes. Other cases follow from the one-zero, same-sign and at-least-two-positive rules. No other comparison with the large magnitude affects the law or the assignment.

For the other profiles write $`c_i=\rho_i/\rho_{i-1}`$ for $`i\ge1`$. The product of the two ratios of an edge weight from zero to $`-1,1`$ is $`c_i`$ if the other height has magnitude $`i\ge1`$, and $`f`$ for magnitude zero, on a square edge. On a diagonal these quantities are $`\tau_i/\tau_{i-1}`$ and $`s_1^2`$. Both lists are nondecreasing. To see this for the diagonal use $`\tau_1\ge\tau_0^3`$, $`\tau_1^2\le\tau_0\tau_2`$, $`\tau_2^2\le\tau_1\tau_3`$. For the Bessel list the first three steps are checked directly. For $`i\ge3`$, Section 1.1 and $`\beta^2/4<4/5`$ give
```math
 c_i=\rho_i(2i+\beta\rho_i)/\beta\le
 \frac{i}{i+1}+\frac{\beta^2}{4(i+1)^2}
 \le\frac{i+1}{i+2}\le c_{i+1}.
```

In the next two tables choose $`x=r_D(-1)`$ and a lower bound $`K`$ on $`r_D(-1)r_D(1)`$. Take
```math
 w_0=1,\qquad w_-=1,\qquad w_+=K.
```
The representative in a row gives the probabilities and assigned transfers throughout its class by the rules in Section 4. In particular at $`(j,-m,n)`$ with $`m,n\ge1`$ and $`\max(m,n)\ge3`$, the large mixed laws distinguish the two orders, equality and, for $`m<n`$, the case $`m=1`$. At $`m>n`$, the $`x`$ of (7) is exactly the ratio selecting $`A(x)`$ in Section 4.2. The table keeps these cases separate.

In $`Y`$ let $`m,n`$ be positive, and apply the following rows only when the larger fixed magnitude is at least three. Unlisted endpoints for $`x`$ are zero or infinity.

| Fixed heights | Representative | Range for $`x`$ | $`K`$ |
| --- | --- | --- | --- |
| $`(-m,0)`$, $`m\ge17`$ | $`(-17,0)`$ | $`x\ge r/\rho_{16}`$ | $`c_3f`$ |
| $`(-m,-1)`$, $`m\ge17`$ | $`(-17,-1)`$ | $`x\ge 1/(r\rho_{16})`$ | $`c_3c_1`$ |
| $`(-m,-n)`$, $`m\ge n\ge2`$ | $`(-3,-2)`$ | $`x\ge1/(\rho_1\rho_2)`$ | $`c_3c_2`$ |
| $`(0,n)`$ | $`(0,3)`$ | $`x\le r\rho_3`$ | $`c_3f`$ |
| $`(m,n)`$, $`1\le m\le n`$ | $`(1,3)`$ | $`x\le\rho_1\rho_3`$ | $`c_3c_1`$ |
| $`(-m,n)`$, $`m>n`$, $`A=0.15805`$ | $`(-3,1)`$ | $`1\le x\le2.9`$ | $`c_3c_1`$ |
| $`(-m,n)`$, $`m>n`$, $`A=0.033`$ | $`(-7,1)`$ | $`2.9\le x\le10`$ | $`c_3c_1`$ |
| $`(-m,n)`$, $`m>n`$, $`A=0`$ | $`(-30,1)`$ | $`x\ge10`$ | $`c_3c_1`$ |
| $`(-1,n)`$ | $`(-1,3)`$ | $`x\le\rho_3/r`$ | $`c_3c_1`$ |
| $`(-m,n)`$, $`2\le m<n`$ | $`(-2,3)`$ | $`x\le1`$ | $`c_3c_2`$ |

For example at $`(-m,n)`$ the actual $`x`$ is $`\rho_n/\rho_{m-1}`$, giving the last five ranges. At $`(-m,m)`$ for $`m\ge3`$ both actual ratios equal $`c_m\ge c_3`$. In this case use representative $`(-3,3)`$, taking $`w_-=w_+=c_3`$ and taking the parameter in (7) to be one.

For $`Z`$ it remains to consider $`|z_1|\ge3`$. The diagonal contributes a factor between $`\tau_3`$ and $`1/\tau_3`$ to $`r_Z(-1)`$. Use $`K=c_3s_1^2`$ throughout.

| Fixed heights | Representative | Range for $`x`$ |
| --- | --- | --- |
| $`z_1\ge3`$ | $`(3,0)`$ | $`x\le\rho_3/\tau_3`$ |
| $`z_1\le-3`$, $`z_2\le0`$ | $`(-3,0)`$ | $`x\ge\tau_3/\rho_2`$ |
| $`z_1\le-3`$, $`z_2>0`$ | $`(-3,1)`$ | $`x\ge\tau_3/\rho_2`$ |

In the first row $`Z`$ is empty for all three choices of $`j`$. In the second it is all-together at $`0,-1`$ and links the fixed sites at $`1`$. In the third it links the first site to $`v`$ at $`0,-1`$ and is empty at $`1`$.

### 5.3. Completing the comparison

The two lists in **profiles** have 55 and 90 entries. Set $`X=1-\alpha`$ and $`Y'=\alpha`$. Write a probability interpolated from $`a`$ to $`b`$ as the homogeneous binary form
```math
 \sum_{i=0}^9 \binom{9}{i}[(1-h_i)a+h_i b]X^{9-i}(Y')^i.
```
Use the list $`h_i`$ for the triple or individual target transition in Section 4.1. Write the derivative of the clock in degree eight with coefficients $`9(h_{i+1}-h_i)`$ before the binomial multipliers. These are all positive, checked also by **layer**. Thus every summand of (6) is homogeneous of degree $`D=26`$. Nonnegativity of the 27 coefficients of the sum is sufficient for the entire time interval. All three cells are evaluated at the same time.

With two exact rows we sum the contributions of all five heights using the actual ratios. For other rows we use only $`j=0,-1,1`$. Exchanging the eligible cells when both are eligible does not change this choice, since the other eligible cell always has an exact row. With the substitutions (7), the coefficient of $`X^{D-i}(Y')^i`$ has the form
```math
 C_i+A_i t+B_i/t,\qquad t=x_Y x_Z>0,\quad 0\le i\le D .
```
Here $`A_i,B_i\ge0`$ come from $`j=-1,1`$ respectively and $`C_i`$ from $`j=0`$.

For each coefficient take lower bounds on $`C_i,A_i,B_i`$ and an outer interval for $`t`$. Write $`d=-C_i`$. If $`d\le0`$ or $`4A_iB_i\ge d^2`$ we are done. Otherwise test the left endpoint if positive with nonnegative derivative, or the right endpoint if finite with nonpositive derivative. These tests are sufficient by convexity. A zero middle polynomial can be skipped because the two other polynomials have nonnegative coefficients.

If this first test leaves a sign undecided, subdivide both for exact rows and for ratio tests. In a homogeneous form substitute $`(2X+Y',Y')`$ and $`(X,X+2Y')`$ for $`(X,Y')`$. These substitutions cover the two halves of the interval up to the positive multiplier $`2^D`$. The first takes raw coefficients $`p_j`$ to
```math
 2^{D-i}\sum_{j=0}^i \binom{D-j}{i-j}p_j .
```
Reversing the list before and after the transform gives the second substitution. The multipliers are nonnegative, so lower bounds remain valid. Repeat the same sign test in both halves, using at most ten subdivisions along any branch. **pivotal** covers $`55\cdot90\cdot145=717{,}750`$ combinations. Failure to resolve any required test stops the program.


Thus (6) holds and the sum of derivatives is nonnegative. The probability in (3) for the time-one law still satisfies that lower bound.

## 6. The final marginal and the two colours

The final minus kernels will be used everywhere without a boundary convention. They dominate the active time-one kernels. Given heights they are again sampled independently.

### 6.1. Order and association

At all zeros keep the original law. Otherwise at nonpositive triples use only empty and all-together. The empty mass is zero except when there are two zeros, in which case it equals the time-one $`q`$ at the reflected triple. For one positive height keep the time-one rule with these enlargements.

* With two strictly negative sites always join them.
* At $`(0,-m,n)`$ with $`m,n\ge1`$ put $`q=1/2`$ at equality. For $`(1,2)`$ and $`(2,1)`$ as values of $`(m,n)`$ take $`0.42014`$ and $`0.57986`$, respectively. Elsewhere take one if $`m>n`$, zero if $`m<n`$.
* At $`(-m,0,n)`$ with $`m,n\ge1`$ take one if $`m\ge2`$ and $`D_n`$ if $`m=1`$.

Two or more positive sites still give empty. To check domination, at nonpositive triples other than all zeros the change has only to respect the empty mass. In particular at $`(-1,0,0)`$ the original empty mass is $`\rho_1^2\ge0.149`$, at $`(0,-1,0)`$ the two masses are both $`Q_1`$, and at $`(0,-2,0)`$ we have $`Q_2\le0.15514`$. The finite mixed comparisons needed for domination are verified by **first_checks**.

The law decreases in stochastic order when any height increases. Among nonpositive triples outside all zeros this follows from the empty masses. All such neighbours of the all-zero triple have empty mass at most $`f`$, so their laws dominate the all-zero law as well. In the mixed region the displayed tables decrease as the positive height is increased or a negative height is increased towards zero. For instance $`D_1\ge D_2\ge D_{\ge3}`$ and $`U_1\le U_2\le U_{\ge3}`$. At a step through zero compare with the positive-end values $`Q_1,Q_2,0`$ or the positive-corner values $`0.149,0`$. In particular $`0.42014\ge Q_2`$ and $`1/2\ge Q_1`$.

For a step from zero to one with the other heights nonpositive, the old probability of linking the other two must dominate the new mixed probability. If both others are negative it is one. With one negative $`-m`$ and one zero the nontrivial old probabilities are $`1-Q_1`$, $`1-Q_2`$ or $`1-0.149`$. With a negative end of magnitude one the new probability is either $`1/2`$ or $`U_1`$. With a negative end of magnitude two it is $`0.57986`$ or $`U_2`$. With corner $`-1`$ it is $`D_1`$. Each is covered. At all zeros the all-together mass $`1-f-2(g-f)`$ covers $`0.149`$, and adding the relevant pair also covers $`Q_1`$. This proves the order.

Every kernel is associated. Only the all-zero support is not totally ordered. Its two incomparable nontrivial increasing events are the top together with one proper pair and the top together with the other. Their covariance is the product of the empty and top masses minus $`(g-f)^2`$, checked nonnegative. One can use the order and association for joint increasing functions by conditioning on each independent cell in turn.

### 6.2. A local coupling

Use the plus kernel obtained by replacing $`h`$ with $`-h`$. At triples other than all zeros, couple the two colours so they are never both nonempty. If any site is used by both it must be zero. At two zeros the stipulated empty mass exactly pays the opposite pair probability. With one zero and the other sites of opposite signs, the two nonempty probabilities sum to at most one by the symmetric table at a zero corner and by $`D_i+U_i\le1`$ at a zero end (the other sum is one when the corner magnitude is at least two). At all other triples at least one law is empty.

At all zeros both laws have empty mass $`f`$ and two corner pairs of equal mass $`g-f`$. Match one pair of one colour to the other pair of the other colour with mass $`g-f`$, choosing **either** orientation. All other nonempty outcomes can be matched against emptiness since
```math
 2f+(g-f)=f+g=1 .
```
Thus the only simultaneous use is at a corner, with one colour on $`CE`$ and the other on $`CN`$. We will choose the orientation using the earlier triangles at that site. Each orientation has the same two marginals.

## 7. The infinite-volume contradiction

### 7.1. Limit, association and long connections

We need a translation-invariant limit of the heights under the exponential-decay assumption. We detail the absolute-height argument of [Lammers and Ott](https://arxiv.org/abs/2101.05139) and #352762 to specify what is needed of the diagonal.

For $`w=u`$ or $`s`$ set $`V=-\log w`$ and $`D_w(j)=V(j+1)+V(j-1)-2V(j)`$. This is an even nonnegative function, nonincreasing at nonnegative indices. Indeed $`D_w(0)`$ is minus the logarithm of the square of the first ratio, and $`D_w(j)`$ for $`j>0`$ is minus the logarithm of the corresponding consecutive ratio in Section 5.2.

Now write the heights as $`\sigma_i x_i`$ with $`x_i`$ nonnegative integers and signs $`\sigma_i=\pm1`$, with an additional factor $`1/2`$ at each zero to give it a fair sign. For an edge joining magnitudes $`x,y`$ its weight is $`\exp(C+L\sigma_i\sigma_j)`$ where
```math
 C=-[V(x-y)+V(x+y)]/2,\qquad
 L=[V(x+y)-V(x-y)]/2 .
```
Their mixed forward differences are $`[D_w(x-y)-D_w(x+y+1)]/2`$ and $`[D_w(x-y)+D_w(x+y+1)]/2`$, respectively. Both are nonnegative. By evenness and convexity $`L`$ is nonnegative and increases with each argument. The signs given the magnitudes therefore form a ferromagnetic zero-field Ising model.

By the Griffiths–Kelly–Sherman inequalities all first and second partial derivatives of the logarithm of its partition function in these couplings are nonnegative. The composition with $`L`$ has nonnegative mixed differences. In fact, for a unit square of two magnitudes, the coupling vector at the top corner dominates the bottom vector plus both separate increments. Use monotonicity and integrate the second derivatives along the two increments. The $`C`$ terms and the one-site factors preserve the resulting log-supermodularity, so the magnitude law is associated by FKG. The use of FKG here and below can first be made in bounded height ranges, then passed to the limit by summability using a tree of square edges to the boundary.

Conditioning the exterior of a smaller box to have zero magnitudes is a decreasing event and recovers its pinned law. Thus magnitudes increase stochastically with the box. Consider any product of lower-threshold indicators $`1_{x_i\ge l_i}`$ times a product of signs at a finite set. The conditional mean of the sign product given magnitudes is nonnegative and increasing, by the same Ising inequalities, and is unchanged by padding the box with zero magnitudes. These expectations thus have limits. Taking differences in the thresholds fixes exact magnitudes, then expanding sign indicators in the signs gives all finite joint masses. The variance bound (1) gives tightness. This proves convergence along increasing squares and translation invariance by cofinality. The limiting law $`\mu`$ is symmetric in height. The finite-set conditional specifications pass to the limit because they are functions of finitely many discrete boundary variables and their defining sums are finite. Every finite height assignment has positive conditional probability. The signed heights themselves are associated too, by the FKG lattice condition from log-concavity of $`u,s`$.

Given the limiting heights, the independent final cells of Section 6 give a translation-invariant minus law. It is associated. Indeed at fixed heights association holds by the product construction. The conditional mean of any increasing local test of links is decreasing in the heights, so the signed-height association proves the assertion after averaging. The argument extends to the arm events below by finite connection approximations.

For $`A=[-m,m]^2`$ in $`H=[-n,n]^2`$, a time-one connection in (3) gives a path from $`[-m-2,m+2]^2`$ to distance $`n-2`$ using only cells disjoint from both terminal sets. To see this, stop at the first visit to distance $`n-2`$ and take the portion after the last visit to distance $`m+2`$ before that time. Every cell containing a bond of this portion has maximum-norm diameter one and so avoids the terminals. On those cells the final kernels dominate the time-one kernels. Consequently the final law in $`H`$ satisfies the same probability bound for this shorter crossing. For each fixed outer radius greater than $`m+2`$, first pass to the limit in $`n`$ on the finite crossing event to that radius, then let the radius tend to infinity. By local finiteness,
```math
 \Pr\big([-m-2,m+2]^2\text{ meets an infinite minus component}\big)
 \ge1-\frac{4K}{(2m+1)^2}.                                        \tag{8}
```
In particular there is an infinite minus component almost surely.

### 7.2. Uniqueness for the marginal law

We detail the finite changes used in the Burton–Keane argument. We may prescribe new heights on a finite square $`B`$ and supported partitions on its incident cells while keeping everything else unchanged. Conditional on the exterior heights and the nonincident partitions this has strictly positive probability. The nonincident cells depend only on exterior heights, the conditional height specification has full support, and at fixed heights all cell choices are independent. A finite prescription can also depend on the old data, since the finite set of coordinates has countably many possible values and the new prescription uses only conditional atoms of positive mass. These changes give laws absolutely continuous with respect to the old one.

Decrease the heights on $`B`$ until they are all strictly negative. In every incident cell we can retain every old edge by the order in Section 6. More explicitly take all-together if all three heights are nonpositive. If precisely two are nonpositive take their pair whenever possible, otherwise empty. If both other heights are positive take empty. This preserves all previous edges and connects $`B`$ internally since every pair of strictly negative sites in a cell can be joined. Moreover if an incident cell contains a link between two outside sites, the third site is in $`B`$ and the three are nonpositive. The link can therefore be replaced by a path through $`B`$.


If three or more infinite components coexist with positive probability, a fixed square meets at least three with positive probability. The change just made gives positive probability to an internally connected square whose component splits into at least three infinite pieces when deleting that square and all links of its incident cells. Indeed each original infinite component meeting it has an infinite remnant, and outside those incident cells distinct remnants belonging to distinct original components cannot join. Call this a fork, including the internal connection and the replacement property for outside edges.

Count translates of this square on a spaced grid with disjoint incident cells in a box of side $`L`$. By translation invariance their expected fork count grows as $`L^2`$. Contract all forks to vertices and drop each edge of an incident cell between sites outside its fork, replacing it by its connection through the contracted vertex. Deleting any one fork vertex now gives the specified split. Restrict to a slightly larger box. Each fork vertex separates at least three sets of boundary vertices of its component, following the infinite pieces to their first exits. Take a spanning tree in each finite component and prune it to the minimal subtree containing its boundary vertices. Each fork in it has degree at least three, and all leaves are on the boundary. The total fork count is at most the number of boundary vertices, of order $`L`$, a contradiction.

If exactly two infinite components coexist with positive probability, a fixed square meets both with positive probability. The same change then merges them into one, preserving all links and creating no other infinite component by a finite change. The event of exactly two is translation invariant and measurable up to a null set from the data outside that square and its incident cells. To see this, approximate the event by cylinders in probability with summable errors, translating each cylinder out of the square and away from its incident cells. The errors stay summable, so their limiting indicator equals the given one almost surely. The local change preserves these outside data and gives an absolutely continuous law, which contradicts changing this indicator with positive probability. This proves uniqueness.

### 7.3. Simultaneous construction and arms

Around $`v`$ the six edges in cyclic order are in the directions
```math
 e_1,\ e_2,\ e_2-e_1,\ -e_1,\ -e_2,\ e_1-e_2.
```
They lie in three successive sectors from the cells at $`v,v-e_1,v-e_2`$. In each of the last two sectors $`v`$ is an end and sees at most one colour. Use the sum of the two coordinates of the corner as the level. Given the heights, begin with a blank past below level $`-M'`$ and proceed level by level using Section 6.2. At $`v`$ denote the colours in the west and south sectors by $`w,t`$, allowing blanks. At all zeros use minus on $`CE`$ and plus on $`CN`$ for any simultaneous corner use, except when $`(w,t)=(-,+)`$, in which case reverse it.

If the simultaneous colours on $`CE,CN`$ are $`\sigma,-\sigma`$, alternation would require $`w=\sigma,t=-\sigma`$. The rule excludes this possibility. If the current cell uses just one colour, all three sectors are individually monochromatic or blank. Thus no edge is shared and the colours never alternate around a site. Conditional on the joint past and the heights, the current choices at a level are independent with each colour having its prescribed marginal. It follows by induction that each marginal above the cutoff has the required product law given heights. By taking a subsequence on countably many finite sets as $`M'\to\infty`$ we obtain the simultaneous construction. The fixed height law gives tightness, and both exclusions pass to the limit since they are local.

Take $`B=[-m,m]^2`$ and its boundary circuit $`R`$. An arm from $`I\subset R`$ is an infinite simple path starting on $`I`$ and staying off $`B`$ after its first site. By taking the last exit and using (8) at a smaller radius tending to infinity, the probability of no minus arm from $`R`$ is at most some $`\varepsilon_m\to0`$, chosen positive. At each single site the no-minus-arm probability is at least $`b=\mu(h_0>0)>0`$ by full conditional support.

Put $`\gamma=2(\varepsilon_m/b^3)^{1/4}`$, taking $`m`$ large enough that $`4\gamma<1`$. Cut the circuit in order into three successive shortest arcs having no-minus-arm probability at most $`\gamma`$, then a remainder. Each shortest arc has no-arm probability at least $`b\gamma`$ by removing its last site and using association. If the construction stopped early or the remainder had no-arm probability greater than $`\gamma`$, the whole circuit would have no-arm probability at least $`(b\gamma)^3\gamma=16\varepsilon_m`$ by association. Thus all four arcs have no-arm probability at most $`\gamma`$. The same holds for plus by height reflection.

With positive probability minus arms start on arcs 1 and 3 and plus arms on arcs 2 and 4. The two minus tails cannot be in the same component using only edges with both endpoints off $`B`$. Otherwise there would be a simple finite minus arc between their starting sites, off $`B`$ except at those ends. In the closed disc exterior to the boundary polygon on the sphere, perturb this arc off the two plus arms. This is possible locally at its finitely many common sites since edges are never shared and all incident plus edges there lie on one side of the two arc edges. The perturbed arc separates the plus starting sites, which the plus arms together with infinity connect. This is impossible.

Thus in the minus marginal with positive probability there are two infinite components off $`B`$. Increase all heights in $`B`$ until strictly positive. By the order in Section 6, for every old supported partition we can choose a supported new one contained in it. Indeed the complement of the downward set of that partition is an increasing event whose probability under the old law is strictly less than one. This change destroys all minus edges touching sites of $`B`$ and adds no new edge, including in cells with two outside sites. Deleting finitely many edges leaves an infinite remnant of each of the two outside components. The finite-change argument now contradicts uniqueness. This rules out exponential decay at every $`\beta\ge125000/72007`$ and gives $`T_c\ge72/125`$.

## 8. Arithmetic and sources for the lower endpoint

All Part I computations use integers or fractions of integers. **Box** encloses values between integer multiples of $`10^{-28}`$ by outward rounding. Only strictly positive denominators are used. Start the Bessel recurrence with $`0\le\rho_{100}\le1`$ and iterate downwards. Products then enclose the required $`u,s`$. In **all_nonpositive**, if $`x_i`$ is greatest, $`B_i=d`$ and the corresponding proper pair has probability exactly zero. The test can recognise a tie of $`x_N,x_E`$ at equal ends by symmetry. In remaining cases one may intersect the probability interval obtained by subtraction with the nonnegative axis.

In **layer** we scale each probability and each signed rate by the weight ratio, or by the profile factor in (7). For each of the resulting homogeneous polynomials we enclose its coefficients at the same precision. We store the absolute rate for the one adverse transfer. **pivotal** multiplies lower endpoints of all three factors for favourable terms in (6), and subtracts products of upper endpoints for adverse terms. The common omitted denominator is $`10^{84}`$. The function **indices** selects exactly the contributions with $`\Delta_D^{ab}F=1`$.

Here is why the integer packing in that calculation is exact. Use base $`L=2^{384}`$, representing the coefficients with powers $`0,\ldots,26`$ of $`Y'`$ by the corresponding powers of $`L`$. Multiplication of integers then gives the convolution of coefficient lists. Every input digit is checked to be nonnegative and smaller than $`10^7\cdot10^{28}`$. At any fixed height and wiring there are at most four transfers per cell, 25 pairs of states of the other cells, and at most $`9\cdot10\cdot10=900`$ products of digits per term. Thus even summing over all five heights gives an absolute bound on each output coefficient of
```math
 5\cdot12\cdot25\cdot900\cdot(10^{35})^3 < L/2 .
```
Consecutive centred residues and exact divisions recover the 27 signed coefficients. As a shortcut, **positive_digits** accepts a nonnegative packed integer with at most 27 base digits if every digit is below $`L/2`$. These digits are already centred, so all coefficients are nonnegative by uniqueness. For a profile with a tail it is enough to pass that test on the central term since both other contributions are nonnegative. For each action, **project** groups wirings selecting identical lists of indices to reuse their sum. In particular a packed zero represents only zero coefficients. The endpoints of the product interval for $`t`$ are rounded outwards. **on_range** clears the remaining denominators by integer multiplication. Any unresolved sign test needed for the conclusion stops the certificate.

The framework is adapted from Apache-2.0 contributions in this repository. [PRabahy #335607](https://github.com/lefttosolve2/open-math-agents/pull/335607) at `6c94cc95` gave the reflection triangles, two marginal laws, orientation and four arcs. [qadmium #334926](https://github.com/lefttosolve2/open-math-agents/pull/334926) at `52a5070a` gave the two-copy variance and cluster arguments, with earlier work in [#330616](https://github.com/lefttosolve2/open-math-agents/pull/330616), [#297655](https://github.com/lefttosolve2/open-math-agents/pull/297655), [#226161](https://github.com/lefttosolve2/open-math-agents/pull/226161) and [#283494](https://github.com/lefttosolve2/open-math-agents/pull/283494). The earlier version of this submission at `4b44ec39` introduced pivotal interpolation with tests on the two side cells. [pavel-voronin #352762](https://github.com/lefttosolve2/open-math-agents/pull/352762) at `8093ae8c` supplied the positive definite diagonal comparison, interpolation changes, joint series argument and convergence proof used and modified here. The grouping at the zero end, shared derivatives and the four additional polynomial clocks in (6), geometric diagonal, planar wiring test and reduction (7) extend these arguments. No other submission needs to be executed or assumed correct.

For background see [van Engelenburg and Lis](https://arxiv.org/abs/2110.09465), [Aizenman, Harel, Peled and Shapiro](https://arxiv.org/abs/2110.09498) and [Lammers](https://arxiv.org/abs/2012.09687). The spin comparison uses Ginibre's correlation inequality, the association step FKG and the Ising correlation inequalities, and the planar arguments the ideas of Burton–Keane and Zhang.

## Independent arithmetic checks

I enclosed the necessary Bessel ratios and normalized weights a second way, using the positive series for each $I_n$ through index 45, bounding the first omitted term and tail by the ratio at index 46. All fourteen intervals for the first seven ratios and normalized weights were inside the recurrence enclosures. I also expanded the Fourier cubic on four equal subintervals by affine substitution and power-to-Bernstein conversion, testing both endpoints of the enclosure of its sole varying ratio. All 32 controls were positive. For the first derivative difference in Section 4.1, index one gives a negative control on the full interval. After one midpoint split the independent lower controls are all positive. The second comparison already passes without subdivision.
