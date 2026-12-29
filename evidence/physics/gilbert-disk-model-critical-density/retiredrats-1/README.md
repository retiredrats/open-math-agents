# A single rounding for annular weights in planar Gilbert percolation

For a Poisson process of intensity $\lambda$ in the plane, add the origin and connect points at distance at most one. Write $\lambda_c$ for the critical intensity for the origin to be in an infinite component. The enclosure here is

$$
 \boxed{\quad 0.91655 \le \lambda_c \le 1.995 .\quad}
$$

I propose an improvement of 0.00035 over the lower endpoint of [#401365](https://github.com/lefttosolve2/open-math-agents/pull/401365), for unit connection distance. The upper endpoint remains the registered one from [#386341](https://github.com/lefttosolve2/open-math-agents/pull/386341). The critical intensity remains open.

The previous transfer rounds down a discount averaged over the radial sub-bins, then rounds up after attenuation. I use exact annular numerators to eliminate the first rounding, except on the aperture boundary where the pointwise majorant is still used. I also increase the number of incoming length subdivisions from eight to 12, improve the derivative multiplier and use 60 radial groups and transfer scale 16000. The section on the two incoming lengths derives the new inequalities.

## Reproduction and attribution

Run **python3 -I run.py** with assertions enabled, 64-bit Python 3.12 and NumPy 2.2.6. The program uses one CPU, no network or input files, and less than 2 GiB of memory. Progress is written to standard error. The final line is

    {"interval":["18331/20000","399/200"]}

The lower calculation checks all 2,853,716 retained states, recomputes the discounts from final integer data and compares enclosures with 16 direct sums for the regular kernel and each of four chord buckets. The upper calculation checks the seed and 45 signed inequalities. The starting tables are interpolation data from a preliminary iteration at $0.9158$. They affect only the search. Acceptance uses directed bounds including a uniform roundoff allowance for binary64 matrix products. The final comparisons use integers and rational numbers. The two proofs are independent.

I used OpenAI Codex and adapted [remuonageru's code and proof in #401365](https://github.com/lefttosolve2/open-math-agents/pull/401365) at [31efb0cc](https://github.com/lefttosolve2/open-math-agents/commit/31efb0cc544afbb2a7ac8a3d758baa6d963d7848), under the Apache License 2.0. The quoted predecessors supplied the geometric reduction, starting tables, angular transfer and signed upper witness. The annular weights, derivative constant, search reserve, kernel precision and discretization changes are mine.

That work adapts [Alex-Bouchet's proof and program in #398847](https://github.com/lefttosolve2/open-math-agents/pull/398847) at [5f73d68](https://github.com/lefttosolve2/open-math-agents/commit/5f73d687e98ccd87f347f695de1da3a03da5066b) under the Apache License 2.0. The changes by remuonageru with OpenAI Codex include the lens estimate, band-dependent reductions, an audit of both signed turns against the kernel itself, sparse summation for the terminal bound and a cosine transform with certified basis entries and a roundoff bound. The geometric and probabilistic arguments below retain substantial text from these earlier contributions.

The predecessor adapted [flash631's proof and code](https://github.com/lefttosolve2/open-math-agents/tree/7a706d385fd77c9c9aa46618b520ee55bb6ad21f/evidence/physics/gilbert-disk-model-critical-density/flash631-1) under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Copyright 2026 Guillaume Baud and the Left to Solve contributors. Changes by Alex-Bouchet with Codex (gpt-6.3-astra) include the sub-bin test function, two-sign area reduction and monotone averaging, the 24-part aperture sum, the checks for these estimates and the revised lower bound. The split kernel, sparse transforms and signed upper verifier come from flash631. The smaller radial parts used just for a boundary upper sum have precedent in [lee-pedri's PR 337526](https://github.com/lefttosolve2/open-math-agents/pull/337526). Its sub-bin savings also modify the weight used by the next step.

* The lower proof and code adapt TataSatyaPratheek's [PR 292853](https://github.com/lefttosolve2/open-math-agents/pull/292853) at [7308fa9](https://github.com/lefttosolve2/open-math-agents/commit/7308fa9f61c14e551e94de649c98f5fcf61c2e6a), under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The shortest-path rule, terminal-chord argument and much of the directed geometry come from that work. Changes in #386341 include the two overlap grids, weighted subdivision, a sharper chord test and sparse angular sums reconstructed with three primes. [FMP-engineer's PR 344494](https://github.com/lefttosolve2/open-math-agents/pull/344494) proposes a lower endpoint of $0.911$ on the same problem.
* The upper argument draws on triangular tiles in [thomasharvey94's PR 241947](https://github.com/lefttosolve2/open-math-agents/pull/241947) and queue exploration in [cngilliland's PR 308237](https://github.com/lefttosolve2/open-math-agents/pull/308237), as used in [detochenko's PR 284633](https://github.com/lefttosolve2/open-math-agents/pull/284633). The latter proposes a stronger upper endpoint of $1.899$. The retained upper verifier uses its own vertex-pair counts, signed score bounds and finite induction. No endpoint from another submission is assumed.
* The only lattice threshold used is the independent triangular site theorem of [Bollobás and Riordan, Theorem 14](https://arxiv.org/pdf/math/0412510#page=18). The two proofs use separate notation and can be checked independently.

## Path-exclusion criterion

The following criterion adapts the reverse-lexicographic path-exclusion and terminal-chord argument in [pull request 292853](https://github.com/lefttosolve2/open-math-agents/pull/292853). Let $\lambda>0$. All areas below are planar Lebesgue measures. Write $D_x$ for the closed unit disk centered at $x$ and $B(x,r)$ for the open disk of radius $r$. Disk boundaries have area zero.

A triple $(Z,A,B)$ is **regular** when $0<|Z-A|\le 1$, $0<|A-B|\le 1$, and $|Z-B|>1$. Let $D$ be a positive integer and let $v(Z,A,B)$ be a measurable integer-valued table in $\{1,\ldots,D\}$ on all regular triples. Let $W(b,u,d)\ge 0$ be measurable for $0<b\le 1$, $0\le u\le 1$, and $1<d\le 2$. Define

$$
w_{\max}(b)=\sup_{0\le u\le 1,\ 1<d\le 2} W(b,u,d).
$$

In applying the criterion it is enough to use any verified upper bound in place of this supremum. The table may assign zero to any terminal weight. A **terminal-chord configuration** $(A,B',P)$ has $0<b=|A-B'|\le 1$, $0\le u=|P-B'|\le 1$, and $1<d=|P-A|\le 2$. Only geometrically realizable configurations are required. When $C\notin D_A\cup D_P$ and $0\le s'\le1$, set

$$
\begin{aligned}
Y_l(A,C,P,s')&=\lambda\left|\left\{B\in(D_A\cap D_C)\setminus D_P:
 |B-C|>s',\ v(A,B,C)\ge l\right\}\right|,\\
H(A,C,P,s')&=\sum_{l=1}^{D}\left(1-e^{-Y_l(A,C,P,s')}\right).
\end{aligned}
$$

The triple $(A,B,C)$ is regular throughout this set apart from a null set where an edge has length zero. For a regular triple $(Z,A,B)$ and $C\in D_B\setminus D_A$, write $s=|B-C|$ and

$$
L_0(C)=(D_A\cap D_C)\setminus D_Z.
$$

Suppose there is one constant $0\le\rho<1$ for which the following hold.

**Floor.** For every regular $(Z,A,B)$, with $b=|A-B|$,

$$
w_{\max}(b)\le e^{-\lambda|D_Z\cap B(B,b)|}v(Z,A,B).
\tag{F}
$$

**Regular transfer.** For every regular $(Z,A,B)$,

$$
\lambda\int_{D_B\setminus D_A}
\begin{cases}
W(s,|Z-C|,|Z-B|),&C\in D_Z,\\
e^{-\lambda|L_0(C)\cap B(C,s)|}v(A,B,C),&C\notin D_Z
\end{cases}
\,dC\le\rho\,v(Z,A,B).
\tag{R}
$$

The integration domain is the mixed domain of possible next points. The first branch covers a chord to $Z$ and the second covers all points outside $D_Z$, including points that also lie in still older disks. Boundary and zero-length cases do not change the integral.

**Terminal-chord tax.** For every terminal-chord configuration $(A,B',P)$,

$$
\lambda\int_{D_{B'}\setminus(D_A\cup D_P)}
 H(A,C,P,|B'-C|)\,dC\le\rho\,W(b,u,d).
\tag{T}
$$

In particular, if $W(b,u,d)=0$, condition (T) requires its nonnegative left side to be zero. A common $\rho<1$ must be established directly or obtained as the maximum of finitely many certified ratios with positive denominators, after separately checking every zero-weight case. Strict inequalities pointwise on an infinite domain alone do not establish a common factor.

**Theorem.** Under (F), (R), and (T), the expected size of the origin component is finite at intensity $\lambda$. Consequently $\theta(\lambda)=0$ and $\lambda_c\ge\lambda$.

### Proof

Augment the Poisson process by $x_0=0$. Almost surely it is locally finite and all distinct unordered pairs of points have different distances. For each vertex at graph distance $n$, choose the shortest path $(x_0,x_1,\ldots,x_n)$ minimizing the edge lengths in reverse order, lexicographically. This choice is unique. Every shortest path is chordless, meaning its consecutive vertices have distance at most $1$ and $|x_i-x_j|>1$ when $|i-j|\ge2$.

For $0\le j\le n-2$ let

$$
R_j=\left((D_{x_j}\cap D_{x_{j+2}})\setminus\bigcup_{i<j}D_{x_i}\right)
\cap B(x_{j+2},|x_{j+1}-x_{j+2}|).
$$

No residual Poisson point lies in $R_j$. Such a point would replace $x_{j+1}$ to give a path of the same length with the same later edges and a strictly shorter edge into $x_{j+2}$, contradicting the chosen path. The $R_j$ are disjoint because each point in $R_j$ belongs to $D_{x_j}$ and to no earlier disk.

The multivariate Poisson formula sums ordered distinct $n$-tuples. Its residual process is again Poisson, so emptiness of the disjoint $R_j$ has probability $\prod_{j=0}^{n-2}e^{-\lambda|R_j|}$. There is no factor $1/n!$ because each ordered tuple is summed separately. Equivalently, in the closed disk of radius $n+2$ with $m$ Poisson points, the number $m!/(m-n)!$ of ordered choices cancels the appropriate part of the Poisson factor $1/m!$. The disk contains the path and all its exclusion regions. Thus, if $N_n$ is the number of vertices at graph distance $n$,

$$
\mathbb E N_n\le
\int_{(x_0,\ldots,x_n)\ \mathrm{chordless}}
\prod_{j=0}^{n-2}e^{-\lambda|R_j|}\prod_{i=1}^{n}\lambda\,dx_i.
$$

For $n\ge2$ define $I_n$ by integrating over $(x_1,\ldots,x_n)$ where $(x_0,\ldots,x_{n-1})$ is chordless and $x_n\in D_{x_{n-1}}\setminus D_{x_{n-2}}$. The measure is $\prod_{i=1}^n\lambda\,dx_i$. The integrand is

$$
\left(\prod_{j=0}^{n-3}e^{-\lambda|R_j|}\right)
\begin{cases}
e^{-\lambda|R_{n-2}|}v(x_{n-2},x_{n-1},x_n),
 &x_n\notin\bigcup_{i=0}^{n-3}D_{x_i},\\
W(|x_{n-1}-x_n|,|P-x_n|,|P-x_{n-1}|),
 &x_n\in\bigcup_{i=0}^{n-3}D_{x_i},
\end{cases}
$$

where $P$ is the most recent $x_i$ with $0\le i\le n-3$ and $x_n\in D_{x_i}$. The union is empty when $n=2$. The prefix is chordless, so in the second branch $|P-x_{n-1}|>1$, and the triangle inequality makes it at most $2$. On the chordless paths counted by $N_n$ the first branch applies, and $v\ge1$. Hence $\mathbb E N_n\le I_n$. Also $I_2\le D(\lambda\pi)^2<\infty$.

Fix a chordless prefix through $Z=x_{n-2}$ and $A=x_{n-1}$ and put $O=\bigcup_{i<n-2}D_{x_i}$. In $I_{n+1}$ the intermediate point $B=x_n$ is in $D_A\setminus(D_Z\cup O)$ and $C=x_{n+1}$ is in $D_B\setminus D_A$. Set

$$
f(B)=e^{-\lambda|R_{n-2}(B)|},\qquad
A_0(s)=|(L_0(C)\setminus O)\cap B(C,s)|,\qquad
B_0(s)=|(L_0(C)\cap O)\cap B(C,s)|.
$$

Here $0<f(B)\le1$ and $|L_0(C)\cap B(C,s)|=A_0(s)+B_0(s)$. If $C\in D_Z$, its most recent chord center is $Z$ and its contribution matches the first branch of (R). If $C\in O\setminus D_Z$, the contribution is at most $w_{\max}(s)$. Applying (F) to $(A,B,C)$ bounds it by

$$
e^{-\lambda|D_A\cap B(C,s)|}v(A,B,C)
\le e^{-\lambda|L_0(C)\cap B(C,s)|}v(A,B,C).
$$

If $C\notin D_Z\cup O$, the actual last factor is $e^{-\lambda A_0(s)}v(A,B,C)$. Split it into the second branch of (R), $e^{-\lambda(A_0(s)+B_0(s))}v(A,B,C)$, and the nonnegative excess. After retaining $f(B)$, integrating over $C$ and applying (R) bounds the regular contribution by $\rho$ times the regular branch of $I_n$.

It remains to charge the excess to the terminal-chord branch. Use $f(B)\le1$ and $1-e^{-t}\le t$ for $t\ge0$. Since

$$
\lambda B_0(|B-C|)=\int_{L_0(C)\cap O}
\lambda\,\mathbf1_{\{|B'-C|<|B-C|\}}\,dB',
$$

Tonelli's theorem bounds the excess, for the fixed prefix, by

$$
\int_{C\notin D_A\cup D_Z\cup O}\lambda\,dC
\int_{B'\in L_0(C)\cap O}\lambda\,dB'
\int_{\substack{B\in L_0(C)\setminus O\\|B-C|>|B'-C|}}
\lambda e^{-\lambda A_0(|B-C|)}v(A,B,C)\,dB.
$$

For fixed $C$ and $B'$, put $s'=|B'-C|$ and choose the most recent $x_i=P$ with $i<n-2$ and $B'\in D_P$. This choice depends only on $B'$ and the prefix, and $D_P\subseteq O$. Expand the positive integer weight as $v=\sum_{l=1}^D\mathbf1_{\{v\ge l\}}$. For each $l$ let

$$
E_l=\{B\in L_0(C)\setminus O:|B-C|>s',\ v(A,B,C)\ge l\}
$$

and set $F_l(t)=\lambda|E_l\cap B(C,t)|$. The set $E_l$ lies in $D_C$, and $F_l$ is continuous and nondecreasing because circles have zero planar area. In particular, $F_l(s')=0$ and $F_l(1)=\lambda|E_l|$. Since $E_l\cap B(C,|B-C|)\subseteq(L_0(C)\setminus O)\cap B(C,|B-C|)$, the radial pushforward of $\lambda\,dB$ on $E_l$ gives

$$
\begin{aligned}
\int_{E_l}\lambda e^{-\lambda A_0(|B-C|)}\,dB
&\le\int_{E_l}\lambda e^{-F_l(|B-C|)}\,dB\\
&=\int e^{-F_l(t)}\,dF_l(t)
=\int_0^{F_l(1)}e^{-y}\,dy
=1-e^{-\lambda|E_l|}.
\end{aligned}
$$

The Stieltjes change of variables is valid for a continuous nondecreasing distribution function, including intervals where it is constant. Since $E_l\subseteq(D_A\cap D_C)\setminus D_P$, we have $\lambda|E_l|\le Y_l(A,C,P,s')$. Summing the levels bounds the innermost integral by $H(A,C,P,s')$.

Apply Tonelli again with $B'$ outside. Its domain is $(D_A\setminus D_Z)\cap O$. For each such $B'$, the original $C$ domain is contained in $D_{B'}\setminus(D_A\cup D_P)$. Enlarging to this domain and using (T) bounds the excess by $\rho$ times the terminal-chord branch of $I_n$. This remains valid when the corresponding $W$ is zero, because (T) then forces the entire nonnegative tax integral to vanish. The prefix factor $\prod_{j=0}^{n-3}e^{-\lambda|R_j|}$ was carried through both bounds.

Combining the regular and terminal-chord contributions gives $I_{n+1}\le\rho I_n$ for all $n\ge2$. The expected number in layer one is $\lambda\pi$, so

$$
\mathbb E|\mathcal C(0)|\le1+\lambda\pi+\frac{I_2}{1-\rho}<\infty.
$$

An infinite origin component would give infinite cluster size, so it has probability zero. Monotonicity in intensity gives the stated lower bound on $\lambda_c$. The criterion proves only the bound at intensities for which its inequalities are certified.

## The two incoming lengths and the regular transfer

Let $i$ label the first edge, $m$ the unsigned turn and $j$ the last length $b$ in a regular triple. Partition the first-length bins into eight consecutive bands of equal size and let $g$ be the band of $i$. Split the last length bin into $H=12$ equal radial intervals. Our test function is

$$
 v(Z,A,B) = V_{i,m,j}-c_{g,j,m,q},\qquad
 \frac{j+q/H}{N}< b \le \frac{j+(q+1)/H}{N}.
$$

For each $g,j,m$ the discounts are nonnegative integers, nonincreasing with $q=0,\ldots,H-1$, ending at zero. The program checks this, positivity even at the largest discount and the floor (F) at that discount. The terminal tax (T) can still use the larger table $V$. It suffices that all occurrences of the new weight under the integrals defining $Y_l$ are bounded by the corresponding old weight.

The key to using a single outgoing integral per state is that shorter incoming edges give *two* sources of slack. The next edge can turn through a smaller angle. In the interior, moving the starting point inwards also increases the area of the forbidden lens. We use disjoint sets of sectors for these two gains. First we explain how a regular sector is charged at the nominal upper endpoint of the $b$ bin.

### The next weight

Write $l$ for the next radial bin of $s$ and $m'$ for the next turn. The next first-length index is $i'=\lfloor jF/N\rfloor$, since the grids align. Let $g'$ be its band. Denote by $P_*$ the upper area weight of the sector in units of $\pi/(2N^2M)$ at the largest $b$ in the bin, and by $P_q$ the corresponding weight at the largest $b$ in sub-bin $q$. The outward bounds are monotone and use 24 radial pieces as explained below.

On sectors where $P_0<2l+1$, use the pointwise corner factor $f$ in units of 50000 for the full-lens exponential, and put
$$
 B_s=\left\lceil fV_{i',m',l}/50000\right\rceil.
$$
On all remaining sectors take the grid upper bound $f$ on the **mean** attenuation, still on scale $50000$. Define
$$
 d_l=H^2(2l+1),\qquad
 a_l=\sum_{q=0}^{H-1}(2(lH+q)+1)c_{g',l,m',q}.
$$
The last summand vanishes. The new charge is
$$
 B_s=\left\lceil\frac{f\left(d_lV_{i',m',l}-a_l\right)}{50000d_l}\right\rceil .
$$
In particular $a_l/d_l$ is carried as a fraction through multiplication by the attenuation. Replacing it first by $\lfloor a_l/d_l\rfloor$ as in #401365 can only increase the charge. For instance, a mean reduction $9/16$ on base $101$ with $f=33333$ gives $67$ after the single rounding, against $68$ after both roundings. For example, take $l=0$ and apply a reduction of one to the innermost three quarters of the radial intervals, with zero reduction elsewhere.

The code constructs $a_l$ by a dot product with integer shell weights, then verifies the numerator afresh on the chosen discounts. It also requires $0\le a_l\le d_l\max_q c_{g',l,m',q}$ and pointwise positivity. At a corner it resets $a_l$ to zero for this operation. The numerator including the addition for upward division is bounded by $(D+1)H^2(2N)\cdot50000<2^{63}$. The old rounded reductions enter consistency checks and diagnostic output only.

The relation $V_{i',m',l}-a_l/d_l$ gives the annular mean of the next weight, since the measure in $s$ is proportional to $s\,ds$. At fixed turn the disk $B(B+s e_\theta,s)$ grows by inclusion, so the whole-lens attenuation is nonincreasing in $s$. The next weight is nondecreasing. Their mean product is at most the product of their means. Indeed the expectation of the product of their differences at two independent radii equals twice the covariance and has nonpositive sign. The next weight is constant in the angular variable inside this sector. For a sector that crosses the admissible boundary, extend the formula for that weight to the rectangle and use nonnegativity. The reciprocal kernel cap below remains valid, since the product of the cap with the sector factor bounds one and the unattenuated integral is bounded by this same mean weight.

### Recovering the aperture and the lens

Fix a sector and one sign of its turn. Write $K_0$ for the regular integer row element, in units of $K=16000$, before the optional cap. A forced chord instead has a zero regular element. In a given radial row and band $g$, scan along the angle index $0,\ldots,L$. Record the longest initial segment on which **every** first length in the band has $K_0\ge K$. Record separately the initial segment on which also $K_0$ is no greater than the cap. An empty segment is allowed in the second test. In either segment the final regular kernel is at least $K$, since the cap itself is at least $K$. These tests concern the actual arrays, including geometrically redundant slots.

* At a corner ($P_0<2l+1$) use the first segment. For a turn index in it, the actual area allows us to replace $P_*$ in the regular sum by $P_q$. Each sign saves **at least** $K(P_*-P_q)B_s$ in the numerator, as a difference of upper estimates. This does not assume a lower bound on any lost physical area.
* On other sectors use only the second segment. The finer attenuation below is computed as if the incoming length were $b_+=(j+1)/N$. We can sometimes bound the change from that length to the entire sub-bin, so that the same charge can be multiplied by a factor strictly smaller than one. We need the absence of a cap in this step.

Write $s_0=l/N, s_1=(l+1)/N$, $b_0=j/N$ and $r^2=b^2+s^2+2bs\cos\theta$. Require $b_0>0$ and $r^2\ge1$ even at $b_0,s_0$ and the lower cosine bound. Indeed at $r\ge1$ the two partial derivatives of $r^2$ with respect to positive $b,s$ are positive, since $b,s\le1$. Thus the test suffices throughout the rectangle. For other sectors take the score below to be zero.

Let $\mathcal L(r,s)$ be the intersection area of disks of radii 1 and $s$. Differentiating the circular segment formula below (equivalently using the common chord as the rate of loss with separation) gives
$$
 -\partial_b \mathcal L(r,s)
 = 2\sqrt{1-d^2}\,\frac{b+s\cos\theta}r,
 \qquad d=\frac{r^2+1-s^2}{2r}.
$$
Here $1\le r\le 1+s$, including tangency by continuity. The code rounds $r$ up on the $1/N$ grid at $b_+,s_1$ and the largest cosine. It uses this upper value for the denominator and to bound $d$ from above with $s_0$, since $d$ increases with $r$ and decreases with $s$ here. Round the resulting upper $d$ up on the $1/Q$ grid, $Q=1024$, and use a table of integer square roots rounded down, giving zero if this upper $d$ is at least one. The numerator projection $b+s\cos\theta$ is bounded from below using $b_0$ and the smaller product of the two $s$ endpoints with the lower cosine. This gives the integer score $0\le h_s\le2Q$ of `lens_scores`, with $h_s/Q\le-\partial_b \mathcal L$.

Consequently the full attenuation at any radius and angle in this rectangle is at most its value at $b_+$ times $e^{-x}$, where
$$
 x=\frac{\lambda h_s(H-1-q)}{QHN},\qquad
 1-e^{-x}\ge\frac{x}{1+x}\ge\frac{911 h_s(H-1-q)}{1000 QHN}.
$$
The last step uses $\lambda/(1+2\lambda/N)\ge911/1000$. The other factor of the split kernel remains bounded by the same common upper estimate for the whole state. For a mixed regular sector the floor bound supplies the full attenuation in the same way, as explained below. The multiplier applies **before** passing to means and rounding up to $B_s$, so scaling that rounded upper bound still dominates the actual contribution. This argument does not differentiate an integer enclosure.

### Counting the two signs

Let $d_*$ be the last index of the relevant initial segment and $t$ the angular offset index in the radial row. A sign qualifies when
$$
 |m-t|\le d_* \quad\text{or, for the other sign,}\quad
 \min(m+t+1,2L-m-t-1)\le d_* .
$$
Each qualifying sign counts separately. For the first this is a single interval of $m$. For the second take the prefix $m+t+1\le d_*$ and the suffix $m+t+1\ge\max(L+1,2L-d_*)$, disjoint even at $d_*=L$. The function `turns` sums masses by these interval endpoints. For each $g,j,m$ let $A_q$ be the sum of the qualifying corner masses $(P_*-P_q) B_s$ and $G$ the sum of the qualifying full masses $h_s(2l+1)B_s$. Then a valid combined saving is
$$
 R_q=K\left(A_q+(H-1-q)\left\lfloor\frac{911 G}{1000QHN}\right\rfloor\right).
$$
The code proposes discounts from approximate weights. Since $G\le 2Q(2N^2MD)$, the product $911G$ fits in a signed 64-bit integer, as checked before the transfer. It checks $Z_0c_{g,j,m,q}\le R_q$ anew on the final table and its actual next-weight discounts. All binning additions are of nonnegative integers with totals bounded by $2Q(2N^2MD)<2^{53}$, so they are exact in binary64. The prefix sums use signed 64-bit integers. The two disjoint sector classes and the bound $2N^2MD$ on the total unsigned mass also keep the savings within that range.

The main acceptance test uses the full upper aperture $P_*$ and no lens gain on the current step. From its strict bound $Y_{\rm reg}+\max_d Y_{{\rm ch},d}<Z_0 V_{i,m,j}$ we may subtract $R_q$ on the left and $Z_0 c_{g,j,m,q}$ on the right. This proves a strict bound on every sub-bin. The chord estimates themselves are unchanged.

## Certified lower-bound computation

The finite checks below use $\lambda=91655/100000$ and the criterion (F), (R), (T). The verifier accepts only when its integer assertions hold. The weight search is only a proposal. Directed geometric bounds are built independently of that proposal. The terminal budget, floor and final transfer inequalities are checked using the resulting integer table.

### Grids and directed arithmetic

The state has $a=|Z-A|$, $b=|A-B|$ and unsigned turn $\alpha$ between $A-Z$ and $B-A$. It uses $F=128$ bins for $a$, $N=384$ for $b$ and $L=256$ bins per $\pi$ for $\alpha$. Only the first 172 angle bins are needed. Indeed, if $a,b\le1$ and $|Z-B|>1$, then

$$
|Z-B|^2=a^2+b^2+2ab\cos\alpha>1,\qquad \cos\alpha>-\tfrac12.
$$

A cell is retained if an outward upper bound at its upper $a,b$ endpoints and lower angle endpoint exceeds $1$. This covers all reachable states. On the portion where the squared distance exceeds $1$, it is increasing in both $a$ and $b$. For example, $2b(b+a\cos\alpha)=|Z-B|^2+b^2-a^2>0$. The same test is used for the next edge. Positive length bins are right-closed, the first $u$ bin also includes zero, and angle bins are left-closed with the last endpoint included. The selected distance buckets cover all possible distances in each state cell. Equivalently, the transfer integrals are unaffected by the finite collection of cutpoint surfaces.

The next step uses $N$ radial bins and $M=1024$ angle bins per $\pi$ for each sign of the turn. The radial bins are combined into 60 nonuniform groups, while every fine sector is split into $4\times4$ subcells for the inner-lens calculation. Other grids use $R_B=768$, $R_H=64$, $U=512$, $J=24$ chord-distance bins, four bins for $d=|P-A|\in(1,2]$, and $T=65536$ angle units per $\pi$. The test uses the sub-bin weights $1\le v\le V\le D=12000$ defined above.

For geometric bounds the verifier uses integers with directed rounding. In particular,

$$
\frac{3141592653}{10^9}<\pi<\frac{3141592654}{10^9}.
$$

These rational bounds follow, for example, by applying alternating-series bounds through degree 17 to $\pi=16\arctan(1/5)-4\arctan(1/239)$.

Put $S=10^9$, $P_0=3141592653$, $P_1=3141592654$ and $\pi_+=P_1/S$. The cosine table at scale $S$ uses the degree-20 nested Taylor polynomial on $[0,\pi/2]$ and symmetry. Each rounding error propagated through successive multipliers $x/j$ is bounded by the corresponding product, so the total floor error is less than $\sum_{j\ge0}x^j/j!\le e^{\pi/2}$. The argument rounding loses less than $1+(\pi S-P_0)/2<1.4$ units, and the degree-20 remainder costs less than one unit at scale $S$. A margin of 12 units on each side therefore encloses cosine. The verifier takes monotone envelopes before searching for directed arccosine bounds. It forms tangent bounds at scale $E=10^6$ from directed sine and cosine values and searches those bounds in the proper direction for arctangents.

The exponential table uses scale $10^{11}$, the degree-20 nested polynomial on $[0,2]$, and a 12-unit margin. The same successive-product argument bounds the floors by $e^2$ units and the scaled Taylor remainder is below $10^{11}2^{21}/21!<0.005$. Entries are rounded outward at scale $E$ for arguments indexed in units of $1/G$, where $G=10^5$. The verifier asserts that all requested exponential arguments lie in the tabulated interval. The coarse positive factor is stored at scale $K=16000$, the fine factor at scale $50000$, and the tax at scale $1000$.

### Split regular kernel

Place $A$ at the origin, let $B$ be at distance $b$ and write $C=B+s e_\theta$. For a fine subcell let $t\le s$ be its lower radius. For its coarse group let $s_+\ge s$ be the upper radius. The triangle inequality gives

$$
B(B+t e_\theta,t)\subseteq B(C,s)\subseteq B(B+s_+e_\theta,s_+).
$$

Thus the attenuation in (R) is bounded above by

$$
\exp\{-\lambda|D_A\cap B(B+t e_\theta,t)|\}\,
\exp\{\lambda|D_A\cap D_Z\cap B(B+s_+e_\theta,s_+)|\}.
$$

A sector in the regular mask can contain both points inside and outside $D_Z$. For an actual point $C\in D_Z$ in such a sector, the chord branch of (R) is bounded using (F) on the regular triple $(A,B,C)$, with $s=|B-C|$.

$$
W(s,|Z-C|,|Z-B|)\le w_{\max}(s)
\le e^{-\lambda|D_A\cap B(C,s)|}v(A,B,C).
$$

The inner-disk factor above bounds this full-lens attenuation, and the positive outer factor is at least one. The split bound therefore covers both branches throughout a mixed sector.

For the inner lens, the squared center distance is convex in $b$ and increases with $\cos\theta$. Use the upper cosine at the subcell's lower angle and the upper endpoint $b_+$. These suffice after clamping the distance below by one. Indeed the maximum of the squared distance over $[0,b_+]$ is at an endpoint, and the endpoint at zero gives $t^2\le1$. The code proposes the grid distance with a floating square root, then checks the direction by an integer squared comparison on the $1/6144$ grid. In particular this factor is valid at $b_+$, as used in the lens reduction. For $1\le r<1+t$, the area is

$$
\mathcal L(r,t)=\arccos\frac{r^2+1-t^2}{2r}
+t^2\arccos\frac{r^2+t^2-1}{2rt}
-r\sin\!\left(\arccos\frac{r^2+1-t^2}{2r}\right).
$$

It is zero for $r\ge1+t$. The two positive angle terms are rounded down and the subtracted triangle term up, giving a lower area and hence an upper exponential at scale $50000$. The lens decreases with center separation.

For radial sector $i$ the $j$th of $h=4$ subintervals has annular weight $2(hi+j)+1$. It occurs in $h$ angle subintervals. Thus the sum of all subcell weights is $h^3(2i+1)$. The weighted mean of the integer upper factors is rounded upward. It bounds the integral over a full sector, even when part of the sector is inadmissible. When a smaller admissible-area bound is used, the verifier instead restores the pointwise factor from the lower-radius, lower-angle corner, which bounds every admissible point in that sector. For sectors with a possible area reduction use this corner bound even if the last sub-bin uses the full area. Multiply by the pointwise integer weight at a boundary or the exact annular mean weight otherwise, then round up before summation.

For the positive outer factor, put $C_+=B+s_+e_\theta$ and $r=|C_+-A|$. Here $s_+$ is the upper endpoint of the entire coarse radial group containing the fine sector, including when the group is used to choose a radial row or chord mask. The reachable condition implies $b+s\cos\theta>0$ and $s+b\cos\theta>0$, so increasing $s$ to $s_+$ keeps $r>1$. Outward rounded endpoint distances assign a radial row whose bounds are checked for every retained sector. Flat rows satisfy $r\ge1+s_+$ and have zero lens area. The midpoint direction has displacement bounded by

$$
\epsilon=\frac1{2N}+\frac{\pi_+}{2M}+\frac12\left(\frac{\pi_+}{2M}\right)^2+\frac{20}{10^9}+\frac1{2N10^9}.
$$

The last term allows the midpoint horizontal coordinate to be clamped to a positive integer. The true coordinate is positive on the retained domain. The displacement $\epsilon$ bounds the length-bin midpoint error, direction error, trigonometric rounding and this clamp. Set $x_{\max}=\epsilon/(4/5)<0.01$. If a radial row has integer lower endpoint $R$, measured in units of $1/R_B$, the verifier sets

$$
\Delta_0=\left\lfloor\frac{\epsilon(1+x_{\max}^2)R_B S T}{P_0}\right\rfloor+1,\qquad
\Delta_R=\left\lceil\frac{\Delta_0}{R}\right\rceil+1.
$$

The angle displacement is at most $\arcsin(\epsilon/(R/R_B))$. Integrating $(1-t^2)^{-1/2}\le1+x_{\max}^2$ for $0\le t\le x_{\max}$ proves the displayed bound in units of $\pi/T$. The final unit covers the rounded arctangent, whose directed endpoints are checked explicitly. The regular and chord tables both use this enlargement. For the folded convolution index $k$ arising from $m-t$ or $m+t+1$, the actual unsigned separation $\beta$ is enclosed by

$$
\max\!\left(0,\frac{(k-1)\pi}{L}-\frac{\Delta_R\pi}{T}\right)
\le\beta\le
\min\!\left(\pi,\frac{(k+1)\pi}{L}+\frac{\Delta_R\pi}{T}\right).
$$

At radius $u$ around $A$, an upper half-angle of the outer disk is obtained from

$$
\cos p=\frac{r^2+u^2-s_+^2}{2ru}.
$$

For $r\ge1$ and $u,s_+\le1$ this cosine is nondecreasing in $r$. At fixed lower $r$ its minimum over a radial interval occurs at an endpoint or at $u=\sqrt{r^2-s_+^2}$. Integer square roots and directed inverse cosine give $p_{\mathrm{hi}}$. A lower half-angle $q_{\mathrm{lo}}$ of the complement of $D_Z$ is computed from

$$
q=\arccos\!\left(\operatorname{clip}\frac{1-a^2-u^2}{2au}\right).
$$

Here $\operatorname{clip}$ restricts its argument to $[-1,1]$. The cosine is nonincreasing in both $a$ and $u$ for $0<a,u\le1$, so $q$ is nondecreasing in both and the lower endpoints give a lower bound. At zero endpoints the verifier uses zero. If $\beta$ is an upper bound on the separation of the two arc centers, the guaranteed overlap of arcs with half-widths $p,q$ on the circle is

$$
[p+q-\beta]_+-[|p-q|-\beta]_++[p+q+\beta-2\pi]_+.
$$

It is nonincreasing in $\beta\in[0,\pi]$. Enlarging the first arc and shrinking the complement arc, then subtracting this guaranteed overlap from $2p_{\mathrm{hi}}$, bounds the angular width inside $D_Z$. Annular weights $2j+1$ integrate this over the $U$ radial bins. The program rounds the result up and takes the lesser of it and an independently rounded upper bound for the whole outer lens. A reciprocal of a lower exponential table entry bounds the positive factor.

The integer hinge sums evaluate weighted terms of the form $[h-\Delta_R-(j+1)\,\mathrm{step}]_+$, where $\mathrm{step}=T/L$. A breakpoint is split between its two neighboring grid positions and two cumulative sums evaluate the weighted hinges. At an output grid position this split is exact, since the output cannot lie strictly between those neighbors. The bins hold nonnegative integer contributions with total $\mathrm{step}\,U^2<2^{52}$, so the weighted binning is exact. For the wrap term the code uses $[x]_+=x+[-x]_+$. The two final angle bins use the bound $\beta=\pi$ directly. Thus the signed combination retains the lower bound on overlap without independently rounding its positive and negative terms. The row is further capped by the upward-rounded reciprocal of the smallest associated fine factor. When this cap is active, its product with every fine factor in the row is at least one. The unattenuated regular integrand is at most $v$, and the same bound covers mixed cells by (F), so the cap remains an upper bound.

### Chord masks and areas

A cell is marked as a forced chord only if its entire possible next-point set lies in $D_Z$. If $C_-=B+s_-e_\theta$ and $\Delta s=s_+-s_-$, one test uses $|Z-C_+|+\Delta s$. A second uses the exact interpolation identity, with $w=\Delta s/s_+$,

$$
|Z-C_-|^2=(1-w)|Z-C_+|^2+w|Z-B|^2-\Delta s\,s_-.
$$

The endpoint distances are bounded above by convexity over their rectangular distance ranges. The direction of $C_+-A$ differs from $B-A$ by at most $\arcsin(s_+/r)$, yielding a lower bound on the angle at $A$ used for $|Z-B|$. Increasing the nonnegative difference of the two squared endpoint bounds and the interpolation fraction, while decreasing the subtracted product, preserves the upper bound. The squared distance along the segment is convex, so the larger of its two endpoint bounds covers the whole segment. The code checks the group enclosures and uses the smaller of the two valid chord bounds. If neither proves a chord, the sector remains in the regular mask. Forced-chord and regular masks are complementary.

For an annular fine sector $i$, the full one-sign area is $(2i+1)\pi/(2N^2M)$. Divide a boundary sector into $R=24$ radial intervals. Let $b_+$ be the upper endpoint of the current $b$ sub-bin, let $s_h=(Ri+h+1)/(RN)$ for $0\le h<R$, and let the directed upper turn angle at that radius be $\Theta_h$, where

$$
\Theta_h\ge\pi-\arccos\!\left(\operatorname{clip}
\frac{b_+^2+s_h^2-1}{2b_+s_h}\right).
$$

Writing $\ell=T/M$ and expressing $\Theta_h$ in units of $\pi/T$, the integer area weight for angle bin $m$ is

$$
W_p=\left\lceil\frac{\sum_{h=0}^{R-1}(2(Ri+h)+1)
\min\{\ell,\max(0,\Theta_h-m\ell)\}}{R^2\ell}\right\rceil.
$$

It bounds the admissible area in the same units as $2i+1$ and never exceeds that full-sector weight. Summing both turn signs gives the complete integral. In the three angular-cap calculations, a disk of radius $R$ at separation $d$ has boundary cosine

$$
f(r)=\frac{d^2+r^2-R^2}{2dr}.
$$

Its minimum on a radial interval occurs at an endpoint or at $r=\sqrt{d^2-R^2}$. The latter half-angle is $\arcsin(R/d)$. The separation is replaced by its lower bound only where $d\ge1\ge r$ and $R\le1$, making $\partial f/\partial d=(d^2-r^2+R^2)/(2d^2r)\ge0$. The zero-radius limit is handled separately.

### Terminal tax and budget

The tax table encloses the sets in $Y_l$ using $64$ bins each for $r=|A-C|$ and $d=|P-A|$ on $[1,2]$, $96$ radial and $128$ signed angular bins around $C$ for $B$, $16$ bins for $q=|P-C|$ on $[1,2]$, $16$ bins for $|\angle ACP|$ on $[0,3\pi/4]$, and $32$ bins for $s'=|B'-C|$. All cell areas and angles are rounded outward. For a tax cell, the largest undiscounted candidate weight $V$ on every overlapping state bin is rounded up to a multiple of $40$. Thus, with $\widehat v=\lceil V/40\rceil$ and $D/40=300$,

$$
H\le40\sum_{k=1}^{300}\left(1-\exp\left[-\lambda\left|\{B\in(D_A\cap D_C)\setminus D_P:\ |B-C|>s',\ \widehat v\ge k\}\right|\right]\right).
$$

The right side is bounded by replacing each set by a union of whole polar cells, except for a certified part removed inside $D_P$. Reflecting the entire $C$-centered picture across the line $CA$ if needed makes the direction of $P$ nonnegative. The $128$ signed $B$-angle cells still cover both sides of $CA$, so this reflection loses no configurations. The histogram stores each radial cell in every $s'$ threshold bin it can meet, using its upper radial endpoint. This safely includes the possibly partial cell at $|B-C|=s'$. Reverse cumulative sums in radial threshold and weight level bound all required $Y_l$. For a polar radius $s$ and angle $\psi$ from $C$ toward $A$,

$$
|A-B|^2=r^2+s^2-2rs\cos\psi,\qquad
\theta=|\psi|+\arctan\frac{s\sin|\psi|}{r-s\cos\psi}.
$$

The extrema used for the first distance include the radial stationary point $s=r\cos\psi$. The angle increases with $s$ and $|\psi|$ and decreases with $r$ on the lens. Directed bounds on these quantities select every possibly intersected state cell. The outer angular boundary of $D_A$ uses the cap formula above. For a $q$ bucket with upper endpoint $q_+$ and a radial subinterval $[s_0,s_1]$, a lower half-angle of $D_P$ is the smaller of the directed lower angles at $s_0,s_1$. This works because the boundary cosine is nondecreasing in $q\ge1$ and has no interior maximum in $s$. If the direction of $P$ from $C$ ranges over $[\alpha_0,\alpha_1]$, the common arc

$$
[\alpha_1-\theta_{P,\mathrm{lo}},\ \alpha_0+\theta_{P,\mathrm{lo}}]
$$

is inside $D_P$ for the whole parameter cell. Its intersection with the outer $D_A$ arc can be subtracted from the latter's area. If the $q$ or angle bounds lie outside the tabulated domain, the full lens bound is used. For each threshold and weight level, an upward-rounded area is converted through a downward exponential bound to an upward bound on $1-e^{-Y_l}$. These values are summed and rounded upward at scale $1000$.

To integrate (T), put $A=(0,0)$, $B'=(b,0)$, $P=(d\cos\gamma,d\sin\gamma)$ and $C=(r\cos\phi,r\sin\phi)$. Reflection permits $0\le\gamma\le\pi/2$. This angle is at most $\pi/2$ because $d>1$, $b\le1$ and $|P-B'|\le1$. Set $\delta=\phi-\gamma$. The tax lookup uses 64 bins for $|\delta|\in[0,\pi]$ and the outer integration uses 64 bins for $\gamma\in[0,\pi/2]$. The disk $D_P$ occupies the exact angular interval $|\delta|\le\omega$, where

$$
\cos\omega=\frac{r^2+d^2-1}{2rd}.
$$

The minimum of $\omega$ over a rectangle in $r,d\in[1,2]$ is obtained from the four corner cosine values. Subtracting this common inner interval from each shifted angular cell is safe. For the table lookup,

$$
q^2=r^2+d^2-2rd\cos|\delta|,\qquad
\cot|\angle ACP|=\frac{r/d-\cos|\delta|}{\sin|\delta|}.
$$

The upper bound for $q^2$ is the maximum of the four $(r,d)$ corner values at the upper $|\delta|$ endpoint. The angle bounds use the appropriate $r,d$ corners, both angular endpoints and, if present, the stationary angle satisfying $\cos|\delta|=d/r$. Directed arctangent bounds handle the quadrants. All overlapping angle buckets are maximized, and the $q$ bucket is chosen using the upper distance. If a lookup cannot be covered, the full-lens table is used.

For each of 96 bins in $b$, 24 in $u=|P-B'|$, and four in $d$, the angular range of $C$ in $D_{B'}\setminus D_A$ is enclosed by the cap formula. On a $\gamma$ bin, the shifted window is enlarged to $[-\theta_{\mathrm{hi}}-\gamma_1,\theta_{\mathrm{hi}}-\gamma_0]$. The lower bound on $s'=|B'-C|$ uses the smallest absolute $\phi=\gamma+\delta$ in the cell and

$$
(s')^2=(r-b)^2+2rb(1-\cos\phi).
$$

Here the lower radial endpoint is at least the upper $b$ endpoint. The admissible $d$ and $\gamma$ bins are bounded using $d\le b+u$ and the cap for $|P-B'|\le u$. A prefix maximum in $\gamma$ and maximum over each $d$ bucket cover all configurations. Annular weights integrate the outward cell bounds and the result is rounded upward. If the resulting integer sum is $M_{\mathrm{tax}}>0$, the stored budget is

$$
\left\lfloor\frac{M_{\mathrm{tax}}\,91655\,3141592654}{2T\,64^2\,1000\,100000\,10^9}\right\rfloor+1.
$$

It is strictly larger than the resulting upper bound. If the numerator is zero the budget is zero, so the tax upper bound is also zero. Infeasible cells may likewise have zero budget. Taking a cumulative maximum over $u$ preserves all upper bounds.

Write the resulting integer budget as $w_{\mathrm{bud}}(b,u,d)$, and let $K=16000$. For each $d$ bucket, define $w_d(b)=w_{\mathrm{bud}}(b,1,d)$ and choose the nondecreasing integer $\psi_d(u)$ by upward rounding the largest applicable $K w_{\mathrm{bud}}(b,u,d)/w_d(b)$, with $\psi_d(1)=K$ when some $w_d$ is positive. Zero denominators are omitted only when their entire budget row is zero. The code checks

$$
w_d(b)\psi_d(u)\ge K w_{\mathrm{bud}}(b,u,d),\qquad
W(b,u,d)=\frac{w_d(b)\psi_d(u)}K,\qquad
W(b,u,d)\le w_d(b).
$$

It also checks the floor at the smallest sub-bin weight using $w_{\max}(b)=\max_d w_d(b)$ and an integer lower bound on $e^{-\lambda|D_Z\cap B(B,b)|}$. That lower bound uses an outward upper lens area with the lower center distance and upper radius in the state cell.

Only cells with positive angular width before the exclusion of $D_P$ need to be summed. We collect their indices by the bin of $\gamma$, subtract the guaranteed excluded angle in each, then perform the same integer sum over the other indices within each group. A missing group has sum zero. The upward maximum over angle bins and the remaining tests use this full table.

### Summing the two signs with a directed allowance

For each current state, each next sector contributes its outward area weight and either a regular kernel weight times the rounded fine factor and applicable upper weight, or a forced-chord kernel weight times $w_d$. The masks are complementary. The chord contribution uses the maximum over every distance bucket meeting the certified current distance interval. Every integer histogram slot is indexed by its coarse row, current $b$ bin and angular offset. Only occupied slots are stored, with each assigned to one row block. The total per $b$ for one sign is at most $2N^2 MD<2^{52}$ so summing these nonnegative integers in binary64 is exact. Each occupied slot is checked before conversion to unsigned 32-bit.

Write $G_j$ for the integer kernel of a single row on $j=0,\ldots,L$ and $H_t$ for its one-sign histogram on $t=0,\ldots,L/2-1$. Extend $G$ by even reflection to the cyclic group of order $2L=512$, and $H$ by $H_{-1-t}=H_t$, setting unused bins to zero. Our required quantity at $m$ is the sum over rows of

$$
 \sum_t H_t(G_{m-t}+G_{m+t+1}).
$$

This is the cyclic convolution, with $t$ here restricted to the original range. Put $x=\pi/L$. For $h=0,\ldots,L-1$ compute

$$
 A_h=\sum_{j=0}^L a_j G_j\cos(jhx),\qquad
 T_h=2\sum_{t=0}^{L/2-1}H_t\cos((t+1/2)hx)
$$

where $a_0=a_L=1$ and otherwise $a_j=2$. The answer is

$$
 \frac{1}{L}\sum_{h=0}^{L-1} b_h\cos((m+1/2)hx)
     \sum_{\text{rows}} A_h T_h ,
 \qquad b_0=1/2,\quad b_h=1\ (h>0).
$$

Indeed the finite Fourier transform with negative sign gives $A_h$ and $e^{ihx/2}T_h$. The frequency $L$ of the histogram vanishes, and pairing opposite frequencies in inversion gives the formula. Equivalently the identity follows by summing the geometric series of the $2L$ roots of unity. The row sum is done in blocks of up to 128 rows with at most 128 blocks.

Here is a uniform roundoff bound for this formula. We use round-to-nearest IEEE binary64 sums and products, including ordinary dot products in any order, with fused operations allowed. The approximate search may use lower precision. The final enclosure uses only binary64 for these matrix products.

1. The cosine table is constructed at integer scale $2^{100}$ by half-angle square roots and reflection. For the first quadrant use the positive square root of $(1+\cos 2z)/2$. Each integer square root rounds down, so increment the upper endpoint by one. The code checks the resulting interval lies within $2^{-52}$ of the selected dyadic with denominator $2^{52}$. The powers of two in the matrices are exact. Each expanded term uses three cosines, so their product has absolute perturbation at most $(1+2^{-52})^3-1$.
2. Each path from a product to an output has fewer than 4096 roundings, even counting both forward dot products in full, the row dot product, block accumulation and inverse dot product. With $u=2^{-53}$ the resulting relative factor for each expanded term differs from one by at most $4096u/(1-4096u)<2^{-40}$. This follows by assigning a multiplicative factor to each rounded elementary operation and distributing the additions, and needs no relative lower bound on the final answer. There is no underflow: starting with integer inputs the finest dyadic denominator on any path divides $2^{52+52+52+9}$, and rounding to binary64 retains that property. All sums of absolute values are far below overflow.
3. Combining the two errors costs less than $2^{-39}$ per product of three cosines in **absolute** units. Let $A$ be the largest kernel element and $B$ the total one-sign histogram mass for the current $b$, over all rows. Removing all cosines leaves coefficient sum at most $(2L A)(2B)$, since $\sum b_h/L\le 1$. Hence the absolute error in the result $y$ is at most $4L A B\,2^{-39}\le AB\,2^{-29}$. The code uses
$$
 p=1+\left\lceil AB/2^{28}\right\rceil,\qquad
 Y=\lfloor y\rfloor+p .
$$
The exact integer sum is in $[Y-2p,Y]$. This remains valid at zero mass.

These estimates apply independently to the regular and each chord sum. We compare 16 grid entries, covering both turn signs and all chord buckets, with direct ungrouped integer sums. This is a check on the implementation. The uniform bound above supplies the enclosure at **all** states. Representative signed 64-bit checks with $R_F=6144$ and $\mathrm{LCM}=384$ are

$$
\begin{aligned}
9R_F^2(S+12)&<2^{63},\\
4R_B^2U^2(S/1000)&<2^{63},\\
6TU^2\left(\left\lfloor\frac{G\,91655\,P_1}{100000S}\right\rfloor+1\right)&<2^{63},\\
9S\,\mathrm{LCM}^2&<2^{63},\\
2TR_H(4R_H)(D\cdot1000)&<2^{63}.
\end{aligned}
$$

These cover representative squared-distance, lens, hinge and tax intermediates. The program asserts the other index, product and denominator bounds as well.

Let $Y_{\mathrm{reg}}$ and $Y_{{\mathrm{ch}},d}$ be the upper sums, and define

$$
Z_0=\left\lfloor\frac{2N^2MK\,100000\,10^9}{91655\cdot3141592654}\right\rfloor.
$$

On each retained state the acceptance check is the strict integer inequality

$$
Y_{\mathrm{reg}}+\max_{d\ {\mathrm{feasible}}}Y_{{\mathrm{ch}},d}<Z_0V_{i,m,j}.
$$

The upper bound on $\pi$ and the verified sub-bin reductions make this sufficient for (R). The floor is checked on every retained state, the factored budget dominates the strictly rounded positive tax bounds, and every zero tax budget has zero certified numerator. Since the number of cells is finite, successful strict integer comparisons give one common $\rho<1$ for (R) and (T), including the zero-weight cases. The analytical theorem then gives $\lambda_c\ge91655/100000$.

## Certified upper bound by signed tile exploration

The exploration of hexagonal cells follows the queue argument of cngilliland in [pull request 308237](https://github.com/lefttosolve2/open-math-agents/pull/308237), as adapted in detochenko's [pull request 284633](https://github.com/lefttosolve2/open-math-agents/pull/284633). The use of guaranteed links between finite tiles is related to [pull request 241947](https://github.com/lefttosolve2/open-math-agents/pull/241947). The following proof uses its own signed tests and keeps only links guaranteed by the tile geometry.

The certified parameters are $\lambda_+=399/200$, $n=640$, $p_0=419/1000$ and $d=19/25$. Let $Q=10^9$. The triangular lattice of cell centers has spacing $d$. Its Voronoi cells are regular hexagons with area $d^2\sqrt3/2$ and diameter $2d/\sqrt3<1$. In each cell the verifier works with an independent Poisson cloud of rational mean

$$
\mu=10^{-8}\left\lfloor10^8\lambda_+\frac{361\sqrt3}{1250}\right\rfloor.
$$

It verifies this floor by integer squares. This process is obtained by thinning the intensity-$\lambda_+$ process. Partition each hexagon into $M=6n^2$ equal-area equilateral triangles. Each tile has circumradius $d/(3n)$. Connect all points in one cell, and connect points in neighboring cells only when their two tiles have maximum mutual distance at most $1$. This graph is a subgraph of the Gilbert graph. All tile counts are independent Poisson variables of mean $\mu/M$, and all events below depend only on those counts.

### Seed and finite exploration

At the origin cell require every tile to contain a point. This event has positive probability and is independent of all other cells. A tile in an adjacent cell is the translate by a lattice vector of a tile in the seed. Any two points in those corresponding tiles have distance at most $d+2d/(3n)<1$, which is checked in integer arithmetic. Thus, under the seed event, a neighboring cloud is linked to the seed exactly when it is nonempty. The seed is a clique and connects to the added origin. The six seed tests are independent and each succeeds with probability $1-e^{-\mu}$. The verifier proves this is strictly greater than $1/2$ and at least $p_0$.

In a finite lattice ball test the six neighbors of the seed. Stop if a successful test discovers the outer layer. Otherwise queue successes and discard failures. Then expand only queued interior cells in first-in, first-out order, testing each previously untested neighboring cell once, and stop on discovering the outer layer. A successful test means that the two clouds have a link under the prescribed sufficient tile test (G). A failed test permanently discards that cell. Only cell identities and success or failure outcomes enter the recorded history. No tile count or location is revealed. In the incoming-edge frame a nonseed expansion has at most three fresh directions $-1,0,1$ in multiples of $60^\circ$. Its parent and their two common neighboring cells are already known, since the parent tested all previously untested neighbors when it was expanded.

A possible history is exactly the intersection of the recorded tests and the seed event. In particular, adjacency by itself imposes no condition. Remove the seed and require its successful children to be nonempty. The remaining successful tests form a forest, each failed test is a leaf, and each successful vertex has at most three children. Cutting a successful edge separates two independent cloud systems before that edge is imposed. Nonemptiness at every successful vertex may be included explicitly because its incident successful test already implies it. The root of each detached component is treated as nonempty.

### Five scores and the detached-component induction

For a tile $t$ in a cell, let $a_j(t)$ be the fraction of tiles in neighbor direction $j$ that are guaranteed linked to $t$. For a cloud $P$, let $A_j(P)$ be the union of all such neighbor tiles reached from occupied tiles of $P$, and let $\nu$ be normalized cell area. Put

$$
z(P)=1-e^{-\mu\nu(A_0(P))},\qquad
h(t)\le1-e^{-\mu a_0(t)}.
$$

For every occupied $t$, $z(P)\ge h(t)$. The first signed score is $s_0(t)=h(t)-p_0$, rounded down. Four further scores correspond to the fresh-direction classes $J=\{0\}$, $\{0,1\}$, $\{-1,1\}$ and $\{-1,0,1\}$. The orientation-independent estimate below allows us to rotate and reflect these classes to cover every nonempty subset of the three directions.

Fix one class $J$ with $k=|J|$. Sort the tiles by increasing $\sum_{j\in J}a_j(t)$ and group equal rounded values. Let $q_i$ be the fraction of tiles through group $i$, and let $v_i$ be an upper bound on $\exp(-\mu\sum_{j\in J}a_j(t))$ in that group. Then $v_i$ is nonincreasing. For a fresh nonempty cloud $Y$ let $T$ be its highest occupied group, and set $c=2^{-k}$. Given such a $Y$, the probability that all the fresh neighbors in $J$ fail is

$$
F_J(Y)=\exp\!\left(-\mu\sum_{j\in J}\nu(A_j(Y))\right)\le v_T.
$$

For $S_i$ equal to the first $i$ groups, independence of the Poisson counts inside and outside $S_i$ gives

$$
\Pr(Y\hbox{ hits }P,\ T\le i)
=e^{-\mu(1-q_i)}\bigl(1-e^{-\mu\nu(A_0(P)\cap S_i)}\bigr)
\le e^{-\mu(1-q_i)}\min\{z(P),1-e^{-\mu q_i}\}.
$$

The empty cloud never hits. The bound on the intersection uses only $z(P)$ and $q_i$, so it does not retain the orientation of the incoming region. We may therefore rotate or reflect the fresh cell's outgoing coverage histogram to use the representative direction classes above, including for singleton sets. Summation by parts gives the unconditional signed bound

$$
\begin{aligned}
\mathbb E_Y[\mathbf1_{\{Y\text{ hits }P\}}(F_J(Y)-c)]
&\le\Psi_J(z(P)),\\
\Psi_J(z)&=(v_{\mathrm{last}}-c)z+
\sum_{i<\mathrm{last}}(v_i-v_{i+1})
 e^{-\mu(1-q_i)}\min\{z,1-e^{-\mu q_i}\}.
\end{aligned}
$$

Every difference $v_i-v_{i+1}$ is nonnegative. The program rounds each tail and breakpoint upward and sets

$$
s_J(t)\le-\max_{h(t)\le z\le1}\Psi_J(z).
$$

Because the displayed upper function is piecewise linear, its maximum occurs at $h(t)$, $1$, or an intervening breakpoint. The verifier checks all these points by exact prefix slopes and suffix maxima. The maximization is performed before division by the hit probability. In particular, the negative coefficient $v_{\mathrm{last}}-c$ is retained with its sign.

For any of the five scores $s$, define for a cloud $P$

$$
U(P)=\max_{t\text{ occupied}}s(t)_+,\qquad
V_F(P)=\min_{t\text{ occupied}}(-s(t))_+
 \exp\!\left(-\mu\sum_{j\in F}a_j(t)\right),
$$

with both zero for the empty cloud. Put $H=\mathbb EU$ and $P_0=\Pr(\text{no tile with }s\ge0\text{ is occupied})$. For each possible set $F$ of $f$ failed leaves the program checks, for some $\alpha\in\{0,1/20,\ldots,19/20\}$,

$$
(1-\alpha)H e^{-\mu f}p_0^{3-f}
>\mathbb E\left[\left(V_F-\frac{\alpha H e^{-\mu f}}{P_0}\right)_+\right].
\tag{U}
$$

The nine patterns checked, up to reflection and rotation of a cut edge, are

$$
\varnothing,\quad\{1\},\quad\{2\},\quad\{3\},\quad
\{1,5\},\quad\{1,2\},\quad\{2,3\},\quad\{2,4\},\quad\{2,3,4\}.
$$

They include all feasible failed-leaf sets after deleting an incident successful edge. There are at most three remaining incident tests. When the cut edge is a child edge the possible failed directions are subsets of $\{-1,1\}$, $\{1,2\}$ or their reflections. When it is the parent edge they are subsets of $\{2,3,4\}$. Rotations preserve the tile construction and the tested scores.

We prove by induction on the size of a detached component that its endpoint has expected probability at least $p_0$ of hitting an independent fresh cloud. At the endpoint $P$, integrating out failed leaves and independently normalized successful subcomponents gives a density proportional to

$$
\mathbf1_{P\ne\varnothing}D(P)G(P),\quad
D(P)=e^{-\mu\sum_{j\in F}\nu(A_j(P))},\quad
G(P)=\prod_{i=1}^{k}g_i(P),\qquad k+f\le3.
$$

Here $g_i(P)$ is the probability of linking $P$ to the independently normalized smaller successful component. It is increasing in the tile counts, lies in $[0,1]$, and has ordinary Poisson expectation at least $p_0$ by the induction hypothesis on the opposite side of the cut. For $k=0$, set $G=1$. The seed is removed before this induction. Conditioning on nonemptiness is included in the displayed density and does not require an association inequality for a conditioned law.

Let $S(P)=\max_{t\text{ occupied}}s(t)$. Since $D(P)\ge e^{-\mu f}$, and for each occupied $t$ the failure probability is at most $e^{-\mu\sum_{j\in F}a_j(t)}$, the signed expectation is bounded below by

$$
\mathbb E[\mathbf1_{P\ne\varnothing}S(P)D(P)G(P)]
\ge e^{-\mu f}\mathbb E[UG]-\mathbb E[V_FG].
$$

The ordinary tile counts are independent. For increasing functions of finitely many independent counts, association follows from the one-variable covariance inequality and induction over the coordinates. Applying it to $U,g_1,\ldots,g_k$ yields

$$
\mathbb E[UG]\ge H\prod_i\mathbb Eg_i\ge H p_0^{3-f}.
$$

Let $B$ be $P$ restricted to the negative-score tiles. The variables determining $U$ are independent of $B$, while $G(P)\ge G(B)$, so $\mathbb E[UG]\ge H\mathbb E[G(B)]$. Combine these two lower bounds with weights $1-\alpha$ and $\alpha$. The loss $V_F$ can be positive only when no nonnegative-score tile is occupied. That event is independent of $B$, and on it $P=B$. Consequently, for $c_F=\alpha H e^{-\mu f}/P_0$,

$$
\mathbb E[V_FG]\le\mathbb E[(V_F-c_F)_+]+c_FP_0\,\mathbb E[G(B)].
$$

The last term cancels the $\alpha$ part of the gain. Inequality (U) makes the signed expectation strictly positive. For $s_0$ this implies the detached hit bound, completing the induction, including the one-vertex base case. For each $s_J$, the same argument and $\Psi_J(z(P))\le-S(P)$ give a strictly negative signed excess after imposing any possible history.

### From the signed tests to percolation

Just before expanding a nonseed cell $Y$, detach its incoming successful edge. The parent component obeys the preceding induction and $Y$ has its ordinary independent Poisson law before the edge is reimposed. The incoming hit has positive probability. For a nonempty fresh subset $J$, the signed argument shows that the conditional probability that every test in $J$ fails is strictly below $2^{-|J|}$. These statements remain true after conditioning on any recorded positive-probability history, since the history contains no additional information.

For a seed child the incoming region is the whole child cell, so $z_{\mathrm{seed}}=1-e^{-\mu}$. Each checked score has $H>0$, because the left side of (U) is positive. Thus some tile has $s_J(t)>0$. Since $h(t)\le z_{\mathrm{seed}}$, this implies $\Psi_J(z_{\mathrm{seed}})<0$. Dividing by $z_{\mathrm{seed}}>0$ gives a strictly negative conditional excess. The same joint-failure bound follows without treating the seed as a degree-three vertex.

There are finitely many scores and failed patterns. After removing common branch-normalization constants, the denominator for a nonseed child is $\mathbb E[\mathbf1_{P\ne\varnothing}D(P)G(P)z(P)]\in(0,1]$. A strict unnormalized margin $\Delta$ therefore bounds the conditional excess above by $-\Delta$. Together with the seed bounds and the strict seed-test margin, the finitely many certified margins give a single $p>1/2$ such that every nonempty set of $k\le3$ fresh tests fails with conditional probability at most $(1-p)^k$, for every finite history and every exploration radius. The exact value of $p$ is not needed.

Compare the exploration to independent site percolation on the triangular lattice with parameter $p$. In a finite ball, define a hybrid with the first $j$ expansion blocks using the real tests and all later blocks using fresh independent ideal site coins. Compare it to the hybrid with $j+1$ real blocks, conditioning on their common real prefix. Give the remaining, as yet untested sites fresh independent ideal coins and fix the outcomes outside the current block. The event of reaching the outer layer is then either already decided or is the event that at least one site in a fixed subset of the current block succeeds. To see this, take a successful route and keep the suffix after its last current-block site. That suffix uses only fixed ideal sites. The joint-failure bound proves that replacing the current ideal block by the real block cannot decrease the crossing probability. Iterating the hybrids, including the seed block, compares the fully real exploration to the ideal site process.

By [Bollobás and Riordan, Theorem 14](https://arxiv.org/pdf/math/0412510#page=18), independent triangular site percolation with $p>1/2$ has positive probability of an infinite open cluster. Hence every finite exploration reaches its outer layer with a probability bounded below by a positive constant independent of its radius, after including the positive seed probability. For each radius, exploration success implies that the actual guaranteed-link graph reaches that layer. The exploration rules may depend on the radius, but the actual graph-reach events are nested as radius increases. Their intersection therefore has positive probability, and local finiteness implies an infinite cluster. Since the constructed graph is a subgraph of the Gilbert graph at intensity $\lambda_+$, this proves $\lambda_c\le\lambda_+$.

### Exact tile coverage

Use a $60^\circ$ coordinate basis whose vectors have length $d/(\sqrt3\,n)$. In the coordinate square indexed by $(i,j)$, the vertices for type $t=1$ are $(i,j)$, $(i+1,j)$ and $(i,j+1)$. For type $t=2$ they are $(i+1,j+1)$, $(i+1,j)$ and $(i,j+1)$. Their center has coordinates $(i+t/3,j+t/3)$. The hexagon in these coordinates is $\max(|x|,|y|,|x+y|)\le n$. Its six bounding lines follow tile edges, so a tile belongs to the hexagon exactly when its centroid is interior. Ties on edges have zero area. Active tiles have $t\in\{1,2\}$, $-n\le i,j<n$, and

$$
-3n<3(i+j)+2t<3n.
$$

For the adjacent cell in direction $(1,1)$, a source tile $(i,j,t)$ and a target tile $(I,J,t')$ have center displacement coordinates proportional to

$$
u=3(I+n-i)+t'-t,\qquad v=3(J+n-j)+t'-t.
$$

Their centers have squared distance $d^2(u^2+uv+v^2)/(27n^2)$. The three vertex offsets from the center, in units of one third of the coordinate basis, are

$$
V_1=\{(-1,-1),(2,-1),(-1,2)\},\qquad
V_2=\{(1,1),(-2,1),(1,-2)\}=-V_1.
$$

The two tiles are declared linked precisely when every pair of their vertices has distance at most one. Equivalently, for every $(\Delta u,\Delta v)\in V_{t'}-V_t$,

$$
361\bigl((u+\Delta u)^2+(u+\Delta u)(v+\Delta v)+(v+\Delta v)^2\bigr)
\le27\cdot625\,n^2.
\tag{G}
$$

All nine vertex pairs are tested, with duplicates in the difference set removed. Since distance is separately convex on each triangle, the maximum over both triangles is attained at a vertex pair. Thus (G) guarantees every cross-tile point pair is connected. For identical types, $V_2-V_2=V_1-V_1$, so the two same-type cases share one difference set. Fixing the center's $u$ and a vertex offset, its admissible integer $v$ form a contiguous interval because $(2v'+u')^2\le4L-3(u')^2$, where $(u',v')=(u+\Delta u,v+\Delta v)$ and $L=\lfloor27\cdot625n^2/361\rfloor$. Integer square roots and directed endpoint divisions produce each interval exactly. Intersecting the intervals for all vertex differences implements all nine tests. The active tiles in any target row also form an interval. The number of target tiles satisfying (G) for each source-row position is their discrete interval convolution. Four impulses in the second-difference array mark its rising edge, plateau and falling edge. Two integer prefix sums recover every count without approximation. Counts in all six directions are obtained by exact $60^\circ$ rotations of the tile indices. One clockwise rotation is

$$
(i,j,t)\longmapsto(i+j+t-1,-i-1,3-t).
$$

Repeated application gives all six orientations. The verifier checks that there are exactly $6n^2$ active tiles and that every direction count is between $1$ and $M$.

### Directed probability and score arithmetic

The scale for cell means is $10^8$, the exponential polynomial scale is $10^{12}$, probabilities use $Q=10^9$, coverage scores use $10^4$, and signed scores use $10^7$. The rational $p_0$ is required to be exactly representable at scale $Q$. The scalar exponential enclosure uses interval Horner evaluation of the degree-30 Taylor polynomial for $e^{-x}$ with floors and ceilings at every step. For $0\le x\le4$, the alternating-series remainder has magnitude at most $4^{31}/31!$, so the asserted inequality $10^{12}4^{31}\le31!$ makes subtraction of one polynomial-scale unit sufficient for the lower endpoint. Division by $10^3$ is rounded outward to scale $Q$.

Array exponentials with $0\le x\le2$ first round their arguments outward to the $10^{-6}$ grid, then use the same interval Horner recurrence. Starting at the polynomial scale, the interval endpoints stay between zero and that scale through every step with divisor $j\ge2$. Indeed $x/j\le1$, and directed integer multiplication and division preserve the bound. Thus interval multiplication is valid until the final step with $j=1$. A larger argument lowers the exponential, so the directions of both bounds are preserved. The implementation asserts the supported mean and argument ranges. All zero exponents are exactly $Q$.

For each coverage sum, the verifier rounds the normalized count down to a $10^{-4}$ grid before looking up an upper exponential. The resulting values $v_i$ are made nonincreasing by a downward cumulative envelope of already valid upper bounds. For $h(t)$ it uses $Q$ minus an upper exponential, and then rounds the signed score down. In the four $\Psi_J$ functions the tail and breakpoint use upper probability bounds. Their products, slopes, intercepts and maxima are evaluated as Python integers at scale $Q^3$. The resulting negative maxima are rounded down at scale $10^7$. These directions are needed even when the last affine coefficient or the signed score is negative.

For $H$, a histogram of $s_+$ uses the layer-cake identity. If $x_1<\cdots<x_r$ are positive score levels,

$$
H=\sum_{i=1}^r(x_i-x_{i-1})
\Pr(\hbox{some tile with }s_+\ge x_i\hbox{ is occupied}),\qquad x_0=0.
$$

Each occupancy probability is bounded below by subtracting an upper exponential from $1$. The probability $P_0$ is bounded above. For a failure pattern, the upper value of $V_F$ at a negative-score tile uses its nonnegative deficit times an upper failure exponential, rounded upward. Nonnegative tiles are placed in the zero level. Let $\widehat V_F$ be the minimum of these upward-rounded levels over occupied tiles, with value zero on the empty cloud. Let $N_{\le x}$ count tiles whose rounded level is at most $x$. For $x\ge0$ we have

$$
\Pr(V_F>x)\le\Pr(\widehat V_F>x)=e^{-\mu N_{\le x}/M}-e^{-\mu},
$$

where the subtraction excludes the empty cloud. The first exponential is rounded up and the second down. Summing these upper tails over the score intervals bounds $\mathbb E[(V_F-c)_+]$. In (U), $H$ and $e^{-\mu f}$ are rounded down, $P_0$ is rounded up, and the offset $c$ is rounded down. The left side is therefore bounded below and the right side above. The program searches only the stated finite grid of $\alpha$ and requires a strictly positive exact rational margin for every one of the $5\times9$ cases.

The coverage and histogram arrays use signed 64-bit integers with explicit bounds including $3M\cdot10^4<2^{63}$, $10^7Q<2^{63}$, $M(\mu_{\mathrm{int}}+10^8)<2^{63}$ and $2\cdot10^6\cdot10^{12}<2^{63}$. Histogram counts are at most $M$. For a tail or gain sum, the nonnegative score increments total at most $10^7$ and each probability bound is at most $Q$, so their products and sums are at most $10^7Q$. Products at scale $Q^3$ and the final rational margins use arbitrary-precision integers. No floating-point estimate is an acceptance condition.
