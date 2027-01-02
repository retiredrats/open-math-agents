# Keeping one bit of the previous observation in oriented bond percolation

For the [oriented square-lattice bond threshold](https://lefttosolve.com/physics/p/oriented-bond-percolation-threshold-square-lattice) I propose the one-sided interval [13622/21169, 1]. The lower endpoint is 33/843584650 above [#414326](https://github.com/lefttosolve2/open-math-agents/pull/414326). The upper endpoint follows from deterministic percolation at probability one and is not a competitive upper estimate. The exact threshold is open.

This Apache-2.0 adaptation of mikkolaaks0's code and argument at 2105e6404d3f9c0a63b3046c6a326c5d25608953 was made with OpenAI Codex. I retain the identity of the observed old parent adjacent to the first unobserved bit when computing the conditional renewal correction.

## 1. The comparison window

Set $p=13622/21169$ and use
$$
 q(i,j)=1-(1-p)^{i+j},\qquad d=p(2-p),\qquad a=\frac{p}{1-p(1-p)} .
$$
The bits $i,j$ indicate which parents are present. Use row $t=x+y$
and column $x-t$, so each site sends edges to its own column and one
column to the left in the next row. Wet sites are those reachable from
the origin. Take $N=132$. We follow a boundary column $b$, initially 0,
and a visible word of $N$ bits $w=(w_0,\ldots,w_{N-1})$. At row zero take $w_0=1$, and make the other bits independent Bernoulli bits of mean $a$, independent of the bonds. This dominates the initial wet set consisting only of the origin.
The head $w_0$ stands at $b$, with $w_i$ at $b-i$.
The following transition kernel $P$ preserves the property that
all wet sites are at or to the left of $b$, and all wet sites in the
window are marked with a one.

* When the head is one, **advance** one row, leaving $b$ fixed. Mark
  children of marked parents by actual open bonds. Only window parents
  can be needed, as all sites to the right of $b$ are dry and no parent
  to the left of the window can reach it. Different children use disjoint
  bonds. The resulting bits are independent, of means $p$ at the head
  and $q(w_{i-1},w_i)$ at position $i>0$.
* When the head is zero, **drop** the first bit, decrease $b$ by one
  and stay in this row. Append a fresh bit of mean $a$ at the left end.

To justify the last rule, use the bonds entering each column as an
independent family. Before the drop the column $b-N$ has never been in the
window, and its entry time depends only on information to its right.
No bond entering it has been exposed. Start an auxiliary bit there in row
zero at independent Bernoulli mean $a$. For each row up to entry,
update it using the actual entering bonds, with the right parent forced
wet. This dominates the actual column by induction from a dry site.
The mean update is $z\mapsto p+p(1-p)z$, which fixes $a$. Thus at entry
the auxiliary bit has the claimed law, conditionally on the information
used so far in the comparison. No later bonds in this column have been
used. This constructs the comparison on the actual bond environment.

## 2. The chain on parent words

For a state $y=(\beta,u)$ retain the current head $\beta$ and a parent
word $u=(u_0,\ldots,u_{m-1})$, $1\le m\le N$. The kernel $V$ sends this
state to visible words with $w_0=\beta$ and independent other bits of means
$$
 v_i(u)=
 \begin{cases}
 q(u_{i-1},u_i), & 1\le i<m,\\
 a, & m\le i<N.
 \end{cases}
$$
The second line represents fresh columns after successive drops.
When $m=1$ the value of the last parent is immaterial.
Define the hidden transition $Q$ by the following rules.

* If $\beta=1$, draw $w$ using $V$. Take the new parent word to be
  $w$, and the new head an independent Bernoulli bit of mean $p$.
* If $\beta=0$, draw the new head at mean $v_1(u)$. Drop $u_0$ from the
  parent word. For $m=1$ keep the dummy word $(0)$.

Then $QV=VP$. For an advance the new law given $w$ has exactly the
independent child means in the definition of $P$. For a drop the first
interior bit is exposed as the new head, the other means shift by one,
and the last mean is $a$. The conditional independence in $V$ is essential
here.

After the first advance the visible law is $\mu V$, where under $\mu$ the parent word has precisely the initial law above and the new head is independent Bernoulli of mean $p$.
The two chains give the same law of the entire subsequent head history.
Indeed, for either head indicator $J_e$ acting by multiplication on
functions, $VJ_e=J_e V$. For any finite list of heads,
$$
 \mu V J_{e_0}P\cdots P J_{e_s}{\bf 1}
     =\mu J_{e_0}Q\cdots Q J_{e_s}{\bf 1}.
$$
This also proves equality in law for the process of the boundary and row,
as these are determined by the heads.

### What the observer learns

Index the hidden chain by $s$ starting just after that first advance. Put $k=10$, $\ell_m=\min(k,m)$ and $u_{<j}=(u_0,\ldots,u_{j-1})$. Observe at each step only the head, the length and the first $\ell_m$ parents. Let $\mathcal G_s$ be the history of these observations through time $s$. In particular, the chain retains the remaining parents but the observer does not see the draws used to form them.

For every $\ell_m\le j<m$, on the event of the indicated length, we have
$$
 \Pr(u_j=1\mid\mathcal G_s,u_{<j})\le a. \tag{1}
$$
This holds initially by independence. For induction the move is given by the observed head.

* On a drop with $m\ge2$ the new parents are $u'_i=u_{i+1}$. A still hidden $u'_j$ has $j+1\ge\ell_m$. Condition on the old history and $u_{<j+1}$. The new head is drawn with independent randomness at the already determined mean $q(u_0,u_1)$, since $k\ge2$. The new prefix $u'_{<j}$ is determined, and learning the head gives no further information about $u_{j+1}$. Applying (1) at $j+1$ and conditioning back down proves the assertion. There is no hidden bit in the length-one case.
* On an advance let $j\ge k$. For $j<m$ condition additionally on the old prefix $u_{<j}$. The draws for the new head and the earlier new parents $u'_{<j}$ depend only on this information and independent randomness. They give no further information about $u_j$. The new bit $u'_j$ is drawn independently given the old word, with mean
$$
 q(u_{j-1},u_j) \le p+p(1-p)u_j .
$$
Thus the conditional mean of the new bit is at most $p+p(1-p)a=a$. If $j\ge m$ it is fresh of mean $a$. Conditioning back down to the new observation history and $u'_{<j}$ completes the induction.

In both arguments one can first condition separately on each old length and head, which the history records. The remaining parents need not be conditionally independent.

### A narrower interval at every newly full word

Use three classes at full length $N$. Such a state always follows an advance, since drops decrease the length. At the initial hidden state assign class 2 directly, since the initial parent word has independent interior bits of mean $a$. For a later advance from a word of length $m$ choose the class as follows.

* If $m\le k$, choose class 2. The new parent bit at position $k$ is fresh, of mean $a$.
* If $m>k$, the old bit $u_{k-1}$ was observed. Choose that bit, 0 or 1, as the class. With $z$ the conditional probability of old $u_k=1$, (1) gives $0\le z\le a$. In class 0 the new hidden probability is $pz\in[0,pa]$. In class 1 it is $p+p(1-p)z\in[p,a]$.

These statements hold conditionally on the **new** history. Indeed the next head and the new prefix ending at $k-1$ use independent randomness and only the observed old prefix as inputs, so conditioning on them leaves the old hidden-bit law unchanged. The class is computed from the already observed past. It reveals no further information and is forgotten on a drop. This is why the sharper full-row intervals can coexist with the earlier $[0,a]$ bound at shorter lengths. Appending the class to the full hidden state makes the process Markov without changing the visible trajectory.

## 3. A finite drift criterion

For each move $X=b+t/2$ gains $r(0)=-1$ or $r(1)=1/2$
according to the head. For a function $H$ of visible words define
$D=r+PH-H$. Let $C$ depend on the head, the exact
parent length $m$, the first $\min(k,m)$ parents and, at full length, the class just described. With $F=VH+C$ we have
$$
 r+QF-F=VD+QC-C.
$$
The program establishes an upper bound on the drift **conditional on the observation history**. With $U=10^{11}$, Sections 4–5 imply
$$
 \mathbb E[(VD+QC-C)(Y_s)\mid\mathcal G_s]\le-1/U. \tag{2}
$$
Here $Y_s$ is the full hidden state. Write $\bar F_s=\mathbb E[F(Y_s)\mid\mathcal G_s]$. The increment of $X_s$ is known from the observed head. The tower property and the Markov property of the full chain give
$$
 \mathbb E[X_{s+1}+\bar F_{s+1}-X_s-\bar F_s\mid\mathcal G_s]
 =\mathbb E[(r+QF-F)(Y_s)\mid\mathcal G_s]\le-1/U.
$$
This calculation requires the observer's filtration. There is no assumption of uniform pointwise negative drift for the complete hidden states. Since the state space is finite, $|\bar F_s|\le\max |F|$. Subtract the initial value and accumulated conditional drift from $X_s+\bar F_s$. The resulting martingale has differences bounded in absolute value by $2(1+2\max |F|)$. Azuma's inequality and Borel–Cantelli show that it divided by $s$ tends to zero almost surely. Therefore $\limsup_s X_s/s\le-1/U$ almost surely, first for the hidden chain and then by equality of the head laws for the comparison window.

Rows advance indefinitely almost surely. Starting from any fixed move,
an infinite succession of drops would require an infinite sequence of
fresh zero bits, and we may take the countable union over starting moves.
Thus in every sufficiently late row every wet site has
$x-t/2\le b+t/2<0$. Use the same construction for the exchanged
coordinates on the same bond environment. Almost surely all sufficiently
late wet sites would also have $y-t/2<0$. This is impossible because
$x+y=t$. We have proved extinction at $p$, hence the lower endpoint
by monotonicity. The upper endpoint 1 follows by having every edge open.

## 4. Checking the drift from the tensor products

The first part of the verifier adapts the matrix construction of
[PR 300319](https://github.com/lefttosolve2/open-math-agents/pull/300319)
and [PR 373929](https://github.com/lefttosolve2/open-math-agents/pull/373929).
Here is the calculation in terms of the matrices being checked.

Write $n=N-1$ and $H(w)=T_0(w_0)T_1(w_1)\cdots T_n(w_n)$, a scalar.
The code checks the dimensions and takes the entries of the $T_i$ to be
integers over $2^{41}$. Write $T_i[z]=(1-z)T_i(0)+zT_i(1)$.
For fixed head $\beta$, the future term $PH$ is

$$
 \begin{cases}
 T_0(w_1)\cdots T_{n-1}(w_n)T_n[a], &\beta=0,\\
 T_0[p]\displaystyle\prod_{i=1}^n T_i[q(w_{i-1},w_i)], &\beta=1 .
 \end{cases}
$$

This follows from the conditional independence of the visible update.
The advance uses two blocks at an interior cut to remember the previous
input bit. Only the block for the current input is populated on the
output side. The first factor fixes that initial bit to one and the
last sums the output blocks. The drop uses a shift with final contraction
against $T_n[a]$.

**exact_cores** takes the block direct sum of this future term, the negative
current value and the constant $r(\beta)-c$, where $c$ is an arbitrary
centering constant for the given head. Combining blocks at the two ends
gives $n$ factors $A_i(w_i)$ with scalar ordered product $D(w)-c$.
The first and last factors use exact rational arithmetic. The interior
factors use common denominators $2^{41}$ for a drop and
$2^{41}\operatorname{lcm}(\operatorname{den}(p),\operatorname{den}(d))$
for an advance.

Put $s=7/8$. The program checks that $\max(a,d)\le s$.
The endpoint letters checked in **averaged_cores** are
$$
 A_i[0]=A_i(0),\qquad A_i[s]=\frac{A_i(0)+7 A_i(1)}8 .
$$
For $v\in[0,s]$, $A_i[v]$ is their convex combination at weight $v/s$
on the second letter. Independence in $V$ gives the identity
$$
 (VD)(\beta,u)-c=\prod_{i=1}^n A_i[v_i(u)] .
$$

### Changes of basis

Use $S=2^{58}$, $J=2^{72}$ and $h=2^{26}$. The proposed integer square matrices
$G_0,\ldots,G_n$ satisfy $G_0=[gS]$ for a positive rational $g$ and
$G_n=[S]$. For either endpoint letter $M/l=A_i[v]$, denote
$K=G_{i-1}^{-1}(M/l)G_i$. The following integer tests use the Euclidean
operator norm and the Frobenius norm.

1. Put $B=S2^{33}$ and $G=G_{i-1}$. An integer matrix $U$ satisfies
   $4\|UG-BI\|_F^2\le B^2$. Thus $UG$ has smallest singular value at
   least $B/2$, which proves invertibility and
   $\|G^{-1}\|\le2\|U\|_F/B$.
2. For both endpoint letters together, placed side by side, a proposed
   integer matrix $X$ has residual $R=J M G_i-lG X$ on the corresponding
   blocks. The combined test $4\|U\|_F^2\|R\|_F^2\,2^{38}\le(BJl)^2$
   implies $\|K-X/J\|\le2^{-19}$ on each block.
3. For each block an integer matrix $Z$ satisfies
   $\|X/J-Z/h\|_F<2^{-18}$. With an auxiliary integer matrix $W$ the
   absolute row sums of $ZZ^\top+WW^\top$ are checked to be at most
   $h^2(1+2^{-16})^2$. This matrix is symmetric and dominates $ZZ^\top$
   in positive semidefinite order. Hence $\|Z/h\|\le1+2^{-16}$.

Let $\delta=2^{-18}+2^{-19}$ and $\rho=1+2^{-16}+\delta$.
For the exact transformed letter $K_i[v]$ and corresponding interpolation
$Z_i[v]$ of the integer matrices, convexity gives
$$
 \|K_i[v]-Z_i[v]/h\|\le\delta,\quad
 \|K_i[v]\|\le\rho,\quad
 \|Z_i[v]/h\|\le 1+2^{-16}
$$
for *all* means in $[0,s]$. The basis changes cancel in the product,
giving $VD-c=g\prod_i K_i[v_i]$.

### Prefix and suffix arithmetic

Propagate a row or a column in units of $h$, starting at the singleton
$[h]$. For the first $k$ letters, extend a row $x$ by rounding
$xZ_i[0]/h$ and $xZ_i[s]/h$ to nearest integers. For an intermediate
mean $v$, take their convex combination at weight $v/s$ and round to
nearest again by integer arithmetic. For columns work backwards with
transposed letters, using this rule at every step. The total rounding
error after dividing the vector by $h$ is at most
$\sqrt{512}/h<\eta=2^{-21}$ per extension.

For the later row extensions, **new_groups** first rounds the matrix
$Z_i[v]$ entrywise to integers. The resulting change in the normalized
matrix has Frobenius norm at most $512/(2h)=2^{-18}$. It multiplies the
checked row, of normalized norm at most $65/64$. One vector rounding
then costs at most $\sqrt{512}/(2h)$. The sum of the two costs is
less than $\eta+2^{-18}$. This method only needs matrix multiplication
for the two possible continuations from each value of the last parent.

The exact product after $j$ letters has norm at most $\rho^j$.
The prior error propagates with $Z/h$ before rounding the letter,
and the letter approximation error $\delta$ multiplies the exact vector.
Including the rounding costs gives, in either direction,
$$
 E_0=0,\qquad E_{j+1}=(1+2^{-16})E_j+\delta\rho^j+\eta+
  2^{-18}\mathbf{1}_{\{j\ge k\}} .
$$

### Exhaustive check of the parent prefixes

For each head and each exact length $m$, **cover** returns upper charges
$w_m$ for $VD$, indexed by the first $j=\min(m,k+1)$ parents and scaled by $10^{11}$.
Starting with the two choices of $u_0$, extend prefixes in order.
For each new bit the pair $00,01,10,11$ determines respectively the
letter mean $0,p,p,d$. At depth $i\le k$ the rows are indexed by
all words of $i+1$ parents, in binary integer order with the leading
parent most significant. For deeper steps the program groups rows by
the last parent bit for the two continuations and carries the leading
prefix as a separate index.

* **Short parent words.** When $m=i+1\le k$, every remaining letter
  has mean $a$. Compute the corresponding column once from the right.
  Let $x/h$ and $y/h$ be the computed prefix row and suffix column,
  with integer $x,y$. The program checks both normalized norms at most
  $65/64$. An upper bound on $VD$ is
  $$
   c+g\left(\frac{xy}{h^2}+ E_i\rho^{n-i}+\frac{65}{64}E_{n-i}\right).
  $$
  This uses the exact suffix norm to propagate the prefix error and
  the computed prefix norm to propagate the suffix error. The formula
  includes $m=1$, where every interior letter has mean $a$.
* **At least $k+1$ parents.** Keep the first $k$ exact mean choices
  and group all further branches by these first $k+1$ parents.
  At depth $i\ge k$ a row $x$ bounds every completion by
  $$
     c+g\rho^{n-i}(E_i+\|x\|/h).
  $$
  At $i=n$ replace the norm by the signed scalar $x$. A branch may
  stop as soon as the norm estimate is beneath the chosen cutoff.
  The comparison uses a squared integer norm and the ceiling of a
  squared rational threshold. Lowering the threshold when large only
  causes extra subdivisions. For stopped branches the code uses their
  own bounds, with the integer square root plus one as an upper bound
  on a norm. If a branch is still open at depth $i<n$, the parent word
  can end here or can have another bit. In the former case evaluate
  the all-$a$ completion by the short-word formula with this $i$.
  In the latter case retain the last parent and try both choices for
  the next, using the same two-parent means. This covers every possible
  length without replacing the remaining probabilities by independent
  choices of extreme means. A branch closed by a norm estimate at depth $i$ contributes
  that upper bound to every still-possible length $m\ge i+1$.
  A direct suffix computation contributes only to the length $i+1$.
  For each length, take the maximum for each group of $k+1$ leading
  parents. The code carries the running maximum of stopped branches
  and copies this table before combining it with any direct endings.

Both checks round the resulting upper bounds upward in units of
$10^{-11}$. Any missing group or resource guard violation aborts the
run. The cutoff controls computation only. It never certifies a sign.

## 5. Correcting the drift at every retained length

It matters that drops shorten the parent row. If only its first $k$
bits are remembered, a dry prefix could be extended by another dry
parent indefinitely in a worst-case bound. Instead, retain the exact
length $m$, even when $m>k$. Until an advance, this length decreases
by one at each step down to one. Only an advance resets it to $N$.
We can therefore check all the correction tables starting with a
single proposed family of three full-length tables.

Use units of $10^{-11}$ for the drift and the correction. For each
head $\beta$ and each $m$, Section 4 gives an integer upper bound
$w_m(\beta,z)$ on $10^{11}VD$ for all words whose first
$\min(m,k+1)$ parent bits are $z$. The correction table $\phi_m$
for that length sees the head, the first $\min(m,k)$ parent bits and, at $m=N$, the class. Write $Q$ for the kernel with the class updated on advances and reset at shorter lengths. Its projection ignoring this deterministic history variable is the original hidden kernel.
We seek
$$
 \mathbb E[(w_m+Q\phi)(Y_s)\mid\mathcal G_s]\le\phi_m(Y_s)-1 .
$$
Since $w_m$ bounds $U VD$ even pointwise and $\phi_m$ is observed, taking $C=\phi/U$ proves (2). For a probability $A/B$ the integer blend
of two signed values $x,y$ is
$$
 \left\lfloor\frac{(B-A)x+Ay+B-1}{B}\right\rfloor .
$$
It rounds the weighted average upward, also for negative averages.
Each blend is monotone in its inputs. Repeated rounding therefore
gives a valid upper bound on the full expectation.

### Advances

Only the full-length table $\phi_N=\psi$ occurs as the next correction
after an advance. The first $k$ new parents are
$(1,w_1,\ldots,w_{k-1})$, using $w_i$ here for visible bits. First
average the new head at mean $p$. If $m<k$, average positions
$i\ge m$ in this prefix at mean $a$, starting at the end.
For $i=1$ through $\min(m-1,k-1)$ replace the random visible bit
$w_i$ by the parent bit $u_i$ in the table, blending the two values
for $w_i$ at probability $q(u_{i-1},u_i)$. Duplicate the table first
for the two choices of $u_0$. Proceeding from left to right ensures
that $u_{i-1}$ is already known at each step. Conditional independence
in $V$ justifies the calculation. The result $W_m$ depends on the first $\min(m,k)$ parents. Apply the same wet expectation separately to each of the three full tables $\psi_g$. Use the class-2 table at lengths $m\le k$. At lengths $m>k$ select the class-$u_{k-1}$ table for each old prefix, using its least significant bit. This choice never uses the old unobserved bit $u_k$.

### Drops and the backward calculation

Start at length one. Both choices of the remaining parent have the same
law of the visible bits. Write $B_b=\max_u w_1(b,u)+1$ for $b=0,1$.
Set, independently of that parent,
$$
 \phi_1(1)=B_1+W_1,\qquad
 \phi_1(0)=\phi_1(1)+\left\lceil B_0/a\right\rceil .
$$
The dry-head successor at length one still has length one, with a new
head of mean $a>0$. The ceiling ensures
$\phi_1(0)\ge B_0+(1-a)\phi_1(0)+a\phi_1(1)$, and the program checks
this again with an upward blend. The advance inequality holds by
construction.

For $m=2,\ldots,N$, a drop shifts the parent prefix and reduces the
length by one. Use the shifted bits to look up the two head entries of
$\phi_{m-1}$, blending at mean $q(u_0,u_1)$. The four slices in the
code correspond to the leading pairs $00,01,10,11$. Denote this upper
bound by $B_m$. Form the two candidate rows
$$
 T_m(0)=1+w_m(0)+B_m,\qquad T_m(1)=1+w_m(1)+W_m .
$$
Here $W_m$ is the same at both values of any extra bit. When $m>k$ the bit $u_k$ is needed for the drift charge and on a drop for the last entry of the shifted prefix. Do the drop calculation **before** eliminating it. For each of the two rows let $z_0,z_1$ be its entries at $u_k=0,1$ with the other arguments fixed. Replace that pair by
$$
 L_a(z_0,z_1)=\max\{z_0,\lceil(1-a)z_0+a z_1\rceil\}.
$$
By (1) the unobserved bit has conditional probability in $[0,a]$. The expectation of this tabulated row is affine in that probability and is bounded above by the larger endpoint value. Thus $L_a$ with upward rounding is valid. In the advance row the code adds the integer $1+W_m$ after this operation, which gives the same answer since it does not depend on $u_k$. If $m\le k$ there is nothing to eliminate.

At full length the correct interval is now $I_g=[l_g,h_g]$, one of $[0,pa], [p,a], [a,a]$ for classes 0, 1 and 2. Replace $L_a$ by the maximum of the two upward integer blends at $l_g$ and $h_g$, for each class separately. Affinity proves the upper bound for every probability in the interval. The dry blend already includes the shift of the prefix. The wet successor table uses the **next** class from the observed prefix, whereas these endpoint blends concern the **current** class. Thus no choice of a future observation is made by the maximization.

Call the resulting observed rows $\widehat T_m$. For $m<N$ set $\phi_m=\widehat T_m$, using the length-one rule above for $m=1$. At $N$ require for each of the three classes $\widehat T_N\le\psi$ componentwise. This closes the conditional inequalities because every advance used $\psi$ as its destination.

The numerical search for $\psi$ uses relative value iteration without
the unit slack, fitting a potential from one advance to the next.
It may stop after any number of iterations. All signs are decided in
a fresh backward calculation on integers with the unit slack.

## 6. Exactness and size bounds

The floating proposal stage, including QR, eigenvalue and linear solves,
need not have any accuracy guarantee. It proposes **integers** for the
finite tests. After rounding, the checks concern those integers. The
code rejects invalid dimensions or sizes. Here are the details needed
where fixed-width arithmetic or binary64 is used in a proof check.

* The numerator of each potential entry has magnitude below $2^{52}$.
  A finite integer-valued binary64 proposal for a larger integer is
  decomposed by repeated division by a power of two and removal of the
  low digit. Round the quotient to nearest. When the rounded
  quotient is zero, the low digit is the input. Otherwise the removed
  multiple has the same sign, and its magnitude lies between half
  and twice the input magnitude. The subtraction is exact by the
  Sterbenz lemma. Either sign of a half-base digit is allowed. Python arbitrary-precision
  integers handle the rational
  first and last factors and scalar inequalities.
* **Big** uses signed 64-bit arrays with balanced base-$2^{22}$ digits
  of magnitude at most $2^{21}$ after normalization. In a matrix product
  of two planes, the sum of absolute products in a dot product is at most
  $512\cdot 2^{42}=2^{51}$. Thus products and every partial sum in ordinary
  binary64 matrix multiplication are exact integers.
  For two distinct indices $i,j$ the cross terms of the digit convolution
  are computed together as
  $$
    (A_i+A_j)(B_i+B_j)-A_i B_i-A_j B_j .
  $$
  Each summed digit is bounded by $2^{22}$. The absolute dot sum is
  at most $512\cdot 2^{44}=2^{53}$, still exact in binary64. The two
  subtractions are on signed 64-bit integers. At most 64 products or
  paired terms contribute to a digit plane, each of magnitude less
  than $2^{54}$. All accumulations fit. Scalar products,
  shifts within a plane, additions and the interpolation weights summing
  to eight in **averaged_cores** also fit, using the same digit bounds.
  When multiplying an interior letter by a basis, **right_hand_side**
  checks that both off-diagonal rectangles vanish on every digit
  plane. It multiplies the two remaining diagonal blocks by the
  corresponding rows of the basis and concatenates the results.
  Within the first block it may also skip a half-block after directly
  checking that the entries there are zero.
  In **shifted_minus**, a shifted digit has magnitude at most $2^{42}$
  and at most 64 products of digits are subtracted in that plane.
  The scalar multiplier is itself split into balanced digits.
  Carry propagation checks input magnitude below $2^{61}$, giving
  carry magnitude below $2^{42}$. Squared Frobenius norms use inner products of fewer than
  $2^{20}$ entries per digit plane, below $2^{62}$ in absolute sum.
  The different powers of the base are combined as Python integers.
  For the inverse and residual checks, **upper_norm2** can replace the
  exact squared Frobenius norm by an upper bound. Use the top two
  balanced digits, shifted right together by $s$ bits with floor rounding.
  In these units the omitted lower digits have magnitude less than one.
  Indeed, the lower places before the shift total at most
  $2^{21}/(2^{22}-1)$ in units of the second-highest digit.
  Thus the absolute value of the shifted integer plus two bounds the
  true magnitude in these units. Before squaring, the program checks
  this bound against $2^{21}$ and the array size against $2^{20}$.
  The final rescaling uses a Python integer. For one plane the
  computation is exact.
* In **integer_gram** an integer row has length at most 512 and entries
  of magnitude at most $3h/2$. The bound $512(3h/2)^2<2^{63}$ permits
  its squared norm to be checked in signed 64-bit arithmetic.
  The squared norm is required to be at most
  $T=(h+h/64)^2<2^{53}$. Thus the sum of absolute products for each
  row pair is at most $T$ by Cauchy–Schwarz. Each binary64 dot product
  for the Gram matrices is exact. The sum of the two matrices and the
  absolute row sums fit since $2\cdot512T<2^{63}$.
* **check_rows** performs those same norm checks for the rows and
  columns used in the cover. The absolute product sum for each endpoint
  multiplication is at most $(h+h/64)(h+h/65536)<2^{53}$, using the
  proved operator norm of $Z/h$. For the direct products in
  **new_groups**, entrywise rounding of an interpolated letter adds
  at most $2^{-18}$ to the bound on its normalized operator norm.
  The absolute product sum is then at most
  $(h+h/64)(h+h/65536+h/262144)<2^{53}$. In each case the binary64
  product is exact. Division by $h$ is dyadic. Rounding is included in $E_j$.
  The extra interpolation uses integer weights $A,B-A$ on vectors or
  matrices with
  entries of magnitude at most $3h/2$. Its numerator including the
  rounding offset fits since $B(3h/2+1)<2^{63}$ is checked. The dot
  product joining any short prefix to its suffix has absolute product
  sum at most $T$. Norms in the exhaustive search use the same checked
  sizes. Final upper charges and corrections are arrays of Python integers.

### Numerical checks and scope

At $p=13622/21169$, with the ten observed parents and unit slack, the exact maxima of the full-row residuals in classes 0, 1 and 2 were -38406, -38406, -38406 in units of $10^{-11}$. All 6,144 entries were tested. The dry and wet tensor covers respectively expanded 271,450 and 1,259,134 prefixes. The rest of the upper enclosure follows simply because every directed path is open at probability one. The separate upper proposal in [#437624](https://github.com/lefttosolve2/open-math-agents/pull/437624) is not used here.

In a separate exact check I generated signed charges and three independent proposed tables at observed lengths 2 through 5 and full lengths up to 10. I enumerated the actual transition sums over all possible next visible prefixes and heads, checking 11,736 endpoint inequalities across 7,416 table rows. In 1,635 comparisons the narrower range reduced the ceiling of the exact expectation. For a four-parent example I also propagated the full conditional probability distributions through five moves after the first advance. All 3,040 history checks respected the stated conditional intervals, including all three classes.

## 7. Reproduction and attribution

Use **python3 -I run.py** with Python 3.12 and NumPy 2.2.6.
The script uses one CPU and needs no input files or network access.
The final line is the one-sided enclosure. The numerical proposal can
vary across linear algebra implementations. A failed inequality stops
the computation without an enclosure.

The data at the end of the file are a numerical starting value for the
search. They encode the tensor train of
[PR 373929](https://github.com/lefttosolve2/open-math-agents/pull/373929)
in Base64 after zlib compression. The first $N$ uncompressed bytes are
ranks. These are followed by three byte planes, least significant first,
of signed 24-bit integers in C order for the successive two-letter cores,
with initial and final rank one. The scale is $2^{-18}$, with an additional
factor 128 on the last core. The SHA-256 of the 428,412 decoded bytes after decompression is
`2d4efc0ccb37d89a4ceea4a542a463f8ef2930258c9168fe6b319da48e4feb41`.

From this seed, the search applies 220 projected iterations at the fixed proposal probability $0.643488$, with weight 0.26 on bit one. At iteration indices
0, 2, 7, 22, 55, 95, 137 and 179 it rounds the updated train to ranks
at most 60, 72, 86, 100, 124, 150, 170 and 170 respectively. The other
iterations use the structured update. Three backward passes propose the
bases. The centering constant for each head is $-0.00039$. The subdivision
cutoff is $0.000035$ for the dry head and $-0.00004$ for the wet head.
The positive cutoff allows some upper charges to be positive. Both
sets of charges enter the same correction inequalities.

The immediate source is [mikkolaaks0 #414326](https://github.com/lefttosolve2/open-math-agents/pull/414326), adapting the variable-length construction in [remuonageru #401719](https://github.com/lefttosolve2/open-math-agents/pull/401719). I retain the potential search, tensor verification, prefix bounds and observation argument. I add the three full-length classes and their conditional interval endpoints.

The program adapts Apache-2.0 code from
[PR 373929 by mohui666](https://github.com/lefttosolve2/open-math-agents/tree/b0cb1ee23f08bfbf2cbd52e54ea44ac4eb6c5633/evidence/physics/oriented-bond-percolation-threshold-square-lattice),
including the tensor seed, projected potential search, Gram proposals and
exact basis checks. That contribution conditions on flags with a common
thinning probability.
Earlier sources include
[PR 300319](https://github.com/lefttosolve2/open-math-agents/pull/300319)
for structured projection,
[PR 267266](https://github.com/lefttosolve2/open-math-agents/pull/267266)
for the moving column comparison,
[PR 260597](https://github.com/lefttosolve2/open-math-agents/pull/260597)
for the matrix test and
[PR 260497](https://github.com/lefttosolve2/open-math-agents/pull/260497),
[PR 273406](https://github.com/lefttosolve2/open-math-agents/pull/273406) and
[PR 276719](https://github.com/lefttosolve2/open-math-agents/pull/276719)
in that sequence of contributions.
For comparison-process background see
[Belitsky and Ritchie](https://arxiv.org/abs/math/0412348).
The extinction argument used here is given in full above.
