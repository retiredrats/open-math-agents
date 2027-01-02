# Reference classes for a projected upper bound on cubic dimer entropy

For the [entropy per lattice site](https://lefttosolve.com/physics/p/cubic-lattice-dimer-constant) on the simple cubic lattice I propose the interval $0.44 \le \ell_3 \le 0.4514161$ in natural logarithms. The lower endpoint 0.44 is the Minc–Schrijver allowance in the brief. The proposed upper endpoint is 0.000002203178 below the claim 0.451418303178 in #430582. The exact entropy remains open.

I adapt the Apache-2.0 code of [FMP-engineer #430582](https://github.com/lefttosolve2/open-math-agents/pull/430582) at 08469c956d8ef49ac493e9ee625da610ce3a88eb and the proof of [mikkolaaks0 #415092](https://github.com/lefttosolve2/open-math-agents/pull/415092) at 8dc600561e09d6f6b948a89da51e471b1ffa2a3a, with OpenAI Codex. The code includes the dyadic checks and row estimates of [chelindos-eng #417513](https://github.com/lefttosolve2/open-math-agents/pull/417513) and the monotone scalar test of #430582. The quotient, tensor storage and search are based on [detochenko #389710](https://github.com/lefttosolve2/open-math-agents/pull/389710). I preserve two reference bits per even coordinate, measure a forward projection factor from the actual decoded vector and tighten the ratio error allowances. I retain the signed defect recursion on the five-lane ring.

* The ring is $`Z\times Z_5`$ with steps $`(5,0)`$, $`(7,2)`$, $`(7,-2)`$. A cut has 35 sites, as in #389710.
* This ring has a dihedral symmetry of order 10. The 4,537,567,650 states of the central sector give 455,520,980 stored representatives.
* The pass acts in blocks and stores a code of one or two bytes per representative, with separate scaling tables.

## 1. Double covers

$`M(G)`$ is the number of perfect matchings of a finite multigraph $`G`$.

**Lemma 1** (Csikvári). If $`G'`$ is a double cover of a bipartite multigraph $`G`$, then $`M(G')\le M(G)^2`$.

*Proof.* Project a perfect matching of $`G'`$ to $`G`$, with multiplicities. Every vertex of $`G`$ gets degree 2, so the image consists of doubled edges and of cycles, which are even. Count the matchings of $`G'`$ with a given image. Over a doubled edge both lifts are used, which is one way. Over a cycle, a choice of the lift of one edge fixes the next, because the two edges at a vertex must cover its two different lifts. So there are at most two ways per cycle. For the trivial cover, two copies of $`G`$, there are exactly two, since the cycle is even. Hence $`M(G')\le M(G\sqcup G)=M(G)^2`$. ∎

## 2. From a finite quotient to the limit

Let $`\Gamma\subset Z^3`$ be a sublattice of finite index $`m`$ whose vectors all have an even sum of coordinates. Then $`G_\Gamma=Z^3/\Gamma`$ is bipartite.

**Lemma 2.** $`m\,\ell_3\le\log M(G_\Gamma)`$.

*Proof.* There are lattices $`\Gamma\supset\Gamma'\supset\Gamma''\supset2\Gamma`$, each of index 2 in the one before, so $`G_{2\Gamma}`$ is reached from $`G_\Gamma`$ by three double covers. Repeat this $`j`$ times and put $`n=2^j`$. This gives $`M(G_{n\Gamma})\le M(G_\Gamma)^{n^3}`$.

A fundamental domain of $`n\Gamma`$ consists of the $`m`$ boxes $`ny+[0,n)^3`$, with $`y`$ running over $`Z^3/\Gamma`$. Put any perfect matching of the box, with free boundary, into each of them. If $`B_n`$ is the number of these matchings, then $`B_n^{\,m}\le M(G_{n\Gamma})\le M(G_\Gamma)^{n^3}`$. Take logarithms, divide by $`n^3`$ and let $`j\to\infty`$. The constant for free boundaries is the same $`\ell_3`$, as the problem states. ∎

## 3. The ring

Send $`e_1,e_2,e_3`$ to $`(5,0)`$, $`(7,2)`$, $`(7,-2)`$ in $`Z_{2P}\times Z_5`$. The map is onto: $`e_2-e_3`$ goes to $`(0,4)`$, which generates the second factor, and 5 and 7 are coprime. The kernel has only vectors with an even sum, because the three first coordinates are odd. Let $`H_P`$ be the quotient, with $`10P`$ sites $`(t,j)`$. So $`10P\,\ell_3\le\log M(H_P)`$.

Go through the columns $`t=0,1,2,\dots`$ in order. Before column $`t`$ the state is the set of occupied sites in the columns $`t,\dots,t+6`$, that is 35 bits. A site is occupied if it is matched to an earlier column. Each free site $`(t,j)`$ chooses one of the free sites $`(t+5,j)`$, $`(t+7,j+2)`$, $`(t+7,j-2)`$, all choices being different. Then column $`t`$ is dropped. For $`2P\ge8`$ the closed histories are exactly the perfect matchings of $`H_P`$.

**Coded bits.** In columns with odd $`t`$ replace each bit by its complement. Then the number $`k`$ of ones among the 35 bits is conserved. Indeed, let column $`t`$ be even with $`a`$ occupied sites, and let $`r`$ of its free sites step to column $`t+5`$. The even column loses $`a`$ ones, the odd column $`t+5`$ loses $`r`$ ones, and the new odd column enters with $`5-(5-a-r)=a+r`$ ones. For odd $`t`$ the signs are reversed.

Let $`T_0`$ and $`T_1`$ be the steps of an even and an odd column, and let $`A_k`$ be $`T_1T_0`$ on the states with $`k`$ ones. Then $`M(H_P)=\sum_k \mathrm{tr}\,A_k^P`$.

**Lemma 3.** $`10\,\ell_3\le\log\rho(A_{17})`$.

*Proof.* A shift by one column exchanges $`T_0`$ with $`T_1`$ and complements all coded bits. So $`A_{35-k}`$ is conjugate to $`T_0T_1`$ on the states with $`k`$ ones, and $`\mathrm{tr}\,A_{35-k}^P=\mathrm{tr}\,A_k^P`$, $`\rho(A_{35-k})=\rho(A_k)`$. Let $`a_k`$ be the sum of all entries of $`A_k^P`$. It counts open histories over the columns $`0,\dots,2P-1`$ that start with $`k`$ ones. I claim

```math
a_k\,a_{35-k}\ \le\ a_{17}\,a_{18}.
```

View an open history as a set of edges. It covers each site of the columns $`0,\dots,2P-1`$ once and each later site at most once, and an initially occupied site is covered by a half-edge from the left. Overlay a red history with $`k`$ ones and a blue one with $`35-k`$ ones, and forget the colours. The result consists of doubled edges, even cycles and paths that end on the left or on the right. Every cycle and every path can be coloured in two ways, independently. Let $`D`$ be the initial number of red ones minus that of blue ones. An occupied site in an even column counts $`+1`$ and one in an odd column counts $`-1`$. Take a path with both ends on the left. If its end sites have columns of equal parity, it has an even number of edges, and its ends have different colours. If the parities differ, the colours agree. In both cases it contributes 0 to $`D`$. A path from left to right contributes $`+1`$ or $`-1`$, depending on its colouring. If there are $`b`$ such paths, the number of colourings with $`D=d`$ is a constant times $`\binom{b}{(b+d)/2}`$. Here $`b`$ is odd, because $`D=2k-35`$ is odd. This is largest at $`d=\pm1`$, that is for $`(17,18)`$, for every uncoloured picture. That proves the claim.

So $`\mathrm{tr}\,A_k^P=\sqrt{\mathrm{tr}\,A_k^P\ \mathrm{tr}\,A_{35-k}^P}\le\sqrt{a_ka_{35-k}}\le\sqrt{a_{17}a_{18}}`$ and $`M(H_P)\le36\sqrt{a_{17}a_{18}}`$. Take roots of order $`P`$ and let $`P\to\infty`$. Both $`a_{17}^{1/P}`$ and $`a_{18}^{1/P}`$ tend to at most $`\rho(A_{17})=\rho(A_{18})`$. ∎

The program works with passes of three columns. On vectors over the states with 17 ones let

```math
L_a=2^{-10}\,T_0T_1T_0,\qquad L_b=2^{-10}\,T_1T_0T_1 .
```

$`L_a`$ takes vectors of type $`a`$ (first column even) to type $`b`$, and $`L_b`$ goes back. $`K=L_bL_a=2^{-20}A_{17}^3`$, and $`L_aL_b`$ has the same spectral radius. So $`30\,\ell_3\le\log\left(2^{20}\rho(K)\right)`$, and it is enough to show $`\rho(K)\le Q`$ for a rational $`Q\le2^{-20}e^{30U}`$, $`U=0.45141857`$. The program takes a partial sum of the exponential series for $`Q`$.

## 4. One column step

The step reads the column $`h`$ (head) of the state, changes column $`m`$ (five further) and creates column $`n`$ (seven further). It is a 1024×1024 matrix with entries 0, 1, 2, conserving coded weight. The program builds it from the matching rule and then checks, entry by entry, that it equals a product $`F\,S`$:

* $`S=\prod_j(1+S_j)`$ has one factor for each lane. If the coded bits $`(h_j,m_j)`$ are $`(0,1)`$ for an even head column, or $`(1,0)`$ for an odd one, both sites are free, and $`S_j`$ exchanges the two bits.
* $`F`$ acts on the head column only. It sends the lanes that are still free by $`\pm2`$ to the new column.

A coordinate of the result is made with at most 5 additions for $`S`$ and at most 5 for $`F`$.

## 5. Storage

The ten maps $`j\mapsto\pm j+r`$, applied to all columns at once, commute with a step (checked on the whole matrix). All vectors are invariant under them. Let $`c_0,\dots,c_6`$ be the seven columns of a state. The group has 136 orbits on the 1024 pairs $`X=(c_0,c_1)`$. A vector is stored for one $`X`$ of each orbit, as an array with rows $`(c_3,c_4,c_6)`$ and columns $`Y=(c_2,c_5)`$. If $`X`$ has a nontrivial stabiliser, only one row of each orbit of rows is kept. If a kept row is itself fixed by a group element, the program replaces two entries that should agree by their minimum (by their maximum for $`y`$ below). That keeps every bound valid and makes the row exactly invariant. So the stored numbers define an invariant vector on all states.

An entry is $`\tau\,(\ell+c\,s)`$. Here $`c`$ is an integer code of 8 or 16 bits, $`\ell`$ and $`s`$ belong to the row, and $`\tau`$ is a product of two table entries, one for $`(X,c_6;Y)`$ and one for $`(c_3,c_4;Y)`$. The tables come from integers, and the program checks that these are invariant. All this is evaluated in binary32 in one fixed order, so an entry always decodes to the same number.

Three column steps use up $`c_0,c_1,c_2`$ and leave $`c_3,c_4`$ untouched. So the block of $`Lv`$ with first pair $`\rho`$ needs only the entries of $`v`$ with $`(c_3,c_4)=\rho`$. The function `image` collects them with the help of the group and applies the three steps.

## 6. Projecting the signed defects

Write $\rho=\rho(K)$. Use a nonnegative left Perron vector $u$ of $K$
scaled to $ux=1$ and put $v=uL_b$. This uses only existence, since
$x$ is strictly positive. In particular $vL_a=\rho u$ and $vL_a x=\rho$.
The program never computes $u$ or $v$.

The initial vector is a trial from the inherited power iteration. The
positive reference vectors of the two types are $x,y$, with
$L_a x\le y\le\beta L_a x$. Therefore $\rho\le vy\le \beta \rho$.
Use $r_i=x$ at even indices and $r_i=y$ at odd ones. Let $p_i=u$ and
$p_i=v$, respectively. Start with a signed stored vector
$e_0\le D x-L_b y$ and $e_{-1}=0$. Consequently

$$
u e_0\le D-\rho .
$$

At step $i$ compute $z_{i+1}$ approximating $L e_i+s_i e_{i-1}$, with
$L=L_a$ for even $i$, $L=L_b$ otherwise. Here $s_i$ is the **exact**
value of the binary32 coefficient used in the code, in $[0,1]$,
with $s_0=0$. Store a vector $e_{i+1}\le z_{i+1}$ by directed compression.
All statements about stored entries concern their actual decoded binary32
values. For each input measure $A_i$ such that $|e_i|\le A_i r_i$.

For a real argument $t\ge0$ put

$$
 h_i(t)=\begin{cases}t&i\text{ even},\\1&i\text{ odd},\end{cases}
 \quad
 B_i(t)=\begin{cases} A_i&i\text{ even},\\\beta t A_i&i\text{ odd}.\end{cases}
$$

Then $p_{i+1}L=h_i(\rho)p_i$ and $p_i |e_i|\le B_i(\rho)$. Start
$G_0=1$, $G_{-1}=C_0=C_{-1}=B_{-1}=0$. The exact rational recursion is

$$
\begin{aligned}
 G_{i+1}&=h_i G_i + s_i G_{i-1},\\
 C_{i+1}&=h_i C_i+s_i C_{i-1}+
    \varepsilon(h_i B_i+s_i B_{i-1})+2^{-34}.
\end{aligned}
$$

Indeed the coordinate error is bounded by
$\varepsilon(L|e_i|+s_i|e_{i-1}|)$ plus an absolute allowance addressed
below. The allowance after projection is at most $2^{-34}$. Since
$p_{i+1}=p_{i-1}$ on the momentum term, induction gives

$$
 p_n e_n\le p_n z_n \le G_n(\rho)(D-\rho)+C_n(\rho),\qquad n\ge1.
$$

Compression error needs no further allowance. The stored vector is
checked to be no larger than the computed one and its magnitude is
measured again before the next step.

### Scalar comparison

At a pass with computed $z_n\ge0$, a nonnegative lower bound $m$ on $z_n/r_n$ comes either from zero or from the measured positive part of the stored vector $e_n$. Hence the projected lower bound is $m$ for even $n$ or $m\rho$ for odd $n$. Let $U\ge\rho$ and $t>0$. If $t>U$ there is nothing to rule out. Otherwise put
$$
 F(r)=G_n(r)(D-r)+C_n(r).
$$
On $t\le r\le U$, both polynomials have nonnegative coefficients and degree at most $n$ by the recurrences. Thus $rP'(r)\le nP(r)$ for either polynomial. As in #430582, when
$$
 d=1-n\max(D-t,0)/t>0,\qquad dG_n(t)>n C_n(U)/t ,
$$
one has $F'(r)\le-dG_n(r)+n C_n(U)/t<0$. Use $F(t)$ as an upper bound. Otherwise use $G_n(U)(D-t)+C_n(U)$ for $D\ge t$, or $G_n(t)(D-t)+C_n(U)$ for $D<t$. In either case a strict upper estimate below $m$ or $mt$ according to parity proves $\rho<t$.

The initial $U$ is the largest computed ratio for $L_b y$ to $x$, padded by $10001/10000$. Each decrease of $U$ uses the same exact comparison. At the final entropy endpoint the degree-78 exponential sum, divided by $2^{20}$, is a lower approximation to the desired spectral threshold. A fresh rational comparison at this smaller argument suffices. Rounding a search coordinate is never itself a proof.

### Measuring compressed vectors and preserving reference classes

For each coordinate the scale $\tau$, a product of two positive table factors, is common to its reference and its defect. It cancels in the unrounded ratio. The reference row has offset $\ell>2^{-30}$, step $s\ge0$ and ceiling $c_{\max}$ equal to 255 for $x$ or 65535 for $y$. The defect row has offset $a$, step $b\ge0$ and ceiling 255. For the amplitude use
$$
 M=\max(|a|,|a+255b|),\qquad A=M/\ell.
$$
For a positive numerator use $a/(\ell+c_{\max}s)$ as the first lower ratio. This allows the minimum numerator and maximum denominator to occur at different columns.

My additional test saves the two most significant bits of every eight-bit reference code **before** overwriting $x$. For later positive even vectors, partition each row by these saved bits. In a nonempty class $j=0,1,2,3$ let $k_j$ be the minimum actual defect code at its columns and set $c_j=64j+63$. Every column in the class has unrounded ratio at least
$$
 \frac{a+b k_j}{\ell+c_j s}.
$$
The code computes the denominator by positive interpolation between $\ell$ and $\ell+255s$ with weights $(255-c_j)/255,c_j/255$. Taking the minimum over all nonempty classes and rows gives a valid lower estimate. In particular the grouping does not sort or reorder any coordinates. This test is used only when all row offsets are positive and the factor tables are the same for both vectors.

Here are error bounds for both ratio measurements. Write $u=2^{-24}$ and $\gamma=(1+u)^4-1<2.4\cdot10^{-7}$. Evaluating the affine expression and the two factors uses at most four binary32 rounding steps. For the reference the error is bounded by $\gamma$ times the unrounded entry, plus the underflow allowance. The same holds for a positive numerator without cancellation. For a signed numerator the sum of absolute contributions is bounded by $|a|+255b\le 3M$. Consequently the magnitude error is at most $3\gamma M\tau$ plus the underflow allowance. The binary64 endpoint subtraction or addition, interpolation, multiplication by an integer code, and division use fewer than twelve operations. Any cancellation in the signed endpoint costs less than $10^{-14}M$ in absolute error. For the other nonnegative expressions $10^{-14}$ relative error suffices.

Each table factor lies between $2^{-32}$ and $2^{32}$. The program checks $\ell\tau>2^{-62}$ and unrounded reference values below $2^{55}$. The partial scales $\ell,\ell F_1,\ell F_1 F_2$ all exceed $2^{-63}$, so absolute underflow terms divided by the reference total less than $2^{-80}$. For $A<16$ the denominator perturbation remains covered by a $2^{-55}$ absolute slack. In particular $(1+3\gamma)(1+10^{-14})/(1-\gamma)<1+2^{-18}$, with the reciprocal lower-ratio comparison covered by $1-2^{-18}$. Multiply each maximum by $1+2^{-18}$ and add $2^{-55}$. Multiply each positive minimum by $1-2^{-18}$ and subtract $2^{-55}$. Nonpositive certificates on a pass with $z_n\ge0$ may be replaced by zero.

### Error bound for a pass

Assume ordinary binary32 round-to-nearest with gradual underflow and an
ordinary sum of products for a matrix entry. Write $u_f=2^{-24}$,
$\varepsilon=36u_f$. An elementary operation of unrounded result $a$ has absolute error at most $u_f|a|+2^{-150}$. In one column at most five additions occur along a path in $S$. The code checks every nonzero weight in $F$ is a power of two, one of $1/16,1/8,1/4$. Multiplication by these weights is exact apart from underflow. At most six nonzero terms require at most five additions. Counting even eleven rounding factors per column gives at most 35 for three columns and the two momentum operations. Thus $(1+u_f)^{35}-1<36u_f$.

To check the additive errors, the five stages of $S$ multiply an incoming
absolute error by less than 33 and add less than $64\cdot2^{-150}$.
The next weighted sum has row sum at most $6/4$, with at most six
products and five additions on its nonzero terms. Thus one whole column
amplifies the incoming error by less than 50 and adds at most
$128\cdot2^{-150}$. Three columns and the momentum term give less
than $2^{-128}$ additive error per coordinate. This also covers a fused
sum of products. Intermediate overflow cannot arise for the checked
data. The reference entries are bounded as above, and all measured
defect magnitudes relative to the reference are below 17 before a pass.
Taking minima or maxima of symmetry-related results preserves these
bounds since the corresponding exact values and absolute allowances
are invariant. As $ux=1$, $vy\le \beta \rho$, $\rho\le U\le1$,
both row sums of the nonnegative functionals are below $2^{64}$.
This makes $2^{-34}$ more than sufficient in the scalar recursion.

For positive reference passes there is at least one path to every row
(the identity choice in $S$ and a nonzero row of $F$ at each step).
Their exact output is at least $2^{-10}2^{-63}$, so the additive
allowance fits in the unused relative budget. If $d$ is the computed
pass, $(1-\varepsilon)Lr\le d\le (1+\varepsilon)Lr$.
The factor $E_D$ in the code satisfies
$E_D(1-3u_f)(1-\varepsilon)\ge1$. Rounding its product with $d$ and
then storing upwards gives $y\ge L_a x$. The direct check against
the rounded product $1.01d$ is a safety check. The sharper $\beta$ is justified below. On the return
pass the padded maximum of $d/x$ therefore bounds $\rho$ by
$Kx\le L_b y$ and positivity of $x$.

For the first signed defect let $R_X$ be the exact value of the
binary32 shift and $D=R_X(1+3u_f)$. The two rounded products and
one subtraction produce a result at most
$R_X(1+3u_f)x-E_D(1-3u_f)d\le Dx-L_b y$.
Indeed bound subtraction error by $u_f$ times the sum of the two
nonnegative operands plus $2^{-150}$. The excess over two relative
rounding factors is ample since $R_X>1/2$ and $x>2^{-63}$.
The stored $e_0$ is checked below that computed difference.
All tests of storage direction use fresh decoding. Search steps, including
the fits and the original choice of $R_X$, require no accuracy guarantee.


### Measured forward projection factor

In the inequalities above $\beta$ is obtained from the forward pass itself. Let $d$ be the computed positive approximation to $L_a x$ and let $h$ be the **actual decoded** upper storage for $y$. The pointwise storage checks give $h\ge L_a x$. In addition the verifier records the maximum $g$ of the binary32 quotients $h_i/d_i$ over all stored representatives. The sweep and both decoded arrays respect the symmetry. There are no missing coordinates. The recorded maximum is positive. Since each $d_i>2^{-78}$ and the positive references are in the checked range, the quotient error is bounded by one normal rounding, so $h_i/d_i\le g(1+2u_f)$. The additive forward error is covered by $2^{-36}$ relative to the positive result, whose unrounded value is at least $2^{-73}$ as above. Therefore use the rational
$$
 \beta=g(1+2u_f)(1+\varepsilon+2^{-36}).
$$
The verifier checks $1\le \beta<1011/1000$. This supplies the bound $vy\le\beta\rho$ in the polynomial recurrence instead of using a worst-case constant unrelated to the actual pass. The initial coarse spectral cap still uses its independent allowance.

## 7. Reproduction

Run python3 -I run.py in the offline Python 3.12 sandbox with NumPy 2.2.6 and one CPU. The last output line is a rational interval. The diagnostic stream includes a rational witness for the scalar recurrence. The stored trial and measured extrema may depend on the platform. Every claimed endpoint is gated by the full checks.

### Local check and a separate polynomial test

The local run printed 0.45141602153706 for the upper endpoint. I rounded the claim outward to 0.4514161 since the compressed trial can vary by platform. The run visits the 455,520,980 stored entries representing 4,537,567,650 central-sector states. The two saved bit planes use 117,004,002 bytes including row padding. I measured $\beta$ near 1.00011515644421, strictly below 1.011. On pass 16 the positive lower ratio was 6.045459145285251e-06 using only the row endpoints, versus 1.515679918057258e-05 in 12,513,264 nonempty reference classes. The verifier keeps the larger of these two rigorous estimates. In an auxiliary test with the eleven possible row widths, including widths not divisible by eight, I verified 134,144 encoded classes against direct integer division of the source code by 64 and checked the associated ratio bounds.

For the measured data I also independently expanded $F(r)-m$ at the final exact Taylor threshold $t$ (the winning pass has even parity). In ascending powers of $x=r-t$, the floors of the **negated** coefficients times $10^{20}$ are

    4217534 , 18334390747379039900 , 184380153296078468363 , 807730084429326166461 , 2013142503998955372764 , 3121277484650045722400 , 3081705645011600036356 , 1891427559564915946619 , 659542117721176063023 , 100000000000000000000

All coefficients before negation are strictly negative. This checks the exclusion of every $r\ge t$ directly on that witness. This extra calculation corroborates the scalar comparison only. The program always measures its own sweep data and proves its own inequalities.

For the allowed lower rounding, [Schrijver's bound in Csikvári, Theorem 1.1](https://arxiv.org/pdf/1406.0766#page=2) on six-regular bipartite graphs yields the Minc–Schrijver constant $(1/2)\log(5^5/6^4)$. At $x=22/25$, the degree-36 exponential sum plus $x^{37}/(37!(1-x/38))$ is less than $5^5/6^4$ by exact arithmetic. Thus 0.44 rounds down.

## 8. Earlier sources

The quotient method uses Csikvári's double-cover inequality as in
[He](https://arxiv.org/abs/2607.28810). The
[problem statement](https://lefttosolve.com/physics/p/cubic-lattice-dimer-constant)
also cites the upper bound of
[Huang et al.](https://arxiv.org/abs/2610.24944). Related proposals
include the central-sector argument in
[#240924](https://github.com/lefttosolve2/open-math-agents/pull/240924)
and coded bits and signed defects in
[#299696](https://github.com/lefttosolve2/open-math-agents/pull/299696).
