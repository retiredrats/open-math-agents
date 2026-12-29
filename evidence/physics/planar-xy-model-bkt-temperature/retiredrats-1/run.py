# SPDX-License-Identifier: Apache-2.0
# Adapted by retiredrats with Codex from chelindos-eng #375744,
# e23301ce3bbd at Left to Solve. New temperature and a directed
# Bernstein subdivision test for the diagonal Fourier series.
"""Lower certificate for the square-lattice XY model.
For the free-box square-lattice XY model with unit coupling.
Adapted from 0thomas (#352652, commit 82d05362ed0810b266ba9c629c10a4f708004b21)
under Apache-2.0.

The preceding version raised the lower bound on T_c from 72/125 = 0.576 to
11521/20000 = 0.57605 by assigning separate strictly increasing degree-9
Bernstein clocks (CK0, CK2, CK3) to the empty, CE, and CN transitions on the
target cell (0, -1, 0), together with exact Bernstein derivative dominance
checks ensuring the same 145 planar adverse masks apply, exact check of
residual-mass nonnegativity at every control point, and updated rational
parameters. Part I builds on the triangular reflection framework of PRabahy
(#335607) and qadmium (#334926), and the diagonal comparison and joint
series argument of pavel-voronin (#352762), under Apache-2.0.

This version uses the published Aizenman-Simon upper allowance.
See README.md for the comparison, credits, and error analysis.
"""

import json
import math
import sys
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb

# Part I. Exact pivotal comparisons.
BETA = F(125000, 72007)  # 1 / 0.576056
CUTOFF = 37
GRID = 10**28


def need(test, message):
    if not test:
        raise ArithmeticError(str(message))


class Box:
    """Closed interval [lo/GRID, hi/GRID] with directed rounding."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        need(lo <= hi, "empty interval")
        self.lo, self.hi = lo, hi

    def __add__(a, b):
        return Box(a.lo + b.lo, a.hi + b.hi)

    def __sub__(a, b):
        return Box(a.lo - b.hi, a.hi - b.lo)

    def __mul__(a, b):
        if a.lo >= 0 and b.lo >= 0:
            return Box(a.lo * b.lo // GRID, -(-a.hi * b.hi // GRID))
        t = a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi
        return Box(min(t) // GRID, -(-max(t) // GRID))

    def __truediv__(a, b):
        need(b.lo > 0, "nonpositive denominator")
        return Box(
            a.lo * GRID // (b.hi if a.lo >= 0 else b.lo),
            -(-a.hi * GRID // (b.lo if a.hi >= 0 else b.hi)),
        )


def rat(n, d=1):
    f = F(n, d) * GRID
    return Box(f.numerator // f.denominator, -(-f.numerator // f.denominator))


def lower(*xs):
    return Box(min(x.lo for x in xs), min(x.hi for x in xs))


def upper(*xs):
    return Box(max(x.lo for x in xs), max(x.hi for x in xs))


def not_less(a, b, label):
    need(a.lo >= b.hi, label)


ZERO, ONE, TWO = rat(0), rat(1), rat(2)


def bessel(arg):
    # rho_n = arg / (2(n+1) + arg*rho_(n+1)).  Start with 0 <= rho_100 <= 1.
    x = rat(arg)
    ratios = [None] * 100 + [Box(0, GRID)]
    for i in reversed(range(100)):
        ratios[i] = x / (rat(2 * i + 2) + x * ratios[i + 1])
    weight = [ONE]
    for v in ratios[: 2 * CUTOFF + 3]:
        weight.append(weight[-1] * v)
    return ratios, weight


R, U = bessel(BETA)

r = R[0]
T = (
    ONE / r - r,
    rat(718607, 1000000),
    rat(606745, 1000000),
) + (rat(557987, 1000000),) * 70
V = [ONE]
for v in T:
    V.append(V[-1] * v)
s = T[0]
f, g = r * r, ONE - r * r


def dec(n):
    return rat(n, 100000)


Q1, Q2 = ONE - r / s, ONE - r / T[1]
LOSS = Q1 - U[2]
A0_RAW = R[1] * (T[1] - r)
B0_RAW = r * (T[1] - R[1])
A0_I = int(A0_RAW.lo * 100000 // GRID)
B0_I = int(B0_RAW.lo * 100000 // GRID)
A0, B0 = dec(A0_I), dec(B0_I)
A1, B1 = dec(534), dec(2872)
FEE = dec(600)
LEAVE = dec(1673)
D2H_END = dec(15514)
D21_END = dec(93)
P12, P21 = dec(42014), dec(57986)
DEC1220 = dec(1274)
HALF = rat(1, 2)
CORNER = dec(14900)
START = (dec(12000), dec(14000), dec(19000))
UP = (dec(43500), dec(53000), dec(60000))
DOWN = (dec(56500), dec(46500), dec(40000))
FAR = rat(10)
NEAR = rat(29, 10)
FIRST, SECOND = dec(15805), dec(3300)
FRAC_M0_I = 91008
SP_21_C_I = 8420
SP_21_1_I = 0
SP_M0_I = 22555
CAP = 16


@lru_cache(None)
def reflected(h):
    """x_i is for the edge opposite i. Site order is corner, end, end."""
    m = tuple(-v if v <= 0 else v - 1 for v in h)
    x = []
    for i, w in enumerate((V, U, U)):
        a, b = m[i - 1], m[(i + 1) % 3]
        x.append(w[a + b + 1] / w[abs(a - b)])
    return tuple(x)


@lru_cache(None)
def all_nonpositive(h):
    # Order is empty, the three pairs indexed by the omitted vertex, all.
    need(max(h) <= 0, "signs")
    x = reflected(h)
    b = tuple(x[i - 1] * x[(i + 1) % 3] for i in range(3))
    d = lower(*b)

    def proper(i):
        # The largest x_i gives a minimum b_i. Equal ends give x_1=x_2.
        if all(j == i or (i * j > 0 and h[1] == h[2]) or x[i].lo >= x[j].hi for j in range(3)):
            return ZERO
        return upper(ZERO, b[i] - d)

    return (d, *(proper(i) for i in range(3)), ONE - sum(b, ZERO) + TWO * d)


def original(h, i):
    x = reflected(h)
    return upper(ZERO, ONE - x[i] / upper(x[i - 1], x[(i + 1) % 3]))


D2H = dec(int(all_nonpositive((0, -2, 0))[0].lo * 100000 // GRID))
D21 = dec(int(all_nonpositive((0, -1, -2))[0].lo * 100000 // GRID))

# Separate degree-9 Bernstein clocks on the target cell (0, -1, 0):
# CK0 for empty, CK2 for CE, CK3 for CN (with residual probability in all).
CK0_I = (11112, 22224, 33335, 44585, 55558, 66669, 77830, 88890)
CK2_I = (10094, 20000, 31609, 42740, 53857, 64799, 76481, 87588)
CK3_I = (11111, 22222, 33333, 44444, 55556, 66667, 77778, 88889)


def make_clock(ints, denom=100000):
    ck = [ZERO] + [rat(j, denom) for j in ints] + [ONE]
    dv = [rat(9) * (q - p) for p, q in zip(ck, ck[1:])]
    need(all(x.lo > 0 for x in dv), "clock monotonicity")
    return ck, dv


CK0, DV0 = make_clock(CK0_I, 100000)
CK2, DV2 = make_clock(CK2_I, 100000)
CK3, DV3 = make_clock(CK3_I, 100000)

CLOCKS = {(-1, -1): (9432, 17062, 25055, 32861, 46656, 46855, 64514, 67865), (-1, 1): (9233, 18500, 30583, 33055, 57181, 57381, 79340, 79890), (-2, -1): (15068, 40310, 55131, 67021, 72902, 74149, 80811, 95579), (-1, 2): (13398, 43565, 83847, 96511, 98850, 99498, 99676, 99800)}


def check_diagonal():
    # Multiply the geometric Fourier series by 1 - 2*t*x + t*t.
    a, b, c, t = T[:4]
    aa = (ONE + t * t) * (ONE - TWO * a * b) + TWO * a * b * c * t
    bb = TWO * a * (ONE + t * t) - TWO * t * (ONE - TWO * a * b) - rat(6) * a * b * c
    cc = rat(4) * a * b * (ONE + t * t) - rat(4) * a * t - rat(4) * a * b * c * t
    dd = rat(8) * a * b * (c - t)
    # On [-1,1], three times the cubic Bernstein coefficients.
    # Lower endpoints suffice because subdivision is nonnegative.
    c0 = 3*(aa-bb+cc-dd).lo
    c1 = (rat(3)*aa-bb-cc+rat(3)*dd).lo
    c2 = (rat(3)*aa+bb-cc-rat(3)*dd).lo
    c3 = 3*(aa+bb+cc+dd).lo
    todo = [(c0,c1,c2,c3,0)]
    leaves = 0
    max_depth = 0
    while todo:
        p, q, v, w, depth = todo.pop()
        if min(p,q,v,w) > 0:
            leaves += 1
            max_depth = max(max_depth,depth)
            continue
        need(p>0 and w>0 and depth<25, ("Fourier cubic",depth))
        # De Casteljau midpoint subdivision times a common factor 8.
        mid = p+3*q+3*v+w
        todo.append((8*p,4*(p+q),2*(p+2*q+v),mid,depth+1))
        todo.append((mid,2*(q+2*v+w),4*(v+w),8*w,depth+1))
    print("Fourier intervals",leaves,"maximum depth",max_depth,flush=True)
    for delta in (t, c - t, b - c, a - b, ONE - a, b - a * a * a, a * c - b * b, b * t - c * c):
        need(delta.lo > 0, "diagonal curvature")
    need(BETA**2 / 4 < F(4, 5), "Bessel convexity")
    for j in range(3):
        not_less(R[j + 1], R[j] * (R[j] * R[j] if j == 0 else R[j] / R[j - 1]), "Bessel ratio")


def same_sign(h, b):
    # Return the four masses preceding all-together.
    m = -min(h)
    if m == 0:
        return [f, ZERO, g - f, g - f]
    a, c = sorted(h[1:])
    if h[0] == 0 and c == 0:
        k = h.index(-m)
        v = [ZERO] * 4
        if m == 1:
            v[0] = Q1 if b else U[2]
            v[k + 1] = A1 if b else A0
            v[4 - k] = B1 if b else B0
        elif m == 2:
            v[0] = D2H_END if b else D2H
        elif m <= CAP and not b:
            v[0] = rat(FRAC_M0_I, 100000) * R[m] * T[m]
        return v
    if h[0] == 0 and c == -1:
        if m == 1:
            v = LEAVE if b else all_nonpositive(h)[0]
        elif m == 2:
            if b:
                return [D21_END, ZERO, ZERO, ZERO]
            old = all_nonpositive(h)
            return [D21] + list(old[1:4])
        elif m <= CAP:
            v = (rat(7, 20) if b else rat(3, 4)) * all_nonpositive(h)[0]
        else:
            v = ZERO
        return [v, ZERO, ZERO, ZERO]
    if m >= 3:
        return [ZERO] * 4
    old = all_nonpositive(h)
    v = list(old[:4])
    if h[0] == 0:
        need((a, c) == (-2, -2), "two negative ends")
        v = [ZERO if b else q * HALF for q in v]
    elif h[0] == -1 and min(h) == -2 and max(h) == 0:
        i = 4 - h.index(-2)
        v[i] = v[i] * rat(24, 1000)
    return v


def band(m, n):
    # Comparison with the two breakpoints for m>n>=1, m>=3.
    a = R[n]
    for cut, value in ((NEAR, FIRST), (FAR, SECOND)):
        z = cut * R[m - 1]
        if a.hi <= z.lo:
            return value
        need(a.lo > z.hi, "unresolved band")
    return ZERO


def pair(h, i, b):
    # Single positive site i with height n.
    n, m = h[i], -min(h)
    if m == 0:
        if i == 0:
            return (CORNER if b else rat(11, 100)) if n == 1 else ZERO
        return Q1 if n == 1 else Q2 if n == 2 else ZERO
    if 0 in h:
        if i == 0:
            return (UP if b else START)[min(m, 3) - 1] if n == 1 else ZERO
        if h[0] == 0:
            if m == n == 1:
                return HALF if b else original(h, i)
            if (m, n) == (1, 2):
                return P12 if b else DEC1220
            if (m, n) == (2, 1):
                return P21 if b else original(h, i)
            if max(m, n) <= 2:
                return original(h, i)
            if m > n:
                return ONE if b else ONE - band(m, n)
            return HALF if m == n else ZERO
        if max(m, n) <= 2:
            return original(h, i)
        return DOWN[2] if m == 1 else ONE
    if max(m, n) <= 2:
        if h[0] != 1:
            return original(h, i)
        if m == 1:
            return rat(92, 100) if b else rat(25, 100)
        return rat(76, 100) if b else original(h, i)
    if h[0] >= 2:
        if max(h[1:]) == -1:
            return ZERO
        if n == 2:
            return ONE
        return original(h, i)
    if h[0] == 1:
        return rat(69, 100) if max(h[1:]) == -1 else ONE
    if h[0] == -1:
        if m > n:
            return ONE
        if m == n:
            return rat(913, 1000)
        return rat(76, 100) if m == 1 else rat(86, 100)
    return ONE


def extra_checks():
    for m in range(3, CAP + 1):
        not_less(all_nonpositive((0, -m, 0))[0], rat(FRAC_M0_I, 100000) * R[m] * T[m], "zero law")
    not_less(all_nonpositive((0, -1, -2))[0], D21, "empty")
    not_less(D21, D21_END, "D21 order")
    not_less(D2H, D2H_END, "D2H order")
    not_less(D2H_END, Q2, "zero end")
    for h in ((1, 0, 0), (1, -1, -1), (1, -1, -2), (1, -2, -2)):
        if -min(h) < 2:
            not_less(pair(h, 0, 0), original(h, 0), "corner law")
        not_less(pair(h, 0, 1), pair(h, 0, 0), "corner slope")
    c = (R[1] / r) * (R[3] / R[2])
    not_less(c, NEAR * FIRST, "near band")
    not_less(c, FAR * SECOND, "far band")
    need(R[1].lo > (FAR * R[29]).hi, "last representative")
    not_less(R[1], T[2] * T[3] * T[3], "diagonal comparison")
    need(R[2].lo > (FAR * R[35]).hi, "band endpoint")
    need(R[1].hi < (NEAR * R[2]).lo, "first representative")
    need((NEAR * R[6]).hi < R[1].lo and R[1].hi < (FAR * R[6]).lo, "second representative")
    need(min(A1.lo, B1.lo, D21_END.lo) > 0, "retained pairs")
    need(SP_21_C_I >= 0 and SP_21_1_I >= 0 and SP_21_C_I + SP_21_1_I <= 100000, "split 21")
    need(0 <= SP_M0_I <= 100000, "split m0")
    # The derivative must dominate for each interpolation time.
    # A single negative Bernstein coefficient can be harmless.
    for controls in (
        [(A0 - A1)*v - LOSS*u for v,u in zip(DV2,DV0)],
        [(B0 - B1 - FEE)*v - LOSS*u for v,u in zip(DV3,DV0)],
    ):
        certify_comparison(tuple(a.lo for a in controls))


def certify_comparison(c, depth=0):
    if min(c) >= 0:
        return
    need(c[0] >= 0 and c[-1] >= 0 and depth < 18, "derivative dominance")
    n = len(c)-1
    # Unscaled Bernstein coefficients. Retain a common denominator 2^n.
    left, right = [], []
    row = c
    for j in range(n+1):
        left.append(row[0] << (n-j))
        right.append(row[-1] << (n-j))
        row = tuple(a+b for a,b in zip(row,row[1:]))
    certify_comparison(tuple(left),depth+1)
    certify_comparison(tuple(reversed(right)),depth+1)


@lru_cache(None)
def law(h, b):
    if max(h) <= 0:
        v = same_sign(h, b)
        return (*v, ONE - sum(v, ZERO))
    v = [ONE, ZERO, ZERO, ZERO, ZERO]
    if sum(t > 0 for t in h) == 1:
        i = h.index(max(h))
        v[i + 1] = pair(h, i, b)
        v[0] = ONE - v[i + 1]
    return tuple(v)


def final_pair(h, i):
    n, m = h[i], -min(h)
    if m == 0:
        return pair(h, i, 1)
    if 0 not in h:
        return ONE
    if h[0] == 0:
        if m == n:
            return HALF
        if (m, n) == (1, 2):
            return P12
        if (m, n) == (2, 1):
            return P21
        return ONE if m > n else ZERO
    if h[0] > 0:
        return UP[min(m, 3) - 1] if n == 1 else ZERO
    return DOWN[min(n, 3) - 1] if m == 1 else ONE


def final_law(h):
    if max(h) > 0:
        if sum(t > 0 for t in h) > 1:
            return (ONE, ZERO, ZERO, ZERO, ZERO)
        v = [ZERO] * 5
        i = h.index(max(h))
        v[i + 1] = final_pair(h, i)
        v[0] = ONE - v[i + 1]
        return tuple(v)
    if min(h) == 0:
        return law(h, 1)
    d = ZERO
    if h.count(0) == 2:
        d = final_pair(tuple(-x for x in h), h.index(min(h)))
    return (d, ZERO, ZERO, ZERO, ONE - d)


def first_checks():
    check_diagonal()
    extra_checks()
    z = law((0, 0, 0), 0)
    for a, b in (
        (s, r),
        (T[1], r),
        (r, T[2]),
        (T[3], R[1]),
        (R[1], R[2]),
        (g, f),
        (f * z[4], (g - f) * (g - f)),
        (z[4] + g - f, Q1),
        (z[4], CORNER),
        (f, Q1),
        (f, CORNER),
        (Q1, Q2),
        (Q2, ZERO),
        (ONE - Q1, HALF),
        (ONE - Q1, DOWN[0]),
        (ONE - CORNER, UP[0]),
        (ONE - D2H, P21),
        (ONE - D2H, DOWN[1]),
        (LOSS, ZERO),
        (U[2], ZERO),
        (A0_RAW, A0),
        (B0_RAW, B0),
        (B0 - B1, FEE),
        (all_nonpositive((0, 0, -2))[0], D2H),
        (D2H, Q2),
        (all_nonpositive((-1, 0, 0))[0], CORNER),
        (all_nonpositive((0, -1, -1))[0], LEAVE),
        (HALF, original((0, -1, 1), 2)),
        (T[1], R[1]),
        (r, T[3]),
        (U[3], rat(24, 100) * V[4] / s),
        (R[1], V[4] / s),
        (R[2], V[5]),
        (R[3] * s * TWO, V[6]),
        (rat(2, 5), T[3] * T[3]),
        (U[4] / U[1], rat(14, 100) * V[5]),
        (U[5] / U[2], rat(87, 1000) * V[6] / s),
        (R[4], rat(87, 1000) * R[1]),
        (T[3] * T[3] * T[3], U[3]),
        (T[3] * T[3] * T[3], rat(31, 100) * R[1]),
        (R[1], T[2] * (ONE - DOWN[2])),
        (T[3], r * (ONE - START[2])),
    ):
        not_less(a, b, "parameter comparison")
    for h in (
        (0, -1, 1),
        (0, -1, 2),
        (0, -2, 1),
        (0, -2, 2),
        (-1, 0, 1),
        (-1, 0, 2),
        (1, 0, -1),
        (1, 0, -2),
        (2, 0, -1),
        (2, 0, -2),
    ):
        i = h.index(max(h))
        if h[0] > 0 or h == (0, -1, 2):
            not_less(pair(h, i, 0), original(h, i), ("mixed initial", h))
        if h[0] <= 0 and h != (0, -1, 2):
            not_less(final_pair(h, i), original(h, i), ("mixed final", h))
    for j in range(3):
        not_less(ONE, UP[j] + DOWN[j], "overlap")
        not_less(UP[j], START[j], "side increase")
    for a, b in ((Q1, UP[0]), (Q1, DOWN[0])):
        not_less(ONE - a, b, "edge order")
    for p, q in (
        (UP[1], UP[0]),
        (UP[2], UP[1]),
        (UP[0], CORNER),
        (DOWN[0], DOWN[1]),
        (DOWN[1], DOWN[2]),
        (DOWN[0], Q1),
        (P12, Q2),
        (HALF, Q1),
    ):
        not_less(p, q, "mixed order")
    for h in product(range(-17, 6), repeat=3):
        for v in (law(h, 0), law(h, 1), final_law(h)):
            need(min(q.lo for q in v) >= 0, ("negative mass", h))
            mass = sum(v, ZERO)
            need(mass.lo <= GRID <= mass.hi, "normalisation")


# Store Bernstein coefficients times their binomial factors as
# integers in base 2^384. Products then give the coefficients
# of the product polynomial, with the same binomial convention.
BITS = 384
BASE = 1 << BITS
DEG = 26


def packed(terms):
    need(all(0 <= t < 10**7 * GRID for t in terms), "coefficient range")
    return sum(t << (BITS * i) for i, t in enumerate(terms))


@lru_cache(8192)
def unpacked(total):
    out = []
    half = BASE >> 1
    mask = BASE - 1
    for i in range(DEG + 1):
        digit = ((total + half) & mask) - half
        total = (total - digit) >> BITS
        out.append(digit)
    need(total == 0, "polynomial range")
    return tuple(out)


def transfers(h, i):
    sides = tuple(sorted(h[1:]))
    if h[0] == 0 and sides == (-1, 0):
        k = h.index(-1)
        if i == 0:
            return ()
        if i == k:
            return ((4 - k, 4, FEE),)
        return ((0, 4, ZERO - LOSS), (k + 1, 4, A0 - A1), (4 - k, 4, B0 - B1 - FEE))
    a, b = law(h, 0), law(h, 1)
    if h[0] == 0:
        m = -sides[0]
        if sides == (-1, -1):
            return ((0, 4, (a[0] - LEAVE) * HALF),) if i else ()
        if sides == (-2, -1):
            sp = SP_21_C_I if i == 0 else SP_21_1_I if h[i] == -1 else (100000 - SP_21_C_I - SP_21_1_I)
            s_r = rat(sp, 100000)
            return tuple((j, 4, (a[j] - b[j]) * s_r) for j in range(4) if a[j].hi > 0)
        if sides[1] == 0 and 2 <= m <= CAP:
            if h[i] < 0:
                return ()
            s_r = rat(70000 if m == 2 else SP_M0_I, 100000)
            return ((0, 4, (a[0] - b[0]) * (s_r if i else ONE - s_r)),)
        if sides[1] == -1 and 3 <= m <= CAP:
            if h[i] < -1:
                return ()
            return ((0, 4, (a[0] - b[0]) * rat(12 if i else 88, 100)),)
        if sides == (-2, 1):
            if h[i] < 0:
                return ()
            k = 1 + h.index(1)
            return ((0, k, (b[k] - a[k]) * rat(3 if i else 1, 4)),)
        if sides in ((-1, 1), (-1, 2)):
            return ((0, i + 1, b[i + 1] - a[i + 1]),) if h[i] > 0 else ()
        if i != 0:
            return ()
        if sides == (-2, -2):
            return tuple((j, 4, w) for j, w in enumerate(a[:4]) if w.lo > 0)
        if m >= 3 and 0 < sides[1] < m:
            return ((0, 1 + h.index(sides[1]), a[0]),)
    if i == 0 and h[0] == 1 and sides[1] <= 0 and (sides[1] == 0 or sides[0] >= -2):
        return ((0, 1, b[1] - a[1]),)
    return ()


@lru_cache(None)
def layer(h, i, freeze, factor_lo, factor_hi):
    factor = Box(factor_lo, factor_hi)
    sides = tuple(sorted(h[1:]))
    start = law(h, 0)
    end = law(h, 1)
    if h[0] == 0 and sides == (-1, 0):
        k = h.index(-1)
        if freeze:
            need(i != h.index(0, 1), "frozen zero end")
            masses = []
            for p_idx, (a, b) in enumerate(zip(start, end)):
                if p_idx == 4 - k:
                    poly = [(a - x * FEE) * factor * rat(comb(9, j)) for j, x in enumerate(CK3)]
                elif p_idx == 4:
                    poly = [(a + x * FEE) * factor * rat(comb(9, j)) for j, x in enumerate(CK3)]
                else:
                    poly = [a * factor * rat(comb(9, j)) for j in range(10)]
                masses.append((packed([c.lo for c in poly]), packed([c.hi for c in poly])))
            rates = []
            if i == k:
                terms = [factor * FEE * q * rat(comb(8, jj)) for jj, q in enumerate(DV3)]
                rates.append(((i, 4 - k, 4), False, packed([q.lo for q in terms])))
            return masses, rates
        m0 = [((ONE - x) * start[0] + x * end[0]) for x in CK0]
        mk = [((ONE - x) * start[k + 1] + x * end[k + 1]) for x in CK2]
        mn = [((ONE - x) * start[4 - k] + x * end[4 - k]) for x in CK3]
        m4 = [ONE - m0[j] - mk[j] - mn[j] for j in range(10)]
        need(all(v.lo >= 0 for v in m4), "residual mass nonnegative")
        cols = [None] * 5
        cols[0] = m0
        cols[1] = [ZERO] * 10
        cols[k + 1] = mk
        cols[4 - k] = mn
        cols[4] = m4
        masses = []
        for col in cols:
            poly = [v * factor * rat(comb(9, j)) for j, v in enumerate(col)]
            masses.append((packed([c.lo for c in poly]), packed([c.hi for c in poly])))
        rates = []
        if i == k:
            terms = [factor * FEE * q * rat(comb(8, jj)) for jj, q in enumerate(DV3)]
            rates.append(((i, 4 - k, 4), False, packed([q.lo for q in terms])))
        elif i != 0:
            for (j, k_to, c, dv) in (
                (0, 4, ZERO - LOSS, DV0),
                (k + 1, 4, A0 - A1, DV2),
                (4 - k, 4, B0 - B1 - FEE, DV3),
            ):
                neg = c.hi < 0
                cc = ZERO - c if neg else c
                need(cc.lo >= 0, "slope sign")
                terms = [factor * cc * q * rat(comb(8, jj)) for jj, q in enumerate(dv)]
                rates.append(((i, j, k_to), neg, packed([q.hi if neg else q.lo for q in terms])))
        return masses, rates

    if h[0] == 0 and sides in CLOCKS:
        clock, deriv = make_clock(CLOCKS[sides], 100000)
    else:
        clock = [rat(j, 9) for j in range(10)]
        deriv = [rat(9) * (q - p) for p, q in zip(clock, clock[1:])]
    masses = []
    for a, b in zip(start, end):
        poly = [((ONE - x) * a + x * b) * factor * rat(comb(9, j)) for j, x in enumerate(clock)]
        masses.append((packed([c.lo for c in poly]), packed([c.hi for c in poly])))
    rates = []
    for j, k, c in transfers(h, i):
        if c.hi == c.lo == 0:
            continue
        neg = c.hi < 0
        if neg:
            need(i != 0 and h[i] == 0 and sides == (-1, 0), "adverse transfer")
            c = ZERO - c
        need(c.lo >= 0, "slope sign")
        terms = [factor * c * q * rat(comb(8, jj)) for jj, q in enumerate(deriv)]
        rates.append(((i, j, k), neg, packed([q.hi if neg else q.lo for q in terms])))
    return masses, rates


def row(i, a, b, freeze=False, factors=None):
    out = []
    for n, j in enumerate((0, -1, 1, -2, 2)):
        if factors is not None and n >= 3:
            break
        h = ((j, a, b), (a, j, b), (a, b, j))[i]
        if factors is not None:
            v = factors[n]
        elif not j:
            v = ONE
        else:
            w = V if i else U
            v = U[abs(a - j)] / U[abs(a)] * (w[abs(b - j)] / w[abs(b)])
        out.append(layer(h, i, freeze, v.lo, v.hi))
    return out


def profiles(side):
    def plain(a, b, fr=False):
        return (a, b, fr), ONE, ONE, row(side, a, b, fr)

    for a, b in product(range(-2, 3), repeat=2):
        if side or a <= b:
            yield plain(a, b)
    if side:
        yield plain(0, 0, True)
        for a, b in product(range(-2, 3), (-5, -4, -3, 3, 4, 5)):
            yield plain(a, b)
        for j in range(6, 37):
            yield plain(0, -j)
    else:
        yield plain(-1, 0, True)
        for j in range(3, CAP + 1):
            yield plain(-j, 0)
            yield plain(-j, -1)

    def tail(a, b, l, u, k=None):
        if k is None:
            return ("tail", a, b), ONE, ONE, row(side, a, b, False, (ONE, l, u))
        return ("tail", a, b), l, u, row(side, a, b, False, (ONE, ONE, k))

    c1, c2, c3 = (R[i] / R[i - 1] for i in (1, 2, 3))
    if side:
        k = c3 * s * s
        yield tail(3, 0, ZERO, R[3] / T[3], k)
        yield tail(-3, 0, T[3] / R[2], None, k)
        yield tail(-3, 1, T[3] / R[2], None, k)
    else:
        yield tail(-CAP - 1, 0, r / R[CAP], None, c3 * f)
        yield tail(-CAP - 1, -1, ONE / (r * R[CAP]), None, c3 * c1)
        yield tail(-3, -2, ONE / (R[1] * R[2]), None, c3 * c2)
        yield tail(0, 3, ZERO, r * R[3], c3 * f)
        yield tail(1, 3, ZERO, R[1] * R[3], c3 * c1)
        yield tail(-3, 1, ONE, NEAR, c3 * c1)
        yield tail(-7, 1, NEAR, FAR, c3 * c1)
        yield tail(-30, 1, FAR, None, c3 * c1)
        yield tail(-3, 3, c3, c3)
        yield tail(-1, 3, ZERO, R[3] / r, c3 * c1)
        yield tail(-2, 3, ZERO, ONE, c3 * c2)


def wirings(labels=()):
    # 7 and 8 label the terminal blocks. Other blocks are numbered
    # consecutively by order of first appearance among sites 0..5.
    if len(labels) == 6:
        yield labels
        return
    m = max((x for x in labels if x < 6), default=-1)
    for k in (7, 8, *range(m + 2)):
        yield from wirings(labels + (k,))


def merge(w, block):
    if not block:
        return w
    ids = {w[i] for i in block}
    v = min(ids)
    return tuple(v if x in ids else x for x in w)


def options(cell):
    a, b, c = cell
    return ((), (b, c), (a, c), (a, b), (a, b, c))


def planar(labels, order):
    # Outer hexagon of the six neighbors. No linked pair of disjoint classes.
    ring = [labels[i] for i in order]
    for i in range(6):
        for j in range(i + 1, 6):
            if ring[i] == ring[j]:
                continue
            for k in range(j + 1, 6):
                if ring[k] == ring[i] and ring[j] in ring[k + 1 :]:
                    return False
    return True


def masks():
    C = options((0, 1, 6))
    Y = options((6, 2, 3))
    Z = options((4, 6, 5))
    seen = set()
    for wiring in wirings():
        # Both Y orders since we sort heights at its ends.
        if not (planar(wiring, (0, 1, 2, 3, 5, 4)) or planar(wiring, (0, 1, 3, 2, 5, 4))):
            continue
        table = {}
        for i, j, k in product(range(5), repeat=3):
            labels = merge(merge(merge(wiring + (6, 7, 8), C[i]), Y[j]), Z[k])
            table[i, j, k] = int(labels[7] == labels[8])
        # Include every table allowing a loss in C. If only Z can lose,
        # the same group occurs with the two end cells interchanged.
        if not any(
            table[2, j, k] and table[3, j, k] and not table[0, j, k]
            for j, k in product(range(5), repeat=2)
        ):
            continue
        key = tuple(table.values())
        if key in seen:
            continue
        seen.add(key)
        yield table


def indices(tables, i, start, end):
    pairs = list(product(range(5), repeat=2))

    # Site roles i=0,1,2 correspond to cells Y,Z,C. The table uses C,Y,Z.
    # The other cells are in their order of appearance in the table.
    def place(q, j, k):
        return ((j, q, k), (j, k, q), (q, j, k))[i]

    return [
        tuple(
            n
            for n, (j, k) in enumerate(pairs)
            if table[place(end, j, k)] > table[place(start, j, k)]
        )
        for table in tables
    ]


def on_range(A, B, d, l, u):
    # A*x+B/x >= d, x>0 in [l,u]. The three coefficients share a positive factor.
    if d <= 0 or 4 * A * B >= d * d:
        return True
    if l > 0 and A * l * l >= B * GRID * GRID:
        return A * l * l + B * GRID * GRID >= d * l * GRID
    if u is not None and A * u * u <= B * GRID * GRID:
        return A * u * u + B * GRID * GRID >= d * u * GRID
    return False


def split(p):
    # Substitute (2X+Y,Y) into the homogeneous form of degree DEG.
    return tuple(
        sum(p[j] * comb(DEG - j, i - j) for j in range(i + 1)) << (DEG - i)
        for i in range(DEG + 1)
    )


@lru_cache(32768)
def positive(rows, l=GRID, u=GRID, depth=0):
    if len(rows) == 1:
        if min(rows[0]) >= 0:
            return True
    else:
        for C, A, B in zip(*rows):
            need(A >= 0 and B >= 0, "gain")
            if not on_range(A, B, -C, l, u):
                break
        else:
            return True
    if depth == 10:
        return False
    return positive(tuple(map(split, rows)), l, u, depth + 1) and positive(
        tuple(split(row[::-1])[::-1] for row in rows), l, u, depth + 1
    )


# If all ordinary base digits fit in the positive halves, they
# are already the unique centred digits of this polynomial.
SIGN_MASK = sum((BASE >> 1) << (j * BITS) for j in range(DEG + 1))


def positive_digits(value):
    return value >= 0 and value.bit_length() <= (DEG + 1) * BITS and not (value & SIGN_MASK)


def pivotal():
    yrows, zrows = list(profiles(0)), list(profiles(1))
    target = row(2, 0, -1)
    patterns = list(masks())
    need((len(yrows), len(zrows), len(patterns)) == (55, 90, 145), "table counts")

    @lru_cache(None)
    def project(action):
        by_choice = {}
        for n, ids in enumerate(indices(patterns, *action)):
            if ids:
                by_choice.setdefault(ids, []).append(n)
        return tuple(by_choice.items())

    def combine(c, y, z):
        out = [0] * len(patterns)
        for (_, rates), first, second in ((c, y, z), (y, c, z), (z, c, y)):
            for action, neg, coeff in rates:
                # The coefficient of an adverse transfer is an upper
                # bound on its magnitude. Its two other masses use upper bounds.
                a = [coeff * p[neg] for p in first[0]]
                t = [v * q[neg] for v in a for q in second[0]]
                if neg:
                    t = [-x for x in t]
                for ids, which in project(action):
                    contribution = sum(t[j] for j in ids)
                    if contribution:
                        for n in which:
                            out[n] += contribution
        return out

    for (hy, ly, uy, y), (hz, lz, uz, z) in product(yrows, zrows):
        l = (ly * lz).lo
        u = None if uy is None or uz is None else (uy * uz).hi
        need(l >= 0 and (u is None or (u > 0 and u >= l)), "ratio enclosure")
        if hy[0] != "tail" and hz[0] != "tail":
            # All five terms have exact weight ratios.
            total = [sum(row) for row in zip(*(combine(*group) for group in zip(target, y, z)))]
            for idx, val in enumerate(total):
                need(positive_digits(val) or positive((unpacked(val),)), ("central", hy, hz, idx))
        else:
            # Drop nonnegative contributions from the two outer heights.
            terms = [combine(target[i], y[i], z[i]) for i in range(3)]
            for idx, (mid, minus, plus) in enumerate(zip(*terms)):
                if positive_digits(mid):
                    continue
                need(
                    positive(tuple(map(unpacked, (mid, minus, plus))), l, u),
                    ("tail", hy, hz, idx),
                )
    return len(yrows) * len(zrows) * len(patterns)


def lower_temperature():
    first_checks()
    print("Local comparisons passed",flush=True)
    print("Side profiles and exterior tables verified:", pivotal())
    return 1 / BETA


def published_upper():
    # 1/log(1+sqrt(2)) is bounded above by the allowed decimal.
    r = F(141421356,10**8)
    need(0 < r and r*r < 2, "sqrt(2)")
    x = r / (2+r)
    log_lower = 2*sum(x**k/k for k in range(1,26,2))
    upper = F("1.1346")
    need(upper*log_lower > 1, "published comparison")
    return upper


if __name__ == "__main__":
    lo = lower_temperature()
    hi = published_upper()
    print(json.dumps({"interval": [str(lo), str(hi)]}))
