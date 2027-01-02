# SPDX-License-Identifier: Apache-2.0
# Modified by retiredrats with OpenAI Codex from FMP-engineer #419584
# (6f24c81e31abe4d40f43e98a222b0b9d45302f00). Split exponential discounts
# for concurrent late charges, pooled rounding, higher precision factors
# and rowwise integer remainders. The independent switches are from #419584.
# Modified by remuonageru from flash631 #393661
# (edd47b2934fcab54fed0b4057896460d6de725e6).
# Reserves by intervening contacts, conditional closures,
# partial caps, scale selection and fused terminal steps.
# Modified by flash631. Four-edge routes, pair transfers and refunds
# for hidden contacts. Based on flash631 #390104
# (38dd75a81efbe80d78b6a22475293741b8e10c23).
# Adapted from green87945 #370442 (4677dd422a59b2f0fd5321b53eab299cd3d4820b),
# FMP-engineer #344376, Cameron-Lyons #334300 and nikcron #262674,
# lefttosolve2/open-math-agents.

"""Bound the bond threshold of the simple cubic lattice. See README.md for the proof."""

import json
import sys
from fractions import Fraction as F
from itertools import combinations_with_replacement, pairwise

import numpy as np

# Charges in ten-millionths of a natural logarithm.
LOG_UNIT = 10**7

P = F(23039, 100000)
Q = 1 - P
CHORD = 15
BASE = 12
ALL_LIMIT = 995656
TRIPLE_LIMIT = 371500
CREDIT = 57800
EXTRA = 60500
FOUR = {4: (4, 4, EXTRA), 6: (3, 3, EXTRA)}
SCALE = 1 << 28
PAIR_GUARDS = {2: (6, 5), 4: (6, 3), 6: (4, 3), 8: (3, 2), 10: (2, 1), 12: (1, 1), 14: (0, 0)}
TRIPLE_GUARDS = {3: (5, 5), 5: (5, 3), 7: (3, 3), 9: (2, 2)}
STEP = np.array([1, -1, 64, -64, 4096, -4096], np.int32)
MOVES = np.array([0, 2, 3, 4, 5], np.int32)


def floor(x):
    return x.numerator // x.denominator


def ceil(x):
    return -floor(-x)


# Each endpoint of a long pair supports two distinct uses (Sections 5-6).
EARLIER_FRACTION = F(21, 100)
EARLY = ceil(EARLIER_FRACTION * EXTRA)


def reserve(r):
    # Refund just the first hidden later contact, since it already
    # covers the whole apparent payment. For r >= 2 another such
    # contact has to intervene. Only the earlier-contact fractions are then needed.
    return 2 * (CREDIT + EARLY) + EXTRA * (2 if r == 0 else (1 if r == 1 else 0))


EXTRA_REVERSE = ceil(F(TRIPLE_LIMIT * EXTRA, TRIPLE_LIMIT - CREDIT))


def score(x):
    # Floor a dyadic lower bound before taking the first eight positive terms.
    y = F(floor(x * 2**54), 2**54)
    assert 0 <= y <= x < 1
    return floor(LOG_UNIT * sum(y**k / k for k in range(1, 9)))


def check_centres():
    """A shared middle arc may be replaced by independent switches."""
    count = 0
    for m in range(1, 6):
        for n in range(1, 6):
            for t in combinations_with_replacement(range(1, n + 1), m - 1):
                h = t + (n,)
                # Starts and finishes both run from latest to earliest.
                # The last open row contains all earlier open rows.
                rate = P * sum(P * Q ** (m - i - 1) * (1 - Q**k) for i, k in enumerate(h))
                cols = [[] for _ in range(n)]
                for i, k in enumerate(h):
                    for j in range(k):
                        # Closer finishes lie to the right, closer starts above.
                        a = k - 1 - j
                        b = sum(x > j for x in h[:i])
                        if max(a, b) < 4:
                            cols[j].append((i, 1 - P * RATIO[a][b]))
                trial = F(0)
                for mask in range(1, 1 << m):
                    f = F(1)
                    for col in cols:
                        prod = F(1)
                        for i, y in col:
                            if mask >> i & 1:
                                prod *= y
                        f *= Q + P * prod
                    d = mask.bit_count()
                    trial += P**d * Q ** (m - d) * (1 - f)
                assert trial <= rate, (h, trial, rate)
                count += 1
    assert count == 251


RATIO = [
    [F(j, 1000000) for j in row]
    for row in (
        (1000000, 812749, 642281, 412723),
        (812749, 615003, 447041, 218021),
        (642281, 447041, 271505, 111685),
        (412723, 218021, 111685, 2),
    )
]
assert all(
    RATIO[i][j] == RATIO[j][i]
    and 0 <= RATIO[i][j] <= 1
    and (not i or RATIO[i - 1][j] >= RATIO[i][j])
    for i in range(4)
    for j in range(4)
)
check_centres()


def arm(u, v, s):
    """Avoidance factor at a leg and the number also sharing the middle."""
    return Q**u * (1 - P * P) ** v, s


def price(d, x, y):
    a, s = x
    b, t = y
    return score(P**d * a * b * RATIO[s][t] / ((Q + P * a) * (Q + P * b)))


# Reserve for any long pair, using its two earlier pair sequences.
POT = (0, 0, 16000, 26000, 0)
TOLL = np.array([0, 0, 16000, 26000, 26000, 26000, 26000], np.int32)


def long_check():
    worst = LOG_UNIT
    assert min(TOLL[u] - POT[i] for u in range(7) for i in range(min(4, u) + 1)) >= 0
    for k in range(2, 7):
        free = 6 - k
        v = min(8, 4 + free * (free - 1) // 2, 4 * free)
        phi = F(1)
        for i in range(v):
            # Each rank can occur at most once per free neighbour.
            phi *= 1 - P**2 * RATIO[i // free][0]
        # r counts intervening walk neighbours of the centre.
        for r in range(k - 1):
            # The eligibility test at gap two can remove one contact per leg.
            for a in range(max(0, r - 1), r + 1):
                for b in range(max(0, r - 1), r + 1):
                    raw = price(2, (Q**a * phi, 0), (Q**b * phi, 0))
                    assert raw >= POT[a] + POT[b]
                    before = (POT[a - 1] if a else 0) + (POT[b - 1] if b else 0)
                    after = sum(sorted((POT[a], POT[b]), reverse=True)[: k - 2 - r])
                    rest = reserve(r)
                    worst = min(worst, raw + before - rest - after)
                    assert raw + before >= rest + after, (k, r, a, b, raw, before, after, rest)

    print("Worst long-pair surplus",worst,file=sys.stderr)


long_check()


def prices():
    """Rounded logarithmic charges and upper limits for sums at a leg."""
    chord = floor(LOG_UNIT * sum(P**k / k for k in range(1, 25)))
    assert P < F(1, 2) and chord < 3000000
    assert 0 <= 2 * CREDIT <= TRIPLE_LIMIT
    assert chord >= 2 * (ALL_LIMIT + TRIPLE_LIMIT - CREDIT)
    tables, budgets = {}, {}
    unit = arm(0, 0, 0)
    for d, limit in [(2, ALL_LIMIT), (3, TRIPLE_LIMIT)]:
        sums = [0]
        for k in range(12):
            a = arm(k, 0, 0) if d == 2 else arm(0, k, 0)
            val = price(d, a, unit)
            sums.append(min(limit, sums[-1] + val))
        assert sums[-1] == limit
        budgets[d] = np.array(sums, dtype=np.int32)
        inc = np.diff(budgets[d])
        assert np.all(inc[1:] <= inc[:-1])
        # Full price before any per-leg limit. The last three indices
        # play the same role at the second leg as the first three at the first.
        table = np.zeros((7, 9, 4, 7, 9, 4), dtype=np.int32)
        active = {}
        for u in range(7):
            for v in range(9):
                for s in range(1 if d == 2 else min(v, 3) + 1):
                    active[u, v, s] = arm(u, v, s)
        for i, x in active.items():
            for j, y in active.items():
                if j <= i:
                    table[i + j] = table[j + i] = price(d, x, y)
        tables[d] = table
    return chord, tables, budgets


COST_CHORD, PRICE, BUDGET = prices()


def distance(x):
    # Signed base-64 digits, each coordinate in [-31,31].
    a = ((x + 32) & 63) - 32
    b = (((x + 32 * 65) >> 6) & 63) - 32
    c = (x + 32 * 65) >> 12
    return abs(a) + abs(b) + abs(c)


def adjacent(x):
    ax = abs(x)
    return (ax == 1) | (ax == 64) | (ax == 4096)


def prefer(V, i, w):
    """Conclusive comparisons in a possibly truncated prefix."""
    actual = V[i + 1]
    da, db = w - V[i], actual - V[i]
    aa, bb = abs(da), abs(db)
    value = np.zeros_like(aa)
    if i < 2:
        return value
    for k in range(min(i, 6), 0, -1):
        last = V[i - k + 1] - V[i - k]
        axis = abs(last)
        side = np.where(da == last, 1, -1)
        value = np.where(axis == bb, np.where(aa == bb, side, 1), np.where(axis == aa, -1, value))
    a, b = adjacent(w - V[i - 2]), adjacent(actual - V[i - 2])
    return np.where(a != b, np.where(b, 1, -1), value).astype(np.int32)


def neighbours(x, y):
    """Each common neighbour and its input row. All arrays are batched."""
    a = x[:, None] + STEP
    r, idx = np.nonzero(adjacent(a - y[:, None]))
    return r, a[r, idx]


def candidates(V, i, j, d):
    """Simple bypasses, excluding all vertices of the supplied window."""
    a = V[i][:, None] + STEP
    r, idx = np.nonzero(distance(a - V[j][:, None]) == d - 1)
    w = a[r, idx]
    good = np.ones(len(r), bool)
    for k in range((i + 1) % 2, len(V), 2):
        good &= w != V[k][r]
    if j - i == d:
        good &= prefer([x[r] for x in V[: i + 2]], i, w) > 0
    r, w = r[good], w[good]
    if d == 2:
        return r, w, w
    pos, z = neighbours(w, V[j][r])
    r, w = r[pos], w[pos]
    good = np.ones(len(r), bool)
    for k in range(i % 2, len(V), 2):
        good &= z != V[k][r]
    return r[good], w[good], z[good]


def leg(V, i, j, w, z, reverse, d, full=False):
    """Count overlaps and, in a full window, list possible earlier payments.

    For a refund we may see only part of the original price window.
    Count only tests guaranteed to have succeeded there.
    """
    a, step = (j, -1) if reverse else (i, 1)
    left, right = (PAIR_GUARDS if d == 2 else TRIPLE_GUARDS)[j - i]
    lo, hi = i - left, j + right
    W = V[max(0, lo) : hi + 1]

    def definite(k, arg, rows=None):
        # Would the original local preference test have allowed this move?
        # Zero there allows it. A zero in a shorter window can be ambiguous.
        if k - lo < 2:
            return True
        start = max(0, lo)
        index = k - start
        B = W if rows is None else [v[rows] for v in W[: index + 2]]
        pref = prefer(B, index, arg)
        return pref >= 0 if lo >= 0 or index >= 6 else pref > 0

    if full:
        assert lo == 0 and hi + 1 == len(V)
        earlier = []
    u, v, t = (np.zeros_like(w) for _ in range(3))
    for g in range(2, j - i, 2):
        k = a + step * g
        hit = adjacent(V[k] - w)
        if g == 2 and not (d == 3 and j - i == 3 and not reverse):
            hit &= definite(min(k, a), w)
        u += hit
        if full:
            rr = np.flatnonzero(hit)
            if len(rr):
                earlier.append((rr, min(a, k), max(a, k), w[rr], w[rr], 2))
    for g, (guard_left, guard_right) in TRIPLE_GUARDS.items():
        if g > j - i:
            continue
        k = a + step * g
        start, stop = min(a, k), max(a, k)
        rr, m = neighbours(w, V[k])
        if not len(rr):
            continue
        ok = np.ones(len(rr), bool)
        # The original overlap test inspected just the intersection of
        # the two windows. An unseen site can exclude m only if within reach.
        for h in range(max(lo, start - guard_left), min(hi, stop + guard_right) + 1):
            if (h - a) % 2 == 0:
                if h < 0:
                    ok &= distance(m - V[0][rr]) > -h
                elif h >= len(V):
                    ok &= distance(m - V[-1][rr]) > h - len(V) + 1
                else:
                    ok &= m != V[h][rr]
        if g == 3:
            if reverse:
                ok &= definite(k, m, rr)
            elif not (d == 3 and j - i == 3):
                ok &= definite(a, w[rr], rr)
        same = m == z[rr]
        if g == j - i:
            ok &= ~same
            aa, bb = abs(m - V[k][rr]), abs(z[rr] - V[k][rr])
            worse = np.zeros(len(m), bool)
            for h in range(i, j):
                axis = abs(V[h + 1] - V[h])[rr]
                worse = np.where(axis == aa, False, np.where(axis == bb, True, worse))
            ok &= ~worse
        np.add.at(v, rr[ok], 1)
        if d == 3:
            np.add.at(t, rr[ok & same], 1)
        if full:
            h = rr[ok]
            if len(h):
                ar, br = (m[ok], w[h]) if reverse else (w[h], m[ok])
                earlier.append((h, start, stop, ar, br, 3))
    if full:
        return u, v, t, earlier
    return u, v, t


def charge(V, i, j, d):
    rows, w, z = candidates(V, i, j, d)
    out = np.zeros_like(V[0])
    if not len(rows):
        return out
    X = [x[rows] for x in V]
    m, n, a, first = leg(X, i, j, w, z, False, d, True)
    r, t, b, last = leg(X, i, j, z, w, True, d, True)
    assert np.all((a <= n) & (b <= t))
    assert np.all((m <= 6) & (r <= 6) & (n <= 8) & (t <= 8) & (a <= 3) & (b <= 3))
    val = PRICE[d][m, n, a, r, t, b]
    if d == 2:
        val = np.maximum(0, val - TOLL[m] - TOLL[r])
    limit = ALL_LIMIT - (EXTRA if j - i >= 8 else 0)
    triple = TRIPLE_LIMIT - (EXTRA_REVERSE if j - i >= 8 else 0)
    for rev, (u, v, earlier) in enumerate([(m, n, first), (r, t, last)]):
        # The crude per-leg sums often suffice. Only inspect individual
        # earlier prices where the crude cap could change this payment.
        p2, p3 = BUDGET[2][u], BUDGET[3][v]
        need = val + p2 + p3 > limit
        if d == 3:
            need |= val + p3 > triple
        if not np.any(need):
            continue
        sums = {2: np.zeros_like(val), 3: np.zeros_like(val)}
        for rr, start, stop, x, y, kind in earlier:
            sel = need[rr]
            h = rr[sel]
            if not len(h):
                continue
            if stop - start == 2:
                bound = BUDGET[2][1]
            else:
                bound = refund([s[h] for s in X], start, stop, x[sel], y[sel], kind)
            np.add.at(sums[kind], h, bound)
        p2, p3 = np.minimum(p2, sums[2]), np.minimum(p3, sums[3])
        # Only a four-edge candidate that could be paid needs a reserve.
        allowance = np.zeros_like(val)
        if j - i >= 8:
            A, start, radial = (X[::-1], len(X) - 1 - j, z) if rev else (X, i, w)
            sel = np.flatnonzero(need)
            block = [y[sel] for y in A]
            for gap in FOUR:
                allowance[sel] += exposed(block, start, radial[sel], gap, rev)
            allowance = np.minimum(allowance, EXTRA)
        if d == 3:
            reserve = (allowance.astype(np.int64) * TRIPLE_LIMIT + TRIPLE_LIMIT - CREDIT - 1) // (
                TRIPLE_LIMIT - CREDIT
            )
            val = np.minimum(val, np.maximum(0, TRIPLE_LIMIT - reserve.astype(np.int32) - p3))
        val = np.minimum(val, np.maximum(0, ALL_LIMIT - allowance - p2 - p3))
    np.add.at(out, rows, val)
    return out


def refund(V, i, j, w, z, d):
    """Upper bound on a previous provisional charge, before its caps."""
    a = leg(V, i, j, w, z, False, d)
    b = leg(V, i, j, z, w, True, d)
    gross = PRICE[d][a + b]
    if d == 2:
        return np.maximum(0, gross - TOLL[a[0]] - TOLL[b[0]])
    return gross


# When a short reverse role is the first in its range, it may use a
# larger share of a long pair's reserve. Other short roles waive theirs.
def isolated_rates():
    """Maximal protected share when no shorter competing chord is visible."""
    single = [int(PRICE[3][max(0, t - 1), 0, 0, 0, t, t]) for t in range(4)]
    rates = {}
    # t longer chords can precede this use of the surviving leg.
    for h in (9, 11, 13, 15):
        higher = (h - 9) // 2
        rates[h] = min(
            [F(1, 2)]
            + [
                F(CREDIT * (TRIPLE_LIMIT - sum(single[:t])), TRIPLE_LIMIT * single[t])
                for t in range(higher + 1)
            ]
        )
    assert all(F(CREDIT, TRIPLE_LIMIT) <= u <= F(1, 2) for u in rates.values())
    return rates


RATES = isolated_rates()


def crowded(A, h):
    # A starts at the walk site used as an interior vertex of the detour.
    repeat = np.zeros_like(A[0], bool)
    for t in range(max(7, h - 6), h, 2):
        repeat |= adjacent(A[t] - A[0])
    return repeat


def short_reserve(A):
    h = len(A) - 1
    u = RATES[h]
    # If q counts extra four-edge payments on this leg, then
    # t + q/(1-delta) <= N. Maximize (1-u)t + q at 0 <= q <= EXTRA.
    base = F(CREDIT, TRIPLE_LIMIT)
    pay = ceil((1 - u) * TRIPLE_LIMIT + (u - base) * EXTRA / (1 - base))
    return np.where(crowded(A, h), TRIPLE_LIMIT, pay)


def chords(V):
    """Chord cost minus refunds for shorter intervals inside this chord."""
    n = len(V) - 1
    result = np.zeros_like(V[0])
    rows = np.flatnonzero(adjacent(V[0] - V[-1]))
    if not len(rows):
        return result
    X = [x[rows] for x in V]
    cost = np.full(len(rows), COST_CHORD, np.int32)
    for rev, Y in enumerate([X, X[::-1]]):
        # A provisional shortcut uses Y[n] as the internal vertex next
        # to Y[0]. It cannot have seen Y[n] in its guard.
        top = np.zeros_like(cost)
        pairs = np.zeros_like(cost)
        triples = np.zeros_like(cost)
        for g, guards in PAIR_GUARDS.items():
            if n - g <= guards[0 if rev else 1]:
                continue
            possible = adjacent(Y[n] - Y[g])
            if g == 2 and rev:
                possible &= prefer(X, n - g, Y[n]) >= 0
            pairs += possible
            sel = np.flatnonzero(possible)
            if len(sel):
                prefix = [v[sel] for v in X]
                i = n - g if rev else 0
                top[sel] += refund(prefix, i, i + g, Y[n][sel], Y[n][sel], 2)
        for g, guards in TRIPLE_GUARDS.items():
            guard = guards[0 if rev else 1]
            if n - g <= guard:
                continue
            r, u = neighbours(Y[n], Y[g])
            good = np.ones(len(r), bool)
            for k in range(0, g + guard + 1, 2):
                good &= u != Y[k][r]
            if g == 3 and rev:
                good &= prefer([v[r] for v in X[: n - g + 2]], n - g, u) >= 0
            np.add.at(triples, r[good], 1)
            h = r[good]
            if len(h):
                i = n - g if rev else 0
                ar, br = (u[good], Y[n][h]) if rev else (Y[n][h], u[good])
                np.add.at(top, h, refund([v[h] for v in X], i, i + g, ar, br, 3))
        cost -= np.minimum(top, np.minimum(ALL_LIMIT, BUDGET[2][pairs] + BUDGET[3][triples]))
    # Reserve both reverse radial budgets when the other end of the
    # provisional interval may be more than 14 steps from this chord.
    if n > 7:
        cost -= short_reserve(X) + short_reserve(X[::-1])
    assert np.all(cost >= COST_CHORD - 2 * (ALL_LIMIT + TRIPLE_LIMIT))
    result[rows] = cost
    return result


def reverse_refunds(V):
    """Reverse roles with total span at most 14. Longer chords need only a top-up."""
    n = len(V) - 1
    rows, u = neighbours(V[0], V[n])
    X = [x[rows] for x in V]
    out = np.zeros_like(V[0])
    for g, (left, right) in TRIPLE_GUARDS.items():
        for Y, guard in [(X, right), (X[::-1], left)]:
            if not guard < n - g:
                continue
            good = adjacent(Y[n] - Y[g])
            if g == 3 and Y is not X:
                good &= prefer(X, n - g, Y[n]) >= 0
            # A visible second interior outside the guard pays via a forward chord.
            for k in range(1, n, 2):
                good &= u != Y[k]
            if np.any(good):
                A = [v[good] for v in X]
                ar, br = u[good], Y[n][good]
                if Y is X:
                    limit = refund(A, 0, g, ar, br, 3)
                else:
                    limit = refund(A, n - g, n, br, ar, 3)
                limit = np.minimum(limit, BUDGET[3][1])
                if n - g > 7:
                    span = n - g
                    side = [v[good] for v in Y[::-1][: span + 1]]
                    rate = RATES[span]
                    assert 0 < rate.numerator < rate.denominator < 2**43
                    topup = (
                        limit.astype(np.int64) * rate.numerator + rate.denominator - 1
                    ) // rate.denominator
                    limit = np.where(crowded(side, span), 0, topup).astype(np.int32)
                np.add.at(out, rows[good], limit)
    return out


def projected_refund(V):
    """Cover a gap-seven chord and gap-nine detour using 14 of 16 steps."""
    out = np.zeros_like(V[0])
    for rev, Y in enumerate((V, V[::-1])):
        rows = np.flatnonzero(adjacent(Y[0] - Y[7]) & (distance(Y[14] - Y[0]) <= 4))
        if not len(rows):
            continue
        X = [x[rows] for x in Y]
        a = adjacent(X[9] - X[0])
        if not rev:
            a &= prefer(X[5:], 2, X[0]) >= 0
        else:
            a &= prefer(X[::-1], 5, X[0]) > 0
        # guaranteed counted pairs
        u = a.astype(np.int32) + adjacent(X[11] - X[0]) + adjacent(X[13] - X[0])

        # The other internal vertex must be adjacent to the chord end
        # and within three steps of site 14. Sites inside the guard are
        # excluded. Earlier visible sites give a forward refund instead.
        z = X[0][:, None] + STEP
        possible = distance(z - X[14][:, None]) <= 3
        for j in range(1, 15, 2):
            possible &= z != X[j][:, None]
        count = np.sum(possible, axis=1)
        one = PRICE[3][u, 0, 0, 0, 0, 0]
        two = PRICE[3][u, 1, 0, 0, 0, 0]
        out[rows] += (count >= 1) * one + (count >= 2) * two
    return out


# Put one independent continuous priority on every true four-edge competitor.
PRIORITY_SCALE = 1 << 23


def priority_table():
    # Residual rivals with a displaced interior arc can be
    # discounted since that arc may already be open.
    p2, p3 = 1 - P**2, 1 - P**3
    share = P / (1 + P)
    chi = 1 - F(5, 6) * P**3
    assert 0 < p2 < p3 < chi < 1
    late = 1 - EARLIER_FRACTION
    assert Q < late < 1
    for m in range(6):
        for d in range(9):
            original = p3**d * Q**m
            assert chi**d * late**m * (1 - share * (1 - original)) <= original
    exact = {}
    tab = np.zeros((8, 39), np.int32)
    for a in range(8):
        for b in range(39 - a):
            for d in range(min(17, 39 - a - b)):
                t = (
                    1 + a * p2 * exact.get((a - 1, b, d), 0)
                    + b * p3 * exact.get((a, b - 1, d), 0)
                    + d * chi * exact.get((a, b, d - 1), 0)
                ) / (1 + a + b + d)
                exact[a, b, d] = t
                if d == 16 or b == 0:
                    tab[a, a + b + d] = floor(PRIORITY_SCALE * t)
    assert np.all(np.diff(tab, axis=0) <= 0)
    for a in range(8):
        assert np.all(np.diff(tab[a, a:]) <= 0)
    return tab


ORDER = priority_table()


def axial(v, k):
    d = abs(v)
    return (d == k) | (d == 64 * k) | (d == 4096 * k)


def overlap(A, i, w, x):
    # Count three-move simple routes and the subset using the specified next arc.
    total = np.zeros_like(w)
    both = np.zeros_like(w)
    for g in FOUR:
        if i + g >= len(A):
            continue
        site = A[i + g]
        b = site - w
        d = distance(b)
        # Signed permutations of (1,1,1) have |code| = 4096 +/- 64 +/- 1.
        triple = (abs(b) == 4031) | (abs(b) == 4033) | (abs(b) == 4159) | (abs(b) == 4161)
        total += np.where(
            d == 1, 4, np.where(d == 3, np.where(axial(b, 3), 1, np.where(triple, 6, 3)), 0)
        ).astype(np.int32)
        c = site - x
        both += (distance(c) == 2) * (2 - axial(c, 2).astype(np.int32) - (d == 1))
    return total - 1, both - 1


# The two arcs at each end may already be open. Compare all four patterns.
END_SCALE = 1 << 23
FOUR_BASE = floor(LOG_UNIT * P**4)
assert 0 < FOUR_BASE * END_SCALE**2 < 1 << 63


def end_table():
    """Lower multiplier for one end under all four opening patterns.

    m counts all alternate entrances, fixed the compulsory subset,
    l the later pair conflicts and c the
    exits at the centre. v groups and e single events bound the
    remaining triples that share the outer arc.
    """
    table = np.empty((6, 2, 2, 5, 5, 9), np.int32)
    for m, fixed, l, c, v, e in np.ndindex(table.shape):
        a = Q**l * (Q + P * Q**5) ** v * (1 - P**2) ** e
        compulsory = Q**min(m,fixed) * (1 - EARLIER_FRACTION)**max(0,m-fixed)
        joint = a * Q**c
        table[m, fixed, l, c, v, e] = floor(
            END_SCALE * compulsory * joint / (Q + P * Q * a + P**2 * joint)
        )
    return table


END_PRICE = end_table()


def price_four(a, b, order):
    value = (FOUR_BASE * a.astype(np.int64) * b) // END_SCALE**2
    return (value * order // PRIORITY_SCALE).astype(np.int32)


def four_routes(V, i, j):
    # Enumerate all routes i -> w -> x -> z -> j.
    a = V[i][:, None] + STEP
    d = distance(a - V[j][:, None])
    ok = (d == 3) | (d == 1)
    for k in range((i + 1) % 2, len(V), 2):
        ok &= a != V[k][:, None]
    r, b = np.nonzero(ok)
    w = a[r, b]
    if j - i == 4:
        keep = prefer([y[r] for y in V[: i + 2]], i, w) > 0
        r, w = r[keep], w[keep]
    a = w[:, None] + STEP
    ok = distance(a - V[j][r, None]) == 2
    for k in range(i % 2, len(V), 2):
        ok &= a != V[k][r, None]
    h, b = np.nonzero(ok)
    x, r, w = a[h, b], r[h], w[h]
    h, z = neighbours(x, V[j][r])
    x, r, w = x[h], r[h], w[h]
    ok = z != w
    for k in range((i + 1) % 2, len(V), 2):
        ok &= z != V[k][r]
    return r[ok], w[ok], x[ok], z[ok]


def load_end(V, i, w, x, rev, gap):
    # Count earlier payments through gap seven, omitting definite
    # preference losses, and count the blocking conditions.
    side = w[:, None] + STEP
    available = side != x[:, None]
    u, v, block, omit = (np.zeros_like(w) for _ in range(4))
    later = np.zeros_like(w)
    span = np.zeros_like(w)
    avoid = np.zeros_like(w)
    for t in range(i % 2, len(V), 2):
        available &= side != V[t][:, None]
        if t != i:
            hit = adjacent(w - V[t])
            block += hit
            if i < t:
                later += hit
                span += hit * ((t-i)//2)
            if i < t <= i + 6:
                if t == i + 2:
                    # An earlier charged pair had to win at its start.
                    test = prefer(V[::-1], len(V)-1-t, w) if rev else prefer(V, i, w)
                    avoid = hit & (test < 0)
                    hit &= test >= 0
                u += hit
    for t in range((i + 1) % 2, i + 2, 2):
        omit += adjacent(x - V[t])
    possible = np.zeros_like(side, dtype=np.int8)
    centre = np.zeros_like(w)
    for g, (left, right) in TRIPLE_GUARDS.items():
        t = i + g
        if t < len(V):
            touch = adjacent(side - V[t][:, None])
            if g < 9:
                if rev:
                    left, right = right, left
                test = touch.copy()
                for j in range(i % 2, len(V), 2):
                    if i - left <= j <= t + right:
                        test &= side != V[j][:, None]
                if g == 3:
                    if rev:
                        orient = [s[:,None] for s in V[::-1]]
                        can = prefer(orient, len(V)-1-t, side) >= 0
                        centre_ok = prefer(V[::-1], len(V)-1-t, x) >= 0
                    else:
                        centre_ok = prefer(V,i,w) >= 0
                        can = centre_ok[:,None]
                    test &= can
                    touch &= can
                v += np.sum(test, axis=1, dtype=np.int32)
            possible += touch
            centre += adjacent(x - V[t]) & (centre_ok if g == 3 else True)
        else:
            assert g == 9
            possible += distance(side - V[-1][:, None]) <= 1 + t - (len(V) - 1)
            centre += distance(x - V[-1]) <= 1 + t - (len(V) - 1)
    cross = later > 0
    # The single later start is at offset 2*span. Each extra
    # retained long finish must lie between offsets 11 and 9+2*span.
    c = np.minimum(centre + (centre > 0) * span, 4 - omit)
    other = cross * np.sum(available & (possible > 0), axis=1, dtype=np.int32)
    few = ~cross * np.sum(available * possible, axis=1, dtype=np.int32)
    few = np.minimum(few, 8)
    # The amount available for all four-edge payments on this leg.
    room = np.minimum(
        ALL_LIMIT - BUDGET[2][u] - BUDGET[3][v],
        (TRIPLE_LIMIT - BUDGET[3][v].astype(np.int64))
        * (TRIPLE_LIMIT - CREDIT) // TRIPLE_LIMIT,
    )
    room = np.maximum(0, np.minimum(room, EXTRA)).astype(np.int32)
    keep = (later <= 1) & (room > 0)
    if not rev and i + 8 < len(V):
        keep &= ~adjacent(w - V[i + 8])
    # The only other start at gap four or six leading to this
    # finish is two positions away. Always close that entrance.
    strict = adjacent(w - V[i + (2 if gap == 6 else -2)])
    return END_PRICE[block, strict.astype(np.int32), (cross & ~avoid).astype(np.int32), c, other, few] * keep, room


def four_parts(V, g):
    """One candidate per row and interior triple. Keep zero payments too."""
    i, right, cap = FOUR[g]
    j = i + g
    assert len(V) == j + right + 1
    r, w, x, z = four_routes(V, i, j)
    if not len(r):
        return r, w, x, z, w
    A = [y[r] for y in V]
    first, left_cap = load_end(A, i, w, x, False, g)
    last, right_cap = load_end(A[::-1], right, z, x, True, g)
    n1, m1 = overlap(A, i, w, x)
    n2, m2 = overlap(A[::-1], right, z, x)
    both = m1 + m2 + (~axial(w - z, 2)).astype(np.int32)
    total = 16 + n1 + n2
    assert both.min() >= 0 and both.max() <= 7 and total.min() >= 16 and total.max() <= 38
    value = price_four(first, last, ORDER[both, total])
    # Scale each group down at both legs. The smaller payment works for both.
    pay = value.copy()
    for rev, site in enumerate((w, z)):
        B, k = (A[::-1], right) if rev else (A, i)
        leg = site - B[k]
        t = abs(leg)
        key = 6 * r + 2 * ((t == 64).astype(np.int32) + 2 * (t == 4096)) + (leg < 0)
        total = np.zeros(6 * len(V[0]), np.int32)
        np.add.at(total, key, value)
        # room is common to all candidates with the same leg.
        limit = right_cap if rev else left_cap
        if g == 6:
            other = exposed(B, k, site, 4, rev)
            limit = np.maximum(0, limit - other)
        scaled = value.astype(np.int64) * limit // np.maximum(1, total[key])
        pay = np.minimum(pay, scaled.astype(np.int32))
    return r, w, x, z, pay


def four_charge(V, g):
    out = np.zeros_like(V[0])
    r, _, _, _, payments = four_parts(V, g)
    np.add.at(out, r, payments)
    return out


def exposed(Y, pos, w, g, rev, earlier_contact=False):
    # Upper bound the amount on one specified leg. Only use positions
    # in the original pricing window and a possible win for an equal path.
    a, b, cap = FOUR[g]
    left, right = (b, a) if rev else (a, b)
    start, end = max(0, pos - left), min(len(Y) - 1, pos + g + right)
    Z = Y[start : end + 1]
    i, j = pos - start, pos - start + g
    base = np.zeros_like(w)
    h = distance(w - Z[j])
    keep = (h == 1) | (h == 3)
    for k in range((i + 1) % 2, len(Z), 2):
        keep &= w != Z[k]
    if g == 4 and not rev:
        keep &= prefer(Z, i, w) >= 0
    r = np.flatnonzero(keep)
    if not len(r):
        return base
    x = w[r, None] + STEP
    ok = distance(x - Z[j][r, None]) == 2
    for k in range(i % 2, len(Z), 2):
        ok &= x != Z[k][r, None]
    t, c = np.nonzero(ok)
    r, x = r[t], x[t, c]
    t, z = neighbours(x, Z[j][r])
    r, x = r[t], x[t]
    good = z != w[r]
    for k in range((i + 1) % 2, len(Z), 2):
        good &= z != Z[k][r]
    if rev and g == 4 and j < len(Z) - 2:
        good &= prefer([p[r] for p in Z[::-1]], len(Z) - 1 - j, z) >= 0
    r, x, z = r[good], x[good], z[good]
    h = w[r]
    earlier = np.zeros_like(r)
    later = np.zeros_like(r)
    for k in range(i % 2, len(Z), 2):
        if k > i:
            later += adjacent(Z[k][r] - h)
        if k < j:
            earlier += adjacent(Z[k][r] - z)
    valid = (later <= 1) & (earlier <= 1)
    r, h, x, z = r[valid], h[valid], x[valid], z[valid]
    # Upper bounds use only visible constraints.
    m, n, t, u = (np.zeros_like(r) for _ in range(4))
    for k in range(i % 2, len(Z), 2):
        if k != i:
            m += adjacent(Z[k][r] - h)
        if k != j:
            n += adjacent(Z[k][r] - z)
    for k in range((i + 1) % 2, len(Z), 2):
        if i + 3 < k <= i + 9:
            t += adjacent(Z[k][r] - x)
        if j - 9 <= k < j - 3:
            u += adjacent(Z[k][r] - x)
    b1 = i + (2 if g == 6 else -2)
    b2 = j - (2 if g == 6 else -2)
    force1 = adjacent(h - Z[b1][r]).astype(np.int32) if b1 >= 0 else 0
    force2 = adjacent(z - Z[b2][r]).astype(np.int32) if b2 < len(Z) else 0
    guaranteed1 = later[valid] - adjacent(h - Z[i+2][r])
    guaranteed2 = earlier[valid] - adjacent(z - Z[j-2][r])
    first = END_PRICE[m, force1, guaranteed1, t, 0, 0]
    last = END_PRICE[n, force2, guaranteed2, u, 0, 0]
    # Any visible endpoint gives a lower bound on the penalty
    # in the original window. The route itself always appears.
    if not len(r):
        return base
    visible = [a[r] for a in Z]
    n1, m1 = overlap(visible, i, h, x)
    n2, m2 = overlap(visible[::-1], len(Z) - 1 - j, z, x)
    both = m1 + m2 + (~axial(h - z, 2)).astype(np.int32)
    total = 16 + n1 + n2
    assert both.min() >= 0 and both.max() <= 7 and total.min() >= 16 and total.max() <= 38
    cost = price_four(first, last, ORDER[both, total])
    np.add.at(base, r, cost)
    top = np.minimum(base, cap)
    if earlier_contact:
        return (top.astype(np.int64) * EARLIER_FRACTION.numerator + EARLIER_FRACTION.denominator - 1) // EARLIER_FRACTION.denominator
    return top


def four_refunds(V):
    """Subtract charges for unseen sites on the walk and hidden contacts.

    Odd spans give chords, even spans give a pair through w. Earlier
    contacts cost 21 percent, except when w itself is on the walk.
    """
    n = len(V) - 1
    out = np.zeros_like(V[0])
    if n % 2:
        r = np.flatnonzero(adjacent(V[0] - V[n]))
    else:
        r, w = neighbours(V[0], V[n])
        ok = np.ones(len(w), bool)
        for k in range(1, n, 2):
            ok &= w != V[k][r]
        r, w = r[ok], w[ok]
    for rev, Y in enumerate((V, V[::-1])):
        # Direct roles use the full span. Backward roles may instead
        # need a combined window including the route itself.
        direct = np.zeros(len(r), np.int32)
        back = 0
        for g, (a, b, cap) in FOUR.items():
            left, right = (b, a) if rev else (a, b)
            h = n - g
            if h > right:
                direct += exposed([v[r] for v in Y], 0, Y[n][r] if n % 2 else w, g, rev)
            if n % 2:
                if left < h <= 7:
                    t = np.flatnonzero(adjacent(Y[0] - Y[h]))
                    out[t] += exposed([v[t] for v in Y], h, Y[0][t], g, rev)
                continue
            if n > left and n + g > 12:
                back += cap
            if h > left and n <= 12:
                u, y = neighbours(Y[0], Y[h])
                valid = np.ones(len(y), bool)
                for k in range(1, n, 2):
                    valid &= y != Y[k][u]
                u, y = u[valid], y[valid]
                debit = exposed([v[u] for v in Y], h, y, g, rev, earlier_contact=True)
                np.add.at(out, u, debit.astype(np.int32))
        np.add.at(out, r, np.minimum(direct, EXTRA) + ceil(EARLIER_FRACTION * min(EXTRA, back)))
    return out


def incremental_cost(n, V):
    """Contributions using this full window of n steps, charged at its end."""
    out = np.zeros_like(V[0])
    for d, rules in [(2, PAIR_GUARDS), (3, TRIPLE_GUARDS)]:
        for gap, (left, right) in rules.items():
            if left + gap + right == n:
                out += charge(V, left, n - right, d)
    for g, (a, b, _) in FOUR.items():
        if n == a + b + g:
            out += four_charge(V, g)
    if 6 <= n <= 15:
        out -= four_refunds(V)
    if n % 2:
        out += chords(V)
    elif n >= 6:
        out -= reverse_refunds(V)
        if n == 14:
            x = projected_refund(V)
            out -= (
                (x.astype(np.int64) * (TRIPLE_LIMIT - CREDIT) + TRIPLE_LIMIT - 1) // TRIPLE_LIMIT
            ).astype(np.int32)
    return out


def recoding_table():
    # The canonical basis scans the word from newest to oldest. A fresh
    # last step selects and possibly reverses the new first coordinate.
    tab = np.arange(4096, dtype=np.uint64)
    out = []
    for s in map(int, MOVES):
        block = 0
        for k in range(0, 12, 3):
            old = (tab >> k) & 7
            shifted = np.where(
                old // 2 == s // 2, (old ^ s) & 1, np.where(old // 2 < s // 2, old + 2, old)
            )
            block = block + (shifted << k)
        out.append(block)
    return np.array(out, dtype=np.uint64)


def extend(w, j, length, recode):
    new = np.zeros_like(w)
    for k in range(0, 3 * length, 12):
        new |= recode[j, (w >> k) & 4095] << k
    # The newest direction is 0 and takes the low three bits.
    return (new & ((1 << (3 * length)) - 1)) << 3


def walk(w, length):
    origin = np.zeros(len(w), dtype=np.int32)
    sites = [origin]
    used = np.zeros_like(origin)
    for k in range(3 * length - 3, -1, -3):
        s = ((w >> k) & 7).astype(np.int32)
        sites.append(sites[-1] + STEP[s])
        used = np.maximum(used, (s >> 1) + 1)
    return sites, used


# Round the number of possible previous triples up to one of five values.
TRIPLE_COUNTS = (0, 1, 2, 4, 8)
TRIPLE_CLASS = np.array([0, 1, 2, 3, 3, 4, 4, 4, 4], np.int32)
assert all(TRIPLE_COUNTS[k] >= v for v, k in enumerate(TRIPLE_CLASS))


def contact_data(V):
    """Four bits for each end of a word and each possible radial direction."""

    def counts(A):
        w = A[0][:, None] + STEP
        u = sum(adjacent(w - A[t][:, None]).astype(np.int32) for t in range(2, min(15, len(A)), 2))
        v = np.zeros_like(u)
        for g in TRIPLE_GUARDS:
            x = w - A[g][:, None]
            # At distance two, axial differences give one common neighbour
            # and mixed differences give two.
            axial = (abs(x) == 2) | (abs(x) == 128) | (abs(x) == 8192)
            v += (distance(x) == 2).astype(np.int32) * (2 - axial.astype(np.int32))
        return w, u, TRIPLE_CLASS[v]

    # The head records even contacts through step 12. At step 16 the
    # single remaining test at step 14 comes from the tail.
    w, u, t = counts(V[:13])
    head = np.where((w == V[1][:, None]) | (u >= 2), 10, 5 * u + t)
    z, b, c = counts(V[::-1])
    tail = np.where(adjacent(z - V[-3][:, None]), 2, (b > 0).astype(np.int32)) * 5 + c
    out = np.empty((len(u), 7), np.uint8)
    out[:, :6] = head + 16 * tail
    # For a 17-chord this is the step-14 test for its forward first leg.
    out[:, 6] = adjacent(V[-1] - V[-4])
    return out


def late_amounts():
    # Only pay a gap-16 pair when it has at most one intervening contact.
    pair = np.zeros((16, 16), np.int32)
    for a in range(10):
        for b in range(15):
            u = a // 5 + (b >= 10)
            if u <= 1:
                raw = PRICE[2][u, TRIPLE_COUNTS[a % 5], 0, u, TRIPLE_COUNTS[b % 5], 0]
                pair[a, b] = min(
                    max(0, raw - reserve(u)), ALL_LIMIT - EXTRA - TRIPLE_LIMIT - BUDGET[2][u]
                )
    assert np.all(pair >= 0)
    # A 17-chord with zero shorter pair contacts has a separate
    # contribution for each forward role. Reserve for a possible false 16-pair.
    extra = np.zeros(16, np.int32)
    for a in range(5):
        extra[a] = ALL_LIMIT - EXTRA - BUDGET[3][TRIPLE_COUNTS[a]] - pair[a, :5].max()
        assert extra[a] >= 0
    assert np.all(pair[:5, :5] == pair[:5, :5].T)
    return pair, extra


FAR_PAIR, FAR_CHORD = late_amounts()

# Split the two late discounts without linearizing the whole interval.
UNIT = 1 << 31
FINE = 1 << 24


def discount(x, degree):
    # Alternating Taylor polynomial for 1-exp(-x/LOG_UNIT).
    assert 0 <= x <= LOG_UNIT
    z = F(x, LOG_UNIT)
    v = F(1)
    for j in range(degree, 1, -1):
        v = 1 - v * z / j
    return v * z


def make_discount_table(prices, other_bound):
    # At most two entries from this family can be charged together.
    atoms = {int(x) for x in prices.flat} | {0}
    assert min(atoms) == 0
    keys = sorted({a + b for a in atoms for b in atoms})
    damp = 1 - discount(other_bound, 9) / 2
    assert 0 < damp <= 1
    values = [floor(UNIT * discount(a, 10) * damp) for a in keys]
    assert values[0] == 0 and max(values) < UNIT
    assert all(a < b for a,b in pairwise(values))
    return np.array(keys, np.int32), np.array(values, np.int64)


def discount_tables():
    A, B = 2 * int(FAR_PAIR.max()), 2 * int(FAR_CHORD.max())
    assert 0 < A + B <= LOG_UNIT
    pairs = make_discount_table(FAR_PAIR, B)
    chords = make_discount_table(FAR_CHORD, A)
    assert pairs[0][-1] == A and chords[0][-1] == B
    # A second proof on the complete product of the two charge sets.
    # This only needs the even-degree lower Taylor bound.
    for a, u in zip(*pairs):
        for b, v in zip(*chords):
            assert int(u) + int(v) <= UNIT * discount(int(a)+int(b), 10)
    residual = UNIT - int(pairs[1][-1]) - int(chords[1][-1])
    assert 4*UNIT//5 < residual <= UNIT
    print("Possible charges",len(pairs[0]),len(chords[0]),"bounds",A,B,
          "discount maxima",pairs[1][-1],chords[1][-1],
          "remainder",residual,file=sys.stderr,flush=True)
    return pairs, chords, residual


PAIR_DISCOUNT, CHORD_DISCOUNT, RESIDUAL = discount_tables()


def lookup(table, charge):
    keys, values = table
    pos = np.searchsorted(keys, charge)
    assert np.all(keys[pos] == charge)
    return values[pos]


def head_axes(data, x, y, z, j):
    """Choose one contact code per axis for a shortest approach."""
    # Each live component determines a sign of approach to the target.
    # Track its header by axis in the current frame.
    cols = np.column_stack((x > 0, 2 + (y > 0), 4 + (z > 0))).astype(np.int32)
    a, b, c = (np.take_along_axis(data, cols, axis=1) & 15).T
    return rotate_headers(a, b, c, j)


def rotate_headers(a, b, c, j):
    u = np.where(j == 0, a, np.where(j <= 2, b, c))
    v = np.where(j == 0, b, a)
    w = np.where(j <= 2, c, b)
    return u.astype(np.int32) + 16 * v.astype(np.int32) + 256 * w.astype(np.int32)


def transfer():
    """All normalized words by length, with one column per nonreversing move."""
    # Row 0 kills invalid continuations. Row 1 is the one-step walk.
    size = 18103793
    chunk = 1 << 16
    offsets = np.zeros(size, np.int32)
    flags = np.zeros((size, 7), np.uint8)
    suffix = np.zeros(size, np.int32)
    limits = []
    dest = np.zeros((size, 5), np.int32)
    cost = np.zeros_like(dest)
    word = np.array([0], np.uint64)
    parent = np.array([0], np.int32)
    left, right = 1, 2
    recode = recoding_table()
    for length in range(1, CHORD + 1):
        if length == BASE:
            first = left
        if length >= BASE:
            limits.append(left)
        n = length + 1
        words, parents = [], []
        end = right
        for t in range(left, right, chunk):
            stop = min(t + chunk, right)
            sl = slice(t, stop)
            w = word[t - left : stop - left]
            f = parent[t - left : stop - left]  # remove the oldest step
            sites, used = walk(w, length)
            offsets[sl] = sites[-1]
            if length >= BASE:
                flags[sl] = contact_data(sites)
            suffix[sl] = f
            dest[sl] = dest[f]
            cost[sl] = cost[f]
            land = sites[-1][:, None] + STEP[MOVES]
            dest[sl][land == 0] = 0
            active = land != 0
            if length > 1:
                active &= dest[sl] != 0

            # Generate just one representative for steps on unused axes.
            canon = (MOVES[None, :] // 2 < used[:, None]) | (MOVES[None, :] == 2 * used[:, None])
            if n > BASE:
                eligible = distance(land) <= CHORD + 2 - n
                if n == 13:
                    # One end of the 7+9 projection may be a move away.
                    eligible |= (distance(land) == 5) & (
                        adjacent(sites[7])[:, None] | (distance(land - sites[7][:, None]) == 2)
                    )
                # Some provisional windows finish on an extension even
                # though we will retain only a shorter suffix.
                if n in (13, 14, 15):
                    a, b = np.nonzero(active & canon & ~eligible)
                    if len(a):
                        V = [x[a] for x in sites] + [land[a, b]]
                        cost[t + a, b] += incremental_cost(n, V)
                active &= eligible
            i, j = np.nonzero(active & canon)
            if len(i) and n <= CHORD:
                V = [x[i] for x in sites] + [land[i, j]]
                cost[t + i, j] += incremental_cost(n, V)
                prev = dest[f[i], j]
                if n == 2:
                    prev[:] = 1
                else:
                    assert np.all((prev >= left) & (prev < right))
                words.append(extend(w[i], j, length, recode))
                parents.append(prev)
                assert end + len(i) <= size
                dest[t + i, j] = np.arange(end, end + len(i), dtype=np.int32)
                end += len(i)

            # These directions still contribute separately to the sum.
            for line in (cost, dest):
                seg = line[sl]
                for a in (1, 2):
                    ix = used == a
                    seg[ix, 2 * a :] = seg[ix, 2 * a - 1, None]
        if n > CHORD:
            break
        word, parent = np.concatenate(words), np.concatenate(parents)
        del words, parents
        left, right = right, end
    assert right == size and first == 1117894
    return first, dest, cost, offsets, limits + [right], suffix, flags


def exp_upper(x):
    # Upper bound on exp(-x) on [-1,2].
    def series(y, n):
        value = F(1)
        for k in range(n, 0, -1):
            value = 1 - y * value / k
        return value

    if x >= 0:
        return series(x, 18)
    den = series(-x, 17)
    assert den > 0
    return 1 / den


def make_weights(cost):
    # Split c into 10000*h+idx, idx in [0,9999]. Round each factor upwards.
    hi = np.array(
        [ceil(UNIT * P * exp_upper(F(h, 1000))) for h in range(-1000, 2001)], dtype=np.int64
    )
    lo = np.array(
        [ceil(UNIT * exp_upper(F(idx, LOG_UNIT))) for idx in range(10000)], dtype=np.int64
    )
    assert min(hi.min(), lo.min()) > 0 and max(hi.max(), lo.max()) <= UNIT
    assert -LOG_UNIT <= cost.min() and cost.max() <= 2 * LOG_UNIT
    divisor = UNIT * UNIT // SCALE
    assert divisor * SCALE == UNIT * UNIT
    for t in range(0, len(cost), 1 << 17):
        b = cost[t : t + (1 << 17)]
        h, idx = np.divmod(b, 10000)
        b[:] = (hi[h + 1000] * lo[idx] + divisor - 1) // divisor


# At most one pending target per remaining length.
# Share zero covers all payments due now, including a possible return.
SHARE = (674, 128, 97, 59, 28, 14)
assert sum(SHARE) == 1000 and min(SHARE) > 0


def return_steps():
    # Offsets use the signed base-64 encoding of sites. Index them
    # directly, with padding for negative displacements.
    delta = np.arange(-6 * 4096, 6 * 4096 + 1, dtype=np.int32)
    x = ((delta + 32) & 63) - 32
    y = (((delta + 32 * 65) >> 6) & 63) - 32
    z = (delta + 32 * 65) >> 12
    tables = []
    for s in MOVES:
        u = int(s) // 2
        sg = 1 - 2 * (int(s) % 2)
        a = [x, y, z]
        b = a.pop(u) * sg
        near = (b - 1) + 64 * a[0] + 4096 * a[1]
        tables.append(np.where(b > 0, near, 0))
    # A missing move is marked by -1, since zero is a valid final offset.
    ok = np.stack([x > 0, y > 0, y < 0, z > 0, z < 0], axis=1)
    # Array indices are unshifted displacements via Python negative indexing.
    move = np.full((len(delta), 3), -1, np.int8)
    follow = np.zeros((len(delta), 3), np.int16)
    i, j = np.nonzero(ok & (distance(delta)[:, None] <= 5))
    k = (np.cumsum(ok, axis=1) - 1)[i, j]
    move[delta[i], k] = j
    follow[delta[i], k] = np.stack(tables, axis=1)[i, j]
    return move, follow


def returns(dest, weight, credit, offsets, limits, suffix, flags):
    """Account for 16-pairs, 17-chords and forbidden 18-step returns."""
    move, follow = return_steps()

    def debt(s, x, k, tag):
        # x is the offset to a dropped site, k its distance. Add the
        # immediate amount (if any) outside the cap for future events.
        cap = credit[s] * SHARE[k] // 1000
        col = move[x, : min(k, 3)]
        i, b = np.nonzero(col >= 0)
        j = col[i, b]
        child = dest[s[i], j]
        if k == 2:
            # Candidate centres are one step from each of the two ends.
            radial = abs(x[i] - STEP[MOVES[j]])
            axis = (radial == 64).astype(np.int32) + 2 * (radial == 4096)
            a = tag[i] >> (axis * 4) & 15
            c = flags[s[i], MOVES[j]] >> 4
            amount = np.zeros(len(s), np.int32)
            np.add.at(amount, i, FAR_PAIR[a, c])
            # Fuse the last two distances. The axis of the remaining
            # step is also the one supplying this centre's head code.
            # An immediate reversal here would make the old offset zero.
            last = move[follow[x[i], b], 0]
            assert np.all(last >= 0)
            back = flags[child, MOVES[last]] >> 4
            chord = FAR_CHORD[a] * (flags[child, 6] == 0) + FAR_CHORD[back]
            now = (credit[child] * SHARE[0] // 1000) * lookup(CHORD_DISCOUNT, chord) // UNIT
            landing = dest[child, last]
            z = (credit[landing] * SHARE[0] // 1000) * RESIDUAL // UNIT
            later = np.minimum(credit[child] * SHARE[1] // 1000, weight[child, last] * z // SCALE)
            left = now + later
        else:
            keep = child != 0
            i, j, b = i[keep], j[keep], b[keep]
            a = tag[i]
            nxt = rotate_headers(a & 15, (a >> 4) & 15, a >> 8, j)
            left = debt(child[keep], follow[x[i], b], k - 1, nxt)
        total = np.zeros(len(s), np.int64)
        np.add.at(total, i, weight[s[i], j] * left)
        answer = np.minimum(cap, total // SCALE)
        if k == 2:
            answer += (credit[s] * SHARE[0] // 1000) * lookup(PAIR_DISCOUNT, amount) // UNIT
        return answer

    loss = np.zeros(len(dest), np.int64)
    assert 0 == credit[0] == credit.min() and credit.max() < (1 << 31)
    base, prior = None, None
    for length, (lo, hi) in enumerate(pairwise(limits), BASE):
        k = 17 - length
        issued = np.zeros((hi - lo, 5), np.int32)
        for t in range(lo, hi, 1 << 14):
            end = min(hi, t + (1 << 14))
            gap = -(offsets[t:end, None] + STEP[MOVES])
            i, j = np.nonzero((distance(gap) == k) & (dest[t:end] != 0) & (dest[t:end] < hi))
            x = gap[i, j]
            # Coordinates of this target in the child's frame.
            a = ((x + 32) & 63) - 32
            b = (((x + 32 * 65) >> 6) & 63) - 32
            c = (x + 32 * 65) >> 12
            sign = np.where((j % 2 == 0) & (j != 0), -1, 1)
            d = np.where(j == 0, a, np.where(j <= 2, b, c)) * sign
            y = d + 64 * np.where(j == 0, b, a) + 4096 * np.where(j <= 2, c, b)
            tag = head_axes(flags[t + i], a, b, c, j)
            z = debt(dest[t + i, j], y, k, tag)
            # If the destination is inherited, so are any other targets
            # dropped by this move in the shorter suffix. Multiply the sum
            # by the current row weight only after this addition.
            block = issued[t - lo : end - lo]
            if prior is not None:
                f = suffix[t:end]
                assert np.all((f >= base) & (f < lo))
                block[:] = np.where(dest[t:end] == dest[f], prior[f - base], 0)
            block[i, j] += z.astype(np.int32)
            assert (block >= 0).all() and block.max() < (1 << 30)
            loss[t:end] = (weight[t:end].astype(np.int64) * block).sum(1) // SCALE
        base, prior = lo, issued
    return loss


def lower_bound():
    first, dest, weight, offsets, limits, suffix, flags = transfer()
    print(
        "Active rows",
        len(dest) - first,
        "signed cost range",
        weight.min(),
        weight.max(),
        file=sys.stderr,
    )
    make_weights(weight)
    rows = 1 << 16
    v = np.full(len(dest), 1 << 29, dtype=np.int64)
    v[:first] = 0
    u = v.copy()
    # An adaptive scale keeps the corrected iteration near its seed.
    # All that matters for the certificate is the fresh pass below.
    divisor = SCALE
    for step in range(52):
        assert v[first:].min() > 0 and v.max() < 1 << 32
        if step == 17:
            h = 986 * v // 1000
            del u
            loss = returns(dest, weight, h, offsets, limits, suffix, flags)
            del offsets, suffix, flags
            assert loss.min() >= 0 and loss.max() < 1 << 32
            u = v.copy()
        for t in range(first, len(dest), rows):
            sl = slice(t, t + rows)
            ids = dest[sl]
            if step == 0:
                assert np.all((ids == 0) | ((ids >= first) & (ids < len(dest))))
            total = np.einsum("ij,ij->i", weight[sl], v[ids], dtype=np.int64)
            if step < 17:
                u[sl] = 1 + total // SCALE
            else:
                u[sl] = np.maximum(h[sl], 1 + (total - loss[sl] * SCALE) // divisor)
        if 17 <= step < 32:
            # Summing over fewer than 2^25 rows. Perform the larger
            # product in Python integers and clip to a safe interval.
            assert u.max() < 1 << 36
            adjust = divisor * int(u.sum()) // int(v.sum())
            divisor = max(SCALE // 2, min(2 * SCALE, adjust))
        u, v = v, u

    assert 0 == v[0] < v[first:].min() and v.max() < (1 << 32)
    assert np.all(v >= h) and loss.min() >= 0 and loss.max() < (1 << 32)
    saving = SCALE * FINE
    slack = 1 << 62
    for t in range(first, len(dest), rows):
        sl = slice(t, t + rows)
        total = (weight[sl] * v[dest[sl]]).sum(axis=1, dtype=np.int64)
        margin = SCALE * (v[sl] + loss[sl]) - total
        slack = min(slack, int(margin.min()))
        # q can be large. Clip it before scaling; a row with q >= D
        # cannot attain the final minimum below D.
        assert margin.min() > 0
        q, rem = np.divmod(margin, v[sl])
        scaled = FINE * np.minimum(q, SCALE) + (FINE * rem) // v[sl]
        saving = min(saving, int(scaled.min()))
    assert slack > 0 and 41047 < saving // FINE < SCALE
    rho = 1 - F(saving, SCALE * FINE)
    output_unit = 10**14
    low = F(ceil(output_unit * P / rho) - 1, output_unit)
    assert low > P * SCALE / (SCALE - 41047)
    assert P <= low < 1 and rho * low < P
    print(
        "Minimum slack",
        slack,
        "saving in units 2^-24",
        saving,
        "ratio bound",
        rho,
        "vector range",
        v[first:].min(),
        v.max(),
        "decay factor",
        rho * low / P,
        file=sys.stderr,
    )
    return low


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    low = lower_bound()
    high = F("0.3472964")
    # Gomes, Pereira and Sanchis, Theorem 2.1 at d=3.
    assert 0 < high < F(1, 2) and high**3 - 3 * high + 1 < 0
    print(json.dumps({"interval": [str(low), str(high)]}))
