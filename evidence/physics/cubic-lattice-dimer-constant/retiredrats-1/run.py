# SPDX-License-Identifier: Apache-2.0
# Modified by retiredrats with OpenAI Codex from FMP-engineer #430582
# (08469c956). Correlated reference classes, measured forward-pass
# projection factor, explicit ratio guards and full rational audit data.
# Modified by Francisco Perez (@FMP-engineer) with ChatGPT Dot from #417513.
# Monotone signed Perron projection on the certified spectral interval.
# Modified for chelindos-eng (Apkallu Works) on 2026-12-30 from PR #415092 by mikkolaaks0
# (itself adapted from PR #389710 by detochenko).
# Changes: exact power-of-two factor check tightening EPS to 36/2^24, interval-endpoint
# defect bounds, row-wise reference bounds in the positive lower estimate, tighter 1011/1000
# upper reference bound (matching y <= 1.01 L x), and iterative upper-root refinement.
"""Certified upper bound for the entropy per site l3 of dimers on the simple cubic lattice.

The ring Z^3 -> Z x Z_5, e1 -> (5, 0), e2 -> (7, 2), e3 -> (7, -2), has 35 sites in a cut.  With coded occupation bits the
number of ones is conserved, and 30 l3 <= log(2^20 rho(L L)), where L is 2^-10 times the transfer matrix of three columns on
the states with 17 ones.  All vectors are invariant under a dihedral group of order 10.  For a stored positive vector x the
program measures every signed defect and propagates errors after projection on a positive functional.
README.md contains the proof. Python 3 with NumPy and no input or network.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, sys, time
from fractions import Fraction
from math import comb
import numpy as np

np.seterr(all="ignore")
T0 = time.time()
f32, i16, i32 = np.float32, np.int16, np.int32
FLUX = 17


def log(*a):
    print("[%6.1f s]" % (time.time() - T0), *a, file=sys.stderr, flush=True)


def require(ok, what):
    if not ok:
        raise SystemExit("CHECK FAILED: " + what)


# ---------------------------------------------------------------- one column of the ring (README, Section 3)
def bit(word, lane):
    return (word >> (lane % 5)) & 1


def far_matchings():
    """N[c, B] = number of ways to match the lanes B with exactly the lanes c by steps +2 and -2"""
    N = np.zeros((32, 32), np.int64)
    for B in range(32):
        lanes = [j for j in range(5) if bit(B, j)]
        for choice in range(1 << len(lanes)):
            c = 0
            for i, j in enumerate(lanes):
                t = 1 << ((j + (2 if choice >> i & 1 else 3)) % 5)
                if c & t:
                    break
                c |= t
            else:
                N[c, B] += 1
    return N


FAR = far_matchings()


def column_matrix(parity):
    """M[mid' + 32 new, head + 32 mid]: coded bits, i.e. occupations of the odd columns are complemented;
    the head column has the given parity, the columns mid (5 further) and new (7 further) the other one"""
    M = np.zeros((1024, 1024), np.int64)
    ch, cm = (31, 0) if parity else (0, 31)
    for head in range(32):
        free = 31 & ~(head ^ ch)
        for mid in range(32):
            for A in range(32):                          # the free lanes A step to mid, the others to new
                if A & ~free or A & (mid ^ cm):
                    continue
                for new in range(32):
                    M[(mid ^ cm | A) ^ cm | (new ^ cm) << 5, head | mid << 5] += FAR[new, free ^ A]
    return M


MATS = [column_matrix(0), column_matrix(1)]
PC = np.array([bin(i).count("1") for i in range(1 << 15)])
W5 = [np.flatnonzero(PC[:32] == w) for w in range(6)]
# ten-bit words low + 32 high of one weight are ordered by the weight of high, then by high, then by low
W10 = [np.concatenate([[lo + 32 * hi for hi in W5[h] for lo in W5[w - h]] for h in range(6) if 0 <= w - h <= 5]) for w in range(11)]
C5 = [len(v) for v in W5]
C10 = [len(v) for v in W10]
POS10 = np.zeros(1024, np.int64)
PART = {}                                                # (|high|, |low|) -> first position of that part of the class
for w in range(11):
    POS10[W10[w]] = np.arange(C10[w])
    o = 0
    for h in range(6):
        if 0 <= w - h <= 5:
            PART[h, w - h] = o
            o += C5[h] * C5[w - h]
    require(o == C10[w] == comb(10, w) and set(PC[W10[w]]) == {w}, "weight classes")
c15 = lambda f: comb(15, f) if 0 <= f <= 15 else 0
for M in MATS:
    require(M[PC[:1024][:, None] != PC[:1024][None, :]].sum() == 0, "a column conserves the coded weight")
    require(set(np.unique(M)) <= {0, 1, 2}, "matrix entries")
# factorisation M = F S (README, Section 4): S steps from head to mid lane by lane, F sends the remaining lanes to new
HALF = [np.array([[FAR[n ^ (0 if p else 31), 31 & ~(h ^ (31 if p else 0))] for h in range(32)] for n in range(32)]) for p in (0, 1)]
for p in (0, 1):
    m = np.eye(1024, dtype=f32)
    for j in range(5):
        for x in range(1024):
            if (x >> j & 1, x >> (5 + j) & 1) == (p, 1 - p):
                m[x ^ (33 << j)] += m[x]
    m = np.einsum("nh,ahb->nab", HALF[p].astype(f32), m.reshape(32, 32, 1024)).reshape(1024, 1024)      # rows mid' + 32 new
    require((m == MATS[p]).all(), "factorisation of the column matrix")
    require(HALF[p][PC[:32][:, None] != PC[:32][None, :]].sum() == 0, "F conserves the weight")
FW = {scale: [[(HALF[p][np.ix_(v, v)] / scale).astype(f32) for v in W5] for p in (0, 1)] for scale in (8.0, 16.0)}
TERMS = 5 + max(int((h > 0).sum(1).max()) for h in HALF)
for _sc in (8.0, 16.0):
    for _p in (0, 1):
        for _blk in FW[_sc][_p]:
            require(all(float(_x) in (0.0, 0.0625, 0.125, 0.25) for _x in _blk.ravel()), "FW powers of two")      # roundings of one coordinate in one column step

# ---------------------------------------------------------------- 15-bit words a + 32 b + 1024 c, by a (weight first), then (b, c)
WORD = np.arange(1 << 15)
WA, WB, WC = WORD & 31, (WORD >> 5) & 31, WORD >> 10
RANK = np.zeros(1 << 15, np.int64)
LIST, SEG = [], []
for f in range(16):
    start, seg, o = np.zeros(32, np.int64), {}, 0
    for wa in range(6):
        if 0 <= f - wa <= 10:
            seg[wa] = (o, f - wa, C5[wa], C10[f - wa])   # first row, |(b, c)|, number of a, number of (b, c)
            for a in W5[wa]:
                start[a] = o
                o += C10[f - wa]
    s = np.flatnonzero(PC == f)
    RANK[s] = start[WA[s]] + POS10[WB[s] + 32 * WC[s]]
    l = np.full(len(s), -1)
    l[RANK[s]] = s
    require(o == len(s) == c15(f) and l.min() >= 0, "order of the 15-bit words")
    LIST.append(l)
    SEG.append(seg)
SWAP = [RANK[WC[LIST[f]] + 32 * WA[LIST[f]] + 1024 * WB[LIST[f]]] for f in range(16)]   # row (a, b, c) is taken from row (c, a, b)
# second order of the words (a, mid, head), for the factor S: the lanes in which mid and head differ are "mixed"; the words
# with k mixed lanes form 2^k parts of equal size, numbered in binary by the mixed lanes that S has already exchanged
ORDER, PLACE, MIXED = {}, {}, {}
for f in range(16):
    l = LIST[f]
    mixed = WB[l] ^ WC[l]
    k = PC[mixed]
    for p in (0, 1):
        sub, digit = np.zeros(len(l), np.int64), np.zeros(len(l), np.int64)
        for j in range(5):
            m = mixed >> j & 1
            sub += (m & (WB[l] >> j & 1 == p)) << digit
            digit += m
        ORDER[f, p] = np.lexsort((WB[l] & ~mixed, mixed, WA[l], sub, k))         # second order
        PLACE[f, p] = np.argsort(ORDER[f, p])
        MIXED[f] = [(q, int((k < q).sum()), int((k == q).sum()) >> q) for q in range(1, 6) if (k == q).any()]
        for q, o, n in MIXED[f]:                         # check: part + 2^i is the exchange of one mixed lane
            r = l[ORDER[f, p][o:o + (n << q)]].reshape(-1, n)
            for i in range(q):
                low = np.flatnonzero(np.arange(1 << q) >> i & 1 == 0)
                change = r[low] ^ r[low + (1 << i)]
                lane = change >> 10
                require(bool(((PC[lane] == 1) & (change == 33 * lane << 5)).all()), "order for the factor S")
                require(bool(((WC[r[low]] & lane > 0) == p).all()), "direction of the exchange")

# ---------------------------------------------------------------- the dihedral group: lane a -> e a + r (mod 5)
GROUP = [(e, r) for e in (1, -1) for r in range(5)]
ACT5 = np.array([[sum(bit(p, a) << ((e * a + r) % 5) for a in range(5)) for p in range(32)] for e, r in GROUP])
_w = np.arange(1024)
ACT10 = ACT5[:, _w & 31] + 32 * ACT5[:, _w >> 5]
for g in range(10):
    for M in MATS:
        require((M[np.ix_(ACT10[g], ACT10[g])] == M).all(), "the column matrix commutes with the group")
AFTER = np.array([[GROUP.index((e * d, (e * q + r) % 5)) for d, q in GROUP] for e, r in GROUP])   # AFTER[h, g]: g first
for h in range(10):
    require((ACT10[AFTER[h]] == ACT10[h][ACT10]).all(), "composition table")
TO_REP = ACT10.min(0)
BY = ACT10.argmin(0)
REPS = np.unique(TO_REP)
NR = len(REPS)
REP_NO = np.searchsorted(REPS, TO_REP)
STAB = [[g for g in range(10) if ACT10[g][x] == x] for x in REPS]
COL = [[POS10[ACT10[g][W10[w]]] for w in range(11)] for g in range(10)]    # column of g Y for the column of Y

# ---------------------------------------------------------------- storage (README, Section 5)
# columns of the cut: c0 ... c6.  X = c0 + 32 c1 is a representative; row = word (c3, c4, c6); column Y = c5 + 32 c2.
# If X has a nontrivial stabiliser, only the first row of every orbit of rows is stored.
CANON = {}                                               # (rep, f) -> rows that are stored
SLOT = np.zeros((NR, 1 << 15), i32)                      # word -> number of the stored row of its orbit
VIA = np.zeros((NR, 1 << 15), np.uint8)                  # word -> group element that leads there
FIXED = {}                                               # (rep, f) -> [(g, stored rows with g row = row)]
for i in range(NR):
    img = np.stack([RANK[ACT10[g][WORD & 1023] + 1024 * ACT5[g][WC]] for g in STAB[i]])
    k = img.argmin(0)
    VIA[i] = np.array(STAB[i])[k]
    best = img[k, WORD]
    for f in range(16):
        l = LIST[f]
        rows = np.flatnonzero(best[l] == np.arange(len(l)))
        pos = np.full(len(l), -1)
        pos[rows] = np.arange(len(rows))
        SLOT[i, l] = pos[best[l]]
        require(SLOT[i, l].min() >= 0, "every orbit of rows is stored")
        CANON[i, f] = rows.astype(i32)
        FIXED[i, f] = [(g, np.flatnonzero(img[j, l[rows]] == rows)) for j, g in enumerate(STAB[i]) if j]
BASE, NROW = [], []
for w in range(11):
    n = [len(CANON[i, FLUX - w - PC[x]]) if c15(FLUX - w - PC[x]) else 0 for i, x in enumerate(REPS)]
    BASE.append(np.concatenate([[0], np.cumsum(n)]))
    NROW.append(sum(n))
ENTRIES = sum(r * c for r, c in zip(NROW, C10))
ONE = 127 << 23


class Vector:
    """entry = ((lo[row] + step[row] * code) * 2^^T1[(rep, c6), Y]) * 2^^T2[(c3, c4), Y], where 2^^k is the binary32
    number with the bit pattern ONE + 2^15 k.  Everything is evaluated in binary32 in exactly this order."""

    def __init__(self, dtype=np.uint8, like=None):
        self.code = [np.zeros((NROW[w], C10[w]), dtype) for w in range(11)]
        self.lo = [np.ones(NROW[w], f32) for w in range(11)]
        self.step = [np.zeros(NROW[w], f32) for w in range(11)]
        self.wide = None
        if like:
            self.F1, self.F2 = like.F1, like.F2

    def tables(self, T1, T2):
        """set the factors 2^^T1 and 2^^T2 after checking that the integers are invariant"""
        for w in range(11):
            require(max(np.abs(T1[w].astype(i32)).max(), np.abs(T2[w].astype(i32)).max()) <= 8192, "range of the exponents")
            for g in range(1, 10):
                require(bool((T2[w][ACT10[g]][:, COL[g][w]] == T2[w]).all()), "T2 is invariant")
            for i in range(NR):
                for g in STAB[i][1:]:
                    require(bool((T1[w][i][ACT5[g]][:, COL[g][w]] == T1[w][i]).all()), "T1 is invariant")
        self.F1, self.F2 = [power(t) for t in T1], [power(t) for t in T2]

    def widen(self, k):
        """F1 for all pairs X instead of the representatives, for rows and columns with k ones together, as image() needs it"""
        self.wide = {}
        for w in range(11):
            if c15(k - w):
                X, s = SOURCE[k - w][3:]
                self.wide[w] = np.empty((len(X), C10[w]), f32)
                for g in range(10):
                    I = np.flatnonzero(BY[X] == g)
                    self.wide[w][I] = self.F1[w][REP_NO[X[I]], ACT5[g][s[I]]][:, COL[g][w]]


def power(k):
    """2^^k for an array of integers"""
    return (k.astype(i32) * 32768 + ONE).view(f32)


def block_factors(v, i, w, f):
    l = LIST[f][CANON[i, f]]
    return v.F1[w][i].take(WC[l], axis=0), v.F2[w].take(l & 1023, axis=0)


def decode(v, w, rows, factors, col=None):
    z = v.code[w][rows] if isinstance(rows, slice) else v.code[w].take(rows, axis=0, mode="clip")
    z = (z if col is None else z[:, col]).astype(f32)
    z *= v.step[w][rows][:, None]
    z += v.lo[w][rows][:, None]
    for t in factors:
        z *= t
    return z


WORK = [np.empty(max(map(c15, range(16))) * max(C10), f32) for _ in range(3)]
FULL = [np.empty(comb(25, 12), f32) for _ in range(2)]


def buffer(k, rows, columns):
    return WORK[k][:rows * columns].reshape(rows, columns)


def block_buffers(k, total):
    """arrays [15-bit word with total - w ones, Y of weight w] inside one fixed buffer"""
    out, o = [None] * 11, 0
    for w in range(11):
        n = c15(total - w)
        if n:
            out[w] = FULL[k][o:o + n * C10[w]].reshape(n, C10[w])
            o += n * C10[w]
    return out


def column_step(z, f, parity, scale, out):
    """rows (a, mid + 32 head) in the second order -> (a, mid' + 32 new) in the first order; z is overwritten"""
    nc = z.shape[1]
    for k, o, n in MIXED[f]:                             # S: one addition for each mixed lane that can be exchanged
        y = z[o:o + (n << k)].reshape(-1)
        for i in range(k):
            m = (n * nc) << i
            for q in range(0, len(y), 2 * m):
                np.add(y[q + m:q + 2 * m], y[q:q + m], out=y[q + m:q + 2 * m])
    z = z.take(PLACE[f, parity], axis=0, mode="clip", out=buffer(2, *z.shape))
    for o, g, na, n in SEG[f].values():                  # F
        for h in range(max(0, g - 5), min(5, g) + 1):
            q, m = PART[h, g - h], C5[h] * C5[g - h]
            np.matmul(FW[scale][parity][h], z[o:o + na * n].reshape(na, n, nc)[:, q:q + m].reshape(na, C5[h], -1),
                      out=out[o:o + na * n].reshape(na, n, nc)[:, q:q + m].reshape(na, C5[h], -1))
    return out


del MATS, m, M
SOURCE = []                                              # rows (c0, c6, c1) of image(): element, representative, image of c6
for f in range(16):
    X, s = WA[LIST[f]] + 32 * WC[LIST[f]], WB[LIST[f]]
    SOURCE.append((BY[X], REP_NO[X], 1024 * ACT5[BY[X], s], X, s))
TM, PLAN = {}, {}


def plan(i, wy, f):
    """where the rows (c0, c6, c1) are stored: parts (group element or None, rows of the array, stored rows)"""
    g0, rep, s, _, _ = SOURCE[f]
    word = ACT10[g0, REPS[i]] + s
    rows = BASE[wy][rep] + SLOT[rep, word]
    g1 = AFTER[VIA[rep, word], g0]
    return [(g, I.astype(i32), rows[I].astype(i32)) for g in range(10) for I in [np.flatnonzero(g1 == g)] if len(I)]


def tick(name, t):
    n = time.perf_counter()
    TM[name] = TM.get(name, 0) + n - t
    return n


def image(v, i, parity):
    """L v on the output block with X' = REPS[i]; the first of the three columns has the given parity.
    Returns a list over the weight w of Y' of arrays [row word (c3', c4', c6'), Y'], valid until the next call."""
    rho = REPS[i]
    k = FLUX - PC[rho]
    d = block_buffers(0, k)
    for wy in range(11):                                 # input rows (c0, c6, c1), columns c5 + 32 c2; here (c3, c4) = rho
        f = k - wy
        if not c15(f):
            continue
        t = time.perf_counter()
        if (i, wy) not in PLAN:
            PLAN[i, wy] = plan(i, wy, f)
        z, u = buffer(0, c15(f), C10[wy]), buffer(1, c15(f), C10[wy])      # rows of z in the second order
        wide, place = v.wide[wy], PLACE[f, 1 - parity]
        for g, I, rows in PLAN[i, wy]:
            z[place[I]] = decode(v, wy, rows, (wide.take(I, axis=0, mode="clip"),), COL[g][wy] if g else None)
        z *= v.F2[wy][rho]
        t = tick("gather", t)
        z = column_step(z, f, 1 - parity, 8.0, u)        # second column: rows (c0, c6' + 32 c8)
        t = tick("step", t)
        for w0, (o, wr, n0, nr) in SEG[f].items():       # -> rows (c2, c5 + 32 c0), columns c6' + 32 c8
            for w2 in range(max(0, wy - 5), min(5, wy) + 1):
                w5 = wy - w2
                n2, n5 = C5[w2], C5[w5]
                o2, _, _, n = SEG[k - wr][w2]
                src = z[o:o + n0 * nr, PART[w2, w5]:PART[w2, w5] + n2 * n5].reshape(n0, nr, n2, n5)
                dst = d[wr][o2:o2 + n2 * n].reshape(n2, n, nr)[:, PART[w0, w5]:PART[w0, w5] + n5 * n0]
                dst.reshape(n2, n0, n5, nr)[...] = src.transpose(2, 0, 3, 1)
        t = tick("turn", t)
    out = block_buffers(1, k)
    for wr in range(11):
        f = k - wr
        if not c15(f):
            continue
        t = time.perf_counter()
        z, u = buffer(0, *d[wr].shape), buffer(1, *d[wr].shape)
        d[wr].take(ORDER[f, parity], axis=0, mode="clip", out=z)
        z = column_step(z, f, parity, 8.0, u)            # first column: rows (c2, c5' + 32 c7)
        t = tick("step", t)
        z = z.take(SWAP[f][ORDER[f, parity]], axis=0, mode="clip", out=buffer(0, *z.shape))      # rows (c5', c7 + 32 c2)
        t = tick("swap", t)
        z = column_step(z, f, parity, 16.0, u)           # third column: rows (c5', c7' + 32 c9)
        t = tick("step", t)
        for w5, (o, wt, n5, nt) in SEG[f].items():       # -> rows (c6', c7', c9), columns c8 + 32 c5'
            for w6 in range(max(0, wr - 5), min(5, wr) + 1):
                w8 = wr - w6
                n6, n8, w = C5[w6], C5[w8], w5 + w8
                src = z[o:o + n5 * nt, PART[w8, w6]:PART[w8, w6] + n6 * n8].reshape(n5, nt, n8, n6)
                o2 = SEG[k - w][w6][0]
                dst = out[w][o2:o2 + n6 * nt, PART[w5, w8]:PART[w5, w8] + n5 * n8].reshape(n6, nt, n5, n8)
                dst[...] = src.transpose(3, 1, 0, 2)
        t = tick("final", t)
    return out


def blocks(i):
    for w in range(11):
        f = FLUX - w - PC[REPS[i]]
        if c15(f):
            yield w, f, slice(BASE[w][i], BASE[w][i + 1])


def stored_rows(d, i, w, f, pick=np.minimum):
    """the stored rows of a block; rows that are fixed by a group element are made exactly invariant"""
    d = d[CANON[i, f]] if len(STAB[i]) > 1 else d
    parts = [(I, d[I][:, COL[g][w]]) for g, I in FIXED[i, f] if len(I)]
    for I, m in parts:
        d[I] = pick(d[I], m)
    return d


def sweep(v, parity, pick=np.minimum):
    """L v, block by block: (rep, w, f, slice of stored rows, their values)"""
    for k in range(FLUX + 1):
        reps = [i for i in range(NR) if FLUX - PC[REPS[i]] == k]
        if reps:
            v.widen(k)
        for i in reps:
            D = image(v, i, parity)
            for w, f, rows in blocks(i):
                yield i, w, f, rows, stored_rows(D[w], i, w, f, pick)
    v.wide = None


def put(out, e, i, w, f, rows, factors, way):
    """store e approximately (way 0) or a vector <= e (way -1) or >= e (way 1); factors = those of the block"""
    y = e / factors[0]
    y /= factors[1]
    lo, hi = y.min(1), y.max(1)
    span = hi - lo
    top = 65535 if out.code[w].dtype == np.uint16 else 255
    pad = way * (span * f32(1 / (16 * top)) + np.abs(lo) * f32(2.0 ** -21))      # more than the rounding errors
    lo = lo + 2 * pad
    st = span * f32((1 + 2.0 ** -8) / top)
    y -= (lo - pad)[:, None]
    y *= (1 / np.maximum(st, f32(1e-30)))[:, None]
    y += f32(0.5 * (1 + way))
    out.code[w][rows] = np.clip(y, 0, top).astype(out.code[w].dtype)
    out.lo[w][rows], out.step[w][rows] = lo, st
    if way:
        m = decode(out, w, rows, factors)
        require(bool((m <= e).all() if way < 0 else (m >= e).all()), "direction of the rounding")
        return m


# ---------------------------------------------------------------- start vector: exp of a quadratic form in the 35 coded spins
LINEAR = [-5271, 2688, -3681, -147, -1699, -6567, 3995]
PAIRS = [[0, 446, 1932], [2734, 2773, 2828], [2260, 1942, 727], [2684, 2566, 2314], [2192, 2358, 2605], [1657, 1967, 2365], [3192, 3146, 3072],
         [0, 1145, 2669], [2849, 2886, 2962], [2810, 2478, 1278], [3059, 2923, 2665], [2373, 2541, 2810], [2470, 2807, 3225],
         [0, 601, 2091], [2877, 2916, 2943], [2478, 2140, 869], [2835, 2784, 2679], [2508, 2700, 2990],
         [0, 704, 2327], [3071, 3103, 3150], [2280, 1881, 502], [3528, 3465, 3355],
         [0, 681, 2251], [3096, 3116, 3120], [2730, 2309, 861], [0, -1171, 1274], [3514, 3554, 3562], [0, -128, 2335]]


def start_vector():
    spin = np.array([[1 - 2 * bit(p, a) for a in range(5)] for p in range(32)])
    near = [spin if t == 0 else np.roll(spin, t, 1) + np.roll(spin, -t, 1) for t in range(3)]
    G, k = {}, 0
    for a in range(7):
        for b in range(a, 7):
            G[a, b] = sum(PAIRS[k][t] * (spin @ near[t].T) for t in range(3))
            if a == b:                                   # a vector over 32 words instead of a matrix
                G[a, a] = np.diag(G[a, a]) // 2 + LINEAR[a] * spin.sum(1)
            k += 1
    v, T1, T2 = Vector(), [], []
    for w in range(11):
        c5, c2 = W10[w] & 31, W10[w] >> 5
        c0, c1, s = (REPS & 31)[:, None, None], (REPS >> 5)[:, None, None], np.arange(32)[:, None]
        t = G[5, 5][c5] + G[2, 2][c2] + G[2, 5][c2, c5] + G[5, 6][c5, s] + G[2, 6][c2, s]
        t = t + G[0, 5][c0, c5] + G[0, 2][c0, c2] + G[1, 5][c1, c5] + G[1, 2][c1, c2]
        T1.append(((t + 32) >> 6).astype(i16))
        c3, c4 = (_w & 31)[:, None], (_w >> 5)[:, None]
        T2.append(((G[2, 3][c2, c3] + G[2, 4][c2, c4] + G[3, 5][c3, c5] + G[4, 5][c4, c5] + 32) >> 6).astype(i16))
    for i in range(NR):
        c0, c1 = REPS[i] & 31, REPS[i] >> 5
        for w, f, rows in blocks(i):
            l = LIST[f][CANON[i, f]]
            c3, c4, c6 = l & 31, (l >> 5) & 31, l >> 10
            t = G[0, 0][c0] + G[1, 1][c1] + G[0, 1][c0, c1] + G[3, 3][c3] + G[4, 4][c4] + G[6, 6][c6] + G[3, 4][c3, c4]
            t = t + G[0, 3][c0, c3] + G[0, 4][c0, c4] + G[0, 6][c0, c6] + G[1, 3][c1, c3] + G[1, 4][c1, c4] + G[1, 6][c1, c6]
            v.lo[w][rows] = np.exp2((t + G[3, 6][c3, c6] + G[4, 6][c4, c6]) / 16384.0)
    v.tables(T1, T2)
    return v, T1, T2


def fit_T1(d, i, w, f, T2):
    """exponents T1[i] for the block d if T2 is given, and the residual logarithms on some of the rows"""
    l = LIST[f][CANON[i, f]]
    if len(l) > 1500:                                    # a fifth of the rows is enough, but keep the rare cases
        rare = (np.bincount(WC[l])[WC[l]] < 90) | (np.bincount(l & 1023)[l & 1023] < 6)
        pick = np.flatnonzero(rare | ((WA[l] + 2 * WB[l] + 4 * WC[l]) % 5 == 0))
        l, d = l[pick], d[pick]
    r = np.log(np.maximum(d, f32(1e-12)))
    r *= f32(256 / np.log(2))
    r -= T2[l & 1023]
    r -= r.mean(1, keepdims=True)
    num, den = np.zeros((32, C10[w]), np.int64), np.zeros((32, 1), np.int64)
    for s in np.unique(WC[l]):
        I = np.flatnonzero(WC[l] == s)
        num[s], den[s] = np.rint(16 * r[I].sum(0, dtype=np.float64)), 16 * len(I)
    num = sum(num[ACT5[g]][:, COL[g][w]] for g in STAB[i])                       # exactly invariant
    den = sum(den[ACT5[g]] for g in STAB[i])
    require(bool((den[np.unique(WC[LIST[f]])] > 0).all()), "every value of c6 has rows")
    t = np.rint(num / np.maximum(den, 1)).astype(i16)
    r -= t[WC[l]]
    return t, r, l


def iterate(v, out, parity, s, T2, fit):
    """out <- L v + s out (approximately); with fit, new tables for out, and a better T2 for the next time"""
    ray = [0.0, 0.0]
    if fit:
        T1 = [np.zeros((NR, 32, C10[w]), i16) for w in range(11)]
        F2 = [power(t) for t in T2]
        num = [np.zeros((1024, C10[w])) for w in range(11)]
        den = [np.zeros((1024, 1), np.int64) for w in range(11)]
    for i, w, f, rows, d in sweep(v, parity):
        c = time.perf_counter()
        t = block_factors(out, i, w, f) if s or not fit else None
        if s:
            old = decode(out, w, rows, t)
            if i % 5 == 0:
                ray[0] += float((d * old).sum(dtype=np.float64))
                ray[1] += float((old * old).sum(dtype=np.float64))
            old *= f32(s)
            d += old
        c = tick("store", c)
        if fit:
            T1[w][i], r, l = fit_T1(d, i, w, f, T2[w])
            for q in np.unique(WC[l]):
                I = np.flatnonzero(WC[l] == q)
                num[w][l[I] & 1023] += r[I]
                den[w][l[I] & 1023] += 1
            l = LIST[f][CANON[i, f]]
            t = power(T1[w][i])[WC[l]], F2[w][l & 1023]
            c = tick("fit", c)
        put(out, d, i, w, f, rows, t, 0)
        tick("store", c)
    if fit:
        out.tables(T1, T2)
        T2 = []
        for w in range(11):
            m = np.rint(16 * num[w]).astype(np.int64)
            m = sum(m[ACT10[g]][:, COL[g][w]] for g in range(10))
            n = sum(den[w][ACT10[g]] for g in range(10))
            T2.append(np.rint(np.log2(out.F2[w]) * 256 + m / np.maximum(16 * n, 1)).astype(i16))
    return ray[0] / ray[1] if s else 0.0, T2



# Separate measurements of x and e allow the smallest numerator and the
# largest denominator to come from different coordinates. Preserve the
# two leading bits of x, so the pairing survives the in-place overwrite.
GUARD = Fraction(1,1 << 18)
TINY_RATIO = Fraction(1,1 << 55)
Y_FACTOR = Fraction(1011,1000)


def reference_quarters(v):
    bits = []
    for w in range(11):
        a=v.code[w]
        require(a.dtype==np.uint8, "even code range")
        dest=np.empty((2,len(a),(a.shape[1]+7)//8), dtype=np.uint8)
        for i in range(0,len(a),4096):
            sl=slice(i,i+4096)
            for k in range(2):
                dest[k,sl]=np.packbits(a[sl] & (64 << k),axis=1)
        bits.append(dest)
    return bits


def quarter_minimum(defect, low, high, bits):
    # Only called when the old positive test succeeded. The numerator
    # and denominator arithmetic then has no cancellation.
    positive=100.0
    count=0
    for w in range(11):
        code=defect.code[w]
        require(code.dtype==np.uint8, "defect code range")
        for i in range(0,len(code),4096):
            sl=slice(i,i+4096)
            tag=np.unpackbits(bits[w][0,sl],axis=1,count=code.shape[1])
            tag+=2*np.unpackbits(bits[w][1,sl],axis=1,count=code.shape[1])
            x0=low[w][sl].astype(np.float64)
            x1=high[w][sl].astype(np.float64)
            a=defect.lo[w][sl].astype(np.float64)
            b=defect.step[w][sl].astype(np.float64)
            require(bool((a>0).all() and (b>=0).all()),"positive defect row")
            for j in range(4):
                select=(tag==j)
                used=select.any(axis=1)
                if not used.any():
                    continue
                cap=64*j+63
                denominator=((255-cap)*x0+cap*x1)/255
                top=np.where(select,code[sl],np.uint8(255)).min(axis=1)
                value=(a+b*top)/denominator
                positive=min(positive,float(value[used].min()))
                count+=int(used.sum())
    require(count>0, "empty reference classes")
    return max(Fraction(0),Fraction(positive)*(1-GUARD)-TINY_RATIO),count

def reference_bounds(v, w, top):
    """Row-wise lower and upper bounds for decoded reference entries (before lookup factors)."""
    l = v.lo[w]
    step = v.step[w]
    require(bool((l > 2.0**-30).all() and (step >= 0).all()), "positive reference rows")
    high = l.astype(np.float64) + top * step.astype(np.float64)
    t1, t2 = v.F1[w], v.F2[w]
    require(float(l.min()) * float(t1.min()) * float(t2.min()) > 2.0**-62, "reference lower range")
    require(float(high.max()) * float(t1.max()) * float(t2.max()) < 2.0**55, "reference upper range")
    return l.copy(), high


def measure(v, low, high):
    """Row-wise enclosure of |e| / r and min(e / r) with rigorous rounding padding."""
    bound, positive = 0.0, 100.0
    for w in range(11):
        l = v.lo[w].astype(np.float64)
        step = v.step[w].astype(np.float64)
        require(bool((step >= 0).all() and np.isfinite(l).all()), "finite defect")
        # For c in {0, ..., 255} and step >= 0, |l + c*step| <= max(|l|, |l + 255*step|).
        end_hi = l + 255.0 * step
        b = np.maximum(np.abs(l), np.abs(end_hi)) / low[w]
        require(bool((b < 16).all()), "defect range")
        bound = max(bound, float(b.max()))
        positive = min(positive, float((l / high[w]).min()))
    return (Fraction(bound) * (1 + GUARD) + TINY_RATIO,
            max(Fraction(0), Fraction(positive) * (1 - GUARD) - TINY_RATIO))


def projected(steps, t, eps):
    """Positive polynomials G_n(t), C_n(t), with exact coefficients."""
    g, g0 = Fraction(1), Fraction(0)
    c, c0 = Fraction(0), Fraction(0)
    b0 = Fraction(0)
    for i, (a, s) in enumerate(steps):
        h = t if not i % 2 else Fraction(1)
        b = a if not i % 2 else t * Y_FACTOR * a
        g, g0 = h * g + s * g0, g
        c, c0 = h * c + s * c0 + eps * (h * b + s * b0) + Fraction(1, 2**34), c
        b0 = b
    return g, c


def exponential_cap(endpoint):
    term, total = Fraction(1), Fraction(0)
    for k in range(1, 80):
        total += term
        term *= 30 * endpoint / k
    return total / (1 << 20)


def old_proves(steps, t, m, D, eps, up):
    """For rho >= t the projected upper bound is strictly below the measured lower bound."""
    require(0 < D < 1 and 0 < t < 1 and 0 < up <= 1 and m >= 0, "positive comparison")
    high, err = projected(steps, up, eps)
    scale = high if D >= t else projected(steps, t, eps)[0]
    return (m * t if len(steps) % 2 else m) > scale * (D - t) + err


def proves(steps, t, m, D, eps, up):
    if t > up:
        return True
    g, c = projected(steps, t, eps)
    _, c_up = projected(steps, up, eps)
    degree = len(steps)
    factor = 1 - degree * max(Fraction(0), D-t)/t
    if factor > 0 and g*factor > degree*c_up/t:
        return (m*t if degree%2 else m) > g*(D-t)+c
    return old_proves(steps,t,m,D,eps,up)

def endpoint(steps, lower, D, eps, up):
    # First tighten the coarse upper bound on the Perron root, then binary-search the 1e-8 grid.
    for q in (Fraction(3, 4), Fraction(73, 100), Fraction(727, 1000), Fraction(726, 1000), Fraction(7259, 10000)):
        if q < up and proves(steps, q, lower, D, eps, up):
            up = q
    for _ in range(40):
        q = up - Fraction(1, 200000)
        if q > 0 and proves(steps, q, lower, D, eps, up):
            up = q
        else:
            break
    a, b = 45100000, 45142000
    while b - a > 1:
        mid = (a + b) // 2
        t = exponential_cap(Fraction(mid, 10**8))
        if proves(steps, t, lower, D, eps, up):
            b = mid
        else:
            a = mid
    return b, up

SEARCH = "0.45142"
ITER = [0, 0, 0, .192, .202, 0, 0, 0]                    # steps v(n+1) = L v(n) + s v(n-1); their number is even
FIT = (0, 1, 2, 3)                                       # steps in which the column tables are fitted again
SMOOTH = [0, 0, 0, 0, 0, 0, .178, .216, 0, 0, 0, .092, .303, 0, 0, 0, .12, .12]      # the coefficients of the certificate

if __name__ == "__main__":
    log("states of weight %d: %d; stored entries %d in %d blocks; at most %d additions per coordinate and column"
        % (FLUX, comb(35, FLUX), ENTRIES, NR, TERMS))
    v, _, T2 = start_vector()
    u, T2 = Vector(like=v), [T2, T2]                     # column tables for the two types of vectors
    log("start vector")
    for n, s in enumerate(ITER):
        r, T2[n % 2] = iterate(v, u, n % 2, s, T2[n % 2], n in FIT)
        v, u = u, v
        log("iteration", n + 1, "" if not s else "estimate %.7f" % ((np.log(r * r / (r + s)) + 20 * np.log(2)) / 30))
    require(len(ITER) % 2 == 0, "type of the test vector")
    u.code = u.lo = u.step = None                        # only the tables for the other type are still needed

    # ------------------------------------------------------------ constants of the certificate (README, Section 6)
    require(TERMS == 11 and all(h.min() >= 0 and h.max() <= 2 and (h.sum(1) >= 1).all() for h in HALF),
            "row size, positive row sums and dyadic weights")
    require(f32(1) + f32(2**-24) == f32(1) and f32(2**-126) / f32(2) > 0, "binary32 rounding")
    H = len(SMOOTH)                                      # at most this many applications of L to the defect
    ETA = Fraction(1, 8)                                 # inherited search parameter only
    EPS = Fraction(36, 2 ** 24)               # relative error of image() and of one addition
    require((1 + Fraction(1, 2 ** 24)) ** (4 * TERMS) - 1 <= Fraction(4 * TERMS + 1, 2 ** 24), "accumulated rounding")
    KAPPA = EPS * ETA * H
    power30, term = Fraction(0), Fraction(1)
    for n in range(1, 80):                               # partial sum of exp(30 SEARCH)
        power30 += term
        term *= 30 * Fraction(SEARCH) / n
    Q = power30 / 2 ** 20                                # controls the choice of initial defect
    u24 = Fraction(1, 2 ** 24)
    RX = np.nextafter(f32(float((Q - KAPPA) / (1 + 3 * u24))), f32(0))
    ED = np.nextafter(f32(float((1 + 4 * u24) / (1 - EPS))), f32(2))
    require(Fraction(float(RX)) * (1 + 3 * u24) <= Q - KAPPA, "constant RX")
    require(Fraction(float(ED)) * (1 - 3 * u24) * (1 - EPS) >= 1, "constant ED")
    log("Q = %.8f, KAPPA = %.2e" % (float(Q), float(KAPPA)))

    D0 = Fraction(float(RX)) * (1 + 3 * u24)
    LOW, HIGH = [[], []], [[], []]                       # row-wise bounds on x / t and y / t
    for w in range(11):
        lo_w, hi_w = reference_bounds(v, w, 255.0)
        LOW[0].append(lo_w)
        HIGH[0].append(hi_w)
    # y >= L x
    quartiles=reference_quarters(v)
    log("compressed reference bytes",sum(t.nbytes for t in quartiles))
    y_ratio=0.0
    y = Vector(np.uint16, like=u)
    for i, w, f, rows, d in sweep(v, 0, np.maximum):
        m = put(y, d * ED, i, w, f, rows, block_factors(y, i, w, f), 1)
        require(bool((m <= f32(1.01) * d).all()), "y <= 1.01 L x")
        require(bool((d>f32(2.0**-78)).all() and (m>0).all()), "positive forward pass")
        y_ratio=max(y_ratio,float((m/d).max()))
    Y_FACTOR=Fraction(y_ratio)*(1+2*u24)*(1+EPS+Fraction(1,2**36))
    require(1<=Y_FACTOR<Fraction(1011,1000), "strict reference projection gain")
    log("measured forward quotient",y_ratio,"projection",float(Y_FACTOR))
    for w in range(11):
        lo_w, hi_w = reference_bounds(y, w, 65535.0)
        LOW[1].append(lo_w)
        HIGH[1].append(hi_w)
    log("y = L x, rounded up")
    # first defect e <= (Q - KAPPA) x - L y, stored in place of x
    size, a, b, top, least = 0.0, 0.0, 0.0, 0.0, 9.0
    for i, w, f, rows, d in sweep(y, 1, np.maximum):
        t = block_factors(v, i, w, f)
        x = decode(v, w, rows, t)
        require(bool((d >= f32(0.69) * x).all()), "L L x >= 2/3 x")
        q = d / x
        top, least = max(top, float(q.max())), min(least, float(q.min()))
        a += float((x * d).sum(dtype=np.float64))
        b += float((x * x).sum(dtype=np.float64))
        m = np.abs(put(v, RX * x - ED * d, i, w, f, rows, t, -1))
        size = max(size, float((m / x).max()))
    log("defect; estimate %.7f, bound without smoothing %.7f; L L x / x in [%.5f, %.5f], |e| <= %.4f x"
        % (tuple((np.log(q) + 20 * np.log(2)) / 30 for q in (a / b, top)) + (least, top, size)))
    # Kx <= L_b y <= up * x.
    up = Fraction(top) * Fraction(10001, 10000)
    require(0 < up <= 1, "coarse spectral bound")
    y = None
    steps = []
    best, winning = 45142000, None

    e, old = v, Vector(like=u)
    for n, s in enumerate(SMOOTH[:16]):                       # e(n+1) <= L e(n) + s e(n-1)
        mag, _ = measure(e, LOW[n % 2], HIGH[n % 2])
        steps.append((mag, Fraction(float(f32(s)))))
        require(0 <= s <= 1 and (n > 0 or s == 0), "coefficients of the smoothing")
        worst = 9.0
        for i, w, f, rows, d in sweep(e, n % 2):
            t = block_factors(old, i, w, f)
            if s:
                o = decode(old, w, rows, t)
                o *= f32(s)
                d += o
            worst = min(worst, float(d.min()))
            put(old, d, i, w, f, rows, t, -1)
        e, old = old, e
        if worst >= 0:
            parity = (n + 1) % 2
            _, m = measure(e, LOW[parity], HIGH[parity])
            if not parity and m>0:
                refined,num_groups=quarter_minimum(e,LOW[0],HIGH[0],quartiles)
                log("correlated minimum",n+1,str(m),str(refined),num_groups)
                m=max(m,refined)
            b, top_here = endpoint(steps, m, D0, EPS, up)
            if b < best:
                best, winning = b, (steps.copy(), m, top_here)
            log("projection", n + 1, "target grid", b, "positive part", float(m),
                "C", float(projected(steps, top_here, EPS)[1]))
        log("step", n + 1, "min", worst, "amplitude", float(mag))

    require(winning is not None, "no improvement")
    steps, m, top_here = winning
    lo,hi=45100000000000,45142000000000
    while hi-lo>1:
        mid=(lo+hi)//2
        if proves(steps,exponential_cap(Fraction(mid,10**14)),m,D0,EPS,top_here):
            hi=mid
        else:
            lo=mid
    reported=hi+1
    UPPER="0.%014d" % reported
    bound=exponential_cap(Fraction(UPPER))
    require(Fraction(UPPER)<Fraction("0.451418303177"),"strict projection improvement")
    require(proves(steps,bound,m,D0,EPS,top_here),"final signed comparison")
    audit=dict(m=str(m),D=str(D0),eps=str(EPS),up=str(up),refined=str(top_here),
               measured=str(Fraction(y_ratio)),factor=str(Y_FACTOR),
               steps=[[str(a),str(b)]for a,b in steps],answer=UPPER)
    log("rational witness",json.dumps(audit,separators=(",",":")))
    log("certified",UPPER,"terms",len(steps),"D",float(D0),"up",float(top_here),
        "Q",float(bound),"m",float(m))
    print(json.dumps({"interval": ["0.44", UPPER]}))
