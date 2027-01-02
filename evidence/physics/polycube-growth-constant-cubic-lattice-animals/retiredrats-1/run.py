# SPDX-License-Identifier: Apache-2.0
# Modified by retiredrats with OpenAI Codex from chelindos-eng #416709.
# Extra 30 and 9 in any nonempty set of eligible bridge sheets,
# two root-weighted finite differences, checked sheet row sums.
# Modified 2026-12-30 for chelindos-eng. Based on mikkolaaks0 PR #414824.
# New: exact 2-channel vertical bridge (0->38, 1->39) 3x3 matrix generating
# function for two-symbol marks (with optional site 8 attached to 39), giving
# R = 7.55440 (up +0.00018 from 7.55422) at zero extra state-space memory.
# Modified 2026-12-30 for mikkolaaks0 with OpenAI Codex. Based on #405113.
# New: two-symbol decisions, exact extra-cell sums and a second rounded multiplier.
# Modified by PythonProgrammer77 with OpenAI Codex, 2026-12-29.
# Based on remuonageru, PR 401350. Changes include two policy evaluations,
# optional deletions for literal moves and retaining earlier high scores.
# Adapted by remuonageru with OpenAI Codex from PRs 380836 and 373017.
# Changes include the packed layout, move audit, stacked lifts and both chain caps.
"""Certified lower bound for the growth constant of fixed polycubes. Method, proof and credits: README.md.

Candidate selection and vector approximation only propose data.
Run-word operations, literal, audit, ladders and prove check them exactly."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import base64, json, resource, sys, time, zlib
from fractions import Fraction
import numpy as np

A, B, RUNS = 31, 38, 6            # steps 1, A, B on the integers; at most RUNS runs in a stored state
G = B - A
SH = 9                           # a stored key is (mask << SH) | word number
U32, U64 = np.uint32, np.uint64
MT = np.uint64                    # the type of a mask
T0 = time.monotonic()


def log(*a):
    print("%7.1f %7.1f %8d" % (time.monotonic() - T0, time.process_time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- run words
# A mask is a set of positions 0..B-1. Its runs are its maximal intervals, from low to high. A word gives
# each run the number of its block, blocks numbered by first appearance.
WORDS = [()]
_i = 0
while _i < len(WORDS):
    if len(WORDS[_i]) < RUNS + 1:
        WORDS += [WORDS[_i] + (c,) for c in range(1, max(WORDS[_i], default=0) + 2)]
    _i += 1
NUM = {w: i for i, w in enumerate(WORDS)}
LEN = np.array([len(w) for w in WORDS], np.uint8)
FIRST = [int(np.searchsorted(LEN, r)) for r in range(RUNS + 3)]   # words with r runs are FIRST[r]:FIRST[r+1]
STORED = FIRST[RUNS + 1]


def canon(w):
    s = {}
    return NUM[tuple(s.setdefault(c, len(s) + 1) for c in w)]


def tables():
    occ = np.zeros((2, 2, 2, RUNS + 1, STORED), np.uint16)
    vac = np.zeros((2, STORED), np.uint16)
    erase = np.zeros((RUNS + 1, len(WORDS)), np.uint16)
    for i, w in enumerate(WORDS):
        for j, c in enumerate(w):
            if w.count(c) > 1:
                erase[j, i] = canon(w[:j] + w[j + 1:])
        if not 0 < i < STORED:
            continue
        vac[0, i], vac[1, i] = i, erase[0, i]
        for first in (0, 1):
            for drop in range(first + 1):
                for last in (0, 1):
                    for mid in range(len(w) + 1):
                        j = {w[0]} if first else set()
                        if last:
                            j.add(w[-1])
                        if mid:
                            j.add(w[mid - 1])
                        n = tuple(0 if c in j else c for c in w[drop:]) + (() if last else (0,))
                        occ[first, drop, last, mid, i] = canon(n)
    return occ, vac, erase


OCC, VAC, ERASE = tables()


def starts(m):
    return m & ~(m << MT(1))


# ---------------------------------------------------------------- heuristic part: which states to keep
def unpack_model(t):
    """Tables for a pairwise score: word, (runs, contacts), byte pairs of the mask, runs, pairs of runs."""
    t = t.astype(np.float64)
    cut = np.cumsum([0, 2048, 256, B, B * B, B * B, 32 * (B - 4), 16 * (A - 1), 16 * (G - 1)])
    word, rc, pos, same, diff, w5, q6, qa = (t[cut[i]:cut[i + 1]] for i in range(8))
    same, diff = same.reshape(B, B), diff.reshape(B, B)
    w5, q6, qa = w5.reshape(-1, 32), q6.reshape(-1, 16), qa.reshape(-1, 16)
    nb = (B + 7) // 8
    bit = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.float64)
    x = np.arange(65536, dtype=np.int64)
    p = np.zeros(8 * nb)
    p[:B] = pos
    d = np.zeros((8 * nb, 8 * nb))
    d[:B, :B] = diff
    pairs = []
    for a in range(nb):
        for b in range(a + 1, nb):
            full = ((x & 255) << (8 * a)) | ((x >> 8) << (8 * b))
            tab = (bit @ d[8 * a:8 * a + 8, 8 * b:8 * b + 8] @ bit.T).T.ravel()   # index lo + 256 hi

            def mine(ps):
                s = sorted({q >> 3 for q in ps})
                if len(s) == 1:
                    s = [s[0], s[0] + 1] if s[0] < nb - 1 else [nb - 2, nb - 1]
                return s == [a, b]
            for i in range(B - 4):
                if mine(range(i, i + 5)):
                    tab += w5[i][(full >> i) & 31]
            for i in range(A - 1):
                if mine((i, i + 1, i + G, i + G + 1)):
                    tab += q6[i][((full >> i) & 3) + 4 * ((full >> (i + G)) & 3)]
            for c, v in ((a, x & 255), (b, x >> 8)):
                if (a, b) == ((c, c + 1) if c < nb - 1 else (nb - 2, nb - 1)):
                    tab += bit[v] @ p[8 * c:8 * c + 8]
                    e = d[8 * c:8 * c + 8, 8 * c:8 * c + 8]
                    tab += np.einsum("ij,jk,ik->i", bit[v], e, bit[v])
            pairs.append((8 * a, 8 * b, tab.astype(np.float32)))
    y = np.arange(1 << (2 * G))                          # positions 0..G-1 and A..B-1
    ends = sum(qa[i][((y >> i) & 3) + 4 * ((y >> (G + i)) & 3)] for i in range(G - 1)).astype(np.float32)
    run = np.zeros(NR, np.float32)
    ind = np.zeros((NR, B))
    for s in range(B):
        for l in range(1, min(32, B + 1 - s)):
            ind[s * 32 + l, s:s + l] = 1
    e = same - diff
    for k in range(NR):
        run[k] = ind[k] @ np.triu(e, 1) @ ind[k]
    cross = (ind @ e @ ind.T).astype(np.float32)
    return word.astype(np.float32), rc.astype(np.float32).ravel(), (pairs, ends), run, cross


NR = 32 * B
CAPS = (0, 12, 13, 12, 12, 9, 8)          # most contacts of a stored mask with 1, 2, ... runs
BIG = np.float32(1 << 20)


def all_masks():
    """The masks with few runs and contacts, in increasing order, in chunks."""
    cap = np.array(CAPS + (0,), np.uint8)

    def grow(m, steps):
        for _ in range(steps):
            z = ((m[:, None] << MT(1)) | np.array([0, 1], MT)).ravel()
            r = np.bitwise_count(starts(z))
            m = z[(r <= RUNS) & (np.bitwise_count(z) <= cap[np.minimum(r, RUNS + 1)])]
        return m
    head = grow(np.zeros(1, MT), B - 24)
    for lo in range(0, len(head), 4):
        m = grow(head[lo:lo + 4], 24)
        for k in range(0, len(m), 1 << 15):
            z = m[k:k + (1 << 15)]
            yield z[z != 0]


def base_score(model, m, rid, nr):
    word, rc, pairs, run, cross = model
    s = rc[(nr.astype(np.intp) << 5) + np.bitwise_count(m)]
    pairs, ends = pairs
    s = s + ends[(m & MT((1 << G) - 1)) | ((m >> MT(A)) << MT(G))]
    for a, b, tab in pairs:
        s = s + tab[((m >> MT(a)) & MT(255)) | (((m >> MT(b)) & MT(255)) << MT(8))]
    for c in rid:
        s += run[c]
    return s


def run_ids(m, r):
    out, rest = [], m.copy()
    for _ in range(r):
        u = rest & (~rest + MT(1))
        s = rest + u
        e = s & ~rest & (~(s & ~rest) + MT(1))       # first vacancy above the run
        out.append((np.bitwise_count(u - MT(1)).astype(np.intp) << 5) + np.bitwise_count(e - u))
        rest &= ~(e - u)
    return out


def encode_log(log_value):
    return np.clip(np.rint(log_value * np.float32(1024) + np.float32(32768)), 1, 65535).astype(U64)


def choose(keep, value, bias):
    """All (mask, word) with positive score, in increasing order of key, and a first guess of their values."""
    group = {}
    for r in range(1, RUNS + 1):
        ws = WORDS[FIRST[r]:FIRST[r + 1]]
        ij = [(i, j) for j in range(r) for i in range(j)]
        S = np.array([[w[i] == w[j] for w in ws] for i, j in ij], np.float32).reshape(len(ij), len(ws))
        group[r] = (ij, S, keep[0][FIRST[r]:FIRST[r + 1]], value[0][FIRST[r]:FIRST[r + 1]])
    # one allocation each, filled in place (memory that is never written costs nothing)
    table = np.empty(CAPACITY, U64)
    table[0] = 0
    n = 1
    seen = 0
    for m0 in all_masks():
        seen += len(m0)
        n0 = np.bitwise_count(starts(m0))
        ks, vs = [], []
        for r in range(1, RUNS + 1):
            m = m0[n0 == r]
            if not len(m):
                continue
            ij, S, kw, vw = group[r]
            rid = run_ids(m, r)
            nr = np.full(len(m), r)
            b = base_score(keep, m, rid, nr) + np.float32(bias)
            D = np.empty((len(m), len(ij)), np.float32)
            V = np.empty_like(D)
            for k, (i, j) in enumerate(ij):
                at = rid[i] * NR + rid[j]
                D[:, k] = keep[4].take(at)
                V[:, k] = value[4].take(at)
                # a pair of contacts at distance A forces equal blocks
                si, li, sj, lj = rid[i] >> 5, rid[i] & 31, rid[j] >> 5, rid[j] & 31
                f = (si + A < sj + lj) & (sj < si + A + li)
                D[f, k] += BIG
                b[f] -= BIG
            # skip masks for which no word can score
            best = b + kw.max() + np.maximum(D, 0).sum(axis=1)
            t = np.flatnonzero(best > 0)
            if not len(t):
                continue
            score = D[t] @ S if len(ij) else np.zeros((len(t), 1), np.float32)
            score += kw
            row, w = np.nonzero(score > -b[t][:, None])
            t = t[row]
            ks.append((m[t].astype(U64) << U64(SH)) | (w + FIRST[r]).astype(U64))
            bv = base_score(value, m, rid, nr)
            vs.append(bv[t] + vw[w] + (np.einsum("ij,ij->i", V[t], S.T[w]) if len(ij) else np.float32(0)))
        if not ks:
            continue
        k = np.concatenate(ks)
        o = np.argsort(k)
        q = encode_log(np.concatenate(vs)[o] / np.float32(UNIT))
        table[n:n + len(k)] = (k[o] << U64(16)) | q
        n += len(k)
    log("candidate masks", seen)
    table = table[:n]
    seed = U64((1 << (B - 1 + SH)) | 1)
    if table[np.searchsorted(table, seed << U64(16))] >> U64(16) != seed:
        raise ValueError("the starting state is not stored")
    return table


# ---------------------------------------------------------------- heuristic part: where each move goes
# Routing uses a 47-bit state key and a 16-bit logarithmic estimate.
# The latter only ranks possible targets and gives the sweeps a starting point.
DECODE = np.exp((np.arange(65536, dtype=np.float32) - 32768) / np.float32(1024))
DECODE[0] = 0


def begin_pilot(table):
    """Temporarily compress the sorted keys to 32 bits and expose a float32 field."""
    cuts = np.searchsorted(table, np.arange(32769, dtype=U64) << U64(48))
    low = table.view(U32)[0::2]
    score = table.view(np.float32)[1::2]
    for i in range(0, len(table), 1 << 16):
        t = slice(i, i + (1 << 16))
        value = DECODE[table[t] & U64(65535)]
        low[t] = table[t] >> U64(16)
        score[t] = value
    return cuts, score


def finish_pilot(table, cuts, score):
    """Restore the high key bits from the counts and install the improved scores."""
    low = table.view(U32)[0::2]
    for i in range(0, len(table), 1 << 16):
        t = slice(i, min(len(table), i + (1 << 16)))
        upper = np.searchsorted(cuts, np.arange(i, t.stop), side="right") - 1
        q = encode_log(np.log(np.maximum(score[t], np.float32(1e-16))))
        q[score[t] <= 0] = 0
        table[t] = (upper.astype(U64) << U64(48)) | (low[t].astype(U64) << U64(16)) | q
    table[0] = 0


def recycle(table):
    """After auditing all moves and marks, reuse key storage as the two trial vectors."""
    n = len(table)
    v = table.view(np.float32)
    for i in range(0, n, 1 << 16):
        t = slice(i, min(i + (1 << 16), n))
        v[t] = DECODE[table[t] & U64(65535)]
    return v[:n], v[n:]


def literal(keys):
    """The two exact moves in the run-word encoding. Zero means rejection."""
    m = (keys >> U64(SH)).astype(MT)
    w = (keys & U64((1 << SH) - 1)).astype(np.intp)
    first = (m & MT(1)).astype(np.intp)
    drop = ((m & MT(3)) == 1).astype(np.intp)
    last = (m >> MT(B - 1)).astype(np.intp)
    mid = np.bitwise_count(starts(m) & MT((2 << (B - A)) - 1)) * ((m >> MT(B - A)) & MT(1)).astype(np.uint8)
    wv = VAC[drop, w]
    return (m >> MT(1), wv), ((m >> MT(1)) | MT(1 << (B - 1)), OCC[first, drop, last, mid, w])


def pack(m, w):
    return (m.astype(U64) << U64(SH)) | w.astype(U64)


def find(table, k):
    at = np.searchsorted(table, k << U64(16))
    np.minimum(at, len(table) - 1, out=at)
    at[(table[at] >> U64(16)) != k] = 0
    return at


def route(table, m, w, depth):
    """For states that are not stored: a stored simplification of large value. Level d + 1 forgets one more contact
    than level d and is tried where nothing was found so far."""
    n = len(m)
    best = np.zeros(n, U64)
    who, least = np.arange(n), np.zeros(n, np.int8)     # least: removals are made in one order only
    for d in range(depth):
        nm, nw, nh, nl = [], [], [], []
        rest = m
        for j in range(RUNS + 1):
            u = rest & (~rest + MT(1))
            s = rest + u
            e = s & ~rest                               # the vacancy above the run that starts at u
            single = (e >> MT(1)) == u
            er = ERASE[j, w]
            for part in (0, 1):
                ok = (u != 0) & (least <= 2 * j + part)
                if part == 0:
                    t = np.flatnonzero(ok & (~single | (er != 0)))
                    y, z = m[t] ^ u[t], np.where(single[t], er[t], w[t])
                else:
                    t = np.flatnonzero(ok & ~single)
                    y, z = m[t] ^ (e[t] >> MT(1)), w[t]
                if not len(t):
                    continue
                if (z >= STORED).any():
                    f = np.zeros(len(t), np.intp)
                    g = np.flatnonzero(z < STORED)
                    f[g] = find(table, pack(y[g], z[g]))
                else:
                    f = find(table, pack(y, z))
                h = who[t]
                # A larger log score wins. On ties prefer a smaller index.
                score = (table[f] & U64(65535)) << U64(27)
                proposal = score | ((U64((1 << 27)-1) - f.astype(U64)) * (f != 0))
                if d:
                    np.maximum.at(best, h, proposal)
                else:
                    best[h] = np.maximum(best[h], proposal)
                if d + 1 < depth:
                    q = np.flatnonzero(f == 0)
                    nm.append(y[q])
                    nw.append(z[q])
                    nh.append(h[q])
                    nl.append(np.full(len(q), 2 * j + part, np.int8))
            rest = rest & ~(e - u)
        if not nh:
            break
        m, w, who, least = map(np.concatenate, (nm, nw, nh, nl))
        q = best[who] == 0
        m, w, who, least = m[q], w[q], who[q], least[q]
        if not len(who):
            break
    result = ((~best) & U64((1 << 27) - 1)).astype(np.intp)
    result[best == 0] = 0
    return result


def propose_moves(table, s, again, chunk=1 << 15):
    n = len(table)
    moved = 0
    switches = 0
    for lo in range(1, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        for c, (m, w) in enumerate(literal(table[sl] >> U64(16))):
            k = pack(m, w)
            k[(w == 0) | (w >= STORED)] = 0
            if again:
                at = s[c, sl].astype(np.intp)
                at[(table[at] >> U64(16)) != k] = 0
            else:
                at = find(table, k)
            if again == 2:
                # A smaller state may have better continuations on the truncated graph.
                # Compare all one-contact simplifications even when the literal key exists.
                use = np.flatnonzero(at != 0)
                other = route(table, m[use], w[use].astype(np.intp), 1)
                better = (table[other] & U64(65535)) > (table[at[use]] & U64(65535))
                at[use[better]] = other[better]
                moved += np.count_nonzero(better)
            t = np.flatnonzero((at == 0) & (w != 0))
            if len(t):
                at[t] = route(table, m[t], w[t].astype(np.intp), 4 if again == 2 else 2)
                moved += len(t)
            if again == 2:
                old = s[c, sl]
                change = (table[at] & U64(65535)) > (table[old] & U64(65535))
                switches += np.count_nonzero(change)
                old[change] = at[change]
            else:
                s[c, sl] = at
    s[:, 0] = 0
    log("switches", switches, "moves simplified", moved, "of", 2 * n)


def spans(cuts, size=1 << 16):
    return [slice(i, min(i + size, hi)) for lo, hi in zip(cuts[:-1], cuts[1:]) for i in range(lo, hi, size)]


def sweeps(x, s, seed, sp, count, R, r):
    """x <- (x[D] + R x[E]) / r in place, rows in increasing order; returns the growth of the last sweep."""
    a, b = np.empty(1 << 16, np.float32), np.empty(1 << 16, np.float32)
    f, g = np.float32(1 / r), np.float32(R / r)
    for k in range(count):
        old = float(x[seed])
        for sl in sp:
            n = sl.stop - sl.start
            if x.flags.c_contiguous:
                x.take(s[1, sl], out=a[:n], mode="clip")
                x.take(s[0, sl], out=b[:n], mode="clip")
            else:
                a[:n] = x[s[1, sl]]
                b[:n] = x[s[0, sl]]
            a[:n] *= f
            b[:n] *= g
            np.add(a[:n], b[:n], out=x[sl])
        ratio = float(x[seed]) / old
        if k % 8 == 7 or k + 1 == count:
            x *= np.float32(1 / float(x[seed]))
    return ratio


# ---------------------------------------------------------------- data of the heuristic part
UNIT = 256
CAPACITY = 119040000
PILOTS, FINAL, READY, START = (24, 24), 40, 32, 1.02
LOWER, UPPER = "7.554425", "9.3835"
# PR 380836 score parameters, signed 16-bit little-endian, zlib then Base64.
KEEP = (
    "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"
)
VALUE = (
    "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"
)


def MODEL():
    a, b = (unpack_model(np.frombuffer(zlib.decompress(base64.b64decode(z)), "<i2")) for z in (KEEP, VALUE))
    return a, b, 2023, Fraction(LOWER), Fraction("7.55358")


# ---------------------------------------------------------------- certificate tests
def restriction_table():
    """Preserve the partition on a subset of runs, dropping no block."""
    result = np.zeros((1 << (RUNS + 1), len(WORDS)), np.uint16)
    for w, seq in enumerate(WORDS):
        for bits in range(1, 1 << len(seq)):
            reduced = tuple(t for j, t in enumerate(seq) if bits & (1 << j))
            if set(reduced) == set(seq):
                result[bits, w] = canon(reduced)
    return result


def audit(table, s, seed):
    """Check each live move by its exact run word, masks and restriction."""
    n = len(table)
    if not (s.shape == (2, n) and s.dtype == np.int32 and 0 < seed < n and s.min() >= 0 and s.max() < n
            and not s[:, 0].any() and table.dtype == U64 and table.ndim == 1 and table[0] == 0):
        raise ValueError("bad move table")
    if int(table[seed] >> U64(16)) != ((1 << (B - 1 + SH)) | 1) or WORDS[1] != (1,):
        raise ValueError("bad starting state")
    restrict = restriction_table()
    for lo in range(1, n, 1 << 16):
        sl = slice(lo, min(lo + (1 << 16), n))
        keys = table[sl] >> U64(16)
        mask = keys >> U64(SH)
        wd = (keys & U64((1 << SH) - 1)).astype(np.intp)
        if (mask >> U64(B)).any() or (mask == 0).any() or (wd >= STORED).any():
            raise ValueError("key out of range")
        if (np.bitwise_count(starts(mask)) != LEN[wd]).any():
            raise ValueError("word and mask disagree")
        for c, (m, w) in enumerate(literal(keys)):
            to = s[c, sl]
            new = table[to] >> U64(16)
            y = new >> U64(SH)
            z = (new & U64((1 << SH) - 1)).astype(np.uint16)
            live = to != 0
            if (live & ((w == 0) | ((y & ~m) != 0))).any():
                raise ValueError("a component was lost or a contact invented")
            changed = m ^ y
            if ((changed == 0) & live & (z != w)).any():
                raise ValueError("changed partition")
            select = np.flatnonzero((changed != 0) & live)
            a, b = m[select], y[select]
            d = changed[select]
            label = w[select]
            # Fast case: one contact removed. Removing a singleton run
            # must not delete a block. All other removals keep the word.
            one = (d & (d - MT(1))) == 0
            solo = (d & ((a << MT(1)) | (a >> MT(1)))) == 0
            j = np.bitwise_count(starts(a) & (d - MT(1)))
            expected = label.copy()
            single = np.flatnonzero(one & solo)
            expected[single] = ERASE[j[single], label[single]]
            multi = np.flatnonzero(~one)
            rest, kept = a[multi], b[multi]
            bits = np.zeros(len(multi), np.uint8)
            for h in range(RUNS + 1):
                low = rest & (~rest + MT(1))
                top = (rest + low) & ~rest
                run = top - low
                bits |= (((run & kept) != 0).astype(np.uint8) << h)
                rest &= ~run
            expected[multi] = restrict[bits, label[multi]]
            # The run count of every target is checked as a source. Hence
            # equality of the words also excludes the splitting of runs.
            if (expected == 0).any() or (expected != z[select]).any():
                raise ValueError("a block was dropped or the new partition disagrees")


TAIL = 5
SCALE = 1 << 128


def ladder_counts(R, r):
    """Discounted multipliers for a marked occupation with two optional pendant chains.
    The 16-bit core consists of b..b+7 and b+31..b+38, in that order.
    The bottom and top corners (bits 0 and 15) are compulsory in the union.
    """
    width = G + 1
    size = 2 * width
    top = 1 << (size - 1)
    count = 1 << (size - 2)
    nb = [0] * size
    for i in range(size):
        for j in range(size):
            if abs(i - j) == width or (i // width == j // width and abs(i - j) == 1):
                nb[i] |= 1 << j

    def component(s, start):
        seen = new = 1 << start
        while new:
            k = new.bit_length() - 1
            new ^= 1 << k
            t = nb[k] & s & ~seen
            seen |= t
            new |= t
        return seen

    # Subset summation for sign +1, inclusion-exclusion for -1, over the 14 interior bits.
    def transform(a, sign):
        for j in range(size - 2):
            bit = 1 << j
            for i in range(count):
                if i & bit:
                    a[i] += sign * a[i ^ bit]
        return a

    p, q = R.numerator, R.denominator
    weight = [q ** k * p ** (size - k) for k in range(size + 1)]

    def single(mask, corner):
        return weight[mask.bit_count()] if component(mask, corner) == mask else 0

    # Single layers that contain only b, only t, or both terminals.
    bottom = [single(2 * i + 1, 0) for i in range(count)]
    upper = [single(2 * i + top, size - 1) for i in range(count)]
    both = [single(2 * i + top + 1, 0) for i in range(count)]
    components = {}
    for code in range(1, top, 2):
        part = component(code | top, 0)
        if part & top:
            components[code] = (part ^ (top | 1)) >> 1
    active = sorted(set(components.values()))

    # For a tail with cap d, multiplying by p^-d times series[d] allows
    # all prefix lengths 0..d. If its attachment site is absent, use length 0.
    series = [sum(q ** j * p ** (d - j) for j in range(d + 1)) for d in range(TAIL + 1)]
    left, right = 1 << (width - 2), 1 << (width - 1)  # interior bit numbers
    values, added = {}, {}
    for d in range(TAIL + 1):
        for e in range(TAIL + 1 - d):
            P = p ** (size + d + e)
            factors = [(series[d] if i & left else p ** d) * (series[e] if i & right else p ** e)
                       for i in range(count)]
            x, y, z = [transform([a * b for a, b in zip(layer, factors)], 1)
                       for layer in (bottom, upper, both)]
            if max(z) >= P:
                raise ArithmeticError("divergent intermediate layers")
            # Sum over arbitrarily many intermediate layers before enforcing union.
            total = [SCALE * (a + c) * (b + c) // (P * (P - c)) for a, b, c in zip(x, y, z)]
            # Weight every eligible height for the second symbol by 1+1/R.
            # Subtract the empty choice on that symbol, BEFORE enforcing union.
            if (p + q) * max(z) >= p * P:
                raise ArithmeticError("divergent marked intermediate layers")
            extra = []
            for j, (aa, bb, cc) in enumerate(zip(x, y, z)):
                a, b = aa + cc, bb + cc
                # A top sheet containing position 1.
                b1 = b - y[j & ~1] - z[j & ~1]
                # Bottom has position 8 but not 38: it contains 7 and
                # takes a positive number of sites from the first tail.
                tmp = aa - x[j & ~left]
                if tmp % series[d]:
                    raise ArithmeticError("tail normalization")
                a8 = (tmp // series[d]) * (series[d] - p ** d)
                num = (p + q) * (p * a + q * (cc + a8)) * (p * b + q * b1)
                den = p * p * P * (p * P - (p + q) * cc)
                extra.append(SCALE * num // den - total[j])
            transform(total, -1)
            transform(extra, -1)
            for i in active:
                values[i, d, e] = total[i]
                added[i, d, e] = extra[i]

    discount = (r / R) ** B
    M = np.zeros((TAIL + 1, TAIL + 1, top), np.int64)
    M2 = np.zeros_like(M)
    for code, i in components.items():
        for d in range(TAIL + 1):
            for e in range(TAIL + 1 - d):
                h = d if i & left else 0
                k = e if i & right else 0
                # Difference in each cap forces the outermost site to be covered.
                v = (values[i, h, k] - values.get((i, h-1, k), 0)
                     - values.get((i, h, k-1), 0) + values.get((i, h-1, k-1), 0))
                # At most 4 * 2^14 errors, each < 1 before division by SCALE.
                correction = Fraction(v - 4 * count, SCALE) * R ** (i.bit_count() + 2 + h + k)
                if correction < 0:
                    raise ArithmeticError("insufficient precision")
                v2 = (added[i, h, k] - added.get((i, h-1, k), 0)
                      - added.get((i, h, k-1), 0) + added.get((i, h-1, k-1), 0))
                # Difference of TWO floored terms per subset and pair of caps.
                gain = Fraction(v2 - 8 * count, SCALE) * R ** (i.bit_count() + 3 + h + k)
                if gain < 0:
                    raise ArithmeticError("insufficient precision for new multiplier")
                flat = 2 + 1 / R if i & 1 else 1
                cap = (1 << 30) - 1
                M[d, e, code] = min(cap, int((1 << 20) * discount * (1 + correction)))
                M2[d, e, code] = min(cap, int((1 << 20) * discount * (flat + gain)))
    return M, M2


def transfer_sum(layer, P):
    """Scaled mass of stacks of two or more sheets, over one allowed subset."""
    (E11, E12, E13, E21, E22, E23, E31, E32, E33,
     E01, E02, E03, E10, E20, E30) = layer
    t00 = E11 + E31
    t01 = E12 + E32
    t02 = E13 + E33
    t10 = E21 + E31
    t11 = E22 + E32
    t12 = E23 + E33
    t20 = t00 + E21
    t21 = t01 + E22
    t22 = t02 + E23
    a0 = E01 + t20
    a1 = E02 + t21
    a2 = E03 + t22
    d0 = t00 + t01 + t02 + E10 + E30
    d1 = t10 + t11 + t12 + E20 + E30
    d2 = d0 + d1 - (E31 + E32 + E33 + E30)
    if not ((a0 or a1 or a2) and (d0 or d1 or d2)):
        return 0
    if max(t00+t01+t02, t10+t11+t12, t20+t21+t22) >= P:
        raise ArithmeticError("non-contractive sheet kernel")
    m00, m01, m02 = P - t00, -t01, -t02
    m10, m11, m12 = -t10, P - t11, -t12
    m20, m21, m22 = -t20, -t21, P - t22
    c00 = m11 * m22 - m12 * m21
    c01 = -(m10 * m22 - m12 * m20)
    c02 = m10 * m21 - m11 * m20
    c10 = -(m01 * m22 - m02 * m21)
    c11 = m00 * m22 - m02 * m20
    c12 = -(m00 * m21 - m01 * m20)
    c20 = m01 * m12 - m02 * m11
    c21 = -(m00 * m12 - m02 * m10)
    c22 = m00 * m11 - m01 * m10
    det = m00 * c00 + m01 * c01 + m02 * c02
    if det <= 0:
        raise ArithmeticError("non-positive determinant in two-channel bridge")
    num = (a0 * (c00 * d0 + c10 * d1 + c20 * d2)
         + a1 * (c01 * d0 + c11 * d1 + c21 * d2)
         + a2 * (c02 * d0 + c12 * d1 + c22 * d2))
    return (SCALE * num) // (P * det)

def pendants(R, r):
    """One optional pendant at every occurrence of root 31 or root 8.
    Projection 30 is flag 1. Projection 9 is flag 2.
    Both can be active. The union constraint is a finite difference.
    """
    p, q = R.numerator, R.denominator
    out = np.zeros((2, 4, 1 << 15), np.int64)
    discount = (r/R) ** B
    cap = (1 << 30) - 1
    for has8 in (0, 1):
        N = 17 + has8
        sz = 1 << N
        coords = [(i, 0) for i in range(8)] + [(i, 1) for i in range(8)] + [(8, 1)]
        if has8:
            coords.append((8, 0))
        adj = [0] * N
        for i in range(N):
            for j in range(N):
                if abs(coords[i][0] - coords[j][0]) + abs(coords[i][1] - coords[j][1]) == 1:
                    adj[i] |= 1 << j
        idx = np.arange(sz, dtype=np.int32)
        reach = idx & -idx
        adj_arr = np.array(adj, dtype=np.int32)
        for _ in range(N):
            nxt = np.zeros(sz, dtype=np.int32)
            for b in range(N):
                nxt |= np.where((reach >> b) & 1, adj_arr[b], 0)
            nr = reach | (nxt & idx)
            if np.array_equal(nr, reach):
                break
            reach = nr
        conn = (reach == idx) & (idx != 0)
        pop = np.zeros(sz, dtype=np.int32)
        for b in range(N):
            pop += (idx >> b) & 1
        ex = ((idx >> 0) & 1) | (((idx >> 1) & 1) << 1)
        en = ((idx >> 15) & 1) | (((idx >> 16) & 1) << 1)
        pw = [q ** k * p ** (N - k) for k in range(N + 1)]

        def sos(arr):
            add = int.__add__
            for j in range(N):
                b = 1 << j
                st = b << 1
                for i in range(0, sz, st):
                    arr[i + b:i + st] = map(add, arr[i + b:i + st], arr[i:i + b])
            return arr

        def isos(arr):
            sub = int.__sub__
            for j in range(N):
                b = 1 << j
                st = b << 1
                for i in range(0, sz, st):
                    arr[i + b:i + st] = map(sub, arr[i + b:i + st], arr[i:i + b])
            return arr

        def mk(cond):
            arr = [0] * sz
            for i in np.flatnonzero(conn & cond).tolist():
                arr[i] = pw[int(pop[i])]
            return sos(arr)

        E11, E12, E13 = mk((en == 1) & (ex == 1)), mk((en == 1) & (ex == 2)), mk((en == 1) & (ex == 3))
        E21, E22, E23 = mk((en == 2) & (ex == 1)), mk((en == 2) & (ex == 2)), mk((en == 2) & (ex == 3))
        E31, E32, E33 = mk((en == 3) & (ex == 1)), mk((en == 3) & (ex == 2)), mk((en == 3) & (ex == 3))
        E01, E02, E03 = mk((en == 0) & (ex == 1)), mk((en == 0) & (ex == 2)), mk((en == 0) & (ex == 3))
        E10, E20, E30 = mk((en == 1) & (ex == 0)), mk((en == 2) & (ex == 0)), mk((en == 3) & (ex == 0))

        tab = (E11, E12, E13, E21, E22, E23, E31, E32, E33,
               E01, E02, E03, E10, E20, E30)
        roots = (1 << 8, 1 << 17) if has8 else (1 << 8,)
        # For each allowed pendant family, weight a sheet containing
        # its root by (1 + q/p), using the zeta sum without that root.
        def lift(mask, flags):
            if any(flags >> j & 1 and not (mask & b) for j,b in enumerate(roots)):
                return 0
            if not flags:
                return transfer_sum([h[mask] for h in tab], p**N)
            if flags in (1,2):
                b = roots[flags-1]
                layer = [(p+q)*h[mask] - q*h[mask ^ b] for h in tab]
                return transfer_sum(layer, p**(N+1))
            a,b = roots
            layer = [(p+q)**2*h[mask] - q*(p+q)*(h[mask ^ a]+h[mask ^ b])
                     + q*q*h[mask ^ a ^ b] for h in tab]
            return transfer_sum(layer, p**(N+2))

        # Store the joint difference directly. We need the empty and
        # one-pendant terms only until the two-pendant pass.
        mbase = (1 << 15) | (1 << 16) | ((1 << 17) if has8 else 0)
        eligible = [c for c in range(1, 1 << 15, 2) if conn[mbase | c]]
        bare = [lift(m,0) for m in range(sz)]
        weight = [R**i for i in range(N+3)]
        def record(F, flags):
            isos(F)
            bound = sz << flags.bit_count()
            for c in eligible:
                if flags & 1 and not c & (1 << 8):
                    continue
                u = mbase | c
                low = max(0,F[u] - bound)
                lift_size = u.bit_count() + flags.bit_count()
                value = 1 + Fraction(low,SCALE) * weight[lift_size]
                out[has8,flags,c] = min(cap,int((1 << 20)*discount*value))

        first = roots[0]
        one = [lift(m,1) if m & first else bare[m] for m in range(sz)]
        if has8:
            second = roots[1]
            two = [lift(m,2) if m & second else bare[m] for m in range(sz)]
            both = [lift(m,3)-one[m]-two[m]+bare[m] if m & first and m & second else 0
                    for m in range(sz)]
            record(both,3)
            del both
            record([v-u for v,u in zip(two,bare)],2)
            del two
        record([v-u for v,u in zip(one,bare)],1)
        record(bare,0)
        log("weighted bridges",has8,len(eligible),int(out[has8].max()))
        del bare, one, tab
    return out


def ladders(table, R, r, bridge):
    M, M2 = ladder_counts(R, r)
    at, codes_all, d_all, mult, mult2 = [], [], [], [], []
    e_all = []
    edge = (1 << TAIL) - 1
    left = np.array([len(bin(z)) - len(bin(z).rstrip("1")) for z in range(edge + 1)])
    right = left[[int(format(z, "05b")[::-1], 2) for z in range(edge + 1)]]
    for lo in range(0, len(table), 1 << 17):
        m = (table[lo:lo + (1 << 17)] >> U64(SH + 16)).astype(np.intp)
        code = (m & ((2 << G) - 1)) | (((m >> A) & ((1 << G) - 1)) << (G + 1))
        t = np.flatnonzero(M[0, 0, code] > 0)
        # Read consecutive positions from the two sides of the gap. Use at most five in total.
        d = left[(m[t] >> (G + 1)) & edge]
        e = np.minimum(TAIL - d, right[(m[t] >> (A - TAIL)) & edge])
        at.append(t + lo)
        codes_all.append(code[t])
        d_all.append(d)
        e_all.append(e)
        mult.append(M[d, e, code[t]])
        mult2.append(M2[d, e, code[t]])
    at = np.concatenate(at)
    codes_all = np.concatenate(codes_all)
    d_all = np.concatenate(d_all)
    mult = np.concatenate(mult)
    mult2 = np.concatenate(mult2)
    e_all = np.concatenate(e_all)
    has8 = (d_all > 0).astype(np.intp)
    flags = ((e_all > 0) & ((codes_all & (1 << 8)) > 0)).astype(np.intp)
    flags += 2*(d_all >= 2)
    plain = bridge[has8,0,codes_all]
    new = bridge[has8,flags,codes_all]
    if np.any(plain <= 0) or np.any(new <= 0):
        raise ArithmeticError("missing bridge")
    before = np.maximum(mult2,plain)
    mult2 = np.maximum(before,new)
    log("pendant flags",np.bincount(flags),"strict",int(np.count_nonzero(mult2>before)),
        "old and new maxima",int(before.max()),int(mult2.max()),"sum gain",
        int((mult2-before).sum()))
    if np.all(before == mult2):
        raise ArithmeticError("no strict pendant gain")
    return at, np.stack((mult, mult2))


Q = 10 ** 6


def right_side(V, X, s, sl, marks, mult, p):
    """Ready: p=R*Q. Compare the three choices by downward rounding. Waiting: empty marks."""
    t = X.take(s[1, sl]).astype(U64)
    lo, hi = np.searchsorted(marks, (sl.start, sl.stop)) if len(marks) else (0, 0)
    if lo < hi:
        i = marks[lo:hi]
        d = s[1, i]
        c = mult[0, lo:hi].astype(U64)
        w = mult[1, lo:hi].astype(U64)
        g = (V[d].astype(U64) * c) >> U64(20)
        e = (V[s[0, d]].astype(U64) * c) >> U64(20)
        a = (V[s[1, d]].astype(U64) * w) >> U64(20)
        g2 = e + (a * U64(Q)) // U64(p)
        t[i - sl.start] = np.maximum(t[i - sl.start], np.maximum(g, g2))
    t *= U64(Q)
    t += X.take(s[0, sl]).astype(U64) * U64(p)
    return t


def prove(V, X, s, seed, marks, mult, R, r):
    """All inequalities of README, growth bound, in unsigned 64-bit integers."""
    n = s.shape[1]
    P, p = int(R * Q), int(r * Q)
    if not (Fraction(P, Q) == R and Fraction(p, Q) == r and Q <= p <= P < 1 << 24 and V.dtype == X.dtype == U32
            and V.shape == X.shape == (n,) and V[0] == X[0] == 0 and X[seed] > 0):
        raise ValueError("bad vectors")
    if not (mult.shape == (2, len(marks)) and int(mult.max()) < 1 << 30 and int(mult.min()) > 0 and (np.diff(marks) > 0).all()):
        raise ValueError("bad ladder data")
    none = np.zeros(0, np.int64)
    for lo in range(0, n, 1 << 16):
        sl = slice(lo, min(lo + (1 << 16), n))
        if (X[sl] < V[sl]).any():
            raise ArithmeticError("order")
        if (right_side(V, V, s, sl, none, none, P) < V[sl].astype(U64) * U64(p)).any():
            raise ArithmeticError("waiting inequality")
        if (right_side(V, X, s, sl, marks, mult, P) < X[sl].astype(U64) * U64(P)).any():
            raise ArithmeticError("ready inequality")


def lower(V, X, s, sp, marks, mult, R, r, rate, what):
    """Heuristic: reduce entries of X until its inequality holds everywhere."""
    P, q = int(R * Q), int(rate * Q)
    for k in range(75):
        ch = 0
        for sl in sp:
            t = right_side(V, X, s, sl, marks, mult, P)
            x = X[sl]
            f = np.flatnonzero(t < x.astype(U64) * U64(q))
            if len(f):
                ch += len(f)
                x[f] = t[f] // U64(q)
        if k % 5 == 0 or not ch:
            log(what, "repair", k, ch)
        if not ch:
            return


def main():
    keep, value, bias, R, r = MODEL()
    bridge = pendants(R, r)
    table = choose(keep, value, bias)
    del keep, value
    n = len(table)
    log("states", n - 1)
    if n >= 1 << 27:
        raise ValueError("candidate index does not fit")
    seed = int(np.searchsorted(table, U64(((1 << (B - 1 + SH)) | 1) << 16)))
    cuts = [1] + [int(np.searchsorted(table, U64(1 << (b + SH + 16)))) for b in range(1, B)] + [n]
    sp = spans(cuts)
    s = np.empty((2, n), np.int32)
    propose_moves(table, s, False)
    for stage, k in enumerate(PILOTS, 1):
        upper, v = begin_pilot(table)
        # Fixed search parameters, independent of the final rational claim.
        rate = 7.55168 if stage == 1 else 7.55438
        g = sweeps(v, s, seed, sp, k, rate, rate)
        log("pilot growth", g * rate)
        finish_pilot(table, upper, v)
        propose_moves(table, s, stage)
    s.setflags(write=False)
    audit(table, s, seed)
    log("moves audited")
    marks, mult = ladders(table, R, r, bridge)
    del bridge
    log("ladders", len(marks), int(mult.max()))
    v, x = recycle(table)
    del table
    for k in range(FINAL // 8):
        g = sweeps(v, s, seed, sp, 8, float(R), float(r))
        log("waiting growth", g * float(r))
    np.multiply(v, np.float32(START), out=x)
    scale_bonus = np.float32(1 / (1 << 20))
    d = s[1, marks]
    c = mult[0].astype(np.float32) * scale_bonus
    w = mult[1].astype(np.float32) * scale_bonus
    gift = np.maximum(c * v[d], c * v[s[0, d]] + w * v[s[1, d]] * np.float32(1 / float(R)))
    del d, c, w
    a, b = np.empty(1 << 16, np.float32), np.empty(1 << 16, np.float32)
    f = np.float32(1 / float(R))
    where = [(sl, *np.searchsorted(marks, (sl.start, sl.stop))) for sl in sp]
    for k in range(READY):
        old = float(x[seed])
        for sl, lo, hi in where:
            m = sl.stop - sl.start
            x.take(s[1, sl], out=a[:m], mode="clip")
            if lo < hi:
                i = marks[lo:hi] - sl.start
                a[i] = np.maximum(a[i], gift[lo:hi])
            x.take(s[0, sl], out=b[:m], mode="clip")
            a[:m] *= f
            np.add(a[:m], b[:m], out=x[sl])
        if k % 8 == 7:
            log("ready growth", float(R) * float(x[seed]) / old, "ratio", float(x[seed] / v[seed]))
    scale = np.float32(4.2e9 / float(x.max()))
    x *= scale
    v *= scale
    X = x.view(U32)
    V = v.view(U32)
    for sl in sp:                                       # round down in place
        X[sl] = x[sl].astype(U32)
        V[sl] = v[sl].astype(U32)
    none = np.zeros(0, np.int64)
    lower(V, V, s, sp, none, none, R, r, r, "waiting")
    lower(V, X, s, sp, marks, mult, R, r, R, "ready")
    for sl in sp:
        bad = np.count_nonzero(X[sl] < V[sl])
        if bad:
            log("order fails", sl, bad)
            break
    prove(V, X, s, seed, marks, mult, R, r)
    log("peak RSS (KiB on Linux)",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    log("proved", R)
    print(json.dumps({"interval": [LOWER, UPPER]}))


if __name__ == "__main__":
    main()
