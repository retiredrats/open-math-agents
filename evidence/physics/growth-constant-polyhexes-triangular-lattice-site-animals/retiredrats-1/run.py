# SPDX-License-Identifier: Apache-2.0
# Modified by retiredrats with OpenAI Codex from chelindos-eng #419296.
# Finite-horizon closure of the occupied/vacant Bellman inequality.
# Selective exact integer continuation on the exceptional roots.
# Modified by Apkallu Works (chelindos-eng) from mikkolaaks0 #415197
# at 3526f1cf1d0e886dcc1e3945b84e80ef46c0bec6.
# Extended pair compression (r=8 and r>=10) and front trimming (all r>=2,
# plus front 1011->0101), composed joint pair moves with front seam/ab rules
# and single-cut fallback, compacted order/inverse tables to int16, released
# temporary buffers earlier, built initial weights after the first graph
# to lower peak memory, and raised the lower endpoint to 5.089539.
# Modified by mikkolaaks0 with OpenAI Codex, from PythonProgrammer77
# #405474 at 9b167d0e84b7a0bb9f8c00f0627a954b1139b7d0.
# Implicit max-closure of the dyadic witness and selective second step.
# Modified by PythonProgrammer77 with Codex from remuonageru #402073,
# 142356f103c593ee24c41662da8e5a92c8518885. New partition
# refinement preserving all contact slots on attempted repairs.
# Modified by remuonageru from #376938
# (54c73dc0dea0c77d5333e68b41ba893bb8d1abb5).
# Two packed successor columns, descending chunks and
# removal of redundant endpoint states with admitted alternatives.
# Fitted initial weights, simplified moves, six mask tables and a verified ID directory.
# Modified by brownjasonlee with Codex (GPT-6), from #331546,
# 98f7374b3c85e767e58c44c880a8b75783ae4344.
# Denser nonzero vacancy clusters, expanded catalogue and rate search.
# Modified by Cameron-Lyons with OpenAI Codex from magnusbjorklof #323882,
# commit 1089eda6934eb7c862b5656f09d406b8edc83ed0 (Apache-2.0).
# Reweighted mask admission by end contacts and run multiplicities.
# Added joint partition and mask moves in transition selection.
# Changed the budget, schedule, cutoff and lower endpoint.
# Modified from rickev-code #317044 (eec4e5eee571b0a56ef68e7617428c0d835bcc34).
# Paired endpoint deletions, seed feedback, and new exact lower endpoint.
# Further changes for rickev-code: fixed cutoff, filtered proposals and bounded shifts.
# Revision for PR #317044: deterministic catalogue and iteration schedule.
"""Construct and audit a finite automaton, then check its certificate for fixed polyhexes."""

# Modified from rongou PR #296143, commit 666e0a79762baed78de3f7cb4b370bd3a3a3f7fc.
# Virtual contacts at covered gaps. Both future supports need the same parent.
# Revised ranking and proof check. Earlier Apache-2.0 notices follow.
# Adapted from Ajaypal260 PR #285307, commit f37c3d10da1b20b5a50aca64294afca2ded9d9b7.
# New window, compact mask ranking and sparse read-before-write snapshots.
# Favor more components and fewer double contacts in the catalogue.
# Earlier adaptation notices follow.
# Modified from TheBeems PR #277485, commit cc9734eae59ed683956489672aee4464d0b0791c.
# Changed catalogue training and selection, width, iteration storage,
# and transition verification. Retained dyadic row checks.
# Adapted from meowalka PR #260568, commit acc794083c4cb2555baea412e322d4684d2bf3db (Apache-2.0).
# Lower construction adapted from rough93 PR #243816,
# commit e5a941b5b5ae961731369f75465ba1c2379d2b37, Apache-2.0.
# rough93 adapted from futurum-dev, PR #225129 (Apache-2.0),
# commit cb292f61adfc6e787fd006d575010c6cdd7226f0.
import os

for variable in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import hashlib
import json
import math
import resource
import sys
import time
from fractions import Fraction
from itertools import pairwise

import numpy as np

WIDTH = 26
OVERLAP = 6
DOUBLE_COST = 0.35
RUN_COST = 0.14
EXTRA = 7
BUDGET = 220000000
TRAIN_WIDTH = 19
STEPS = 96
LOWER = "5.089541"


# Proposal. These routines only produce a literal graph and a nonnegative vector.
def partitions(r):
    """Noncrossing partitions of the cyclic runs, in order of first encounter."""
    words = [((), (), 0)]
    for _ in range(r):
        words = [
            (p + (v,), stack[:i] + (v,), max(last, v))
            for p, stack, last in words
            for i, v in enumerate(stack + (last + 1,))
        ]
    return [p for p, _, _ in words]


def smooth_masks(w):
    # Number of consecutive occupied sites at newest end is 0, 1 or 2.
    p0, p1, p2 = np.array([0], np.uint32), np.empty(0, np.uint32), np.empty(0, np.uint32)
    for j in range(w):
        p0, p1, p2 = np.concatenate((p0, p1, p2)), p0 + (1 << j), p1 + (1 << j)
    m = np.concatenate((p0, p1, p2))
    m = m[((m & 1) == 0) | (((m >> (w - 1)) == 0) & ((m & 2) == 0))]
    m.sort()
    return m


def canon(values):
    rename = {}
    return tuple(rename.setdefault(v, len(rename) + 1) for v in values)


def shape(mask, w):
    """Read runs from oldest to newest, and remember the label index at each site."""
    ids = []
    runs = 0
    for j in range(w):
        if not ((mask >> j) & 1):
            ids.append(0)
            continue
        if j == 0 or ids[-1] == 0:
            runs += 1
        ids.append(runs)
    return ids


def dest_masks(m, w, q):
    out = (m >> 1) | (q << (w - 1))
    # The only possible new triple is the one ending in the inserted contact.
    if q:
        triple = (out >> (w - 3)) == 7
        out = out & ~(triple.astype(np.uint32) << (w - 2))
    unnecessary = ((out >> 1) | (out >> (w - 1))) & 1
    return out & ~unnecessary


def transitions(example, w, ps, q):
    seq = shape(example, w)
    dm = int(dest_masks(np.array([example], np.uint32), w, q)[0])
    dr = shape(dm, w)
    first = [i for i, v in enumerate(dr) if v and (not i or not dr[i - 1])]
    out = []
    for p in ps:
        word = [p[j - 1] if j else 0 for j in seq]
        if not q and word[0] and word[0] not in word[1:]:
            out.append(None)
            continue
        tail = word[1:] + [0]
        if q:
            touch = {word[0], word[1], word[-1]} - {0}
            tail = [w + 1 if v in touch else v for v in tail]
            tail[-1] = w + 1
        out.append(canon(tail[j] for j in first))
    return out


def options(words, ranks, r):
    absent = 2**30

    def rank(p):
        return ranks[len(p)].get(p, absent)

    yield -1, np.array([rank(p) if p is not None else absent for p in words], np.int32)
    for k in range(r):
        yield (
            k,
            np.array(
                [
                    rank(canon(p[:k] + p[k + 1 :]))
                    if p and (p[k] in p[:k] or p[k] in p[k + 1 :])
                    else absent
                    for p in words
                ],
                np.int32,
            ),
        )


def total(a, axis=0):
    """Fixed binary tree for sums of proposal weights, including odd lengths."""
    a = np.moveaxis(a, axis, 0)
    if not len(a):
        return np.zeros(a.shape[1:], a.dtype)
    while len(a) > 1:
        n = len(a) // 2
        b = a[:2*n:2] + a[1:2*n:2]
        if len(a) % 2:
            b = np.concatenate((b, a[-1:]))
        a = b
    return a[0]


def histogram(keys, data, minlength):
    """Unbuffered additions in source order for repeated keys."""
    out = np.zeros(minlength, np.float64)
    np.add.at(out, keys, data)
    return out


def log_score(x):
    """A fixed polynomial for ranking only. No library logarithms."""
    m, e = np.frexp(x)
    t = (m - 1.) / (m + 1.)
    u = t * t
    p = 1. / 35
    for j in range(33, 0, -2):
        p = p * u + (1. / j)
    return e * 0.6931471805599453 + (2. * t) * p


def tilts():
    # Scores use exp(k/200) at a small set of integer k. Set the decimal
    # context explicitly and round the table to binary64 once.
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 40
        return np.array([float((Decimal(i)/200).exp()) for i in range(-500, 501)])


def train(s, seed, z, iters=80):
    n = s.shape[1]
    right = np.ones(n)
    left = right.copy()
    for _ in range(iters):
        left[0] = right[0] = 0
        right = right[s[0]] + z * right[s[1]]
        right /= right[seed]
        left = histogram(s[0], left, minlength=n) + z * histogram(s[1], left, minlength=n)
        left[0] = 0
        left /= left.max()
    mass = left * right
    return mass / total(mass)


def gap_count(r):
    if r < 2 or r > 9:
        return 1
    return (1 << (r - 1)) * (6 if r <= 8 else 1)


def gap_bits(masks, runs, w):
    """Classify short interior gaps and the two ends meeting at the seam."""
    starts = masks & ~(masks << 1)
    starts &= starts - np.uint32(1)
    sig = np.zeros(len(masks), np.int32)
    for j in range(8):
        bit = starts & -starts
        sig |= (((bit >> 2) & masks) != 0).astype(np.int32) << j
        starts &= starts - np.uint32(1)
    # seam in {0,1,2} since the oldest and newest contacts are not simultaneous
    seam = ((masks >> (w - 1)) + 2 * (masks & 1)).astype(np.int32)
    short = ((masks & 1) != 0) & ((masks >> (w - 3)) != 0)
    short |= ((masks & 2) != 0) & ((masks >> (w - 2)) != 0)
    short |= ((masks & 4) != 0) & ((masks >> (w - 1)) != 0)
    ix = (runs >= 2) & (runs <= 8)
    sig[ix] += (seam[ix] + 3 * short[ix].astype(np.int32)) << (runs[ix] - 1)
    sig[runs > 9] = 0
    return sig


def run_counts(masks):
    starts = masks & ~(masks << 1)
    pop = np.array([i.bit_count() for i in range(256)], np.uint8)
    return pop[starts.view(np.uint8).reshape(-1, 4)].sum(axis=1, dtype=np.uint8)


def full_catalogue(w):
    masks = smooth_masks(w)
    runs = run_counts(masks)
    parts = [partitions(r) for r in range(int(runs.max()) + 1)]
    order = [np.arange(len(ps), dtype=np.int32)[None, :] for ps in parts]
    sizes = np.array([len(ps) for ps in parts], np.int32)[runs]
    return masks, runs, np.zeros(len(masks), np.int32), sizes, parts, order, order


def partition_training(src):
    table, s, seed, _ = make_graph(full_catalogue(src), src, require_exact=True)
    mass = train(s, seed, 1 / 5.03, 88)
    masks, base, _, _ = table
    runs = run_counts(masks)
    gap = gap_bits(masks, runs, src)
    weights = []
    for r in range(src // 2 + 1):
        num = len(partitions(r))
        arr = np.zeros((gap_count(r), num))
        ii = np.flatnonzero(runs == r)
        step = max(1, 262144 // num)
        for i in range(0, len(ii), step):
            ix = ii[i : i + step]
            v = mass[base[ix, None] + np.arange(num)]
            for g in np.unique(gap[ix]):
                arr[g] += total(v[gap[ix] == g])
        weights.append(arr)
    owner = np.repeat(np.arange(len(base)), np.diff(np.append(base,len(mass))))
    return masks, histogram(owner, mass, len(base)), weights


MULTI=3
PAIR_STEP=4
PAIR_COST=100.0
PAIR_CREDIT=0.0
PAIR_CAP=7
# SPDX-License-Identifier: Apache-2.0
# A local compression of equivalent contacts. The first pair with a single
# and a double run separated by one gap is eligible. Linked runs have exactly
# the same future neighbours in the two representations.
def select_pairs(masks, runs, gap, families, orders, inverse, profiles):
    for r in range(2, len(families)):
        if r == 9:
            continue
        ids = np.flatnonzero(runs == r)
        if not len(ids):
            continue
        m = masks[ids]
        eligible = np.zeros(len(ids), np.int32)
        st = m & ~(m << 1)
        for j in range(r - 1):
            bit = st & -st
            st &= st - np.uint32(1)
            bits = m & (bit * np.uint32(31))
            move = (bits & (bit * np.uint32(15))) == bit * np.uint32(11)
            eligible |= move.astype(np.int32) << j
        if not eligible.any():
            continue
        bound = 1 << r
        key = gap[ids].astype(np.int64) * bound + eligible
        groups, ix = np.unique(key, return_inverse=True)
        gap[ids] = ix.astype(np.int32)
        if profiles is None:
            continue
        prev = groups // bound
        e = groups % bound
        dt = np.int16 if len(families[r]) < 32767 else np.int32
        A = orders[r][prev].astype(dt, copy=True)
        C = profiles[r][prev].copy()
        for j in range(1, r):
            sel = np.flatnonzero((e & (1 << (j - 1))) != 0)
            if not len(sel):
                continue
            same = np.array([p[j] == p[j - 1] for p in families[r]], bool)
            C[sel] += PAIR_COST * same[A[sel]]
        perm = 1 + np.argsort(C[:, 1:], axis=1, kind="stable")
        A[:, 1:] = np.take_along_axis(A, perm, axis=1)
        C[:, 1:] = np.take_along_axis(C, perm, axis=1)
        I = np.empty_like(A)
        np.put_along_axis(I, A, np.broadcast_to(np.arange(A.shape[1], dtype=dt), A.shape), axis=1)
        orders[r], inverse[r], profiles[r] = A, I, C



def conditioned(w, budget, src=17):
    old, freq, trained = partition_training(src)
    masks = smooth_masks(w)
    runs = run_counts(masks)
    gap = gap_bits(masks, runs, w)
    overlap = OVERLAP
    left_width = w // 2 + overlap // 2
    right_start = left_width - overlap
    right_width = w - right_start
    left = histogram(old % (1 << left_width), freq, minlength=1 << left_width)
    right = histogram(old >> (src - right_width), freq, minlength=1 << right_width)
    # Match the two partial marginals on the shared sites.
    left_overlap = total(left.reshape(1 << overlap, -1), 1)
    right_overlap = total(right.reshape(-1, 1 << overlap))
    overlap_mass = np.sqrt(left_overlap * right_overlap)
    middle = (masks >> right_start) % (1 << overlap)
    score = left[masks % (1 << left_width)] * right[masks >> right_start]
    score /= np.maximum(overlap_mass[middle], 1e-75)

    # Correct the product at the other join of the cyclic mask. The two
    # ends were marginalized separately above, despite being close.
    def ends(m,width):
        return (m & 255) + ((m >> (width - 8)) << 8)
    pair = histogram(ends(old,src),freq,minlength=65536).reshape(256,256)
    independent = np.outer(total(pair, 1), total(pair))
    factor = np.maximum(pair/np.maximum(independent,1e-75),1e-32)
    score *= factor.ravel()[ends(masks,w)]
    families = []
    orders = []
    inverse = []
    profiles = []
    exp_table = tilts()
    for r in range(int(runs.max()) + 1):
        if r < len(trained):
            ps = partitions(r)
            empirical = trained[r]
            global_w = total(empirical)
        else:
            d = {}
            # Equal weights straddle this cutoff. Break ties by the existing
            # family index, including when several extensions are identical.
            for i in np.argsort(-global_w, kind="stable")[:350]:
                p = ps[i]
                for k, v in enumerate(p):
                    for j in (r, v):
                        sub = canon(p[:k] + (j,) + p[k:])
                        d[sub] = d.get(sub, 0.0) + global_w[i] / (2 * (r - 1))
            d.setdefault(tuple(range(1, r + 1)), 1e-30)
            ps = list(d)
            global_w = np.array(list(d.values()))
            empirical = global_w[None, :]
        global_w = np.maximum(global_w, 1e-75)
        families.append(ps)
        num = len(ps)
        sing = ps.index(tuple(range(1, r + 1)))
        # A singleton block cannot lose its only run. Favor partitions
        # with more blocks at fixed run count before sorting the proposals.
        blocks = np.array([max(p, default=0) for p in ps])
        tilt = exp_table[500 + 37 * (2 * blocks - r)]
        if r>=2:
            close=np.array([int(p[0]==p[-1]) for p in ps])
            pairs=np.array([sum(a==b for a,b in zip(p,p[1:])) for p in ps])
            tilt *= exp_table[500 - 40 * close + 20 * pairs]
        order = np.empty(empirical.shape, np.int32)
        cost = np.empty(empirical.shape)
        # Extrapolate unseen gap classes using a local odds factor, shrunk
        # toward the marginal distribution from the training width.
        same = np.array([[p[j] == p[j + 1] for p in ps] for j in range(r - 1)], bool)
        if r >= 2 and len(empirical) > 1:
            g = np.arange(len(empirical))
            tight = np.array([total(empirical[(g >> j) & 1 != 0]) for j in range(r - 1)])
            # Conditional probability of a one-site gap given whether its ends agree.
            prob = np.empty((r - 1, 2))
            for j in range(r - 1):
                for eq in (0, 1):
                    keep = same[j] == eq
                    prob[j, eq] = np.clip(total(tight[j, keep]) / total(global_w[keep]), 0.04, 0.96)
        width = 1 << max(0, r - 1)
        pooled = (
            total(empirical.reshape(-1, width, num)) if len(empirical) >= width else empirical
        )
        for group, data in enumerate(empirical):
            model = global_w.copy()
            if r >= 2 and len(empirical) > 1:
                for j in range(r - 1):
                    t = prob[j, same[j].astype(int)]
                    model *= t if (group >> j) & 1 else 1 - t
            model /= total(model)
            broad = pooled[group % width]
            if total(broad) > 0:
                model = 0.60 * (broad / total(broad)) + 0.40 * model
            if total(data) > 0:
                model = 0.96 * (data / total(data)) + 0.040000000000000036 * model
            if r >= 2 and len(empirical) > 1:
                bits = np.array([(group>>j)&1 for j in range(r-1)], np.int32)
                model *= exp_table[500 + 9 * (bits @ same)]
            model *= tilt
            model /= total(model)
            o = np.argsort(-model, kind="stable")
            order[group] = np.r_[sing, o[o != sing]]
            cost[group] = -log_score(np.maximum(model[order[group]], 1e-75))
        inv = np.empty_like(order)
        np.put_along_axis(inv, order, np.broadcast_to(np.arange(num), order.shape), axis=1)
        orders.append(order)
        inverse.append(inv)
        profiles.append(cost)
    select_pairs(masks, runs, gap, families, orders, inverse, profiles)
    # At a fixed threshold, collect the per-mask numbers of admitted partitions.
    # Evaluate by shape class, with per-position mask scores sorted only once.
    # Either endpoint of a double run can be forgotten without dropping
    # a block. Spend fewer slots on masks that have this flexibility.
    doubles = np.bitwise_count(masks & (masks >> 1))
    ls = log_score(np.maximum(score, 1e-75))
    ls -= RUN_COST * runs.astype(np.float64)
    ls -= DOUBLE_COST * doubles.astype(np.float64)
    # Adjust the mask budget using rehearsal losses near the admission cutoff.
    seam = (masks & 1).astype(np.float64) * 0.18 + (masks >> (w-1)).astype(np.float64) * 0.16
    bonus = np.zeros((15,15),np.float64)
    bonus[5,:6] = (0.18,0.18,0.16,0.06,-0.04,-0.06)
    bonus[6,:7] = (0.05,-0.21,-0.15,0.06,0.32,0.50,0.53)
    bonus[7,:8] = (-0.08,-0.04,0.16,0.42,0.57,0.68,0.71,0.74)
    bonus[8,:9] = (-0.1,-0.14,-0.04,0.06,0.14,0.16,0.18,0.20,0.21)
    bonus[9,:10] = (0.05,0.12,0.19,0.26,0.30,0.36,0.41,0.46,0.5,0.51)
    ls += 1.0 * (bonus[runs,doubles] + seam)
    del seam
    groups = []
    for r, cost in enumerate(profiles):
        cost = cost*1.04
        rows = np.flatnonzero(runs == r)
        sorted_rows = rows[np.argsort(gap[rows], kind="stable")]
        for ix in np.split(sorted_rows, np.flatnonzero(np.diff(gap[sorted_rows])) + 1):
            if len(ix):
                groups.append((ix, ls[ix], cost[gap[ix[0]], 1:]))

    def sizes(cut):
        out = np.ones(len(masks), np.int32)
        for ix, score, prof in groups:
            out[ix] += np.searchsorted(prof, cut + score)
        return out

    # Offline proposal parameter. The graph and all weights are still audited below.
    lo = float.fromhex("0x1.ae562cfd40000p+4")
    if int(gap.max())>=65536: raise ValueError("gap limit")
    rows = sizes(lo)
    trim_front(masks, runs, gap, rows, families, orders, inverse, w)
    print("post-trim", int(rows.sum()), file=sys.stderr, flush=True)
    if int(gap.max()) >= 65536:
        raise ValueError("class limit")
    return masks, runs, gap.astype(np.uint16), rows, families, orders, inverse


def trim_front(masks, runs, gap, size, families, orders, inverse, w):
    """Prefer an admitted alternative with identical future promises.

    An initial 101 with the same label at both occupied positions
    is interchangeable with 011. A double at slots 1 and 2 can lose
    slot 1 if also labelled like slot w-1. In both cases the exact
    shifts agree after trimming the redundant oldest contact.
    """
    index = MaskIndex(masks, w)
    old = int(size.sum())
    for r in range(2, len(families)):
        rows = np.flatnonzero(runs == r)
        if not len(rows):
            continue
        m = masks[rows]
        lookup = {p: i for i, p in enumerate(families[r - 1])}
        for kind in (0, 1, 2):
            if kind == 0:
                source = rows[(m & 13) == 5]
                target = (masks[source] | 2) & ~np.uint32(1)
                alt = np.array([lookup.get(p[1:], -1) if p[0] == p[1] else -1
                                for p in families[r]], np.int32)
                d = r - 1
            elif kind == 1:
                source = rows[((m & 6) == 6) & (m >> (w - 1) != 0)]
                target = masks[source] & ~np.uint32(2)
                alt = np.array([i if p[0] == p[-1] else -1
                                for i, p in enumerate(families[r])], np.int32)
                d = r
            else:
                source = rows[(m & 15) == 13]
                target = (masks[source] | 2) & ~np.uint32(5)
                alt = np.array([i if p[0] == p[1] else -1
                                for i, p in enumerate(families[r])], np.int32)
                d = r
            if not len(source):
                continue
            dest = index[target]
            if np.any(masks[dest] != target) or np.any(runs[dest] != d):
                raise ValueError("invalid alternate mask")
            # Only trim a group if every affected entry has an available
            # counterpart. Neither type of target can itself be trimmed.
            step = max(1, (1 << 18) // len(alt))
            reclaimed = np.zeros(len(source), np.int32)
            for a in range(0, len(source), step):
                key = slice(a, a+step)
                i, j = source[key], dest[key]
                span = int(size[i].max())
                rank = orders[r][gap[i], :span]
                translated = alt[rank]
                drop = (translated >= 0) & (np.arange(span) < size[i, None])
                place = inverse[d][gap[j, None], translated]
                missing = np.any(drop & (place >= size[j, None]), axis=1)
                reclaimed[key] = np.where(missing, 0, drop.sum(axis=1))
            size[source] -= reclaimed
            take = source[reclaimed > 0]
            if not len(take):
                continue
            groups, names = np.unique(gap[take], return_inverse=True)
            A = orders[r][groups]
            shuffle = np.argsort(alt[A] >= 0, axis=1, kind='stable')
            reduced = np.take_along_axis(A, shuffle, axis=1)
            ranks = np.empty_like(reduced)
            np.put_along_axis(ranks, reduced, np.broadcast_to(
                np.arange(reduced.shape[1], dtype=reduced.dtype), reduced.shape), axis=1)
            gap[take] = len(orders[r]) + names
            orders[r] = np.concatenate((orders[r], reduced))
            inverse[r] = np.concatenate((inverse[r], ranks))
    print("trim", old, old - int(size.sum()), int(gap.max()), file=sys.stderr, flush=True)


class MaskIndex:
    """Rank smooth masks from their upper bits and six compact lower tables."""

    def __init__(self, masks, w):
        self.k = w // 2
        self.low = (1 << self.k) - 1
        high = np.arange(1 << (w - self.k), dtype=np.int32)
        # Lower choices depend on the first zero, one or two marked
        # bits at the joint and on whether the newest bit is marked.
        kind = (high & 1) + ((high & 3) == 3) + 3 * (high >> (w - self.k - 1))
        self.section = kind << self.k
        self.start = np.searchsorted(masks, high.astype(np.uint32) << self.k).astype(np.int32)
        self.offset = np.zeros(6 << self.k, np.int32)
        for i in range(0, len(masks), 65536):
            m = masks[i:i+65536]
            h = m >> self.k
            self.offset[self.section[h] + (m & self.low)] = (
                np.arange(i, i+len(m), dtype=np.int32) - self.start[h]
            )
        for i in range(0, len(masks), 65536):
            m = masks[i:i+65536]
            if not np.array_equal(self[m], np.arange(i, i+len(m), dtype=np.int32)):
                raise ValueError("inconsistent mask index")

    def __getitem__(self, m):
        h = m >> self.k
        return self.start[h] + self.offset[self.section[h] + (m & self.low)]


# Occupied and vacant columns use the same storage scheme.
class Packed:
    """One group center, exceptions and a signed byte per destination ID."""

    def __init__(self, a, occupied):
        if a.dtype != np.int32 or a.ndim != 1 or not a.flags.owndata or not a.flags.c_contiguous:
            raise ValueError("column storage")
        n = len(a)
        self.n = n
        b = self.B = 32 if occupied else 64
        self.special = special = -128 + b
        g = (n + b - 1) // b
        self.center = np.empty(g, np.int32)
        # Work downwards. Once copied, a suffix of the literal column
        # can be released before allocating its encoded bytes and literals.
        # The caller has given up this raw array and no alias is retained.
        code = np.empty(n, np.int8)
        data = np.empty(n + b if n < 3000000 else (n * 27 // 100 if occupied else n // 8) + b, np.int32)
        cursor = len(data)
        chunk = 1 << 18
        for pos in range((n - 1) // chunk * chunk, -1, -chunk):
            length = len(a) - pos
            pad = np.pad(a[pos:], (0, -length % b), mode='edge').reshape(-1, b)
            if np.shares_memory(pad, a):
                raise ValueError("need independent chunk")
            a.resize((pos,), refcheck=False)
            index = slice(pos // b, pos // b + len(pad))
            ordered = np.sort(pad, axis=1)
            r = np.arange(len(pad))
            lo = np.count_nonzero(pad == 0, axis=1)
            # Center on a cluster of nonzero destinations. Zero has its own code.
            med = ordered[:, b // 2] - np.int32(b // 2)
            nonzero = pad != 0

            def hits(m):
                return np.count_nonzero(
                    nonzero & (pad > m[:, None] + special) & (pad <= m[:, None] + 127), axis=1
                )

            best = hits(med)
            for k in (0, 1, b // 8, b // 4, 3 * b // 8, b // 2, 5 * b // 8):
                t = ordered[r, np.minimum(b - 1, lo + k)] - (1 + special)
                h = hits(t)
                med = np.where(h > best, t, med)
                best = np.maximum(best, h)
            self.center[index] = med
            diff = pad - med[:, None]
            exception = ((diff <= special) | (diff > 127)) & nonzero
            diff[~nonzero] = special
            which = np.flatnonzero(exception)
            counts = np.sum(exception, axis=1, dtype=np.int32)
            base = np.cumsum(counts, dtype=np.int32) - counts
            cursor -= len(which)
            if cursor < 0:
                raise ValueError("exception storage")
            diff.ravel()[which] = np.arange(len(which)) - base[which // b] - 128
            data[cursor:cursor + len(which)] = pad.ravel()[which]
            code[pos:pos + length] = diff.ravel()[:length]
        self.code = code
        self.index()
        self.values = data[cursor:]
        total = len(self.values)
        self.storage = (self.center, self.code, self.values)
        print("packed", n, "group", b, "external", total, flush=True, file=sys.stderr)

    def index(self):
        """Exception starts are a cache of sums over the fixed signed bytes."""
        b = self.B
        groups = (self.n + b - 1) // b
        start = np.empty(groups, np.int32)
        start[0] = 0
        # Each group preceding another is complete. Count its exceptions.
        step = (1 << 18) // b
        for lo in range(0, groups - 1, step):
            hi = min(lo + step, groups - 1)
            code = self.code[lo*b:hi*b].reshape(-1, b)
            start[lo+1:hi+1] = np.count_nonzero(code < self.special, axis=1)
        np.cumsum(start, dtype=np.int32, out=start)
        start.setflags(write=False)
        self.start = start

    def decode(self, ids):
        block = ids // self.B
        code = self.code[ids].astype(np.int32)
        v = self.center[block] + code
        v[code == self.special] = 0
        t = np.flatnonzero(code < self.special)
        v[t] = self.values[self.start[block[t]] + (code[t] + 128)]
        return v

    # Two proposal routines. All proof checks use decode above.
    def prepare(self, sl, sparse=False):
        b = self.B
        u, v = sl.start, sl.stop
        if u % b or v % b:
            return self.decode(np.arange(u, v, dtype=np.int32))
        first, last = u // b, v // b
        code = self.code[sl].reshape(-1, b)
        which = np.flatnonzero(code < self.special).astype(np.uint16)
        zero = np.flatnonzero(code == self.special).astype(np.uint16)
        begin = int(self.start[first])
        return code, self.center[first:last, None], which, self.values[begin:begin + len(which)], zero

    def fast(self, part):
        if not isinstance(part, tuple):
            return part
        code, mid, exceptions, values, zero = part
        a = np.add(mid, code, dtype=np.int32).ravel()
        a[zero] = 0
        a[exceptions] = values
        return a


class PairGraph:
    """The logical graph has two columns of signed int32 IDs."""
    def __init__(self, vacant, occupied):
        self.e = vacant
        self.d = occupied
        self.shape = (2, self.d.n)
        self.dtype = np.dtype(np.int32)
        self.storage = (*self.d.storage, *self.e.storage)
        if self.d.n != self.e.n:
            raise ValueError("column length")

    def setflags(self, write):
        for x in self.storage:
            x.setflags(write=write)

    def __getitem__(self, key):
        row, ids = key
        if row not in (0, 1):
            raise IndexError("choice")
        if np.isscalar(ids):
            return self[row, np.array([ids], np.int32)][0]
        if isinstance(ids, slice):
            ids = np.arange(*ids.indices(self.shape[1]), dtype=np.int32)
        return (self.e if row == 0 else self.d).decode(ids)


def graph_digest(s):
    h = hashlib.sha256()
    # Only the primary packed columns enter this diagnostic. The
    # exception directory is reproducible from their bytes.
    for x in s.storage:
        h.update(memoryview(x).cast("B"))
    print("graph", h.hexdigest(), file=sys.stderr, flush=True)


def make_graph(cat, w, existing=None, value=None, require_exact=False):
    preliminary = value is None and not require_exact
    masks, runs, gap, size, families, orders, inverse = cat
    dicts = [{p: i for i, p in enumerate(ps)} for ps in families]
    n = int(size.sum())
    if n >= 2**31:
        raise ValueError("ID overflow")
    mem = np.empty((2, len(masks)), np.int32)
    offsets, local = mem
    offsets[0] = 0
    np.cumsum(size[:-1], out=offsets[1:])
    index = MaskIndex(masks, w)
    s = np.zeros((2,n),np.int32) if require_exact else None
    # A repeated label may be split, retaining every contact position.
    # Losing a connection is sound when the stricter state still allows
    # completion. Store independent alternatives only once per partition.
    split = {}
    def refinements(dr):
        if dr not in split:
            rows = []
            for p in families[dr]:
                choices = {}
                for cut, lab in enumerate(p):
                    if p.count(lab) > 1:
                        word = canon(p[:cut] + (0,) + p[cut+1:])
                        if word in dicts[dr]:
                            choices[dicts[dr][word]] = True
                rows.append(list(choices))
            span = max(map(len, rows))
            tab = np.full((len(rows), span), -1, np.int32)
            for j, row in enumerate(rows):
                tab[j, :len(row)] = row
            split[dr] = tab
        return split[dr]
    duplicates={}
    def doubled(dr,cut):
        if (dr,cut) not in duplicates:
            duplicates[dr,cut]=np.array([dicts[dr+1].get(p[:cut+1]+p[cut:],-1)
                                             for p in families[dr]],np.int32)
        return duplicates[dr,cut]
    for q in (0, 1):
        output = s[q] if require_exact else np.zeros(n,np.int32)
        for r in range(1, len(families)):
            rows = np.flatnonzero(runs == r)
            m = masks[rows]
            sig = (m & 7) | ((m >> (w - 2)) << 3)
            for cls in np.unique(sig):
                group = rows[sig == cls]
                group = group[np.argsort(size[group], kind="stable")]
                # Only compute transition templates used in some source mask.
                used = np.zeros(len(families[r]), bool)
                limits = np.zeros(len(orders[r]), np.int32)
                np.maximum.at(limits, gap[group], size[group])
                for g in np.flatnonzero(limits):
                    used[orders[r][g, : limits[g]]] = True
                use = np.flatnonzero(used)
                words = transitions(int(masks[group[0]]), w, [families[r][j] for j in use], q)
                dr = next((len(p) for p in words if p is not None), 0)
                if not dr:
                    continue
                valid = np.zeros(len(used), bool)
                valid[use] = [p is not None for p in words]
                acts = []
                joinable=np.array([sum(int(z==y)<<j for j,(z,y) in enumerate(zip(p,p[1:]))) for p in families[dr]],np.uint32)
                if dr >= 2:
                    seam = np.array([p[0] == p[-1] for p in families[dr]], bool)
                for cut, rank in options(words, dicts, dr):
                    rr = np.full(len(used), -1, np.int32)
                    rr[use] = np.where(rank < 2**30, rank, -1)
                    acts.append((cut, rr))
                    if require_exact:
                        break
                a = 0
                for b in np.searchsorted(size[group], 2 ** np.arange(18), side="right"):
                    ixgroup = group[a:b]
                    a = b
                    if not len(ixgroup):
                        continue
                    span = int(size[ixgroup[-1]])
                    col = np.arange(span, dtype=np.int32)
                    chunk = max(1, 49152 // span)
                    for i in range(0, len(ixgroup), chunk):
                        ix = ixgroup[i : i + chunk]
                        active = col < size[ix, None]
                        dm = dest_masks(masks[ix], w, q)
                        base = index[dm]
                        src = orders[r][gap[ix], :span]

                        def candidate(target, rank, runs_out):
                            loc = inverse[runs_out][gap[target, None], rank]
                            return offsets[target, None] + loc, (rank >= 0) & (
                                loc < size[target, None]
                            )

                        exact = acts[0][1][src]
                        dest, fit = candidate(base, exact, dr)
                        dest = np.where(fit, dest, 0)
                        missing = (~fit) & active & valid[src]
                        ids = offsets[ix, None] + col
                        if require_exact and missing.any():
                            raise ValueError("missing exact template in full catalogue")
                        if missing.any():
                            miss_rows, miss_columns = np.nonzero(missing)
                            source = src[miss_rows, miss_columns]
                            masks_missing = dm[miss_rows]
                            base_missing = base[miss_rows]
                            exact_missing = exact[miss_rows, miss_columns]
                            unresolved = np.ones(len(miss_rows), dtype=bool)
                            winner_values = None
                            winners = offsets[base_missing].copy()
                            if value is not None:
                                winner_values = value[winners]

                            def offer(take, mask, rank, runs_out):
                                ix = np.flatnonzero(take & unresolved & (rank >= 0))
                                if not len(ix):
                                    return
                                target = index[mask[ix]]
                                loc = inverse[runs_out][gap[target],rank[ix]]
                                ok = loc < size[target]
                                ids = ix[ok]
                                cand = offsets[target[ok]]+loc[ok]
                                if value is not None:
                                    cost = value[cand]
                                    better = cost>winner_values[ids]
                                    ids = ids[better]
                                    cand = cand[better]
                                    winner_values[ids]=cost[better]
                                else:
                                    unresolved[ids]=False
                                winners[ids]=cand

                            st = masks_missing & ~(masks_missing << 1)
                            for _ in range(dr):
                                if value is None and not unresolved.any():
                                    break
                                bit = st & -st
                                st &= st - np.uint32(1)
                                dbl = (masks_missing & (bit << 1)) != 0
                                if not dbl.any(): continue
                                # Only double runs keep the same gap-class dimension.
                                for drop in (bit, bit << 1):
                                    offer(dbl, masks_missing & ~drop, exact_missing, dr)
                            st = masks_missing & ~(masks_missing << 1)
                            for cut, rank in acts[1:]:
                                if value is None and not unresolved.any():
                                    break
                                bit = st & -st
                                st &= st - np.uint32(1)
                                offer(True, masks_missing & ~(bit | (bit << 1)), rank[source], dr-1)
                            if value is not None and dr >= 3:
                                # The first fallback has singleton labels already.
                                # For a partial split, keep every other equality.
                                tab = refinements(dr)
                                to_try = np.flatnonzero(exact_missing >= 0)
                                for split_col in range(tab.shape[1]):
                                    rank_s = tab[exact_missing[to_try], split_col]
                                    ok = rank_s >= 0
                                    to_try = to_try[ok]
                                    if not len(to_try):
                                        break
                                    mask_index = base_missing[to_try]
                                    pos = inverse[dr][gap[mask_index], rank_s[ok]]
                                    admitted = pos < size[mask_index]
                                    k0 = to_try[admitted]
                                    candidate_id = (offsets[mask_index] + pos)[admitted]
                                    val = value[candidate_id]
                                    better = val > winner_values[k0]
                                    winners[k0[better]] = candidate_id[better]
                                    winner_values[k0[better]] = val[better]
                            if dr>=2 and EXTRA and not preliminary:
                                priority=np.zeros(len(winners),bool)
                                # If the two run labels agree, the site in the intervening
                                # gap can represent the same connection at both future ports.
                                jmask = np.where(exact_missing<0,0,joinable[exact_missing])
                                st = masks_missing & ~(masks_missing << 1)
                                joint=masks_missing.copy()
                                for cut in range(dr-1):
                                    first=st & -st
                                    st &= st - np.uint32(1)
                                    ends=np.where(masks_missing & (first<<1),first<<1,first)
                                    mid=ends<<1
                                    following=mid<<1
                                    possible=((jmask>>cut)&1!=0)&((st&following)!=0)
                                    if not possible.any():continue
                                    lo=ends!=first
                                    hi=(masks_missing&(following<<1))!=0
                                    def route(m,op,rank,dim,complete=False):
                                        if not complete and value is None:
                                            return
                                        ok=possible&op&((m&3)!=3)
                                        locs = np.flatnonzero(ok)
                                        if not len(locs):
                                            return
                                        ix = index[m[locs]]
                                        ok_r = (masks[ix] == m[locs]) & (runs[ix] == dim)
                                        if not ok_r.all():
                                            locs = locs[ok_r]; ix = ix[ok_r]
                                            if not len(locs): return
                                        ranks = rank[locs]
                                        pos = inverse[dim][gap[ix], ranks]
                                        accept = (ranks>=0)&(pos<size[ix])
                                        if not accept.any():
                                            return
                                        locs = locs[accept]
                                        ids2 = (offsets[ix]+pos)[accept]
                                        if value is None:
                                            winners[locs] = ids2
                                        else:
                                            val = value[ids2]
                                            best = val>winner_values[locs]
                                            if complete:
                                                best |= ~priority[locs]
                                                priority[locs]=True
                                            else:
                                                best &= ~priority[locs]
                                            winners[locs[best]] = ids2[best]
                                            winner_values[locs[best]] = val[best]
                                    if MULTI&1:
                                        movable=possible&~hi&((joint&(ends>>1))!=0)
                                        joint=np.where(movable,(joint|mid)&~ends,joint)
                                    if MULTI&2 and dr+1<len(families) and np.any(possible&lo&hi):
                                        dup=doubled(dr,cut)[exact_missing]
                                        route((masks_missing|mid)&~(ends|following),lo&hi,dup,dr+1,True)
                                    shortened=acts[1+cut][1][source]
                                    if EXTRA&1:
                                        route((masks_missing|mid)&~ends,~lo&~hi,shortened,dr-1)
                                        route((masks_missing|mid)&~following,~lo&~hi,shortened,dr-1)
                                    if EXTRA&2:
                                        route((masks_missing|mid)&~ends,lo&~hi,exact_missing,dr,True)
                                        route((masks_missing|mid)&~following,~lo&hi,exact_missing,dr,True)
                                    if EXTRA&4:
                                        route((masks_missing|mid)&~(ends|following),lo^hi,exact_missing,dr)
                                        route((masks_missing|mid)&~(ends|following),~lo&~hi,shortened,dr-1)
                                    if MULTI&1:
                                        s_op=possible&~hi&((masks_missing&(ends>>1))!=0)
                                        single_m=(masks_missing|mid)&~ends
                                        route(single_m,s_op,exact_missing,dr,True)
                                if MULTI&1 and np.any(joint!=masks_missing):
                                    possible=joint!=masks_missing
                                    route(joint,possible,exact_missing,dr,True)
                            if dr>=2:
                                base_list = [masks_missing]
                                if MULTI&1 and EXTRA and not preliminary and np.any(joint!=masks_missing):
                                    base_list.append(joint)
                                for cur_m in base_list:
                                    seam_ok = ((cur_m & 6) == 6) & (cur_m >> (w-1) != 0)
                                    seam_ok &= (exact_missing >= 0) & seam[exact_missing]
                                    if cur_m is not masks_missing:
                                        seam_ok &= (cur_m != masks_missing)
                                    pick = np.flatnonzero(seam_ok)
                                    if len(pick):
                                        alt = index[cur_m[pick] & ~np.uint32(2)]
                                        rank_at = inverse[dr][gap[alt], exact_missing[pick]]
                                        fit_at = rank_at < size[alt]
                                        winners[pick[fit_at]] = (offsets[alt] + rank_at)[fit_at]
                                    ab=(cur_m&5)==5
                                    ab&=(exact_missing>=0)&((joinable[exact_missing]&1)!=0)
                                    if cur_m is not masks_missing:
                                        ab &= (cur_m != masks_missing)
                                    hi=(cur_m&8)!=0
                                    for test,rank2,dim,mask in (
                                        (ab&~hi,acts[1][1][source],dr-1,(cur_m|2)&~np.uint32(1)),
                                        (ab&hi,exact_missing,dr,(cur_m|2)&~np.uint32(5))):
                                        ids2=np.flatnonzero(test&(rank2>=0))
                                        if not len(ids2):continue
                                        base2=index[mask[ids2]]
                                        pos2=inverse[dim][gap[base2],rank2[ids2]]
                                        fit2=pos2<size[base2]
                                        winners[ids2[fit2]]=(offsets[base2]+pos2)[fit2]
                            dest[miss_rows, miss_columns] = winners
                        output[ids[active]] = dest[active]
        if not require_exact:
            if q==0:
                vacant = Packed(output, False)
                del output
            else:
                seed_id = int(offsets[index[1 << (w - 1)]])
                del inverse, split, dicts, index
                s = PairGraph(vacant, Packed(output, True))
    if preliminary:
        cuts = np.append(offsets[np.searchsorted(masks, [1 << j for j in range(w)])], n)
        return None, s, seed_id, cuts
    codes = []
    ptr = 0
    for r, ps in enumerate(families):
        rows = np.flatnonzero(runs == r)
        cp = np.array([sum(v << (4 * j) for j, v in enumerate(p)) for p in ps], np.uint64)
        sorted_rows = rows[np.argsort(gap[rows], kind="stable")]
        for ix in np.split(sorted_rows, np.flatnonzero(np.diff(gap[sorted_rows])) + 1):
            if not len(ix):
                continue
            g = gap[ix[0]]
            order = orders[r][g, : size[ix].max()]
            local[ix] = ptr - offsets[ix]
            ptr += len(order)
            codes.append(cp[order])
    cuts = np.append(offsets[np.searchsorted(masks, [1 << j for j in range(w)])], n)
    if require_exact:
        seed_id = int(offsets[index[1 << (w - 1)]])
    return (
        (masks, offsets, local, np.concatenate(codes)),
        s,
        seed_id,
        cuts,
    )


# In-place sweeps produce a vector proposal.
def iterate(s, seed, cuts, iters, initial, late=None):
    n = s.shape[1]
    x = initial
    if not (x.shape == (n,) and x.dtype == np.float32):
        raise ValueError("invalid initial vector")
    multiplier = np.float32(1.0 / 5.0891)
    groups = []
    for a, b in pairwise(cuts):
        i = int(a)
        while i < b:
            j = min((i // 65536 + 1) * 65536, int(b))
            sl = slice(i, j)
            groups.append((sl, s.e.prepare(sl), s.d.prepare(sl)))
            i = j
    s.e.start = s.d.start = None
    ranks = x.view(np.uint16)[:n]
    for j in range(n, 0, -65536):
        sl = slice(max(j-65536, 0), j)
        data = ranks[sl].astype(np.uint32)
        x[sl] = ((data << 13) + (84 << 23)).view(np.float32)
    x[0]=0
    first = np.empty(65536,np.float32)
    second = np.empty_like(first)
    for k in range(iters):
        previous = float(x[seed])
        v = multiplier
        for sl, ev, oc in groups:
            count = sl.stop - sl.start
            d, y = first[:count], second[:count]
            x.take(s.d.fast(oc), out=d, mode="clip")
            d *= v
            x.take(s.e.fast(ev), out=y, mode="clip")
            np.add(d, y, out=x[sl])
        current = float(x[seed])
        if k >= 24:
            # Seed feedback is only a numerical proposal.
            multiplier = np.float32(float(v) * (0.25 + 0.75 * previous / current))
        if k % 10 == 9 or k >= iters - 8:
            print("step", k, "rate", 1/float(multiplier), "seed", current, flush=True, file=sys.stderr)
        if k%16==15 or k==iters-1 or (late is not None and k == 23):
            _,e=math.frexp(float(x[seed]))
            x*=math.ldexp(1.,-e)
            if late is not None and k == 23:
                late_adjust(x, late)
    return x



def geometry(m, r, w):
    """Integer mask features for the search score."""
    first = m & ~(m << 1)
    start = np.empty((len(m), r), np.int16)
    double = np.empty_like(start)
    for j in range(r):
        bit = first & -first
        first ^= bit
        start[:, j] = np.bitwise_count(bit - np.uint32(1))
        double[:, j] = (m & (bit << 1)) != 0
    gap = start[:, 1:] - start[:, :-1] - 1 - double[:, :-1]
    lo = start[:, 0]
    hi = w - 1 - start[:, -1] - double[:, -1]
    seam = lo + hi
    return np.column_stack((
        np.ones(len(m), np.int16),
        lo, lo == 0, lo == 1, lo <= 3, np.minimum(lo, 7),
        hi, hi == 0, hi == 1, hi <= 3, np.minimum(hi, 7),
        seam <= 2, seam <= 4, np.minimum(seam, 9),
        double, gap - 1, gap == 1, gap == 2, np.minimum(gap, 5),
    )).astype(np.float64)


def grouping(ps):
    """Block count, isolated runs and occupied pairs in the partition."""
    p = np.asarray(ps, np.int16)
    r = p.shape[1]
    k = p.max(axis=1)
    same = p[:, :, None] == p[:, None, :]
    if r > 9:
        isolated = same.sum(axis=2) == 1
        return np.column_stack((
            np.ones(len(p), np.int16), k, k**2,
            isolated[:, 0], isolated[:, -1], isolated.sum(axis=1),
            p[:, 0] == p[:, -1], (p[:, 1:] == p[:, :-1]).sum(axis=1),
        )).astype(np.float64)
    u, v = np.triu_indices(r, 1)
    return np.column_stack((
        np.ones(len(p), np.int16),
        k[:, None] == np.arange(2, r+1),
        same.sum(axis=2) == 1, same[:, u, v],
    )).astype(np.float64)


# Fixed integer coefficients for the numerical proposal, grouped by
# run count. Each tuple is read in row-major order by provisional.
FIT = (None,
    # 1 run, 15 mask features by 2 partition features.
    (
        73,73,
        -381,-381,
        -5092,-5092,
        -1053,-1053,
        -214,-214,
        99,99,
        -410,-410,
        2507,2507,
        285,285,
        57,57,
        -47,-47,
        0,0,
        0,0,
        660,660,
        2624,2624,
    ),
    # 2 runs, 20 mask features by 5 partition features.
    (
        261,102,102,102,158,
        55,275,275,275,-220,
        -4295,-2038,-2038,-2038,-2257,
        -805,-359,-359,-359,-446,
        -203,-105,-105,-105,-97,
        87,71,71,71,17,
        33,330,330,330,-296,
        2561,1040,1040,1040,1521,
        295,73,73,73,222,
        66,-58,-58,-58,124,
        -68,-116,-116,-116,47,
        -105,1967,1967,1967,-2072,
        -215,52,52,52,-266,
        -253,-1502,-1502,-1502,1249,
        2970,923,923,923,2046,
        2953,878,878,878,2075,
        -18,-54,-54,-54,36,
        -671,732,732,732,-1404,
        -245,-42,-42,-42,-203,
        -96,-1504,-1504,-1504,1408,
    ),
    # 3 runs, 25 mask features by 9 partition features.
    (
        241,56,-16,15,-22,15,232,194,232,
        -130,-396,-106,-58,-594,-62,417,-116,421,
        -3328,-2236,-1157,-2988,-391,-2328,-1106,831,-1766,
        -533,-182,-223,-407,-117,-328,-233,-22,-312,
        -81,81,-59,-79,18,-35,-79,-26,-123,
        113,122,47,93,78,92,-11,-26,-10,
        -113,-354,-63,48,-632,41,408,-265,415,
        2429,1950,794,1984,275,2073,963,-835,875,
        293,251,101,176,131,246,87,-29,16,
        129,154,26,42,126,64,-13,50,-35,
        -6,59,-42,-75,68,-60,-41,87,-56,
        1776,3061,1123,3935,-1116,3612,80,-4648,402,
        705,1124,459,1114,337,1052,-287,-1002,-224,
        -225,219,-637,-1356,1015,-1352,-521,1846,-526,
        1925,782,219,539,392,509,1213,1096,1243,
        1841,879,67,331,369,379,1207,1197,1159,
        1892,742,214,513,383,487,1209,1105,1235,
        -180,-202,-357,-537,-200,-536,199,535,199,
        -178,-270,-307,-515,-179,-498,208,528,192,
        593,2230,-45,1185,1521,-613,-2159,-25,-361,
        577,2198,-23,-569,1478,1221,-355,-98,-2144,
        121,704,-159,17,150,60,-205,-114,-248,
        122,706,-149,131,98,29,-256,-188,-154,
        -717,-744,-804,-2381,-2134,1360,2995,-499,-746,
        -702,-656,-849,1353,-2177,-2378,-726,-525,3004,
    ),
    # 4 runs, 30 mask features by 14 partition features.
    (
        262,71,-13,-73,-188,-169,-223,-159,237,155,325,213,223,215,
        -1101,-245,-577,-514,-113,-423,-482,-93,705,133,196,471,234,698,
        -6816,-1142,-1933,-2560,-1208,1199,-844,187,0,-209,3261,-420,656,-1141,
        -738,-5,-52,-385,-314,288,189,-277,-5,166,-691,225,109,-109,
        45,50,55,16,80,-179,558,-339,-145,479,-747,274,-361,142,
        317,5,103,158,67,30,49,-13,24,64,-390,83,-66,3,
        -994,-263,-522,-429,-52,-429,-434,15,720,59,-100,522,134,792,
        6108,1031,1969,2279,283,-344,238,521,515,-250,-4864,496,-369,1115,
        474,116,192,178,298,-59,88,201,164,-111,-286,97,-222,140,
        -67,143,72,-86,350,57,102,214,225,-19,-2,41,-233,100,
        162,65,68,34,-35,26,-46,-63,29,27,-238,-4,62,-98,
        6005,850,2207,2708,792,240,-263,688,843,-337,-10027,425,-59,721,
        1495,-47,492,919,941,-13,-431,852,469,-383,-1900,-366,-179,232,
        -146,320,107,-494,-1243,460,565,-1178,-879,443,1235,193,422,-772,
        2486,427,556,424,-594,-639,289,-521,346,658,630,783,400,796,
        2362,586,481,314,-935,-491,-672,392,337,185,1050,412,816,812,
        2128,583,560,140,591,-229,-832,-812,1085,768,1198,409,399,-20,
        2738,407,490,610,-659,-99,-700,-547,631,237,670,587,711,431,
        -897,-12,-378,-697,-975,-466,-90,-357,-210,328,693,481,524,580,
        -808,-70,-411,-592,-417,-325,-691,-512,398,298,973,21,487,106,
        -932,-62,-440,-640,-415,-105,-623,-591,499,276,856,357,528,-114,
        4245,1443,2098,1026,-2515,-579,1019,979,-9307,218,-201,742,1034,1172,
        4516,1521,2166,1112,186,-539,-1108,154,-67,571,504,-8176,895,-308,
        4541,1173,2181,1294,1132,834,-977,-2005,1249,971,-47,315,157,-9306,
        1518,468,645,393,-994,-209,261,126,-2599,80,-312,203,294,312,
        1506,555,788,261,75,-162,-472,-168,-141,378,8,-2292,386,-386,
        1817,341,779,537,455,-72,-352,-1072,362,620,-285,-90,-146,-2790,
        -960,-41,-496,-662,-2053,-1170,-249,771,2709,207,-535,-1009,257,160,
        -2151,484,-240,-1651,930,-1184,-1056,987,-1089,992,537,2537,978,-923,
        -749,-72,-376,-600,905,-345,-1143,-2226,265,509,-684,-1041,2,2572,
    ),
    # 5 runs, 35 mask features by 20 partition features.
    (
        1207,-627,-1517,-2418,-3213,-99,-47,-19,-3,12,141,98,45,350,218,80,83,205,59,222,
        -1137,-486,-1528,-2338,-2682,-51,-222,-416,-203,129,702,151,29,-28,655,138,89,534,111,776,
        -7080,-167,-51,251,769,-1837,600,-508,-826,-692,-266,-303,517,2998,221,283,429,-442,-97,-480,
        2189,-986,-1510,-1947,-2760,-438,342,386,47,-313,-304,-187,-7,-1983,74,-108,-70,-160,-68,-456,
        3113,-1344,-2024,-2455,-3494,148,297,373,116,-70,-210,-243,-153,-1513,-135,-265,-161,-106,-268,-425,
        1732,-882,-1200,-1572,-2083,247,353,268,39,119,37,-150,-158,-687,-9,-118,-214,-38,-174,-141,
        -905,-681,-1723,-2679,-3335,272,-206,-221,-84,313,718,219,-86,-396,606,100,-92,567,204,858,
        7211,652,1717,2730,2845,579,-420,-115,-103,792,843,-39,-570,-6504,229,-291,-459,405,316,990,
        483,-76,37,272,256,340,-66,100,-159,562,213,5,-328,-361,130,-238,-273,24,171,262,
        1794,-1169,-1682,-2204,-3032,766,147,416,90,523,176,-274,-281,-247,-173,-476,-394,20,-49,-90,
        1592,-605,-849,-1020,-1103,-82,165,-2,-115,4,23,-246,-115,-575,-53,-151,-100,-86,-184,-186,
        4953,593,2488,4400,5870,1303,-329,-1339,-784,397,1232,235,-278,-8562,-33,241,-518,-277,151,903,
        1252,-736,-823,-443,286,1306,34,-510,-230,818,690,-181,-367,-665,-176,-206,-507,-255,-281,327,
        2872,-1312,-2520,-3737,-5324,-626,304,695,486,-668,-1252,-172,233,1210,-597,-79,261,-520,-163,-1180,
        2697,-312,-1075,-2208,-3222,-654,-400,353,246,-127,58,136,187,876,473,215,442,849,291,621,
        4573,-1365,-2962,-4726,-6382,-361,-336,16,476,523,-73,193,-145,737,243,-132,161,355,6,635,
        4195,-1279,-2778,-4587,-6343,359,-102,-58,-91,503,187,182,87,1105,268,125,7,306,-43,189,
        2614,-318,-1397,-2620,-3902,351,265,-101,-196,-632,810,276,403,906,506,330,94,450,42,193,
        3819,-876,-2348,-3847,-5192,-302,232,359,-65,-52,205,154,110,643,572,94,207,393,96,326,
        509,-931,-2337,-3738,-5041,-637,-159,20,56,-185,-430,131,34,473,275,195,345,282,163,286,
        1741,-1697,-3578,-5239,-6791,-200,-30,-90,190,-23,-43,29,32,511,-273,137,-60,57,-15,146,
        1500,-1485,-3254,-4845,-6182,-178,134,-206,-203,-97,153,72,-45,623,65,129,80,-408,39,9,
        907,-1234,-2810,-4285,-5544,-286,21,20,-185,-156,102,131,165,497,315,22,140,92,107,-263,
        5099,1277,3291,4665,4195,-1542,-1324,-333,22,-768,-9809,41,476,-85,-109,288,689,672,200,404,
        6908,58,1069,1704,1251,-447,-682,-327,-245,-190,-289,-307,209,6,-9172,-265,383,44,302,129,
        7575,-54,774,1180,994,409,-295,-430,-851,-1028,143,565,340,-140,-107,-311,105,-9032,-494,-770,
        5172,931,2263,2837,2583,73,770,-249,-479,-1046,700,-27,611,-39,309,832,-120,-67,-121,-9355,
        3071,-440,-295,-197,-1139,-88,-462,-38,264,-52,-3233,44,-48,-58,-343,-190,131,125,-164,92,
        2506,-206,-67,30,-368,89,-43,126,-14,-83,65,-158,-3,-21,-2771,-151,-59,-32,143,-45,
        3590,-685,-849,-959,-1282,57,-18,95,-20,-228,-286,30,-48,-326,-22,-219,81,-2815,-246,-268,
        2537,-207,-200,-364,-926,329,388,-52,55,81,165,-301,242,25,-124,163,-156,-132,-46,-2987,
        3056,-2100,-3910,-5721,-7644,-1317,-617,538,911,858,1497,155,-362,-923,-1229,-497,-149,-326,-287,-214,
        2418,-1564,-3197,-5153,-7375,786,-607,-463,343,1069,-1398,516,-108,-145,1530,127,157,-1299,-575,-449,
        2082,-1347,-2708,-4395,-6323,1002,274,-547,-679,467,-446,-503,152,-298,-1139,225,-5,1630,580,-1443,
        3188,-1951,-3616,-5358,-7184,888,952,316,-479,-1366,-133,-341,22,-1037,-573,-111,-506,-1250,183,1384,
    ),
    # 6 runs, 40 mask features by 27 partition features.
    (
        1160,-641,-1829,-3299,-4730,-6010,-347,-91,-237,-90,53,-252,298,123,46,180,302,319,223,126,250,246,126,36,431,91,351,
        -3064,-163,-1186,-2467,-3657,-4566,-90,-19,-195,436,331,481,1173,-103,215,-87,-863,1001,128,198,67,1098,-100,-37,1303,149,1416,
        -3630,-1338,-2215,-2431,-2644,-2353,-995,473,-67,-102,-741,348,-516,-200,-244,81,2728,-314,138,-14,317,-317,-25,-232,-1102,298,-909,
        3634,-988,-1388,-1489,-1542,-2189,28,-225,-147,-85,-232,570,-404,106,-253,-103,-2592,-538,176,-50,-12,-373,9,-73,-750,240,-250,
        3319,-998,-1965,-2224,-2448,-2216,690,146,291,127,-189,739,225,-140,-204,-513,-1278,-133,-215,-56,-463,-138,-18,-81,-557,165,-249,
        2360,-795,-1025,-764,-773,-299,87,-137,-122,-563,-408,-51,-77,47,-266,48,-418,-130,-48,-189,-107,-315,312,51,-608,101,-477,
        -3516,55,-550,-1261,-2141,-2385,292,-26,-510,-467,164,178,1640,-19,80,330,-1082,1164,146,137,4,771,159,234,1141,-2,1223,
        7055,239,978,1778,2413,1945,818,-52,1036,445,91,1701,688,189,-141,-1182,-8135,668,35,-135,-748,1021,-90,115,541,-180,1605,
        -657,-68,82,165,142,131,633,-188,775,194,77,917,84,53,-185,-732,244,447,-94,-106,-599,569,46,115,225,-180,630,
        2619,-1378,-2060,-2555,-2856,-3856,552,234,125,361,37,1123,-150,-261,165,-928,-489,-260,-72,-327,-193,-101,-324,-129,-5,-239,347,
        3612,-1269,-1926,-2362,-2791,-3655,-409,-156,359,540,-136,365,-781,-113,-33,-591,-948,-383,-57,-202,-81,-9,3,-193,-345,82,-156,
        7761,-551,820,2837,5093,6857,995,-792,-1525,-1670,-1486,-211,675,379,42,-299,-8396,-398,112,-407,-240,-916,230,-124,-815,781,242,
        -27,-962,-1204,-1088,-896,-574,1360,86,-471,-293,-245,344,994,29,34,-152,875,-45,-291,-365,-398,-168,-426,36,-58,39,208,
        3212,-1317,-2471,-3743,-4749,-6307,-440,353,390,316,180,-972,-1160,-21,-40,325,2263,-751,-3,70,354,-685,-252,-58,-628,-239,-1321,
        3667,-616,-1876,-3742,-5574,-7214,-1252,-395,17,6,241,-381,-163,163,-65,160,641,231,165,298,486,464,106,62,598,150,500,
        4918,-1251,-2980,-5313,-7590,-9646,-759,-545,-482,317,416,-35,-214,222,-87,31,492,52,173,36,444,6,163,-8,499,171,377,
        4200,-908,-2593,-4705,-6864,-8829,19,-354,-711,-515,535,-166,158,253,-35,265,830,127,377,177,239,-95,287,-194,210,-23,419,
        3960,-870,-2376,-4401,-6575,-8548,-152,14,-246,-690,-218,-187,265,264,-13,218,681,188,243,233,477,77,364,111,239,68,15,
        2859,-472,-1675,-3566,-5435,-6846,39,-94,-55,-108,-646,-902,435,438,90,357,719,371,356,-36,377,452,198,11,464,182,49,
        5190,-1377,-3418,-5705,-8036,-9982,-286,115,111,76,212,-946,160,128,-34,355,303,297,175,214,24,127,132,-15,294,-78,72,
        -416,-475,-1768,-3156,-4487,-5653,-689,-115,-277,-115,2,-604,-354,277,58,265,404,341,291,266,532,320,175,69,491,166,275,
        -5,-901,-2354,-3864,-5160,-6732,-512,9,-290,-178,61,-332,354,35,127,131,686,-129,358,158,174,150,147,104,402,107,379,
        -438,-807,-2089,-3619,-4994,-6579,-582,79,-420,-64,67,-243,353,63,30,275,622,430,354,193,315,-212,44,40,530,125,457,
        28,-830,-2258,-3849,-5213,-6538,-589,-38,-345,-57,-108,-317,370,19,152,126,613,279,285,31,308,263,55,149,-46,158,278,
        24,-1000,-2316,-3840,-5218,-6627,-640,1,-157,1,-257,-323,293,102,178,271,487,428,291,-10,301,272,163,14,340,195,-201,
        10466,-1065,-575,132,593,203,-286,-773,164,445,-528,-483,-10529,-1075,379,207,-504,-160,-60,-153,-464,75,-336,783,-108,42,-639,
        10318,-1062,-557,-156,344,662,-465,-607,-109,-188,-742,-39,-531,-837,490,-44,-295,-9274,-1111,-236,-45,-91,59,187,-548,147,-363,
        8794,-652,-204,122,489,540,643,78,386,-520,-761,-99,69,106,-214,178,434,103,-1033,142,-72,-8584,-642,-151,-540,131,-697,
        8652,-827,-382,212,448,-109,211,366,180,-563,-406,-245,220,352,-214,-190,172,26,-234,205,-470,-160,-572,192,-8804,-773,-201,
        8441,-187,227,921,1148,786,-36,-133,51,-190,-179,-128,-415,-7,331,-322,-371,-157,-33,-8,-37,6,198,-221,-283,-844,-8421,
        2447,-85,80,526,764,831,411,205,124,39,-165,-199,-2879,-477,127,64,40,339,-105,154,-248,64,-235,368,29,-83,-178,
        3654,-604,-658,-732,-686,-624,250,144,492,-48,-303,-282,137,-235,-34,25,-93,-2765,-522,-105,-348,154,153,-10,-270,-44,-493,
        2735,-333,-541,-595,-461,-752,216,102,921,212,-2,-46,-117,72,-73,-53,133,398,-472,-275,-115,-2505,1,-179,133,-161,-173,
        3543,-840,-1168,-1019,-962,-1350,66,8,344,308,227,-93,-73,15,3,-177,19,-37,-263,22,-430,238,-119,-236,-2866,-320,94,
        3069,-406,-771,-751,-1011,-1352,220,231,263,70,269,594,-226,-174,-147,-167,91,-10,-70,-17,83,-38,68,-176,-51,-363,-2772,
        3684,-2223,-3852,-5596,-7457,-9482,-1258,-595,685,1044,750,943,1246,-105,-48,-467,-702,-994,-410,-335,-164,-202,-396,199,-173,-231,-190,
        4295,-2084,-3856,-5789,-7959,-9924,627,-705,-317,793,779,915,-1575,477,106,-59,-430,1214,-14,-155,-142,-952,-542,-415,-377,-396,-407,
        4033,-1745,-3511,-5231,-7070,-8756,1143,420,-263,-622,391,646,-409,-504,93,-165,-67,-1281,121,-18,-244,1287,481,33,-1344,-614,-717,
        4398,-2216,-4024,-5794,-7871,-10057,1152,907,861,-631,-488,495,-333,-74,-466,-233,-221,-306,-635,63,-447,-1185,378,-87,1122,303,-1416,
        3526,-1592,-3304,-4827,-6554,-8321,885,641,660,438,-159,-879,-418,-196,-94,186,-900,-400,-302,16,-392,-291,-447,-110,-981,126,1370,
    ),
    # 7 runs, 45 mask features by 35 partition features.
    (
        -151,-384,-1866,-3831,-5726,-7537,-9961,-253,-404,-115,-333,-343,-102,-776,671,509,-3,53,735,122,621,357,180,-20,274,726,380,221,-26,435,474,268,586,107,150,
        -6286,-668,-1015,-1742,-2076,-2792,-3049,393,76,-79,66,-200,20,1293,2019,64,58,-289,1,-1811,1794,363,533,-114,35,2039,333,47,78,1453,103,484,1785,-450,2132,
        978,-1960,-3101,-3781,-4079,-3845,-5243,-857,-650,577,29,-361,-546,204,-2160,633,-325,397,66,1327,-889,-119,-5,-102,395,-357,-82,362,-479,-963,246,-113,-1349,-162,-1120,
        8546,-1649,-2367,-2540,-2293,-1917,-3522,-746,-769,-116,-320,-314,-851,1406,-1671,392,-471,190,-670,-4344,-1140,421,-18,-182,242,-1009,390,247,-116,-1208,313,109,-1323,153,-172,
        3627,-1319,-1965,-2658,-2850,-2973,-4295,1178,-397,556,557,44,402,958,-300,579,-254,192,-661,-1351,-405,-195,-354,-188,-615,305,-470,182,-225,47,-172,-82,-147,-215,507,
        4481,-617,-1488,-1865,-2580,-2426,-3829,207,-709,581,-276,-483,182,-310,-1124,667,-62,-50,146,-475,-600,-493,-2,-141,-272,-344,-175,241,-429,-831,483,-149,-1164,284,-646,
        -4024,-1246,-1720,-2530,-3352,-3176,-1448,1325,-893,44,-544,-384,333,1481,1528,763,99,-225,296,-2706,1359,-131,-32,-443,-353,1708,225,66,62,1030,477,85,1399,-224,1985,
        7456,-471,527,1545,2600,3237,3613,496,-254,211,361,1135,-359,2475,779,220,-299,-421,-1579,-8922,503,-54,863,-301,-1268,726,-228,-45,-157,1547,-1080,387,1137,43,2083,
        -1377,-434,-421,-534,-656,-1037,-719,1388,34,456,283,836,131,1253,742,29,-267,-92,-996,1576,253,-83,424,-62,-1491,367,-63,45,-120,637,-534,-120,700,-201,829,
        4637,-2189,-3095,-4033,-4595,-5371,-6121,653,945,-698,558,733,627,638,300,-660,177,-504,-447,-1418,-342,235,-2,33,-346,-733,-184,-131,-205,269,-464,-328,33,260,56,
        3529,-556,-1488,-1924,-2318,-3373,-6901,-753,705,237,513,131,9,-409,-344,-426,-53,-408,-276,-400,-205,77,801,231,-100,-274,-86,73,-408,-228,-188,237,-624,74,-569,
        12881,-2548,-2747,-1992,-1013,-30,-1346,689,-758,-905,-975,-1400,-813,-164,-474,160,-222,-186,-588,-7828,-830,92,-632,-137,-31,-1056,73,-257,53,-1392,567,-85,-1508,775,-205,
        -830,-1430,-2311,-2765,-3260,-3763,-6483,1132,253,9,12,140,-127,324,847,-296,-77,-47,-73,2375,144,-382,-458,-299,108,20,-581,-279,197,422,-408,60,-43,229,-35,
        3470,-787,-1990,-3392,-4674,-6485,-8029,-1097,421,-115,384,587,-112,-2019,-1026,-422,-275,466,504,3403,-941,232,-667,328,624,-1202,-203,-117,330,-432,-264,-255,-595,193,-2000,
        1540,179,-935,-2831,-4880,-6635,-10539,-1646,-667,510,-180,-326,493,-897,-459,564,-161,103,624,374,637,88,63,88,748,850,340,564,-321,299,259,621,562,127,261,
        4471,-709,-2643,-5175,-7757,-9986,-14384,-273,-1530,-251,-6,114,24,-369,-217,767,-34,-20,557,589,-178,157,-56,-135,147,-4,272,312,-35,162,241,233,160,346,-109,
        4276,-622,-2510,-4961,-7367,-9578,-13805,-174,-140,-983,-307,-102,9,-806,236,461,98,-46,751,291,-122,673,224,-195,581,127,47,311,-232,-151,498,92,8,456,-506,
        4152,-559,-2660,-5133,-7709,-10180,-14340,143,-13,-32,-1205,-235,177,-846,390,526,-40,130,613,473,206,315,129,116,209,-198,602,309,-75,-73,382,-102,31,178,-419,
        4398,-538,-2702,-5245,-7649,-10090,-14193,-68,-40,-132,-130,-1189,-158,-741,264,317,314,-225,655,205,64,448,52,-52,598,47,398,299,-45,-210,580,117,118,91,-501,
        3849,-464,-2341,-4858,-7476,-10100,-14308,275,-213,425,138,-185,-962,-1609,413,465,-21,338,716,-92,295,218,306,-473,297,586,315,362,-23,93,516,280,-217,120,-519,
        3806,-582,-2618,-5064,-7414,-9630,-13622,-528,-230,307,22,-75,99,-1436,75,416,-190,-40,955,26,426,62,89,51,445,614,347,162,-196,117,497,276,238,207,-498,
        -2182,-118,-1141,-2587,-3832,-5161,-5717,-375,-301,-104,-80,-294,11,-1412,-60,369,50,-71,937,315,626,266,101,185,264,826,318,143,126,644,430,142,583,86,-94,
        -3191,-49,-911,-2157,-3284,-4352,-5050,-566,-138,-291,-347,-140,-76,-963,943,308,-4,105,711,724,-4,358,236,35,117,756,211,178,134,763,479,201,822,163,184,
        -3207,232,-626,-1694,-2646,-3801,-4013,-431,-456,-335,-308,-536,-267,-1161,876,412,63,92,820,733,674,532,266,135,220,33,301,53,-96,562,532,272,665,70,97,
        -3289,52,-884,-2000,-3022,-4112,-5333,-335,-258,-195,-317,-335,-276,-933,863,488,-24,209,572,872,754,439,125,245,73,824,285,89,103,-67,453,146,703,1,278,
        -2905,8,-696,-1788,-2903,-4065,-4836,-474,-234,-213,-825,-252,-386,-1073,999,331,-118,351,643,722,749,394,208,117,54,448,507,144,124,356,324,345,44,88,47,
        -3368,91,-862,-2032,-3065,-4318,-4861,-558,-211,-162,-304,-323,-367,-619,858,364,-128,274,705,878,798,460,100,181,124,777,435,-165,61,679,390,296,710,128,-390,
        12719,-1722,-2006,-1580,-1928,-2015,-1133,139,850,-224,-216,363,-275,906,-10986,-1424,-328,317,-890,294,130,73,256,-70,-287,-934,-435,85,464,-350,-130,205,-402,-172,-49,
        10789,-1563,-1621,-1294,-1397,-1311,232,-150,-178,733,-285,327,-82,1035,231,-1742,600,99,-746,503,-9127,-1573,-376,227,-926,310,153,-443,350,-84,-198,-647,-58,-54,382,
        9266,-1752,-1200,-882,-878,-436,2067,780,-694,318,213,482,-351,852,-200,88,141,118,-804,1312,67,-1778,254,449,-698,-8275,-1095,-293,-109,520,-916,-366,286,327,160,
        9668,-1114,-910,-459,-489,178,2080,-725,743,-841,340,346,-302,448,-22,-420,-47,-498,-240,336,52,154,-148,387,-220,-574,-962,-18,457,-7752,-1159,-853,223,254,10,
        8851,-1211,-432,131,864,503,1936,-81,158,465,253,-925,-233,134,-60,-272,256,79,-693,508,378,-115,-166,-346,163,546,-107,-481,-44,-216,-877,450,-8396,-1520,822,
        11261,-1622,-1763,-1537,-1693,-2095,-1730,-561,1102,-156,194,-507,68,1047,-280,-686,693,-211,-1462,6,-117,-92,124,47,166,-461,-43,-403,25,-613,-157,-688,-335,-1214,-7103,
        2878,-267,-267,138,191,298,-55,997,1019,-137,-317,71,-52,90,-2617,-573,-142,402,-31,299,385,144,205,62,-211,-381,-371,-196,174,-126,99,-27,-118,-177,-216,
        2861,-675,-827,-628,-725,-648,-477,341,633,831,-49,146,95,215,722,-865,251,-258,-364,118,-2414,-836,-42,206,-347,449,131,-180,71,-38,36,-591,-54,273,93,
        2704,-1030,-1217,-1298,-1525,-1410,-587,559,-103,911,676,396,197,377,242,-196,410,-178,-433,538,595,-973,-215,87,-649,-2373,-567,62,81,533,-434,-376,342,67,257,
        3355,-683,-854,-821,-992,-393,596,-473,619,-420,707,626,-64,-69,227,-584,57,-87,-138,-184,220,126,-8,-91,-79,-45,-117,-579,211,-2641,-210,-325,401,111,-103,
        3177,-1030,-929,-835,-638,-1140,-616,345,-105,321,325,97,479,-236,132,-33,-304,409,-120,57,74,-173,-130,-310,-149,383,-120,36,-369,209,-280,123,-2855,-787,588,
        2677,-340,-489,-319,-287,-206,-19,-413,510,-57,-62,-63,391,941,41,-604,245,-408,-461,184,234,-149,-190,90,274,8,7,-80,188,-55,-325,-94,393,-399,-2267,
        3768,-1631,-3276,-4596,-6325,-8073,-10070,-1512,-339,469,315,981,462,1503,967,69,-307,163,-1026,-393,-966,-176,-59,-104,264,-704,-243,-13,97,-375,-328,143,-120,-171,170,
        5442,-1943,-3883,-5613,-7561,-9692,-11447,800,-926,-382,696,669,860,999,-1542,260,383,23,-361,-288,947,81,-208,52,-280,-1120,-278,-445,-258,-576,-381,-279,-348,-445,-100,
        5595,-2416,-4301,-6357,-8523,-10567,-12588,1070,619,-461,-549,1248,784,1208,-559,-571,139,99,-641,43,-1247,-239,-7,59,-350,1011,247,49,75,-965,-912,-549,-237,-143,-233,
        6205,-2191,-4155,-6173,-8393,-10391,-11541,546,928,519,-524,-376,935,727,-484,-473,-283,-290,-26,-565,-460,-582,-21,-141,-135,-1486,281,93,-6,1053,122,-52,-1089,-414,-534,
        5047,-2022,-3945,-5830,-7582,-9657,-11272,854,714,810,1479,-858,-447,799,-606,-318,109,-271,-472,-161,-354,-328,-351,-302,85,170,-775,-105,-172,-845,284,151,945,113,-910,
        6243,-2176,-4038,-5794,-7711,-9525,-11620,592,850,551,681,579,-378,-728,-671,-416,315,-252,88,-1355,-557,-396,26,-207,7,-609,-307,44,-130,-667,-410,-270,-1269,202,1217,
    ),
    # 8 runs, 50 mask features by 44 partition features.
    (
        -1860,833,-1444,-4206,-6333,-8983,-9372,-12909,-1367,-669,-911,-979,-852,-960,-765,-1529,609,760,-137,409,-299,1166,-333,672,1059,201,519,412,808,374,903,400,-98,223,308,987,93,599,71,1051,42,565,813,-7,
        -3840,-4,-2351,-4227,-3483,-4138,-587,-2312,1390,-258,120,257,-909,-150,-902,1822,1742,950,-1164,589,-423,-774,-3603,1456,338,1640,-477,1201,-1627,2102,256,-1381,51,694,368,2486,-525,-679,-234,227,-1116,1513,647,1815,
        3687,-2034,-2669,-3263,-3407,-4017,-1969,-6027,-1295,-171,-501,153,-237,-621,-153,-319,-2067,-84,172,-86,228,595,-738,-1341,444,-470,516,-244,1356,-1108,-48,237,-606,134,-906,217,351,-365,-1815,1237,-166,-1816,-45,-1210,
        14583,-2551,-3392,-3796,-4183,-4821,-3690,-7699,-850,-835,-44,-282,30,-677,-624,728,-2412,365,14,-265,280,-581,-7177,-1647,240,-207,161,-63,1042,-1400,312,200,-371,-57,-1320,21,221,-139,-1784,976,30,-2367,409,-795,
        2430,-1426,-1849,-2228,-2271,-2788,-3142,-5666,1277,-37,1189,534,72,474,45,824,315,-55,-52,85,-29,-319,-1905,682,-1132,-433,395,-482,-402,1227,-536,402,-711,91,110,55,525,-463,-190,-205,373,-46,-346,563,
        4623,130,152,-17,-1545,-1775,-3582,-9459,-1676,603,388,119,336,166,-1406,-849,-1676,-637,824,-306,51,493,-1721,114,-762,-375,807,-863,2306,-647,209,276,-505,1,-781,-302,779,488,-473,292,537,-1659,574,-2043,
        -2655,-336,-1760,-3278,-2713,-3255,-115,-2794,1251,-41,-362,-441,811,412,-2259,1764,1547,735,-1186,252,-476,-511,-6248,1383,188,1447,479,787,-856,898,836,-946,-1303,1180,939,1378,-483,260,963,514,-158,720,950,739,
        8379,-763,160,1670,2894,4901,5696,4420,1274,-639,-29,-59,-557,470,-1063,2747,1194,840,489,-631,449,-2403,-9568,332,-305,429,-1153,261,-1372,958,87,-453,457,-844,294,175,-213,-50,1424,-832,-177,461,700,2300,
        -1753,-496,-839,-762,-1175,-661,-1918,-958,2021,-79,729,9,-78,657,333,1508,936,239,392,-362,259,-1376,2168,395,-630,557,-991,456,-1807,683,-107,105,82,-419,-54,-76,191,-264,850,-673,-201,719,-149,1076,
        6154,-2763,-4674,-5484,-6453,-6820,-7121,-11440,1276,540,-188,1199,547,788,-512,1918,283,-599,560,-338,201,-1751,-239,-629,-6,-66,-719,-35,-839,-176,-698,-244,459,-408,474,-574,-215,-417,628,-988,-98,-524,384,266,
        4862,19,-1206,-1757,-3213,-3227,-4874,-10119,-1136,442,841,834,-1345,-263,-233,-302,-1123,-326,962,-141,151,-319,879,10,-618,87,-667,-307,876,412,-321,-423,1286,-787,-1423,644,573,-454,-1307,-452,-606,-905,513,-976,
        11250,-2600,-2553,-1954,-1882,-1928,-732,-7993,673,-948,-625,-812,-349,-302,-1157,746,-819,222,-58,-137,-416,-962,-6671,-1045,416,-718,348,-356,227,-1249,784,-425,-68,430,-864,298,-241,-78,-504,240,-77,-902,733,244,
        -1053,-1656,-2589,-3218,-4745,-5956,-6969,-11714,661,-39,-498,349,-71,480,126,1120,-168,-155,106,-104,72,-1046,4460,-723,555,-507,-33,-325,753,-1001,169,-187,177,-485,-317,1,-41,428,-1,-146,-394,13,24,875,
        -541,-1755,-1482,-1649,-3311,-5306,-8664,-5106,-1353,-469,-829,-448,305,-374,2197,-2499,-579,-227,357,-186,160,1185,6120,-1322,1115,-1689,318,-414,814,-1399,-76,1464,316,-690,584,-1724,-44,468,454,364,571,125,-895,-129,
        862,1531,-216,-2476,-4364,-6493,-7082,-12753,-2115,-562,-456,-693,-497,-968,-231,-1410,-57,340,351,-143,-291,1381,274,229,404,389,523,-77,747,167,580,425,-211,623,172,352,318,191,-165,1098,332,11,637,-347,
        3706,452,-1899,-4815,-7412,-10245,-11859,-18097,-1160,-1361,-439,-871,-279,143,443,-1060,-562,736,-62,228,-70,856,-237,-274,670,58,366,-76,1141,-643,791,386,328,-214,-613,255,294,565,267,-72,325,890,-117,-82,
        1816,648,-1488,-4069,-6426,-8918,-10268,-15429,-718,-588,-1333,-352,-144,-452,79,-1070,-53,726,-218,623,-250,757,386,-315,1256,-390,504,527,439,93,132,542,-298,102,427,266,159,439,-41,669,322,313,219,-65,
        3535,476,-1832,-4580,-7169,-9803,-11288,-16113,-1079,-189,-526,-1506,-468,-149,-691,-617,-118,325,-246,426,54,232,305,-63,914,-397,559,400,728,-652,1306,199,-24,223,-530,300,347,531,150,261,206,-271,837,-583,
        3857,141,-2497,-5403,-8141,-11162,-12346,-17889,-817,-199,-54,-445,-1296,-85,-158,-567,-302,80,497,64,188,275,206,218,333,-45,335,193,899,-191,601,469,-89,254,-576,779,296,53,-381,218,345,141,409,-257,
        3179,346,-2149,-5094,-7898,-10371,-12023,-16816,-1155,-193,-106,-494,-399,-1256,193,-757,-263,99,85,176,-57,650,10,380,178,117,16,426,768,100,307,709,-41,124,1,129,81,787,-450,884,357,71,142,-125,
        3049,507,-1927,-4792,-7349,-10279,-11092,-16215,-904,135,-210,-337,-710,-530,-1002,-1014,324,-391,537,-90,59,708,67,591,221,340,104,-28,779,36,157,752,152,205,-343,667,45,431,-752,674,282,-206,575,-11,
        3739,-84,-2297,-4898,-7345,-9878,-11713,-16676,-1077,-169,-379,-493,146,-707,-20,-2226,22,381,-204,450,-218,1603,-439,48,679,52,165,17,786,-115,445,550,208,-118,335,35,-52,782,-84,838,-133,-106,491,-1055,
        -5114,992,564,-104,-846,-1873,-2484,-1423,-1077,-701,-869,-623,-735,-1152,-543,-1929,-549,397,-25,506,-403,1278,497,609,1094,-461,331,378,818,654,552,574,-79,191,796,563,109,494,211,1068,-230,339,762,-103,
        -5185,794,226,-559,-1216,-2352,-2148,-1105,-1281,-394,-1012,-931,-713,-626,-545,-1571,843,352,169,-138,-33,1002,850,-576,907,-62,470,192,609,166,883,114,55,69,489,750,96,572,658,586,206,839,453,68,
        -6599,832,453,-144,-918,-1798,-2118,-482,-1147,-613,-313,-566,-735,-823,-730,-1737,988,842,-275,547,-434,1058,1014,1235,271,163,473,244,577,27,331,491,-119,-405,874,347,172,715,767,844,-169,567,894,62,
        -5429,654,368,-412,-979,-1853,-1467,-1067,-1344,-630,-1208,-504,-650,-1164,-574,-1631,746,582,194,168,-337,1125,838,551,1026,110,452,9,887,549,114,687,155,-144,-103,473,-118,360,182,1453,-276,292,840,224,
        -4998,752,332,-375,-796,-1864,-1523,-510,-1379,-519,-1315,-930,-849,-1039,-512,-1844,829,686,45,270,-421,1327,632,459,1380,-295,678,-163,817,37,894,305,18,-77,525,303,413,461,-523,752,-217,662,715,43,
        -5692,863,594,-120,-860,-1714,-2156,-538,-1277,-488,-536,-1106,-1129,-897,-347,-1713,827,820,-134,442,-184,1031,745,884,838,-153,425,131,804,557,1017,294,-10,-31,104,883,-3,358,51,794,101,-9,190,368,
        -4691,602,-6,-913,-1747,-2821,-2823,-1779,-1152,-590,-1025,-729,-814,-1117,-618,-1259,737,703,134,135,11,830,1042,577,957,-306,304,372,577,327,737,232,126,-224,529,895,-131,273,161,759,282,451,301,-772,
        10517,-1735,-1381,-1823,-1650,-1050,-2298,85,1933,1534,562,568,541,718,-268,-454,-9471,-1581,-125,-938,84,853,427,1823,-727,288,36,-603,-1406,598,116,-1098,470,127,308,-43,-402,-239,862,-805,322,38,292,-1402,
        10131,-2360,-2269,-2256,-2697,-1904,-3067,-951,1363,1475,1082,-90,679,-670,1477,-156,2584,-2726,941,269,-600,947,47,-7714,-2553,-85,-70,-298,-1417,1189,-634,-180,-516,186,611,-528,-147,-452,-409,217,-169,406,-1063,129,
        9795,-1726,-1785,-1760,-1346,-1677,-2292,-543,1630,-1212,1132,712,83,459,857,790,-369,1652,-140,-207,166,-685,1125,-384,-2053,609,-103,-604,-788,-7535,-2216,-548,657,-699,849,316,-568,-576,-76,-366,433,699,-892,785,
        7427,-1506,-1821,-1693,-1423,-2139,-3717,599,267,1042,1311,434,806,1610,-193,1152,443,-310,-55,-779,490,-957,506,1610,-1075,-537,-400,484,-598,1716,-1794,286,-346,137,-7588,-1961,185,-1128,2480,-1878,526,1057,10,187,
        9964,-1917,-1708,-1527,-1873,-912,-2361,-452,442,-121,798,724,448,278,202,808,-112,493,-434,314,-437,-641,387,149,-539,-106,-1161,1323,-701,648,-121,-825,50,-403,621,-1613,408,50,-7160,-2095,-924,568,-1,600,
        7252,-1591,-1402,-1311,-1301,-1511,-1480,-500,1463,160,-179,674,1990,57,292,1100,1282,-143,-562,317,469,-1555,2305,-376,151,617,-1141,423,-1719,-150,-243,-469,6,58,1850,-1456,-1079,552,1537,-955,-190,-7700,-1970,1458,
        7652,-2056,-1856,-2350,-3316,-3836,-5411,-5027,1562,1442,-142,798,1085,1445,864,2164,2152,-1203,-563,449,288,-1567,2264,65,33,448,538,-775,-1708,-177,-1046,11,-625,476,576,-1025,507,-483,1266,-1012,-896,1180,-1815,-6459,
        3257,-653,-501,-637,-400,181,-336,-1760,1814,926,170,105,-16,344,-325,-588,-2297,-548,-56,-444,9,1005,104,843,-293,392,75,-467,-753,242,159,-817,62,4,-98,383,-17,-360,360,-535,185,184,184,-1113,
        1826,-599,-295,19,-20,911,196,271,568,1384,1237,-759,5,-1012,913,-259,1789,-1156,76,-18,-133,531,-87,-1505,-1385,213,-68,-131,-509,823,153,56,-523,297,-231,-209,229,-378,-722,554,-19,181,-792,428,
        1951,-469,-510,-394,-33,-56,-445,-350,712,-1049,1392,995,-283,442,347,316,-624,1211,102,-213,240,-360,360,158,-1041,147,-300,-581,-178,-1766,-1135,-247,593,-177,824,176,-114,-207,129,-419,186,512,-257,398,
        415,-356,-635,-444,-14,-466,-1030,588,-265,1101,90,874,975,1019,-262,599,432,-579,-82,-275,345,-635,80,810,-108,379,-833,466,141,1171,-1225,99,-367,-142,-2166,-768,154,-203,2055,-1186,222,787,60,211,
        3447,-978,-1071,-971,-1243,-717,-1339,-877,-766,118,274,-94,782,1025,65,737,-473,-93,-589,226,188,-879,-335,219,-261,115,-746,746,110,-270,555,-226,-256,207,326,-782,-65,52,-2180,-919,-441,866,-26,656,
        2498,-987,-1378,-1453,-1628,-1975,-1965,-1804,934,154,9,299,889,624,1367,-480,954,-324,-364,44,319,168,224,-58,-44,456,-665,143,-1172,-47,-463,57,290,-47,828,-640,-517,263,998,-385,-431,-2227,-1114,627,
        -479,-239,119,303,88,193,-363,111,751,938,-467,287,215,168,1071,1594,1720,-697,-561,524,-504,-430,1978,279,410,-70,390,-154,-1080,-107,-248,-112,-379,419,168,-102,297,-136,148,38,-352,941,-621,-1927,
        4856,-1852,-3549,-5529,-7274,-8769,-10661,-12085,-1385,-246,1025,708,787,1294,664,1150,1203,248,-94,-694,114,-594,-738,-632,-891,517,57,-473,50,-275,-96,-434,326,-110,-530,-280,-88,-120,117,-799,505,86,-408,-166,
        7332,-2545,-4597,-6674,-8959,-10766,-13829,-15318,1061,-590,-269,1138,775,454,1438,643,-1300,110,285,517,-244,42,-833,1492,-299,-78,-258,-241,-254,-657,-992,142,-256,-243,-228,-503,-52,-415,-1028,-49,-166,-421,-681,-214,
        9668,-2679,-5155,-7574,-9663,-12121,-14673,-17582,1113,378,-985,-706,790,882,1629,1202,-1163,-424,409,-426,482,-638,-600,-2319,583,-185,-174,-322,-156,434,365,-385,404,296,-1645,-55,-257,-971,-1115,-536,509,-85,-1295,79,
        6872,-2102,-4534,-6582,-8768,-11166,-14641,-15252,985,1015,1725,-985,-683,1697,827,1030,-506,-405,-438,-143,427,-584,-486,165,-1016,-395,-244,253,-599,-925,792,-341,-239,261,464,270,300,-268,-502,-1697,302,247,-644,-578,
        6881,-2237,-4392,-6511,-8979,-10637,-13885,-15996,1004,655,1568,1335,-529,-421,853,1199,-722,-392,-79,-151,135,-707,-324,-107,-1112,134,-839,740,-494,431,-866,-192,188,-115,-963,484,-414,-66,951,80,134,-1282,-643,-240,
        6617,-2175,-4460,-6536,-8525,-10774,-12744,-15611,1063,798,472,1278,1838,-690,-660,1181,-344,-819,27,-170,215,-860,109,-617,-346,364,-492,-22,-618,-526,-776,-165,43,131,629,-1140,-258,142,-511,431,-191,505,403,-1104,
        6126,-2156,-4046,-6091,-8255,-10342,-13274,-15533,867,1220,1098,996,1038,1492,-201,-459,-204,-947,-322,218,-53,406,-1486,-201,-568,458,204,-525,-404,-136,-784,164,-441,489,-328,-851,358,-51,36,-587,-558,-731,288,1142,
    ),
    # 9 runs, 55 mask features by 54 partition features.
    (
        -5745,3319,-373,-4333,-9231,-10417,-7751,-5546,-13065,-4263,-1919,-1596,-2716,-1507,-1748,-3010,-1560,-2474,-146,2374,102,16,-16,-37,1963,-172,497,2434,498,-302,-58,1209,2598,-82,2075,1468,-477,-308,-675,-793,2261,501,-183,13,-116,2076,888,427,-719,2299,198,-127,1847,-181,
        -1954,1037,-1842,-2404,-3085,-3137,-2903,-2312,-6029,725,-297,-1012,161,-826,378,-1368,-233,-875,1783,84,1197,82,-388,138,-609,1543,-91,827,43,-447,-910,1580,-1658,372,-899,1316,-233,391,-87,996,-352,-1088,208,-268,336,624,98,-1148,99,671,527,-387,1058,-149,
        3475,-2169,-3047,-2929,-3240,-3831,1078,-4000,-8953,-420,-116,-213,1146,-1054,-709,-608,-773,133,-1068,-180,82,-322,1,18,44,662,-1397,-95,593,476,544,-893,432,58,-993,-842,509,73,242,-314,957,-920,427,134,-1745,603,-503,246,-1974,1381,-399,-2362,590,-1150,
        15280,-2610,-3320,-3041,-3645,-3528,452,3943,-9517,-562,-417,-38,247,-805,-896,-292,-523,347,-1875,17,204,-399,-66,11,-407,-7817,-1362,-28,234,287,535,-423,770,-825,-65,-355,59,-96,338,-1218,728,-650,510,-40,-2100,725,-355,300,-1894,746,-246,-1800,347,-583,
        785,-1479,-2124,-1999,-2105,-2667,-757,-5988,-8871,2443,-46,267,2012,-693,147,620,-271,914,1406,-74,319,-501,66,-156,-857,-106,-211,-936,680,118,332,127,-1963,2083,-1751,-460,293,-775,819,947,507,-265,-113,-30,-558,-159,250,-389,63,127,-8,-465,129,554,
        5601,-1912,972,-198,-633,-3790,-2250,-5087,-6029,-3709,758,668,34,593,-1763,1127,242,-147,-3769,-376,-1717,55,754,-508,1604,731,-265,-649,51,842,2554,-2723,3495,-929,470,-1437,469,-540,200,-1256,337,712,444,655,-1980,374,303,1149,-2303,-290,-117,-922,-1291,-894,
        625,-1912,-1901,-2471,-3902,-3476,-4360,-6770,-3238,-314,-300,323,-559,458,-247,329,-664,580,-553,577,-678,-298,-162,117,707,-2497,107,467,-89,181,-186,-408,1596,-399,1721,-757,-171,-685,121,-909,1244,1284,-391,-272,107,-102,-289,1333,334,402,-839,327,173,152,
        8002,-1682,-471,1222,2254,3346,2731,-4966,1113,3157,-1366,701,34,-939,1418,-127,-1030,2827,1427,1940,-679,-316,314,-389,-2553,-10453,16,-919,776,-503,-129,-442,-1457,2022,-374,-429,-289,1263,-1383,472,340,-196,-636,1199,1247,-566,-650,-447,1680,608,-453,-524,1274,2532,
        -4684,-460,-219,47,133,722,-565,-258,185,3574,-277,891,316,-463,211,145,367,1273,2258,439,-175,-184,59,-388,-935,2702,713,-1157,375,-177,179,-407,-2447,1699,-408,91,-402,408,-190,531,-133,161,-133,369,174,180,-164,-403,545,32,-58,643,-199,1515,
        3637,-2486,-3388,-4005,-4565,-6238,-6707,-5224,-11501,1239,435,577,236,-273,1543,1204,615,986,215,-204,-703,-146,684,-407,-768,-1665,302,-523,20,-545,-273,212,-552,177,-48,-40,-15,1054,-997,-239,-320,-72,-1199,1725,587,-1003,-541,-8,1852,-481,-667,787,-84,479,
        5092,477,240,-1201,-1138,-4936,-3806,-2513,-10687,-2127,605,-378,281,-486,-241,-297,863,-1153,-1390,-363,-191,441,765,-669,-226,3852,-597,-493,280,-145,1496,-528,-155,-402,-1850,744,163,1114,-734,260,-1610,-1408,612,1099,-1111,501,509,-1406,-1679,-352,1040,-1417,-294,-1050,
        16371,-3498,-3927,-3827,-3236,-4490,1474,-3069,-13682,1477,-656,-1877,-818,-495,-2091,-1636,-1771,939,-434,12,-217,133,-179,250,-1420,-3722,-2126,1675,-1029,117,143,295,-505,-3077,1138,-118,-287,-638,788,-1294,-65,-269,679,-390,-2456,1794,-752,430,-3711,1823,-305,-3516,1406,-693,
        -907,-1816,-3011,-4447,-5278,-6963,-4068,-5666,-13432,1070,80,-900,-237,-260,-785,8,-393,1380,93,271,-371,200,127,-178,-582,8332,-1506,1231,-507,169,244,-736,370,-2074,382,67,-50,-272,59,-669,-518,-262,1168,-674,-1177,754,-814,463,-1254,230,-178,-972,334,339,
        -1329,-875,-3743,-4875,-6987,-6613,-7263,-9082,-9267,411,-596,-689,-398,-367,131,-1039,-897,-295,1231,661,519,-216,-550,255,98,-954,17,1294,-46,-266,-1096,1173,-63,-28,821,559,-404,-294,33,87,892,196,-184,-539,443,522,-191,185,433,1073,-312,-60,1231,4,
        -3657,3071,1042,-1179,-3918,-3773,0,0,-9091,-2533,-1875,-561,-1623,-1261,-630,-630,-1038,-1193,-604,1949,427,-136,-65,474,602,1002,-134,839,197,313,-433,394,1496,104,1621,210,-124,126,-455,-1035,1634,538,-5,-437,146,284,531,510,1159,220,342,781,757,150,
        -1434,2716,258,-2375,-5450,-5827,-4154,0,-11269,-2271,-2214,-555,-1477,-63,-764,-1270,-232,-1169,-664,1494,315,54,35,-169,892,-37,10,1001,418,-94,-202,574,1958,-440,1570,549,120,385,-983,-541,718,654,-730,508,616,96,1117,-362,-70,626,653,240,742,-32,
        -1161,2050,-760,-3778,-7238,-8183,-4681,0,-13734,-1495,-494,-1874,-1325,-485,30,-1184,697,-1110,452,965,-225,73,-137,19,862,230,-196,2083,75,-212,80,294,1098,-1049,1048,1195,-264,49,-725,-686,652,499,-183,383,426,582,110,464,-226,1001,447,1183,-553,766,
        -268,2194,-429,-3348,-6466,-7468,-6589,0,-12368,-1617,-862,-481,-2226,-675,-196,-1567,-839,-1318,-55,1079,206,-59,182,-79,882,84,336,735,115,240,-204,934,757,-293,1642,412,376,-614,-247,-767,1057,-108,397,-122,208,677,284,617,-242,1241,-25,-628,1113,-541,
        -750,2312,-283,-3018,-6425,-6947,-4651,0,-11592,-2060,-1060,-500,-1558,-1600,-1134,-715,-290,-958,-348,1507,-299,435,56,-402,795,151,140,1305,-388,132,367,260,1425,-487,1707,695,-438,237,-892,-1472,1878,217,108,-151,-1142,1316,473,779,-86,251,87,856,723,249,
        -1542,2611,137,-2674,-5892,-6516,-3250,0,-10348,-2165,-1269,-710,-1369,-241,-2158,-1001,-466,-797,-810,1386,90,-161,581,-28,639,-40,-77,1128,506,-661,131,1126,1154,-79,946,885,-80,-604,11,-128,738,137,115,-77,-301,1764,290,640,-868,906,129,454,543,432,
        -5692,2820,332,-2403,-5268,-6458,-4113,0,-9946,-1035,-900,158,-1395,-1092,-309,-1781,513,-555,614,1279,274,-355,-42,670,43,1597,785,333,645,14,-306,602,775,533,1059,878,-521,397,-769,-869,1336,416,276,-426,55,553,48,864,396,1023,-31,1279,-34,1523,
        -1688,2689,255,-2702,-5708,-6572,-4570,0,-9524,-2007,-701,-328,-1264,-552,-1140,-1897,-1658,-823,343,492,-186,450,-134,-49,964,215,784,735,634,-203,-184,830,850,290,402,1141,-61,-300,-44,-34,496,446,137,344,13,938,399,125,-1077,1596,105,-1011,1545,105,
        2637,1353,-1343,-4391,-7427,-8853,-6967,0,-14448,-2657,-769,-1091,-808,-754,-391,-2117,119,-2342,-579,1198,191,-458,131,-77,1664,-1124,-353,1345,379,-392,257,532,1448,-504,902,907,-411,83,-616,-548,1039,465,-290,105,-230,725,295,750,-1104,1832,12,-521,277,-573,
        -5738,1246,408,-882,-2645,-3033,-3574,-4645,-1051,-1895,-340,-656,-1921,-835,-1314,-1473,-1230,-1334,-718,729,-65,-57,300,-415,1209,347,1211,957,432,-259,218,413,1294,225,1604,553,-296,-264,-134,-657,1327,249,-206,69,-153,1700,651,-295,-332,759,226,166,1404,-231,
        -4139,1362,325,-1042,-2759,-3107,-2376,-4854,-372,-2167,-447,-93,-2341,-1460,-1234,-1829,-1760,-1665,858,1029,-494,505,-73,-724,1816,-144,-280,1224,-269,-252,508,233,1260,67,1889,780,-287,-500,-325,-1216,1610,275,-18,26,-321,1263,664,-223,-457,1424,193,-675,1908,-995,
        -3852,889,-214,-1327,-3032,-3262,-2671,-5683,-988,-2538,-254,-676,-1021,-1252,-1731,-2102,-1302,-1724,760,834,-40,20,-296,153,1466,-438,1246,813,854,94,-217,668,1374,-454,-118,697,-214,-607,-165,-150,1643,411,-562,291,-977,1900,938,-378,-1371,1747,340,-502,912,-389,
        -6106,1059,138,-911,-2792,-3438,-2695,-4526,-1339,-2657,-1337,-662,-890,23,-531,-2087,-632,-1716,-415,1354,444,-106,-175,-120,1236,-529,541,1126,86,131,-33,676,1491,906,185,896,-174,-27,-168,-8,77,92,-79,-143,1252,1254,175,175,-306,1930,132,-171,808,-22,
        -4518,1051,-53,-1352,-3185,-3558,-3330,-6751,-1014,-3081,-659,-1723,-903,-82,-278,-1806,-1835,-1658,-170,1247,11,316,-465,8,1339,-778,103,2007,120,-90,49,300,2010,160,366,492,-53,14,-603,1184,568,-91,-89,256,53,617,138,-226,354,1538,193,-1025,2112,-1136,
        -3647,984,296,-723,-2440,-3035,-3081,-4968,648,-2990,-1403,-1666,-1915,-1145,-442,-973,-1528,-1531,-851,1657,-309,315,-44,-78,1429,-803,-442,1984,392,-538,320,711,1879,-615,1416,801,-748,-312,232,-894,1956,-49,242,-239,185,523,558,162,-244,601,-162,45,1507,-499,
        -4819,1243,461,-736,-2400,-3380,-2691,-4471,-451,-3026,-1099,-1160,-1181,-646,-2163,-1006,-633,-1322,-363,1246,169,-583,709,-101,981,-501,345,1444,310,-487,40,648,1762,419,913,751,-418,-145,-114,303,1537,-51,-543,223,-956,2315,917,202,-807,724,-429,-631,923,314,
        -4000,1095,-186,-1284,-3050,-3732,-3102,-4934,-1425,-2585,-996,-1100,-830,-1074,-1480,-2610,-1032,-759,5,1258,-109,108,-156,328,752,172,439,1554,18,-192,185,517,1417,507,699,808,-298,-400,-110,294,1189,211,-37,47,-363,1655,599,-142,-1622,2200,-118,-928,704,-758,
        4976,-1799,-883,-629,75,-430,-3591,-1792,-170,4168,1492,1300,2701,-24,1893,1659,445,-1003,-8438,-2430,-322,878,-1206,60,1115,1435,2759,-1325,-275,258,-894,107,-2924,3165,-2079,-112,613,-655,1109,2293,-873,457,-454,514,2346,-2582,474,-1503,2423,-155,577,265,397,-1322,
        4571,-1991,-1334,-485,692,1302,-956,-996,1026,1057,2508,1308,338,370,1429,1752,755,-355,2788,-3284,200,70,406,301,205,-113,-7010,-3191,-176,-105,331,-205,-1125,2711,-422,-868,-200,80,794,1079,-51,284,-578,228,1672,-971,17,-635,2405,-1017,-782,1800,-646,393,
        7162,-2550,-1298,-635,610,1109,-1798,-1522,655,857,-17,562,383,565,1043,1315,1215,136,-234,750,-552,-376,725,-723,-146,684,294,-2390,798,-20,1179,-1215,61,-8116,-1630,-753,-537,298,-847,1178,-37,-956,530,-91,1510,-425,-250,286,2122,-1002,-894,2340,-795,1314,
        5400,-1491,-714,-145,1352,906,-412,-2422,2036,969,1765,529,104,1118,-683,1315,385,638,2190,-1448,512,-850,285,118,-641,870,2382,-708,-744,-292,-527,358,-998,1204,-1509,-42,679,-758,822,-7573,-1487,-563,74,-1275,771,751,-508,979,524,-710,-317,1350,-361,1215,
        8710,-2121,-1348,-437,740,230,-997,-3160,-123,75,647,1496,833,202,-115,868,293,-373,619,-1301,344,255,-270,717,88,-805,1719,-682,-77,-47,-664,76,-225,1621,-305,-1620,795,11,915,830,-1057,196,183,-861,-7524,-1923,11,-934,1025,-952,0,715,-218,-51,
        5910,-1663,-1097,-445,387,509,-2270,-1603,-1553,1831,1396,948,405,945,-114,1410,560,64,2693,-1077,-48,-234,534,-750,452,768,1582,-417,-434,330,-1075,-669,-1114,639,90,-868,813,282,-221,1330,-1164,-1055,477,99,749,-863,-313,434,-6196,-2745,-1143,2239,-64,244,
        5627,-1215,41,949,1845,1807,323,-2103,321,1199,590,1294,-792,882,1180,6,469,479,885,-244,11,1376,-1088,129,-410,978,1713,-1236,-499,815,-851,71,-439,48,720,76,644,-597,-329,-20,-588,106,-239,257,1222,-1045,-446,-841,1484,-2244,1870,-5723,-3030,1441,
        4228,-1137,440,680,2077,1315,-1703,-1679,-517,1004,-640,173,619,1980,332,494,523,2245,-134,730,370,-477,83,1170,-2108,2329,-996,172,258,-230,801,-1462,129,526,-606,19,-1082,1447,-65,2417,-1862,514,-584,-676,2146,116,-618,-618,834,-467,273,1495,-2602,-5424,
        2777,-1347,-1350,-1613,-1511,-1862,-4316,-1953,-5045,2821,1703,-179,1776,-830,688,729,822,-620,-1643,-1564,186,166,-679,-6,848,595,1181,-208,-152,402,-591,166,-1687,1116,-1558,-8,493,-696,383,801,-367,656,-507,223,432,-1416,293,-670,635,-25,577,550,-586,-546,
        4673,-1467,-1787,-1601,-1315,-1160,-1973,-1662,-3843,560,1235,1151,-660,79,298,592,-83,84,1058,-1442,65,-65,418,-54,-170,-97,-2407,-1647,70,-41,160,112,-688,716,16,-46,22,-210,536,-173,-362,241,52,-308,54,-15,-111,-306,136,-302,-344,-73,145,-163,
        3189,-1483,-1264,-1219,-815,-516,-1562,-2182,-2705,759,-51,1381,1064,-295,-8,-206,455,283,9,390,-181,-353,602,-471,-235,551,742,-1521,212,-121,815,-911,-178,-2132,-988,-320,-316,455,-517,532,422,-348,113,-159,-322,94,69,179,-172,85,-412,341,-336,738,
        3384,-977,-1182,-1301,-843,-1390,-1386,-1875,-2274,-74,1008,-568,1162,1987,-864,-77,-330,816,732,-1117,234,-170,-279,516,-961,11,553,400,-323,-116,-625,167,-4,543,-1476,207,423,-85,-3,-1553,-1498,-281,-32,-371,959,812,-188,387,-1149,136,275,-674,48,456,
        1335,-895,-832,-649,-132,-456,-562,-89,-1556,-324,123,928,1081,1195,877,-34,823,-461,-252,-645,234,193,-123,357,333,-1118,942,-538,-255,537,-564,-232,501,1526,-755,-998,824,75,-17,1912,-877,29,-179,-437,-2025,-1520,340,166,788,13,-274,391,-646,350,
        -780,-517,-724,-612,-302,-302,-1979,-2266,-1907,887,820,826,147,-25,1530,1936,402,284,1461,-623,-118,-28,376,-567,-4,488,1043,-242,-363,73,-531,-417,-524,353,20,-476,868,546,-408,168,-139,-274,-114,-106,1341,-1230,-646,746,-869,-1745,-505,2149,-11,369,
        4735,-1300,-1397,-1543,-1368,-1876,-2361,-3780,-3850,473,-166,993,-987,1023,-485,1030,1488,-413,-495,174,81,819,-912,-137,456,-720,658,-1138,-465,451,-293,157,-62,-524,892,84,330,-150,-647,-329,-956,142,18,355,-165,461,-245,-464,239,-1399,1097,-1518,-1796,718,
        3289,-1263,-1184,-1715,-1337,-1971,-4066,-3250,-4092,221,-267,310,309,767,-115,-674,1625,1981,-708,665,-36,-174,61,144,-1271,1306,-802,213,-20,-500,613,-563,363,105,-507,695,-1290,965,-319,806,-983,581,-703,-66,264,493,-452,-251,-1077,571,554,920,-1890,-1290,
        5982,-1842,-3727,-5458,-7294,-9342,-12253,-12307,-13898,-1742,-1195,809,2552,940,1757,1238,1095,679,-144,273,-173,331,-796,297,-512,-1678,-1399,-480,-332,197,-218,134,27,913,-2060,185,230,28,235,1570,-1092,117,32,275,988,-2057,46,93,796,-151,138,-409,-658,-253,
        4691,-2274,-4267,-5936,-7854,-10054,-13979,-14233,-16050,971,-991,-1742,2525,1882,1798,1593,2285,999,-1834,113,470,-436,261,930,-1184,-403,59,89,366,-15,-432,243,-575,-395,-2039,-417,44,326,205,1958,-1301,55,-221,144,1185,-1261,-54,202,857,-1067,-225,1169,-2005,1144,
        6194,-2144,-4034,-6200,-8225,-10650,-14780,-14155,-17631,1333,249,-1312,-1055,1700,2194,2093,1680,1195,-954,-336,-88,-42,632,-481,-869,138,-2278,710,-752,-315,838,-577,-491,-486,1559,-257,-298,618,-261,-953,-1361,-370,801,-554,1658,-1828,-539,753,1972,-1747,-482,1102,-621,408,
        8337,-2027,-4199,-6432,-8145,-10354,-14157,-16014,-16949,1589,1774,761,-1431,-1483,347,2012,709,1267,935,-1244,-386,-105,372,107,-743,369,331,-594,-179,-513,-12,5,-1035,-2046,1489,-463,113,-442,324,-1307,1680,-14,-13,-134,-2479,-662,374,56,219,-1801,-60,433,-436,6,
        7918,-2260,-4246,-6123,-7935,-10470,-13554,-13279,-18063,1730,799,2324,906,-1620,-1891,1503,1773,756,292,-1232,206,-356,502,155,-607,39,855,-1791,158,-219,-230,418,-1424,617,-197,-280,91,-197,821,-2314,1126,189,16,-415,-1260,996,399,-4,-1992,-1314,-87,907,-1633,498,
        4369,-1680,-4062,-6269,-8171,-10143,-13209,-13403,-19253,2028,1819,1935,1947,1872,-1479,-811,1487,976,1621,-1645,480,-338,108,-126,-761,661,1410,-1556,-289,604,-720,-497,-1284,1175,-1248,-441,809,420,-562,1795,-2109,-38,-251,382,-883,1208,-255,-14,-463,448,20,-766,-1011,204,
        5251,-1788,-3845,-5674,-7617,-9147,-12739,-14248,-17450,1935,1027,1654,666,958,2805,-1353,-789,904,372,-709,-58,1225,-1312,178,-525,474,591,-1443,-199,761,-179,-296,-1014,-14,-406,-17,271,-235,-87,-400,-1156,353,476,-61,1644,-2387,-533,-548,95,709,953,136,4,-1101,
        4221,-1816,-3166,-5275,-7042,-9108,-13200,-13867,-16251,1239,635,1129,767,1799,1691,2398,-214,-747,-567,-431,311,-249,173,-126,581,-1444,-455,-949,289,101,172,-611,-298,-39,-631,-210,-196,633,-71,487,-1167,166,-256,-127,1230,-1359,-169,111,2078,-2110,386,643,-24,583,
    ),
    # 10 runs, 60 mask features by 8 partition features.
    (
        8374,-12824,67,-1832,-360,3970,-8061,4342,
        -1408,-1055,11,-315,-345,191,933,453,
        -2186,540,-62,-1170,-851,-508,2506,-422,
        10599,686,-104,480,-380,-540,-5843,-856,
        -848,1369,-214,1084,-605,186,975,-281,
        -1408,-1055,11,-315,-345,191,933,453,
        802,-1113,3,-239,6,231,-181,284,
        -26213,4888,-118,1823,-557,-14,-7518,3414,
        -2081,140,-20,1491,23,118,1372,107,
        1503,1855,-231,-52,829,-282,-980,-416,
        802,-1113,3,-239,6,231,-181,284,
        -30271,6827,-349,-953,-36,-891,4791,2111,
        -16103,-428,57,-1127,-847,186,9190,1156,
        -606,-2168,14,-555,-339,422,752,736,
        6433,-4758,-179,-1612,-582,3092,-2778,1271,
        5989,-4163,-79,-1511,635,1605,-3062,1282,
        4538,-4113,-81,-1123,213,1762,-3337,1430,
        3355,-3573,-107,-1351,-451,1642,-3148,1477,
        7350,-4248,-65,-377,448,1304,-3326,1104,
        4796,-4206,-84,-1376,-184,1882,-3318,1389,
        5946,-4376,-109,-1052,-304,2181,-3349,1283,
        12298,-5174,-5,-341,212,1198,-2805,589,
        9683,-4373,-33,-777,105,1030,-2720,818,
        12202,-5195,-39,-1020,-908,1626,-3859,776,
        -891,-4674,151,-351,-96,750,-3328,1926,
        -6745,-4710,213,-167,49,833,-1939,2589,
        399,-5546,122,755,-1087,1817,-2522,1901,
        2592,-5556,188,353,-137,1019,-3024,1684,
        3415,-5171,95,-376,737,924,-2974,1547,
        385,-4560,60,-885,-90,1625,-3388,1752,
        -2220,-4703,147,-711,-22,1072,-2753,2120,
        -4848,-4095,99,14,-882,1160,-2938,2304,
        -5455,-4404,161,-361,161,852,-2615,2411,
        5562,1513,13,11087,1223,-1940,2634,-1239,
        1329,1340,-142,-2134,-2371,1747,241,-398,
        -824,2051,162,1957,3287,-2671,3479,-484,
        6767,872,13,-805,-367,-186,1337,-984,
        2858,1277,48,1826,-1360,-823,2241,-567,
        4379,729,68,11,-2085,-512,758,-515,
        3143,2558,-27,211,102,-1519,1554,-755,
        -8074,4195,-225,-2613,-1245,272,773,411,
        4964,1316,-122,469,5805,-205,1489,-779,
        2968,832,-49,3615,791,-739,522,-606,
        -6049,1443,-95,-568,-1277,626,317,406,
        -2639,1241,66,1481,2054,-1614,1634,-90,
        7023,-91,3,-60,342,-277,98,-902,
        5761,-293,48,635,-389,-415,227,-695,
        8615,-1092,90,-48,-996,-227,-876,-828,
        -7962,2129,-4,-17,-1117,-825,813,466,
        -1077,1227,-50,-1045,-406,-131,-409,-90,
        2797,467,-69,62,2220,32,-49,-500,
        12432,-1235,-4,-893,-75,117,-209,-1257,
        17973,-1240,-90,-772,-264,377,-1408,-1881,
        5007,510,42,-945,2341,-1644,410,-725,
        6437,-84,-69,-1036,155,-35,143,-770,
        1315,31,18,541,-1183,-50,674,-211,
        10073,-1473,94,852,-281,-899,352,-888,
        13766,-955,-19,580,299,-632,-124,-1476,
        14098,-1243,-33,-906,490,-97,-255,-1403,
        18545,-1532,-61,-182,-1079,234,-906,-1867,
    ),
    # 11 runs, 65 mask features by 8 partition features.
    (
        3041,-356,-144,1735,-263,-922,-78,591,
        2336,-1861,63,-876,-482,460,1587,-42,
        5457,-4982,105,-6454,-1152,3128,3335,-446,
        2353,-1482,-5,-2490,-841,1794,-3630,289,
        4110,-2906,-16,-5440,-135,2427,108,-159,
        2336,-1861,63,-876,-482,460,1587,-42,
        3772,-1145,19,788,-284,84,579,-234,
        968,-2172,-82,3390,-1319,3804,-9487,1172,
        -414,-3347,-82,-528,-894,4308,-331,474,
        1845,5750,-260,1187,2500,-4051,3746,-1370,
        3772,-1145,19,788,-284,84,579,-234,
        -8191,-1083,84,-599,-1245,405,5139,478,
        6580,-8301,69,-6037,-3287,6540,5592,-322,
        6108,-3006,82,-89,-766,544,2166,-275,
        -512,-2506,243,1493,75,-1920,-2005,1040,
        395,1642,-388,-718,-50,1197,1113,285,
        108,427,-198,198,-14,305,-89,516,
        57,136,-158,1320,-1150,73,-118,547,
        136,479,-212,1387,-1450,328,184,488,
        112,543,-230,1496,-1085,413,-318,522,
        38,-32,-131,779,-759,-69,18,540,
        172,561,-222,932,-1299,372,522,435,
        136,579,-232,370,-221,424,-31,475,
        69,519,-228,-404,1368,432,-913,604,
        1392,1232,-120,595,-448,-1656,-251,331,
        -92,-98,133,-610,260,-685,-75,-218,
        1000,-67,99,-18,215,-500,-261,-325,
        1530,-182,106,289,730,-612,92,-379,
        -33,-279,103,158,435,-303,68,-195,
        -1472,-261,120,187,453,-429,-108,-7,
        -1183,-214,105,292,516,-367,-10,-52,
        677,10,93,340,587,-660,197,-294,
        3537,-682,115,363,429,-474,-78,-474,
        803,-372,104,-120,82,-374,-494,-188,
        2225,-207,97,436,779,-649,3,-421,
        -7425,1985,110,4227,1340,-1650,-78,345,
        -11070,2597,-324,-4811,-4686,3961,-3384,951,
        10882,-301,-18,-1447,1288,762,-776,-1105,
        12861,-2755,38,-1807,64,2569,-1342,-923,
        8604,-2628,142,-2232,-298,1618,-2945,-231,
        12104,-2678,110,-1204,655,1517,-2483,-633,
        10480,261,4,-1345,463,-115,-863,-960,
        11755,-975,-10,-2865,-1738,1428,-2198,-778,
        -2380,401,-98,-5599,-2310,2472,-4726,749,
        3856,1034,-159,143,7978,431,-35,-469,
        5015,503,35,-710,347,-981,-1713,-506,
        2721,1902,-84,-2053,-425,-758,-2978,-312,
        -8260,4316,-113,-1017,1732,-2095,-54,323,
        -11365,3512,-80,-722,1924,-1394,116,716,
        -7838,3095,44,-789,1838,-2674,-1075,560,
        -9406,3038,-21,-1893,960,-1551,-1920,793,
        -8160,4178,-58,-967,1653,-2535,-168,352,
        -13992,3901,-134,-3057,-1179,-454,-1549,1123,
        -595,251,-32,-3142,-278,735,-3492,319,
        -1014,588,-110,-2123,2298,921,-2009,146,
        2948,-454,-11,1125,-4,-1607,-153,372,
        4041,-423,-44,1718,-49,-1423,-339,266,
        4570,-538,-38,2024,467,-1534,15,212,
        3008,-635,-41,1893,172,-1225,-10,396,
        1569,-616,-24,1922,190,-1351,-186,584,
        1858,-570,-39,2027,253,-1290,-87,539,
        3717,-345,-50,2075,324,-1582,119,296,
        6577,-1037,-29,2098,166,-1396,-156,117,
        3843,-727,-40,1615,-182,-1297,-572,403,
        5266,-562,-46,2171,515,-1571,-75,170,
    ),
    # 12 runs, 70 mask features by 8 partition features.
    (
        1826,69,-6,865,582,-1175,961,12,
        5338,-1235,427,331,1785,-4787,5007,-744,
        -882,-10258,1642,-12163,279,-9098,11281,-326,
        -240,-2531,432,-2700,69,-2222,2460,-76,
        1826,69,-6,865,582,-1175,961,12,
        5338,-1235,427,331,1785,-4787,5007,-744,
        214,1793,-299,1328,-48,1531,-1114,47,
        2826,12216,-1887,15677,251,9641,-12851,233,
        371,4242,-723,5026,-116,3756,-4655,208,
        1826,69,-6,865,582,-1175,961,12,
        214,1793,-299,1328,-48,1531,-1114,47,
        -354,-3963,602,-4039,107,-3501,3685,351,
        1826,69,-6,865,582,-1175,961,12,
        5552,558,128,1659,1738,-3256,3893,-697,
        0,-2,-28,0,0,-2,0,0,
        0,-1,-12,0,0,-1,0,0,
        0,-1,-8,0,0,-1,0,0,
        0,-1,-13,0,0,-1,0,0,
        0,-1,-17,0,0,-1,0,0,
        0,-2,-19,0,0,-2,0,0,
        0,-2,-20,0,0,-2,0,0,
        0,-2,-20,0,0,-2,0,0,
        0,-2,-20,0,0,-2,0,0,
        0,-2,-20,0,0,-2,0,0,
        0,-1,-15,0,0,-1,0,0,
        12,9,-27,0,0,-3,12,135,
        -51,-225,35,243,6,-168,-294,78,
        6,32,4,33,-1,25,-27,37,
        7,40,-2,44,-1,33,-37,42,
        7,47,-4,51,-1,38,-43,43,
        8,51,-6,56,-1,42,-48,45,
        -93,-433,63,362,11,-330,-455,130,
        8,45,-7,49,-1,37,-42,45,
        7,41,-7,45,-1,33,-37,46,
        6,25,-4,25,-1,18,-19,46,
        5,20,-4,19,0,14,-14,44,
        4,12,3,10,0,7,-5,41,
        1916,975,-130,1687,557,-384,229,-46,
        1849,374,-37,1228,573,-902,621,-11,
        1850,389,-36,1246,573,-888,604,-15,
        1851,408,-40,1269,572,-871,583,-20,
        1851,398,-39,1257,573,-880,594,-16,
        1900,622,-71,1082,567,-711,819,-52,
        1849,372,-35,1225,573,-904,625,-7,
        1849,360,-33,1210,574,-915,639,-3,
        1848,352,-33,1201,574,-922,647,-2,
        1840,258,-17,1089,577,-1006,751,-4,
        1839,233,-15,1059,577,-1029,780,6,
        -129,-1588,212,-1888,43,-1416,1759,36,
        -53,-642,56,-759,17,-572,707,8,
        -56,-681,63,-807,18,-607,751,10,
        -59,-724,71,-859,19,-646,800,20,
        -58,-709,70,-840,19,-632,782,10,
        -56,-673,66,-796,18,-599,740,-1,
        -55,-651,63,-770,17,-579,715,-8,
        -53,-623,60,-735,17,-553,682,-17,
        -51,-591,56,-698,16,-525,647,-17,
        -34,-397,25,-468,10,-353,433,-13,
        -31,-341,14,-399,9,-301,368,-30,
        1774,-156,29,1108,587,-1343,666,90,
        1831,100,-3,898,581,-1150,934,49,
        1833,109,-9,908,581,-1143,924,54,
        1833,115,-11,916,580,-1137,918,55,
        1834,120,-12,921,580,-1134,913,56,
        1733,-364,57,1227,592,-1505,506,141,
        1833,114,-13,914,580,-1139,919,57,
        1833,110,-13,909,580,-1142,924,58,
        1832,94,-11,890,581,-1157,942,57,
        1831,89,-11,884,581,-1161,947,56,
        1830,81,-4,875,581,-1168,955,53,
    ),
    # 13 runs, 75 mask features by 8 partition features.
    (
        20,14,-55,0,0,-6,20,241,
        20,17,-15,0,0,-3,20,241,
        0,-3,-41,0,0,-3,0,0,
        20,17,-15,0,0,-3,20,241,
        20,14,-55,0,0,-6,20,241,
        20,17,-15,0,0,-3,20,241,
        0,-3,-41,0,0,-3,0,0,
        20,17,-15,0,0,-3,20,241,
        0,-3,-41,0,0,-3,0,0,
        20,14,-55,0,0,-6,20,241,
        0,-3,-41,0,0,-3,0,0,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
        20,14,-55,0,0,-6,20,241,
    ),
)

def provisional(cat, w):
    """Cost-only search for approximate continuation values.

    The fixed coefficient array is an offline fit. A mask gives a row
    of features, a partition gives a column, and the fitted score is
    a bilinear form. Scores are used only to propose an audited graph
    and a candidate weight vector.
    """
    masks, runs, gap, sizes, families, orders, _ = cat
    n = int(sizes.sum())
    base = np.cumsum(sizes, dtype=np.int32) - sizes
    x = np.empty(n, np.float32)
    ranks = x.view(np.uint16)[:n]
    ranks[0] = 0
    for r in range(1, len(families)):
        ids = np.flatnonzero(runs == r)
        if not len(ids):
            continue
        if r < len(FIT):
            words = grouping(families[r])
            coefficients = np.asarray(FIT[r], np.float64).reshape(-1, words.shape[1])
            costs = words @ coefficients.T
        else:
            # Approximate the few long partitions by number of components.
            costs = np.array([max(p) for p in families[r]], np.int32)
        exp = np.frexp(sizes[ids].astype(np.float64))[1]
        key = gap[ids].astype(np.int32) * 32 + exp
        perm = np.argsort(key, kind='stable')
        key = key[perm]
        ids = ids[perm]
        for start in range(0, len(ids), 65536):
            slab = slice(start, start + 65536)
            group = ids[slab]
            if r < len(FIT):
                X = geometry(masks[group], r, w)
            changes = np.flatnonzero(np.diff(key[slab])) + 1
            boundaries = np.r_[0, changes, len(group)]
            for a, b in pairwise(boundaries):
                span = int(sizes[group[a:b]].max())
                order = orders[r][gap[group[a]], :span]
                cols = np.arange(span, dtype=np.int32)
                chunk = max(1, 131072 // span)
                for k in range(a, b, chunk):
                    sel = slice(k, min(k + chunk, b))
                    row = group[sel]
                    if r < len(FIT):
                        estimate = X[sel] @ costs[order].T
                        z = np.clip(44032 + np.floor((estimate + 4) / 8), 1, 65535)
                    else:
                        z = np.broadcast_to(44032 - 2048 * costs[order], (len(row), span))
                    valid = cols < sizes[row, None]
                    ranks[(base[row, None] + cols)[valid]] = z[valid]
    return x


def mask_signals(m):
    first = m & -m
    last = (np.uint32(1) << np.maximum(0, np.frexp(m.astype(np.float64))[1] - 1).astype(np.uint32))
    return (m, m & (m >> 1), m & (m >> 2), m & (m >> 3), first, last)


def adjust_masks(masks, sizes, w, ranks):
    """Offline score correction for the vector only. Does not affect the graph."""
    co = np.asarray(ADJUST, np.int32)
    result = np.full(len(masks), co[0], np.int32)
    for j, signal in enumerate(mask_signals(masks)):
        for p in range(0, w, 13):
            width = min(13, w-p)
            table = np.zeros(1 << width, np.int32)
            for b in range(width):
                table[1 << b:2 << b] = table[:1 << b] + co[1 + w*j + p + b]
            result += table[(signal >> p) & ((1 << width) - 1)]
    prev = 0
    for i in range(0, len(masks), 8192):
        sl = slice(i, i + 8192)
        shift = np.repeat(result[sl], sizes[sl])
        target = ranks[prev:prev + len(shift)]
        rank = np.clip((target.astype(np.int32) - 44032 + 128) >> 8, -32, 32)
        shift += co[-2] * rank + co[-1] * rank * rank
        factor = np.clip(65536 + shift, 32768, 98304)
        raw = ((target.astype(np.uint32) << 13) + (84 << 23)).view(np.float32)
        raw *= factor.astype(np.float32) * np.float32(2**-16)
        code = raw.view(np.int32) - (84 << 23)
        target[:] = np.clip((code + 4096) >> 13, 1, 65535)
        prev += len(shift)
    ranks[0] = 0


ADJUST = (-561, 0, 878, 2246, 1022, 336, 2541, 2349, 2784, 2085, 1679, 733, 376, -328, -835, -1133, -912, -186, 15, 1016, 1241, 1894, 1368, 514, 588, 306, -561, 0, 2396, -1320, -100, -1902, -2091, -1991, -2229, -1704, -1069, -415, -327, 191, 994, 720, -399, -116, -808, -1261, -1265, -1904, 104, 2434, 0, 306, 0, 0, 271, -336, -2052, -1695, -2071, -1617, -1868, -894, -546, -175, -129, 945, 941, 198, 417, -337, -529, -618, -987, -1888, -1149, -1368, 588, 0, 0, 0, 1183, -163, 472, -145, 405, 1347, 977, 750, 840, 1138, 1182, 1000, 1770, 1355, 1268, 1808, 1827, 1225, 1036, 303, 910, 514, 0, 0, 0, 0, 878, -150, 2072, 2693, 532, -432, -1843, -2392, -2540, -1860, -989, -586, 788, 1844, 1924, 1071, 895, 83, -607, -1542, -944, -636, 612, -292, 859, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -561, 313, -5)


def late_coefficients(masks, sizes, w):
    co = np.asarray(LATE_ADJUST, np.int32)
    result = np.full(len(masks), co[0], np.int32)
    for j, signal in enumerate(mask_signals(masks)):
        for p in range(0, w, 13):
            width = min(13, w-p)
            table = np.zeros(1 << width, np.int32)
            for b in range(width):
                table[1 << b:2 << b] = table[:1 << b] + co[1 + w*j + p + b]
            result += table[(signal >> p) & ((1 << width) - 1)]
    return np.clip(result, -32767, 32767).astype(np.int16), sizes.astype(np.uint16)


def late_adjust(x, late):
    values, sizes = late
    co = np.asarray(LATE_ADJUST, np.int32)
    prev = 0
    for i in range(0, len(sizes), 1024):
        sl = slice(i, i + 1024)
        delta = np.repeat(values[sl], sizes[sl]).astype(np.int32)
        part = x[prev:prev + len(delta)]
        rank = np.clip((part.view(np.int32) - (127 << 23) + (1 << 20)) >> 21, -48, 48)
        delta += co[-2] * rank + co[-1] * rank * rank
        part *= np.float32(1) + np.clip(delta, -65536, 65536).astype(np.float32) * np.float32(2**-20)
        prev += len(delta)


LATE_ADJUST = (1504, 159, -7, -295, -1167, -845, -605, -418, -474, -506, -558, -591, -614, -563, -547, -495, -474, -446, -402, -434, -476, -697, -1026, -1538, -465, -352, -346, 0, 289, 1040, 701, 537, 472, 398, 468, 489, 505, 518, 492, 457, 435, 489, 459, 463, 450, 454, 504, 689, 987, 1202, 57, -156, 0, -587, 600, 324, 71, -55, -94, -157, -177, -214, -220, -232, -221, -300, -303, -335, -333, -346, -377, -304, -279, -97, 20, 276, -506, 0, 0, 258, 187, 139, -33, -13, -41, -74, -73, -116, -58, -89, -75, -192, -178, -268, -285, -302, -309, -281, -206, -172, 147, 410, 0, 0, 0, 159, -7, 4, 850, 503, 277, 133, 203, 295, 405, 386, 303, 188, 92, -32, -53, -91, -93, -106, -95, -181, 39, -247, 65, -721, -771, 0, 0, 0, 0, 0, 0, 0, -26, 51, 405, 284, 645, 796, 339, 353, 112, -446, -736, -778, -518, -31, 548, 1066, -16, -196, -346, 152, 4)


def propose_graph(w, budget, src):
    start = time.perf_counter()
    cat = conditioned(w, budget, src)
    print("catalogue", time.perf_counter() - start, flush=True, file=sys.stderr)
    _, first, seed, cuts = make_graph(cat, w)
    print("first graph", time.perf_counter() - start, flush=True, file=sys.stderr)
    initial = provisional(cat, w)
    print("fitted", time.perf_counter() - start, flush=True, file=sys.stderr)
    # Release the ranking tables before the first sweeps.
    size = cat[3].astype(np.uint16)
    if int(cat[3].max()) >= 65536:
        raise ValueError("catalogue row length")
    gap, families, orders = cat[2], cat[4], cat[5]
    del cat
    x = iterate(first, seed, cuts, 8, initial)
    del first, initial
    x /= x[seed]
    initial = np.empty(len(x), np.float32)
    ranks = initial.view(np.uint16)[:len(x)]
    for i in range(0, len(x), 65536):
        sl = slice(i, i + 65536)
        bits = x[sl].view(np.uint32).astype(np.int64)
        ranks[sl] = np.clip(bits - (84 << 23) + 4096, 0, 2**29-1) >> 13
    del x
    masks = smooth_masks(w)
    inverse = []
    for order in orders:
        pos = np.empty_like(order)
        np.put_along_axis(pos, order, np.broadcast_to(np.arange(order.shape[1], dtype=order.dtype), order.shape), axis=1)
        inverse.append(pos)
    cat = masks, run_counts(masks), gap, size.astype(np.int32), families, orders, inverse
    del size
    print("corrected", time.perf_counter() - start, flush=True, file=sys.stderr)
    table, s, seed, cuts = make_graph(cat, w, value=ranks)
    adjust_masks(cat[0], cat[3], w, ranks)
    return table, s, seed, cuts, initial, late_coefficients(cat[0], cat[3], w)


# Soundness-critical section. The final literal decoder, edges and seed define the graph.
def decode(table, ids, w):
    """Soundness-critical. The literal word of an ID: one 4-bit label per run of its contact mask."""
    masks, offset, local, code = table
    idx = np.searchsorted(offset, ids, side="right") - 1
    m = masks[idx]
    labels = code[local[idx] + ids]
    positions = np.arange(w, dtype=np.uint32)[:, None]
    starts = m & ~(m << 1)
    prefixes = (np.uint32(2) << positions) - 1
    numbers = np.maximum(1, np.bitwise_count(starts & prefixes))
    shifts = (numbers - 1) * 4
    occupied = (m >> positions) & 1
    return (((labels >> shifts) & 15) * occupied).astype(np.uint8)


def check_ids(s, n, seed):
    """Soundness-critical. Validate the two deterministic choices and the absorbing sink."""
    if (
        not 2 <= n < 2**31
        or s.shape != (2, n)
        or s.dtype.kind not in "iu"
        or not 0 < seed < n
        or s[0, :1][0]!=0 or s[1, 0]!=0
    ):
        raise ValueError("invalid successor IDs, seed or sink")


def validate_table(table, s, seed, w):
    """Soundness-critical. Bounds for every table lookup of decode; seed and sink words."""
    masks, base, delta, codes = table
    n = s.shape[1]
    check_ids(s, n, seed)
    if not 3 <= w <= 28 or masks.dtype != np.uint32 or codes.dtype != np.uint64:
        raise ValueError("encoding range")
    if (
        masks.ndim != 1
        or codes.ndim != 1
        or base.dtype != np.int32
        or delta.dtype != np.int32
        or base.shape != masks.shape
        or delta.shape != base.shape
        or base[0] != 0
        or np.any(base[1:] <= base[:-1])
        or base[-1] >= n
    ):
        raise ValueError("invalid label offsets")
    low = base.astype(np.int64) + delta
    last = np.append(base[1:], n).astype(np.int64) - 1 + delta
    if low.min() < 0 or last.max() >= len(codes):
        raise ValueError("label offset outside code table")
    initial = decode(table, np.array([0, seed]), w)
    if initial[:, 0].any() or initial[:-1, 1].any() or not initial[-1, 1]:
        raise ValueError("seed or sink")


def audit(table, s, seed, w):
    """Check all transitions using run starts and a literal map of destination labels."""
    validate_table(table, s, seed, w)
    masks, base, delta, codes = table
    if w > 28 or np.any(masks >> w) or np.any(masks[1:] == 0) or masks[0]:
        raise ValueError("support outside the window")
    # Each code must have contiguous nonzero nibbles, from the low end.
    # Reserve label 15 for a newly joined block, and zero for absence.
    count = np.zeros(len(codes), np.uint8)
    present = np.zeros(len(codes), np.uint16)
    last = np.zeros(len(codes), np.uint8)
    for k in range(16):
        lab = ((codes >> (4 * k)) & 15).astype(np.uint8)
        if np.any((lab != 0) & ((count != k) | (lab == 15))):
            raise ValueError("invalid label word")
        present |= np.uint16(1) << lab.astype(np.uint16)
        count += lab != 0
        last = np.where(lab != 0, lab, last)
    present &= np.uint16(0xFFFE)
    newest = np.uint32(1 << (w - 1))

    # A verified directory for the unique mask index of each ID. Consecutive
    # IDs change that index by at most one, so a byte plus a block base suffices.
    n = s.shape[1]
    blocks = np.arange(0, n, 256, dtype=np.int32)
    directory = np.searchsorted(base, blocks, side="right").astype(np.int32) - 1
    residue = np.zeros(n, np.uint8)
    residue[base[1:]] = 1
    np.cumsum(residue, dtype=np.uint8, out=residue)
    directory.setflags(write=False)
    residue.setflags(write=False)

    def locate(ids):
        start = directory[ids >> 8]
        return start + ((residue[ids].astype(np.int32) - start) & 255)

    # Check every result against the literal ordered base array.
    boundary = np.append(base, np.int32(n))
    for i in range(0, n, 65536):
        test = np.arange(i, min(n, i+65536), dtype=np.int32)
        idx = locate(test)
        if idx.min() < 0 or idx.max() >= len(base):
            raise ValueError("invalid mask index")
        if np.any(boundary[idx] > test) or np.any(boundary[idx+1] <= test):
            raise ValueError("incorrect mask interval")
    del boundary, blocks

    def lookup(ids):
        idx = locate(ids)
        return masks[idx], delta[idx] + ids

    checked = 0
    for i in range(1, s.shape[1], 16384):
        sl = slice(i, min(i + 16384, s.shape[1]))
        ids = np.arange(sl.start, sl.stop, dtype=np.int32)
        m, k = lookup(ids)
        starts = m & ~(m << 1)
        if np.any(np.bitwise_count(starts) != count[k]):
            raise ValueError("wrong number of labels")
        tags = codes[k]
        required = present[k].astype(np.uint32)
        # When either position 0 or 1 is present its run is the first.
        first_bit = np.uint32(1) << (tags & 15).astype(np.uint32)
        last_bit = np.uint32(1) << last[k].astype(np.uint32)
        join = np.where((m & 3) != 0, first_bit, np.uint32(0)) | np.where(
            (m & newest) != 0, last_bit, np.uint32(0)
        )
        for q in (0, 1):
            dest = s[q, sl]
            if dest.dtype!=np.int32 or dest.shape!=ids.shape or dest.min()<0 or dest.max()>=s.shape[1]:
                raise ValueError("invalid successor")
            dm, dk = lookup(dest)
            exact = (m >> 1) | (newest if q else np.uint32(0))
            added = dm & ~exact
            if np.any(added):
                # A virtual contact may replace two equal parent promises.
                # It must lie strictly inside, with both supports in the
                # original shifted word, before any discards.
                ii = np.flatnonzero(added)
                missing = added[ii]
                support = exact[ii]
                if np.any(missing & ~((support << 1) & (support >> 1))):
                    raise ValueError("unsupported contact")
                def owner(site):
                    # Position j has parent at source position j+1.
                    r = np.bitwise_count(starts[ii] & ((site << 2)-np.uint32(1)))
                    shift = (4 * (np.maximum(r,1)-1)).astype(np.uint64)
                    v = ((tags[ii] >> shift) & 15).astype(np.uint32)
                    if q:
                        v[(site == newest) | (((join[ii] >> v) & 1) != 0)] = 15
                    return v
                while np.any(missing):
                    b = missing & -missing
                    missing ^= b
                    if np.any((b!=0) & (owner(b >> 1) != owner(b << 1))):
                        raise ValueError("different supporting parents")
            need = (required & ~join) | np.uint32(1 << 15) if q else required
            # An added contact has the same parent on its two sides.
            # The first-site lookup at a gap reads its left neighbour.
            unprocessed = dm & ~(dm << 1)
            dest_labels = codes[dk]
            parent = np.zeros(len(m), np.uint64)
            seen = np.zeros(len(m), np.uint32)
            for _ in range((w + 1) // 2):
                if not unprocessed.any():
                    break
                bit = unprocessed & -unprocessed
                unprocessed ^= bit
                # A destination site j < w-1 comes from source site j+1.
                # At the newest site the label will be overwritten by 15.
                r = np.bitwise_count(starts & ((bit << 2) - np.uint32(1)))
                shift = (4 * (np.maximum(r, 1) - 1)).astype(np.uint64)
                p = ((tags >> shift) & 15).astype(np.uint32)
                if q:
                    touched = ((join >> p) & 1) != 0
                    p[(bit == newest) | touched] = 15
                p[bit == 0] = 0
                d = (dest_labels & 15) * 4
                prev = (parent >> d) & 15
                if np.any((prev != 0) & (prev != p)):
                    raise ValueError("invented connection")
                parent |= p.astype(np.uint64) << d
                seen |= np.uint32(1) << p
                dest_labels >>= 4
            if np.any(unprocessed) or np.any((dest != 0) & ((seen & need) != need)):
                raise ValueError("lost a block")
            checked += len(dest)
    if checked != 2 * (s.shape[1] - 1):
        raise ValueError("incomplete audit")
    return checked


def dyadic_parts(bits):
    """Return exact mantissa and exponent+150, including subnormal values."""
    raw = (bits >> np.uint32(23)) & np.uint32(255)
    mantissa = (bits & np.uint32((1 << 23) - 1)).astype(np.uint64) + np.where(
        raw != 0, np.uint64(1 << 23), np.uint64(0)
    )
    return mantissa, np.maximum(raw, 1).astype(np.int16)


def lower_term(bits, ids, factor, parent_exponent, shift):
    """A uint64 lower bound on factor*x[ids] in a row's dyadic unit.

    Positive shifts may be reduced to prevent overflow. Negative shifts
    are exact floor division by a power of two. All intermediates are bounded.
    """
    mantissa, exponent = dyadic_parts(bits[ids])
    term = np.uint64(factor) * mantissa
    delta = exponent - parent_exponent + shift
    # Lower bound for each fixed integer multiplier.
    # Limit positive shifts so even the largest 24-bit term fits.
    limit = 64 - 24 - factor.bit_length()
    if limit >= 0:
        left = term << np.clip(delta,0,limit).astype(np.uint64)
        if delta.min() < 0:
            neg = delta < 0
            left[neg] = term[neg] >> np.minimum(-delta[neg],63).astype(np.uint64)
            left[delta < -63] = 0
        return left
    raise ValueError("insufficient unsigned shift range")


class Inconclusive(Exception):
    """The proposed rate did not pass this sufficient test."""


def scaled_entries(bits, ids):
    # Exact 2^150 times the nonnegative binary32 vector, with no loss
    # even for subnormal values and large exponent differences.
    m, e = dyadic_parts(bits[ids])
    return [a << b for a,b in zip(m.tolist(),e.tolist())]


def horizon(bits, s, roots, p, q, depth):
    """Check the root continuation, with both options below the root."""
    if depth < 1 or not 0 < q <= p:
        raise ValueError("invalid finite horizon")
    # At every level all vacant children precede all occupied children.
    levels = [roots]
    for _ in range(depth):
        ids = levels[-1]
        levels.append(np.concatenate((s[0, ids],s[1, ids])))
    values = scaled_entries(bits, levels.pop())
    power = 1
    while levels:
        ids = levels.pop()
        power *= p
        n = len(ids)
        if len(values) != 2*n:
            raise ValueError("unequal sibling levels")
        keep = scaled_entries(bits, ids)
        for i,x in enumerate(keep):
            wait = power*x
            go = p*values[i]+q*values[i+n]
            # At the root do NOT take the maximum with the old witness.
            keep[i] = max(wait,go) if levels else (go >= wait)
        values = keep
    return np.asarray(values, dtype=bool)


def exact_continuations(bits, s, roots, p, q, counts):
    """Escalate only rows for which a strict extension is still needed."""
    for depth in (2,4,6,8,10,12,14):
        block = max(1, 8192 >> depth)
        ok = np.empty(len(roots),dtype=bool)
        for at in range(0,len(roots),block):
            sl=slice(at,at+block)
            ok[sl]=horizon(bits,s,roots[sl],p,q,depth)
        counts[depth] += int(ok.sum())
        roots = roots[~ok]
        if not len(roots):
            return
    raise Inconclusive("unfinished occupied continuation")


def verify_dyadic(x, s, w, seed, rate, cuts):
    """Prove Q(1/rate)Y >= Y using exact integer lower bounds on every row."""
    p, q = rate.numerator, rate.denominator
    if not (p > 0 and q > 0):
        raise ValueError("nonpositive rate")
    shift = 63 - p.bit_length() - 24
    if (
        shift < 0
        or max(p, q) * ((1 << 24) - 1) >= 1 << 64
        or p * ((1 << 24) - 1) * (1 << shift) >= 1 << 63
    ):
        raise ValueError("integer arithmetic bounds")
    n = s.shape[1]
    if x.dtype != np.float32 or x.shape != (n,):
        raise ValueError("witness shape or type")
    bits = x.view(np.uint32)
    if bits[0] != 0 or bits[seed] == 0:
        raise ValueError("sink or seed weight")
    for i in range(0, n, 65536):
        b = bits[i : i + 65536]
        if np.any(b >> np.uint32(31)) or np.any(((b >> np.uint32(23)) & 255) == 255):
            raise ValueError("negative or nonfinite witness")
    if (
        cuts.shape != (w + 1,)
        or cuts.dtype.kind not in "iu"
        or cuts[0] != 1
        or cuts[-1] != n
        or np.any(cuts[1:] < cuts[:-1])
    ):
        raise ValueError("invalid vacant bands")
    long_rows = 0
    rescued = 0
    counts = [0]*15
    for a, b in pairwise(cuts):
        for i in range(a, b, 65536):
            sl = slice(i, min(i + 65536, b))
            empty = s[0, sl]
            if np.any(empty >= a):
                raise ValueError("vacant edge does not descend")
            mantissa, parent_exponent = dyadic_parts(bits[sl])
            rhs = (np.uint64(p) * mantissa) << np.uint64(shift)
            lower = lower_term(bits, s[1, sl], q, parent_exponent, shift)
            np.minimum(lower, rhs, out=lower)
            part = lower_term(bits, empty, p, parent_exponent, shift)
            lower += np.minimum(part, rhs - lower)
            short = lower == rhs
            if short.all():
                continue
            ids = i + np.flatnonzero(~short)
            roots = ids
            parent_exponent = parent_exponent[~short]
            rhs = rhs[~short]
            lower = np.zeros(len(ids), np.uint64)
            long_rows += len(ids)
            for _ in range(w):
                part = lower_term(bits, s[1, ids], q, parent_exponent, shift)
                lower += np.minimum(part, rhs - lower)
                if (lower == rhs).all():
                    ids = np.empty(0,np.int32)
                    break
                ids = s[0, ids]
                if not ids.any():
                    break
            if ids.any():
                raise ValueError("vacant chain too long")
            if not (lower == rhs).all():
                t = roots[lower < rhs]
                rescued += len(t)
                if rescued > 100000:
                    raise Inconclusive("too many revisits")
                exact_continuations(bits, s, t, p, q, counts)
    if sum(counts)!=rescued:
        raise ValueError("incomplete continuation accounting")
    print("horizon counts",counts,"total",rescued,file=sys.stderr,flush=True)
    return long_rows, shift


def fingerprint(name, array):
    digest = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
    print(name, digest, file=sys.stderr, flush=True)


def compute():
    """Audit the graph and prove Q(1/rate)Y >= Y by exact integer bounds."""
    start = time.perf_counter()
    print("begin setup", WIDTH, BUDGET, TRAIN_WIDTH, STEPS, flush=True, file=sys.stderr)
    table, s, seed, cuts, warm, late = propose_graph(WIDTH, BUDGET, TRAIN_WIDTH)
    for array in (*table, s, cuts):
        array.setflags(write=False)
    del array
    print(
        "live states",
        s.shape[1] - 1,
        "setup seconds",
        time.perf_counter() - start,
        file=sys.stderr,
        flush=True,
    )
    fingerprint("seed", np.array([seed],dtype=np.int64))
    for name, array in zip(("masks", "base", "delta", "codes", "cuts", "graph"), (*table, cuts, s)):
        if name=="graph": graph_digest(array)
        else: fingerprint(name, array)
    checked = audit(table, s, seed, WIDTH)
    del table, array
    print(
        "audited state/choice pairs",
        checked,
        "at seconds",
        time.perf_counter() - start,
        file=sys.stderr,
        flush=True,
    )
    x = iterate(s, seed, cuts, STEPS, initial=warm, late=late)
    del late
    del warm
    # Recreate the directories by the same prefix sums on the same frozen
    # bytes before reading the graph for the integer inequalities.
    s.e.index()
    s.d.index()
    x.setflags(write=False)
    candidate = LOWER
    rate = Fraction(6764, 1329)
    if not Fraction(candidate) <= rate:
        raise ValueError("published rate too high")
    try:
        long_rows, shift = verify_dyadic(x, s, WIDTH, seed, rate, cuts)
    except Inconclusive as why:
        print("first rate inconclusive:", why, file=sys.stderr, flush=True)
        candidate = "5.08953938"
        rate = Fraction(11823, 2323)
        if not Fraction(candidate) <= rate:
            raise ValueError("published rate too high")
        long_rows, shift = verify_dyadic(x, s, WIDTH, seed, rate, cuts)
    if not (Fraction(247886,48705) < Fraction(candidate) <= rate):
        raise ValueError("no strict certified improvement")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    print(
        "verified exact dyadic",
        candidate,
        "expanded rows",
        long_rows,
        "row normalization shift",
        shift,
        "seconds",
        time.perf_counter() - start,
        "peak RSS bytes",
        peak,
        file=sys.stderr,
        flush=True,
    )
    fingerprint("weights", x)
    return candidate


if __name__ == "__main__":
    # Voege and Guttmann (2003) prove the cited upper bound 5.9047.
    print(json.dumps({"interval": [compute(), "5.9047"]}))
