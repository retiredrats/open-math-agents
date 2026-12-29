# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Guillaume Baud and the Left to Solve contributors.
# Modified by retiredrats with Codex from remuonageru, PR #401365,
# commit 31efb0cc544afbb2a7ac8a3d758baa6d963d7848.
# Carry annular numerators through attenuation before rounding, use a
# sharper lens gain, and refine the aperture and transfer tables.
"""Planar Gilbert model. A lower bound with length-dependent transfer weights.

Adapted from flash631, Left to Solve #386341, in turn based on
TataSatyaPratheek #292853 (Apache License 2.0). Changes by Alex-Bouchet:
radial sub-bins and a two-sign aperture credit, monotone averaging, tighter
boundary integration, and an independent credit audit. The signed upper verifier
by flash631 is retained unchanged. Changes by remuonageru from #398847
include both-length banding, a full-sector lens derivative, audited turns,
sparse terminal sums, interpolation and a directed cosine transfer.
See README.md for the proof, references and further credits.
"""

import gc
import json
import os
import sys
import time
from fractions import Fraction
from bisect import bisect_left
from math import factorial, isqrt

for _env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env] = "1"
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions must be enabled.")
if np.dtype(int).itemsize != 8:
    raise RuntimeError("64-bit NumPy integer environment required.")

T0 = time.monotonic()


def log(*args):
    print(f"{time.monotonic() - T0:6.2f}s", *args, file=sys.stderr, flush=True)


def dyadic_cosines(L):
    # Certified dyadics for cos(pi*i/(2L)). Start with endpoints
    # and use the half-angle identity on the first quadrant.
    one = 1 << 100
    memo = {0: (one, one), L: (0, 0), 2*L: (-one, -one)}
    assert L == 256

    def box(j):
        if j not in memo:
            if j > L:
                a,b = box(2*L-j)
                memo[j] = -b,-a
            else:
                a,b = box(2*j)
                memo[j] = (isqrt(one*(one+a)//2), isqrt(one*(one+b)//2)+1)
        return memo[j]

    z = []
    tick = 1 << 48
    for j in range(2*L+1):
        a,b = box(j)
        c = (a+b+tick)//(2*tick)
        assert -2**52 <= c <= 2**52 and (c-1)*tick <= a <= b <= (c+1)*tick
        z.append(c)
    return np.asarray(z+z[-2:0:-1],dtype=np.float64)*2.**-52


def angular_bases(L, out_count, *, modes=None):
    """Doubled real cosine basis for the two reflections."""
    i = np.arange(L+1,dtype=np.int64)[:,None]
    t = np.arange(L//2,dtype=np.int64)[:,None]
    m = np.arange(out_count,dtype=np.int64)[None,:]
    h = np.arange(L if modes is None else modes,dtype=np.int64)[None,:]
    cs = dyadic_cosines(L)
    k_base = 2 * cs[(2*i*h) % (4*L)]
    k_base[[0,L]] *= 0.5
    h_base = 2 * cs[((2*t+1)*h) % (4*L)]
    inv_base = cs[(h.T*(2*m+1)) % (4*L)] / L
    inv_base[0] *= 0.5
    if modes is None:
        return k_base, h_base, inv_base
    return tuple(x.astype(np.float32) for x in (k_base,h_base,inv_base))


def kernel_spectrum(weights, basis):
    """Group frequency first for the batched matrix multiplication."""
    return np.ascontiguousarray((weights.astype(basis.dtype) @ basis).transpose(2, 0, 1))


def angular_sum(kernel, hist, b_count, blocks, bases, *, cached_kernel=None):
    """Sum products over kernel rows using only occupied histogram slots."""
    forward_k, forward_h, inverse = bases
    freq_count = forward_k.shape[1]
    dtype = forward_k.dtype
    y_hat = np.zeros((freq_count, kernel.shape[0], b_count), dtype=dtype)
    for block_index, (k0, k1, local_k, live_b, local_b, src, local_slot) in enumerate(blocks):
        if cached_kernel is None:
            left = kernel_spectrum(kernel[:, k0:k1, :], forward_k)
        else:
            left = cached_kernel[block_index]
        h_src = np.zeros((len(local_k), forward_h.shape[0]), dtype=dtype)
        h_src.ravel()[local_slot] = hist[src]
        h_hat = h_src @ forward_h
        right = np.zeros((freq_count, k1 - k0, len(live_b)), dtype=dtype)
        right[:, local_k, local_b] = h_hat.T
        del h_src, h_hat
        total = left @ right
        del right, left
        total += y_hat[:, :, live_b]
        y_hat[:, :, live_b] = total
    result = np.ascontiguousarray((y_hat.transpose(1, 2, 0) @ inverse).transpose(0, 2, 1))
    return result


def lower_bound():
    LAM, DEN = 91655, 100000
    S_bins, D_bins, fine_subdiv = 60, 4, 4
    # Divisibility-aligned grid parameters
    F, L, N, M = 128, 256, 384, 1024
    RB = 2 * N       # 768 = 2 * N = 6 * F = 32 * J
    U = 512          # radial integration bins in regular kernel
    J = 24           # u = |P - B| chord distance buckets
    R_H = 64         # r, d bins in 4D B-not-in-D_P tax
    NU = 96          # s bins in 4D tax (N // NU = 4)
    NA = 64          # angular half-quadrant bins in 4D tax
    NQ = 16          # q = |C - P| bins on [1, 2]
    NAP = 16         # |alpha_P| bins on [0, 3*pi/4]
    N_SP = 32        # s' bins in 4D tax
    N_DEL = 64       # |phi - gamma| bins on [0, pi]
    N_GAM = 64       # gamma bins on [0, pi/2]
    LCM = 384        # common denominator for tax grids

    D = 12000
    STEP_H = 40      # coarse weight levels in 4D tax: D_H = 300
    D_H = D // STEP_H
    K = 16000
    K_REG_MAX = 4 * K
    RF = 16 * N      # fine lens distance grid
    FINE_E = 50000   # fine exponential factors fit in uint16
    T = 65536
    S = 10**9
    P0, P1 = 3141592653, 3141592654
    G, E = 100000, 1000000
    E_H = 1000

    L_ACT = (2 * L + 2) // 3 + 1  # 172 (covers [0, 2*pi/3])
    M_PER_L = M // L              # 4
    M_ACT = L_ACT * M_PER_L       # 688

    # Exact integer contraction denominator: Z0 <= 2 * N^2 * M * K / (lambda * pi)
    Z0 = 2 * N * N * M * K * DEN * S // (LAM * P1)

    # Verify all divisibility and 64-bit integer overflow invariants upfront
    assert N % F == 0 and M % L == 0 and T % (2 * L) == 0 and (L & (L - 1)) == 0
    assert RB % F == 0 and RB % N == 0 and RB % J == 0 and RB % D_bins == 0
    assert R_H % D_bins == 0 and N % NU == 0 and (T // 2) % NA == 0 and (3 * T // 4) % NAP == 0
    assert T % N_DEL == 0 and (T // 2) % N_GAM == 0 and D % STEP_H == 0
    assert LCM % R_H == 0 and LCM % NU == 0 and LCM % F == 0 and LCM % N == 0
    assert LCM % NQ == 0 and LCM % J == 0 and LCM % N_SP == 0
    assert 0 < LAM <= DEN and 0 < S_bins <= N
    assert fine_subdiv in (2, 4) and RF % (fine_subdiv * N) == 0 and T % (fine_subdiv * M) == 0
    assert 0 < K_REG_MAX <= 65535 and 0 < FINE_E <= 65535
    assert 9 * RF * RF * (S + 12) < 2**63
    assert 9 * RF * RF * (S // 1000) < 2**63
    assert RB * (S + 12) * E < 2**63
    assert 2 * N * N * M * D * K_REG_MAX < 2**63
    assert D * FINE_E + FINE_E < 2**63
    assert (fine_subdiv**3) * (2 * N - 1) * FINE_E < 2**63
    assert D * Z0 < 2**63
    assert 4 * RB * RB * U * U * (S // 1000) < 2**63
    assert 9 * RB * RB * (S + 12) < 2**63
    assert 9 * RB**3 * (S + 12) < 2**63
    assert J * J * (S * RB * RB + 1) < 2**63
    assert 6 * T * U * U * (G * LAM * P1 // (DEN * S) + 1) < 2**63
    assert 9 * S * LCM * LCM < 2**63
    assert 2 * LCM * (S + 12) * E < 2**63
    assert 2 * T * R_H * (4 * R_H) * (D * E_H) < 2**63
    assert S * DEN % G == 0
    assert L // 2 < 256

    def ix(n):
        return np.arange(n, dtype=np.int64)

    def ceildiv(x, den):
        return -((-x) // den)

    # --- 1. Exact integer scalar tables (cosine, arccos, arctan, exp) ---
    def cosine(i, d):
        """Approximate S * cos(pi * i / d) for i in [0, d]. Proven error <= 12."""
        x = P0 * np.minimum(i, d - i) // d
        y = S
        for j in range(20, 0, -2):
            y = S - (y * x // (S * j)) * x // (S * (j - 1))
        return np.where(2 * i <= d, y, -y)

    COS = cosine(ix(T + 1), T)
    LO = np.minimum.accumulate(COS - 12)
    HI = np.maximum.accumulate((COS + 12)[::-1])[::-1]
    assert LO[0] <= S and HI[0] >= S and LO[T // 2] <= 0 <= HI[T // 2]

    def arclo(num, den):
        """Exact lower bound (in pi/T units) on arccos(clip(num/den, -1, 1)) for den > 0."""
        val = ceildiv(num * (S // 1000), den) * 1000
        j = np.searchsorted(-LO, -val, side="right") - 1
        return np.where(num <= -den, T, np.maximum(0, j))

    def archi(num, den):
        """Exact upper bound (in pi/T units) on arccos(clip(num/den, -1, 1)) for den > 0."""
        return T - arclo(-num, den)

    def cap_hi(d, r_lo, r_hi, disk_radius):
        """Upper angular half-width over a radial interval at fixed d >= disk_radius."""
        c = d * d - disk_radius * disk_radius

        def at_radius(r):
            return archi(c + r * r, np.maximum(1, 2 * d * r))

        endpoints = np.maximum(at_radius(r_lo), at_radius(r_hi))
        critical = (r_lo * r_lo <= c) & (c <= r_hi * r_hi)
        critical_hi = T // 2 - arclo(disk_radius, d)
        return np.where(critical, np.maximum(endpoints, critical_hi), endpoints)

    tj = ix(T // 2)
    sin_lo_t = np.maximum(0, LO[T // 2 - tj])
    sin_hi_t = np.maximum(0, HI[T // 2 - tj])
    cos_lo_t = LO[tj]
    cos_hi_t = np.maximum(1, HI[tj])
    TAN_LO = np.maximum.accumulate(sin_lo_t * E // cos_hi_t)
    TAN_HI = np.maximum.accumulate(
        np.where(cos_lo_t > 0, ceildiv(sin_hi_t * E, np.maximum(1, cos_lo_t)), 10**15)
    )
    assert TAN_LO[0] == 0 and TAN_LO[-1] > 10**9

    def atan_lo(num, den):
        """Exact lower bound (in pi/T units) on arctan(num / den) for num >= 0, den > 0."""
        val = (num * E) // den
        return np.maximum(0, np.searchsorted(TAN_HI, val, side="right") - 1)

    def atan_hi(num, den):
        """Exact upper bound (in pi/T units) on arctan(num / den) for num >= 0, den > 0."""
        val = ceildiv(num * E, den)
        return np.minimum(T // 2, np.searchsorted(TAN_LO, val, side="left"))

    def exp_tables():
        """Exact lower/upper bounds on E * exp(-i / G) for i in [0, 2*G]."""
        ts = ix(2 * G + 1)
        scale = 10**11
        y = np.full(2 * G + 1, scale, dtype=np.int64)
        for j in range(20, 0, -1):
            y = scale - (y * ts) // (j * G)
        exp_hi = np.maximum.accumulate(ceildiv(y + 12, scale // E)[::-1])[::-1]
        exp_lo = np.minimum.accumulate(np.maximum(0, (y - 12) // (scale // E)))
        assert exp_lo[0] <= E <= exp_hi[0] and np.all(exp_lo <= exp_hi)
        return exp_lo, exp_hi

    EXP_LO, EXP_HI = exp_tables()

    def lens_1_s_upper_G(d_num, s_num, den):
        """Certified upper bound on G * lam * |D_1 cap B(d/den, s/den)| for d >= den >= s > 0."""
        d = np.asarray(d_num, dtype=np.int64)
        s = np.asarray(s_num, dtype=np.int64)
        nonempty = d < den + s
        n1 = d * d + den * den - s * s
        d1 = 2 * d * den
        t1_lo = arclo(n1, d1)
        t1_hi = archi(n1, d1)
        n2 = d * d + s * s - den * den
        d2 = np.maximum(1, 2 * d * s)
        t2_hi = archi(n2, d2)
        sin1_lo = np.minimum(
            np.maximum(0, LO[np.abs(T // 2 - t1_lo)]),
            np.maximum(0, LO[np.abs(T // 2 - t1_hi)]),
        )
        term1 = ceildiv(P1 * t1_hi, T) * (den * den)
        term2 = ceildiv(P1 * t2_hi, T) * (s * s)
        term3 = d * den * sin1_lo
        area_scaled = np.maximum(0, term1 + term2 - term3)
        area_S = ceildiv(area_scaled, den * den)
        res = ceildiv(area_S * LAM, (S * DEN) // G)
        return np.where(nonempty, res, 0)

    def fine_lens_factors():
        """Upper bounds on exp(-lambda * unit/radius-s lens), scaled by FINE_E."""
        d = RF + ix(RF + 1)[None, :]
        n_radii = fine_subdiv * N
        factors = np.full((n_radii, RF + 1), FINE_E, dtype=np.uint16)
        for i0 in range(1, n_radii, 16):
            i1 = min(n_radii, i0 + 16)
            s = (ix(i1 - i0) + i0)[:, None] * (RF // n_radii)
            t1_lo = arclo(d * d + RF * RF - s * s, 2 * d * RF)
            t1_hi = archi(d * d + RF * RF - s * s, 2 * d * RF)
            t2_lo = arclo(d * d + s * s - RF * RF, 2 * d * s)
            sin1_hi = HI[T // 2 - np.minimum(T // 2, t1_hi)]
            term1 = (P0 * t1_lo // T) * (RF * RF)
            term2 = (P0 * t2_lo // T) * (s * s)
            term3 = d * RF * sin1_hi
            area_S = np.maximum(0, term1 + term2 - term3) // (RF * RF)
            x = np.where(d < RF + s, area_S * LAM // ((S * DEN) // G), 0)
            assert int(x.min()) >= 0 and int(x.max()) <= 2 * G
            factors[i0:i1] = np.minimum(FINE_E, ceildiv(FINE_E * EXP_HI[x], E))
        return factors

    # --- 2. Non-uniform s cuts and the adaptive grid for the outer center C_+ ---
    def make_s_cuts():
        raw = [0]
        for k in range(1, S_bins):
            c = (3 * (N * k // S_bins) + 7 * isqrt(N * N * k // S_bins) + 5) // 10
            c = max(raw[-1] + 1, min(N - (S_bins - k), c))
            raw.append(c)
        raw.append(N)
        return raw

    s_cuts = make_s_cuts()
    s_cuts_arr = np.array(s_cuts[:-1], dtype=np.int64)
    s_upper_rb = np.array([2 * c for c in s_cuts[1:]], dtype=np.int64)
    ds_rb = np.array([2 * (s_cuts[k + 1] - s_cuts[k]) for k in range(S_bins)], dtype=np.int64)
    ds_max_rb = int(ds_rb.max())

    eta_f = Fraction(1, 2 * N)
    pi_hi = Fraction(P1, S)
    tau_f = pi_hi / (2 * M)
    e_c_f = eta_f + tau_f + tau_f * tau_f / 2 + Fraction(20, S) + Fraction(1, 2 * N * S)
    x_max_f = e_c_f / Fraction(4, 5)
    assert x_max_f < Fraction(1, 100)
    DELTA_NUM_F = e_c_f * (1 + x_max_f * x_max_f)
    DELTA_CONST = int(DELTA_NUM_F * RB * S * T // P0) + 1
    R_SHIFT_RB = int(ceildiv((Fraction(1, N) + pi_hi / M + Fraction(100, S)) * RB, 1))
    assert R_SHIFT_RB == 5

    def build_r_grids():
        flat_cuts = list(range(RB, 1230, 12)) + list(range(1230, 2 * RB + 1, 18))
        if flat_cuts[-1] != 2 * RB:
            flat_cuts.append(2 * RB)
        flat_cuts = np.array(flat_cuts, dtype=np.int64)

        row_meta = []
        for j in range(len(flat_cuts) - 1):
            row_meta.append((-1, int(flat_cuts[j]), min(2 * RB, int(flat_cuts[j + 1]) + R_SHIFT_RB), ds_max_rb))

        per_s = []
        for sk in range(S_bins):
            s_upper = int(s_upper_rb[sk])
            r_top = RB + s_upper
            cuts = [RB]
            if s_upper >= (65 * RB) // 100:
                st1, st2, st3 = 3, 6, 12
            elif s_upper >= (35 * RB) // 100:
                st1, st2, st3 = 5, 8, 14
            else:
                st1, st2, st3 = 8, 12, 18
            cur = RB + st1
            while cur < r_top:
                cuts.append(cur)
                if cur < (130 * RB) // 100:
                    cur += st1
                elif cur < (160 * RB) // 100:
                    cur += st2
                else:
                    cur += st3
            cuts.append(r_top)
            arr = np.array(cuts, dtype=np.int64)
            start_idx = len(row_meta)
            for j in range(len(arr) - 1):
                rhi = min(2 * RB, int(arr[j + 1]) + R_SHIFT_RB)
                row_meta.append((sk, int(arr[j]), rhi, int(ds_rb[sk])))
            per_s.append((start_idx, arr))
        return flat_cuts, per_s, row_meta

    flat_cuts, per_s_raw, row_meta_raw = build_r_grids()
    N_K = len(row_meta_raw)
    assert N_K < 32767
    n_flat = len(flat_cuts) - 1

    sort_keys = []
    for k_old, (sk, rlo, _, _) in enumerate(row_meta_raw):
        key = rlo - (int(s_upper_rb[sk]) if sk >= 0 else RB)
        sort_keys.append((key, sk, rlo, k_old))
    sort_keys.sort()
    old_to_new = np.empty(N_K, dtype=np.int32)
    row_meta = []
    for k_new, (_, _, _, k_old) in enumerate(sort_keys):
        old_to_new[k_old] = k_new
        row_meta.append(row_meta_raw[k_old])

    r_lo_all = np.array([m[1] for m in row_meta], dtype=np.int64)
    r_hi_all = np.array([m[2] for m in row_meta], dtype=np.int64)
    ds_all = np.array([m[3] for m in row_meta], dtype=np.int64)
    sk_all = np.array([m[0] for m in row_meta], dtype=np.int64)

    assert int(r_lo_all.min()) >= RB
    delta_all = ceildiv(DELTA_CONST, r_lo_all) + 1
    step = T // L  # 256

    ds_lvls = sorted(set(min(ds_max_rb, v) for v in (14, 18, 22, 26, 34, 46, ds_max_rb)))
    ch_keys = []
    ch_s_groups = {}
    for k in range(N_K):
        rlo_q = (int(r_lo_all[k]) // 6) * 6
        rhi_q = int(ceildiv(int(r_hi_all[k]), 6)) * 6
        ds_q = next(v for v in ds_lvls if int(ds_all[k]) <= v)
        sk = int(sk_all[k])
        key = (rlo_q, rhi_q, ds_q, sk >= 0)
        ch_keys.append(key)
        ch_s_groups.setdefault(key, set()).add(sk)
    ch_keys_sorted = sorted(ch_s_groups)
    ch_key_to_id = {key: i for i, key in enumerate(ch_keys_sorted)}
    ch_meta = []
    for key in ch_keys_sorted:
        rlo_q, rhi_q, ds_q, active = key
        s_peak = 0
        mix = Fraction(0)
        neg = 0
        if active:
            pairs = [(int(s_upper_rb[sk]), int(ds_rb[sk])) for sk in ch_s_groups[key]]
            s_peak = max(upper for upper, ds in pairs)
            mix = max(Fraction(ds, upper) for upper, ds in pairs)
            neg = min(ds * (upper - ds) for upper, ds in pairs)
        ch_meta.append((rlo_q, rhi_q, int(ceildiv(DELTA_CONST, rlo_q)) + 1, ds_q, s_peak, mix.numerator, mix.denominator, neg))
    ch_id_of_k = np.array([ch_key_to_id[key] for key in ch_keys], dtype=np.int32)
    N_CH_RAW = len(ch_meta)

    # --- 3. Exact integer chord table ch_bin_tbl (F, N_CH, L+1) with dead-row pruning ---
    ch_rlo = np.array([c[0] for c in ch_meta], dtype=np.int64)
    ch_rhi = np.array([c[1] for c in ch_meta], dtype=np.int64)
    ch_del = np.array([c[2] for c in ch_meta], dtype=np.int64)
    ch_ds = np.array([c[3] for c in ch_meta], dtype=np.int64)
    ch_s_peak = np.array([c[4] for c in ch_meta], dtype=np.int64)
    ch_mix_num = np.array([c[5] for c in ch_meta], dtype=np.int64)
    ch_mix_den = np.array([c[6] for c in ch_meta], dtype=np.int64)
    ch_neg = np.array([c[7] for c in ch_meta], dtype=np.int64)

    lo_ang_ch = np.maximum(0, (ix(L + 1)[None, :] - 1) * step - ch_del[:, None])
    ca_ch = HI[lo_ang_ch]
    phi_hi_ch = T // 2 - arclo(ch_s_peak, ch_rlo)
    alpha_lo_ch = np.maximum(0, lo_ang_ch - phi_hi_ch[:, None])
    ca_ab = HI[alpha_lo_ch]

    u_lim_num = (ix(J)[None, :] + 1) * RB - J * ch_ds[:, None]
    ch_cuts = np.where(u_lim_num > 0, S * np.maximum(0, u_lim_num) ** 2, -1)
    ch_direct_cuts = S * ((ix(J) + 1) * RB) ** 2
    a_step_rb = RB // F  # 6

    ch_bin_raw = np.full((F, N_CH_RAW, L + 1), 255, dtype=np.uint8)
    d2_cap_lim = S * RB * RB + 1
    for ai in range(F):
        a0 = ai * a_step_rb
        a1 = (ai + 1) * a_step_rb
        d2 = np.maximum(
            np.maximum(
                S * (a0 * a0 + ch_rlo[:, None] ** 2) + 2 * a0 * ch_rlo[:, None] * ca_ch,
                S * (a0 * a0 + ch_rhi[:, None] ** 2) + 2 * a0 * ch_rhi[:, None] * ca_ch,
            ),
            np.maximum(
                S * (a1 * a1 + ch_rlo[:, None] ** 2) + 2 * a1 * ch_rlo[:, None] * ca_ch,
                S * (a1 * a1 + ch_rhi[:, None] ** 2) + 2 * a1 * ch_rhi[:, None] * ca_ch,
            ),
        )
        d2_c = np.minimum(d2, d2_cap_lim)
        j2_d2 = (J * J) * d2_c
        ub = np.sum(j2_d2[:, :, None] > ch_cuts[:, None, :], axis=2)
        # The displacement from C_+ to C_- interpolates toward B with
        # fraction ds/s_+. Bound the squared distance at both endpoints.
        # sin(phi_+) <= s_+/r, hence alpha >= beta - phi_+.
        db2_hi = np.maximum(
            S * a1 * a1,
            np.maximum(S * (a0 * a0 + RB * RB) + 2 * a0 * RB * ca_ab,
                       S * (a1 * a1 + RB * RB) + 2 * a1 * RB * ca_ab),
        )
        dx = np.maximum(0, db2_hi - d2)
        endpoint = d2 + ceildiv(dx * ch_mix_num[:, None], ch_mix_den[:, None]) - S * ch_neg[:, None]
        d2_end = np.where(ch_s_peak[:, None] > 0, np.maximum(d2, endpoint), d2_cap_lim)
        j2_end = (J * J) * np.minimum(d2_end, d2_cap_lim)
        ub_end = np.sum(j2_end[:, :, None] > ch_direct_cuts[None, None, :], axis=2)
        ub = np.minimum(ub, ub_end)
        ch_bin_raw[ai] = np.where(ub < J, ub, 255).astype(np.uint8)

    has_ch = np.any(ch_bin_raw < 255, axis=(0, 2))
    live_ch = np.where(has_ch)[0]
    old_ch_to_new = np.full(N_CH_RAW, -1, dtype=np.int32)
    old_ch_to_new[live_ch] = np.arange(len(live_ch), dtype=np.int32)
    ch_bin_tbl = np.ascontiguousarray(ch_bin_raw[:, live_ch, :])
    ch_id_live_of_k = old_ch_to_new[ch_id_of_k]
    N_CH = len(live_ch)
    del ch_bin_raw
    log(f"Grid F={F} L={L} N={N} M={M} RB={RB} S={S_bins} D_bins={D_bins} N_K={N_K} N_CH={N_CH}/{N_CH_RAW} LAM={LAM}/{DEN}")

    # --- 4. Exact integer hinge() and regular kernel K_all (F, N_K, L+1) in uint16 ---
    def hinge_int(h, w, delta):
        Ra = h.shape[0]
        t = np.maximum(0, h - delta[:, None])
        assert step == 256
        i, a = t >> 8, t & 255
        width = 2 * L + 2
        # Both nonnegative histograms together sum to step*U**2
        # per row. These integers are exactly representable.
        assert step * U * U < 2**52
        j = (i + ix(Ra)[:, None] * width).ravel()
        a0 = np.bincount(j, weights=(w*(step-a)).ravel(), minlength=Ra*width)
        a1 = np.bincount(j+1, weights=(w*a).ravel(), minlength=Ra*width)
        hist = (a0+a1).astype(np.int64).reshape(Ra,width)
        c = np.cumsum(hist[:, ::-1], axis=1)
        return np.cumsum(c, axis=1)[:, ::-1][:, 2 : L + 1]

    def build_K_all():
        t_k = time.monotonic()
        u = ix(U)[None, :]
        w_u = 2 * u + 1
        a_i = ix(F)[:, None]
        q_lo = arclo(
            (F * F - a_i * a_i) * U * U - u * u * F * F,
            np.maximum(1, 2 * a_i * u * F * U),
        )
        q_lo[:, 0] = 0
        q_lo[0, :] = 0

        glp1 = ceildiv(G * LAM * P1, DEN * S)
        area_den = 2 * T * U * U
        K_all = np.empty((F, N_K, L + 1), dtype=np.uint16)

        def chord_mask_for(ai, cid_arr):
            live = cid_arr >= 0
            out = np.zeros((len(cid_arr), L + 1), dtype=bool)
            if np.any(live):
                out[live] = ch_bin_tbl[ai, cid_arr[live], :] < 255
            return out

        flat_new = np.where(sk_all == -1)[0]
        if len(flat_new) > 0:
            cid_f = ch_id_live_of_k[flat_new]
            for ai in range(F):
                K_all[ai, flat_new, :] = np.where(chord_mask_for(ai, cid_f), 0, K).astype(np.uint16)

        for sk in range(S_bins):
            rows_k = np.where(sk_all == sk)[0]
            if len(rows_k) == 0:
                continue
            Ra = len(rows_k)
            s_upper = int(s_upper_rb[sk])
            rlo_a = r_lo_all[rows_k][:, None]
            da = delta_all[rows_k]
            cid_sl = ch_id_live_of_k[rows_k]

            # The cosine increases with r >= 1. Its minimum at this lower r
            # occurs at u = sqrt(r^2 - s_upper^2), clipped to the radial bin.
            k_sq = rlo_a * rlo_a - s_upper * s_upper
            vertex_sq = k_sq * (U * U)
            left_sq = (u * RB) ** 2
            right_sq = ((u + 1) * RB) ** 2
            endpoint = np.where(vertex_sq < left_sq, u, u + 1)
            end_num = vertex_sq + (endpoint * RB) ** 2
            end_den = np.maximum(1, 2 * rlo_a * endpoint * RB * U)
            inside = (left_sq <= vertex_sq) & (vertex_sq <= right_sq)
            sqrt_scale = 1024
            root_lo = np.array([isqrt(int(x) * sqrt_scale**2) for x in k_sq[:, 0]], dtype=np.int64)[:, None]
            p_hi = archi(np.where(inside, root_lo, end_num), np.where(inside, sqrt_scale * rlo_a, end_den))
            assert int(p_hi.min()) >= 0 and int(p_hi.max()) <= T // 2 + 1
            total_p = 2 * np.sum(w_u * p_hi, axis=1)[:, None]
            lens_cap = lens_1_s_upper_G(rlo_a, s_upper, RB)

            high = (ix(L - 1)[None, :] + 1) * step + da[:, None]
            for ai in range(F):
                h = p_hi + q_lo[ai]
                coef = np.empty((Ra, L + 1), dtype=np.int64)
                a_p = hinge_int(h, w_u, da) - hinge_int(np.abs(p_hi - q_lo[ai]), w_u, da)
                a_p += np.sum(w_u * (h - 2 * T), axis=1)[:, None] + high * (U * U)
                coef[:, :-2] = a_p + hinge_int(2 * T - h, w_u, da)
                coef[:, -2:] = 2 * np.sum(w_u * np.maximum(0, h - T), axis=1)[:, None]
                assert int(coef.min()) >= 0 and np.all(coef <= total_p)
                # Subtract the guaranteed arc outside D_Z from the enlarged arc.
                # The whole outer unit/radius-s lens is a second upper bound.
                x = np.minimum(lens_cap, ceildiv((total_p - coef) * glp1, area_den))
                assert int(x.min()) >= 0 and int(x.max()) <= 2 * G
                assert int(EXP_LO[x].min()) > 0
                val = ceildiv(K * E, EXP_LO[x])
                assert int(val.min()) >= K and int(val.max()) <= K_REG_MAX
                K_all[ai, rows_k, :] = np.where(chord_mask_for(ai, cid_sl), 0, val).astype(np.uint16)

        log(f"Exact integer K_all built in {time.monotonic() - t_k:.2f}s ({K_all.nbytes / 1e6:.1f} MB)")
        return K_all

    K_all = build_K_all()

    # --- 5. Exact integer state reachability, c_half_lo, and d_bin bounds ---
    reach = np.zeros((F, L_ACT, N), dtype=bool)
    c_half_E = np.zeros((F, L_ACT, N), dtype=np.int32)
    db_lo = np.zeros((F, L_ACT, N), dtype=np.uint8)
    db_hi = np.zeros((F, L_ACT, N), dtype=np.uint8)
    b0_st = ix(N)[None, :] * 2
    b1_st = (ix(N)[None, :] + 1) * 2
    cos_al_hi = HI[ix(L_ACT) * step][:, None]
    cos_al_lo = LO[(ix(L_ACT) + 1) * step][:, None]
    r_grid_sq = S * ((RB + ix(RB + 1)) ** 2)
    db_step = RB // D_bins
    a_step_st = RB // F
    for ai in range(F):
        a0_v = ai * a_step_st
        a1_v = (ai + 1) * a_step_st
        d2_hi = S * (a1_v * a1_v + b1_st * b1_st) + 2 * a1_v * b1_st * cos_al_hi
        d2_lo = S * (a0_v * a0_v + b0_st * b0_st) + 2 * a0_v * b0_st * cos_al_lo
        reach[ai] = d2_hi > S * RB * RB
        r_lo_sl = RB + np.maximum(0, np.searchsorted(r_grid_sq, d2_lo, side="right") - 1)
        r_hi_sl = RB + np.minimum(RB, np.searchsorted(r_grid_sq, d2_hi, side="left"))
        lens_sl = lens_1_s_upper_G(r_lo_sl, b1_st, RB)
        assert int(lens_sl.max()) <= 2 * G
        c_half_E[ai] = EXP_LO[lens_sl].astype(np.int32)
        dl = np.minimum(D_bins - 1, (r_lo_sl - RB) // db_step)
        dh = np.minimum(D_bins - 1, np.maximum(0, ceildiv(r_hi_sl - RB, db_step) - 1))
        db_lo[ai] = dl.astype(np.uint8)
        db_hi[ai] = np.maximum(dl, dh).astype(np.uint8)
    assert int(c_half_E[reach].min()) > 0

    # --- 6. Compact (N, S_bins, M_ACT) geometry cache + boundary weights + enclosure checks ---
    t_b = time.monotonic()
    l_sub = T // M  # 64
    cos_lo_m = np.minimum(S, HI[ix(M_ACT) * l_sub])
    cos_hi_m = LO[(ix(M_ACT) + 1) * l_sub]
    co_mid = cosine(2 * ix(M_ACT) + 1, 2 * M)
    si_mid = cosine(np.abs(M - 2 * ix(M_ACT) - 1), 2 * M)
    ang_cut = (ix(L // 2 - 1) + 1) * (T // L)
    tan_cuts = COS[T // 2 - ang_cut] * E // COS[ang_cut]
    assert np.all(np.diff(tan_cuts) > 0) and np.all(si_mid > 0)

    s_upper_sk_col = s_upper_rb[:, None]
    s1_row_rb = (2 * (ix(N) + 1))[:, None]
    turn_x_sk = s_upper_sk_col * co_mid[None, :]
    turn_y_sk = s_upper_sk_col * si_mid[None, :]

    flat_sq_cuts = S * (flat_cuts[1:] ** 2)
    flat_new_ids = old_to_new[:n_flat]
    per_s_sq = []
    for start_old, arr in per_s_raw:
        n_loc = len(arr) - 1
        per_s_sq.append((S * (arr[1:] ** 2), old_to_new[start_old : start_old + n_loc]))

    ki_sk = np.full((N, S_bins, M_ACT), -1, dtype=np.int16)
    phi_sk = np.zeros((N, S_bins, M_ACT), dtype=np.uint8)
    m_good = np.zeros((N, N), dtype=np.uint16)
    fine_exp = np.empty((N, N, M_ACT), dtype=np.uint16)
    fine_factor_table = fine_lens_factors()
    subangle = (ix(M_ACT)[None, :] * fine_subdiv + ix(fine_subdiv)[:, None]) * (T // (M * fine_subdiv))
    fine_cos_hi = np.minimum(S, HI[subangle])
    k_min_f = np.full(N_K, FINE_E, dtype=np.uint16)

    # q indexes the upper endpoints in each b bin, H-1 the original one.
    H, R = 12, 24
    assert R % H == 0 and R**2 * (2*N) * T < 2**63
    assert 3 * (R*N)**2 * (S//1000) < 2**63
    radii = ix(R*N) + 1
    shell = (2*radii - 1).reshape(N, R)
    loss_rows = []
    s_to_group = np.repeat(ix(S_bins), np.diff(s_cuts))

    def apertures(bi):
        # Common grid R*N for b and s. At fixed s the largest admissible
        # unsigned turn is increasing in b, and likewise in s.
        b = bi*R + (ix(H)[:, None]+1)*(R//H)
        s = radii[None, :]
        return T - arclo(b*b + s*s - (R*N)**2, 2*b*s)

    nu_l = ix(M_ACT) * l_sub
    m_idx_row = ix(M_ACT)[None, :]
    part_bi, part_si, part_mi, part_wt = [], [], [], []

    for bi in range(N):
        b0_rb = 2 * bi
        b1_rb = 2 * (bi + 1)
        bm_rb = 2 * bi + 1

        d2_C_hi = S * (b1_rb * b1_rb + s1_row_rb * s1_row_rb) + 2 * b1_rb * s1_row_rb * cos_lo_m[None, :]
        good = d2_C_hi > S * RB * RB
        mg = np.sum(good, axis=1)
        assert np.all(good == (m_idx_row < mg[:, None]))
        m_good[bi] = mg.astype(np.uint16)
        gs, gm = np.where(good)
        gs = gs.astype(np.int64, copy=False)

        b1_f = (bi + 1) * (RF // N)
        fine_total = np.zeros(len(gs), dtype=np.int64)
        corner_factor = np.full((N, M_ACT), FINE_E, dtype=np.uint16)
        for radial_sub in range(fine_subdiv):
            subrow = fine_subdiv * gs + radial_sub
            s_lo = subrow * (RF // (fine_subdiv * N))
            radial_weight = 2 * subrow + 1
            for angular_sub in range(fine_subdiv):
                c_hi = fine_cos_hi[angular_sub, gm]
                # If the opposite endpoint is larger it is below
                # the unit cutoff. A floating seed only proposes a
                # grid radius. The integer tests prove its direction.
                d_hi = S*(b1_f*b1_f+s_lo*s_lo) + (2*b1_f*s_lo)*c_hi
                d_hi = np.maximum(d_hi, S*RF**2)
                proposal = np.sqrt(d_hi/S).astype(np.int64)
                assert int(proposal.min())>=RF-1 and int(proposal.max())<=2*RF
                outer = proposal + (S*proposal**2 < d_hi)
                assert int(outer.max())<=2*RF and np.all(S*outer**2 >= d_hi)
                fine_r = outer-RF
                factor = fine_factor_table[subrow, fine_r]
                fine_total += radial_weight * factor
                if radial_sub == 0 and angular_sub == 0:
                    corner_factor[gs, gm] = factor
        fine_exp[bi].fill(FINE_E)
        # The h radial shell weights sum to h^2(2i+1); each is repeated
        # for the h equal angle subintervals.
        denom = fine_subdiv**3 * (2 * gs + 1)
        fine_exp[bi, gs, gm] = np.minimum(corner_factor[gs, gm], ceildiv(fine_total, denom))

        d2_upper_hi = np.maximum(
            S * (b0_rb * b0_rb + s_upper_sk_col**2) + 2 * b0_rb * s_upper_sk_col * cos_lo_m[None, :],
            S * (b1_rb * b1_rb + s_upper_sk_col**2) + 2 * b1_rb * s_upper_sk_col * cos_lo_m[None, :],
        )
        den_mid = np.maximum(1, bm_rb * S + turn_x_sk)
        phi_b = np.searchsorted(tan_cuts, (turn_y_sk * E) // den_mid)
        assert np.all(atan_lo(turn_y_sk, den_mid) >= np.maximum(0, phi_b * step - 1))
        assert np.all(atan_hi(turn_y_sk, den_mid) <= np.minimum(T // 2, (phi_b + 1) * step + 1))
        phi_sk[bi] = phi_b.astype(np.uint8)

        # Each valid C remains outside D_A as s grows to the coarse group's
        # upper endpoint. On that region r^2 is increasing with b as well.
        c_lo = cos_hi_m[None, :]
        d2_b0 = S * (b0_rb * b0_rb + s_upper_sk_col**2) + 2 * b0_rb * s_upper_sk_col * c_lo
        d2_lo_sk = np.maximum(S * RB * RB, d2_b0)

        for sk in range(S_bins):
            mg_sk = int(mg[s_cuts[sk] : s_cuts[sk + 1]].max())
            if mg_sk == 0:
                continue
            d2h = d2_upper_hi[sk, :mg_sk]
            d2l = d2_lo_sk[sk, :mg_sk]
            sq_cuts, new_ids = per_s_sq[sk]
            in_act = d2l < sq_cuts[-1]
            loc = np.minimum(len(sq_cuts) - 1, np.searchsorted(sq_cuts, d2l, side="right"))
            fi = np.minimum(n_flat - 1, np.searchsorted(flat_sq_cuts, d2l, side="right"))
            k_row = np.where(in_act, new_ids[loc], flat_new_ids[fi])
            ki_sk[bi, sk, :mg_sk] = k_row.astype(np.int16)

            c_row = ch_id_of_k[k_row]
            assert np.all(d2h <= S * (r_hi_all[k_row] ** 2)), f"r_hi failed at bi={bi}, sk={sk}"
            assert np.all(d2h <= S * (ch_rhi[c_row] ** 2)), f"ch_rhi failed at bi={bi}, sk={sk}"
            assert np.all(S * (r_lo_all[k_row] ** 2) <= d2l), (
                f"r_lo enclosure failed at bi={bi}, sk={sk}"
            )
            assert np.all(S * (ch_rlo[c_row] ** 2) <= d2l), (
                f"ch_rlo enclosure failed at bi={bi}, sk={sk}"
            )
            assert np.all(d2l[~in_act] >= S * (RB + s_upper_rb[sk]) ** 2)
            assert np.all(int(ds_rb[sk]) <= ds_all[k_row]) and np.all(int(ds_rb[sk]) <= ch_ds[c_row])
            c_active = c_row[in_act]
            s1 = int(s_upper_rb[sk])
            ds = int(ds_rb[sk])
            assert np.all(s1 <= ch_s_peak[c_active])
            assert np.all(ds * ch_mix_den[c_active] <= s1 * ch_mix_num[c_active])
            assert np.all(ch_neg[c_active] <= ds * (s1 - ds))

        theta = apertures(bi).reshape(H, N, R)
        assert np.all(theta[1:] >= theta[:-1]) and int(theta.max()) <= M_ACT*l_sub
        prev = bi * F // N
        assert np.all(reach[prev, gm // M_PER_L, gs])
        # Only where an upper area bound changes do we need to remember
        # the individual sectors. The upper bounds are monotone in q.
        is_part = good & ((nu_l[None, :] + l_sub) > theta[0].min(axis=1)[:, None])
        ps, pm = np.where(is_part)
        cov = np.clip(theta[:, ps, :] - nu_l[pm][None, :, None], 0, l_sub)
        wt = ceildiv(np.sum(shell[ps][None, :, :] * cov, axis=2), R*R*l_sub)
        assert np.all(wt[1:] >= wt[:-1]) and np.all(wt[-1] <= 2*ps+1)
        keep = wt[0] < 2*ps+1
        ps, pm, wt = ps[keep], pm[keep], wt[:, keep]
        fine_exp[bi, ps, pm] = corner_factor[ps, pm]
        part_bi.append(np.full(len(ps), bi, dtype=np.int32))
        part_si.append(ps.astype(np.int32))
        part_mi.append(pm.astype(np.int32))
        part_wt.append(wt[-1].astype(np.int32))
        loss_rows.append((wt[-1:] - wt[:-1]).astype(np.int16))
        assert np.all(ki_sk[bi, s_to_group[ps], pm] >= 0)

        group_min = np.minimum.reduceat(fine_exp[bi], s_cuts_arr, axis=0)
        used = ki_sk[bi] >= 0
        np.minimum.at(k_min_f, ki_sk[bi][used], group_min[used])

    p_bi = np.concatenate(part_bi)
    p_si = np.concatenate(part_si)
    p_mi = np.concatenate(part_mi)
    p_wt = np.concatenate(part_wt)
    p_off = np.zeros(N + 1, dtype=np.int64)
    p_off[1:] = np.cumsum(np.bincount(p_bi, minlength=N))
    del fine_factor_table
    # The sector sum is bounded by its certified area weight times v,
    # since both the true regular factor and any mixed chord weight / v
    # are at most one. Applying the cap still gives at least that bound:
    # each fine factor times the reciprocal row minimum is at least one.
    k_cap = ceildiv(K * FINE_E, k_min_f.astype(np.int64))
    assert np.all(k_cap * k_min_f >= K * FINE_E)
    k_cap = np.minimum(K_REG_MAX, k_cap).astype(np.uint16)[None, :, None]
    # Split the first length into eight bands. Keep the longest initial
    # stretch of angular rows with no forced chord, with and without a
    # cap on the kernel. Check this directly for every first length.
    bands = 8
    assert F % bands == 0
    band_width = F // bands

    def last_good(fail):
        first = fail.argmax(axis=2)
        first = np.where(fail.any(axis=2), first, L+1) - 1
        return first.min(axis=0).astype(np.int16)

    admiss = np.empty((bands,N_K), dtype=np.int16)
    uncut = np.empty_like(admiss)
    for band in range(bands):
        rows = K_all[band*band_width:(band+1)*band_width]
        admiss[band] = last_good(rows < K)
        uncut[band] = last_good((rows < K) | (rows > k_cap))
    assert np.all(admiss >= 0) and np.all(uncut <= admiss)

    n_capped = int(np.sum(K_all > k_cap))
    np.minimum(K_all, k_cap, out=K_all)
    log(f"Applied regular factor cap to {n_capped} coarse angular weights")
    cache_mb = (ki_sk.nbytes + phi_sk.nbytes + m_good.nbytes + fine_exp.nbytes) / 1e6
    log(f"Geometry cache ({cache_mb:.1f} MB) + {fine_subdiv}x{fine_subdiv} subcells + boundary weights + enclosure verified in {time.monotonic() - t_b:.2f}s ({len(p_wt)} partial)")

    # Dimensionless lower bounds on minus the derivative of the *full*
    # lens as the incoming length increases. Only charge entire sectors
    # with r >= 1 throughout. Radius units 1/N, angle bounds scaled by S.
    Q = 1024
    sq = S * (N + ix(N+1))**2
    R = (N+ix(N+1))[None,:]
    ell = ix(N)[:,None]
    y = ceildiv(Q * (R*R+N*N-ell*ell), 2*N*R)
    root = np.searchsorted(ix(Q+1)**2, np.maximum(0, Q*Q-y*y), side="right")-1
    assert int(root.min()) >= 0 and int(root.max()) <= Q
    assert 2*Q*2*N*S < 2**63 and 9*Q*N*N < 2**63
    assert 1000*LAM*N >= 911*(DEN*N+2*LAM)

    def lens_scores(bi, si, mi):
        c = cos_hi_m[mi]
        lower = S*(bi*bi+si*si) + (2*bi*si)*c
        good = (lower >= S*N*N) & (bi > 0)
        bi1 = bi+1
        hi = S*(bi1*bi1+(si+1)**2) + 2*bi1*(si+1)*cos_lo_m[mi]
        di = np.searchsorted(sq, hi)
        assert np.all(di <= N)
        proj = S*bi + si*c + np.minimum(0,c)
        rate = 2*root[si,di]*np.maximum(0,proj) // ((N+di)*S)
        assert np.all(rate <= 2*Q)
        return np.where(good,rate,0)

    # The angular offsets are t+1/2 and m+1/2. Count only signs
    # whose kernel index lies in an audited initial stretch 0..d.
    def turns(mass, t, d):
        assert t.dtype == np.int64 and d.min(initial=0) >= -1
        if int(d.min(initial=0)) < 0:
            mass = np.where(d >= 0, mass, 0)
            d = np.maximum(0, d)
        def start(x):
            bins = np.bincount(np.minimum(x, L_ACT), weights=mass, minlength=L_ACT+1)
            return bins[:-1].astype(np.int64).cumsum()
        # |m-t| <= d and min(m+t+1,2L-m-t-1) <= d.
        # For the latter take the two disjoint pieces at 0..L and L+1..2L-1.
        y = start(np.maximum(t-d,0)) - start(t+d+1)
        y += mass.sum() - start(np.maximum(d-t,0))
        y += start(np.maximum(L-t,2*L-d-t-1))
        return y

    reserve = np.zeros((bands, N, L_ACT), dtype=np.int64)
    # Denominator shared by all turns of each next radial bin.
    ann_den = (H**2*(2*ix(N)+1))[:,None]
    ann_cut = np.zeros_like(reserve)
    assert (D+1)*H**2*(2*N)*FINE_E < 2**63
    assert np.all(ann_den>0)
    mean_cut = np.zeros_like(reserve)
    cuts = np.zeros((bands, N, L_ACT, H-1), dtype=np.int64)

    def verify_credits(v, *, propose):
        bound = 2*N*N*M*D
        assert 2*Q*bound < 2**53 and 1822*Q*bound < 2**63
        assert 2*bound*K < 2**63 and 2*N < 2**15
        assert D*H*H*2*N < 2**63
        assert 2*Q*N*N*D < 2**63
        min_slack = D*Z0
        qfactor = (H-1-ix(H-1))[None,:]
        for bi in range(N):
            # Corner sectors: count savings from the smaller aperture.
            i,j = p_off[bi],p_off[bi+1]
            si,mi = p_si[i:j],p_mi[i:j]
            f = fine_exp[bi,si,mi].astype(np.int64)
            full = v[bi*F//N,mi//M_PER_L,si].astype(np.int64)
            mul = ceildiv(full*f,FINE_E)
            t = phi_sk[bi,s_to_group[si],mi].astype(np.int64)
            k = ki_sk[bi,s_to_group[si],mi]
            assert np.all(t < L//2) and np.all(k>=0)
            aperture = mul[None,:]*loss_rows[bi]

            # Full sectors: count savings from growth of the entire lens.
            all_full = m_idx_row < m_good[bi][:,None]
            all_full[si,mi] = False
            ls,ms = np.nonzero(all_full)
            q = lens_scores(bi,ls,ms)
            vf = fine_sector_values(bi,v[bi*F//N].T,exact=True,unreduced=propose)
            arr = np.zeros((N,M_ACT), dtype=np.int64)
            arr[ls,ms] = q*(2*ls+1)*vf[ls,ms]
            by_group = np.add.reduceat(arr, s_cuts_arr, axis=0)
            live = by_group>0
            mass = by_group[live]
            kel = ki_sk[bi][live]
            tel = phi_sk[bi][live].astype(np.int64)
            assert np.all(kel >= 0) and np.all(tel < L//2)
            assert mass.sum() <= Q*bound

            for band in range(bands):
                # For full sectors the angular rows must also be uncapped.
                gain = turns(mass,tel,uncut[band,kel])
                assert int(gain.min())>=0 and int(gain.max())<=2*Q*bound
                slope = (911*gain)//(1000*Q*H*N)
                d = admiss[band,k]
                area = np.stack([turns(entries,t,d) for entries in aperture],axis=1)
                assert int(area.min())>=0 and int(area.max())<=bound
                gains = K*(area + slope[:,None]*qfactor)
                if propose:
                    cuts[band,bi] = np.minimum(100,(gains-ceildiv(gains,28))//Z0)
                else:
                    slack = gains - cuts[band,bi]*Z0
                    assert np.all(slack>=0), (bi,band,int(slack.min()))
                    min_slack = min(min_slack, int(slack.min()))
            weights = 2*(bi*H+ix(H-1))+1
            numer = cuts[:,bi] @ weights
            av = numer // (H*H*(2*bi+1))
            if propose:
                reserve[:,bi] = cuts[:,bi,:,0]
                mean_cut[:,bi] = av
                ann_cut[:,bi] = numer
            else:
                assert np.array_equal(numer, ann_cut[:,bi])
                assert np.all(av >= mean_cut[:,bi])
        assert np.all(cuts[:,:,:,1:] <= cuts[:,:,:,:-1])
        assert np.all(cuts>=0) and np.all(mean_cut<=reserve)
        assert np.all(ann_cut>=0) and np.all(ann_cut<=reserve*ann_den)
        assert int(reserve.max())<=100 and int(mean_cut.max())>0
        if not propose:
            assert np.array_equal(reserve,cuts[:,:,:,0])
            assert int(mean_cut.min())>=0
            for ai in range(F):
                assert np.all(v[ai] > reserve[ai//band_width].T)
            log("Length credits checked:", np.count_nonzero(cuts),
                "positive discounts, max", int(reserve.max()), "mean cap", int(mean_cut.max()),
                "minimum slack",min_slack)

    def fine_sector_values(bi, v_row, *, exact, unreduced=False):
        """Use an annular mean except at the aperture boundary."""
        dtype = np.int64 if exact else np.float64
        v_row = v_row.astype(dtype)
        # The full-sector mean keeps its natural annular denominator.
        # On the aperture boundary use the undiscounted pointwise bound.
        reductions = 0 if unreduced else ann_cut[(bi*F//N)//band_width]
        raw = v_row * ann_den
        weighted = np.repeat(raw - reductions, M_PER_L, axis=1)
        i, j = p_off[bi], p_off[bi+1]
        si, mi = p_si[i:j], p_mi[i:j]
        weighted[si, mi] = raw[si, mi//M_PER_L]
        divisor = ann_den * FINE_E
        if exact:
            assert int(weighted.min())>=0 and int(weighted.max())<=D*H*H*(2*N)
            return (weighted * fine_exp[bi] + divisor - 1) // divisor
        return weighted * fine_exp[bi] / divisor

    # --- 7. Exact integer 4D B-not-in-D_P tax (shifted delta = phi - gamma) ---
    r_mul = LCM // R_H        # 6
    u_mul = LCM // NU         # 4
    a_mul = LCM // F          # 3
    q_mul = LCM // NQ         # 24
    sp_mul = LCM // N_SP      # 12

    ang_step = (T // 2) // NA  # 512
    psi0_abs = ix(NA) * ang_step
    psi1_abs = (ix(NA) + 1) * ang_step
    cos_p0_hi = HI[psi0_abs]
    cos_p0_lo = LO[psi0_abs]
    cos_p1_hi = HI[psi1_abs]
    cos_p1_lo = LO[psi1_abs]
    sin_p0_lo = np.maximum(0, LO[T // 2 - psi0_abs])
    sin_p1_hi = np.maximum(0, HI[T // 2 - psi1_abs])

    spsi0 = (ix(2 * NA) - NA) * ang_step
    spsi1 = spsi0 + ang_step
    abs_idx = np.where(ix(2 * NA) < NA, NA - 1 - ix(2 * NA), ix(2 * NA) - NA)
    u0_n = ix(NU)
    u1_n = ix(NU) + 1
    max_spi_u = np.minimum(N_SP - 1, (u1_n * N_SP - 1) // NU)
    b_sq_cuts = S * ((ix(F + 1) * a_mul) ** 2)

    thP_lo = np.zeros((NQ, NU), dtype=np.int64)
    for iq in range(NQ):
        q1_l = (NQ + iq + 1) * q_mul
        s0_l = u0_n * u_mul
        s1_l = u1_n * u_mul
        t0_p = np.where(s0_l > 0, arclo(q1_l * q1_l + s0_l * s0_l - LCM * LCM, np.maximum(1, 2 * q1_l * s0_l)), 0)
        t1_p = arclo(q1_l * q1_l + s1_l * s1_l - LCM * LCM, 2 * q1_l * s1_l)
        thP_lo[iq] = np.minimum(t0_p, t1_p)

    ap_step = (3 * T // 4) // NAP  # 3072
    ap0_t = ix(NAP) * ap_step
    ap1_t = (ix(NAP) + 1) * ap_step
    lo_P = ap1_t[None, :, None, None] - thP_lo[:, None, :, None]
    hi_P = ap0_t[None, :, None, None] + thP_lo[:, None, :, None]

    r0_h = R_H + ix(R_H)
    r1_h = r0_h + 1
    r0_hl = r0_h * r_mul
    r1_hl = r1_h * r_mul

    def om_lo_fn(dv, rv):
        return arclo(rv * rv + dv * dv - R_H * R_H, 2 * rv * dv)

    om_lo_h = np.minimum(
        np.minimum(om_lo_fn(r0_h[:, None], r0_h[None, :]), om_lo_fn(r0_h[:, None], r1_h[None, :])),
        np.minimum(om_lo_fn(r1_h[:, None], r0_h[None, :]), om_lo_fn(r1_h[:, None], r1_h[None, :])),
    )

    d_step = T // N_DEL  # 1024
    del0_t = ix(N_DEL) * d_step
    del1_t = (ix(N_DEL) + 1) * d_step
    cos_d1_lo = LO[del1_t]
    cos_d0_hi = HI[del0_t]

    def ap_lo_exact(r_v, d_v, del_t):
        c_lo = LO[del_t]
        s_lo = np.maximum(0, LO[np.abs(T // 2 - del_t)])
        s_hi = np.maximum(0, HI[np.abs(T // 2 - del_t)])
        x_hi = r_v * S - d_v * c_lo
        pos = x_hi > 0
        res_pos = atan_lo(d_v * s_lo, np.maximum(1, x_hi))
        res_neg = np.where(x_hi < 0, T - atan_hi(d_v * s_hi, np.maximum(1, -x_hi)), T // 2)
        return np.where(pos, res_pos, res_neg)

    def ap_hi_exact(r_v, d_v, del_t):
        c_hi = HI[del_t]
        s_lo = np.maximum(0, LO[np.abs(T // 2 - del_t)])
        s_hi = np.maximum(0, HI[np.abs(T // 2 - del_t)])
        x_lo = r_v * S - d_v * c_hi
        pos = x_lo > 0
        res_pos = atan_hi(d_v * s_hi, np.maximum(1, x_lo))
        res_neg = np.where(x_lo < 0, T - atan_lo(d_v * s_lo, np.maximum(1, -x_lo)), T // 2)
        return np.where(pos, res_pos, res_neg)

    q_sq_cuts = S * (((NQ + ix(NQ + 1)) * q_mul) ** 2)
    iq_map = np.empty((R_H, R_H, N_DEL), dtype=np.int16)
    iap_lo_map = np.empty((R_H, R_H, N_DEL), dtype=np.int16)
    iap_hi_map = np.empty((R_H, R_H, N_DEL), dtype=np.int16)
    for di in range(R_H):
        d0, d1 = r0_hl[di], r1_hl[di]
        r0c, r1c = r0_hl[:, None], r1_hl[:, None]
        cl = cos_d1_lo[None, :]
        q2_hi = np.maximum(
            np.maximum(S * (r0c * r0c + d0 * d0) - 2 * r0c * d0 * cl, S * (r1c * r1c + d0 * d0) - 2 * r1c * d0 * cl),
            np.maximum(S * (r0c * r0c + d1 * d1) - 2 * r0c * d1 * cl, S * (r1c * r1c + d1 * d1) - 2 * r1c * d1 * cl),
        )
        iq_map[di] = np.searchsorted(q_sq_cuts[1:], q2_hi, side="left")
        ap_lo_m = np.minimum(ap_lo_exact(r1c, d0, del0_t[None, :]), ap_lo_exact(r1c, d0, del1_t[None, :]))
        ap_hi_m = np.maximum(ap_hi_exact(r0c, d1, del0_t[None, :]), ap_hi_exact(r0c, d1, del1_t[None, :]))
        has_crit = (d1 < r0c) & (cos_d1_lo[None, :] * r0c <= d1 * S) & (d1 * S <= cos_d0_hi[None, :] * r0c)
        ap_crit_hi = T // 2 - arclo(d1, np.maximum(d1, r0c))
        ap_hi_m = np.where(has_crit, np.maximum(ap_hi_m, ap_crit_hi), ap_hi_m)
        iap_lo_m = ap_lo_m // ap_step
        iap_hi_m = np.maximum(iap_lo_m, ceildiv(ap_hi_m, ap_step) - 1)
        iap_lo_map[di] = iap_lo_m
        iap_hi_map[di] = iap_hi_m

    g_step = (T // 2) // N_GAM  # 512
    gam0_t = ix(N_GAM) * g_step
    gam1_t = (ix(N_GAM) + 1) * g_step
    k_sdel = np.arange(-N_DEL, N_DEL // 2, dtype=np.int64)
    sd0_t = k_sdel * d_step
    sd1_t = (k_sdel + 1) * d_step
    abs_k_del = np.where(k_sdel < 0, -1 - k_sdel, k_sdel)
    phi_lo_gs = gam0_t[:, None] + sd0_t[None, :]
    phi_hi_gs = gam1_t[:, None] + sd1_t[None, :]
    abs_phi_lo = np.where(
        (phi_lo_gs <= 0) & (phi_hi_gs >= 0),
        0,
        np.minimum(np.abs(phi_lo_gs), np.abs(phi_hi_gs)),
    )
    hi_cos_abs_phi = HI[np.minimum(T, abs_phi_lo)]
    sp_sq_cuts = S * ((ix(N_SP + 1) * sp_mul) ** 2)
    ann_w_h = 2 * r0_h + 1

    def compute_exact_tax_dp(v_int, n_b_tax=64):
        """Exact 64-bit integer 4D B-not-in-D_P terminal-chord tax w_bud (N, J, D_bins)."""
        t_tx = time.monotonic()
        glp1 = ceildiv(G * LAM * P1, DEN * S)
        v_coarse = ceildiv(v_int.reshape(F, L_ACT, NU, N // NU).max(axis=3).astype(np.int64), STEP_H)
        y_den_h = 2 * T * NU * NU
        assert NU * NU * T * glp1 < 2**63
        H_base = np.zeros((R_H, N_SP), dtype=np.int64)
        H_exc = np.zeros((R_H, NQ, NAP, N_SP), dtype=np.int64)

        for ri in range(R_H):
            r0_l, r1_l = r0_hl[ri], r1_hl[ri]
            thA = np.minimum(T // 2, cap_hi(r0_l, u0_n * u_mul, u1_n * u_mul, LCM))
            d_abs = np.minimum(ang_step, np.maximum(0, thA[:, None] - psi0_abs[None, :]))
            pos = d_abs > 0
            if not np.any(pos):
                continue
            iu, iv = np.where(pos)
            s0_l, s1_l = u0_n[iu] * u_mul, u1_n[iu] * u_mul
            c0h = cos_p0_hi[iv]
            s_vtx_lo, s_vtx_hi = (r0_l * c0h) // S, ceildiv(r0_l * c0h, S)
            d2_lo = np.minimum(
                S * (r0_l * r0_l + s0_l * s0_l) - 2 * r0_l * s0_l * c0h,
                S * (r0_l * r0_l + s1_l * s1_l) - 2 * r0_l * s1_l * c0h,
            )
            in_v = (s_vtx_hi > s0_l) & (s_vtx_lo < s1_l)
            d2_v = (r0_l * r0_l) * (S - ceildiv(c0h * c0h, S))
            b2_lo = np.maximum(0, np.where(in_v, np.minimum(d2_lo, d2_v), d2_lo))
            c1l = cos_p1_lo[iv]
            b2_hi = np.minimum(
                S * LCM * LCM,
                np.maximum(
                    S * (r1_l * r1_l + s0_l * s0_l) - 2 * r1_l * s0_l * c1l,
                    S * (r1_l * r1_l + s1_l * s1_l) - 2 * r1_l * s1_l * c1l,
                ),
            )
            ai_lo = np.minimum(F - 1, np.maximum(0, np.searchsorted(b_sq_cuts, b2_lo, side="right") - 1))
            ai_hi = np.minimum(F - 1, np.maximum(ai_lo, np.searchsorted(b_sq_cuts, b2_hi, side="left") - 1))

            t_lo = psi0_abs[iv] + atan_lo(s0_l * sin_p0_lo[iv], r1_l * S - s0_l * cos_p0_lo[iv])
            den_thi = r0_l * S - s1_l * cos_p1_hi[iv]
            assert int(den_thi.min()) > 0
            t_hi = psi1_abs[iv] + atan_hi(s1_l * sin_p1_hi[iv], den_thi)
            ti_lo = np.minimum(L_ACT - 1, t_lo // step)
            ti_hi = np.minimum(L_ACT - 1, np.maximum(ti_lo, ceildiv(t_hi, step) - 1))

            wl = np.zeros(len(iu), dtype=np.int64)
            for da_o in range(int((ai_hi - ai_lo).max()) + 1):
                ac = np.minimum(ai_hi, ai_lo + da_o)
                for dt_o in range(int((ti_hi - ti_lo).max()) + 1):
                    tc = np.minimum(ti_hi, ti_lo + dt_o)
                    np.maximum(wl, v_coarse[ac, tc, iu], out=wl)

            wl_abs = np.zeros((NU, NA), dtype=np.int64)
            wl_abs[iu, iv] = wl
            wl_s = wl_abs[:, abs_idx]

            a_lo = np.maximum(spsi0[None, :], -thA[:, None])
            a_hi = np.minimum(spsi1[None, :], thA[:, None])
            cov_A = np.maximum(0, a_hi - a_lo)
            w_u = (2 * u0_n + 1)[:, None]

            hist_b = np.zeros((N_SP, D_H + 1), dtype=np.int64)
            np.add.at(hist_b, (max_spi_u[:, None], wl_s), w_u * cov_A)
            hist_b = np.cumsum(hist_b[::-1, :], axis=0)[::-1, :]
            raw_b = np.cumsum(hist_b[:, :0:-1], axis=1)[:, ::-1]
            Y_b = ceildiv(raw_b * glp1, y_den_h)
            assert int(Y_b.max()) <= 2 * G
            H_base[ri] = ceildiv(STEP_H * np.sum(E - EXP_LO[Y_b], axis=1), E // E_H)

            act_u = np.where(thA > 0)[0]
            al = a_lo[act_u][None, None, :, :]
            ah = a_hi[act_u][None, None, :, :]
            lp = lo_P[:, :, act_u, :]
            hp = hi_P[:, :, act_u, :]
            rem_P = np.where((ah > al) & (hp > lp), np.maximum(0, np.minimum(ah, hp) - np.maximum(al, lp)), 0)
            rem_wt = (rem_P * w_u[act_u][None, None, :, :]).reshape(NQ * NAP, -1)
            sp_c = np.broadcast_to(max_spi_u[act_u][:, None], (len(act_u), 2 * NA)).ravel()
            wl_c = wl_s[act_u].ravel()
            nz = rem_wt.max(axis=0) > 0
            if not np.any(nz):
                H_exc[ri] = H_base[ri][None, None, :]
                continue
            rem_nz, sp_nz, wl_nz = rem_wt[:, nz], sp_c[nz], wl_c[nz]
            for idx_qp in range(NQ * NAP):
                iq, iap = divmod(idx_qp, NAP)
                rv = rem_nz[idx_qp]
                m = rv > 0
                if not np.any(m):
                    H_exc[ri, iq, iap] = H_base[ri]
                    continue
                hd = np.zeros((N_SP, D_H + 1), dtype=np.int64)
                np.add.at(hd, (sp_nz[m], wl_nz[m]), rv[m])
                hd = np.cumsum(hd[::-1, :], axis=0)[::-1, :]
                raw_net = raw_b - np.cumsum(hd[:, :0:-1], axis=1)[:, ::-1]
                assert int(raw_net.min()) >= 0
                Y_net = ceildiv(raw_net * glp1, y_den_h)
                H_exc[ri, iq, iap] = ceildiv(STEP_H * np.sum(E - EXP_LO[Y_net], axis=1), E // E_H)

        H_d_r_del = np.empty((R_H, R_H, N_DEL, N_SP), dtype=np.int32)
        for di in range(R_H):
            iq_m = iq_map[di]
            ilo = iap_lo_map[di]
            ihi = iap_hi_map[di]
            valid = (iq_m < NQ) & (ihi < NAP)
            out = np.broadcast_to(H_base[:, None, :], (R_H, N_DEL, N_SP)).copy()
            if np.any(valid):
                vr, vk = np.where(valid)
                viq, vlo, vhi = iq_m[vr, vk], ilo[vr, vk], ihi[vr, vk]
                best_h = np.zeros((len(vr), N_SP), dtype=np.int64)
                for o in range(int((vhi - vlo).max()) + 1):
                    np.maximum(best_h, H_exc[vr, viq, np.minimum(vhi, vlo + o)], out=best_h)
                out[vr, vk] = best_h
            H_d_r_del[di] = out.astype(np.int32)
        del H_exc

        assert N % n_b_tax == 0 and LCM % n_b_tax == 0
        b_mul = LCM // n_b_tax
        db_r_step_h = R_H // D_bins
        denom_big_h = 2 * T * R_H * R_H * E_H * DEN * S
        terminal_slack = denom_big_h
        w_dp_c = np.zeros((n_b_tax, J, D_bins), dtype=np.int64)

        for bc in range(n_b_tax):
            b0_l, b1_l = bc * b_mul, (bc + 1) * b_mul
            th_hi = np.minimum(T // 2, cap_hi(r0_hl, b0_l, b1_l, LCM))
            act_r = np.where(th_hi > 0)[0]
            if len(act_r) == 0:
                continue
            r0a, tha, awa = r0_hl[act_r], th_hi[act_r], ann_w_h[act_r]
            sp2_lo = S * ((r0a - b1_l) ** 2)[:, None, None] + 2 * r0a[:, None, None] * b0_l * np.maximum(0, S - hi_cos_abs_phi[None, :, :])
            spi = np.minimum(N_SP - 1, np.maximum(0, np.searchsorted(sp_sq_cuts, sp2_lo, side="right") - 1))
            win_lo = (-tha[:, None] - gam1_t[None, :])[:, :, None]
            win_hi = (tha[:, None] - gam0_t[None, :])[:, :, None]
            d_lo = np.maximum(sd0_t[None, None, :], win_lo)
            d_hi = np.minimum(sd1_t[None, None, :], win_hi)
            has_w = d_hi > d_lo

            max_di_all = int(np.sum(r0_hl <= (b1_l + LCM))) - 1
            M_dp = np.zeros((max_di_all + 1, N_GAM), dtype=np.int64)
            # Exclude zero angular measure before taking the tax sum.
            # Group by gamma for a contiguous integer reduction.
            g_slot,r_slot,k_slot = np.where(has_w.transpose(1,0,2))
            ids = (r_slot,g_slot,k_slot)
            rid = act_r[r_slot]
            kg = abs_k_del[k_slot]
            start_idx = np.flatnonzero(np.diff(g_slot,prepend=-1))
            keep_g = g_slot[start_idx]
            u0,u1 = d_lo[ids],d_hi[ids]
            widths = u1-u0
            ann = awa[r_slot]
            step_id = spi[ids]
            if len(g_slot):
                for di in range(max_di_all+1):
                    om = om_lo_h[di,rid]
                    rem = widths-np.maximum(0,np.minimum(u1,om)-np.maximum(u0,-om))
                    ht = H_d_r_del[di,rid,kg,step_id]
                    M_dp[di,keep_g] = np.add.reduceat(ann * rem * ht, start_idx)
            M_dp_pref = np.maximum.accumulate(M_dp, axis=1)

            for ji in range(J):
                u_l = (ji + 1) * (LCM // J)
                max_di = int(np.sum(r0_hl <= (b1_l + u_l))) - 1
                if max_di < 0:
                    continue
                dis = ix(max_di + 1)
                gam_hi = np.minimum(T // 2, cap_hi(r0_hl[dis], b0_l, b1_l, u_l))
                g_idx = np.minimum(N_GAM - 1, np.maximum(0, ceildiv(gam_hi, g_step) - 1))
                for db in range(D_bins):
                    ds, de = db * db_r_step_h, min(max_di + 1, (db + 1) * db_r_step_h)
                    if ds >= de:
                        continue
                    b_dp = int(M_dp_pref[dis[ds:de], g_idx[ds:de]].max())
                    if b_dp > 0:
                        numerator = b_dp * LAM * P1
                        budget = numerator // denom_big_h + 1
                        w_dp_c[bc, ji, db] = budget
                        terminal_slack = min(terminal_slack, budget * denom_big_h - numerator)
        del H_d_r_del
        w_bud = np.repeat(w_dp_c, N // n_b_tax, axis=0)
        w_bud = np.maximum.accumulate(w_bud, axis=1)
        w_max = w_bud[:, J - 1, :].max(axis=1)
        log(f"Exact integer 4D B-not-in-D_P tax built in {time.monotonic() - t_tx:.2f}s (w_max={w_max.min()}..{w_max.max()})")
        assert terminal_slack > 0
        return w_bud, w_max, terminal_slack, denom_big_h

    # --- 8. Sparse grouping for the angular transfer sums ---
    block_size = 128
    histogram_bound = 2 * N * N * M * D
    assert histogram_bound < 2**52
    def make_grouping(n_groups, lookup=None):
        half_count = L // 2
        pair_keys = []
        slot_keys = []
        bins_by_b = []
        pair_offset = 0
        slot_offset = 0
        for bi in range(N):
            group = ki_sk[bi].astype(np.int32)
            if lookup is not None:
                group = np.where(group >= 0, lookup[np.maximum(group, 0)], -1)
            live = np.flatnonzero(group.ravel() >= 0).astype(np.int32)
            rows, pair_idx = np.unique(group.ravel()[live], return_inverse=True)
            occupied = pair_idx * half_count + phi_sk[bi].ravel()[live]
            slots, dest = np.unique(occupied, return_inverse=True)
            pair_keys.append(rows * N + bi)
            assert (pair_offset + len(rows)) * half_count < 2**31
            slot_keys.append((pair_offset * half_count + slots).astype(np.int32))
            end = slot_offset + len(slots)
            bins_by_b.append((slot_offset, end, live, dest.astype(np.int32)))
            pair_offset += len(rows)
            slot_offset = end

        keys = np.concatenate(pair_keys)
        del pair_keys
        order = np.argsort(keys)
        ordered_k = keys[order] // N
        ordered_b = keys[order] % N
        inverse_order = np.argsort(order).astype(np.int32)
        slots = np.concatenate(slot_keys)
        del slot_keys
        slot_to_pair = inverse_order[slots // half_count]
        assert slot_offset < 2**31
        by_pair = np.argsort(slot_to_pair).astype(np.int32)
        slot_pairs = slot_to_pair[by_pair]
        slot_angles = slots[by_pair] % half_count
        del slots, slot_to_pair, inverse_order, keys, order
        blocks = []
        for k0 in range(0, n_groups, block_size):
            k1 = min(k0 + block_size, n_groups)
            i0, i1 = np.searchsorted(ordered_k, (k0, k1))
            if i0 < i1:
                b_indices, b_local = np.unique(ordered_b[i0:i1], return_inverse=True)
                slot0, slot1 = np.searchsorted(slot_pairs, (i0, i1))
                dense_pos = (slot_pairs[slot0:slot1] - i0) * half_count + slot_angles[slot0:slot1]
                blocks.append((
                    k0, k1, ordered_k[i0:i1] - k0, b_indices, b_local,
                    by_pair[slot0:slot1].astype(np.int32), dense_pos.astype(np.int32),
                ))
        assert max(pair_offset, slot_offset) < 2**31
        log(f"Angular grouping for {n_groups} rows: {pair_offset} live pairs and {slot_offset} occupied bins")
        return slot_offset, bins_by_b, blocks

    reg_group = make_grouping(N_K)
    chord_group = make_grouping(N_CH, ch_id_live_of_k)
    full_w_int = (2 * ix(N) + 1)[:, None]

    def make_histogram(group, *, v=None, wd=None, exact, rounded_fine=False):
        """Collect the fine area weights into one histogram per supported (row,b)."""
        assert (v is None) != (wd is None)
        slot_count, bins_by_b, _ = group
        dtype = np.uint32 if exact else np.float32
        hist = np.empty(slot_count, dtype=dtype)
        if v is not None:
            by_radius = np.ascontiguousarray(v.transpose(0, 2, 1))
        else:
            chord_weights = full_w_int * wd[:, None]
        for bi, (start, end, live, dest) in enumerate(bins_by_b):
            if start == end:
                continue
            a0, a1 = p_off[bi], p_off[bi + 1]
            si, mi = p_si[a0:a1], p_mi[a0:a1]
            good = m_idx_row < m_good[bi][:, None]
            if v is not None:
                weights = fine_sector_values(bi, by_radius[bi * F // N], exact=exact or rounded_fine)
                vals = full_w_int * weights
                vals[si, mi] = p_wt[a0:a1] * weights[si, mi]
            else:
                vals = np.broadcast_to(chord_weights, (N, M_ACT)).copy()
                vals[si, mi] = p_wt[a0:a1] * wd[si]
            vals *= good
            by_coarse = np.add.reduceat(vals, s_cuts_arr, axis=0)
            used = by_coarse.ravel()[live]
            count = end - start
            # Exact histograms add only nonnegative integers. Their total per b
            # is <= histogram_bound, so binary64 bincount sums are exact.
            group_counts = np.bincount(dest, weights=used, minlength=count)
            if exact:
                assert group_counts.min(initial=0) >= 0 and group_counts.max(initial=0) < 2**32
            hist[start:end] = group_counts
        return hist

    def factor_weights(w_bud, db):
        wd = w_bud[:, J - 1, db].copy()
        pos = wd > 0
        ps = np.zeros(J, dtype=np.int64)
        if np.any(pos):
            ps = np.max(ceildiv(K * w_bud[pos, :, db], wd[pos, None]), axis=0)
            ps = np.maximum.accumulate(ps)
            ps[J - 1] = K
        assert np.all(wd[:, None] * ps[None, :] >= K * w_bud[:, :, db])
        return wd, ps

    def chord_kernel(ps):
        return np.where(ch_bin_tbl < 255, ps[np.minimum(J - 1, ch_bin_tbl)], 0).astype(np.uint16)

    # --- 9. Untrusted candidate, then exact transfer checks ---
    def starting_tables():
        # Sparse samples from an earlier iteration at 9158/10000.
        # Only the search depends on them. The verifier assembles
        # the floor, tax, credits and transfer from scratch below.
        def unpack(text, width):
            return np.array([int(t) for t in text.split()],dtype=np.int32).reshape(-1,width)

        a = unpack("""
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
60 738 1387 2007 2599 3166 3709 4228 4726 5201 5657 6094 6513 6914 7298 7666 8018 8355 8677 8986 9281 9565 9837 10098 10348 10587 10817 11037 11248 11450 11645 11832 12000
55 685 1289 1868 2421 2953 3463 3953 4422 4873 5306 5722 6121 6505 6873 7228 7568 7895 8209 8511 8801 9082 9352 9613 9864 10108 10343 10572 10794 11010 11224 11443 11643
55 686 1289 1868 2422 2954 3464 3954 4424 4874 5307 5723 6123 6507 6875 7230 7570 7897 8211 8513 8803 9084 9355 9615 9867 10110 10345 10574 10796 11012 11226 11444 11644
56 686 1290 1870 2424 2956 3467 3957 4427 4878 5311 5728 6128 6512 6881 7235 7575 7903 8217 8519 8810 9091 9361 9622 9873 10116 10351 10580 10801 11018 11232 11449 11649
56 687 1292 1872 2427 2960 3471 3962 4433 4884 5318 5735 6135 6520 6889 7244 7585 7912 8227 8529 8820 9101 9371 9632 9883 10126 10361 10590 10811 11027 11240 11457 11656
56 687 1293 1874 2430 2965 3477 3969 4441 4893 5327 5745 6146 6531 6901 7256 7597 7925 8240 8543 8834 9115 9385 9646 9897 10141 10375 10604 10825 11040 11253 11468 11666
55 685 1292 1876 2433 2969 3482 3976 4449 4902 5338 5756 6159 6545 6916 7272 7613 7941 8257 8560 8851 9132 9403 9664 9915 10158 10393 10621 10841 11056 11268 11481 11679
55 682 1294 1874 2432 2969 3486 3981 4456 4912 5349 5769 6172 6559 6930 7288 7630 7960 8276 8580 8872 9153 9424 9685 9936 10179 10414 10641 10861 11075 11286 11497 11694
54 684 1283 1871 2432 2970 3487 3984 4460 4917 5356 5779 6184 6572 6946 7304 7649 7979 8296 8600 8892 9175 9447 9709 9960 10204 10438 10665 10884 11097 11307 11516 11711
53 676 1283 1867 2425 2968 3486 3985 4462 4922 5363 5788 6194 6584 6958 7318 7664 7995 8314 8619 8913 9197 9469 9732 9984 10227 10461 10689 10908 11121 11330 11536 11729
52 664 1271 1853 2421 2962 3484 3983 4464 4926 5368 5793 6201 6593 6970 7332 7679 8012 8331 8638 8933 9217 9490 9752 10005 10249 10484 10712 10931 11144 11350 11555 11747
51 652 1259 1847 2410 2953 3477 3979 4463 4927 5370 5797 6208 6602 6981 7344 7692 8026 8347 8654 8950 9235 9510 9773 10027 10271 10505 10733 10952 11164 11370 11573 11762
50 650 1247 1832 2399 2943 3469 3974 4459 4923 5371 5799 6212 6607 6988 7352 7702 8037 8360 8670 8967 9253 9529 9792 10046 10290 10526 10752 10971 11182 11388 11590 11776
48 641 1230 1816 2385 2930 3458 3962 4451 4919 5367 5799 6214 6611 6992 7360 7712 8049 8372 8683 8980 9266 9543 9808 10062 10307 10542 10770 10990 11200 11404 11604 11788
46 620 1213 1803 2368 2912 3444 3954 4442 4911 5361 5796 6212 6611 6994 7362 7716 8055 8380 8692 8990 9278 9555 9822 10077 10322 10557 10785 11002 11213 11415 11614 11795
45 598 1190 1769 2345 2896 3431 3940 4433 4904 5357 5793 6210 6611 6996 7365 7720 8060 8386 8698 8999 9288 9564 9831 10087 10332 10568 10795 11013 11223 11425 11621 11798
43 579 1168 1756 2326 2874 3410 3925 4416 4890 5345 5781 6202 6606 6992 7364 7720 8063 8391 8705 9005 9297 9573 9841 10096 10342 10577 10804 11022 11230 11432 11626 11802
41 565 1149 1731 2293 2857 3388 3905 4401 4876 5332 5771 6195 6600 6989 7362 7720 8063 8392 8706 9009 9299 9578 9846 10103 10349 10585 10813 11031 11240 11440 11634 11809
39 547 1121 1687 2275 2829 3368 3888 4383 4861 5321 5762 6186 6593 6984 7358 7718 8062 8392 8707 9009 9301 9580 9848 10105 10351 10589 10817 11034 11243 11444 11640 11814
37 526 1083 1676 2246 2805 3344 3865 4370 4847 5307 5751 6178 6587 6980 7357 7716 8060 8391 8707 9009 9301 9581 9849 10107 10353 10591 10818 11036 11245 11446 11640 11815
34 499 1044 1652 2206 2789 3322 3852 4350 4828 5298 5741 6166 6581 6974 7351 7711 8056 8388 8705 9009 9300 9582 9850 10108 10356 10592 10820 11038 11247 11448 11642 11816
32 471 1019 1608 2182 2758 3301 3832 4328 4816 5283 5724 6156 6573 6967 7344 7707 8053 8385 8704 9007 9300 9583 9853 10110 10358 10594 10823 11040 11250 11451 11645 11819
30 444 991 1573 2162 2726 3283 3802 4311 4800 5264 5711 6150 6562 6957 7333 7699 8047 8384 8703 9003 9301 9584 9852 10110 10361 10598 10826 11044 11254 11455 11649 11822
29 433 980 1563 2148 2712 3276 3790 4306 4794 5256 5706 6146 6557 6954 7331 7698 8046 8381 8699 9004 9300 9584 9853 10111 10361 10598 10827 11045 11255 11456 11650 11824
51 634 1193 1730 2245 2740 3217 3676 4117 4542 4951 5345 5725 6091 6444 6785 7113 7431 7737 8033 8319 8598 8868 9131 9387 9637 9882 10125 10366 10613 10863 11108 11326
51 634 1193 1731 2246 2742 3219 3678 4120 4544 4953 5348 5728 6095 6448 6789 7117 7434 7741 8037 8324 8602 8872 9135 9391 9641 9886 10128 10369 10616 10866 11111 11329
51 635 1195 1733 2249 2746 3224 3684 4126 4551 4961 5356 5737 6104 6457 6799 7128 7445 7752 8048 8335 8614 8884 9147 9402 9652 9897 10139 10379 10625 10874 11119 11337
51 636 1198 1737 2255 2753 3232 3693 4136 4563 4974 5369 5751 6119 6473 6815 7145 7463 7770 8067 8353 8632 8903 9165 9421 9670 9915 10156 10396 10640 10888 11132 11349
51 635 1198 1741 2260 2761 3242 3705 4150 4577 4990 5388 5771 6139 6495 6838 7168 7487 7794 8092 8379 8658 8928 9191 9446 9696 9939 10180 10418 10660 10907 11150 11366
51 632 1195 1737 2262 2763 3247 3712 4160 4591 5006 5406 5791 6163 6520 6865 7196 7517 7825 8123 8411 8690 8961 9223 9479 9727 9970 10210 10447 10685 10930 11172 11387
50 630 1191 1732 2257 2761 3249 3717 4167 4601 5019 5422 5809 6183 6543 6891 7224 7547 7857 8157 8447 8727 8999 9262 9517 9765 10008 10246 10481 10716 10958 11198 11411
50 623 1182 1730 2253 2757 3247 3720 4173 4610 5031 5436 5826 6202 6566 6915 7251 7575 7887 8189 8480 8762 9036 9300 9556 9805 10048 10286 10520 10752 10990 11228 11440
49 613 1173 1716 2244 2752 3242 3719 4174 4614 5038 5447 5840 6219 6585 6936 7275 7603 7917 8220 8514 8797 9072 9336 9593 9843 10086 10324 10556 10786 11021 11258 11470
48 608 1161 1699 2232 2741 3233 3711 4170 4614 5042 5453 5849 6232 6600 6954 7296 7626 7944 8250 8544 8830 9105 9372 9630 9880 10122 10360 10592 10820 11050 11284 11493
47 595 1141 1688 2210 2725 3217 3700 4162 4610 5038 5454 5855 6241 6612 6969 7313 7646 7966 8274 8571 8859 9137 9404 9662 9914 10157 10395 10625 10851 11077 11308 11516
45 581 1129 1660 2186 2704 3200 3685 4149 4598 5034 5454 5857 6246 6621 6982 7328 7663 7985 8295 8594 8884 9162 9434 9692 9944 10188 10425 10656 10880 11102 11328 11534
44 563 1096 1638 2164 2679 3179 3663 4132 4585 5023 5445 5853 6246 6624 6989 7339 7676 8001 8314 8615 8907 9188 9459 9719 9972 10216 10452 10682 10905 11126 11345 11549
42 553 1081 1609 2132 2646 3154 3636 4109 4565 5006 5434 5847 6242 6623 6991 7345 7685 8013 8329 8632 8926 9209 9482 9743 9998 10242 10479 10707 10930 11146 11361 11560
41 531 1049 1569 2093 2610 3117 3609 4084 4543 4989 5419 5832 6232 6618 6988 7347 7690 8020 8338 8643 8938 9222 9497 9760 10015 10259 10497 10725 10946 11161 11372 11567
39 513 1014 1539 2063 2574 3074 3573 4053 4515 4963 5397 5814 6218 6608 6983 7341 7688 8019 8340 8647 8945 9231 9507 9772 10028 10272 10509 10737 10958 11171 11377 11564
37 490 982 1492 2004 2523 3036 3529 4013 4484 4935 5371 5793 6199 6593 6969 7333 7680 8016 8339 8650 8949 9237 9514 9779 10035 10282 10518 10747 10966 11178 11383 11567
35 465 940 1450 1964 2480 2979 3488 3973 4440 4900 5342 5766 6177 6571 6953 7320 7674 8009 8334 8647 8947 9236 9514 9783 10037 10285 10523 10751 10971 11183 11388 11570
33 440 901 1395 1901 2422 2939 3432 3926 4402 4857 5301 5735 6148 6546 6931 7302 7655 7998 8322 8637 8939 9230 9510 9779 10036 10285 10524 10753 10974 11185 11389 11572
31 414 857 1341 1848 2360 2874 3383 3869 4349 4821 5266 5697 6116 6521 6909 7281 7635 7979 8311 8624 8929 9223 9504 9774 10034 10283 10523 10752 10973 11186 11390 11574
29 388 809 1288 1781 2298 2821 3311 3824 4305 4771 5228 5668 6087 6493 6884 7257 7617 7965 8294 8613 8920 9216 9499 9771 10031 10280 10521 10751 10973 11185 11390 11573
27 362 760 1216 1720 2226 2744 3269 3765 4256 4726 5185 5630 6054 6462 6854 7235 7596 7946 8281 8600 8911 9206 9491 9767 10027 10279 10521 10752 10975 11188 11393 11576
26 353 742 1193 1700 2197 2727 3239 3746 4235 4704 5167 5614 6044 6454 6848 7229 7588 7937 8273 8598 8907 9200 9491 9762 10025 10279 10522 10753 10975 11188 11393 11576
47 586 1104 1603 2083 2546 2992 3423 3838 4239 4626 5001 5363 5714 6053 6382 6701 7010 7310 7603 7887 8166 8438 8706 8970 9232 9494 9765 10040 10313 10581 10841 11070
47 587 1105 1605 2085 2548 2995 3426 3841 4242 4630 5005 5367 5719 6058 6387 6706 7015 7316 7608 7893 8171 8444 8711 8975 9237 9499 9770 10044 10317 10585 10844 11073
48 588 1108 1608 2089 2554 3002 3433 3850 4252 4640 5016 5379 5731 6071 6401 6720 7030 7331 7623 7908 8187 8459 8727 8990 9251 9513 9782 10056 10328 10595 10854 11083
48 590 1112 1614 2097 2563 3013 3446 3864 4268 4658 5034 5399 5752 6093 6423 6743 7054 7355 7648 7933 8212 8484 8751 9014 9275 9535 9802 10074 10345 10612 10871 11099
48 590 1113 1618 2103 2572 3025 3461 3883 4288 4681 5060 5426 5780 6122 6454 6775 7086 7388 7682 7967 8246 8519 8786 9048 9308 9566 9830 10100 10369 10635 10893 11120
47 588 1110 1618 2105 2575 3031 3472 3896 4306 4702 5085 5454 5812 6156 6492 6814 7127 7430 7725 8010 8290 8562 8829 9090 9349 9605 9865 10133 10400 10664 10921 11147
47 585 1108 1612 2107 2580 3038 3480 3909 4322 4721 5107 5480 5840 6189 6527 6852 7168 7474 7771 8059 8339 8614 8880 9141 9398 9653 9909 10172 10437 10699 10954 11179
46 579 1098 1608 2102 2579 3040 3487 3919 4335 4739 5128 5504 5868 6220 6560 6890 7209 7517 7816 8106 8388 8663 8930 9193 9451 9705 9959 10217 10479 10739 10992 11215
46 572 1095 1602 2095 2570 3037 3485 3921 4341 4748 5140 5521 5891 6246 6591 6923 7245 7557 7859 8151 8436 8712 8982 9245 9502 9755 10006 10259 10518 10777 11030 11253
45 564 1077 1586 2079 2559 3023 3475 3917 4341 4754 5150 5534 5907 6266 6615 6950 7276 7591 7896 8190 8478 8756 9027 9291 9550 9802 10053 10301 10556 10812 11063 11285
44 553 1067 1563 2062 2541 3013 3465 3908 4337 4750 5155 5542 5919 6283 6634 6975 7304 7621 7928 8226 8516 8797 9068 9334 9592 9844 10094 10338 10587 10840 11089 11311
43 539 1043 1545 2032 2517 2987 3445 3894 4325 4745 5149 5542 5924 6292 6649 6991 7323 7644 7957 8257 8548 8831 9106 9371 9631 9883 10131 10374 10616 10862 11110 11329
41 528 1023 1515 1998 2489 2959 3423 3870 4308 4730 5139 5538 5922 6294 6655 7002 7339 7664 7978 8280 8575 8862 9137 9405 9665 9918 10166 10406 10645 10884 11127 11345
40 513 998 1483 1968 2455 2928 3385 3841 4280 4707 5122 5526 5913 6291 6655 7008 7349 7677 7993 8302 8598 8885 9163 9432 9693 9946 10192 10433 10666 10900 11137 11353
39 494 964 1445 1931 2413 2885 3347 3803 4245 4677 5097 5505 5897 6282 6651 7005 7349 7682 8002 8312 8614 8903 9183 9454 9717 9970 10215 10454 10687 10917 11144 11355
37 477 933 1408 1886 2357 2833 3304 3763 4210 4640 5066 5477 5875 6263 6635 6994 7343 7680 8005 8317 8620 8912 9193 9466 9730 9984 10231 10469 10701 10926 11146 11350
35 455 898 1359 1824 2300 2774 3245 3709 4161 4595 5024 5441 5846 6234 6611 6976 7331 7668 7997 8312 8617 8910 9196 9471 9734 9990 10236 10475 10704 10926 11143 11339
33 432 860 1308 1773 2235 2708 3182 3642 4104 4546 4975 5395 5803 6201 6583 6953 7306 7648 7982 8299 8608 8905 9193 9466 9734 9990 10238 10477 10706 10928 11141 11334
32 408 816 1254 1706 2177 2642 3107 3579 4038 4485 4920 5347 5760 6160 6547 6917 7276 7627 7961 8281 8593 8891 9180 9459 9726 9986 10234 10471 10701 10922 11137 11329
30 384 771 1195 1631 2098 2568 3033 3498 3967 4419 4856 5287 5709 6111 6502 6877 7244 7597 7932 8257 8572 8872 9166 9445 9715 9975 10224 10465 10696 10918 11132 11326
28 359 724 1131 1566 2003 2482 2952 3420 3883 4344 4792 5223 5645 6057 6453 6839 7202 7554 7898 8228 8543 8849 9145 9426 9700 9961 10214 10456 10688 10912 11128 11320
26 335 678 1063 1482 1928 2382 2862 3335 3796 4263 4714 5151 5585 5998 6402 6788 7156 7518 7866 8197 8517 8826 9121 9410 9684 9948 10200 10443 10677 10905 11121 11315
25 326 660 1038 1453 1891 2345 2829 3290 3770 4229 4682 5123 5561 5974 6378 6765 7144 7504 7849 8182 8511 8815 9114 9401 9679 9941 10195 10441 10675 10900 11118 11311
44 543 1024 1488 1935 2368 2787 3192 3583 3963 4330 4688 5034 5371 5699 6018 6329 6632 6929 7219 7504 7786 8065 8342 8621 8910 9203 9498 9789 10075 10354 10624 10861
44 544 1025 1490 1937 2371 2790 3195 3587 3967 4335 4693 5040 5377 5705 6024 6335 6638 6935 7226 7511 7792 8071 8348 8627 8915 9208 9502 9793 10079 10359 10629 10866
44 545 1028 1494 1943 2378 2798 3205 3598 3979 4348 4706 5054 5392 5721 6041 6352 6656 6953 7244 7529 7810 8089 8366 8644 8930 9222 9516 9806 10092 10371 10640 10877
44 547 1033 1501 1953 2389 2812 3220 3615 3998 4369 4728 5078 5417 5747 6068 6380 6684 6982 7273 7558 7840 8118 8394 8670 8954 9245 9537 9827 10111 10390 10658 10895
44 548 1036 1507 1961 2401 2827 3239 3638 4024 4397 4759 5110 5451 5782 6105 6418 6724 7022 7313 7599 7880 8158 8433 8708 8988 9276 9567 9855 10138 10416 10684 10919
44 548 1035 1510 1966 2409 2839 3255 3657 4047 4425 4791 5147 5491 5825 6151 6466 6773 7072 7364 7650 7932 8209 8483 8756 9031 9316 9604 9891 10173 10449 10715 10950
44 545 1035 1508 1970 2416 2849 3269 3676 4070 4451 4821 5180 5528 5867 6196 6514 6825 7126 7422 7709 7992 8270 8543 8813 9085 9364 9650 9934 10214 10488 10753 10986
43 541 1027 1504 1969 2418 2856 3278 3689 4087 4473 4848 5212 5565 5908 6240 6561 6875 7181 7477 7767 8052 8330 8604 8875 9145 9419 9701 9983 10261 10533 10796 11028
43 536 1024 1500 1964 2414 2853 3280 3694 4096 4488 4867 5236 5594 5940 6276 6602 6919 7228 7530 7822 8109 8390 8664 8935 9204 9473 9750 10029 10306 10577 10841 11072
42 530 1010 1490 1950 2402 2846 3278 3694 4103 4497 4882 5255 5616 5967 6309 6640 6961 7273 7577 7871 8160 8442 8719 8989 9257 9524 9794 10072 10347 10617 10880 11111
41 520 1002 1465 1934 2384 2832 3267 3687 4100 4499 4888 5266 5632 5989 6333 6668 6995 7310 7616 7915 8207 8491 8769 9041 9308 9571 9836 10105 10379 10647 10908 11139
40 507 981 1450 1911 2362 2813 3247 3673 4088 4494 4884 5267 5639 6000 6351 6689 7018 7337 7649 7950 8245 8531 8809 9083 9350 9612 9875 10135 10404 10671 10931 11160
39 498 963 1419 1881 2334 2787 3223 3650 4068 4477 4877 5264 5639 6004 6360 6703 7038 7361 7673 7978 8276 8566 8848 9122 9389 9650 9909 10165 10422 10686 10941 11171
38 483 937 1393 1851 2299 2745 3190 3620 4040 4452 4853 5247 5627 5998 6357 6707 7045 7372 7691 7999 8299 8590 8873 9149 9416 9678 9935 10188 10437 10693 10947 11174
37 466 906 1355 1806 2257 2699 3144 3579 4001 4419 4823 5223 5606 5983 6347 6703 7042 7375 7698 8010 8313 8608 8892 9170 9440 9701 9958 10206 10452 10696 10944 11168
35 450 876 1317 1755 2201 2647 3090 3524 3956 4373 4783 5188 5576 5956 6328 6682 7032 7367 7693 8009 8315 8612 8901 9181 9449 9713 9970 10217 10460 10697 10934 11155
34 430 841 1270 1704 2148 2585 3024 3463 3896 4313 4729 5136 5537 5920 6293 6656 7006 7349 7676 7998 8310 8609 8900 9182 9453 9717 9972 10218 10460 10693 10920 11129
32 408 805 1220 1643 2074 2519 2954 3390 3831 4252 4673 5081 5483 5872 6248 6619 6974 7319 7655 7977 8290 8593 8885 9168 9442 9707 9964 10211 10451 10682 10905 11107
30 386 763 1167 1578 2004 2433 2875 3312 3748 4179 4599 5012 5415 5813 6196 6569 6930 7280 7618 7946 8261 8569 8863 9151 9427 9692 9951 10196 10437 10669 10892 11092
28 363 720 1106 1506 1919 2349 2781 3224 3657 4084 4513 4935 5346 5745 6132 6511 6875 7234 7576 7906 8227 8536 8835 9122 9402 9670 9929 10179 10418 10652 10876 11076
27 340 675 1042 1428 1835 2245 2683 3118 3557 3985 4418 4850 5265 5666 6059 6445 6815 7176 7522 7860 8183 8495 8802 9089 9373 9645 9906 10158 10401 10633 10860 11062
25 317 630 978 1347 1735 2147 2568 3009 3440 3876 4319 4746 5169 5580 5977 6367 6745 7109 7464 7800 8135 8448 8756 9054 9337 9611 9876 10130 10377 10612 10838 11042
25 308 614 953 1315 1701 2099 2530 2960 3398 3844 4274 4700 5131 5546 5948 6336 6720 7086 7438 7783 8113 8435 8738 9037 9323 9599 9866 10120 10366 10603 10831 11035
41 503 950 1383 1801 2206 2600 2981 3352 3712 4062 4404 4737 5063 5380 5692 5997 6296 6592 6883 7173 7462 7755 8056 8363 8673 8981 9288 9590 9885 10172 10450 10693
41 504 952 1385 1803 2209 2603 2985 3356 3717 4068 4410 4743 5069 5387 5698 6003 6303 6599 6890 7180 7469 7761 8062 8369 8678 8986 9293 9594 9890 10177 10454 10697
41 506 955 1390 1810 2217 2613 2996 3368 3730 4082 4425 4760 5086 5405 5717 6022 6323 6618 6910 7199 7488 7779 8078 8385 8693 9001 9307 9608 9902 10190 10466 10709
41 509 961 1398 1821 2230 2628 3014 3388 3752 4105 4450 4786 5114 5434 5747 6053 6354 6650 6942 7231 7520 7809 8106 8410 8717 9024 9329 9630 9923 10210 10486 10728
41 511 966 1407 1833 2247 2648 3037 3415 3781 4138 4485 4823 5153 5474 5789 6096 6398 6694 6987 7275 7563 7851 8144 8445 8751 9056 9360 9659 9952 10238 10513 10754
41 512 968 1412 1841 2258 2663 3057 3439 3811 4173 4525 4866 5200 5525 5841 6150 6453 6750 7043 7331 7618 7905 8193 8491 8794 9097 9399 9697 9989 10273 10547 10788
41 511 968 1413 1849 2268 2679 3077 3464 3840 4206 4562 4908 5246 5574 5895 6207 6514 6814 7109 7399 7685 7970 8255 8546 8846 9146 9446 9742 10032 10315 10588 10827
41 508 964 1413 1850 2275 2688 3090 3482 3864 4233 4594 4946 5289 5623 5947 6265 6575 6877 7174 7466 7753 8038 8322 8609 8905 9203 9501 9794 10082 10363 10634 10872
40 503 963 1410 1848 2274 2691 3095 3493 3878 4255 4622 4978 5324 5662 5992 6313 6627 6933 7233 7528 7818 8105 8388 8672 8961 9257 9553 9845 10133 10413 10685 10922
40 498 951 1402 1838 2266 2687 3099 3500 3889 4269 4641 5003 5354 5697 6032 6357 6676 6986 7289 7587 7878 8164 8449 8729 9012 9303 9597 9890 10177 10458 10728 10966
39 490 944 1383 1825 2254 2678 3090 3494 3889 4272 4647 5016 5374 5721 6061 6390 6713 7027 7334 7634 7928 8216 8500 8782 9061 9345 9636 9925 10210 10490 10760 10997
38 480 928 1368 1803 2236 2660 3071 3482 3881 4272 4653 5024 5386 5738 6082 6417 6743 7062 7372 7675 7972 8263 8548 8827 9104 9380 9663 9948 10231 10510 10780 11018
37 473 910 1344 1777 2208 2631 3051 3460 3862 4255 4639 5013 5383 5743 6090 6430 6762 7084 7399 7703 8005 8297 8582 8863 9140 9412 9687 9965 10245 10521 10790 11026
36 460 888 1317 1747 2174 2599 3017 3428 3832 4233 4621 5002 5372 5736 6091 6435 6771 7098 7417 7726 8030 8322 8610 8892 9169 9440 9708 9975 10247 10518 10785 11021
35 445 861 1282 1709 2129 2555 2972 3384 3797 4194 4586 4973 5349 5715 6076 6427 6764 7095 7418 7733 8039 8335 8626 8909 9185 9456 9722 9982 10243 10508 10772 11005
34 429 832 1247 1656 2074 2497 2918 3334 3742 4143 4543 4932 5312 5687 6050 6404 6749 7084 7410 7730 8038 8340 8633 8915 9194 9464 9728 9986 10241 10493 10747 10978
32 411 798 1202 1609 2021 2435 2851 3267 3679 4082 4485 4875 5264 5640 6009 6368 6719 7058 7389 7713 8023 8326 8621 8910 9187 9458 9724 9979 10229 10475 10716 10940
31 391 765 1154 1549 1957 2367 2776 3192 3604 4006 4413 4811 5197 5582 5959 6320 6675 7020 7355 7679 7996 8306 8603 8890 9171 9443 9708 9962 10209 10451 10684 10896
29 370 726 1100 1487 1874 2284 2692 3097 3514 3922 4326 4728 5123 5508 5888 6257 6617 6965 7307 7635 7957 8265 8568 8858 9140 9413 9679 9936 10185 10424 10656 10864
27 349 685 1042 1416 1797 2188 2590 2998 3404 3821 4232 4636 5034 5426 5809 6182 6543 6900 7245 7579 7904 8219 8522 8817 9102 9376 9643 9901 10151 10394 10626 10835
26 327 643 980 1339 1703 2093 2479 2889 3297 3708 4120 4523 4929 5323 5713 6094 6462 6818 7173 7514 7838 8159 8469 8764 9054 9336 9606 9865 10116 10360 10596 10805
25 304 600 918 1258 1609 1979 2368 2760 3176 3575 3987 4403 4810 5216 5607 5993 6366 6732 7090 7434 7766 8092 8403 8711 9001 9284 9558 9822 10076 10321 10560 10771
25 296 584 894 1226 1573 1934 2318 2713 3117 3526 3944 4347 4759 5167 5566 5951 6329 6696 7054 7401 7738 8068 8381 8685 8982 9267 9537 9803 10059 10306 10546 10757
38 468 884 1288 1679 2060 2430 2791 3142 3485 3821 4149 4471 4786 5097 5402 5704 6003 6301 6599 6899 7210 7528 7848 8169 8489 8807 9122 9431 9733 10026 10309 10556
38 468 885 1289 1681 2063 2434 2795 3147 3491 3826 4155 4477 4793 5104 5410 5711 6011 6308 6606 6906 7217 7534 7854 8174 8495 8812 9127 9436 9738 10031 10313 10561
38 470 889 1295 1688 2071 2444 2807 3160 3505 3842 4172 4495 4811 5123 5429 5731 6031 6328 6626 6925 7234 7551 7870 8190 8510 8827 9141 9450 9751 10044 10326 10573
38 473 895 1304 1700 2086 2461 2826 3182 3528 3867 4199 4523 4841 5154 5461 5764 6064 6362 6659 6957 7263 7578 7896 8215 8534 8850 9164 9472 9772 10065 10346 10593
39 477 902 1315 1715 2105 2484 2852 3211 3561 3902 4236 4563 4883 5197 5506 5810 6110 6408 6704 7001 7304 7616 7932 8250 8567 8883 9195 9502 9802 10093 10374 10620
39 479 905 1322 1727 2121 2504 2878 3242 3597 3943 4280 4611 4935 5251 5562 5867 6168 6466 6762 7058 7357 7665 7979 8294 8610 8924 9235 9541 9839 10130 10409 10654
39 478 909 1326 1738 2134 2523 2902 3270 3630 3981 4325 4660 4988 5308 5623 5932 6236 6536 6833 7127 7423 7725 8035 8348 8662 8974 9283 9587 9884 10173 10451 10695
38 477 906 1330 1743 2143 2539 2922 3293 3659 4017 4365 4706 5039 5365 5684 5997 6303 6606 6905 7199 7495 7793 8099 8410 8722 9031 9339 9640 9936 10223 10500 10742
38 474 907 1331 1746 2149 2544 2932 3310 3682 4042 4397 4743 5081 5412 5736 6053 6364 6668 6971 7268 7566 7860 8162 8469 8779 9088 9394 9696 9990 10278 10554 10795
38 471 899 1324 1739 2147 2545 2939 3321 3699 4064 4423 4775 5117 5453 5782 6103 6419 6729 7033 7331 7629 7924 8219 8520 8828 9135 9441 9743 10038 10326 10602 10844
37 465 892 1310 1728 2139 2540 2934 3321 3701 4075 4438 4795 5142 5483 5818 6143 6462 6775 7083 7385 7682 7978 8272 8565 8867 9174 9479 9780 10074 10360 10637 10880
36 456 881 1299 1708 2124 2524 2923 3314 3698 4074 4441 4805 5159 5504 5841 6171 6496 6813 7124 7428 7729 8024 8316 8607 8902 9201 9502 9802 10094 10382 10658 10902
36 448 864 1275 1687 2101 2504 2901 3297 3683 4059 4437 4803 5161 5511 5854 6190 6519 6840 7153 7461 7763 8061 8353 8643 8929 9218 9513 9810 10101 10387 10664 10908
35 438 844 1252 1661 2071 2474 2871 3263 3654 4040 4417 4787 5152 5504 5853 6192 6526 6851 7168 7480 7784 8083 8376 8664 8949 9230 9515 9805 10094 10377 10655 10898
34 424 820 1222 1626 2031 2430 2830 3227 3616 4003 4384 4758 5125 5485 5838 6180 6520 6848 7170 7485 7792 8094 8388 8676 8959 9239 9517 9793 10074 10356 10628 10869
32 411 794 1188 1578 1978 2377 2779 3175 3563 3955 4333 4716 5086 5449 5805 6155 6496 6833 7157 7473 7783 8090 8385 8675 8959 9238 9509 9778 10046 10318 10587 10828
31 395 762 1149 1532 1919 2311 2710 3106 3500 3888 4270 4650 5031 5397 5760 6115 6457 6796 7127 7449 7764 8071 8371 8661 8946 9223 9495 9759 10020 10278 10537 10774
30 376 731 1102 1474 1860 2241 2632 3031 3422 3808 4191 4576 4957 5332 5695 6056 6406 6748 7082 7405 7726 8034 8336 8630 8916 9194 9465 9729 9986 10235 10480 10705
28 357 694 1049 1414 1783 2165 2544 2932 3326 3709 4096 4486 4870 5248 5616 5979 6333 6683 7020 7350 7671 7985 8289 8586 8873 9154 9422 9687 9942 10189 10431 10648
27 337 655 994 1347 1700 2072 2444 2828 3221 3604 3992 4383 4765 5144 5516 5887 6246 6599 6944 7279 7604 7921 8228 8530 8820 9100 9373 9641 9895 10143 10383 10599
26 316 615 936 1271 1611 1973 2334 2712 3091 3479 3866 4260 4649 5027 5406 5784 6145 6503 6854 7191 7522 7846 8158 8461 8757 9040 9316 9584 9844 10094 10337 10553
26 294 574 876 1193 1520 1861 2215 2583 2957 3343 3725 4110 4510 4896 5280 5661 6030 6390 6748 7093 7429 7759 8075 8384 8682 8970 9252 9523 9786 10040 10285 10504
25 286 559 854 1163 1483 1816 2167 2528 2906 3278 3668 4057 4449 4837 5227 5608 5980 6348 6704 7053 7394 7723 8041 8351 8651 8943 9228 9503 9762 10019 10264 10486
35 435 823 1201 1568 1927 2277 2619 2954 3282 3604 3921 4234 4542 4848 5151 5453 5756 6062 6379 6702 7030 7359 7689 8018 8346 8670 8991 9305 9612 9910 10196 10447
35 436 825 1203 1571 1930 2281 2624 2959 3287 3610 3928 4240 4549 4855 5158 5460 5763 6069 6385 6708 7036 7365 7695 8024 8351 8675 8996 9310 9616 9914 10201 10452
35 438 829 1209 1578 1939 2292 2636 2973 3302 3626 3945 4258 4568 4874 5178 5480 5783 6089 6403 6725 7052 7381 7710 8039 8366 8689 9010 9323 9629 9927 10213 10464
36 441 835 1218 1591 1954 2309 2656 2995 3327 3653 3973 4288 4599 4906 5211 5513 5816 6121 6433 6754 7079 7407 7735 8063 8390 8713 9032 9345 9651 9948 10233 10483
36 445 843 1231 1607 1975 2333 2683 3026 3361 3689 4012 4329 4642 4950 5256 5559 5862 6166 6474 6793 7117 7443 7771 8097 8423 8745 9063 9376 9680 9976 10261 10511
36 448 849 1240 1622 1995 2359 2714 3061 3400 3733 4061 4381 4696 5007 5314 5618 5921 6224 6529 6844 7165 7490 7815 8141 8465 8785 9103 9414 9718 10013 10297 10545
36 449 853 1248 1634 2013 2381 2742 3095 3440 3779 4110 4435 4755 5070 5380 5687 5991 6294 6598 6907 7225 7547 7870 8193 8515 8835 9151 9460 9763 10056 10339 10586
36 449 854 1255 1644 2025 2401 2767 3125 3475 3818 4155 4487 4812 5132 5446 5756 6063 6367 6672 6977 7291 7612 7933 8255 8575 8892 9206 9514 9815 10107 10388 10634
36 447 856 1256 1649 2031 2411 2783 3146 3502 3852 4194 4530 4861 5186 5504 5818 6129 6437 6741 7048 7356 7674 7994 8315 8635 8952 9265 9573 9872 10164 10443 10688
36 446 851 1253 1647 2036 2417 2794 3161 3524 3876 4225 4567 4904 5232 5557 5875 6188 6499 6807 7112 7417 7728 8046 8365 8685 9001 9315 9624 9924 10216 10497 10742
35 441 844 1245 1639 2034 2419 2794 3165 3532 3892 4243 4593 4933 5267 5597 5920 6239 6551 6861 7166 7470 7776 8087 8404 8721 9038 9354 9661 9962 10254 10536 10783
35 434 837 1235 1624 2025 2403 2787 3163 3532 3896 4256 4608 4950 5291 5623 5952 6274 6589 6901 7209 7516 7817 8121 8432 8746 9061 9373 9683 9983 10275 10558 10807
34 425 823 1215 1608 2003 2383 2770 3148 3519 3888 4251 4607 4959 5301 5641 5970 6296 6618 6932 7240 7548 7850 8151 8452 8759 9068 9379 9685 9985 10278 10562 10811
33 418 805 1195 1585 1976 2358 2739 3120 3497 3869 4234 4591 4946 5297 5638 5974 6305 6629 6948 7260 7568 7871 8169 8465 8761 9064 9368 9669 9970 10262 10544 10794
32 406 784 1168 1550 1938 2320 2700 3080 3457 3831 4200 4566 4923 5274 5624 5963 6297 6624 6943 7262 7570 7875 8173 8469 8760 9049 9343 9640 9936 10225 10507 10757
31 393 761 1137 1510 1892 2272 2652 3030 3407 3783 4152 4516 4880 5238 5590 5935 6270 6603 6928 7245 7556 7865 8164 8459 8749 9036 9319 9600 9887 10173 10452 10700
30 379 732 1100 1464 1834 2211 2592 2968 3347 3719 4091 4460 4824 5184 5534 5884 6227 6563 6893 7211 7528 7837 8140 8434 8725 9008 9287 9562 9833 10108 10382 10626
29 362 703 1055 1412 1775 2139 2516 2892 3262 3634 4003 4374 4744 5105 5465 5819 6164 6503 6836 7163 7481 7791 8096 8395 8686 8970 9246 9517 9783 10043 10303 10539
28 344 668 1007 1352 1705 2062 2426 2799 3168 3535 3907 4284 4654 5020 5381 5734 6083 6426 6764 7095 7414 7733 8039 8334 8629 8913 9191 9461 9722 9978 10228 10450
27 325 632 954 1287 1624 1974 2325 2693 3057 3419 3797 4168 4535 4901 5268 5628 5985 6331 6672 7006 7332 7652 7959 8262 8558 8840 9120 9391 9654 9908 10155 10376
26 305 593 899 1215 1538 1875 2216 2575 2931 3294 3664 4032 4401 4773 5143 5511 5866 6217 6561 6900 7234 7554 7869 8173 8474 8759 9040 9314 9581 9836 10084 10309
26 285 554 842 1140 1448 1766 2098 2440 2795 3145 3516 3880 4250 4626 4996 5363 5728 6087 6435 6780 7116 7443 7762 8072 8374 8670 8953 9230 9497 9761 10011 10237
25 277 540 821 1111 1413 1723 2054 2387 2735 3091 3450 3816 4196 4563 4932 5304 5673 6029 6383 6727 7068 7397 7716 8031 8337 8632 8923 9197 9465 9727 9981 10207
35 406 769 1123 1469 1807 2139 2465 2786 3101 3412 3721 4026 4331 4634 4939 5248 5566 5893 6223 6557 6893 7230 7566 7901 8233 8562 8887 9205 9516 9817 10107 10361
35 406 770 1125 1471 1811 2143 2470 2791 3106 3418 3727 4033 4337 4641 4946 5255 5573 5899 6229 6563 6899 7235 7571 7906 8238 8567 8892 9210 9520 9822 10111 10365
35 408 774 1131 1479 1820 2154 2482 2805 3122 3435 3744 4051 4356 4660 4966 5274 5591 5916 6246 6579 6914 7250 7586 7920 8252 8581 8905 9223 9533 9834 10123 10377
35 412 781 1141 1492 1835 2172 2503 2827 3147 3461 3773 4081 4387 4692 4997 5305 5620 5944 6273 6605 6940 7275 7610 7944 8276 8603 8927 9244 9554 9854 10143 10396
35 416 790 1154 1509 1857 2197 2531 2859 3181 3498 3812 4122 4430 4736 5042 5349 5661 5983 6311 6642 6976 7310 7644 7977 8308 8635 8958 9274 9582 9882 10170 10422
35 420 798 1167 1527 1880 2226 2565 2898 3224 3546 3862 4175 4485 4792 5099 5406 5716 6034 6360 6689 7021 7355 7687 8019 8348 8674 8996 9311 9619 9918 10205 10456
35 423 803 1177 1541 1900 2253 2598 2936 3268 3594 3916 4233 4548 4858 5167 5475 5783 6097 6420 6747 7077 7409 7740 8070 8398 8722 9043 9357 9663 9961 10246 10497
35 424 808 1184 1553 1918 2273 2625 2969 3306 3638 3966 4290 4609 4923 5236 5546 5857 6168 6488 6814 7142 7472 7802 8129 8456 8778 9098 9410 9715 10011 10295 10544
34 424 810 1188 1560 1928 2290 2644 2994 3337 3677 4010 4337 4662 4982 5298 5612 5923 6236 6552 6876 7204 7534 7863 8191 8518 8840 9159 9470 9773 10067 10350 10598
34 423 808 1188 1562 1932 2298 2660 3014 3365 3706 4044 4378 4708 5033 5354 5671 5985 6299 6612 6931 7257 7585 7914 8243 8568 8892 9212 9524 9829 10124 10408 10655
34 420 803 1184 1558 1932 2303 2665 3023 3377 3727 4068 4409 4742 5070 5398 5719 6037 6352 6666 6980 7298 7624 7951 8280 8605 8930 9250 9563 9869 10165 10450 10700
33 414 796 1174 1550 1926 2296 2661 3024 3382 3733 4083 4427 4764 5101 5426 5756 6076 6392 6707 7021 7335 7651 7975 8302 8626 8951 9270 9586 9890 10189 10475 10727
32 407 784 1159 1536 1911 2277 2650 3014 3373 3729 4083 4432 4774 5111 5446 5775 6098 6419 6734 7047 7360 7671 7987 8308 8631 8952 9272 9585 9893 10190 10479 10730
32 400 770 1142 1512 1887 2253 2622 2991 3353 3713 4067 4420 4764 5110 5449 5779 6105 6430 6748 7064 7377 7685 7993 8303 8619 8936 9252 9564 9871 10170 10459 10712
31 389 751 1116 1483 1853 2220 2585 2954 3319 3681 4039 4392 4742 5086 5429 5767 6099 6426 6747 7064 7376 7684 7988 8293 8595 8902 9213 9522 9826 10125 10414 10666
31 377 729 1088 1446 1810 2177 2542 2903 3270 3630 3990 4351 4702 5051 5398 5734 6068 6399 6724 7041 7357 7664 7968 8271 8567 8861 9160 9461 9761 10055 10342 10597
30 364 704 1053 1404 1759 2121 2485 2847 3209 3569 3929 4287 4643 4990 5340 5683 6020 6353 6676 6999 7315 7627 7932 8233 8527 8819 9105 9392 9678 9966 10249 10501
29 349 676 1013 1354 1701 2054 2413 2770 3127 3484 3844 4202 4562 4913 5264 5610 5953 6285 6619 6941 7262 7576 7883 8183 8476 8767 9049 9328 9603 9876 10149 10397
28 332 644 969 1298 1636 1977 2327 2676 3030 3387 3748 4108 4462 4819 5172 5519 5863 6203 6536 6863 7187 7499 7809 8110 8406 8694 8977 9253 9521 9785 10041 10276
28 314 610 919 1235 1560 1889 2230 2574 2919 3274 3631 3984 4344 4702 5058 5407 5754 6096 6431 6762 7086 7405 7716 8020 8315 8605 8890 9163 9430 9691 9944 10172
27 295 574 866 1166 1476 1795 2119 2458 2793 3146 3492 3844 4209 4563 4916 5269 5617 5966 6307 6639 6965 7288 7606 7913 8210 8500 8788 9064 9332 9594 9849 10076
26 275 536 811 1093 1388 1690 2002 2327 2656 2994 3337 3689 4044 4395 4755 5111 5464 5811 6156 6492 6828 7152 7473 7783 8086 8382 8672 8953 9228 9490 9748 9977
26 268 522 790 1066 1354 1649 1956 2274 2599 2931 3274 3622 3978 4333 4686 5040 5399 5750 6093 6433 6770 7098 7417 7733 8039 8334 8627 8910 9185 9451 9710 9943
35 379 719 1053 1379 1700 2017 2328 2637 2942 3245 3547 3849 4153 4461 4779 5104 5435 5769 6107 6447 6788 7130 7470 7809 8145 8478 8806 9127 9441 9745 10037 10293
35 380 721 1055 1382 1704 2021 2333 2642 2947 3251 3553 3856 4160 4468 4785 5110 5440 5775 6113 6452 6793 7135 7475 7814 8150 8483 8811 9132 9445 9749 10041 10297
35 382 725 1061 1390 1713 2032 2346 2655 2962 3267 3570 3873 4178 4485 4802 5127 5457 5791 6128 6467 6808 7149 7489 7828 8164 8496 8823 9144 9457 9761 10053 10308
35 385 732 1071 1402 1729 2050 2366 2678 2987 3293 3598 3902 4207 4515 4830 5154 5483 5817 6154 6492 6832 7173 7512 7850 8186 8517 8844 9164 9477 9780 10071 10326
35 390 741 1084 1420 1750 2075 2394 2710 3021 3330 3637 3943 4249 4556 4869 5192 5520 5853 6189 6527 6866 7206 7544 7881 8216 8547 8873 9193 9504 9806 10097 10352
35 395 750 1099 1440 1775 2105 2430 2750 3065 3377 3686 3994 4302 4610 4921 5241 5568 5900 6234 6571 6909 7248 7585 7921 8255 8585 8910 9229 9539 9840 10130 10384
35 398 757 1111 1457 1798 2133 2464 2789 3111 3428 3743 4055 4365 4675 4986 5303 5627 5957 6290 6625 6962 7299 7636 7970 8303 8631 8955 9272 9582 9882 10170 10423
35 400 763 1121 1472 1818 2160 2495 2827 3154 3478 3797 4114 4429 4742 5055 5371 5694 6022 6355 6689 7025 7360 7695 8028 8358 8685 9008 9324 9632 9930 10218 10469
34 401 766 1127 1483 1835 2179 2521 2856 3192 3519 3844 4166 4485 4803 5119 5436 5756 6085 6416 6751 7087 7423 7758 8090 8421 8747 9069 9383 9689 9986 10272 10522
34 400 768 1130 1488 1841 2194 2540 2882 3220 3555 3884 4210 4534 4856 5176 5495 5814 6137 6469 6803 7138 7476 7810 8144 8475 8803 9126 9441 9748 10045 10331 10581
34 399 765 1129 1487 1844 2199 2549 2894 3238 3577 3914 4244 4574 4899 5222 5543 5864 6184 6510 6842 7176 7511 7849 8181 8514 8843 9166 9484 9793 10092 10379 10630
33 395 760 1121 1482 1840 2199 2551 2901 3247 3589 3929 4265 4600 4930 5255 5579 5903 6222 6543 6868 7201 7534 7868 8202 8534 8863 9188 9507 9816 10118 10407 10661
32 389 751 1109 1471 1828 2186 2539 2895 3242 3589 3934 4276 4610 4944 5274 5599 5924 6246 6568 6885 7208 7537 7870 8202 8533 8861 9185 9507 9817 10120 10411 10665
32 384 739 1096 1452 1809 2162 2522 2871 3226 3574 3921 4266 4608 4944 5275 5606 5933 6254 6575 6895 7210 7531 7856 8183 8511 8838 9161 9480 9793 10096 10388 10643
31 374 722 1072 1425 1780 2130 2486 2844 3193 3545 3894 4239 4583 4925 5260 5592 5921 6246 6566 6885 7201 7516 7830 8145 8468 8791 9111 9428 9740 10043 10335 10595
31 363 702 1046 1391 1741 2093 2443 2792 3146 3498 3850 4196 4541 4886 5220 5555 5889 6216 6538 6858 7175 7486 7795 8102 8411 8722 9033 9346 9655 9958 10251 10511
30 351 679 1013 1352 1694 2041 2388 2740 3090 3437 3786 4133 4475 4825 5163 5501 5832 6161 6488 6811 7129 7440 7750 8053 8353 8655 8950 9256 9557 9854 10145 10402
29 337 652 979 1303 1638 1978 2319 2662 3008 3353 3702 4047 4397 4740 5083 5427 5759 6094 6418 6746 7062 7376 7685 7987 8286 8583 8871 9159 9444 9734 10018 10272
28 321 623 936 1252 1576 1901 2239 2570 2914 3261 3606 3949 4294 4642 4988 5330 5665 5999 6328 6655 6976 7286 7596 7905 8199 8494 8780 9060 9337 9609 9878 10123
28 304 591 888 1193 1501 1820 2146 2474 2807 3144 3480 3824 4171 4522 4867 5208 5544 5881 6212 6537 6860 7180 7487 7795 8090 8384 8672 8951 9223 9490 9748 9983
27 286 557 838 1128 1423 1729 2037 2360 2683 3011 3343 3689 4030 4372 4717 5063 5399 5737 6071 6401 6725 7043 7357 7664 7967 8258 8547 8827 9100 9366 9625 9854
26 268 521 785 1058 1337 1628 1924 2230 2543 2862 3189 3526 3865 4203 4544 4885 5231 5568 5904 6238 6567 6892 7205 7517 7819 8118 8409 8693 8967 9236 9498 9733
26 261 507 765 1031 1304 1587 1877 2180 2485 2801 3128 3458 3796 4135 4473 4814 5160 5498 5837 6171 6501 6825 7145 7456 7758 8063 8355 8639 8917 9188 9449 9687
35 355 675 990 1300 1606 1908 2208 2507 2804 3102 3402 3706 4020 4341 4669 5001 5337 5677 6019 6363 6708 7053 7396 7738 8077 8413 8743 9067 9382 9689 9983 10241
35 356 677 992 1302 1609 1912 2213 2512 2809 3108 3408 3712 4026 4347 4674 5006 5342 5682 6024 6368 6713 7057 7401 7743 8082 8417 8748 9071 9386 9693 9987 10245
35 358 681 998 1310 1618 1923 2225 2525 2824 3123 3424 3728 4041 4362 4689 5021 5357 5697 6038 6382 6726 7071 7414 7756 8094 8429 8759 9083 9398 9703 9997 10255
35 362 688 1008 1323 1633 1941 2245 2547 2848 3149 3450 3755 4067 4388 4715 5046 5382 5721 6062 6405 6749 7093 7436 7777 8115 8449 8779 9101 9416 9721 10015 10272
35 366 697 1021 1340 1655 1965 2273 2578 2881 3184 3487 3793 4104 4424 4750 5081 5416 5754 6095 6437 6780 7124 7466 7806 8143 8477 8806 9128 9442 9746 10039 10295
35 372 707 1037 1361 1681 1997 2309 2617 2924 3229 3535 3842 4152 4470 4795 5126 5460 5797 6137 6478 6821 7163 7504 7844 8180 8513 8841 9162 9474 9778 10070 10325
35 376 715 1050 1381 1706 2028 2346 2660 2972 3282 3591 3901 4212 4528 4852 5181 5514 5850 6189 6529 6871 7212 7552 7890 8225 8556 8883 9203 9515 9817 10108 10363
35 379 723 1062 1398 1728 2055 2380 2700 3017 3333 3647 3961 4274 4591 4914 5243 5577 5913 6251 6590 6930 7269 7608 7944 8278 8608 8934 9252 9563 9864 10153 10407
34 380 727 1071 1410 1746 2078 2407 2734 3056 3378 3697 4014 4332 4651 4972 5301 5635 5972 6311 6651 6992 7332 7670 8006 8340 8668 8992 9309 9618 9917 10205 10457
34 381 730 1076 1418 1758 2094 2428 2762 3089 3415 3739 4062 4383 4703 5026 5352 5685 6023 6362 6701 7043 7384 7724 8062 8396 8727 9052 9369 9678 9977 10264 10515
34 380 729 1077 1421 1764 2105 2443 2779 3111 3442 3770 4098 4422 4747 5071 5395 5725 6060 6398 6738 7081 7423 7763 8101 8438 8769 9096 9415 9726 10027 10316 10569
33 377 725 1071 1419 1763 2104 2447 2787 3124 3458 3791 4121 4450 4777 5104 5429 5755 6083 6419 6758 7100 7442 7783 8123 8458 8792 9120 9441 9754 10057 10348 10603
33 373 718 1063 1409 1753 2099 2440 2780 3124 3460 3797 4133 4462 4794 5121 5449 5773 6102 6430 6762 7100 7441 7781 8119 8456 8790 9119 9442 9756 10061 10355 10612
32 368 707 1049 1393 1735 2081 2427 2766 3111 3451 3787 4126 4460 4794 5122 5452 5777 6102 6428 6753 7083 7420 7757 8092 8428 8760 9090 9413 9728 10034 10329 10590
32 360 692 1031 1369 1711 2052 2395 2743 3077 3424 3762 4102 4437 4773 5106 5436 5765 6088 6410 6736 7055 7382 7712 8045 8376 8705 9033 9355 9671 9979 10275 10533
31 350 675 1007 1339 1677 2016 2356 2693 3036 3383 3718 4057 4400 4731 5070 5400 5729 6057 6381 6698 7016 7335 7655 7971 8297 8623 8945 9265 9579 9887 10184 10446
30 339 654 976 1304 1632 1967 2304 2642 2983 3319 3655 3995 4336 4677 5006 5342 5671 6002 6326 6644 6963 7279 7593 7903 8212 8524 8838 9152 9464 9768 10063 10326
29 326 629 944 1258 1579 1910 2237 2566 2901 3235 3575 3913 4253 4594 4933 5263 5597 5923 6245 6568 6886 7202 7514 7821 8121 8423 8722 9019 9321 9620 9911 10171
29 311 603 903 1209 1521 1835 2161 2482 2813 3149 3482 3813 4151 4489 4825 5163 5492 5822 6142 6471 6787 7100 7411 7717 8017 8314 8609 8896 9180 9461 9744 9999
28 295 572 859 1154 1450 1757 2068 2385 2707 3030 3360 3696 4031 4364 4697 5030 5361 5691 6020 6345 6662 6979 7288 7594 7894 8188 8479 8763 9038 9309 9577 9817
27 278 540 811 1092 1376 1668 1966 2272 2584 2898 3224 3553 3882 4214 4545 4878 5208 5540 5866 6190 6512 6829 7138 7447 7747 8042 8330 8612 8888 9157 9417 9656
26 260 505 760 1024 1292 1571 1855 2146 2448 2753 3070 3385 3713 4039 4367 4698 5035 5363 5690 6015 6336 6654 6968 7275 7577 7875 8168 8451 8728 9000 9264 9502
26 254 492 740 999 1260 1532 1809 2096 2394 2694 3006 3317 3644 3967 4293 4626 4955 5284 5615 5942 6265 6583 6896 7203 7508 7810 8098 8386 8664 8937 9204 9443
35 334 636 935 1230 1523 1814 2105 2397 2690 2988 3294 3609 3930 4256 4588 4924 5264 5607 5952 6299 6646 6994 7340 7684 8025 8363 8695 9021 9338 9646 9942 10201
35 335 638 937 1232 1526 1818 2109 2401 2695 2993 3299 3614 3935 4261 4593 4929 5269 5612 5957 6303 6651 6998 7344 7688 8029 8367 8699 9025 9342 9650 9946 10205
35 337 642 943 1240 1535 1828 2121 2414 2709 3007 3313 3628 3949 4275 4607 4943 5282 5625 5970 6316 6663 7010 7356 7700 8041 8378 8710 9035 9352 9659 9955 10214
35 340 648 952 1252 1550 1845 2140 2435 2731 3030 3336 3651 3972 4298 4630 4965 5305 5647 5992 6337 6684 7031 7376 7719 8060 8396 8728 9052 9369 9676 9971 10229
35 345 657 965 1269 1570 1869 2167 2465 2763 3063 3369 3683 4004 4331 4662 4997 5336 5678 6022 6367 6713 7059 7404 7746 8086 8422 8753 9076 9392 9698 9993 10251
35 351 668 981 1290 1596 1900 2201 2502 2803 3105 3412 3726 4046 4372 4703 5038 5376 5718 6061 6405 6751 7096 7439 7781 8120 8455 8785 9108 9422 9728 10021 10278
35 355 678 997 1312 1623 1933 2240 2546 2852 3157 3465 3778 4098 4424 4754 5089 5426 5767 6109 6452 6797 7141 7484 7824 8162 8496 8825 9146 9460 9764 10057 10313
35 360 686 1010 1330 1648 1964 2277 2588 2898 3209 3521 3835 4156 4483 4813 5148 5485 5825 6166 6509 6852 7195 7536 7875 8212 8544 8872 9193 9505 9808 10099 10354
34 362 693 1021 1345 1669 1989 2308 2624 2939 3255 3571 3888 4209 4536 4869 5206 5544 5885 6228 6571 6914 7256 7597 7935 8270 8601 8927 9246 9557 9859 10149 10402
34 363 697 1027 1356 1682 2009 2332 2653 2975 3294 3613 3935 4257 4583 4916 5252 5593 5934 6278 6623 6967 7312 7654 7994 8330 8662 8988 9307 9617 9917 10205 10458
34 364 698 1030 1361 1692 2021 2349 2674 2999 3324 3648 3971 4295 4620 4952 5288 5628 5970 6315 6660 7006 7351 7695 8037 8375 8708 9037 9358 9670 9972 10262 10515
33 362 695 1029 1360 1693 2025 2355 2685 3015 3343 3670 3997 4321 4650 4977 5311 5649 5990 6334 6679 7025 7371 7716 8059 8398 8734 9065 9388 9702 10007 10300 10555
33 359 691 1022 1355 1687 2022 2354 2685 3016 3346 3677 4008 4335 4664 4993 5320 5655 5992 6335 6678 7023 7369 7713 8056 8396 8734 9064 9390 9707 10015 10310 10569
32 353 681 1011 1342 1673 2007 2340 2674 3005 3340 3673 4004 4335 4665 4990 5320 5652 5980 6316 6657 6999 7341 7685 8027 8367 8704 9036 9361 9679 9989 10287 10549
32 347 668 994 1321 1651 1982 2315 2649 2979 3316 3648 3981 4314 4644 4974 5302 5632 5958 6284 6617 6954 7290 7632 7971 8308 8643 8976 9301 9622 9928 10228 10491
31 338 653 972 1293 1619 1946 2277 2607 2942 3277 3605 3942 4273 4604 4935 5266 5594 5921 6245 6567 6891 7219 7552 7884 8219 8550 8880 9205 9523 9833 10134 10394
30 327 634 946 1261 1580 1901 2227 2556 2886 3216 3545 3880 4216 4544 4875 5204 5531 5858 6184 6505 6823 7143 7466 7783 8105 8433 8754 9077 9393 9701 10002 10268
29 316 611 914 1220 1531 1847 2165 2487 2812 3137 3469 3800 4132 4461 4795 5119 5452 5773 6096 6415 6735 7051 7365 7677 7987 8294 8605 8921 9227 9534 9832 10095
29 302 586 877 1174 1472 1780 2092 2405 2728 3051 3373 3697 4026 4357 4687 5016 5341 5664 5986 6310 6621 6937 7247 7555 7860 8159 8456 8750 9046 9342 9631 9892
28 287 557 836 1119 1409 1702 2006 2309 2625 2936 3253 3580 3905 4228 4552 4876 5204 5528 5851 6170 6485 6799 7106 7415 7714 8010 8302 8590 8874 9151 9424 9671
27 271 526 790 1059 1335 1619 1906 2203 2504 2805 3120 3438 3754 4078 4399 4722 5042 5363 5686 6007 6321 6633 6939 7246 7546 7841 8135 8418 8695 8968 9232 9473
26 254 493 742 995 1255 1523 1799 2081 2370 2662 2965 3272 3585 3900 4213 4534 4857 5174 5494 5811 6128 6440 6753 7058 7358 7654 7944 8228 8510 8778 9046 9285
26 248 481 723 970 1224 1487 1755 2033 2318 2606 2902 3205 3514 3825 4141 4457 4777 5096 5418 5733 6051 6362 6673 6981 7282 7577 7869 8156 8433 8707 8976 9217
35 315 602 886 1169 1451 1734 2019 2309 2606 2911 3222 3540 3864 4194 4528 4867 5209 5554 5902 6250 6600 6949 7297 7643 7986 8325 8659 8986 9305 9614 9912 10172
35 316 603 888 1171 1454 1738 2023 2313 2610 2915 3227 3545 3869 4198 4533 4871 5213 5559 5906 6254 6604 6953 7301 7647 7990 8329 8663 8989 9308 9617 9915 10175
35 318 607 894 1178 1463 1748 2034 2324 2622 2927 3239 3557 3882 4211 4545 4884 5226 5571 5918 6266 6615 6964 7312 7657 8000 8338 8672 8999 9317 9626 9923 10183
35 321 613 903 1190 1477 1764 2052 2344 2642 2947 3260 3578 3902 4232 4566 4904 5246 5591 5937 6285 6634 6983 7330 7675 8017 8355 8688 9014 9332 9641 9937 10197
35 326 622 915 1206 1497 1787 2078 2371 2669 2976 3288 3607 3932 4261 4595 4933 5274 5619 5965 6312 6661 7008 7355 7699 8041 8378 8711 9036 9353 9661 9957 10216
35 332 633 932 1227 1522 1816 2110 2406 2705 3012 3326 3645 3969 4299 4633 4970 5311 5655 6001 6347 6695 7042 7388 7731 8072 8408 8740 9065 9381 9688 9983 10241
35 337 644 948 1250 1550 1849 2148 2448 2750 3058 3372 3692 4016 4345 4679 5016 5357 5700 6045 6391 6737 7083 7428 7771 8110 8446 8776 9100 9415 9721 10015 10272
35 341 653 963 1270 1575 1881 2186 2491 2797 3106 3423 3745 4070 4401 4735 5072 5411 5754 6098 6443 6788 7133 7477 7818 8157 8491 8820 9143 9457 9761 10054 10310
35 345 661 975 1286 1598 1908 2218 2528 2839 3151 3469 3793 4122 4454 4789 5128 5470 5813 6158 6502 6848 7192 7534 7874 8211 8544 8872 9193 9506 9809 10100 10355
34 347 666 982 1299 1614 1930 2244 2560 2874 3189 3509 3834 4163 4497 4834 5175 5518 5863 6209 6556 6903 7249 7593 7934 8271 8604 8932 9251 9562 9864 10154 10408
34 347 668 988 1306 1626 1944 2264 2582 2899 3220 3541 3866 4195 4529 4867 5208 5552 5899 6246 6594 6943 7290 7637 7980 8319 8654 8984 9306 9619 9922 10212 10466
34 347 666 988 1309 1629 1950 2273 2595 2918 3239 3562 3889 4215 4549 4886 5228 5571 5917 6265 6614 6963 7313 7660 8005 8346 8684 9016 9340 9655 9961 10255 10511
33 344 664 983 1304 1626 1949 2274 2598 2923 3247 3574 3900 4226 4557 4891 5229 5572 5917 6264 6612 6962 7310 7659 8005 8347 8686 9020 9347 9666 9974 10270 10529
33 340 656 975 1293 1615 1939 2262 2588 2914 3238 3565 3892 4221 4551 4881 5215 5553 5895 6239 6586 6934 7282 7630 7976 8318 8658 8991 9319 9640 9952 10252 10514
32 335 645 960 1275 1595 1917 2242 2566 2891 3217 3549 3873 4199 4528 4859 5188 5519 5853 6191 6535 6878 7226 7570 7913 8256 8594 8930 9256 9577 9891 10193 10458
31 327 631 940 1252 1567 1884 2207 2528 2855 3179 3505 3836 4161 4488 4819 5147 5472 5800 6130 6464 6801 7140 7481 7820 8160 8497 8831 9159 9481 9795 10093 10359
31 317 614 915 1219 1530 1843 2160 2479 2802 3123 3445 3775 4103 4425 4757 5077 5409 5736 6058 6383 6708 7035 7365 7701 8032 8364 8693 9021 9341 9653 9956 10224
30 307 593 885 1183 1485 1791 2101 2412 2729 3048 3369 3693 4019 4347 4671 4996 5322 5641 5969 6285 6604 6924 7243 7561 7880 8200 8525 8845 9160 9469 9770 10037
29 294 569 851 1139 1430 1727 2030 2335 2647 2960 3275 3592 3914 4241 4562 4888 5206 5526 5848 6165 6480 6797 7107 7416 7725 8030 8336 8642 8949 9254 9549 9813
28 280 542 813 1087 1369 1654 1946 2242 2544 2853 3161 3476 3792 4110 4430 4746 5067 5384 5703 6019 6335 6642 6954 7259 7559 7860 8156 8449 8736 9023 9305 9562
28 265 513 769 1031 1298 1573 1851 2137 2429 2725 3027 3334 3645 3955 4268 4585 4899 5215 5531 5844 6159 6464 6771 7078 7373 7672 7961 8249 8531 8804 9074 9317
27 249 481 722 969 1221 1482 1746 2019 2297 2583 2873 3170 3472 3775 4085 4392 4704 5016 5331 5643 5952 6259 6564 6865 7166 7459 7747 8033 8310 8584 8850 9090
27 242 469 704 945 1191 1446 1703 1972 2247 2526 2813 3107 3399 3707 4005 4315 4629 4934 5244 5556 5864 6173 6477 6782 7079 7373 7665 7945 8228 8499 8769 9009
35 299 572 845 1117 1392 1671 1957 2250 2550 2857 3171 3491 3817 4148 4484 4824 5168 5515 5864 6214 6565 6916 7265 7612 7957 8297 8633 8961 9281 9591 9889 10151
35 300 573 847 1120 1395 1674 1960 2253 2554 2861 3175 3495 3821 4152 4488 4828 5172 5519 5868 6218 6569 6919 7269 7616 7960 8300 8636 8964 9283 9594 9892 10153
35 301 577 852 1126 1403 1683 1970 2264 2564 2872 3186 3506 3832 4163 4499 4839 5183 5530 5878 6228 6579 6929 7278 7625 7969 8309 8644 8972 9291 9601 9899 10160
35 305 583 860 1138 1416 1698 1986 2280 2582 2890 3204 3524 3851 4182 4518 4858 5201 5547 5896 6245 6596 6946 7294 7641 7984 8323 8658 8985 9304 9614 9911 10172
35 309 591 872 1153 1435 1719 2008 2304 2606 2915 3230 3550 3877 4208 4544 4883 5227 5573 5920 6269 6619 6969 7317 7662 8005 8344 8678 9005 9323 9632 9929 10189
35 315 602 888 1172 1458 1745 2037 2334 2638 2948 3263 3584 3911 4242 4578 4917 5260 5605 5953 6301 6650 6999 7346 7691 8033 8371 8704 9030 9347 9655 9952 10211
35 320 613 905 1195 1486 1778 2072 2372 2677 2988 3304 3626 3953 4284 4620 4959 5301 5646 5993 6340 6689 7036 7383 7727 8068 8405 8737 9062 9378 9685 9981 10239
35 325 623 920 1216 1512 1810 2109 2412 2720 3034 3353 3676 4003 4335 4670 5009 5351 5695 6041 6388 6735 7082 7427 7770 8110 8446 8777 9101 9416 9722 10016 10273
35 330 631 933 1234 1535 1837 2141 2448 2759 3076 3397 3723 4052 4386 4724 5065 5407 5752 6098 6444 6790 7136 7480 7822 8161 8495 8825 9147 9461 9766 10059 10315
34 332 637 943 1248 1554 1861 2168 2479 2792 3111 3434 3763 4095 4430 4769 5112 5457 5803 6151 6499 6847 7194 7539 7880 8219 8552 8881 9202 9514 9817 10109 10364
34 333 641 949 1257 1567 1878 2189 2503 2817 3137 3461 3792 4125 4462 4803 5147 5493 5841 6190 6539 6890 7239 7586 7930 8270 8606 8936 9258 9572 9875 10166 10419
34 333 641 951 1262 1573 1887 2201 2517 2835 3154 3480 3808 4143 4480 4819 5164 5511 5861 6211 6561 6914 7265 7613 7959 8302 8640 8973 9298 9614 9920 10214 10470
33 331 638 949 1259 1573 1887 2203 2522 2841 3161 3486 3813 4146 4481 4822 5164 5510 5859 6210 6560 6912 7264 7614 7962 8307 8647 8982 9311 9630 9939 10236 10495
33 328 633 941 1252 1565 1878 2195 2513 2835 3156 3479 3804 4134 4467 4803 5145 5489 5835 6184 6534 6885 7237 7587 7935 8279 8621 8958 9288 9611 9922 10223 10486
32 324 624 929 1236 1547 1860 2176 2493 2814 3134 3457 3784 4110 4438 4769 5105 5445 5787 6132 6479 6828 7178 7526 7874 8219 8561 8896 9226 9550 9865 10168 10434
31 316 612 911 1215 1522 1831 2144 2460 2780 3096 3421 3740 4069 4394 4720 5050 5382 5717 6056 6397 6742 7086 7432 7775 8119 8459 8796 9127 9446 9762 10067 10336
31 308 596 889 1186 1487 1793 2101 2412 2726 3042 3363 3686 4004 4331 4651 4980 5306 5633 5964 6295 6630 6967 7305 7643 7983 8319 8654 8980 9303 9619 9915 10187
30 297 576 861 1151 1444 1742 2044 2351 2661 2972 3288 3607 3926 4244 4564 4892 5209 5536 5854 6178 6502 6826 7152 7481 7811 8139 8469 8791 9111 9426 9730 9998
29 285 553 829 1107 1394 1682 1977 2276 2579 2884 3193 3505 3821 4139 4456 4775 5089 5411 5728 6044 6362 6676 6992 7306 7619 7933 8252 8567 8877 9187 9486 9754
28 272 530 792 1061 1333 1614 1897 2187 2480 2778 3080 3387 3698 4007 4320 4635 4946 5260 5578 5887 6200 6510 6816 7126 7425 7726 8030 8326 8624 8920 9213 9478
28 258 502 752 1008 1267 1534 1807 2084 2367 2655 2948 3248 3547 3855 4158 4466 4772 5086 5393 5704 6012 6318 6622 6922 7224 7518 7812 8103 8386 8664 8937 9186
27 242 472 707 949 1194 1446 1705 1969 2240 2516 2797 3083 3381 3671 3971 4274 4576 4876 5182 5489 5792 6095 6400 6699 6996 7289 7577 7862 8142 8416 8684 8926
27 236 460 689 925 1165 1411 1664 1924 2187 2461 2737 3022 3308 3604 3892 4190 4493 4791 5094 5399 5704 6008 6310 6607 6901 7194 7488 7770 8048 8323 8591 8832
35 285 547 810 1077 1349 1629 1916 2210 2511 2819 3133 3454 3781 4114 4451 4793 5138 5486 5836 6187 6540 6892 7242 7590 7936 8277 8613 8942 9263 9575 9874 10136
35 285 548 812 1079 1352 1632 1919 2213 2514 2822 3137 3458 3785 4117 4455 4796 5141 5489 5839 6191 6543 6895 7245 7593 7939 8280 8616 8945 9266 9577 9876 10138
35 287 552 817 1085 1359 1640 1927 2222 2523 2832 3147 3468 3795 4127 4465 4806 5151 5499 5849 6200 6552 6903 7253 7601 7946 8287 8623 8952 9272 9583 9882 10144
35 290 557 825 1095 1371 1653 1941 2237 2539 2848 3163 3484 3811 4144 4481 4822 5167 5514 5864 6215 6566 6917 7267 7615 7959 8300 8635 8963 9283 9594 9892 10154
35 294 565 836 1109 1387 1671 1961 2258 2561 2870 3186 3507 3835 4167 4504 4845 5189 5537 5886 6236 6587 6938 7287 7634 7978 8318 8652 8980 9299 9609 9907 10168
35 300 575 850 1127 1408 1694 1986 2285 2589 2899 3215 3537 3865 4197 4534 4875 5219 5566 5914 6264 6614 6964 7313 7659 8002 8341 8675 9002 9321 9630 9927 10187
35 306 586 867 1149 1434 1723 2018 2318 2624 2935 3252 3575 3903 4235 4572 4912 5256 5602 5950 6299 6649 6998 7345 7691 8033 8371 8705 9030 9348 9656 9952 10212
35 311 597 883 1170 1460 1754 2052 2355 2664 2978 3297 3620 3948 4281 4617 4958 5301 5646 5994 6342 6691 7039 7386 7730 8071 8408 8741 9065 9382 9689 9984 10242
35 315 605 897 1189 1483 1781 2083 2390 2702 3019 3340 3666 3997 4331 4670 5010 5354 5699 6046 6393 6741 7088 7434 7777 8117 8453 8784 9108 9423 9729 10023 10280
35 318 613 908 1204 1502 1803 2109 2418 2733 3053 3376 3705 4038 4375 4715 5058 5404 5751 6100 6448 6797 7145 7490 7832 8171 8506 8835 9158 9472 9776 10069 10325
34 320 617 915 1214 1515 1820 2128 2439 2756 3078 3404 3733 4068 4406 4749 5093 5441 5791 6141 6491 6842 7193 7540 7884 8225 8561 8891 9214 9528 9831 10122 10377
34 321 619 918 1219 1524 1830 2140 2452 2771 3093 3420 3750 4085 4425 4768 5113 5462 5813 6165 6517 6870 7222 7572 7918 8261 8601 8933 9259 9575 9881 10175 10431
33 320 617 917 1219 1524 1832 2143 2457 2773 3097 3422 3752 4087 4427 4769 5114 5464 5814 6167 6519 6873 7226 7577 7927 8273 8614 8950 9279 9597 9906 10203 10464
33 317 612 911 1213 1518 1826 2137 2451 2766 3086 3410 3740 4072 4410 4751 5094 5442 5791 6142 6494 6848 7200 7553 7902 8249 8594 8932 9263 9585 9899 10201 10463
32 313 605 901 1200 1503 1810 2119 2432 2747 3066 3386 3710 4039 4373 4710 5051 5395 5741 6089 6439 6792 7144 7495 7841 8189 8533 8872 9205 9531 9846 10150 10418
32 306 594 885 1182 1481 1784 2092 2400 2713 3029 3347 3670 3990 4318 4652 4987 5325 5665 6007 6352 6700 7049 7397 7744 8089 8433 8767 9101 9427 9744 10051 10320
31 298 579 865 1154 1450 1747 2050 2356 2664 2977 3292 3609 3929 4250 4572 4897 5230 5564 5901 6239 6581 6923 7264 7607 7949 8288 8625 8955 9272 9591 9899 10170
30 289 562 840 1122 1409 1702 1997 2297 2601 2906 3217 3530 3844 4161 4479 4802 5121 5447 5770 6097 6430 6764 7097 7431 7766 8099 8431 8757 9078 9396 9701 9957
30 279 541 809 1083 1361 1645 1934 2224 2520 2822 3123 3430 3741 4053 4367 4682 4996 5313 5630 5946 6266 6582 6903 7225 7548 7872 8196 8515 8833 9142 9446 9715
29 266 518 774 1037 1305 1577 1858 2138 2425 2719 3013 3311 3613 3920 4226 4535 4845 5156 5468 5778 6088 6397 6708 7016 7320 7630 7938 8244 8550 8853 9148 9414
28 253 491 736 985 1239 1504 1767 2043 2313 2597 2882 3172 3467 3766 4066 4366 4668 4973 5277 5583 5887 6193 6496 6799 7097 7391 7687 7978 8265 8550 8833 9087
27 238 463 693 929 1170 1417 1672 1926 2195 2457 2735 3013 3299 3583 3877 4171 4464 4758 5058 5361 5661 5961 6261 6554 6848 7143 7431 7715 7995 8270 8539 8782
27 233 451 677 907 1142 1384 1633 1883 2143 2404 2675 2951 3228 3514 3796 4087 4383 4677 4970 5269 5571 5866 6165 6460 6754 7043 7326 7614 7890 8162 8431 8671
35 273 527 786 1050 1322 1601 1887 2181 2482 2791 3106 3428 3756 4089 4428 4770 5116 5465 5816 6168 6521 6874 7226 7575 7921 8263 8600 8930 9251 9563 9863 10126
35 274 528 787 1052 1324 1603 1890 2184 2485 2794 3109 3431 3759 4092 4431 4773 5119 5468 5819 6171 6524 6877 7228 7577 7923 8265 8602 8932 9253 9565 9865 10128
35 276 531 792 1057 1330 1610 1897 2192 2494 2802 3118 3440 3768 4101 4439 4781 5127 5476 5827 6179 6532 6884 7235 7584 7930 8271 8608 8938 9259 9570 9870 10132
35 278 536 799 1066 1341 1622 1910 2205 2507 2816 3132 3454 3782 4115 4453 4795 5141 5490 5840 6192 6544 6896 7247 7595 7941 8282 8618 8947 9268 9579 9878 10140
35 282 544 809 1079 1355 1638 1927 2223 2526 2836 3152 3474 3802 4136 4474 4815 5161 5509 5859 6210 6562 6914 7264 7612 7956 8297 8633 8961 9281 9592 9891 10152
35 287 553 822 1095 1373 1658 1950 2247 2551 2862 3178 3501 3829 4162 4500 4842 5187 5534 5884 6234 6586 6937 7286 7633 7978 8317 8653 8980 9300 9610 9907 10168
35 293 564 837 1114 1396 1684 1977 2277 2582 2893 3211 3534 3862 4195 4533 4874 5219 5566 5915 6265 6616 6966 7315 7661 8005 8344 8678 9005 9323 9632 9929 10189
35 298 574 853 1135 1421 1713 2010 2311 2619 2932 3250 3574 3903 4236 4574 4915 5259 5606 5954 6303 6653 7003 7350 7696 8038 8376 8710 9036 9353 9661 9957 10216
35 303 584 866 1153 1444 1739 2039 2345 2656 2972 3293 3619 3949 4284 4622 4963 5307 5653 6001 6349 6698 7047 7393 7738 8079 8416 8748 9073 9390 9697 9992 10250
35 307 591 878 1167 1461 1761 2064 2373 2686 3005 3329 3657 3990 4327 4668 5011 5357 5705 6053 6402 6751 7099 7445 7788 8128 8464 8795 9119 9434 9739 10033 10290
34 309 596 885 1178 1475 1776 2083 2392 2709 3030 3356 3686 4021 4360 4702 5048 5395 5745 6096 6448 6799 7149 7497 7841 8183 8519 8849 9172 9486 9790 10082 10338
34 310 598 890 1184 1483 1785 2094 2404 2722 3044 3369 3702 4037 4378 4722 5069 5419 5770 6123 6476 6829 7181 7532 7879 8223 8562 8895 9221 9536 9843 10136 10392
33 309 597 889 1185 1484 1786 2095 2406 2724 3045 3373 3704 4040 4381 4724 5071 5421 5773 6127 6481 6836 7191 7543 7893 8239 8580 8917 9245 9564 9874 10171 10431
33 307 595 885 1179 1478 1780 2087 2398 2714 3036 3361 3691 4024 4363 4706 5052 5400 5752 6106 6460 6814 7169 7523 7875 8223 8567 8906 9238 9561 9875 10173 10437
32 303 588 877 1169 1465 1765 2070 2379 2692 3010 3333 3659 3991 4326 4665 5008 5353 5703 6053 6406 6760 7112 7466 7817 8166 8511 8853 9187 9512 9829 10134 10402
32 298 578 862 1150 1443 1741 2043 2347 2657 2971 3288 3611 3937 4266 4600 4938 5278 5623 5970 6321 6669 7022 7372 7721 8065 8409 8751 9085 9413 9732 10040 10312
31 291 565 843 1126 1415 1707 2003 2304 2609 2917 3229 3543 3864 4186 4515 4847 5179 5517 5858 6201 6543 6891 7237 7583 7926 8268 8598 8932 9260 9580 9889 10161
30 283 548 820 1095 1376 1663 1954 2248 2546 2848 3156 3464 3776 4092 4412 4733 5057 5385 5716 6050 6385 6722 7060 7398 7737 8074 8409 8737 9060 9366 9674 9947
30 272 528 792 1057 1331 1608 1891 2178 2469 2764 3061 3364 3669 3980 4291 4604 4917 5236 5553 5873 6195 6524 6850 7176 7505 7833 8159 8483 8801 9114 9419 9690
29 261 507 758 1015 1277 1545 1818 2094 2375 2662 2951 3247 3546 3845 4148 4453 4761 5070 5380 5687 5998 6307 6621 6930 7244 7564 7877 8187 8500 8805 9105 9369
28 248 482 722 967 1217 1472 1732 1998 2270 2544 2823 3108 3399 3689 3985 4280 4578 4879 5178 5481 5784 6086 6387 6689 6989 7287 7584 7878 8173 8468 8760 9017
27 234 455 682 912 1149 1392 1639 1891 2148 2409 2679 2949 3230 3509 3796 4082 4372 4661 4956 5252 5547 5841 6135 6429 6724 7014 7305 7589 7868 8147 8419 8664
27 228 444 666 891 1122 1360 1601 1847 2100 2358 2620 2887 3162 3438 3717 4006 4283 4572 4864 5155 5448 5739 6031 6326 6618 6908 7195 7476 7757 8029 8295 8538
35 266 516 772 1034 1305 1583 1869 2163 2464 2773 3089 3411 3740 4073 4412 4755 5102 5452 5803 6156 6510 6863 7215 7565 7912 8254 8592 8922 9244 9557 9857 10120
35 266 517 773 1036 1307 1585 1872 2166 2467 2776 3092 3414 3742 4076 4415 4758 5105 5454 5806 6159 6512 6866 7217 7567 7914 8256 8594 8924 9246 9558 9859 10122
35 268 519 777 1041 1312 1591 1878 2172 2474 2783 3099 3421 3750 4084 4422 4765 5112 5461 5813 6165 6519 6872 7223 7573 7919 8261 8599 8929 9250 9563 9863 10125
35 271 524 783 1049 1321 1602 1889 2184 2486 2796 3112 3434 3762 4096 4435 4778 5124 5473 5824 6176 6530 6882 7233 7582 7929 8270 8607 8937 9258 9570 9869 10132
35 274 530 792 1060 1334 1616 1905 2200 2503 2813 3129 3452 3780 4114 4452 4795 5141 5490 5840 6192 6545 6897 7248 7596 7942 8283 8620 8949 9269 9581 9880 10142
35 279 539 804 1074 1351 1634 1924 2221 2525 2836 3152 3475 3804 4137 4476 4818 5164 5512 5862 6214 6566 6917 7267 7615 7960 8301 8636 8965 9285 9595 9894 10155
35 284 549 818 1092 1371 1657 1949 2248 2553 2864 3181 3505 3833 4167 4505 4847 5192 5540 5890 6241 6592 6943 7293 7640 7984 8324 8659 8986 9305 9615 9913 10173
35 290 559 833 1111 1395 1684 1979 2279 2586 2898 3217 3540 3870 4203 4541 4883 5228 5575 5924 6275 6625 6975 7324 7670 8014 8352 8687 9013 9332 9640 9937 10197
35 294 568 847 1129 1417 1710 2008 2312 2622 2937 3257 3583 3913 4247 4585 4926 5271 5618 5966 6316 6666 7015 7363 7708 8050 8388 8721 9047 9364 9672 9968 10227
35 298 576 858 1143 1434 1731 2033 2339 2652 2969 3293 3621 3954 4290 4630 4974 5320 5668 6016 6365 6714 7063 7409 7754 8095 8432 8763 9088 9404 9711 10005 10263
34 300 581 865 1154 1447 1746 2050 2359 2674 2994 3319 3649 3984 4323 4666 5011 5360 5709 6061 6412 6763 7114 7461 7806 8147 8483 8814 9137 9452 9757 10050 10307
34 301 584 870 1160 1455 1755 2059 2371 2687 3008 3335 3667 4002 4342 4687 5034 5384 5736 6089 6443 6796 7149 7500 7847 8190 8529 8863 9188 9504 9810 10103 10358
33 302 583 869 1161 1456 1756 2062 2373 2689 3010 3336 3669 4005 4347 4690 5038 5390 5742 6097 6452 6807 7162 7515 7866 8212 8554 8890 9217 9538 9847 10144 10403
33 300 580 865 1155 1450 1749 2054 2365 2680 2999 3325 3656 3991 4329 4674 5021 5371 5722 6078 6434 6790 7146 7500 7852 8200 8545 8885 9218 9539 9852 10154 10417
32 297 575 858 1143 1437 1734 2036 2345 2657 2974 3297 3625 3956 4293 4633 4977 5326 5676 6029 6381 6737 7092 7446 7799 8149 8496 8838 9172 9500 9817 10118 10384
32 292 565 844 1127 1417 1711 2009 2312 2621 2934 3252 3573 3901 4234 4569 4910 5252 5599 5946 6298 6651 6999 7352 7704 8054 8401 8743 9079 9407 9727 10035 10305
31 285 553 828 1105 1388 1677 1971 2268 2570 2877 3190 3506 3827 4151 4481 4814 5151 5490 5833 6179 6527 6874 7221 7569 7909 8251 8592 8927 9257 9578 9888 10161
30 277 538 804 1074 1352 1635 1922 2213 2508 2808 3111 3418 3732 4050 4368 4696 5021 5354 5685 6022 6361 6703 7044 7384 7723 8063 8400 8731 9044 9362 9672 9945
30 268 519 776 1040 1308 1581 1862 2144 2431 2721 3017 3318 3622 3930 4241 4555 4870 5191 5512 5837 6164 6493 6824 7155 7488 7817 8146 8471 8793 9107 9413 9664
29 257 498 747 998 1258 1521 1788 2062 2340 2621 2907 3200 3495 3791 4093 4398 4701 5011 5321 5627 5945 6257 6575 6893 7212 7530 7848 8162 8475 8782 9084 9350
28 245 474 711 951 1199 1450 1706 1968 2235 2507 2781 3063 3347 3636 3930 4220 4514 4813 5110 5413 5713 6017 6319 6616 6921 7219 7523 7823 8125 8424 8716 8977
27 232 449 672 900 1134 1373 1616 1863 2118 2373 2639 2906 3180 3459 3739 4016 4303 4591 4885 5174 5462 5754 6049 6342 6634 6922 7212 7498 7779 8058 8334 8583
27 227 438 657 880 1107 1342 1578 1820 2070 2324 2580 2844 3114 3385 3656 3940 4218 4501 4789 5075 5363 5652 5941 6232 6522 6810 7096 7376 7656 7932 8200 8447
""",33).reshape((17, 23, 33)).astype(np.float32)
        tax = unpack("""
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 14 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 21 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 23 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 7 0 0 0 39 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 18 0 0 0 52 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 28 0 0 0 57 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 41 0 0 0 77 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 13 0 0 0 56 0 0 0 94 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 26 0 0 0 65 0 0 0 104 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 40 0 0 0 84 0 0 0 129 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 57 0 0 0 101 0 0 0 147 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 19 0 0 0 71 0 0 0 114 0 0 0 161 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 35 0 0 0 88 0 0 0 136 0 0 0 188 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 53 0 0 0 105 0 0 0 160 0 0 0 213 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 72 0 0 0 123 0 0 0 170 0 0 0 230 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 26 0 0 0 90 0 0 0 143 0 0 0 198 0 0 0 254 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 45 0 0 0 106 0 0 0 164 0 0 0 223 0 0 0 284 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 64 0 0 0 127 0 0 0 180 0 0 0 242 0 0 0 301 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 83 0 0 0 145 0 0 0 206 0 0 0 267 0 0 0 337 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 33 0 0 0 103 0 0 0 169 0 0 0 232 0 0 0 294 0 0 0 359 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 54 0 0 0 124 0 0 0 188 0 0 0 245 0 0 0 311 0 0 0 382 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 75 0 0 0 145 0 0 0 211 0 0 0 276 0 0 0 340 0 0 0 416 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 96 0 0 0 162 0 0 0 235 0 0 0 298 0 0 0 377 0 0 0 451 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 39 0 0 0 115 0 0 0 189 0 0 0 256 0 0 0 323 0 0 0 396 0 0 0 476 89 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 60 0 0 0 137 0 0 0 212 0 0 0 276 0 0 0 350 0 0 0 430 0 0 0 501 121 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 82 0 0 0 162 0 0 0 235 0 0 0 306 0 0 0 375 0 0 0 461 0 0 0 538 155 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 106 0 0 0 180 0 0 0 257 0 0 0 320 0 0 0 402 0 0 0 481 0 0 0 563 188 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 45 0 0 0 128 0 0 0 209 0 0 0 285 0 0 0 355 0 0 0 433 0 0 0 517 104 0 0 603 218 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 66 0 0 0 152 0 0 0 232 0 0 0 300 0 0 0 376 0 0 0 459 0 0 0 549 139 0 0 641 254 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 92 0 0 0 179 0 0 0 256 0 0 0 328 0 0 0 406 0 0 0 477 0 0 0 571 177 0 0 653 280 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 122 0 0 0 201 0 0 0 280 0 0 0 348 0 0 0 432 0 0 0 505 0 0 0 606 206 0 0 696 321 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 50 0 0 0 146 0 0 0 219 0 0 0 293 0 0 0 376 0 0 0 457 0 0 0 535 120 0 0 641 239 0 0 736 356 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 78 0 0 0 162 0 0 0 243 0 0 0 323 0 0 0 394 0 0 0 487 0 0 0 573 155 0 0 668 275 0 0 761 387 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 100 0 0 0 193 0 0 0 268 0 0 0 354 0 0 0 430 0 0 0 515 0 0 0 606 185 0 0 685 318 0 0 787 422 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 124 0 0 0 213 0 0 0 293 0 0 0 368 0 0 0 451 0 0 0 540 0 0 0 638 226 0 0 721 348 0 0 823 459 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 55 0 0 0 148 0 0 0 234 0 0 0 322 0 0 0 400 0 0 0 485 0 0 0 558 134 0 0 659 264 0 0 746 381 0 0 856 498 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 80 0 0 0 177 0 0 0 258 0 0 0 335 0 0 0 419 0 0 0 508 0 0 0 587 167 0 0 694 306 0 0 784 415 0 0 900 541 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 106 0 0 0 196 0 0 0 283 0 0 0 366 0 0 0 454 0 0 0 531 0 0 0 613 213 0 0 727 335 0 0 823 453 0 0 940 563 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 130 0 0 0 217 0 0 0 310 0 0 0 378 0 0 0 471 0 0 0 549 0 0 0 652 244 0 0 746 366 0 0 846 492 0 0 946 604 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 58 0 0 0 156 0 0 0 241 0 0 0 323 0 0 0 413 0 0 0 490 0 0 0 594 146 0 0 685 285 0 0 783 399 0 0 888 532 0 0 992 656 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 82 0 0 0 175 0 0 0 265 0 0 0 353 0 0 0 429 0 0 0 530 0 0 0 618 184 0 0 713 313 0 0 816 435 0 0 924 550 0 0 1033 683 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 109 0 0 0 195 0 0 0 292 0 0 0 385 0 0 0 464 0 0 0 548 0 0 0 637 223 0 0 735 361 0 0 842 473 0 0 954 594 0 0 1067 730 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 133 0 0 0 217 0 0 0 320 0 0 0 397 0 0 0 480 0 0 0 568 0 0 0 662 260 0 0 764 394 0 0 876 514 0 0 993 642 0 0 1110 756 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 61 0 0 0 164 0 0 0 240 0 0 0 332 0 0 0 433 0 0 0 520 0 0 0 591 158 0 0 689 300 0 0 796 430 0 0 912 555 0 0 1002 666 0 0 1124 785 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 89 0 0 0 184 0 0 0 265 0 0 0 363 0 0 0 448 0 0 0 537 0 0 0 632 192 0 0 706 329 0 0 815 467 0 0 935 572 0 0 1032 715 0 0 1158 837 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 109 0 0 0 205 0 0 0 293 0 0 0 374 0 0 0 461 0 0 0 554 0 0 0 654 232 0 0 735 360 0 0 849 507 0 0 975 617 0 0 1070 736 0 0 1201 865 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 135 0 0 0 228 0 0 0 322 0 0 0 407 0 0 0 499 0 0 0 574 0 0 0 677 268 0 0 759 393 0 0 877 523 0 0 975 665 0 0 1110 792 0 0 1245 895 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 62 0 0 0 166 0 0 0 252 0 0 0 332 0 0 0 420 0 0 0 515 0 0 0 615 166 0 0 693 314 0 0 806 428 0 0 899 565 0 0 999 684 0 0 1138 813 0 0 1243 951 368 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 85 0 0 0 186 0 0 0 279 0 0 0 364 0 0 0 457 0 0 0 530 0 0 0 635 205 0 0 718 343 0 0 836 466 0 0 931 611 0 0 1036 737 0 0 1181 838 0 0 1287 982 414 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 118 0 0 0 209 0 0 0 286 0 0 0 373 0 0 0 469 0 0 0 572 0 0 0 656 235 0 0 740 375 0 0 862 507 0 0 964 626 0 0 1069 756 0 0 1219 899 0 0 1332 1015 468 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 133 0 0 0 233 0 0 0 315 0 0 0 408 0 0 0 484 0 0 0 589 0 0 0 670 273 0 0 759 409 0 0 883 549 0 0 984 674 0 0 1096 810 0 0 1210 922 0 0 1363 1034 518 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 63 0 0 0 166 0 0 0 259 0 0 0 347 0 0 0 420 0 0 0 524 0 0 0 605 173 0 0 692 319 0 0 781 446 0 0 911 594 0 0 1018 694 0 0 1132 835 0 0 1252 947 390 0 1410 1108 552 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 90 0 0 0 187 0 0 0 265 0 0 0 356 0 0 0 457 0 0 0 538 0 0 0 622 205 0 0 712 350 0 0 839 485 0 0 938 610 0 0 1050 745 0 0 1167 858 0 0 1292 1017 442 0 1413 1140 618 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 113 0 0 0 210 0 0 0 294 0 0 0 391 0 0 0 469 0 0 0 551 0 0 0 666 250 0 0 758 383 0 0 855 528 0 0 958 658 0 0 1071 764 0 0 1194 914 0 0 1320 1036 482 0 1445 1164 662 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 128 0 0 0 234 0 0 0 324 0 0 0 400 0 0 0 480 0 0 0 594 0 0 0 685 293 0 0 779 418 0 0 880 539 0 0 987 674 0 0 1104 820 0 0 1230 938 0 0 1361 1065 531 0 1490 1196 707 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 62 0 0 0 162 0 0 0 240 0 0 0 332 0 0 0 437 0 0 0 521 0 0 0 609 177 0 0 703 320 0 0 800 456 0 0 904 584 0 0 1015 725 0 0 1135 840 0 0 1266 961 408 0 1400 1093 593 0 1533 1229 757 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 83 0 0 0 183 0 0 0 267 0 0 0 366 0 0 0 446 0 0 0 533 0 0 0 622 213 0 0 717 350 0 0 816 497 0 0 922 632 0 0 1033 741 0 0 1158 857 0 0 1274 1024 450 0 1411 1158 633 0 1533 1251 811 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 105 0 0 0 207 0 0 0 297 0 0 0 374 0 0 0 458 0 0 0 545 0 0 0 639 247 0 0 735 384 0 0 839 541 0 0 946 645 0 0 1064 796 0 0 1174 920 0 0 1295 1049 509 0 1424 1191 677 0 1564 1333 869 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 136 0 0 0 211 0 0 0 304 0 0 0 383 0 0 0 498 0 0 0 589 0 0 0 668 289 0 0 754 420 0 0 859 551 0 0 972 696 0 0 1091 815 0 0 1205 940 0 0 1318 1076 564 0 1463 1219 724 0 1607 1369 887 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 61 0 0 0 155 0 0 0 237 0 0 0 336 0 0 0 419 0 0 0 508 0 0 0 601 180 0 0 700 315 0 0 769 459 0 0 875 598 0 0 989 711 0 0 1093 831 0 0 1209 957 423 0 1343 1094 600 0 1491 1240 774 0 1639 1392 948 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 84 0 0 0 177 0 0 0 265 0 0 0 342 0 0 0 428 0 0 0 518 0 0 0 615 220 0 0 715 347 0 0 804 501 0 0 897 609 0 0 1013 765 0 0 1120 891 0 0 1240 1024 469 0 1378 1120 640 0 1531 1270 829 0 1681 1426 1013 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 109 0 0 0 202 0 0 0 269 0 0 0 376 0 0 0 468 0 0 0 544 0 0 0 627 256 0 0 732 379 0 0 823 509 0 0 920 658 0 0 1039 782 0 0 1148 907 0 0 1259 1047 510 0 1414 1193 684 0 1568 1301 886 0 1685 1460 1034 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 126 0 0 0 205 0 0 0 302 0 0 0 385 0 0 0 476 0 0 0 572 0 0 0 640 279 0 0 745 417 0 0 837 556 0 0 935 672 0 0 1055 796 0 0 1167 925 0 0 1283 1064 565 0 1439 1214 731 0 1577 1347 903 0 1703 1483 1102 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 58 0 0 0 145 0 0 0 230 0 0 0 306 0 0 0 392 0 0 0 485 0 0 0 584 181 0 0 669 333 0 0 761 457 0 0 875 604 0 0 956 725 0 0 1080 854 0 0 1174 990 435 0 1315 1086 600 0 1452 1241 782 0 1595 1405 966 0 1745 1517 1122 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 84 0 0 0 167 0 0 0 260 0 0 0 340 0 0 0 431 0 0 0 508 0 0 0 595 210 0 0 682 366 0 0 776 500 0 0 893 614 0 0 976 739 0 0 1104 870 0 0 1200 1008 484 0 1345 1133 674 0 1485 1266 838 0 1621 1435 1033 0 1786 1550 1196 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 97 0 0 0 190 0 0 0 264 0 0 0 346 0 0 0 438 0 0 0 537 0 0 0 606 244 0 0 715 401 0 0 790 507 0 0 908 666 0 0 992 795 0 0 1122 884 0 0 1219 1026 529 0 1368 1176 721 0 1488 1286 897 0 1649 1457 1050 0 1794 1574 1217 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 113 0 0 0 194 0 0 0 294 0 0 0 362 0 0 0 447 0 0 0 547 0 0 0 632 290 0 0 729 407 0 0 807 553 0 0 926 678 0 0 1014 808 0 0 1148 948 0 0 1246 1045 589 0 1376 1199 731 0 1523 1340 912 0 1689 1489 1123 0 1812 1609 1294 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 55 0 0 0 132 0 0 0 220 0 0 0 300 0 0 0 388 0 0 0 465 0 0 0 558 179 0 0 645 319 0 0 741 447 0 0 839 563 0 0 946 687 0 0 1033 823 0 0 1148 962 442 0 1273 1086 626 0 1403 1224 782 0 1547 1368 976 0 1699 1516 1138 0 1852 1640 1318 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 72 0 0 0 154 0 0 0 223 0 0 0 313 0 0 0 395 0 0 0 495 0 0 0 565 211 0 0 654 351 0 0 754 490 0 0 853 612 0 0 959 742 0 0 1048 882 0 0 1163 978 495 0 1287 1129 667 0 1426 1239 837 0 1570 1416 987 0 1725 1539 1214 0 1871 1694 1335 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 98 0 0 0 178 0 0 0 253 0 0 0 338 0 0 0 412 0 0 0 504 0 0 0 591 248 0 0 688 388 0 0 767 498 0 0 868 621 0 0 979 755 0 0 1069 895 0 0 1188 1018 545 0 1314 1151 713 0 1431 1263 897 0 1606 1443 1058 0 1737 1569 1235 0 1911 1727 1420 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 117 0 0 0 180 0 0 0 257 0 0 0 343 0 0 0 442 0 0 0 513 0 0 0 601 273 0 0 699 428 0 0 780 545 0 0 883 675 0 0 997 812 0 0 1090 909 0 0 1211 1063 577 0 1340 1171 764 0 1459 1315 910 0 1609 1468 1132 0 1765 1597 1254 0 1924 1758 1441 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 50 0 0 0 137 0 0 0 206 0 0 0 288 0 0 0 359 0 0 0 448 0 0 0 519 175 0 0 608 301 0 0 711 433 0 0 793 553 0 0 897 683 0 0 1009 826 0 0 1104 946 445 0 1225 1076 613 0 1337 1184 819 0 1479 1329 975 0 1634 1490 1146 0 1789 1620 1334 0 1925 1783 1463 961
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 70 0 0 0 138 0 0 0 209 0 0 0 292 0 0 0 386 0 0 0 455 0 0 0 541 211 0 0 641 333 0 0 721 477 0 0 805 603 0 0 911 740 0 0 1003 836 0 0 1125 988 484 0 1225 1094 653 0 1361 1233 829 0 1505 1385 985 0 1642 1515 1163 0 1806 1648 1352 0 1962 1814 1551 1023
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 83 0 0 0 162 0 0 0 238 0 0 0 305 0 0 0 391 0 0 0 461 0 0 0 548 229 0 0 651 369 0 0 733 482 0 0 818 610 0 0 927 750 0 0 1020 870 0 0 1143 1001 529 0 1246 1110 698 0 1381 1251 888 0 1534 1408 1056 0 1667 1541 1241 0 1831 1677 1402 0 1991 1846 1573 1079
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 100 0 0 0 164 0 0 0 241 0 0 0 331 0 0 0 397 0 0 0 480 0 0 0 557 278 0 0 661 409 0 0 743 531 0 0 829 665 0 0 939 761 0 0 1034 911 0 0 1160 1016 591 0 1264 1151 749 0 1402 1300 899 0 1529 1426 1070 0 1687 1560 1257 0 1832 1698 1457 0 1990 1869 1593 1117
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 46 0 0 0 120 0 0 0 190 0 0 0 252 0 0 0 335 0 0 0 413 0 0 0 486 169 0 0 588 308 0 0 669 413 0 0 753 535 0 0 861 672 0 0 953 820 0 0 1049 922 444 0 1178 1054 629 0 1285 1167 803 0 1397 1319 964 0 1556 1448 1143 0 1718 1585 1339 0 1859 1725 1475 977 2025 1899 1648 1158
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 56 0 0 0 120 0 0 0 191 0 0 0 275 0 0 0 338 0 0 0 417 0 0 0 491 191 0 0 596 343 0 0 678 456 0 0 764 585 0 0 873 698 0 0 967 829 0 0 1065 933 485 0 1168 1067 671 0 1305 1215 809 0 1420 1338 1033 0 1577 1470 1157 0 1720 1609 1354 0 1886 1753 1493 1020 2033 1929 1708 1211
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 82 0 0 0 144 0 0 0 221 0 0 0 279 0 0 0 353 0 0 0 423 0 0 0 523 228 0 0 603 345 0 0 686 461 0 0 773 592 0 0 883 738 0 0 978 840 0 0 1078 969 535 0 1182 1111 720 0 1322 1229 871 0 1439 1353 1045 0 1568 1486 1237 0 1738 1628 1372 0 1886 1772 1582 1072 2056 1951 1726 1260
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 82 0 0 0 151 0 0 0 222 0 0 0 290 0 0 0 356 0 0 0 453 0 0 0 530 253 0 0 611 384 0 0 696 509 0 0 784 647 0 0 896 746 0 0 994 872 0 0 1095 1013 567 0 1201 1128 725 0 1313 1248 936 0 1463 1374 1084 0 1593 1510 1250 0 1736 1654 1420 0 1918 1802 1604 1141 2061 1983 1751 1314
0 0 0 0 0 0 0 0 0 0 0 0 40 0 0 0 101 0 0 0 170 0 0 0 232 0 0 0 293 0 0 0 384 0 0 0 457 162 0 0 535 282 0 0 618 427 0 0 704 529 0 0 805 652 0 0 901 773 0 0 1006 913 440 0 1110 1025 603 0 1218 1141 778 0 1331 1263 944 0 1452 1392 1130 0 1617 1531 1293 0 1762 1678 1476 986 1911 1828 1623 1184 2091 2011 1773 1375
0 0 0 0 0 0 0 0 0 0 0 0 52 0 0 0 123 0 0 0 178 0 0 0 234 0 0 0 319 0 0 0 388 0 0 0 462 187 0 0 541 316 0 0 629 431 0 0 720 563 0 0 814 660 0 0 912 814 0 0 1017 923 485 0 1121 1035 645 0 1231 1153 838 0 1346 1276 1014 0 1468 1406 1142 0 1603 1546 1346 0 1782 1695 1490 1033 1931 1846 1673 1232 2079 2031 1823 1441
0 0 0 0 0 0 0 0 0 0 0 0 64 0 0 0 123 0 0 0 178 0 0 0 257 0 0 0 321 0 0 0 390 0 0 0 466 225 0 0 548 352 0 0 635 476 0 0 726 568 0 0 822 716 0 0 921 822 0 0 1024 932 507 0 1132 1047 690 0 1247 1167 843 0 1364 1292 1022 0 1489 1455 1220 0 1626 1600 1360 0 1773 1718 1540 1084 1958 1872 1692 1284 2108 2059 1887 1449
0 0 0 0 0 0 0 0 0 0 0 0 81 0 0 0 128 0 0 0 200 0 0 0 259 0 0 0 323 0 0 0 405 0 0 0 482 251 0 0 553 354 0 0 641 480 0 0 733 621 0 0 831 722 0 0 931 830 0 0 1036 941 568 0 1145 1083 741 0 1259 1206 906 0 1380 1335 1096 0 1510 1472 1231 0 1649 1620 1405 0 1799 1775 1556 1119 1951 1896 1753 1343 2132 2051 1909 1520
0 0 0 0 0 0 0 0 34 0 0 0 82 0 0 0 148 0 0 0 201 0 0 0 270 0 0 0 337 0 0 0 409 152 0 0 487 284 0 0 570 397 0 0 648 500 0 0 742 627 0 0 840 730 0 0 942 860 432 0 1047 975 609 0 1150 1094 747 0 1266 1218 915 0 1388 1348 1106 0 1519 1487 1274 0 1668 1636 1462 989 1820 1792 1615 1203 1973 1915 1771 1353 2125 2071 1928 1599
0 0 0 0 0 0 0 0 49 0 0 0 102 0 0 0 149 0 0 0 210 0 0 0 272 0 0 0 340 0 0 0 413 180 0 0 492 285 0 0 576 400 0 0 654 535 0 0 749 633 0 0 848 758 0 0 951 870 481 0 1051 986 655 0 1164 1107 805 0 1283 1233 986 0 1402 1366 1118 0 1536 1507 1327 0 1683 1659 1476 1039 1839 1818 1632 1216 1996 1942 1791 1420 2155 2100 1950 1610
0 0 0 0 0 0 0 0 48 0 0 0 102 0 0 0 155 0 0 0 211 0 0 0 273 0 0 0 342 0 0 0 416 198 0 0 496 321 0 0 581 446 0 0 662 539 0 0 756 657 0 0 856 764 0 0 950 912 506 0 1061 1030 655 0 1176 1117 868 0 1291 1245 993 0 1419 1380 1196 0 1550 1523 1340 0 1697 1678 1491 1096 1853 1803 1649 1262 1987 1964 1810 1489 2142 2124 1971 1690
0 0 0 0 0 0 0 0 62 0 0 0 106 0 0 0 162 0 0 0 220 0 0 0 284 0 0 0 355 0 0 0 419 222 0 0 499 362 0 0 587 449 0 0 666 559 0 0 765 695 0 0 863 805 0 0 957 919 536 0 1069 1039 706 0 1180 1164 873 0 1302 1255 1067 0 1424 1391 1206 0 1562 1535 1351 0 1706 1691 1538 1131 1848 1817 1698 1316 2006 1980 1860 1496 2161 2140 2021 1700
0 0 0 0 28 0 0 0 65 0 0 0 124 0 0 0 176 0 0 0 235 0 0 0 285 0 0 0 357 140 0 0 434 250 0 0 502 363 0 0 590 497 0 0 671 595 0 0 772 699 0 0 869 809 419 0 966 925 571 0 1083 1046 761 0 1189 1172 940 0 1314 1305 1073 0 1440 1406 1244 0 1574 1552 1393 986 1726 1711 1549 1172 1860 1838 1712 1377 2022 2003 1875 1571 2182 2165 2039 1757
0 0 0 0 33 0 0 0 80 0 0 0 125 0 0 0 177 0 0 0 236 0 0 0 297 0 0 0 359 171 0 0 437 286 0 0 506 379 0 0 598 501 0 0 681 600 0 0 778 725 0 0 872 839 451 0 974 934 614 0 1092 1057 765 0 1208 1185 948 0 1320 1319 1112 0 1448 1419 1298 0 1592 1568 1450 1039 1738 1728 1610 1221 1877 1873 1776 1385 2041 2023 1942 1581 2202 2187 2061 1798
0 0 0 0 44 0 0 0 84 0 0 0 129 0 0 0 183 0 0 0 236 0 0 0 302 0 0 0 372 191 0 0 439 286 0 0 508 409 0 0 601 519 0 0 684 621 0 0 783 729 0 0 877 844 499 0 981 964 662 0 1100 1063 826 0 1216 1192 980 0 1329 1328 1161 0 1458 1461 1307 0 1598 1579 1460 1065 1750 1741 1622 1273 1887 1887 1788 1453 2050 2038 1954 1659 2210 2203 2120 1818
0 0 0 0 47 0 0 0 84 0 0 0 130 0 0 0 184 0 0 0 246 0 0 0 304 0 0 0 374 217 0 0 441 325 0 0 526 426 0 0 605 522 0 0 689 625 0 0 794 734 0 0 892 849 531 0 997 971 715 0 1108 1097 830 0 1226 1202 1027 0 1353 1339 1169 0 1471 1474 1317 0 1614 1594 1472 1136 1740 1758 1636 1335 1902 1905 1804 1526 2065 2057 1972 1668 2206 2224 2139 1897
23 0 0 0 60 0 0 0 87 0 0 0 135 0 0 0 191 0 0 0 246 0 0 0 309 127 0 0 375 248 0 0 443 325 0 0 528 460 0 0 608 558 0 0 708 663 0 0 799 774 405 0 898 877 570 0 1004 977 716 0 1117 1105 897 0 1234 1227 1033 0 1362 1349 1207 0 1482 1485 1358 977 1626 1620 1517 1178 1755 1771 1684 1338 1918 1920 1817 1532 2082 2074 1986 1751 2219 2232 2155 1907
28 0 0 0 59 0 0 0 100 0 0 0 134 0 0 0 191 0 0 0 246 0 0 0 309 142 0 0 376 247 0 0 455 369 0 0 530 461 0 0 610 560 0 0 711 665 0 0 803 778 437 0 902 896 614 0 1009 992 775 0 1124 1111 901 0 1242 1246 1066 0 1371 1358 1257 0 1484 1495 1412 1032 1628 1630 1527 1228 1762 1783 1694 1403 1925 1931 1864 1609 2065 2086 1997 1759 2228 2233 2166 1920
27 0 0 0 62 0 0 0 100 0 0 0 140 0 0 0 191 0 0 0 248 0 0 0 310 159 0 0 384 285 0 0 456 370 0 0 532 478 0 0 614 580 0 0 717 689 0 0 813 782 490 0 917 901 613 0 1015 1013 778 0 1131 1117 973 0 1249 1254 1115 0 1380 1374 1264 0 1494 1506 1420 1059 1640 1642 1584 1231 1775 1795 1706 1407 1938 1945 1877 1616 2076 2090 2047 1812 2239 2238 2180 2006
29 0 0 0 61 0 0 0 99 0 0 0 140 0 0 0 198 0 0 0 248 0 0 0 314 181 0 0 385 284 0 0 457 384 0 0 533 479 0 0 632 582 0 0 724 691 0 0 816 807 523 0 921 905 665 0 1020 1031 842 0 1136 1137 977 0 1255 1260 1121 0 1365 1382 1271 0 1502 1514 1428 1092 1649 1662 1592 1285 1785 1805 1762 1477 1915 1955 1886 1667 2080 2101 2056 1852 2244 2249 2190 2014
31 0 0 0 64 0 0 0 103 0 0 0 145 0 0 0 198 0 0 0 257 113 0 0 321 210 0 0 386 326 0 0 459 416 0 0 550 514 0 0 635 619 0 0 726 693 386 0 826 810 521 0 925 918 722 0 1025 1036 846 0 1142 1157 1010 0 1262 1272 1157 0 1373 1401 1311 962 1510 1533 1471 1143 1658 1671 1601 1348 1788 1818 1771 1530 1924 1964 1894 1702 2089 2110 2065 1864 2253 2259 2199 2022
""", 96).reshape(96,J,D_bins).astype(np.int64)
        knots = ([0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 127], [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 171], [0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 168, 180, 192, 204, 216, 228, 240, 252, 264, 276, 288, 300, 312, 324, 336, 348, 360, 372, 383])
        for axis, size in enumerate((F,L_ACT,N)):
            pt = np.asarray(knots[axis])
            x = ix(size)
            j = np.clip(np.searchsorted(pt,x),1,len(pt)-1)
            t = ((x-pt[j-1])/(pt[j]-pt[j-1])).astype(np.float32)
            shp = [1,1,1]
            shp[axis]=size
            t=t.reshape(shp)
            a = a.take(j-1,axis=axis)*(1-t)+a.take(j,axis=axis)*t
        return a,np.repeat(tax,N//96,axis=0)

    def propose_v():
        t_p = time.monotonic()
        full_bases = angular_bases(L,L_ACT,modes=L)
        mid_bases = angular_bases(L,L_ACT,modes=L//2)
        area_scale = (LAM * P1 / (DEN * S)) / (2.0 * N * N * M * K)
        v, w_bud = starting_tables()
        v_tmp = np.minimum(D, np.maximum(1, np.ceil(v))).astype(np.int32)
        w_max = w_bud[:, J - 1, :].max(axis=1)
        verify_credits(v_tmp, propose=True)
        del v_tmp
        ghost = np.zeros((F, L_ACT, N), dtype=np.float32)
        for db in range(D_bins):
            wd, ps = factor_weights(w_bud, db)
            if not wd.any():
                continue
            hist = make_histogram(chord_group, wd=wd, exact=False)
            gh_d = angular_sum(chord_kernel(ps), hist, N, chord_group[2], full_bases) * area_scale
            mask = (db >= db_lo) & (db <= db_hi)
            np.maximum(ghost, np.where(mask, gh_d, np.float32(0.0)), out=ghost)

        w_fl = (w_max * 105) // 100 + 4
        for it, bases in enumerate((mid_bases,full_bases,full_bases,)):
            state_weights = np.clip(np.ceil(v),1,D).astype(np.int32)
            hist = make_histogram(reg_group, v=state_weights, exact=False, rounded_fine=True)
            y = angular_sum(K_all,hist,N,reg_group[2],bases)*area_scale
            del hist
            y += ghost
            for ai in range(F):
                fl_sl = ceildiv(w_fl[None, :] * E, c_half_E[ai].astype(np.int64)).astype(np.float32)
                np.maximum(y[ai], fl_sl + reserve[ai//band_width].T, out=y[ai])
            rho = float(y[reach].max()) / D
            ratio = float((y[reach] / np.maximum(v[reach], np.float32(1e-6))).max())
            log(f"approx(full) it={it}: rho={rho:.6f}, max(y/v)={ratio:.6f}")
            v = (y / np.float32(rho)).astype(np.float32)
            del y

        v_cand = np.minimum(D, np.maximum(1, np.ceil(v))).astype(np.int32)
        for ai in range(F):
            fl_sl = ceildiv(w_fl[None, :] * E, c_half_E[ai].astype(np.int64))
            v_cand[ai] = np.minimum(D, np.maximum(v_cand[ai], fl_sl + reserve[ai//band_width].T)).astype(np.int32)
        log(f"Proposal v ready in {time.monotonic() - t_p:.2f}s (range {v_cand.min()}..{v_cand.max()})")
        return v_cand

    v_cand = propose_v()
    gc.collect()
    verify_credits(v_cand, propose=False)
    w_bud, w_max, terminal_slack, terminal_den = compute_exact_tax_dp(v_cand, n_b_tax=96)
    assert np.all(v_cand > 0) and int(v_cand.max()) <= D and int(w_max.max()) <= D
    for ai in range(F):
        assert np.all((w_max[None, :] * E <= c_half_E[ai].astype(np.int64) * (v_cand[ai].astype(np.int64)-reserve[ai//band_width].T))[reach[ai]]), (
            "Floor bound violated!"
        )
    log("Floor checked at the smallest sub-bin weight")

    w_d_arr = np.zeros((D_bins, N), dtype=np.int64)
    psi_d_arr = np.zeros((D_bins, J), dtype=np.int64)
    for db in range(D_bins):
        w_d_arr[db], psi_d_arr[db] = factor_weights(w_bud, db)
    log("Factored exact integer chord tables w_d * psi_d >= K * w_bud CERTIFIED!")

    # Recompute all sums with a directed allowance, independently
    # of the approximate iteration. See Summing the two signs with a directed allowance.
    proof_bases = angular_bases(L,L_ACT)
    assert np.finfo(np.float64).eps == 2.**-52

    def upper_angular_sum(kernel, hist, group, label):
        t0 = time.monotonic()
        blocks = group[2]
        assert len(blocks) <= 128 and block_size == 128 and L == 256
        largest = int(kernel.max(initial=0))
        assert largest <= max(K,K_REG_MAX)
        masses = np.array([hist[i:j].sum(dtype=np.int64) for i,j,*_ in group[1]],dtype=np.int64)
        assert hist.dtype == np.uint32 and hist.size<2**31
        assert masses.shape == (N,) and int(masses.max()) <= histogram_bound
        assert largest * histogram_bound < 2**60
        y = angular_sum(kernel,hist,N,blocks,proof_bases)
        assert y.dtype == np.float64 and np.all(np.isfinite(y)) and np.max(np.abs(y)) < 2.**61
        pad = ceildiv(largest*masses,2**28)+1
        # The exact integer sum is in [upper - 2*pad, upper].
        upper = np.floor(y).astype(np.int64) + pad[None, None, :]
        assert np.all(upper>=0)
        log(label, "max pad", int(pad.max()), "elapsed", round(time.monotonic()-t0,2))
        return upper,pad

    regular_hist = make_histogram(reg_group, v=v_cand, exact=True)
    y_reg,reg_pad = upper_angular_sum(K_all, regular_hist, reg_group, "regular")
    del regular_hist
    ch_pads = np.zeros((D_bins,N),dtype=np.int64)

    spot_bis = (0, N // 3, 2 * N // 3, N - 1)
    spot_aals = ((0, 0), (F // 2, L_ACT // 3), (F - 1, 2 * L_ACT // 3), (F - 1, L_ACT - 1))
    spot_reg = {(ai, al, bi): int(y_reg[ai, al, bi]) for ai, al in spot_aals for bi in spot_bis}
    spot_ch = {}
    Y_ch_max = np.zeros((F, L_ACT, N), dtype=np.int64)
    for db, (wd, ps) in enumerate(zip(w_d_arr, psi_d_arr)):
        if np.any(wd):
            hist = make_histogram(chord_group, wd=wd, exact=True)
            y_ch,ch_pads[db] = upper_angular_sum(chord_kernel(ps),hist,chord_group,f"chord {db}")
            del hist
            for ai in range(F):
                mask = (db >= db_lo[ai]) & (db <= db_hi[ai])
                np.maximum(Y_ch_max[ai], np.where(mask, y_ch[ai], 0), out=Y_ch_max[ai])
            for ai, al in spot_aals:
                for bi in spot_bis:
                    spot_ch[(db, ai, al, bi)] = int(y_ch[ai, al, bi])
            del y_ch
        else:
            for ai, al in spot_aals:
                for bi in spot_bis:
                    spot_ch[(db, ai, al, bi)] = 0

    worst_ratio = 0.0
    worst_state = None
    failing_states = 0
    minimum_slack = D * Z0
    for ai in range(F):
        rch = reach[ai]
        if np.any(rch):
            y_tot_sl = y_reg[ai] + Y_ch_max[ai]
            rhs = v_cand[ai].astype(np.int64) * Z0
            slack = rhs[rch] - y_tot_sl[rch]
            failing_states += int(np.count_nonzero(slack <= 0))
            minimum_slack = min(minimum_slack, int(slack.min()))
            ratios = y_tot_sl[rch] / rhs[rch]
            local = int(np.argmax(ratios))
            if float(ratios[local]) > worst_ratio:
                worst_ratio = float(ratios[local])
                al, bi = np.unravel_index(np.flatnonzero(rch)[local], rch.shape)
                worst_state = ai, int(al), int(bi), int(y_tot_sl[al, bi]), int(rhs[al, bi])
    del y_reg, Y_ch_max
    log(f"Reachable states checked = {np.count_nonzero(reach)}")
    log(f"Worst contraction ratio = {worst_ratio:.8f}, minimum integer slack = {minimum_slack}")
    log(f"Minimum terminal-budget slack over positive bounds = {terminal_slack}/{terminal_den}")
    log(f"Worst state (a, alpha, b, lhs, rhs) = {worst_state}; failures = {failing_states}")

    # --- 10. Direct ungrouped spot checks (16 states, both signs, direct integer enclosures) ---
    s_col = ix(N)[:, None]
    s_to_sk = np.empty(N, dtype=np.int64)
    for sk in range(S_bins):
        s_to_sk[s_cuts[sk] : s_cuts[sk + 1]] = sk
    for bi in spot_bis:
        good = m_idx_row < m_good[bi][:, None]
        kb = np.where(good, ki_sk[bi, s_to_sk, :].astype(np.int64), -1)
        pb = phi_sk[bi, s_to_sk, :].astype(np.int64)
        k_safe = np.maximum(0, kb)
        c_live = np.where(good, ch_id_live_of_k[k_safe], -1)
        c_safe = np.maximum(0, c_live)
        wt_sec = np.broadcast_to(full_w_int, (N, M_ACT)).copy()
        a0, a1 = p_off[bi], p_off[bi + 1]
        if a1 > a0:
            wt_sec[p_si[a0:a1], p_mi[a0:a1]] = p_wt[a0:a1].astype(np.int64)
        next_v = fine_sector_values(bi, v_cand[bi * F // N].T, exact=True).astype(np.int64)
        for ai, al in spot_aals:
            tot_r = 0
            tot_c = [0] * D_bins
            for turn in (al - pb, al + pb + 1):
                turn = np.minimum(np.abs(turn), 2 * L - np.abs(turn))
                ke = K_all[ai, k_safe, turn].astype(np.int64)
                tot_r += int(np.sum(good * wt_sec * ke * next_v))
                cb = ch_bin_tbl[ai, c_safe, turn]
                is_c = (c_live >= 0) & (cb < 255)
                cb_s = np.minimum(J - 1, cb)
                for db in range(D_bins):
                    if w_d_arr[db].max() == 0:
                        continue
                    pe = np.where(is_c, psi_d_arr[db, cb_s], 0)
                    tot_c[db] += int(np.sum(good * wt_sec * pe * w_d_arr[db][s_col]))
            assert 0 <= spot_reg[(ai, al, bi)] - tot_r <= 2*reg_pad[bi], f"Reg spot mismatch at {(ai, al, bi)}"
            for db in range(D_bins):
                assert 0 <= spot_ch[(db, ai, al, bi)] - tot_c[db] <= 2*ch_pads[db,bi], f"Chord spot mismatch at {(db, ai, al, bi)}"
    log("All 16 direct ungrouped spot checks (reg + all D_bins chords) are enclosed")
    assert minimum_slack > 0, "Strict contraction failed!"
    return Fraction(LAM, DEN)


# Signed upper witness from flash631 (PR 386341), unchanged.
_DIRECTIONS = (1, 2, 2, 3)
_SIGNED_TESTS = ("link", "single", "adjacent", "flanks", "all")
_PROB_SCALE = 10**9
_SERIES_SCALE = 10**12
_MASS_SCALE = 10**8
_SCORE_SCALE = 10**4
_SIGNED_SCALE = 10**7
_EXP_GRID = 10**6
_FAILED = ((), (1,), (2,), (3,), (1, 5), (1, 2), (2, 3), (2, 4), (2, 3, 4))
assert _SERIES_SCALE * 4**31 <= factorial(31)


def _ceildiv(num, den):
    return -((-num) // den)


def _hex_rows(n):
    # In cell (i,j), type t has center (i+t/3,j+t/3)/n. The
    # hexagon's slanted sides give -3n < 3(i+j)+2t < 3n.
    return {
        t: [(max(-n, -n-i-(t-1)), min(n-1, n-i-t)) for i in range(-n, n)]
        for t in (1, 2)
    }


def hex_coverage(n):
    """Return certain-reach counts in direction (1,1). Inactive tiles are zero."""
    assert isinstance(n, int) and n > 0
    rows = _hex_rows(n)
    # Vertex offsets from each centroid, in the same 1/(3n) units as u,v.
    vertices = {1: ((-1, -1), (2, -1), (-1, 2)), 2: ((1, 1), (-2, 1), (1, -2))}
    # The squared distance is separately convex on the two triangles.
    # A corner displacement (u,v) is at most one at spacing 19/25 iff
    # 361*(u^2+uv+v^2) <= 27*625*n^2.
    limit = 27*625*n*n // 361
    by_offset = {}
    # The two same-type vertex-difference sets agree by central reflection.
    for source_t, target_t in ((2, 1), (1, 1), (1, 2)):
        offset = target_t-source_t
        differences = {(x2-x1, y2-y1) for x1, y1 in vertices[source_t] for x2, y2 in vertices[target_t]}
        allowed = {}
        for k in range(1-n, 3*n):
            u_center = 3*k + offset
            low, high = 1-2*n, 2*n-1
            for dx, dy in differences:
                u = u_center+dx
                discriminant = 4*limit-3*u*u
                if discriminant < 0:
                    break
                root = isqrt(discriminant)
                # At b=J-j, the corner-pair value 2v+u is 6b+shift.
                shift = 6*n+2*(offset+dy)+u
                low = max(low, _ceildiv(-root-shift, 6))
                high = min(high, (root-shift)//6)
                if low > high:
                    break
            else:
                allowed[k] = (low, high)
        by_offset[offset] = allowed

    start_j = min(-n, -n-max(high for allowed in by_offset.values() for _, high in allowed.values()))
    stop_j = max(n-1, n+1-min(low for allowed in by_offset.values() for low, _ in allowed.values()))
    coverage = {}
    for t in (1, 2):
        counts_t = []
        for i, (source_lo, source_hi) in enumerate(rows[t], start=-n):
            impulses = [0] * (stop_j-start_j+1)
            for target_t in (1, 2):
                allowed = by_offset[target_t-t]
                for target_i, (target_lo, target_hi) in enumerate(rows[target_t], start=-n):
                    span = allowed.get(target_i+n-i)
                    if span is None:
                        continue
                    lo, hi = span
                    # For J in [target_lo,target_hi] and b in [lo,hi],
                    # j=J-b counts the convolution of two integer intervals.
                    begin = target_lo-hi-start_j
                    width = hi-lo+1
                    target_width = target_hi-target_lo+1
                    impulses[begin] += 1
                    impulses[begin+width] -= 1
                    impulses[begin+target_width] -= 1
                    impulses[begin+width+target_width] += 1

            counts_row = [0] * (2*n)
            slope = count = 0
            for j in range(start_j, source_hi+1):
                slope += impulses[j-start_j]
                count += slope
                if j >= source_lo:
                    counts_row[j+n] = count
            counts_t.append(counts_row)
        coverage[t] = counts_t
    return coverage


def _coverage_arrays(n):
    """Coverage in the six lattice directions, in positive rotation order."""
    coverage = hex_coverage(n)
    base = {t: np.asarray(coverage[t], dtype=np.int64) for t in (1, 2)}
    del coverage
    tiles = np.arange(-n, n, dtype=np.int64)
    counts = np.empty((6, 6*n*n), dtype=np.int64)
    start = 0
    for t in (1, 2):
        i, j = np.nonzero(np.abs(3*(tiles[:, None]+tiles[None, :])+2*t) < 3*n)
        i -= n
        j -= n
        same, other = base[t], base[3-t]
        stop = start+len(i)
        counts[0, start:stop] = same[i+n, j+n]
        counts[1, start:stop] = other[i+j+t-1+n, n-i-1]
        counts[2, start:stop] = same[j+n, n-i-j-t]
        counts[3, start:stop] = other[n-i-1, n-j-1]
        counts[4, start:stop] = same[n-i-j-t, i+n]
        counts[5, start:stop] = other[n-j-1, i+j+t-1+n]
        start = stop
    assert start == 6*n*n
    assert int(counts.min()) > 0 and int(counts.max()) <= 6*n*n
    return counts


def _poisson_mass(lambda_num, lambda_den):
    # The hexagon area is d^2*sqrt(3)/2. Thin to the rational mean mu.
    assert lambda_num > 0 and lambda_den > 0
    first = 361 * lambda_num * _MASS_SCALE
    second = 1250 * lambda_den
    mu = isqrt(3*first*first) // second
    assert (mu*second)**2 <= 3*first*first < ((mu+1)*second)**2
    return mu


def _exp_bounds(num, den):
    """Exact scalar bracket for _PROB_SCALE * exp(-num/den), to exponent 4."""
    assert den > 0 and 0 <= num <= 4*den
    if num == 0:
        return _PROB_SCALE, _PROB_SCALE
    low = high = _SERIES_SCALE
    for j in range(30, 0, -1):
        low, high = _SERIES_SCALE-_ceildiv(high*num, j*den), _SERIES_SCALE-(low*num)//(j*den)
    ratio = _SERIES_SCALE // _PROB_SCALE
    return max(0, (low-1)//ratio), min(_PROB_SCALE, _ceildiv(high, ratio))


def _exp_counts(mu, mass, counts):
    """Bracket exponentials at rational tile fractions with integer arrays."""
    # Round the exponents outward on a fine grid before interval Horner.
    # Until the last Horner step, both endpoints are nonnegative when x<=2.
    assert 0 < mu <= 2*_MASS_SCALE and mass * (mu+_MASS_SCALE) < 2**63
    assert _MASS_SCALE % _EXP_GRID == 0 and 2*_EXP_GRID*_SERIES_SCALE < 2**63
    counts = np.asarray(counts, dtype=np.int64)
    assert np.all((0 <= counts) & (counts <= mass))
    num = counts * mu
    den = mass * (_MASS_SCALE // _EXP_GRID)
    grid_lo, grid_hi = num // den, _ceildiv(num, den)
    low = high = np.full_like(grid_lo, _SERIES_SCALE)
    for j in range(30, 0, -1):
        low, high = (
            _SERIES_SCALE - _ceildiv(high*grid_hi, j*_EXP_GRID),
            _SERIES_SCALE - (low*grid_lo)//(j*_EXP_GRID),
        )
    ratio = _SERIES_SCALE // _PROB_SCALE
    low = np.maximum(0, (low-1)//ratio)
    high = np.minimum(_PROB_SCALE, _ceildiv(high, ratio))
    return np.where(counts == 0, _PROB_SCALE, low), high


def _max_excess(h_levels, last, cap, terms):
    """Return exact maxima over h<=z<=1, in cubed probability-scale units.

    Each term consists of a breakpoint and a nonnegative coefficient
    multiplying min(z, breakpoint), with both endpoint coordinates scaled.
    """
    scale = _PROB_SCALE
    ordered = sorted(terms.items())
    cuts = [p for p, _ in ordered] + [scale]
    slope = (last-cap)*scale + sum(weight for _, weight in ordered)
    intercept = 0
    slopes = []
    intercepts = []
    values = []
    for cut, weight in ordered + [(scale, 0)]:
        slopes.append(slope)
        intercepts.append(intercept)
        values.append(slope*cut+intercept)
        slope -= weight
        intercept += cut*weight
    for i in range(len(values)-2, -1, -1):
        values[i] = max(values[i], values[i+1])
    result = []
    for h in h_levels:
        i = bisect_left(cuts, h)
        result.append(max(h*slopes[i]+intercepts[i], values[i]))
    return result


def _outgoing_scores(histogram, k, h_levels, exp_hi, mu, mass):
    scale = _PROB_SCALE
    active = np.flatnonzero(histogram)
    vertices = exp_hi[active]
    prefix = np.cumsum(histogram[active], dtype=np.int64)[:-1]
    low, _ = _exp_counts(mu, mass, prefix)
    _, tail_hi = _exp_counts(mu, mass, mass-prefix)
    terms = {}
    for previous, current, cutoff, tail in zip(vertices[:-1], vertices[1:], scale-low, tail_hi):
        # Subsequent affine products are larger than int64. Promote first.
        weight = (int(previous)-int(current)) * int(tail)
        cut = int(cutoff)
        assert weight >= 0 and 0 <= cut <= scale
        terms[cut] = terms.get(cut, 0) + weight
    maxima = _max_excess(h_levels, int(vertices[-1]), scale//(1 << k), terms)
    return np.array([(-v*_SIGNED_SCALE)//(scale**3) for v in maxima], dtype=np.int64)


def _gain_and_empty(mu, mass, signed, histogram):
    """Lower gain and upper probability of having no nonnegative tile."""
    relevant = histogram > 0
    values, indices = np.unique(np.maximum(0, signed[relevant]), return_inverse=True)
    counts = np.zeros(len(values), dtype=np.int64)
    np.add.at(counts, indices, histogram[relevant])
    upper_tail = np.cumsum(counts[::-1], dtype=np.int64)[::-1]
    _, empty_hi = _exp_counts(mu, mass, upper_tail)
    widths = np.diff(np.concatenate(([0], values)))
    gain = int(np.sum(widths * (_PROB_SCALE-empty_hi), dtype=np.int64))
    negative_count = mass-int(histogram[signed >= 0].sum())
    _, empty_nonnegative_hi = _exp_bounds(mu*(mass-negative_count), _MASS_SCALE*mass)
    return gain, empty_nonnegative_hi


def _loss_suffix(mu, mass, deficit, absence, empty_lo):
    scale = _PROB_SCALE
    v_hi = _ceildiv(deficit*absence, scale)
    histogram = np.bincount(v_hi, minlength=1)
    histogram[0] += mass-len(deficit)
    levels = np.flatnonzero(histogram)
    if len(levels) == 1 and levels[0] == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
    counts = histogram[levels]
    prefix = np.cumsum(counts, dtype=np.int64)-counts
    _, empty_prefix_hi = _exp_counts(mu, mass, prefix)
    tails = empty_prefix_hi-empty_lo
    assert int(tails.min()) >= 0 and int(tails.max()) <= scale
    widths = np.diff(np.concatenate(([0], levels)))
    suffix = np.concatenate((np.cumsum((widths*tails)[::-1], dtype=np.int64)[::-1], [0]))
    return levels, tails, suffix


def _history_margin(gain, empty_nonnegative, empty_fail_lo, loss, f, p0_num, p0_den):
    """Return the best exact margin on the fixed 20-point alpha grid."""
    scale = _PROB_SCALE
    levels, tails, suffix = loss
    best = None
    best_alpha = 0
    denominator = 20*scale*p0_den**(3-f)
    for alpha in range(20):
        offset = (alpha*gain*empty_fail_lo)//(20*scale*empty_nonnegative)
        i = int(np.searchsorted(levels, offset, side="right"))
        remainder = 0 if i == len(levels) else (int(levels[i])-offset)*int(tails[i])+int(suffix[i+1])
        margin = (20-alpha)*gain*empty_fail_lo*p0_num**(3-f)-remainder*denominator
        if best is None or margin > best:
            best, best_alpha = margin, alpha
    return Fraction(best_alpha, 20), Fraction(best, denominator*_SIGNED_SCALE*scale)


def signed_margins(lambda_num=399, lambda_den=200, n=640, p0_num=419, p0_den=1000):
    """Seed margin and the 5 by 9 signed-history comparison margins."""
    assert 0 < p0_num < p0_den and (_PROB_SCALE*p0_num) % p0_den == 0
    # The neighboring center tiles are joined, and each full hexagon is a clique.
    assert 57*n+38 < 75*n and 4*361 < 3*625
    mass = 6*n*n
    assert 3*mass*_SCORE_SCALE < 2**63 and _SIGNED_SCALE*_PROB_SCALE < 2**63
    mu = _poisson_mass(lambda_num, lambda_den)
    empty_lo, empty_hi = _exp_bounds(mu, _MASS_SCALE)
    seed_lo = Fraction(_PROB_SCALE-empty_hi, _PROB_SCALE)
    assert Fraction(p0_num, p0_den) <= seed_lo

    counts = _coverage_arrays(n)
    a0, a1, _, _, _, a5 = counts
    raw_scores = (a0, a0+a1, a1+a5, a0+a1+a5)
    histograms = tuple(np.bincount(a*_SCORE_SCALE//mass, minlength=k*_SCORE_SCALE+1)
                       for a, k in zip(raw_scores, _DIRECTIONS))
    del raw_scores
    assert all(int(histogram.sum()) == mass for histogram in histograms)
    exp_hi = np.array([_exp_bounds(mu*i, _MASS_SCALE*_SCORE_SCALE)[1]
                       for i in range(3*_SCORE_SCALE+1)], dtype=np.int64)
    exp_hi = np.minimum.accumulate(exp_hi)
    h_levels = list(map(int, _PROB_SCALE-exp_hi[:_SCORE_SCALE+1]))
    p0 = _PROB_SCALE*p0_num//p0_den
    signed = [np.asarray([(h-p0)*_SIGNED_SCALE//_PROB_SCALE for h in h_levels], dtype=np.int64)]
    signed += [_outgoing_scores(histogram, k, h_levels, exp_hi, mu, mass)
               for histogram, k in zip(histograms, _DIRECTIONS)]
    assert all(int(s.min()) >= -_SIGNED_SCALE and int(s.max()) <= _SIGNED_SCALE for s in signed)
    gains = [_gain_and_empty(mu, mass, s, histograms[0]) for s in signed]

    a0_bins = a0*_SCORE_SCALE//mass
    is_negative, deficits = [], []
    for scores in signed:
        tile_score = scores[a0_bins]
        negative = tile_score < 0
        is_negative.append(negative)
        deficits.append(-tile_score[negative])
    del tile_score
    results = [[] for _ in signed]
    for pattern in _FAILED:
        f = len(pattern)
        empty_fail_lo, _ = _exp_bounds(f*mu, _MASS_SCALE)
        if pattern:
            covered = sum(counts[j] for j in pattern)
            absence = exp_hi[covered*_SCORE_SCALE//mass]
        else:
            absence = np.broadcast_to(exp_hi[0], (mass,))
        for output, (gain, empty_nonnegative), deficit, negative in zip(results, gains, deficits, is_negative):
            loss = _loss_suffix(mu, mass, deficit, absence[negative], empty_lo)
            output.append(_history_margin(gain, empty_nonnegative, empty_fail_lo, loss, f, p0_num, p0_den))
    return seed_lo-Fraction(1, 2), tuple(tuple(row) for row in results)


def signed_upper_bound(lambda_num=399, lambda_den=200, n=640, p0_num=419, p0_den=1000):
    """Verify all signed tests and return the exact upper intensity."""
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for verification.")
    seed_margin, rows = signed_margins(lambda_num, lambda_den, n, p0_num, p0_den)
    assert len(rows) == len(_SIGNED_TESTS) == 5
    assert len(_FAILED) == 9 and all(len(row) == len(_FAILED) for row in rows)
    print(f"Upper witness seed margin {seed_margin}", file=sys.stderr)
    assert seed_margin > 0, ("seed", seed_margin)
    for test, row in zip(_SIGNED_TESTS, rows):
        index = min(range(len(row)), key=lambda i: row[i][1])
        alpha, margin = row[index]
        failed = _FAILED[index]
        print(f"Upper witness {test} minimum margin {margin} (failed {failed}, alpha {alpha})", file=sys.stderr)
        assert margin > 0, ("signed test", test, "failed neighbors", failed, margin)
    return Fraction(lambda_num, lambda_den)


if __name__ == "__main__":
    lo = lower_bound()
    gc.collect()
    hi = signed_upper_bound()
    print(json.dumps({"interval": [str(lo), str(hi)]}, separators=(",", ":")))
