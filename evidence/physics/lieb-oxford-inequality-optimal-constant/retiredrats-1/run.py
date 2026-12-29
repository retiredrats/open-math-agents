#!/usr/bin/env python3
"""Lieb-Oxford constant: certified enclosure  1.44423075... <= C_LO <= (9/10 - DELTA) (4 pi/3)^(1/3),  DELTA = 6.68e-6.

The proof is in README.md; section numbers below refer to it.  What is verified here:
  part 1  variance()    piecewise polynomial comparisons (exact arithmetic)              (README 3)
  part 2  budget()      the pair weights c(rho, vc) respect the budget                        (README 4)
  part 3  row()         the local inequality Phi >= DELTA for densities <= Z0, one row of the
                        table for every range of the distance to the nearest particle         (README 8)
  part 4  spikes()      the same for densities with arbitrarily high spikes                   (README 9)
  part 5  lower_end()   energy of the BCC Wigner crystal (Ewald sums, tail bound)             (README 10)
Python 3 + NumPy, no input, no network.  Rounding errors: README 11.
"""
# SPDX-License-Identifier: Apache-2.0
# Modified by retiredrats with Codex from remuonageru #401235
# at 61f9a9eea6cc8cca83416863a5de9c60a165d705.
# New cubic loss majorants and a curvature correction on positive excess.
# Modified by remuonageru using Codex. Based on PR #395918. New variance
# proof, power-cell and multi-axis estimates, dual weights and tables.
# Further optimized by andreasfp96-stack (with Antigravity): raised DELTA from
# 5.0e-6 to 5.1e-6 (MU = 4.85e-5, EXCAP = 34), tuned radial split/ratio trials
# in high_weights/high_weights2 and tail rows 53, 57, 59, 60, 66, and extended
# power-cell height bands to 1.0135 and 1.0148 (all existing assertions kept).
# Based on PR #384105 by remuonageru (9d06ed0f86afcb2b1cd76b2371cd4abcc6c7ab05).
# Substantial changes by remuonageru with Codex. Based on PR #373642
# at 98de38176a04a00749b0748857b4717bfb1276fa. New power cells, sector
# decomposition, ray and spike tests, transfer, moment comparison and rows.
# Optimized by n8butcher-debug with Codex GPT-6: enclose angular
# cells with saturated shares before the detailed azimuth search.
# Adapted by green87945 from detochenko, open-math-agents PR #370591,
# commit 9aca1a6f768a38a8cf5f688d4d7c19039bb0692c. Changes include
# two-scale variance weights, pair allocation at the denser end, new
# distance rows, spike reserves and enclosures, and dyadic Ewald sums.
import json
import sys
import time
from fractions import Fraction as Fr
from math import comb, ceil
import numpy as np

T_START = time.time()
OK = []                                     # results of all checks


def check(name, cond, info=""):
    OK.append(bool(cond))
    print("[%s] %-66s %s  (%.0f s)" % ("ok" if cond else "FAILED", name, info, time.time() - T_START), flush=True)


# ------------------------------------------------------------------ parameters
DELTA_STR = '6.68e-6'
DELTA = float(DELTA_STR)                    # the gain
Z0 = 5.                                     # densities above Z0 (in units of the density at the particle) are "spikes"
TAU_EXACT = Fr(1273, 2000)
TAU = float(TAU_EXACT)
BUDGET = .3 * (TAU ** 3 / 3 - TAU ** 7 / 7)
RS = 1.244000001
DBALL = 3.5                                 # test balls of the k-part: centres within DBALL * t of the particle
SAFE = 1 - 1e-9

# Each SHARE[i,j] gives the fraction SHARE[i,j]/DEN of the pair budget.
MU = 60.35e-6
EXRAD, EXRATE, EXCAP = 0.93, 71.064e-6, 24.94
RHO = np.array([1.08, 1.143, 1.165, 1.25, 1.36, 1.45, 1.55, 1.65, 1.75, 1.85, 1.95, 2.05, 2.2, 2.4, 2.7, 3.0])
VC = np.array([0.0, 0.92, 1.17, 9.0])
DEN = 100000
SHARE = np.array([[0, 0, 9110, 0],
                  [0, 0, 1647, 0],
                  [0, 0, 150, 0],
                  [0, 493, 0, 0],
                  [0, 2287, 0, 0],
                  [3, 2815, 0, 0],
                  [0, 4865, 0, 0],
                  [0, 5556, 0, 0],
                  [7566, 0, 0, 0],
                  [1387, 8861, 0, 0],
                  [1843, 12566, 0, 9398],
                  [429, 430, 0, 2139],
                  [1139, 1593, 0, 0],
                  [3479, 2705, 0, 0],
                  [1225, 1817, 0, 0],
                  [16497, 0, 0, 0]])
CBAR = SHARE / DEN * BUDGET * SAFE / RHO[:, None] ** 2


COEF = 2 / 3 * CBAR / RHO[:, None] ** 2                          # T_+(v, z) = (1/v) sum COEF [min(z, (rho/v)^3) - 1]_+^2


# ------------------------------------------------------------------ part 1: the variance lemma (README 3)
def variance():
    """Two covariance representations. All polynomials use exact Bernstein coefficients."""
    tau = TAU_EXACT
    # Each interval uses d+1 control tuples (ell, a, p, c), sharing the endpoint.
    theta = Fr(-3, 1)
    d, D = 3, 10**10
    grid = [Fr(i, 10**6) for i in [
        0, 106083, 212167, 318250, 424333, 530417, 636500, 727375, 818250, 909125, 1000000,
    ]]
    rows = [
        (54685239, 9708449775, 100000000000, -10000000000), (61332425, 9694610672, 73622753710, 10000000000),
        (48907505, 9642706420, 54963917399, 1823625053), (46119583, 9601873796, 37889733246, -9470517175),
        (49269136, 9574681587, 21977512162, -10000000000), (55443099, 9522569002, 18914447350, -10000000000),
        (37909331, 9421970665, 17815249638, -10000000000), (32947186, 9343245970, 16258911118, -10000000000),
        (20400348, 9227561716, 15693136499, -9799691772), (9878869, 9085234617, 15034906510, -10000000000),
        (4946580, 8962379340, 14951180164, -10000000000), (1933024, 8807899959, 14996724387, -9857992731),
        (3161206, 8580777484, 14937679570, -9713129868), (2864180, 8255136777, 16207817536, -7490922464),
        (7131431, 7861588217, 16731095872, -6886973618), (11528745, 7463666655, 16634558074, -6957016824),
        (1000000, 7047304158, 16885086964, -6808874951), (83605669, 6690294814, 15575687941, -7686989525),
        (168871628, 6241414968, 15167961727, -7014584739), (237122001, 5914755430, 13679693396, -7138349758),
        (130600236, 5575329966, 12795942945, -6748702959), (134538841, 5201783206, 11973713433, -5990983669),
        (119159960, 4845880433, 10849438291, -5423380828), (98163602, 4483427785, 9804572277, -4789484301),
        (215207578, 4098246420, 8495251209, -4131224025), (351293008, 3687005215, 7573573708, -3290665175),
        (534355556, 3245415350, 6357224888, -2598926289), (850705702, 2779933449, 4610763506, -2027143095),
        (1231801161, 2248563418, 3726564012, -1104068503), (1514272736, 1605057325, 2253814679, -475639849),
        (1530454230, 756964747, 50000000, 16873973),
    ]
    assert d >= 2 and len(rows) == 1+d*(len(grid)-1)
    assert grid[0] == 0 and grid[-1] == 1 and tau in grid
    assert all(x < y for x, y in zip(grid, grid[1:]))
    assert theta <= 0 and all(min(row[:3]) >= 0 for row in rows)

    def mul(p, q):
        m, n = len(p)-1, len(q)-1
        r = [Fr(0)]*(m+n+1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                r[i+j] += a*b*Fr(comb(m, i)*comb(n, j), comb(m+n, i+j))
        return r

    def prod(*ps):
        r = [Fr(1)]
        for p in ps:
            r = mul(r, p)
        return r

    def raise_to(p, n):
        assert len(p) <= n+1
        return mul(p, [Fr(1)]*(n+2-len(p)))

    def lin(*terms):
        n = max(len(p) for c, p in terms)-1
        r = [Fr(0)]*(n+1)
        for c, p in terms:
            r = [a+c*b for a, b in zip(r, raise_to(p, n))]
        return r

    def pointwise(*coeffs):
        from math import lcm
        den = 2*lcm(*(c.denominator for c in coeffs))
        k, l, m, z, v0, v1, a, b, j, r, d, q = (c.numerator*(den//c.denominator) for c in coeffs)
        if min(k, l, v0, v1) < 0 or min(m, z) <= 0:
            return False
        if v0 == v1 == a == b == j == r == d == q == 0:
            # The prefix state is absent. Use 1 as the denominator.
            v0 = 1
        if not v0 or l*v1 < a*a or (k+2*l)*v0 < b*b:
            return False
        c, f = a+j//2, (d+q)//2
        if l < r or (l-r)*v1 < c*c:
            return False

        def split(u, v, w, y, z):
            mid = u+4*v+6*w+4*y+z
            return ((16*u, 8*(u+v), 4*(u+2*v+w), 2*(u+3*v+3*w+y), mid),
                    (mid, 2*(v+3*w+3*y+z), 4*(w+2*y+z), 8*(y+z), 16*z))

        def curve(row, depth):
            return min(row) >= 0 or (depth > 0 and min(row[0], row[-1]) >= 0 and
                                      all(curve(part, depth-1) for part in split(*row)))

        def cert(mat, depth):
            if all(min(row) >= 0 for row in mat):
                return True
            if not depth or min(mat[0][0], mat[0][-1], mat[-1][0], mat[-1][-1]) < 0:
                return False
            # Subdivide in the second variable. Transpose to alternate the axes.
            return all(cert(tuple(zip(*side)), depth-1)
                       for side in zip(*(split(*row) for row in mat)))

        # Coefficients of the quartic in eta (at physical b=1),
        # then bidegree (4,4) in physical b and kappa/(1+kappa) at eta=1.
        row, mat = [], []
        u, h = b-a+f, b-a
        for i in range(5):
            # Degree-four Bernstein coefficients of powers 1 to 4, scaled by 12.
            p1, p2 = 3*i, i*(i-1)
            p3, p4 = p2*(i-2)//2, 12*(i == 4)
            row.append(12*(k*v0-h*h)+p1*(2*h*q-z*v0)+p2*((m+r)*v0-2*h*f-q*q)
                       +2*p3*f*q-p4*f*f)
            s, ss = 12-p2, 12-2*p2+p4
            t = 12*(k+m+r)-p1*z
            mat.append((144*((l-r)*v1-c*c),
                        3*(12*(l-r)*v0+t*v1-2*c*(12*u-p1*q)),
                        2*(t*v0-12*u*u+2*p1*u*q-p2*q*q+(2*c*b-(2*k+3*l)*v1)*s),
                        3*(((k+2*l)*v1-(2*k+3*l)*v0+2*u*b)*s-2*b*q*(p1-p3)),
                        12*((k+2*l)*v0*s-b*b*ss)))
        return curve(row, 18) and cert(mat, 36)

    def piece(i, lo, hi):
        x, h = [lo, hi], [1-lo, 1-hi]
        one = [Fr(1)]
        x2, x3 = mul(x, x), prod(x, x, x)
        F0 = lin((Fr(3, 2), one), (Fr(-1, 2), x2))
        r = lin((Fr(3, 2), one), (Fr(-3, 10), x2))
        T = prod([theta], x, h)
        U = prod([theta], h, lin((5, x), (-1, one)))
        g0 = lin((1, one), (Fr(1, 2), x), (-1, mul(T, h)))
        q = lin((Fr(1, 5), one), (Fr(-1, 2), h), (Fr(3, 7), mul(h, h)),
                (Fr(-1, 8), prod(h, h, h)))
        H0 = lin((Fr(1, 8), one), (Fr(3, 8), x), (Fr(3, 4), x2), (Fr(1, 4), x3),
                 (-3*theta, prod(h, h, q)))
        ell, a, p, c = ([Fr(v, D) for v in col] for col in zip(*rows[i*d:i*d+d+1]))

        def diff(poly):
            return [d*(v-u)/(hi-lo) for u, v in zip(poly, poly[1:])]

        if hi <= tau:
            c1 = (1-tau)-(1-tau**5)/5
            c2 = (tau**-2+tau**2)/2-1
            scale = mul(h, h)
            V = lin((Fr(3, 2)*c1, one), (Fr(-3, 2)*c2, x3))
        else:
            scale = one
            V = mul(h, lin((Fr(6, 5), one), (Fr(27, 20), x), (Fr(9, 20), x2)))
        adj = lin((Fr(3, 2), mul(h, T)), (Fr(-9, 10), prod(h, T, x2)), (-1, prod(x, r, U)))
        K = lin((1, V), (Fr(-3, 2), prod(scale, ell)), (Fr(9, 4), prod(scale, x, ell)),
                (Fr(-1, 4), prod(scale, x, h, diff(ell))), (Fr(1, 2), prod(scale, x3, adj)))
        L = prod(scale, h, ell)
        M = lin((Fr(4, 3), prod(scale, h, H0, a)), (Fr(1, 3), prod(scale, h, H0, x, diff(a))),
                (1, prod(scale, x3, g0, a)))
        Z = lin((2, prod(scale, h, H0, F0)), (2, prod(scale, x3, g0, a)))
        V0 = prod(scale, x3, lin((1, prod(h, p)), (3, prod(x, p)), (-1, prod(x, h, diff(p)))))
        V1 = prod([2], scale, x3, h, p)
        A = prod(scale, x3, h, lin((3, T), (1, mul(r, p))))
        B = prod(U, scale, x3, x)
        J = prod(scale, x3, h, H0, c)
        R = prod(r, J)
        C = prod(scale, x3, h, H0, lin((3, c), (1, mul(x, diff(c)))))
        Q = prod([3], scale, x3, x3, g0, c)
        polys = (K, L, M, Z, V0, V1, A, B, J, R, C, Q)
        return all(pointwise(*c) for c in zip(*(raise_to(p, d+13) for p in polys)))

    check("variance: covariance comparison on %d intervals, tau=%s" % (len(grid)-1, tau),
          all(piece(i, a, b) for i, (a, b) in enumerate(zip(grid, grid[1:]))))




def budget():
    """Audit exact dyadic moments, sorted by radius."""
    assert __debug__ and np.finfo(np.float64).eps == 2.**-52
    assert TAU == float(TAU_EXACT) and 0 < TAU_EXACT <= 1
    assert np.min(RHO) > 0 and VC.min() >= 0
    assert np.all(COEF >= 0) and COEF.shape == (len(RHO), len(VC))
    total, valid = Fr(), True
    for i in np.argsort(RHO):
        r = Fr(float(RHO[i]))
        total += sum(Fr(float(a)) for a in COEF[i])*r**4*Fr(3, 2)
        t = min(TAU_EXACT, r/2)
        valid &= total <= Fr(3, 10)*(t**3/3 - t**7/7)
    check("pair budget for every radius prefix (exact)", valid,
          str(np.count_nonzero(COEF))+" weights")




# Part 3: row enclosures. Grids are chosen freely, then treated as dyadics.
def cube(x):
    return x*x*x


def cosine_bounds():
    # cos(pi*j/65536) to absolute error < 1e-11 by Taylor through degree 32.
    n = 65536
    x = np.arange(n+1, dtype=float)*(3.141592653589793/n)
    c = np.full_like(x, 1.)
    for j in range(32, 1, -2):
        c = 1 - c*x*x/(j*(j-1))
    assert np.all(np.diff(c)<0)
    return c, n


COS, MESH = cosine_bounds()
NEG_COS = -COS


# Excluding the final entry implements the original cap at MESH.
ANGLE_BOUNDS = np.r_[-np.inf, NEG_COS[:MESH], np.inf]


def angle_hi(t):
    # The inverse cosine only proposes an index. Neighbor inequalities
    # certify exactly the right-insertion count in the sorted table.
    z = 1.e-11 - t
    i = np.ceil(np.arccos(np.clip(-z, -1., 1.)) * (MESH / np.pi)).astype(np.intp)
    np.clip(i, 0, MESH, out=i)
    bad = ~((ANGLE_BOUNDS[i] <= z) & (z < ANGLE_BOUNDS[i+1]))
    if bad.any():
        i[bad] = np.searchsorted(NEG_COS[:MESH], z[bad], side="right")
    return i / MESH



def share_up(C, xa, xb, ca, cb):
    # Bound the fraction on a circle on an entire rectangular cell.
    def threshold(x,c):
        a = C-x*c-1.e-12
        d = (1-x*x)*(1-c*c)
        d = np.where(a<0, np.maximum(d-1.e-12, 1.e-28), d+1.e-12)
        return a/np.sqrt(d)-1.e-11
    C1 = np.maximum(C, 1.e-8)
    assert np.all((C==0)|(C>=1.e-8)) and xa>0.1
    c = np.clip(xb / C1, ca, cb)
    x = np.clip(cb / C1, xa, xb)
    # Selected entries are now vectors of cells rather than a full rectangle.
    x = np.where(C == 0, np.where(cb < 0, xa, xb), x)
    t = np.minimum(threshold(xb,c),threshold(x,cb))
    return np.where(C>=1,0,angle_hi(t))


def share_low(C, xa, xb, ca, cb):
    t = -1.e300
    for x in (xa,xb):
        for c in (ca,cb):
            a = C-x*c+1.e-12
            d = (1-x*x)*(1-c*c)
            d = np.where(a>0,np.maximum(d-1.e-12,1.e-28),d+1.e-12)
            t = np.maximum(t,a/np.sqrt(d)+1.e-11)
    return 1-angle_hi(-t)


LEVEL = {4:(.008,144,70),5:(.00625,176,96),6:(.004,218,122),3:(.0075,160,84),0:(.01,120,60),1:(.005,220,115),2:(.0032,264,150)}


# The radial shell can have a different weight on every mesh interval.
# For b=(2+u^2)/6 integrate the Rogers triangle along w=t*u exactly.
# Upper-bound the remaining integral in u by a right-endpoint sum.
from math import isqrt
KAPPA0 = Fr(779635571, 10**9)
N_CAP, Q_CAP = 4096, 10**18


def cap_table():
    n, q = N_CAP, Q_CAP
    d = 6*n*n
    tab = [(0, 0)]
    l = h = 0
    for i in range(n, 0, -1):
        k = 2*n*n + i*i
        l += (q*d)//k
        h += 1 + isqrt(q*q*d**3//(k*k*(d+k)))
        tab.append((l, h))
    return tab


CAP_TAB = cap_table()


def cap_upper(t):
    assert t >= 1
    n, q = N_CAP, Q_CAP
    a, b = t.numerator, t.denominator
    # Skip endpoints with 1+(2+u^2)/6 <= t^2.
    i = isqrt(max(0, (6*a*a*n*n)//(b*b)-8*n*n))
    cnt = max(0, n-i)
    l, h = CAP_TAB[cnt]
    return Fr(cnt*q*b**3 + (b*b-3*a*a)*b*l + 2*a**3*h, n*q*b**3)


def shell_weights(rp, v2, sh, vol, G, w, cm):
    # Select dyadic trial weights by volume quantiles, then enforce order.
    # The choice never enters the proof except via its checked range and order.
    weight = np.ones_like(v2)
    if rp == 0:
        return weight, -Fr(MU)
    r = Fr(float(rp))
    caps = [cap_upper(Fr(float(x))/r) for x in v2[sh][:-1]]
    assert all(0 <= h <= 1 for h in caps)
    v = vol[sh]
    area = -np.diff([float(1-KAPPA0)] + list(map(float,caps)) + [0.])*rp**3/float(KAPPA0)
    c, W = cm[sh,None], w[sh]
    q = c - W + 2*MU/9
    H = np.minimum(4*MU/3 + np.maximum(-q,0), (4*MU/3)**2/(4*np.maximum(q,1.e-9)))
    threshold = 1+(np.maximum(G[sh],W-c)-H)/MU
    order = np.argsort(threshold,axis=1)
    needed = np.minimum(area, v.sum(axis=1)*(1-1e-10))
    ix = np.argmax(np.cumsum(np.take_along_axis(v,order,axis=1),axis=1) >= needed[:,None], axis=1)
    pick = np.arange(len(v))
    m = np.minimum.accumulate(np.clip(threshold[pick,order[pick,ix]],.8,1.))
    assert np.all((.8 <= m) & (m <= 1)) and np.all(m[:-1] >= m[1:])
    weight[sh] = m
    ms = [Fr(float(x)) for x in m]
    debit = sum((x-y)*h for x,y,h in zip(ms,ms[1:],caps))
    bc = (ms[0]-debit)/KAPPA0
    pack = Fr(float(MU))*(r**3-1+r**3*(bc-ms[0]))
    return weight, pack


# Rational weighted-volume gains when few planes are low (section 5).
from functools import lru_cache

CONE = Fr(98071, 10**6)    # >= (1 - 250/311)/2


@lru_cache(maxsize=300)
def power_table(height, edge, tip):
    # x^2 = edge + (tip-edge)*u^2, B = x^2 - height^2.
    assert 1 <= height <= Fr(257,250) and height**2 < edge < tip <= Fr(1514,1000)
    a, b = height.numerator, height.denominator
    g, p = edge.numerator, edge.denominator
    n, q = N_CAP, Q_CAP
    m, t = tip.numerator, tip.denominator
    d, start, step = p*t*n*n, g*t*n*n, m*p-t*g
    tab = [(0, 0)]
    l = u = kt = 0
    for i in range(n, 0, -1):
        # Right endpoint. B = k/(d*b^2), x^2 = f/d.
        f = start + step*i*i
        k = f*b*b - d*a*a
        l += q*d*b*b//k
        u += 1 + isqrt(q*q*d**3*b**4//(k*k*f))
        tab.append((l, u))
        # kappa integrand decreases in u. Use left endpoints.
        x = isqrt(q*q*(f-step*(2*i-1))//d)
        kt += 1 + 2*b*b*q**3//(a*x*(a*q+b*x))
    assert 0 < kt <= n*q
    return Fr(kt, n*q), (tab, d, start, step)


def high_cap(t, height, table):
    # Only for t > height. Include every right endpoint with x^2 > t^2.
    n, q = N_CAP, Q_CAP
    tab, d, start, step = table
    a, b = t.numerator, t.denominator
    i = isqrt(max(0, (d*a*a-start*b*b)//(step*b*b)))
    count = max(0, n-i)
    l, u = tab[count]
    c, e = height.numerator, height.denominator
    num = count*q*e*e*b**3 + (c*c*b*b-3*a*a*e*e)*b*l + 2*a**3*e*e*u
    H = Fr(num, n*q*e*e*b**3)
    assert 0 <= H <= 1
    return H


def simplex_bound(m, jumps, height, edge, tip):
    kh, table = power_table(height, edge, tip)
    credit = Fr()
    for t,x in jumps:
        if t <= height:
            m -= x
            credit += x*t**3
        else:
            m -= x*high_cap(t, height, table)
    assert m / kh + credit >= 1
    return m / kh + credit


def cone_cost(last, jumps, low_bound, high_bound):
    # Area bound for each exceptional plane using the actual radial integral.
    s = Fr(843,1000)
    D = 1/s
    def mean(t):
        return (3*t*t - 1 - 2*s*t**3)/(2*(1-s))
    avg = last*mean(D)
    end = last*D**3
    for t,x in jumps:
        T = min(t,D)
        avg += x*mean(T)
        end += x*T**3
    if avg >= low_bound and end >= high_bound:
        return (1-s)/2
    return CONE


def power_pack(rp, v2, sh, weight, height, limit):
    # At most 'limit' neighbour planes below 'height', using the original dyadic weights.
    assert rp > 0
    assert type(limit) is int and 0 <= limit <= 13
    h = Fr(height)
    assert 1 < h <= Fr(257,250)
    edge, tip = 4/(4-h*h), Fr(3,2)+(h-1)/2
    r = Fr(float(rp))
    ms = [Fr(float(x)) for x in weight[sh]]
    assert ms[0] <= 1 and ms[-1] >= Fr(4,5) and all(x >= y for x,y in zip(ms,ms[1:]))
    jumps = [(Fr(float(v))/r, x-y) for x,y,v in zip(ms,ms[1:],v2[sh]) if x != y]
    assert all(1 < t < Fr(12441,10000) for t,x in jumps)
    low = (ms[0]-sum(x*cap_upper(t) for t,x in jumps))/KAPPA0
    high = simplex_bound(ms[0], jumps, h, edge, tip)
    if limit == 1:
        # Every edge lies on at least one high plane, even on the sole low facet.
        low = max(low, simplex_bound(ms[0], jumps, Fr(1), edge, tip))
    cone = cone_cost(ms[-1], jumps, low, high)
    bc = low + max(0,1-limit*cone)*max(0,high-low)
    return Fr(float(MU))*(r**3-1+r**3*(bc-ms[0]))


# Trial data. Coefficients of the two ray segments and the tangent location.
PROFILES = [
    (815, [
        [10, 24969, 23866, 10, 28391, 23986, 1637, 30646, 24352, 7682, 30088, 24758, 13432, 29181, 25246, 19690, 27578, 25831, 25604, 25674, 26528],
        [10, 27360, 24352, 10, 30229, 24547, 3928, 31079, 24939, 9654, 30416, 25379, 15469, 29308, 25925, 21867, 27354, 26579, 27466, 25395, 27295],
        [10, 29205, 24729, 10, 31868, 24920, 3078, 33316, 25349, 11055, 31686, 25824, 17288, 30328, 26410, 23844, 28225, 27107, 29710, 25905, 27924],
        [10, 32223, 25196, 10, 34250, 25447, 6512, 33630, 25900, 13336, 32263, 26430, 19755, 30586, 27051, 26117, 28341, 27785, 31745, 25903, 28684],
        [10, 35319, 25716, 939, 36329, 26019, 9872, 34021, 26513, 15926, 32756, 27066, 22503, 30708, 27721, 28556, 28354, 28512, 33990, 25758, 29477],
        [10, 38411, 26164, 3827, 37586, 26528, 12266, 35028, 27052, 18760, 33227, 27616, 25250, 30897, 28323, 31106, 28333, 29178, 36226, 25600, 30201],
        [10, 41431, 26585, 7823, 38446, 26979, 15179, 35956, 27513, 22095, 33577, 28124, 28272, 31054, 28895, 33909, 28307, 29818, 38762, 25390, 30944],
        [1013, 43872, 26904, 11918, 39329, 27299, 18582, 36748, 27870, 25606, 33951, 28528, 31553, 31213, 29367, 36982, 28249, 30362, 41470, 25197, 31588],
        [3052, 46188, 27624, 13853, 41896, 28017, 21724, 38536, 28657, 29021, 35109, 29377, 34847, 32000, 30295, 39959, 28709, 31428, 43905, 25459, 32782],
        [7385, 46964, 27647, 18615, 42427, 28047, 25915, 39061, 28723, 33145, 35329, 29519, 38496, 32123, 30510, 43416, 28612, 31713, 46806, 25322, 33226],
        [13270, 43465, 29316, 25111, 38269, 30101, 32678, 33745, 31409, 38822, 29164, 33053, 42597, 24777, 35220, 44186, 20290, 38010, 42979, 15871, 41677],
        [14009, 44072, 28045, 28238, 38015, 28901, 36159, 33314, 30288, 42512, 28607, 32032, 46004, 24124, 34349, 47295, 19447, 37326, 45380, 14914, 41258],
        [20301, 44424, 27727, 33853, 38443, 28574, 41077, 33743, 30078, 47075, 28759, 31971, 49675, 24181, 34410, 50277, 19288, 37723, 47032, 14649, 42008],
        [26700, 44766, 27243, 39977, 39082, 28080, 46560, 34398, 29650, 51688, 29493, 31608, 54124, 24530, 34272, 53687, 19506, 37776, 49314, 14568, 42534],
        [33995, 45121, 26370, 46412, 39644, 27202, 52306, 34989, 28864, 56795, 29912, 30992, 58618, 24746, 33826, 57329, 19432, 37666, 51453, 14279, 42924],
        [42213, 45023, 25522, 52978, 40042, 26364, 58306, 35367, 28090, 62164, 30244, 30328, 63229, 24882, 33381, 61153, 19321, 37485, 53733, 13805, 43323],
        [49904, 45623, 24336, 59966, 41082, 25095, 64476, 36778, 26744, 67899, 31867, 28896, 68790, 26570, 31869, 66604, 20834, 35927, 59339, 14982, 41720],
    ]),
    (875, [
        [18960, 43932, 28528, 38741, 35038, 30191, 46064, 27700, 33330, 48158, 20021, 38086, 42266, 12278, 45571, 8237, 10240, 58618, 10, 10, 82965],
        [25717, 44364, 27769, 43940, 35827, 29423, 50281, 28840, 32485, 52630, 21031, 37033, 46495, 13729, 44059, 16095, 10991, 56444, 10, 10, 77957],
        [33133, 44771, 26817, 49442, 36960, 28288, 55189, 30230, 31234, 57274, 22731, 35524, 52153, 15014, 42158, 27822, 10700, 53219, 10, 1728, 73688],
        [41251, 44865, 25832, 55227, 37935, 27205, 60336, 31514, 30017, 62263, 24273, 34044, 57735, 16613, 40246, 38390, 10721, 50276, 10, 6974, 68936],
        [49570, 45129, 24687, 61434, 39105, 25889, 65979, 33162, 28472, 67948, 26228, 32161, 63874, 18805, 37863, 49767, 11274, 46878, 8624, 9310, 63646],
        [61716, 47975, 23407, 71799, 42575, 24528, 76125, 36667, 26915, 77953, 29875, 30266, 74529, 22176, 35435, 62614, 13886, 43411, 27102, 9227, 58182],
        [70320, 48392, 22117, 78863, 43821, 23140, 82454, 38345, 25362, 84070, 31972, 28438, 81196, 24696, 33066, 72082, 16085, 40197, 42948, 10045, 52787],
        [80077, 48480, 20748, 86059, 45021, 21652, 89371, 39836, 23739, 90689, 34029, 26496, 88627, 27051, 30610, 81163, 18926, 36945, 59791, 10874, 47365],
        [89439, 48874, 19267, 93182, 46443, 20083, 96097, 41690, 21946, 97204, 36390, 24440, 95841, 29824, 28066, 90052, 22046, 33458, 74676, 13349, 42278],
        [98262, 49453, 17762, 100140, 47905, 18498, 102594, 43684, 20142, 103531, 38877, 22343, 102706, 32920, 25486, 98565, 25623, 30004, 87613, 16993, 37278],
        [105336, 50597, 16111, 106422, 49555, 16770, 108324, 45967, 18178, 109175, 41760, 20055, 108684, 36472, 22681, 105961, 29896, 26445, 98543, 21821, 32123],
        [111749, 51789, 14576, 111917, 51210, 15184, 113276, 48249, 16379, 114073, 44600, 17957, 113672, 40080, 20122, 111912, 34333, 23155, 107179, 27147, 27524],
        [116660, 53892, 12920, 116666, 53443, 13471, 117440, 51097, 14445, 118188, 47995, 15724, 117671, 44376, 17448, 116745, 39395, 19771, 112859, 33564, 23064],
        [121039, 56554, 11171, 121019, 56219, 11652, 121282, 54493, 12415, 121744, 52075, 13409, 121499, 49177, 14703, 120761, 45365, 16407, 119092, 40483, 18722],
        [123857, 59983, 9402, 124176, 59656, 9776, 124003, 58494, 10343, 124262, 56751, 11077, 124481, 54342, 11992, 123395, 51943, 13162, 122602, 48245, 14680],
        [125438, 64174, 7538, 126366, 63802, 7801, 125991, 63118, 8182, 126036, 61995, 8637, 125991, 60454, 9248, 125502, 58712, 9970, 124632, 56563, 10862],
        [126373, 69098, 5565, 127416, 68856, 5698, 126778, 68597, 5922, 126744, 67994, 6179, 126902, 67012, 6486, 126328, 66154, 6845, 125896, 64968, 7325],
        [126056, 75171, 3384, 127235, 75042, 3394, 126599, 75067, 3471, 126411, 74911, 3578, 126591, 74465, 3663, 126161, 74194, 3780, 125925, 73756, 3949],
    ]),
    (875, [
        [10, 58657, 34833, 14202, 59771, 35650, 34029, 51054, 37163, 44696, 44117, 38935, 52057, 36501, 41410, 52288, 29593, 44280, 49623, 21684, 48347],
        [2922, 65729, 35189, 25333, 60251, 36107, 40964, 52178, 37695, 51928, 43685, 39680, 57182, 35850, 42312, 54575, 29027, 45739, 49509, 20346, 50218],
        [10214, 69136, 35213, 35904, 60789, 36158, 49589, 52376, 37896, 59187, 43690, 40075, 62612, 35276, 43014, 59199, 27481, 46821, 46609, 21118, 51850],
        [20707, 74648, 34984, 48664, 64175, 36014, 61651, 54841, 37915, 69938, 45448, 40327, 71960, 35927, 43565, 64575, 27994, 47845, 46642, 21646, 53533],
        [32503, 76757, 34507, 61474, 64983, 35618, 72712, 55491, 37660, 79943, 45331, 40304, 79247, 35710, 43893, 68532, 27419, 48710, 43747, 21701, 55273],
        [46596, 78156, 33721, 75346, 65743, 34858, 85142, 56031, 37046, 90718, 45391, 39941, 87547, 35181, 43928, 73003, 26537, 49340, 40750, 21579, 56916],
        [58049, 79857, 32515, 90505, 67411, 33561, 97540, 58681, 35735, 102998, 47886, 38596, 98787, 37716, 42531, 84073, 28735, 47902, 52524, 22242, 55522],
        [77716, 81895, 31434, 107193, 69761, 32431, 113531, 60816, 34593, 117797, 50082, 37395, 112463, 39961, 41305, 98805, 29662, 46594, 64272, 23562, 54200],
        [99183, 84926, 30216, 126564, 72830, 31166, 131835, 63791, 33288, 134619, 53148, 36076, 129316, 42359, 39921, 114019, 31599, 45208, 79707, 23802, 52885],
        [120379, 85257, 28766, 143139, 74598, 29705, 147610, 65442, 31815, 149278, 55047, 34547, 143563, 44088, 38336, 128522, 32787, 43541, 94613, 23990, 51186],
        [141486, 85222, 26958, 160815, 75879, 27904, 163774, 67025, 29995, 164891, 56655, 32683, 158596, 45573, 36413, 143982, 33546, 41532, 110693, 23659, 49080],
        [165200, 86083, 24723, 178678, 79110, 25645, 181460, 70083, 27705, 181424, 59984, 30303, 175258, 48605, 33918, 160779, 36213, 38940, 129617, 24275, 46272],
        [185744, 88100, 22537, 195400, 82655, 23433, 197279, 74242, 25337, 197731, 63694, 27850, 190139, 52905, 31290, 177120, 39275, 36099, 146345, 26420, 43473],
        [206634, 90974, 20162, 211353, 87640, 20979, 212518, 79471, 22715, 211207, 69802, 25169, 204149, 58440, 28365, 190007, 44704, 32933, 159977, 29793, 39812],
        [224235, 94767, 17869, 225046, 92831, 18680, 225424, 85069, 20341, 222758, 75980, 22491, 215043, 64660, 25621, 200227, 50529, 29970, 169343, 33946, 36632],
        [238183, 100334, 15531, 236869, 99269, 16317, 235270, 92719, 17749, 232546, 84261, 19668, 223341, 74316, 22321, 210505, 60654, 26122, 178134, 45960, 31614],
        [248202, 109020, 13014, 246365, 108332, 13683, 242919, 103944, 14766, 240722, 96978, 16199, 234193, 88813, 18135, 221033, 79845, 20751, 207639, 62739, 24517],
        [251210, 121587, 10401, 252419, 119870, 10907, 248554, 116792, 11662, 244261, 113013, 12604, 240977, 105875, 13877, 230314, 100177, 15530, 219702, 89406, 17719],
    ]),
    (875, [
        [10, 40544, 38130, 10, 67754, 39473, 29194, 70516, 41133, 44385, 66805, 43256, 59463, 52646, 45869, 60241, 37391, 49285, 34621, 28385, 53597],
        [10, 49300, 39268, 1193, 81250, 40625, 38915, 75637, 42496, 51768, 67631, 44861, 65569, 50543, 47865, 50427, 39936, 51684, 26412, 25109, 56795],
        [10, 62053, 40252, 7423, 92346, 41700, 47894, 79968, 43759, 58935, 69267, 46408, 65810, 50855, 49821, 44531, 39881, 54243, 273, 30978, 59916],
        [10, 79255, 41139, 17250, 103918, 42549, 56230, 85058, 44887, 69032, 69421, 47805, 68794, 51559, 51709, 28208, 44722, 56720, 10, 23199, 63518],
        [10, 100810, 42175, 30814, 111402, 43389, 67373, 87822, 45896, 79748, 70380, 49129, 65782, 54149, 53428, 13323, 48090, 59645, 10, 14237, 66508],
        [4703, 121103, 42532, 50979, 114515, 43966, 80206, 90806, 46687, 88855, 69488, 50220, 66104, 54146, 55210, 10, 49167, 61994, 10, 8194, 71392],
        [18007, 133332, 42593, 71086, 118117, 44018, 97086, 92884, 46750, 102923, 72323, 50442, 67895, 58312, 55556, 10, 54923, 62378, 10, 9732, 73458],
        [36422, 139816, 42323, 96084, 118656, 43609, 116048, 96053, 46404, 117202, 74175, 50130, 89243, 57463, 55348, 3046, 58646, 62379, 10, 16539, 72865],
        [59692, 145111, 41752, 124423, 119896, 43001, 138102, 98569, 45823, 137008, 76351, 49646, 105165, 59690, 54841, 16759, 59978, 62074, 10, 21813, 72791],
        [84828, 160611, 40757, 172787, 130385, 42066, 178274, 110450, 44911, 174607, 86781, 48687, 137199, 67812, 53938, 37452, 67116, 61270, 10, 31038, 71825],
        [123818, 166022, 39697, 208002, 131565, 41089, 209179, 112025, 43935, 202038, 88131, 47763, 160604, 68800, 53133, 59452, 66700, 60592, 10, 37100, 71405],
        [168941, 169031, 38400, 245518, 132076, 40036, 244007, 112348, 42908, 231201, 88567, 46738, 189902, 67989, 52250, 77340, 68292, 59809, 10, 43482, 71123],
        [221673, 170760, 36728, 288296, 136615, 38281, 285553, 114443, 41206, 269267, 90967, 45157, 225234, 69138, 50552, 117695, 63696, 58308, 10, 52052, 69581],
        [278026, 173875, 33313, 327582, 143409, 34746, 314651, 121441, 37522, 288162, 95568, 41193, 229030, 69724, 46383, 83065, 64755, 53815, 10, 5454, 64603],
        [336714, 178978, 30334, 373999, 153246, 31638, 358715, 130083, 34366, 326046, 104011, 37976, 263178, 75811, 42987, 116851, 63470, 50214, 10, 4221, 61384],
        [400797, 184888, 27177, 427755, 163444, 28392, 403334, 145166, 30903, 372053, 118414, 34229, 315888, 90870, 38731, 178728, 77843, 45375, 24578, 19779, 54384],
        [466756, 195871, 23841, 474665, 184368, 24684, 457470, 167417, 26747, 434911, 144487, 29339, 390863, 119500, 32765, 308220, 95647, 37276, 209630, 45288, 45068],
        [480000, 234639, 20540, 480000, 228388, 21336, 480000, 208611, 22800, 480000, 183065, 24704, 480000, 150132, 27160, 435343, 124142, 30417, 348926, 106888, 34860],
        [480000, 285977, 16644, 480000, 280058, 17361, 480000, 265611, 18367, 480000, 247964, 19555, 480000, 224948, 21124, 480000, 195806, 23057, 480000, 159485, 25506],
        [480000, 348989, 12081, 480000, 346907, 12501, 480000, 335075, 13034, 480000, 327123, 13638, 480000, 314979, 14400, 480000, 297980, 15254, 480000, 285451, 16299],
        [480000, 432640, 5860, 480000, 432337, 6401, 480000, 428418, 6297, 480000, 427656, 6415, 480000, 420037, 6684, 480000, 418330, 6590, 480000, 414201, 7013],
    ]),
]


def profile(mode, bp, nr):
    b, table = PROFILES[mode]
    x = min(max((1000*bp-b)/5, 0.), len(table)-1.)
    i = min(int(x), len(table)-2)
    nodes = ((i+1-x)*np.asarray(table[i])+(x-i)*np.asarray(table[i+1])).reshape(-1,3)/100000
    t = np.linspace(0, len(nodes)-1, nr)
    return np.stack([np.interp(t, np.arange(len(nodes)), col) for col in nodes.T],1)


@lru_cache(maxsize=72)
def rays(rp, bp, rmax, level, mult, trial, mode):
    # For the additional directions use rp = bp here, an upper bound on
    # the actual packing radius. The caller splits cells again if needed.
    assert 1 <= mult <= 12
    sector = mode > 0
    lam,y0,y1,scale,ratio,split = trial
    assert 0 < scale <= 2 and 0 <= ratio <= 1 and 0 < split < 1 and 0 < lam < 2
    dv,nth,nr=LEVEL[level]
    end=(RS if sector else 1.224744872)*rp
    assert 0 <= rp < 1 and (rp==0 or end*end > (1.54753600001 if sector else 1.50000000001)*rp*rp)
    v=np.unique(np.r_[np.linspace(0,2,round(2/dv)+1),RHO[RHO<2],VC[VC<2],rp,end,2*rmax,EXRAD])
    c=np.cos(np.linspace(np.pi,0,nth+1))
    c[0],c[-1]=-1.,1.
    assert np.all(np.diff(c)>=2.**-80) and np.all((c==0)|(abs(c)>=2.**-80))
    assert np.all(np.diff(v)>=2.**-80)
    assert v[0]==0 and v[-1]==2 and v[1]>.001 and np.all(np.diff(c)>0)
    v1,v2,ca,cb=v[:-1],v[1:],c[None,:-1],c[None,1:]
    # Positive expressions avoid cancellation on short cells.
    vol=np.outer((v2-v1)*(v2*v2+v1*v2+v1*v1),np.diff(c)/2)
    assert vol.size < 250000
    K,w,E=np.zeros_like(vol),np.zeros_like(vol),0.
    Lin=np.zeros_like(vol)
    rebate=np.zeros_like(vol)
    # Charge both annular losses at sixth-power radial weights.
    # The core charge is used only with the signed estimate.
    signed = mode >= 0 and rp >= .865
    weighted = rp >= .8
    if sector:
        g0 = .06 if rp >= .90 else .105
    elif mode == 0:
        g0 = (.08 if rp >= .89 else .12 if rp >= .875 else .17 if rp >= .85
              else .32 if rp >= .82 else .48)
    else:
        g0 = (.055 if rp >= .90 else .11 if rp >= .88 else .19 if rp >= .86
              else .30 if rp >= .84 else .48 if rp >= .81 else .90)
    assert .001<=g0<=1 and (not signed or weighted)
    core=np.zeros_like(vol)
    if weighted:
        gw=g0+cube(v1*.5)*cube(v1*.5)
    charge=0.
    U=2.
    assert 0.25<=U<=4
    if bp:
        grid=np.linspace(bp,rmax,nr+1)
        assert grid[0]==bp and grid[-1]==rmax and .4<=bp<rmax<=.98 and nr<=200
        xb=1.
        if mode>=0:
            nodes=profile(mode,bp,nr)
        for index,r in enumerate(grid[1:]):
            xa=bp/r+1.e-13
            assert bp<r<=rmax and xa<xb-1.e-7
            e=(1-cube(r))*(1-y0-y1*(r-bp)/(rmax-bp))
            if mode>=0:
                h0,h1,position = nodes[index]
                split = .44
                ratio = h1/(h0+h1)
                e = (1-cube(r))*position
            assert 0<scale<=2 and 0<=ratio<=1 and 0<split<1
            q=cube(r)+e
            z=np.cbrt(q)
            assert e>1.e-6 and .4<z<.9999 and abs(cube(z)-q)<1.e-14
            # Apply the radial dual test at r,t,1. All choices of t and
            # alpha are stored binary64 values, checked for admissibility.
            t=r+split*(1-r)
            assert r < t < 1
            mid=min(cube(t)+e,1.)
            a=np.cbrt(mid)
            assert .4 < a <= 1.00001 and abs(cube(a)-mid)<1.e-14
            u,l=z+1.e-12,z-1.e-12
            au,al=min(1.,a+1.e-12),min(1.,a-1.e-12)
            phi0=(.5*(1-u)*(1-u)*(2+u)/r
                  -(1-ratio)*.5*(1-al)*(1-al)*(2+al)/t-2.e-12)
            s0=(.5*(1-u)*(1+u)/(u*u*r)
                -(1-ratio)*.5*(1-al)*(1+al)/(al*al*t)-2.e-12)
            s1=(.5*(1-l)*(1+l)/(l*l*r)
                -(1-ratio)*.5*(1-au)*(1+au)/(au*au*t)+2.e-12)
            A=((t-r)/(r*t)+ratio*ratio*(1-t)/t)/SAFE
            if mode >= 0:
                alpha=lam*(h0+h1)*(1-r)
                alpha=min(alpha,1.93*mult*(phi0+s0*e)/A)
            else:
                alpha=lam*scale*phi0/A
            gain=phi0+s0*e-alpha*A/(2*mult)-2.e-12
            assert 0 < phi0 < 1 and 0 < s0 <= s1 < 10 and 0 < A < 3
            assert min(alpha,gain,s0)>2.**-40 and (ratio==0 or ratio>2.**-40)
            assert 0 < alpha < 2 and 0 < gain < 3
            factor=(xb-xa)*.5*alpha
            E+=factor*gain
            charge+=factor*alpha*A/2
            wt=(1-ratio)*(t-r)*(2*t+r)/(2*t*t*t*(t*t+t*r+r*r))
            lt=(1-ratio)*(1-t)*(1+t)/(2*t*t*t)
            w1=ratio*.5*(1-r)*(2+r)/(1+r+r*r)
            small=v1[:,None]/(2*r)*SAFE
            medium=v1[:,None]/(2*t)*SAFE
            big=v1[:,None]/2
            outer=v2[:,None]/(2*r)/SAFE
            assert np.all((big<=medium) & (medium<=small) & (small<=outer))
            assert .1<xa<xb<=1 and np.all((big==0)|(big>=1.e-8))

            # The four azimuth searches use the same rectangle, with
            # increasing cutoffs big, medium, small, outer. On it, L <= x*c <= H,
            # and d=(1-x*x)*(1-c*c) <= dmax, before roundoff. A 1e-4
            # cushion more than covers binary64 errors and all threshold
            # pads (even sqrt(1e-12) at a pole). Outside this wider band
            # all four shares round to the same saturated mesh endpoint.
            L = np.minimum(xa*ca, xb*ca)
            H = np.maximum(xa*cb, xb*cb)
            p = np.clip(0.,ca,cb)
            width = np.sqrt((1-xa*xa)*(1-p*p)) + 1.e-4
            full = outer <= L-width
            empty = big >= H+width
            i,j = np.nonzero(~(full|empty))
            lo,hi = ca[0,j],cb[0,j]
            # Saturated cells have zero cover difference. Keep the same
            # order of ring accumulation and the original lookup on the rest.
            kup = full.astype(float)
            kup[i,j] = share_up(small[i,0], xa, xb, lo, hi)
            K += factor*s1*kup
            inner=share_low(outer[i,0], xa, xb, lo, hi)
            if signed:
                # Young's inequality introduces one extra charge per annulus.
                vl=.5*cube(rp)*(1-3*rp/(8*r))
                d1=(1+r)/(2*r*r*(1+r+r*r))
                dt=(t+r)/(2*r*r*t*t*t*(t*t+t*r+r*r))
                w1+=ratio*(1-r)*(1+r+r*r)*d1*d1/(4*U)
                wt+=(1-ratio)*(t-r)*(t*t+t*r+r*r)*dt*dt/(4*U)
                core+=factor*(U*vl)*kup
                klow=full.astype(float)
                klow[i,j]=inner
                rebate+=factor*s0*klow
            if weighted:
                r3,t3=cube(r),cube(t)
                w1*=g0+(2/15)*(1+r3+r3*r3)
                wt*=g0+(2/15)*(t3*t3+t3*r3+r3*r3)
            cover=np.maximum(share_up(big[i,0], xa, xb, lo, hi)-inner,0)
            if ratio < 1:
                shell=np.maximum(share_up(medium[i,0], xa, xb, lo, hi)-inner,0)
                Lin[i,j] += factor*lt*shell
                w[i,j] += factor*wt*shell
            w[i,j] += factor*w1*cover
            xb=xa
    K/=SAFE
    if weighted:
        w=w/gw[:,None]
    Lin/=SAFE
    rebate*=SAFE
    assert np.min(rebate)>=0 and np.max(rebate)<.01
    E*=SAFE
    return v, c, K, w, core, Lin, rebate, E, charge


def row(rp, bp, rmax, level, mult, trial, loheight, mode):
    sector = mode > 0
    assert mode in (-1,0,1,2,3)
    assert mode != 3 or 0 < rp <= bp
    top = bp if mode == 3 else rp
    v,c,K,w,core,Lin,rebate,E,charge = rays(top,bp,rmax,level,mult,trial,mode)
    end=(RS if sector else 1.224744872)*rp
    assert rp == 0 or end**2 > (1.54753600001 if sector else 1.50000000001)*rp**2
    if top != rp:
        coarse_v = v
        v = np.unique(np.r_[v, rp, end])
        idx = np.searchsorted(coarse_v[1:], v[1:])
        assert np.all(coarse_v[idx] <= v[:-1]) and np.all(v[1:] <= coarse_v[idx+1])
        K,w,core,Lin,rebate = (a[idx] for a in (K,w,core,Lin,rebate))
    assert np.all(np.diff(v) >= 2.**-80)
    v1,v2 = v[:-1],v[1:]
    vol = np.outer((v2-v1)*(v2*v2+v1*v2+v1*v1),np.diff(c)/2)
    assert vol.size < 250000
    w = (w + core*(v2<=rp)[:,None])/SAFE
    assert np.all(np.isfinite(K)) and np.all(np.isfinite(w))
    assert np.all(np.isfinite(Lin)) and max(K.max(),w.max(),Lin.max(),E) < .01
    inn,sh=v2<=rp,(v1>=rp)&(v2<=end)
    assert 0 < EXRAD <= 1 and 0 <= EXRATE <= 1.3333*MU and 4 <= EXCAP <= 64
    rate = np.where(inn & (v2<=EXRAD), EXRATE, 0.)
    act = (RHO[None] >= v2[:, None]) / v2[:, None]
    cm = (act * np.einsum("vt,rt->vr", (VC[None] >= v2[:, None]) * 1., COEF)).sum(1) * SAFE
    # Base term plus discontinuous jumps. For an individual share use
    # w=min(vc,rho). At z >= (w/v1)^3 the full capped quadratic is active.
    # At smaller z use zero. Split at all cap and activation levels.
    nv = len(v1)
    rhoid, tid = np.nonzero(SHARE)
    cen = np.minimum(np.maximum(cube(RHO[None, :] / v2[:, None])*SAFE, 1), Z0)
    vst = np.where(v1[:, None]>0,v1[:, None],1.e-20)
    cut = np.minimum(np.maximum(cube(VC[None, :] / vst)/SAFE, 1), Z0)
    top = np.minimum(np.maximum(cube(RHO[None, :] / vst)/SAFE, 1), Z0)
    cuts = np.sort(np.concatenate([cen, cut, top, np.broadcast_to([1.,1+1/EXCAP,1.03125,1.5,2.,3.,4.,Z0],(nv,8))],1),1)
    rcap = cen[:, rhoid]
    zact = np.minimum(cut[:,tid],top[:,rhoid])
    zact[0] = np.where(VC[tid] > 0,Z0,1.)
    tc = (act[:,rhoid] * COEF[rhoid,tid]) * SAFE
    # Evaluate each nonempty density interval for just the rows in which
    # it occurs. Repeated angular K values can share this maximization.
    start = np.empty(K.shape, dtype=bool)
    start[:,0] = True
    start[:,1:] = K[:,1:] != K[:,:-1]
    i = np.nonzero(start)[0]
    k = K[start]
    G = np.zeros_like(k)
    rc2 = (rcap-1)**2
    for a,b in zip(cuts.T,cuts.T[1:]):
        real = b>a
        if not real.any(): continue
        ok = tc * (zact <= a[:,None])
        Ai = (ok*(rcap > a[:,None])).sum(1)
        Di = (ok*(rcap <= a[:,None])*rc2).sum(1)
        u = np.clip(np.cbrt(a),1,2)
        slope = np.where(inn, MU * 4 / 3 * u, 0)
        Di += np.where(inn, slope - MU*(1+u*u*u*u/3), 0)
        j = np.flatnonzero(real[i])
        r = i[j]
        N, A = k[j] - slope[r], Ai[r]
        # On [1,8] the second derivative of z^(4/3) is >= 1/9.
        # Keep the global quadratic remainder after the tangent at u^3.
        curv = np.where(inn[r], MU/18, 0.)
        bend = u[r]**3 - 1
        A = A + curv
        N = N + 2*curv*bend
        shift = curv*bend*bend
        lo,hi = a[r]-1, b[r]-1
        y = np.clip(N / np.maximum(2 * A, 1e-10), lo, hi)
        diff = N-2*A*y
        val = A*y*y + np.where(diff>=0,diff*hi,diff*lo) - Di[r] - shift
        G[j] = np.maximum(G[j], val)
        # Charge eta*[x-EXCAP*x^2]_+ by the larger of the two upper bounds.
        A = A + EXCAP*rate[r]
        N = N + rate[r]
        y = np.clip(N / np.maximum(2 * A, 1e-10), lo, hi)
        diff = N-2*A*y
        val = A*y*y + np.where(diff>=0,diff*hi,diff*lo) - Di[r] - shift
        G[j] = np.maximum(G[j], val)
    G = G[np.cumsum(start).reshape(K.shape)-1]


    # z < 1: psi = 1 - z

    def low_part(w,Lin,R=0.):
        # Upper bound of l*psi-q*psi^2 on 0 <= psi <= 1.
        def opt(q,l):
            y=np.clip(l/(2*np.maximum(q,1.e-9)),0,1)
            return np.where(q>0,q*y*y+np.maximum(l-2*q*y,0),l-q)
        q=cm[:,None]-w
        Q=q+2*MU/9
        L=Lin+4*MU/3-R
        # Both zero and eta*(psi-(EXCAP+4/3)*psi^2) bound the gain below.
        eta = rate[:,None]
        H = np.minimum(opt(Q,np.maximum(0.,L)),
              opt(Q-(EXCAP+4/3)*eta,np.maximum(0.,L-eta)))
        # A fractional combination of the two one-sided gains, with
        # cubic remainders on the density term and on the transfer.
        # Choose alpha in [0,eta] from the crossing of the quadratics.
        C0 = EXCAP + 4/3
        alpha = np.clip(2*Q/C0 - L, 0., eta)
        assert np.all(alpha >= 0) and np.all(alpha <= eta)
        L0 = L-alpha
        Q0 = Q-C0*alpha
        J = 4*MU/81 + (EXCAP/3 + 2/9)*alpha
        y = np.clip(np.maximum(L0,0.)/np.maximum(2*Q0,1.e-9),0.,1.)
        assert np.all(y>=0) and np.all(y<=1.)
        H = np.minimum(H, opt(Q0+2*y*J,np.maximum(0.,L0+y*y*J)))
        rest=opt(q,Lin)
        return np.where(inn[:,None], H, np.where(sh[:,None], np.maximum(MU*(np.asarray(weight).reshape(-1,1)-1)+H,rest),rest))

    weight, plain = shell_weights(rp,v2,sh,vol,G,w,cm)
    credits = [Fr(0) if h == 1 else power_pack(rp,v2,sh,weight,h,lim) - plain
               for h,lim in loheight]
    pack=float(plain)-EXRATE/(4*EXCAP)*max(0,cube(EXRAD)-cube(rp))
    n = -pack + (vol * low_part(np.zeros_like(w),0.)).sum() / SAFE + 2.e-10

    Phi = E + pack - (vol * np.maximum(G, low_part(w,Lin,rebate*inn[:,None]))).sum() / SAFE - 2.e-10
    Kv = K.max(1)
    assert np.isfinite(Phi) and np.isfinite(n) and np.isfinite(Kv).all()
    assert Fr(170997,100000)**3 < 5
    Ks = np.where(inn, np.maximum(Kv - MU*4/3*1.70997 + 1.e-14, 0), Kv)
    return Phi, n, v, Kv, Ks, credits, charge / SAFE + 1.e-12




# ------------------------------------------------------------------ part 4: spikes (README 9)
HB = .01
NB = 200
SDN, SUP = 1 - 2.**-28, 1 + 2.**-28


def to_bins(v, f):
    """Upper bound on exact decimal bins, retaining even sub-ulp intersections."""
    out = np.zeros(NB)
    assert len(v) == len(f) + 1 and v[0] == 0 and v[-1] >= 2
    for a, b, x in zip(v[:-1], v[1:], f):
        assert 0 <= x <= 1 and a < b and (b <= 2 or x == 0 or a < 2)
        if x > 0:
            s, t = float(a).as_integer_ratio()
            i = (100 * s) // t
            s, t = float(b).as_integer_ratio()
            j = -((-100 * s) // t)
            out[i:j] = np.maximum(out[i:j], max(x, 1e-20))
    return out


class Spike:
    """Cellwise bound with a shared budget from the two row estimates."""
    def __init__(self, nt, na, nd, nx, nz):
        from fractions import Fraction as Q
        t = np.linspace(Z0 ** (-1/3) * (1 + 1e-10), .95, nt + 1)
        a = np.linspace(.2, TAU - 1e-11, na + 1)
        t1, t2, a1, a2 = t[:-1], t[1:], a[:-1], a[1:]
        assert Q(float(t[0])) ** 3 * Q(float(Z0)) >= 1
        assert Q(float(a[-1])) <= TAU_EXACT
        assert .4 < t[0] < t[-1] <= 1 and .1 < a[0] < a[-1] < .75
        assert 1 < Z0 <= 10 and 1 <= DBALL <= 8
        assert 0 < nt <= 512 and 0 < na <= 512 and 0 < nd*nx <= 65536
        assert np.all((RHO > .1) & (RHO < 10)) and np.all((COEF >= 0) & (COEF <= 1))
        assert COEF.size <= 4096
        self.t1, self.a2 = t1, a2
        # Exact one-dimensional antiderivatives before conversion to binary64.
        def integral(grid, primitive):
            out = [primitive(Q(float(x))) for x in grid]
            return np.array([float(b - a) for a, b in zip(out, out[1:])])
        D = Q(float(DBALL)) ** 3
        self.A = SDN * np.outer(integral(t, lambda x: -1/(4*D*x**4)),
                                integral(a, lambda x: x**4/8 - x**8/16))
        self.B = SUP * np.outer(integral(t, lambda x: -1/(7*D*x**7)),
                                integral(a, lambda x: x/2 - x**5/10))
        # O is convex in each reciprocal radius. Integrate its two
        # endpoint chords. The a-weight uses a polynomial upper bound on
        # the high-end weight. The theta-weights use exact moments.
        def pairs(grid):
            nodes = [Q(float(x)) for x in grid]
            return zip(nodes, nodes[1:])
        def aweights(l, h):
            assert 0 < h-l < l
            def moment(k):
                return ((h**(k+1)-l**(k+1))/(k+1)-(h**(k+5)-l**(k+5))/(k+5))/2
            # alpha=(a-l)/(h-l); lambda=alpha*(1+(h-a)/l)
            w = ((l+h)*(moment(1)-l*moment(0)) - (moment(2)-l*moment(1))) / (l*(h-l)*moment(0))
            assert 0 < w < 1
            return float(1-w), float(w)
        def tweights(l, h):
            def moment(k):
                return (l**(1-k)-h**(1-k))/(k-1)
            def split(k):
                w = h*(moment(k)-l*moment(k+1))/(h-l)
                assert 0 < w < moment(k)
                return float((moment(k)-w)/moment(8)), float(w/moment(8))
            return split(5)+split(8)
        al, ah = np.array([aweights(l,h) for l,h in pairs(a)]).T
        tl5, th5, tl8, th8 = np.array([tweights(l,h) for l,h in pairs(t)]).T
        assert all(np.all((a0>=2.**-30)&(a0<=2)) for a0 in (al,ah,tl5,th5,tl8,th8))
        R = np.outer(t, a)
        d = np.linspace(0, 2 * R.max() * SUP, nd + 1)
        q = np.minimum(2., d / R[..., None] * SDN)
        ov = ((2-q)*(2-q)*(4+q)) * (SUP/16)
        self.ov = (ov[:,:-1] * al[None,:,None] + ov[:,1:] * ah[None,:,None]) * SUP
        self.z = 1 + (Z0 - 1) * (np.arange(nz + 1) / nz) ** 1.5
        self.z[0], self.z[-1] = 1., Z0
        self.fl = np.minimum(tl5[:,None] * self.z[1:], tl8[:,None]) * SUP
        self.fh = np.minimum(th5[:,None] * self.z[1:], th8[:,None]) * SUP
        x = np.linspace(-1, 1, nx + 1)
        assert Q(float(d[-1])) >= 2*Q(float(a[-1]))*Q(float(t[-1]))
        assert d[0] == 0 and d[-1] < 2 and x[0] == -1 and x[-1] == 1
        assert all(np.diff(grid).min() > 1e-9 for grid in (t,a,d,x,self.z))
        self.d1, self.d2, self.x1, self.x2 = d[:-1,None], d[1:,None], x[None,:-1], x[None,1:]
        # Integrals of the two linear functions against 3*d^2 dd dx/2.
        b, h = self.d1, self.d2 - self.d1
        area = h * (self.x2 - self.x1) * (SUP/2)
        self.w1 = area * (1.5*b*b + b*h + .25*h*h)
        self.w2 = area * (1.5*b*b + 2*b*h + .75*h*h)

        # The pair table and grids are fixed for the entire run.
        self.geometry = {}

    def _prepare(self, va, vb):
        d1,d2,x1,x2 = self.d1,self.d2,self.x1,self.x2
        va, vb = max(va - 1e-6, 0.), vb + 1e-6
        # Extremal squared distances on a box. The minimum meets a lower face.
        def dist2(r, d, x):
            return r*r + d*d + 2*r*d*x
        min2 = np.minimum(dist2(va, np.clip(-va*x1, d1, d2), x1),
                          dist2(np.clip(-d1*x1, va, vb), d1, x1))
        max2 = np.maximum.reduce([dist2(r, d, x2) for r in (va,vb) for d in (d1,d2)])
        lo = np.sqrt(np.maximum(min2 - 1e-11, 0)) * SDN
        hi = np.sqrt(max2 + 1e-11) * SUP
        # First keep every weight with vc <= lo.
        coeff = np.where(COEF >= 1e-20, COEF, 0.)
        co = np.einsum("dxt,rt->dxr", (VC <= lo[...,None]) * 1., coeff)
        co *= (RHO >= hi[...,None]) / hi[...,None] * SDN
        r = RHO / hi[...,None]
        cap = (r*r*r*SDN)[...,None]
        y = np.maximum(np.minimum(self.z[:-1],cap) - 1, 0)
        T = np.einsum("dxr,dxrz->dxz", co, y*y) * SDN
        del y
        # A disjoint extra credit: at z*lo^3 >= rho^3, even the
        # largest switch is passed and the quadratic is fully capped.
        extra = np.einsum("dxt,rt->dxr", (VC > lo[...,None]) * 1., coeff)
        extra *= np.maximum(np.minimum(cap[...,0],Z0)-1,0)**2 / hi[...,None] * SDN
        mask = (lo*lo*lo)[...,None,None]*self.z[:-1] >= (RHO*RHO*RHO)[:,None]*SUP
        T = (T + np.einsum("dxr,dxrz->dxz", extra, mask)) * SDN
        del mask
        i, j = np.floor((lo - 1e-6) / HB).astype(int), np.floor((hi + 1e-6) / HB).astype(int)
        assert np.all(T[...,0]==0)
        return vb, T, i, j

    def cert(self, n, P, va, vb, Kbin, iters=50):
        """Any admissible multipliers certify a bound. The iteration searches for good ones."""
        # Reuse the same outward bounds for unsplit distance intervals.
        key = (va, vb)
        if key in self.geometry:
            vb, T, i, j = self.geometry[key]
        else:
            vb, T, i, j = self._prepare(va, vb)
            if key[1] - key[0] > .0999 or len(self.geometry)<32:
                self.geometry[key] = (vb, T, i, j)
        pad = np.concatenate([Kbin, np.zeros(j.max() + 2)])
        Km = np.max([pad[np.minimum(np.maximum(i,0) + k, j)] for k in range(int((j-i).max())+2)],0)
        Tex = np.maximum(T - Km[...,None] * (self.z[1:] - 1) * SUP, 0) * SDN
        # Keep an inscribed spherical segment of the possible centres.
        # The negative part still uses the full intersection kernel.
        R = vb / self.t1[:,None] + 1e-10
        a = self.a2[None]
        g = DBALL*DBALL - R*R - a*a - 1e-10
        ok = g >= 0
        c = np.clip(g / (2*R*a) * SDN, 0, 1)
        frac = ((1+c)*(1+c)*(2-c)) * (SDN/4)
        A, B = self.A * ok * frac * SDN, self.B * ok
        p = np.minimum(1, P / (self.a2*self.a2*self.a2) * SDN)[None] * ok
        q, s, best = np.minimum(p, .3) * np.clip(2*frac-1,0,1), .5, 0.
        for it in range(iters):
            assert np.all((q >= 0) & (q <= p)) and 1e-6 <= s <= 1e6
            q = np.where(q >= 1e-20, q, 0.)
            def contract(ov,f):
                return np.einsum("td,tz->dz", np.einsum("ta,tad->td", 2*q*B, ov), f)
            F = (contract(self.ov[:-1],self.fl) + contract(self.ov[1:],self.fh)) * SUP
            debit = (s*T + Tex)*SDN
            H1, H2 = F[:-1,None,:] - debit, F[1:,None,:] - debit
            k1, k2 = H1.argmax(2), H2.argmax(2)
            loss = (self.w1 * np.take_along_axis(H1,k1[...,None],2)[...,0] +
                    self.w2 * np.take_along_axis(H2,k2[...,None],2)[...,0]).sum()
            paid = (A*q*(2-q)).sum() * SDN
            best = max(best, paid - (loss + s*n)*SUP)
            if best > 1.033 * n:
                break
            # The following update does not enter the certificate.
            def selected(ov,f):
                h1 = np.einsum("dx,tdx->td", self.w1, f[:,k1])
                h2 = np.einsum("dx,tdx->td", self.w2, f[:,k2])
                return np.einsum("td,tad->ta", h1, ov[...,:-1]) + np.einsum("td,tad->ta", h2, ov[...,1:])
            fill = selected(self.ov[:-1],self.fl) + selected(self.ov[1:],self.fh)
            used = (self.w1 * np.take_along_axis(T,k1[...,None],2)[...,0] +
                    self.w2 * np.take_along_axis(T,k2[...,None],2)[...,0]).sum()
            step = .4 * .97 ** it
            q = np.clip(q + step * (1 - q - fill * B / np.maximum(A,1e-300)), 0, p)
            s = np.clip(s * np.exp(np.clip(step*(used/n - 1),-.6,.6)), 1e-6, 1e6)
        return best / n * SDN




def spikes(n, Kb, Ks, coarse, fine, reserve=0.):
    """Each nonzero bin is tested with P <= (n+reserve)/max K^s."""
    assert 1e-20 <= n <= 1 and 0 <= reserve <= 1
    assert all(len(b) == NB and np.all((b >= 0) & (b <= 1)) for b in (Kb,Ks))
    reserve = reserve if reserve >= 1e-20 else 0.
    worst, count, bad = 9., 0, 0
    todo = [(i, i + 10) for i in range(0, NB, 10)]
    while todo:
        i, j = todo.pop()
        k = Ks[i:j].max()
        if k == 0:
            continue
        P = (n + reserve) / max(k,1e-20) * SDN
        r = coarse.cert(n, P, i * HB, j * HB, Kb)
        if not r >= 1.01 and j - i > 2:
            h = (i + j) // 2
            todo += [(i, h), (h, j)]
            continue
        if not r >= 1.01:
            r = fine.cert(n, P, i * HB, j * HB, Kb)
        if not r >= 1.01 and j - i > 1:
            todo += [(i, i + 1), (i + 1, j)]
            continue
        count += 1
        assert np.isfinite(r)
        worst = min(worst, r)
        bad += Fr(float(r)) < Fr(1001,1000)
    return worst, count, bad


# ------------------------------------------------------------------ part 5: lower end (README 10)
def lower_end():
    """BCC Ewald lower endpoint by outward dyadic arithmetic, §10."""
    from math import isqrt
    digits, bits, cutoff = 360, 1280, 800
    S = 1 << bits

    def up(p, q):
        return -(-p // q)

    def atan_bound(k):
        # Alternating series, even number of terms, then add the next for upper.
        lo = hi = 0
        power = k
        for j in range(320):
            d = power * (2*j + 1)
            term = -S if j % 2 else S
            lo += term // d
            hi += up(term, d)
            power *= k * k
        return lo, hi + up(S, 641 * power)

    l5, h5 = atan_bound(5)
    l239, h239 = atan_bound(239)
    pl, ph = 16*l5 - 4*h239, 16*h5 - 4*l239
    al, ah = S, 2*S
    while ah - al > 1:
        m = (al + ah) // 2
        if m**3 <= 2*S**3:
            al = m
        else:
            ah = m
    assert 10*pl > 31*S and 4*al > 5*S and 10*ah < 13*S

    def pos_exp(x, upper):
        # Input and output scaled by S. Bound exp(x/S) in the requested direction.
        assert 0 < x <= 2048*S
        v = up(x, 2048) if upper else x // 2048
        term = total = S
        for j in range(1, 201):
            if upper:
                term = up(v * term, j*S)
            else:
                term = ((v * term) >> bits) // j
            total += term
        if upper:
            total += term
        for _ in range(11):
            total = up(total * total, S) if upper else (total * total) >> bits
        return total

    direct = [0] * (cutoff + 1)
    dual = [0] * (cutoff + 1)
    for i in range(isqrt(cutoff) + 1):
        for j in range(isqrt(cutoff - i*i) + 1):
            for k in range(isqrt(cutoff - i*i - j*j) + 1):
                n = i*i + j*j + k*k
                if n == 0:
                    continue
                m = 1 << ((i > 0) + (j > 0) + (k > 0))
                if i % 2 == j % 2 == k % 2:
                    direct[n] += m
                if (i+j+k) % 2 == 0:
                    dual[n] += m
    upper_sum = 0
    for n in range(1, cutoff + 1):
        if direct[n]:
            # x=pi R^2, R=(2^(1/3)/2) sqrt(n). Lower-bound the positive
            # series for erf(sqrt(x))/R by Horner recursion downwards.
            r = isqrt((al * al * n) // 4)
            xl = (pl * al**2 * n) // (4*S*S)
            xh = up(ph * ah**2 * n, 4*S*S)
            h = S
            for j in range(2800, 0, -1):
                h = S + ((h * (2*xl)) >> bits) // (2*j+1)
            term = up(S*S, r) - (2*h*S) // pos_exp(xh, True)
            assert term >= 0
            upper_sum += direct[n] * term
        if dual[n]:
            x = (pl * n * S*S) // (ah**2)
            upper_sum += dual[n] * up(S**3, x * pos_exp(x, False))

    first = cutoff + 1
    tail = up(108 * first**2 * S, 3**first)
    lower = ((3*S - upper_sum - tail) * 10**digits) // (2*S)
    check("BCC Ewald sum with outward dyadic bounds", lower > 14442 * 10**(digits-4))
    t = str(lower)
    return t[0] + "." + t[1:]


def upper_end():
    """Machin upper bound and upward rounding of the cube root."""
    def atan_sum(k, n):
        return sum(Fr((-1)**j, (2*j+1) * k**(2*j+1)) for j in range(n))
    pi_hi = 16*atan_sum(5, 41) - 4*atan_sum(239, 40)
    scale = 10**30
    t = (scale*(Fr(9, 10)-Fr(DELTA_STR)))**3 * (4*pi_hi/3)
    lo, hi = scale, 2*scale
    assert lo**3 < t < hi**3
    while hi - lo > 1:
        m = (lo+hi) // 2
        if m**3 < t:
            lo = m
        else:
            hi = m
    digits = str(hi)
    return digits[0] + "." + digits[1:]

# Outer cutoff and trial data used on the final one-sector rows.
LEGACY = [
    (0.813, (0.84, 0, (0.776, 0.48800000000000004, 0.223, 1.0, 1.0, 0.5))),
    (0.8125, (0.835, 0, (0.751, 0.48800000000000004, 0.246, 1.0, 1.0, 0.5))),
    (0.8115, (0.835, 0, (0.746, 0.48800000000000004, 0.243, 1.0, 1.0, 0.5))),
    (0.81, (0.835, 0, (0.736, 0.48800000000000004, 0.238, 1.0, 1.0, 0.5))),
    (0.808, (0.84, 0, (0.481, 0.687, -0.074, 1.0, 1.0, 0.5))),
    (0.805, (0.835, 0, (0.468, 0.653, 0.036, 1.0, 1.0, 0.5))),
    (0.8025, (0.83, 0, (0.449, 0.642, 0.079, 1.0, 1.0, 0.5))),
    (0.7985, (0.83, 0, (0.434, 0.631, 0.081, 1.0, 1.0, 0.5))),
    (0.7945, (0.825, 0, (0.412, 0.623, 0.11, 1.0, 1.0, 0.5))),
    (0.7915, (0.82, 0, (0.393, 0.623, 0.121, 1.0, 1.0, 0.5))),
    (0.7865, (0.82, 0, (0.379, 0.618, 0.112, 1.0, 1.0, 0.5))),
    (0.7805, (0.815, 0, (0.357, 0.615, 0.123, 1.0, 1.0, 0.5))),
    (0.7725, (0.81, 0, (0.332, 0.612, 0.126, 1.0, 1.0, 0.5))),
    (0.77, (0.8, 0, (0.295, 0.62, 0.141, 1.0, 1.0, 0.5))),
    (0.767, (0.8, 0, (0.284, 0.731, -0.11, 1.0, 1.0, 0.5))),
    (0.762, (0.795, 0, (0.271, 0.6940000000000001, 0, 1.0, 1.0, 0.5))),
    (0.754, (0.795, 0, (0.251, 0.66, 0.05, 1.0, 1.0, 0.5))),
    (0.744, (0.785, 0, (0.223, 0.647, 0.109, 1.0, 1.0, 0.5))),
    (0.729, (0.79, 0, (0.191, 0.627, 0.099, 1.0, 1.0, 0.5))),
    (0.709, (0.765, 0, (0.153, 0.671, 0.095, 1.0, 1.0, 0.5))),
    (0.701, (0.76, 0, (0.114, 0.66, 0.106, 1.0, 1.0, 0.5))),
    (0.7, (0.75, 0, (0.101, 0.663, 0.129, 1.0, 1.0, 0.5))),
    (0.65, (0.75, 0, (0.1, 0.7040000000000001, 0.046, 1.0, 1.0, 0.5))),
    (0.55, (0.71, 0, (0.075, 0.6930000000000001, 0.061, 1.0, 1.0, 0.5))),
    (0.45, (0.585, 0, (0.105, 0.6980000000000001, 0.056, 1.0, 1.0, 0.5))),
    (0, (0.55, 0, (0.008, 0.77, 0, 1.0, 1.0, 0.5))),
]


def stop(bp):
    return min(.98, .97+.55*(bp-.93), bp/.944)


def schedule(rp, bp, steps):
    # Each entry specifies a height and a required number of axes.
    # On reaching it every previous count test has failed.
    rem, previous, limit = [], Fr(1), 1
    for proposal, k in steps:
        dist = ceil(1000*(rp*(1+1.14*proposal/10000)+2.e-13))/1000
        h = 1 + Fr(min(280, int(10000*(dist/rp-1)/1.14-1.e-8)), 10000)
        assert previous < h <= Fr(257,250) and 2 <= k <= 12
        assert Fr(dist) >= Fr(rp)*(1+Fr(57,50)*(h-1))
        for x in (bp, dist):
            assert 0 < x < stop(x) < 1
            assert 4*(Fr(x)/Fr(stop(x)))**2 >= 3+20*(h-1)
        rem.append((dist, k, (previous, limit)))
        previous, limit = h, k-1
    return rem, (previous, limit)


def directions(rp, bp, plan):
    # See sections 7-9. A direction stores the principal bound (without
    # the packing increment), a price per unit of the dual weight, and
    # the data for the spike test.
    records, targets = [], []

    def trial(lam):
        return lam, 0., 0., 1., 1., .5

    def evaluate(mode, x, level, t, mult, rmax, heights):
        phi, offset, v, K, Ks, credits, charge = row(rp,x,rmax,level,mult,t,heights,mode)
        assert abs(phi) < .001 and abs(offset) < .001 and 0 < charge < .01
        price = Fr(float(charge))
        base = Fr(float(phi))
        j = len(records)
        records.append([Fr(float(offset)), to_bins(v,K), to_bins(v,Ks), [], []])
        return [(base+c+price/mult, price, j, c) for c in credits]

    def use(terms):
        # Each term is (weight, price line). Split off the same slack
        # from every participating axis, leaving the weighted target.
        assert sum(w for w,_ in terms) == 1 and all(w > 0 for w,_ in terms)
        value = sum(w*(a-w*c) for w,(a,c,_,_) in terms)
        slack = max(Fr(), value-Fr(DELTA_STR)*Fr(1002,1000))
        targets.append(value)
        for w,(a,c,j,bump) in terms:
            goal = a-w*c-bump-slack
            records[j][3].append(goal)
            records[j][4].append(slack)

    def single(item):
        use([(Fr(1),item)])

    if bp == 0:
        assert 0 < rp < 1 and plan is None
        single(evaluate(-1,0.,0,trial(1.),1,0.,[(1,1)])[0])
    elif len(plan) == 2:
        level, lam = plan
        top = bp+(.059 if bp >= .865 else .042)
        single(evaluate(0,bp,level,trial(lam),1,top,[(1,1)])[0])
    elif len(plan) == 3:
        top, level, t = plan
        single(evaluate(-1,bp,level,t,1,top,[(1,1)])[0])
    else:
        levels, scales, steps, far_m = plan
        assert 0 < rp < bp < .97
        rem, last = schedule(rp,bp,steps)
        single(evaluate(1,bp,levels[0],trial(scales[0]),1,.97,[last])[0])
        m = 6
        near = evaluate(2,bp,levels[1],trial(scales[1]),m,stop(bp),[p for _,_,p in rem])
        for (x,k,p),y in zip(rem,near,strict=True):
            z, = evaluate(3,x,levels[2],trial(scales[2]),far_m,stop(x),[p])
            # Maximize s(A-sc)+(1-s)(B-(1-s)d/(k-1)) on the indicated interval.
            A,c = y[:2]
            B,d = z[:2]
            s = (A-B+2*d/(k-1))/(2*c+2*d/(k-1))
            s = max(Fr(1,m), min(1-Fr(k-1,far_m),s))
            t = (1-s)/(k-1)
            assert s >= Fr(1,m) and t >= Fr(1,far_m)
            use([(s,y)]+[(t,z)]*(k-1))
    return targets, records


def group_test(records, coarse, fine):
    # Increase n, K and K^s and lower the reserve to share one certificate.
    request = max(off+max(goals) for off,K,Ks,goals,slacks in records)
    if request <= 0:
        return 9., 0, 0
    available = min(min(slacks) for off,K,Ks,goals,slacks in records)
    n = float(request)+1.e-14
    reserve = max(0.,float(available)-1.e-14)
    assert Fr(n)>=request and 0<=Fr(reserve)<=available
    K = np.maximum.reduce([x[1] for x in records])
    Ks = np.maximum.reduce([x[2] for x in records])
    return spikes(n,K,Ks,coarse,fine,reserve)


# Lower distance endpoints. See sections 5 and 7.
# A two-entry plan gives (level, amplitude scale). Four entries give
# (levels, amplitude scales, list of (height proposal, count), extra multiplier).
ROWS = [
    (0.957, None),
    (0.955, ((0, 3, 0), (1.0, 1.0, 1.0), [(80, 3), (165, 3)], 12)),
    (0.953, ((0, 3, 0), (1.0, 1.0, 1.0), [(80, 3), (165, 3)], 12)),
    (0.951, ((0, 3, 0), (1.0, 1.0, 1.0), [(50, 3), (105, 3), (165, 3)], 12)),
    (0.949, ((3, 3, 0), (1.0, 1.0, 1.0), [(50, 3), (105, 3), (165, 3)], 12)),
    (0.947, ((3, 3, 0), (1.0, 1.0, 1.0), [(45, 4), (95, 4), (150, 4), (202, 4)], 12)),
    (0.945, ((3, 3, 0), (1.0, 1.0, 1.0), [(45, 4), (95, 4), (150, 4), (202, 4)], 12)),
    (0.9438, ((3, 3, 0), (1.0, 1.0, 1.0), [(45, 4), (95, 4), (150, 4), (202, 4)], 12)),
    (0.9426, ((3, 3, 0), (1.0, 1.0, 1.0), [(45, 4), (95, 4), (150, 4), (202, 4)], 12)),
    (0.9414, ((3, 3, 0), (1.0, 1.0, 1.0), [(34, 4), (71, 4), (104, 4), (139, 4), (179, 4), (219, 4)], 12)),
    (0.9402, ((3, 3, 0), (1.0, 1.0, 1.0), [(63, 5), (110, 5), (138, 4), (166, 3)], 12)),
    (0.94, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (102, 5), (130, 4), (177, 4)], 12)),
    (0.939, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 5), (112, 5), (140, 4), (168, 3)], 12)),
    (0.938, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (102, 5), (121, 4), (168, 5), (196, 4)], 12)),
    (0.937, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (93, 5), (112, 4), (140, 4), (168, 4), (187, 3)], 12)),
    (0.936, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (93, 5), (121, 5), (131, 4), (168, 5), (178, 4), (215, 4)], 12)),
    (0.935, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (93, 5), (121, 5), (140, 5), (159, 5), (178, 5), (187, 4), (225, 4)], 12)),
    (0.934, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (93, 5), (122, 5), (131, 4), (150, 4), (169, 4), (197, 4), (206, 3)], 12)),
    (0.933, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (94, 5), (103, 4), (122, 4), (141, 4), (159, 4), (178, 4), (197, 4), (206, 3), (216, 3)], 12)),
    (0.932, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (94, 5), (103, 4), (122, 4), (131, 4), (141, 4), (150, 4), (160, 4), (178, 4), (197, 4), (216, 4), (225, 3)], 12)),
    (0.931, ((3, 3, 0), (1.0, 1.0, 1.0), [(65, 6), (94, 5), (103, 4), (122, 4), (131, 4), (141, 4), (150, 4), (160, 4), (169, 4), (179, 4), (197, 4), (216, 4), (226, 3)], 12)),
    (0.93, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 6), (94, 5), (103, 4), (113, 4), (122, 4), (132, 4), (141, 4), (150, 4), (160, 4), (169, 4), (179, 4), (188, 4), (198, 4), (216, 4), (235, 4), (245, 3)], 12)),
    (0.929, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 6), (94, 5), (103, 4), (122, 4), (132, 4), (141, 4), (151, 4), (160, 4), (169, 4), (179, 4), (188, 4), (198, 4), (207, 4), (217, 4), (236, 4), (245, 3)], 12)),
    (0.928, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 6), (103, 5), (113, 4), (122, 4), (132, 4), (141, 4), (151, 4), (160, 4), (170, 4), (179, 4), (189, 4), (198, 4), (207, 4), (217, 4), (226, 4), (245, 4), (255, 3)], 12)),
    (0.927, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 6), (104, 5), (113, 4), (132, 4), (141, 4), (151, 4), (160, 4), (170, 4), (179, 4), (189, 4), (198, 4), (208, 4), (217, 4), (227, 4), (246, 4), (255, 3)], 12)),
    (0.926, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 5), (104, 5), (113, 4), (132, 4), (142, 4), (151, 4), (161, 4), (170, 4), (179, 4), (189, 4), (198, 4), (208, 4), (217, 4), (227, 4), (236, 4), (255, 4), (265, 3)], 12)),
    (0.925, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 5), (104, 5), (113, 4), (132, 4), (142, 4), (151, 4), (161, 4), (170, 4), (180, 4), (189, 4), (199, 4), (208, 4), (218, 4), (227, 4), (237, 4), (256, 4), (280, 4)], 12)),
    (0.924, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 5), (113, 5), (123, 4), (142, 4), (151, 4), (161, 4), (170, 4), (180, 4), (189, 4), (199, 4), (208, 4), (218, 4), (227, 4), (237, 4), (256, 4), (280, 4)], 12)),
    (0.923, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 5), (114, 5), (123, 4), (142, 4), (161, 4), (171, 4), (180, 4), (190, 4), (199, 4), (209, 4), (218, 4), (228, 4), (247, 4), (266, 4), (275, 3)], 12)),
    (0.922, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 4), (123, 5), (133, 4), (152, 4), (171, 4), (190, 4), (199, 4), (209, 4), (218, 4), (228, 4), (247, 4), (266, 4), (275, 3)], 12)),
    (0.921, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 4), (123, 5), (152, 5), (161, 4), (180, 4), (200, 4), (219, 4), (228, 4), (247, 4), (266, 4), (276, 3)], 12)),
    (0.92, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 4), (114, 4), (162, 5), (171, 4), (190, 4), (209, 4), (228, 4), (247, 4), (266, 4), (276, 3)], 12)),
    (0.919, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 4), (133, 5), (171, 5), (181, 4), (200, 4), (219, 4), (238, 4), (257, 4), (267, 3)], 12)),
    (0.918, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 4), (124, 4), (162, 4), (191, 4), (210, 4), (229, 4), (257, 4), (267, 3)], 12)),
    (0.917, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 4), (124, 4), (162, 4), (191, 4), (220, 4), (229, 3), (267, 3)], 12)),
    (0.916, ((3, 3, 0), (1.0, 1.0, 1.0), [(67, 4), (124, 4), (181, 5), (201, 4), (229, 4), (239, 3), (268, 3)], 12)),
    (0.915, ((3, 3, 0), (1.0, 1.0, 1.0), [(67, 4), (134, 4), (182, 4), (220, 4), (230, 3), (268, 3)], 12)),
    (0.9137, ((3, 3, 0), (1.0, 1.0, 1.0), [(60, 4), (127, 4), (175, 4), (214, 4), (252, 4), (271, 3)], 12)),
    (0.9124, ((3, 3, 0), (1.0, 1.0, 1.0), [(63, 4), (130, 4), (178, 4), (217, 4), (255, 4), (274, 3)], 12)),
    (0.9111, ((3, 3, 0), (1.0, 1.0, 1.0), [(66, 4), (133, 4), (191, 4), (239, 4), (268, 3)], 12)),
    (0.9098, ((3, 3, 0), (1.0, 1.0, 1.0), [(59, 3), (127, 4), (185, 4), (233, 4), (262, 3)], 12)),
    (0.9085, ((3, 3, 0), (1.0, 1.0, 1.0), [(30, 4), (60, 4), (90, 4), (120, 4), (150, 4), (180, 4), (210, 4), (240, 4), (275, 4)], 12)),
    (0.9072, ((3, 3, 0), (1.0, 1.0, 1.0), [(30, 4), (60, 4), (90, 4), (120, 4), (150, 4), (180, 4), (210, 4), (240, 4), (275, 4)], 12)),
    (0.907, ((3, 3, 0), (1.0, 1.0, 1.0), [(30, 4), (60, 4), (90, 4), (120, 4), (150, 4), (180, 4), (210, 4), (240, 4), (275, 4)], 12)),
    (0.905, ((3, 3, 0), (1.0, 0.95, 0.94), [(30, 4), (60, 4), (90, 4), (120, 4), (150, 4), (180, 4), (210, 4), (240, 4), (275, 4)], 12)),
    (0.903, ((3, 3, 0), (1.0, 0.95, 0.94), [(50, 3), (100, 3), (150, 3), (200, 3), (250, 3)], 12)),
    (0.901, ((3, 3, 0), (1.0, 0.95, 0.94), [(50, 3), (100, 3), (150, 3), (200, 3), (250, 3)], 12)),
    (0.899, ((3, 3, 0), (1.0, 0.88, 0.87), [(50, 3), (100, 3), (150, 3), (200, 3), (250, 3)], 12)),
    (0.897, ((3, 3, 0), (1.0, 0.88, 0.87), [(50, 3), (100, 3), (150, 3), (200, 3), (250, 3)], 12)),
    (0.895, ((3, 3, 0), (1.0, 0.88, 0.87), [(50, 3), (100, 3), (150, 3), (200, 3), (250, 3)], 12)),
    (0.893, ((3, 3, 0), (0.95, 0.83, 0.8), [(65, 3), (125, 3), (195, 3)], 12)),
    (0.891, ((3, 3, 0), (0.95, 0.83, 0.8), [(65, 3), (125, 3), (195, 3)], 12)),
    (0.889, ((3, 3, 0), (0.95, 0.83, 0.8), [(65, 3), (125, 3), (195, 3)], 12)),
    (0.887, ((3, 3, 0), (0.95, 0.83, 0.8), [(65, 3), (125, 3), (195, 3)], 12)),
    (0.88645, (3, 1.0)),
    (0.8858, (3, 1.0)),
    (0.8846, (3, 1.0)),
    (0.8834, (3, 1.0)),
    (0.8822, (3, 1.0)),
    (0.882, (3, 1.0)),
    (0.8801, (0, 1.0)),
    (0.878, (0, 1.0)),
    (0.874, (0, 1.0)),
    (0.87, (0, 1.0)),
    (0.866, (0, 1.0)),
    (0.862, (0, 1.0)),
    (0.858, (0, 1.0)),
    (0.854, (0, 1.0)),
    (0.85, (0, 1.0)),
    (0.846, (0, 1.0)),
    (0.842, (0, 1.0)),
    (0.838, (0, 1.0)),
    (0.834, (0, 1.0)),
    (0.83, (0, 1.0)),
    (0.826, (0, 1.0)),
    (0.822, (0, 1.0)),
    (0.818, (0, 1.0)),
    (0.8155, (0, 1.0)),
]


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    variance()
    budget()
    assert COEF.sum() < .002999 and np.count_nonzero(COEF) <= 68
    assert (COEF[COEF>0] > 3*2.**-32).all()
    coarse = Spike(60,45,40,32,60)
    fine = Spike(100,75,60,48,90)
    table = ROWS+LEGACY
    refined = []
    for i,(rp,plan) in enumerate(table):
        if plan is not None and len(plan)==4:
            levels=plan[0]
            if i in (4,6,7,12,17,20,27):
                levels=(2,2,3)
            elif 13 <= i <= 36 or i == 41:
                levels=(1,1,3)
            elif 8 <= i <= 39:
                levels=(5,5,3)
            plan=(levels,*plan[1:])
        refined.append((rp,plan))
    table=refined
    assert table[0][1] is None and table[-1][0] == 0
    assert all(x[0] > y[0] for x,y in zip(table,table[1:]))
    bp = 0.
    results = []
    for i,(rp,plan) in enumerate(table):
        targets, records = directions(rp,bp,plan)
        groups = [records]
        if .887 <= rp < .902:
            # Test the single, nearest and extra sectors separately here.
            groups = [records[:1], records[1:2], records[2:]]
        tests = [group_test(g,coarse,fine) for g in groups if g]
        smallest = min(targets)
        ratio = min(v for v,n,bad in tests)
        leaves = sum(n for v,n,bad in tests)
        failures = sum(bad for v,n,bad in tests)
        record = (smallest,len(targets),len(records),ratio,leaves,failures)
        print(i,"beta",rp,"bound %.11g cases %d trials %d spike %.6f leaves %d bad %d"
              % (float(smallest),*record[1:]), flush=True)
        results.append(record)
        bp = rp
    minimum = min(t[0] for t in results)
    check("all distance intervals and geometry cases",
          minimum >= Fr(DELTA_STR)*Fr(1001,1000),
          "%d rows, %d cases, %d trials, min %.11g" %
          (len(table),sum(t[1] for t in results),sum(t[2] for t in results),float(minimum)))
    check("spike tests", not any(t[5] for t in results),
          "%d accepted intervals, worst %.9f" %
          (sum(t[4] for t in results),min(t[3] for t in results)))
    low,high = lower_end(),upper_end()
    if not all(OK):
        sys.exit("a check failed")
    print(json.dumps({"interval":[low,high]}))


if __name__ == "__main__":
    main()
