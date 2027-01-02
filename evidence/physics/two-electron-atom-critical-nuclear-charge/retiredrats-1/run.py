# SPDX-License-Identifier: Apache-2.0
# Modified by retiredrats with OpenAI Codex from FMP-engineer #424295.
# Couple all accepted scale directions through exact small quadratic
# forms and refine the two actual ratios independently.
# Adapted from mikkolaaks0 PR #417588, green87945 PR #402540, raidwaleed PR #295126 (Apache-2.0).
# Negative-index argument also appears in CosmicKrisp PR #230251.
# Adds multi-scale chained exact refinement (both endpoints), symmetric Gram assembly, and lossless repacking.
import sys
import base64
import json
import lzma
import math
from fractions import Fraction
SECTORS = [
(3, 10000, 10003, 7, 0),
(12, 10000, 10012, 9, 0),
(75, 10020, 10055, 13, 0),
(370, 10150, 10220, 16, 0),
(1350, 10600, 10750, 18, 0),
(4000, 11800, 12200, 18, 0),
(9700, 14200, 15500, 18, 0),
(27500, 27500, 38000, 19, 1),
(15500, 34500, 37000, 17, 0),
(68000, 68000, 96000, 17, 1),
(43000, 103000, 110000, 14, 0),
(195000, 195000, 280000, 15, 1),
(135000, 335000, 360000, 12, 0),
(610000, 610000, 900000, 13, 1),
(550000, 1400000, 1550000, 10, 0),
(2400000, 2400000, 3600000, 10, 1),
(7300000, 7300000, 11000000, 8, 1),
]
N_COEFFS = 10868
NBYTES = 16
SHIFT_C = (91, 91, 88, 83, 79, 76, 73, 71, 71, 69, 69, 67, 67, 66, 65, 64, 63)
FACT = [math.factorial(i) for i in range(72)]
COMB = [[math.comb(n, m) for m in range(n + 1)] for n in range(56)]
sumprod = math.sumprod
BITS_I0 = 256
ONE_I0  = 1 << BITS_I0
BITS_K0 = 288
ONE_K0  = 1 << BITS_K0
BITS_KT = 320
ONE_KT  = 1 << BITS_KT
def ceil_div(a: int, b: int) -> int:
 return -((-a) // b)
def ceil_rshift(a: int, sh: int) -> int:
 return -((-a) >> sh)
def iv_add(x, y):
 return (x[0] + y[0], x[1] + y[1])
def iv_scale_frac(x, f: Fraction):
 n, d = f.numerator, f.denominator
 if n >= 0:
  return ((x[0] * n) // d, ceil_div(x[1] * n, d))
 return ((x[1] * n) // d, ceil_div(x[0] * n, d))
def lag_add(A: dict, B: dict, sb: Fraction = Fraction(1)) -> dict:
 out = dict(A)
 for k, v in B.items():
  nv = out.get(k, Fraction(0)) + sb * v
  if nv == 0:
   out.pop(k, None)
  else:
   out[k] = nv
 return out
def lag_scale(A: dict, sc: Fraction) -> dict:
 if sc == 0:
  return {}
 return {k: v * sc for k, v in A.items() if v != 0}
def lag_mul_coord(P: dict, var: int, rate: Fraction) -> dict:
 inv = Fraction(1) / (2 * rate)
 out = {}
 for (i, j, k), v in P.items():
  if v == 0:
   continue
  vi = v * inv
  n = i if var == 0 else (j if var == 1 else k)
  out[(i, j, k)] = out.get((i, j, k), Fraction(0)) + (2 * n + 1) * vi
  kp = (i + 1, j, k) if var == 0 else ((i, j + 1, k) if var == 1 else (i, j, k + 1))
  out[kp] = out.get(kp, Fraction(0)) - (n + 1) * vi
  if n > 0:
   km = (i - 1, j, k) if var == 0 else ((i, j - 1, k) if var == 1 else (i, j, k - 1))
   out[km] = out.get(km, Fraction(0)) - n * vi
 return {k: v for k, v in out.items() if v != 0}
def lag_deriv_u(P: dict, var: int, rate: Fraction) -> dict:
 lines = {}
 for u, value in P.items():
  lines.setdefault(u[:var]+u[var+1:], {})[u[var]] = value
 out = {}
 for key, row in lines.items():
  tail = 0
  for j in range(max(row), -1, -1):
   value = row.get(j, 0)
   diff = -rate*(value+2*tail)
   if diff:
    out[key[:var]+(j,)+key[var:]] = diff
   tail += value
 return out
def apply_M_ops_lag_exact(P: dict, a: Fraction, b: Fraction, c: Fraction, lam: Fraction = Fraction(1)):
 P1 = lag_deriv_u(P, 0, a)
 P2 = lag_deriv_u(P, 1, b)
 P3 = lag_deriv_u(P, 2, c)
 u1P1 = lag_mul_coord(P1, 0, a)
 f1 = lag_add(lag_add(lag_mul_coord(u1P1, 0, a), lag_mul_coord(u1P1, 1, b)), lag_mul_coord(u1P1, 2, c))
 t1 = lag_deriv_u(f1, 0, a)
 g23 = lag_mul_coord(lag_mul_coord(lag_add(P3, P2, Fraction(-1)), 1, b), 2, c)
 t2 = lag_add(lag_deriv_u(g23, 1, b), lag_deriv_u(g23, 2, c), Fraction(-1))
 u12P = lag_add(lag_mul_coord(P, 0, a), lag_mul_coord(P, 1, b))
 M1 = lag_add(lag_add(lag_scale(t1, Fraction(-2)), t2, Fraction(2)), u12P, Fraction(-2))
 u2P2 = lag_mul_coord(P2, 1, b)
 f2 = lag_add(lag_add(lag_mul_coord(u2P2, 0, a), lag_mul_coord(u2P2, 1, b)), lag_mul_coord(u2P2, 2, c))
 s1 = lag_deriv_u(f2, 1, b)
 g13 = lag_mul_coord(lag_mul_coord(lag_add(P3, P1, Fraction(-1)), 0, a), 2, c)
 s2 = lag_add(lag_deriv_u(g13, 0, a), lag_deriv_u(g13, 2, c), Fraction(-1))
 M2 = lag_add(lag_add(lag_scale(s1, Fraction(-2)), s2, Fraction(2)), u12P, Fraction(-2))
 M0 = lag_add(lag_scale(u12P, Fraction(1, 2)), P, 2 * lam)
 return M1, M2, M0
def lag_to_mixed_xz_exact(P: dict, D: int):
 L1 = [[Fraction((-1) ** p * COMB[n][p], FACT[p]) for p in range(n + 1)] for n in range(D + 1)]
 tmp = {}
 for (i, j, k), v in P.items():
  for r, lr in enumerate(L1[k]):
   key = (i, j, r)
   tmp[key] = tmp.get(key, Fraction(0)) + v * lr
 out = {}
 for (i, j, r), v in tmp.items():
  if v == 0:
   continue
  for p, lp in enumerate(L1[i]):
   key = (j, p, r)
   out[key] = out.get(key, Fraction(0)) + v * lp
 return {k: v for k, v in out.items() if v != 0}
def ivkt_from_frac(f: Fraction):
 q, r = divmod(f.numerator << BITS_KT, f.denominator)
 return (q, q) if r == 0 else (q, q + 1)
def ivkt_mul(a, b):
 p00, p01, p10, p11 = a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]
 return (min(p00, p01, p10, p11) >> BITS_KT, ceil_rshift(max(p00, p01, p10, p11), BITS_KT))
def ivkt_scale_frac(a, f: Fraction):
 num, den = f.numerator, f.denominator
 if num >= 0:
  return ((a[0] * num) // den, ceil_div(a[1] * num, den))
 return ((a[1] * num) // den, ceil_div(a[0] * num, den))
_LN2_KT = None
def _get_ln2_kt():
 global _LN2_KT
 if _LN2_KT is None:
  K = 122
  lo_s = hi_s = 0
  p3 = 3
  for k in range(K):
   d = (2 * k + 1) * p3
   q, rem = divmod(2 * ONE_KT, d)
   lo_s += q
   hi_s += q if rem == 0 else q + 1
   p3 *= 9
  tail = (ONE_KT // (3 ** (2 * K))) + 1
  _LN2_KT = (lo_s, hi_s + tail)
 return _LN2_KT
def ivkt_ln_ratio(A: Fraction, C: Fraction):
 assert A >= C > 0
 if A == C:
  return (0, 0)
 r = A / C
 e = r.numerator.bit_length() - r.denominator.bit_length()
 if (r < Fraction(1 << e, 1)) if e >= 0 else (r < Fraction(1, 1 << (-e))):
  e -= 1
 m = (r / Fraction(1 << e, 1)) if e >= 0 else (r * Fraction(1 << (-e), 1))
 if m > Fraction(4, 3):
  m /= 2
  e += 1
 t = (m - 1) / (m + 1)
 t_iv = ivkt_from_frac(t)
 t2_iv = ivkt_mul(t_iv, t_iv)
 term = t_iv
 acc = t_iv
 K = 80
 for k in range(1, K):
  term = ivkt_mul(term, t2_iv)
  d = 2 * k + 1
  acc = (acc[0] + term[0] // d, acc[1] + ceil_div(term[1], d))
 tail = (ONE_KT // (5 ** (2 * K + 1))) + 1
 ln_m = (2 * (acc[0] - tail), 2 * (acc[1] + tail))
 if e == 0:
  return ln_m
 ln2 = _get_ln2_kt()
 return (ln_m[0] + e * ln2[0], ln_m[1] + e * ln2[1]) if e > 0 else (ln_m[0] + e * ln2[1], ln_m[1] + e * ln2[0])
def build_K_table_dimless(Pmax: int, A: Fraction, C: Fraction):
 swapped = C > A
 Ah, Ch = (C, A) if swapped else (A, C)
 q = (Ah - Ch) / Ah
 sh = BITS_KT - BITS_K0
 K_mid = [[0] * (Pmax + 1) for _ in range(Pmax + 1)]
 K_rad = [[0] * (Pmax + 1) for _ in range(Pmax + 1)]
 if q <= Fraction(13, 20):
  q_iv = ivkt_from_frac(q)
  q_tail_fac = q / (1 - q)
  qp = [(ONE_KT, ONE_KT)]
  for _ in range(600):
   nxt = ivkt_mul(qp[-1], q_iv)
   qp.append(nxt)
   if nxt[1] <= 1:
    break
  M_last = len(qp) - 1
  tail_q_hi = ivkt_scale_frac(qp[M_last], q_tail_fac)[1]
  Kt = [[None] * (Pmax + 1) for _ in range(Pmax + 1)]
  for p in range(Pmax + 1):
   lo_s = hi_s = 0
   for m, qm in enumerate(qp):
    d = p + m + 1
    lo_s += qm[0] // d
    hi_s += ceil_div(qm[1], d)
   hi_s += ceil_div(tail_q_hi, p + M_last + 2)
   fp = FACT[p]
   Kt[p][0] = (lo_s * fp, hi_s * fp)
  c_over_a = Ch / Ah
  for r in range(1, Pmax + 1):
   fr1 = FACT[r - 1]
   for p in range(Pmax - r + 1):
    sub = ivkt_scale_frac(Kt[p + 1][r - 1], c_over_a)
    rhs = FACT[p] * fr1 * ONE_KT
    Kt[p][r] = (rhs - sub[1], rhs - sub[0])
  for p0 in range(Pmax + 1):
   for r0 in range(Pmax - p0 + 1):
    iv = Kt[r0][p0] if swapped else Kt[p0][r0]
    lo = iv[0] >> sh
    hi = ceil_rshift(iv[1], sh)
    mid = (lo + hi) >> 1
    K_mid[p0][r0] = mid
    K_rad[p0][r0] = max(mid - lo, hi - mid)
 else:
  t0 = Ch / (Ah - Ch)
  Ik = [None] * (Pmax + 1)
  Ik[0] = ivkt_ln_ratio(Ah, Ch)
  for k in range(1, Pmax + 1):
   ik_prev = ivkt_scale_frac(Ik[k - 1], t0)
   inv_k = ivkt_from_frac(Fraction(1, k))
   Ik[k] = (inv_k[0] - ik_prev[1], inv_k[1] - ik_prev[0])
  Ah_over_diff = Ah / (Ah - Ch)
  for p0 in range(Pmax + 1):
   for r0 in range(Pmax - p0 + 1):
    p, r = (r0, p0) if swapped else (p0, r0)
    lo_v = hi_v = 0
    for j in range(p + 1):
     binom = COMB[p][j]
     ik = Ik[r + j]
     if j & 1:
      lo_v -= ik[1] * binom
      hi_v -= ik[0] * binom
     else:
      lo_v += ik[0] * binom
      hi_v += ik[1] * binom
    res = ivkt_scale_frac((lo_v, hi_v), Fraction(FACT[p + r], 1) * Ah_over_diff)
    lo = res[0] >> sh
    hi = ceil_rshift(res[1], sh)
    mid = (lo + hi) >> 1
    K_mid[p0][r0] = mid
    K_rad[p0][r0] = max(mid - lo, hi - mid)
 return K_mid, K_rad
def make_T_rigorous(D: int, r: Fraction, BITS: int):
 ONE = 1 << BITS
 def iv_f(f: Fraction):
  q, rem = divmod(f.numerator << BITS, f.denominator)
  return (q, q) if rem == 0 else (q, q + 1)
 def iv_m(a, b):
  p00, p01, p10, p11 = a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]
  return (min(p00, p01, p10, p11) >> BITS, ceil_rshift(max(p00, p01, p10, p11), BITS))
 r_iv = iv_f(r)
 o_iv = iv_f(Fraction(1) - r)
 rp = [(ONE, ONE)] * (D + 1)
 op = [(ONE, ONE)] * (D + 1)
 for k in range(1, D + 1):
  rp[k] = iv_m(rp[k - 1], r_iv)
  op[k] = iv_m(op[k - 1], o_iv)
 T_col = []
 max_col_abs = 0
 max_col_rad = 0
 for m in range(D + 1):
  col = []
  s_abs = 0
  s_rad = 0
  rpm = rp[m]
  for n in range(m, D + 1):
   c = COMB[n][m]
   prod = iv_m(rpm, op[n - m])
   lo, hi = prod[0] * c, prod[1] * c
   mid = (lo + hi) >> 1
   rad = max(mid - lo, hi - mid)
   col.append(mid)
   s_abs += abs(mid) + rad
   s_rad += rad
  T_col.append(col)
  if s_abs > max_col_abs:
   max_col_abs = s_abs
  if s_rad > max_col_rad:
   max_col_rad = s_rad
 norm_hi = ceil_rshift(max_col_abs, BITS)
 T_sl = [[T_col[m][:L] for L in range(D - m + 2)] for m in range(D + 1)]
 return T_sl, norm_hi, max_col_rad
def frac_poly_to_lag_arr(P: dict, D: int, BITS: int):
 arr = [[[0] * (D - i - j + 1) for j in range(D - i + 1)] for i in range(D + 1)]
 max_abs = 0
 for (i, j, k), v in P.items():
  if v == 0:
   continue
  q, rem = divmod(v.numerator << BITS, v.denominator)
  mid = q + (1 if 2 * rem >= v.denominator else 0)
  arr[i][j][k] = mid
  av = abs(mid)
  if av > max_abs:
   max_abs = av
 return arr, 1, max_abs
def transform_3d_lag_rigorous(P_arr, D: int, R_P: int, M_P: int, Tx_t, Ty_t, Tz_t, BITS: int):
 Tx_sl, nx, dx = Tx_t
 Ty_sl, ny, dy = Ty_t
 Tz_sl, nz, dz = Tz_t
 R1 = 1 + ceil_rshift(M_P * dz, BITS) + R_P * nz
 M1 = 0
 A = []
 for i in range(D + 1):
  rem_i = D - i
  Pi = P_arr[i]
  tmp = []
  for j in range(rem_i + 1):
   Pij = Pi[j]
   lim = rem_i - j
   row = [sumprod(Pij[m3:], Tz_sl[m3][lim - m3 + 1]) >> BITS for m3 in range(lim + 1)]
   mx = max(max(row), -min(row))
   if mx > M1:
    M1 = mx
   tmp.append(row)
  B_i = []
  for m3 in range(rem_i + 1):
   lim = rem_i - m3
   col = [tmp[j][m3] for j in range(lim + 1)]
   B_i.append([sumprod(col[m2:], Ty_sl[m2][lim - m2 + 1]) >> BITS for m2 in range(lim + 1)])
  A.append(B_i)
 R2 = 1 + ceil_rshift(M1 * dy, BITS) + R1 * ny
 M2 = 0
 for B_i in A:
  for row in B_i:
   mx = max(max(row), -min(row))
   if mx > M2:
    M2 = mx
 R3 = 1 + ceil_rshift(M2 * dx, BITS) + R2 * nx
 out = []
 for m3 in range(D + 1):
  plane = []
  for m2 in range(D - m3 + 1):
   lim = D - m2 - m3
   col = [A[i][m3][m2] for i in range(lim + 1)]
   plane.append([sumprod(col[m1:], Tx_sl[m1][lim - m1 + 1]) >> BITS for m1 in range(lim + 1)])
  out.append(plane)
 return out, R3
def lag_identity_3d(P_arr, D: int):
 return [[[P_arr[i][j][k] for i in range(D - j - k + 1)] for j in range(D - k + 1)] for k in range(D + 1)]
def lag_mul_xyz_rigorous(U, D: int, R_U: int, ax: Fraction, ay: Fraction, az: Fraction, BITS: int):
 def f_to_mr(f: Fraction):
  if f == 0:
   return 0, 0
  q, rem = divmod(f.numerator << BITS, f.denominator)
  return (q, 0) if rem == 0 else (q + (1 if 2 * rem >= f.denominator else 0), 1)
 axm, axr = f_to_mr(ax)
 aym, ayr = f_to_mr(ay)
 azm, azr = f_to_mr(az)
 Dn = D + 1
 V = [[[0] * (Dn - m3 - m2 + 1) for m2 in range(Dn - m3 + 1)] for m3 in range(Dn + 1)]
 max_U = 0
 for m3 in range(D + 1):
  Um3 = U[m3]
  for m2 in range(D - m3 + 1):
   Um32 = Um3[m2]
   for m1, v in enumerate(Um32):
    if v == 0:
     continue
    av = abs(v)
    if av > max_U:
     max_U = av
    if axm != 0:
     vx = (v * axm) >> BITS
     V[m3][m2][m1] += (2 * m1 + 1) * vx
     V[m3][m2][m1 + 1] -= (m1 + 1) * vx
     if m1 > 0:
      V[m3][m2][m1 - 1] -= m1 * vx
    if aym != 0:
     vy = (v * aym) >> BITS
     V[m3][m2][m1] += (2 * m2 + 1) * vy
     V[m3][m2 + 1][m1] -= (m2 + 1) * vy
     if m2 > 0:
      V[m3][m2 - 1][m1] -= m2 * vy
    if azm != 0:
     vz = (v * azm) >> BITS
     V[m3][m2][m1] += (2 * m3 + 1) * vz
     V[m3 + 1][m2][m1] -= (m3 + 1) * vz
     if m3 > 0:
      V[m3 - 1][m2][m1] -= m3 * vz
 W_max = 4 * Dn + 1
 def term_err(am, ar):
  if am == 0 and ar == 0:
   return 0
  return W_max * (1 + ceil_rshift(max_U * ar + R_U * (abs(am) + ar), BITS))
 R_V = term_err(axm, axr) + term_err(aym, ayr) + term_err(azm, azr)
 return V, R_V
def lag_dot_rigorous(U, DU: int, R_U: int, V, DV: int, R_V: int, BITS: int):
 Dm = min(DU, DV)
 mid_2b = 0
 sum_abs_U = 0
 sum_abs_V = 0
 cnt = 0
 for m3 in range(Dm + 1):
  Um3, Vm3 = U[m3], V[m3]
  for m2 in range(Dm - m3 + 1):
   lim = Dm - m3 - m2 + 1
   u_row = Um3[m2][:lim]
   v_row = Vm3[m2][:lim]
   mid_2b += sumprod(u_row, v_row)
   sum_abs_U += sum(abs(x) for x in u_row)
   sum_abs_V += sum(abs(x) for x in v_row)
   cnt += lim
 rad_2b = R_V * sum_abs_U + R_U * sum_abs_V + cnt * R_U * R_V
 return ((mid_2b - rad_2b) >> BITS, ceil_rshift(mid_2b + rad_2b, BITS))
def eval_K0_pair_rigorous(M1_mix_1, D1: int, a1: Fraction, b1: Fraction, c1: Fraction,
M1_mix_2, D2: int, a2: Fraction, b2: Fraction, c2: Fraction,
K_mid, K_rad, same_block: bool = False):
 BITS = BITS_K0
 ONE = ONE_K0
 A, B, C = a1 + a2, b1 + b2, c1 + c2
 rx1, ry1, rz1 = 2 * a1 / A, 2 * b1 / B, 2 * c1 / C
 rx2, ry2, rz2 = 2 * a2 / A, 2 * b2 / B, 2 * c2 / C
 def rescale_xz_and_Ty(M_mix, D, rx, ry, rz):
  if rx == Fraction(1) and ry == Fraction(1) and rz == Fraction(1):
   slices = [{} for _ in range(D + 1)]
   for j in range(D + 1):
    Mj = M_mix[j]
    for p in range(D - j + 1):
     Mjp = Mj[p]
     for r, v in enumerate(Mjp):
      if v != 0:
       slices[j][(p, r)] = v
   return slices, 1
  def iv_f(f: Fraction):
   q, rem = divmod(f.numerator << BITS, f.denominator)
   return (q, q) if rem == 0 else (q, q + 1)
  def iv_m(u, v):
   p00, p01, p10, p11 = u[0] * v[0], u[0] * v[1], u[1] * v[0], u[1] * v[1]
   return (min(p00, p01, p10, p11) >> BITS, ceil_rshift(max(p00, p01, p10, p11), BITS))
  rx_iv, rz_iv = iv_f(rx), iv_f(rz)
  rxp = [(ONE, ONE)] * (D + 1)
  rzp = [(ONE, ONE)] * (D + 1)
  for k in range(1, D + 1):
   rxp[k] = iv_m(rxp[k - 1], rx_iv)
   rzp[k] = iv_m(rzp[k - 1], rz_iv)
  tmp = {}
  max_tmp = 0
  max_R1 = 1
  for p in range(D + 1):
   for r in range(D - p + 1):
    fac_iv = iv_m(rxp[p], rzp[r])
    f_mid = (fac_iv[0] + fac_iv[1]) >> 1
    f_rad = max(f_mid - fac_iv[0], fac_iv[1] - f_mid)
    f_abs = abs(f_mid) + f_rad
    lim_j = D - p - r
    col = []
    for j in range(lim_j + 1):
     v = M_mix[j][p][r]
     mv = (v * f_mid) >> BITS
     col.append(mv)
     av = abs(mv)
     if av > max_tmp:
      max_tmp = av
     err = 1 + ceil_rshift(abs(v) * f_rad + f_abs, BITS)
     if err > max_R1:
      max_R1 = err
    tmp[(p, r)] = col
  if ry == Fraction(1):
   slices = [{} for _ in range(D + 1)]
   for (p, r), col in tmp.items():
    for m2, v in enumerate(col):
     if v != 0:
      slices[m2][(p, r)] = v
   return slices, max_R1
  Ty_sl, ny, dy = make_T_rigorous(D, ry, BITS)
  R_out = 1 + ceil_rshift(max_tmp * dy, BITS) + max_R1 * ny
  slices = [{} for _ in range(D + 1)]
  for (p, r), col in tmp.items():
   lim_j = D - p - r
   for m2 in range(lim_j + 1):
    v = sumprod(col[m2:], Ty_sl[m2][lim_j - m2 + 1]) >> BITS
    if v != 0:
     slices[m2][(p, r)] = v
  return slices, R_out
 A_sl, R_A = rescale_xz_and_Ty(M1_mix_1, D1, rx1, ry1, rz1)
 if same_block:
  B_sl, R_B0 = A_sl, R_A
 else:
  B_sl, R_B0 = rescale_xz_and_Ty(M1_mix_2, D2, rx2, ry2, rz2)
 m_BC = min(B, C)
 sB = m_BC / B
 sC = m_BC / C
 qB, remB = divmod(sB.numerator << BITS, sB.denominator)
 sBm = qB + (1 if 2 * remB >= sB.denominator else 0)
 sBr = 0 if remB == 0 else 1
 qC, remC = divmod(sC.numerator << BITS, sC.denominator)
 sCm = qC + (1 if 2 * remC >= sC.denominator else 0)
 sCr = 0 if remC == 0 else 1
 M2_max = min(D1, D2 + 1)
 Bhat = [{} for _ in range(M2_max + 1)]
 max_B0 = 0
 for sl in B_sl:
  for v in sl.values():
   av = abs(v)
   if av > max_B0:
    max_B0 = av
 for m2 in range(M2_max + 1):
  d = {}
  if m2 <= D2:
   c0 = 2 * m2 + 1
   for (p, r), v in B_sl[m2].items():
    d[(p, r)] = d.get((p, r), 0) + c0 * ((v * sBm) >> BITS)
    d[(p, r + 1)] = d.get((p, r + 1), 0) + ((v * sCm) >> BITS)
  if m2 + 1 <= D2:
   c1 = -(m2 + 1)
   for (p, r), v in B_sl[m2 + 1].items():
    d[(p, r)] = d.get((p, r), 0) + c1 * ((v * sBm) >> BITS)
  if m2 > 0 and m2 - 1 <= D2:
   c2 = -m2
   for (p, r), v in B_sl[m2 - 1].items():
    d[(p, r)] = d.get((p, r), 0) + c2 * ((v * sBm) >> BITS)
  Bhat[m2] = {k: v for k, v in d.items() if v != 0}
 W_B = 4 * (D2 + 1) + 1
 R_B = W_B * (1 + ceil_rshift(max_B0 * sBr + R_B0 * (abs(sBm) + sBr), BITS)) + (
1 + ceil_rshift(max_B0 * sCr + R_B0 * (abs(sCm) + sCr), BITS)
)
 D_tot = D1 + D2 + 1
 C_mid = {}
 for m2 in range(M2_max + 1):
  Am = A_sl[m2]
  Bm = Bhat[m2]
  if not Am or not Bm:
   continue
  maxA = max(abs(v) for v in Am.values())
  maxB = max(abs(v) for v in Bm.values())
  if maxA == 0 or maxB == 0:
   continue
  d1m = D1 - m2
  d2m = D2 + 1 - m2
  dm = d1m + d2m
  cols = dm + 1
  W = (maxA * maxB * min(len(Am), len(Bm))).bit_length() + 2
  row_shift = cols * W
  rowsA = {}
  for (p, r), v in Am.items():
   rowsA[p] = rowsA.get(p, 0) + (v << (r * W))
  pA = 0
  for p, rv in rowsA.items():
   pA += rv << (p * row_shift)
  rowsB = {}
  for (p, r), v in Bm.items():
   rowsB[p] = rowsB.get(p, 0) + (v << (r * W))
  pB = 0
  for p, rv in rowsB.items():
   pB += rv << (p * row_shift)
  rem = pA * pB
  mask = (1 << W) - 1
  half = 1 << (W - 1)
  base = 1 << W
  row_mask = (1 << row_shift) - 1
  for p in range(dm + 1):
   if rem == 0:
    break
   low = rem & row_mask
   rem >>= row_shift
   n_r = dm - p + 1
   for r in range(n_r):
    v = low & mask
    if v >= half:
     v -= base
    if v != 0:
     C_mid[(p, r)] = C_mid.get((p, r), 0) + v
    low = (low - v) >> W
   if low != 0:
    assert low == (1 << (p * W)), "Kronecker row carry mismatch"
    rem += 1
  assert rem == 0, "Kronecker carry overflow"
 dot_mid_3b = 0
 dot_krad_3b = 0
 for (p, r), cv in C_mid.items():
  dot_mid_3b += cv * K_mid[p][r]
  dot_krad_3b += abs(cv) * K_rad[p][r]
 K_max_deg = [0] * (D_tot + 1)
 for p in range(D_tot + 1):
  for r in range(D_tot - p + 1):
   kh = K_mid[p][r] + K_rad[p][r]
   if kh > K_max_deg[p + r]:
    K_max_deg[p + r] = kh
 a_deg = [0] * (D1 + 1)
 b_deg = [0] * (D2 + 2)
 for m2 in range(M2_max + 1):
  for (p, r), v in A_sl[m2].items():
   a_deg[p + r] += abs(v)
  for (p, r), v in Bhat[m2].items():
   b_deg[p + r] += abs(v)
 err_3b = dot_krad_3b
 for d1 in range(D1 + 1):
  ad1 = a_deg[d1]
  for d2 in range(D2 + 2):
   km = K_max_deg[d1 + d2]
   c_err_2b = (
R_B * ad1 * (d2 + 1)
+ R_A * b_deg[d2] * (d1 + 1)
+ R_A * R_B * (M2_max + 1) * (d1 + 1) * (d2 + 1)
)
   err_3b += km * c_err_2b
 lo_b = (dot_mid_3b - err_3b) >> (2 * BITS)
 hi_b = ceil_rshift(dot_mid_3b + err_3b, 2 * BITS)
 scale = Fraction(1) / (m_BC * B * max(A, C))
 return ((lo_b * scale.numerator) // scale.denominator, ceil_div(hi_b * scale.numerator, scale.denominator))
def run_self_tests():
 a, b, c, lam = Fraction(3, 10), Fraction(7, 10), Fraction(9, 10), Fraction(1, 1)
 P_lag = {(2, 1, 0): Fraction(2), (1, 0, 2): Fraction(-3), (0, 0, 0): Fraction(5)}
 M1_l, M2_l, M0_l = apply_M_ops_lag_exact(P_lag, a, b, c, lam)
 u1, u2, u3 = Fraction(1, 2), Fraction(2, 3), Fraction(5, 4)
 X, Y, Z = 2 * a * u1, 2 * b * u2, 2 * c * u3
 def eval_lag(D_lag):
  def eval_L(n, x):
   return sum(Fraction((-1) ** p * COMB[n][p], FACT[p]) * (x ** p) for p in range(n + 1))
  return sum(v * eval_L(i, X) * eval_L(j, Y) * eval_L(k, Z) for (i, j, k), v in D_lag.items())
 lhs = eval_lag(M1_l) / (u1 + u3) + eval_lag(M2_l) / (u2 + u3) + eval_lag(M0_l)
 P1 = lag_deriv_u(P_lag, 0, a)
 P2 = lag_deriv_u(P_lag, 1, b)
 P3 = lag_deriv_u(P_lag, 2, c)
 f0 = eval_lag(P_lag)
 f1, f2, f3 = eval_lag(P1), eval_lag(P2), eval_lag(P3)
 f11 = eval_lag(lag_deriv_u(P1, 0, a))
 f22 = eval_lag(lag_deriv_u(P2, 1, b))
 f33 = eval_lag(lag_deriv_u(P3, 2, c))
 f12 = eval_lag(lag_deriv_u(P1, 1, b))
 f13 = eval_lag(lag_deriv_u(P1, 2, c))
 f23 = eval_lag(lag_deriv_u(P2, 2, c))
 gr1, gr2, gr12 = -f1 + f2 + f3, f1 - f2 + f3, f1 + f2 - f3
 gr1r1 = f11 + f22 + f33 - 2 * f12 - 2 * f13 + 2 * f23
 gr2r2 = f11 + f22 + f33 - 2 * f12 + 2 * f13 - 2 * f23
 gr12r12 = f11 + f22 + f33 + 2 * f12 - 2 * f13 - 2 * f23
 gr1r12 = -f11 + f22 - f33 + 2 * f13
 gr2r12 = f11 - f22 - f33 + 2 * f23
 r1, r2, r12 = (u2 + u3) / 2, (u1 + u3) / 2, (u1 + u2) / 2
 cos1 = (r1 * r1 + r12 * r12 - r2 * r2) / (2 * r1 * r12)
 cos2 = (r2 * r2 + r12 * r12 - r1 * r1) / (2 * r2 * r12)
 D1_op = gr1r1 + (2 / r1) * gr1 + gr12r12 + (2 / r12) * gr12 + 2 * cos1 * gr1r12
 D2_op = gr2r2 + (2 / r2) * gr2 + gr12r12 + (2 / r12) * gr12 + 2 * cos2 * gr2r12
 rhs = (u1 + u2) * (-Fraction(1, 2) * (D1_op + D2_op) + (-1 / r1 - 1 / r2 + Fraction(1, 2) + lam / r12) * f0)
 assert lhs == rhs, "6D Laplacian self-test failed"
 for A_t, C_t in [(Fraction(10), Fraction(7)), (Fraction(100), Fraction(1)), (Fraction(3, 10000), Fraction(500))]:
  Km, Kr = build_K_table_dimless(10, A_t, C_t)
  M_t = max(A_t, C_t)
  for p, r in [(0, 0), (4, 3), (5, 4)]:
   k1 = (Km[p + 1][r] - Kr[p + 1][r], Km[p + 1][r] + Kr[p + 1][r])
   k2 = (Km[p][r + 1] - Kr[p][r + 1], Km[p][r + 1] + Kr[p][r + 1])
   tot = iv_add(iv_scale_frac(k1, C_t / M_t), iv_scale_frac(k2, A_t / M_t))
   exact_rhs = FACT[p] * FACT[r] * ONE_K0
   assert tot[0] <= exact_rhs <= tot[1], "K_tilde Euler identity failed"
EXTRA = (14, 10, 47, 25, 9, 48, 73)
CF=[{"id":lzma.FILTER_LZMA2,"dict_size":1048576,"lc":0,"lp":0,"pb":0,"nice_len":273,"mode":lzma.MODE_NORMAL}]
EF=[{"id":lzma.FILTER_LZMA1,"dict_size":1048576,"lc":3,"lp":0,"pb":0,"nice_len":273,"mode":lzma.MODE_NORMAL}]
COEFFS_B85=";x2;k{r~`f;QjDj4EHl{4D-)51Saqg!E8yh9N_S4V_JnRyYE~{5q}-`wMJ)Y0kj<;l;ix~^UJ2hQ^uEh{140c;STYfPRK!Wj!D*%>tezKK)mMCanCt<!|zZH-@-U8Ki;VvEbzW`_U-99?wX3lq@Mz`j^6!N6s!)wP38{6Fv=iM%h*@{U84b!!eDWq`dBO2<}aSAm-A|R^7XAAw%=K(z7I8ICVl8G&(mkQ&wI}|p#6ph$H(sFER12R1o4X!r$>z<VAs3sXw+X;s^+%t{L3nA!#!O=T=)d-umA`N@ki?9$)vHb2uP>MD&zRJvfgCy%Pb3EQhhNObJ*7&xod;zqeVsl7%F)b5+b}-&eji7M~`1?sBT%SIqAkWSJxleU`o+9B9S5=TqXYAPAw7%#>LeaT+{7$F+M-woV`ii0I%}V$%c%3{A!vJ$PFJ0-XkOzEItD9R->DYmJ<5JWU!aJiw7jb!dwMgj2kjDe`PEd!Y){3ZqMB4*SMZH-}5-|a{qp|+4He1#G*J@2hSS%bwJw!?gQ`LP%u~NvRB-fvo#dV<&!!~6)CY(ahw_Rm3;Rw-6{mSl_xG4f_;uHnJ9_hP&9nSx7I@M+c%=3$L-}0SEg4!)?R>;;CgJ9>?lD4f9T@wM^7DcljB|}I4}z4!PcdKSplZ3K<Y%xVz%$0BVV!beixsNIy#etF!E!G=8s?b%|zE%5>Q|QT?+WRM88jkzwQ_AzL0&%-uVGiA|<p-*R8Cfx$#w2;3>H$7x%q^mVU-b?pJ#DNK%OYt-CPaF1N8R$u8EF8E+c<=3vIN6jL8x;Zdne^z(k=xQPOBci@dO#1o*eSSCz?74RXwrobrb3J+L#lmAghqz#$@4>(y8PW|QUYFuwuG(P;hPMSC6A$v`$t-$zXM#ehkB?G-Ur*`$F0Mf46Pe39`#7uR(DyTYbgH#vf@33p(q_*y$F;vgV(Q<VxlEiW1IviC|@KnNAk<{rfvAx6Gwsz(qFVo9k+F%(oSPDrb7y8VRGAf%3BnsChZm)Y=i%#(151?$Yy2*0CKs}wA2kz4etj+2zkCCX+Jrbt=PH9ERCSp#l6LL5(es4C1)ETrp)(6bn^RWZw-FIvBqbx<Sph&T7DcQ6*wiRCSLac_V4VVDy{VZUyWrD33BhC&d<$eidI!Aj@>t?S;`A!qdQ($A(%CrcPjM`FU4xh=xtLq_dtnwkX=Wp~ow0}xk9lWS@&x=tk9?3VxIQ&oyoMjHxPH4Nu6Z(*FP9rhnm>P@6O3wq|&5r+Y&K26iqW`y-s0`R)^MGOaI>;8bpN^@GeyxQKC4)qKyRhfk4Yh5k5BDgtEUXU24;4`>t<($(2Jb7H46+LFaTYoK(bX^g%SF3R8uFq_>6!5ldc&!~&Xzk|aLH>A*H{x7Ml$xZD~dPr$~lM#{71MCvzn!CQ#ccHP=|q>5`s+d&eqsdNMezdp}UBx`^or;1AXsz))9Mvqy7u7q}`-^`gYual)7!nO*~)Ues*P#-?8|++uCmbAB|smeoU}yR~|{#x|j&uJ-z7=(|xS1b4jH(cj+z}%xRP}ak*YosqOf_e{Brklm@gs(p!;1i_O@Kc=&esfm2aKf3(|_6scaD_(W|i@F&w7oOl$Eeo4V4d;ZSJkxADo04%BJtEh!XYz~L7-7g|KFa^E0G>H(dO-fRpQCILBHOrkqqcmu_zQXTx!u--`e@~|8BsBDxnr~#OP@jH=KsOzY<DCmWDqwyISSNLiq`5a!M^3#@DP+U(gbfzC>%AVm3<f~i&;q2GsSySq6;N6ORRMFp)yEUFBUwlPskw|iLK6nDGUP-*i@q<4F9B?YlZ`CViI5?zj~en)OeF-tt<`b+lemFMd~>raqDBI1P;+EHCObaN`Th{qD>A}X735ifEr#ZcSGfKm`jvtC*27kaMX;|dC#bar5vyRp8PgNMjCbI1j$~PEsM%4;!beH7=piwH9tcI=N+k7YU(~Juq{Otgf)u1gvN)#zv{fYR;p5U=8fl6~^ILmU_o5COW1OA0psmR8+V8cr+3&ZbS!3<*WtQv?Q!>+n{~ttHZSRT+XX63Q`jGxWC!7e1Pa(h?-!)U0HW-`7dX6ZAY^kaRF72b|KWFg7RjyKX__l$t@)g?2%#&95MaX`%H2eP!O@_`+zK}X&KH^6jAMr?UPJ9?7<4V@D7YAW;Mw!({B}r^4I;$2&$Pt6cW_7I^uWjbBVYpY@>;3Y95=u|wRikdwQ&p|380=C-an{ii+jNrFvp*`i{b@@%`W5&Ro)<gN7UF#<8t^Lq<S8#YGEr7*j`{InsMMaTSl`IUA;7Kfz8uh1kG6k-PrdR2X*^j-Tgu0JFj>6yXvK@VBx~!GQlv#zZsl$26B{!(drIb(nT=q}nVZY)8?&1zEQ()y9`Pqn3@MZ|P?qVoGl6}-51EM!!@YxwNGh!AuUP^<2K)c!`^n%IlM^CNWtWf}|L0t%a{vL`1DcuWl}};Idyar{VxuvYX>NcEDUDr$Uk9K6JzDhq8lLqp@uMdPs=g<wqj09awt%3o+L9)RXrG(zvxWnfO0U;c$oO(txl3Rlp2~3(%zQywQlzw6lHI=!O0Wnlm||V{N$kuUK;9=l4i4?o3!E&oT=?oYLpz)EHR#1{`^;gZxTL*`H#D9?B~%k&=3J8eW<nZh1(i_gw*p=WebO~@v3#0h&Cu!|?T(OvJwNFZN0SQ7oYAJ2Qr{`#9zS5Vr&CP^_5arq3oBa|k3L552h1`KGLP$Pbf+<!_@;18IpEx-GPJR!gXiYA@zkxre9I%*_^{j4ScJBe+9rZIxI@q(vGKILH}|#zgW3?^=EWr2?6wQ2Sw^-5EpJoz^S9H$WfC8dC|2slLy*_v9pkAaV~Ml5%Cbh(+o@GS5_UZN5pi`<_QcZM#3IivQS@y$ngh_}b!Tn|G=a}B!35ZtaqE8Kgqjo!m36$}KCn%u*Z}K$iIT#g<1_mq?l5qx``Epq-5z2u>jpq%VfC|poA0c1z5#us|75k>5$ws77HeL_grUDd3a@=NB+3}Ha3k;U1nk`c<yz;G{JKu-{bw$FakD`mFo2dzKHeCGF~R=e<#I!wt(pu2-E+Bd^Z_b?+WmFr62>6kdeFp;7}~lY+?(7*UhTT!G@uYw1KHfWS1*`vxl$V(BS~>pK(@tu<Jo%UqI9#x_I_w}?z$psJAV&WqNN=)X+_||)Wm1-Gr!C%r?R~=^C2K9#R(y{yz`_eW&3d^aTuyV%zNrbL1p!`BoHI5qb?%!rzZ<P@ZZPbwYOahs*KqmijW3fA*067>Xp~?{9(@|F6b#JVERf*t+=^mM_mcBB&q+;RJ?qWcH~{SZDD!m!m&PV>Xs4$``b6)o=Z;$hFH~Uv@oIL!JLqGO(L|<ZTSq;LrlSAovkUJM_4IOXC@>Rb!Ik0HT){|501#!KCJN1$C#}|@}^(w_O|LdL&oER$GhH4E`4I=Gu6ODvcEeYurRz|oHf!5U2)aE^Bc3)Gzr@Zl|AF4SPNgr!5(=b$sdcQpm-UTb6IkjM>0|SG%WDmEPVX`9iCbDAZAXq+59vJ76K$OPni-F$r&i(o>XP3fQ)f8**H<)SH|6bZ2h%ka?~?56W7$5l6xN6D`c>b>HmkegJS$S!>zwLh7$doXjvjA#+Ir{z&c%(a86XXlw?^hWuZ_w*^UV7{06vX_dqrasOJ^_55C0u)=qPxKknH-W>}2zD*2MuS&@q3r!3N-7&pR+pSViLCR*%Cf``XXSz|VsWotDvmL1rcH|XbO=G~HkAR$J+v3rLaXj|^A*Ktc``RIIrt^TN4JCK3TBeP_~LHs8{IN_%3FA+A1$bwgj=*FhWO&QWjAczqI#Go&b-lr;JIK`Zv;L$C@LpD>ohteFuiAfJmMF?J-;Ts&Twv_$1e>2pSvYjvomxifh5x(0sCqt3$?=If_`fs&0#n76%_O@o_T2*o5QMZZJ9apSBQP~`>Q8>$;yU<5ThafEbjz!O&1r38-$DH~M0N^*}l%`%x`sD3u&o|bfRVK|czXfkR(^8z~jno4Lpg=o!;)>?2unpREeHw5-mUu0?^!#R?x^)=u{Q*_p)$LEIr6x$s)f=B0je*Im8rMjtU-CBN4YUi!&5%+?NSv7j&BOJ(a)`!%O9o3!>2jgC;F=kj*%|8TSsU-rNSrxl|JhcyTN_r+fg{1E0SLu2ybK?Z;BV42%ZgSA6Z-&}rJG%(EL5_m`L9Ws3w&|C54c<?DOz*KIh>6;!e$pIc_*3wK6QG%$Yw}gGvLCqQy{!;%Gp~{?O?Nxe=l~Mw8>LCQw-0BVZK}4sFx1ezbyyoRQbR!^ItjOAA_t;Fpf6z2jXIB%bd{rt*75<0~dULke&R$l>vsx>cT_hQl-yR!We_b+lH!UG(&XOPe8DdEda_Bya`j=WT5|^tH$S})#tAuuPzinPYetr$e!ht>6wy>h5s1doZfr`w<-1&SN9$>9l{^PL<o6!uAbJ;7c;o8*XRE2v%e&G$$MFO`(2}VsM{#t?TMRyF{XRu%}&n!Y$<Xhw%9E(;lo9^g>M$AVob7hvF3La7vWSO&1Y~9fT3vN{0hHKfQR?BcG6z;%Ypx@RnIZztt5xw<>u_oI4I>Jqd-H+yWlk<`;+YEP??)byu_}zS+)=t#UaV@xOkNnJwW#iGpFw$@``JFg@A-KnLFk%61*()6^g(~Pd=<9a9ih_h^%LU>+niBH(nYY+PljNix5zVt2v8fC9Tq*4TC9vd=+JUD{(vB{3ZCEh3*4DJ0J~#lZiSL8&{P6Eb<8rI6Of^Q+%$;7+~kZIwsl@I;AOX2eDLj)XB=zcAeqk7tR^jGYoyu{LRbssj=dzCFIK?XEz_|0O$3G4F@r^q~o{pm2ydv9LikgXZFF#8a0TbK`e~`@B9zXSB<Yti#*;Dck9xCN$4Pe-(iQP9mL|jp5+XBMTe*E7wYKKvt{gS>+&+a@b2QAbj<|8+X=ue7csESb!%Dlv~uqM6EE68a)|DSNw-5&1mKPjVek*0IX=iIXVbP@ab$IT6eOy!TD^CiJ0I1(I@<{7)187Vrw(Utf7!_y8d6nAAy`E{9eN#Nt;_DB3~n5?#x6`DW6sv*z(3y@L6osU0bY;kqboWV+j(4LaG&mivX~KeSUI+dOsF>Hm8S#zjpIc?RzvInVY7eE)^o+7H`T~=IaRbWlFZ%1Rrfegeo6#=E1^5TZ*XV63RPpgnWIit1itL5EL&O=Ne+-1PmVq$>Fc0y>$5RCsij8k;#~?n^p!=lN@_z+6SKH4V$s<oP?<3DZF-tUK6<EQV_@)U$Lv;q8QZNoyEsPt*qhPz_l8>(^RjCQEx|rVTVcTeVS|g_AGjJ|n~fMTFlntk>2$?!P+9~}9nII=1J>ZDxSb!W7fTcZ@EkJ8%Cw^p%x{H6JDK2armR0c8vO!c?^aCC=BXD5E6POHj$1cD$9OE_K5-45ZH4!0W$dyau?^`vj?!<z#laW8)f|exgVxM;9Hip9j)o%K*?XDP;VS&#2!>9Eq&12M2AA8bt4a~><*+SKo(I^dT_5Ya#4_-YH4625&*<?n9H^gah5#L1Z>WQ-iG^dO#PbqZIBjB;<x?d(?-Tb>ogS15tyM7&Zj1Z}WVadAXOfd?{1~#;4<NzmQaBmsRCXmzY~?shbju)P65G&?!LjFCX(y!uTH>aT<+w`nxxXK(7OhYFZBUySS#bj?KG%o!faRD>u$|x^mrGQM^?bIc$sPW|XEBN81eetiaa{Mpe~K%%vSIh_`FxJvC~hSGB?|+Kv*;oRw_FmJ7}6P|7-6nX{(W*nK)liisg!>^8gg29W#(MxPg6?C1v{K9qSjJZjoS-C16JaKp_b-S;9v#btK2s3ALuq1Xw$P&pPMjwno(tH&AU8{3cPO9g`C`3l{iOizoeUdoDy>ok`}-jb^(s<Ryd`*RsNcV^;OM&wisd{Imhi7BKx!^fhPO8dr4kwrki(ynW+a1VaQ29`%N}2T=UrBjHWJ-dN0EjuN^m-hHzYmw2YZXAVTECeKjLUQ~zUC@zfsbkp3T6h~Bv)Gtp_55^UVH@iS7TJi%|T-Hq^p*IP&U!oLQF(Z4lLLN<CCkD)&}wTO6rKAO9PAE%q?6;ZTBbCHN^+P(GyY&r3#m7Gha<zZU?Td6c->0U$lX*+AQ<}FLD97y8YSw}Lc-J-El{2vl^$mb7Y9?aQ55j!YKzw;v!o^|Lroj<NZV9x<ETOb*<96;Nfaxff=z&uK^4X%|U=L?O%9hQ&IlJ#!9Z#}k%Jz$%0YE37@vrl5Q)H6Zm`LEAj&w<>3K*+(s08KUPh-jQqEpG--2L3Th5qvJ9Df%#3qvQtQ4v|s@!+HgPntd{u4a1eODYKcXX2gy7jr%<*q~X?}Ua0+(9{ZA|40CKWi*3KkSDHwLt#Z;yUAGNodt$)8S0>Wl!H-btBnytND9H2XZzb{nLlhO`1Bds5OG!uRT4Tm&Iyg61jTb5TSg~;=BS5WMc)MX#^k{PBProL}5C(=_)s`#x=;o}L>{_UBE{nwBBrU63>bP!WPc}>*(%z~_jBT1mZ6e@xWTgy=Lx=NVE4}Lbs;zBe6Zg~cP2f>v9|aY&qe)c^$m0U4G|O}*{;_NuBJ8g)=c#z4nTTI8G8h(q=h3x;2G-Lsj4uGwqV1q~5W}E0M%EaA6lq9`0<&K5Cb~#iH5%2rydZ>#p|oJA{yD?i%vP3Pw>#>{*LicaL+mSzO&J0JTwS9FcU7~$48Os}k`(h=LEwX}t7rSk;*KQjUH?84jEuwDqXt~q*%m}N47&3s19i@<Uer%QWWKqiw<W!K`ER4PwChBtS)Ae@hd6fGrzA(<B6E$6Cn%&m1YdZ}B_be2?SO#l>3!{Hk2p5c2@H9pq(f0nC=|`}@>xFe!-~FxPO!j5Igc!IuHsI&unjRe>QR?_mVf6W*3Z^4BzbEnR84hvgiy1?@HKD@mGXn-oJ<4`d7=NUA~X<p*-$$H7ccjS+`KHqS{6dh1Tqd2XswJPR5qPm(vPgxQ*zlLr#QEg^iYWcM<UCi73JJ4B`Au>VPH1|d4Z$Te71FnP@ddVO%9GOrk%UoAgB!7p^y%v3FF_oiXL+=$Ap|RcH0VHwUS6oppQDMWe6d5qI|H0KxW^*G5Pmp2!<Q_``Zic{O(}wNNO=D6>p+oF!Xbj#STlE<nt*X|0(xw>wUNue#|e>9beWJYAycJlKHOooSOV5sY>DjCF^(q!;NevBHAm#w6?1Rb>}>V(=-6uiAZg4?2Z4~z3X=e@Nc_6NaZ=YG&7YsPBcfJ;b}bI=={_KMq3<oX07Ybf@27ePxRW;jR{%7)|6a})5iq+H=<Z-q6LuAU-KXHaMLZEi9N2J+!2bY@zqmEg731j)BfKMy*Q!5{DTC2=lr?K_c>uve6J<yi0~+j*<4aV9Q`Zx2>8p|CtWV4B_Q|1&!~9B(YY+ZC;Xovr-Cfpnt!^&@-M#Hez5A{rn8JX?zOTc2)a{$xGq%k(oiidH7)w*+{w5X$LFU%S(RZgI2?!7UP$geQxq$j5HeNEM}H#_cLhYVB+In*%+eHL_B(<4J~z;j;eB7dnEU7aowQA5B$GiS$v1Nq<stF>HL!b?J70DDf8tuf_4qa7<rx$;XbAH6ZMz9CjaG2`tDWRC$Zs;*0Jma@MW39fTrJ)E5Gr-0of-rU#1B`B=}Lf3+90RM_-c-HE;WY-pRLDVZ6KtuFZE=Rsvh6T&x8t=|K=ATo1k*Si>)KtHV;}sUGsl`EHo<2VbD!m(SckW(Wcoi5i%fHFn7}N9sIaeFEk%1F!%qOs!>P$6yv&qz}36I6BKn$lF|e%_&Z1EL!IJG)6iG{zc%{2>#rTjCA=Qa#*9*o@*-5h?*TO+^qV7#h1~ifLei?m$chs_GJ_$v0p@-X2L%keD)9TkaoZPcH;;z7N#rmhBgLCoRlyAb6Sm&oI_>ihvq6U()QEw=PM|I{eFos4F<FApbF~@t5lhp6w1MO#n>oHE*GVjuqfNu!RYqtA9d#SW!g4(~ZXfgeAA5BLl59r(dy`Fy&3k`T-tjPyW90e!glcE<XXER@X$OWYH$Fo*bS+0JXPL<V>0m=E89<sx&8|-|p}HiT{sm=fSuR54CB>@MDdhHb6T)=>4XXIhb^MIV=?nt$!x=VJ){rMF7EySd3A3jv@~sYtBVDDY|7{9l7<Voe`IJkWPI_lhvWiLOnL-Q$5uz7+l9aadralE+KFtx+q79K#tJ3(b0UE7(f?(oui`Uw?*IUV<;qvlSB}})+AfR&hds>FZL=E%RmbKabIeYNuhWZGD)pS&5JM<WXi@YLE*Y~KOSNgZ~p{2<^R(!Ke0-Ma86S77&!eB(_-)q@G({2CRbH2TF|I%^1{wd+{hNN|4wh=<il{?J7o!c{p<9jeW?g=^I0pQd>1ye~^Ob;>BQ?yeMa-0;qDBlP`0bHejl@0bP^VSvM#ZHJB8Bx0mP%&n>E$%|#)ggQ9z|a+5M#RRROF29_<b!z#{Ptx_3iKq$e|ANty3u+l0>L84XPiSKy8ya^1~^4+C6<2l&<@u$3rM{o<zu&3!l))X-j`7_r_B3bSmMd65X?*c)Jf3`MZGBd88KIakr5NWLRKgdcBogX$HJs+UGh!&oyz8d42&>Uw4X~rsKYR%+E|CP5EI+-U7OnG>Of6qH~`M%AfZF|7YeDeGfV4@qtBZ!FMu*KHOA3-PYldkjH*QLF6I?f35>9-P2|TG(Kmn4INzZGEGCM4gKebpc3|5Gl8>rq>qL!J^wU98-jO|(+s8?3IPxIuewVQu<4aZI)rK8}|7?2vsDS#+1*HBAuWoS&h`{T|3DACUzW9kjt0p0YaX2|v$<M;sr>RUV{)*MXe|_}%_vqR%mh|Z2w!~a3&i!>jr};f(JWGRJlOyN=fGjhpat5PGk0i4cT`4JFf?mI;$Ni&DH}bJd9q*g%tu@}0N)ZNBWb@EJV5_nPD*wCz*kwyV)(RL`2ucsvDC55CC<)mh(KIvxz70lv#7A+%nI63^hFkFVwi{X{AXSwrudZ6TJbhV~DmEM{ReC3HNC&Fs@7cyxrXxcTWs0nqJOoJOd(y&MPuZBHpLLW@L}w$TvkoeU?kSu!*|ydwnZrdu21Rh>3kI19-HpuWFW*lHshtP&o`*L5FW$7@cJ6!u^4bxY2?9e6DvcY7*QE1>`PLo^HiOVq&jdQq`I2$X5eUhwR`bcdB0Eu+hJH=o4`#YkAwr0g+*=J2Wga^MC=tcLiaiB&qS9^|Qw0kX5VuNdOmV`?%kuTs({V+;wm{W&k6`9xN-JLsPQZ%GJUNE2zBXefE%Sas#iF&202o%m<cdCroL=XJ#VPB;M+p&8WZUEAPr!ywnc~IocGuStmpu#`wV0j5a_BDccXic61_e`hJf#SHkg*}v<h!(!8@upXt6?L_arBF{>VEk3CvE_`JEs?YWMT_<1v`>9z*ePAv_(VC=DN)m1g{b(5~$2{nWV}kMoH@xv%~iDlyTG0{~ylycf;f7rSSK1vdiHG?<*#)!?z8X#nAMGNbqxcc}Wkl;kQAyrNy_$?#n4Y7txhjiABqzFIy#KCpn*V`F!&ppBS1@b}%&-q+BH=Y)M+ygk-f6-w79j?%YqVthx-LEG}X)IFQW*JJ1Qi4Y8IQyzW3@zm(Bf4&<qeZdY1{nQ9PRImkgP10H^mgx$54wCe+B)=Xtkk@OW4?(iveA;|8B3&DG&o7&^9ugqc=STL5lXbxY>!FqTj0JlbcVn_%oy$d4=iKx#lO|Rcd4I608VLHCkfk6OFd>Zkc;r)RbzEa%n%*&LX8Uzso_yLnARxY;m=$UTwZafVmo2-(1Hv9^}A`Dk{?7Pq!V7r5uct+rSt)}_i$LQyVR<E_XUSzGyr(>G}W5)9f(a|5X*)n%-<u@`&buRyO3u0Y!qGRd`UCiJ%P}hXc-}-YlIq~`W98?AD3^o~fS4FF#A!sz)Du0DeQ47rXvl1@-$q<->;Diu->|b}ussob$7n+3ru|TmJGY_AK>ZOE+qXAuZI8T~1^9*raz}M(J?Q1GyGU#-H5^85b2;k+j=iiv2y<Kke4bPNQLcPv0biy^Easv)D53cbjGdpskNPYhXD@#D~0=D?I>~!*Z(HWUenMJBZRKA2Sr{u;I2{g0S&r!^^CqW)?<!PYKy*U02ZzeaqB22h+P}ktC7e5TTYZ?<-R>X0X&H*QQG=`%+D~6Q4t!|xk>yFlf|G{dSl)#_GsMf;c^ct%05S&z^Wl6;zbUFfp78NUk4}(=;f|0FeFbvQRPYo2BcMN5XVF`;1ZZlgknkLO*@u%!*2O(#+Ymvem-;-CVmbD|V80j~#uu&gS7gy;_7#}(4JGTe`ZKOIJS)nozj<CTS@E1A;X1DN<L*Wcv^8wiD=e|kV0?O*$y0XCAV|o``q7Ba2TJZipUeg9wJAx*GK`J5u9)wT#JoSc)nbXRMPYIcZ^{DtMMfG<DblQxKmt#!uHsd6IG@DqfJ0fop%l9B?3R&Yi;JLPC6D0Q%o`X<0{ts15@tp%$hPhMR8D3kqDAjP&8-2UjUK8$I9DZjcMUFlh=zduz34wDVOvV?$9nbYae9gaCl63xx#3(sOxb-+*YA!WLo-Mzo09$tCy3r{{BoBdGw_aaGn<cf=Ej0Q^y=3V+G8lo1^&qwt3{;GTc1MVoawizMUWTV(+zf~xkLyB+$~dR1&ZH@f8fK!_wHuY+PayhqAYy?!u+&ypXn|)TR|5_TFQT!Q^=6J42A&xy4jaY~+TZ#H#$`;kVj0j{xM~K%N9^y&E2VZm0=5ywOvRUtB{+M`XHi&S0w--NG0(eV={%Lx7mwx0f1s-s;l&+6ppHIp$)xXL=6b*6UIxe>ZY82(4*L0G!8<5`+dOWFesQo%3t1I_k11!P?SWkM>QKk${mFEHwOUj~*|GzMc^)Q)7_Wjix3eCH-fbAQ80{MIKA%Mqw+xm$yAU|&IqUbLM5s0qGJ<@+BHF0`cpdeC3j39N+q!^|5p0)fIpP_E@Z9u8<+hZ(Y1zXkUySDOQ3AFtj*e3+FJE`H6GZThSh+CtB-7cDVq`G-Y;ZlYlC5Ukc$H)^LZZeTLR{xmq@@z!TFxWfH#Nz~k}hj4#hc)WrUGg?EmSk<81FfGRU4+r82+?!+fzEB+>dFsE_ez%Z4dm`dj_V>Td7Z$%h4`%@h-0cF*B7u8)%?uK5ERpaQz^wvY|5xk<j}0S%J`29PA+=PJ9Ka^+3_Rw07y*#;BLy^nHBeo~#Rr4p3+>NF5zW)YPpo@FFZ<1xYgL{)xM(OX_;4k~he}#Z_odZqUz%?>s5b%R?xLrNQf<ur@MAk%u?Mp&&|IVWe3Cb#c`vlh-kQ!pF}Na9*R1mI@IyEr%+-6tZ%S@y0m1zNIkF0{Mj;gCfb4xIC_Bo#=8#CHe;CK^`lp6G!Nc@Bvg$&4Kw|EnVpWe&+xy20}gw;&cp3ITc&07?cF;3=9YF5kvb^*h^@4+qQDf;e~3r4|L1e*zc1(Xh72_a$C$DlSm&Q!@t8IWOB*$-wNw}U@8$<*NY|61cA2<k}&n}MX`24=Ynkc!+Mg_sKcm~hPF@q;A(4sx5!FKsyp?WH?BYNSBiaI`TSvMbt^&>c!-m?;JM1GGKg6Z12gy%mNAWhA~<yg1Wd3d{g^_T06>@&R(JroRzGP1+R!?L{T7+IqDP9||M2h6WD|SIHptWRL-L%P-$@SH>uP-Y_uRz>r_|rmZ8P%V>!EX;DS$ven~bPg%n$S*K$=A$X+PBDd9#4NwdQy+x5Eq=09{1Z(8D+FJN2K~q}-V*%47Dah-_|g>YfM3sQ+b5tWY$yS;+Z!^Mbn*Bf#?TIKjT(g`KVSbJS!I%wikG$jOU5-Kd71Xbk26B|Ygu>(&M3pz(7CzS<9Y9|%fBbU~I~QEjmg1^>o*1^D^;?l%!ojZ7N_Ym<W-Wm+WyCD7IKd)ql0V%8=oYu+aV|MGm5EP372UqTYLi9pEHJPVo3wI0qEt^wqU$;-drDKQn>1pnYOo;_rRXq9B{GMLfpgt%cGx`%@CpLy~OpW2&{UznG0cb`?nWkTBOx&nuMq?y^^Ad4s3aJy!law5fM$ajLyR_fmiR34IsL>bNhcRPY|k%lU9hJqIR#@}!Uz%=o-T`$*dsQ#L|S`{Kk^2uVCJ2vtmysm<1HEw5?F4UwS8e!!U&nRpb!)sydWyks{)+OY#-e}u_LM4!=5$fFwIT4K??q*K=*bIZZ-%ue3MlDvqX3~1*s1VuSYoft4CjXmgsmFoql#$ncXv2IHeVPcnYajVD4V=SYdEoq-HNSb&+y3|MS3<TX4#}G1-T;xHNKx#aQzYAc6HWFQVkfV;m^h$STZd{^;Ta&IUcit>s^MiKQowZD^$Q3FD%AT-;Qb{XXQ_&pAa*K~XI`Qrm-poH*@Ujb(sw+4j|el!&nh`L(y#M}1^^*P2ZW?s!g&&>I>^*DXtwt}H%zJ8lZhVAHo6%(bJFAev7DmWqKEE99upU>H)cd#nYk&^zUf1xFZ;q)i%Z-zB0o|tG62>h2VgxBFkHw(;maFbj7A&arUl>C<8pi+p)<hm+f5g5d;*u#`;zXG`Q|$g6Z35URAnV0miX;BV&Ps~`>q%g;h01*b%nW$Co`plaG&ZLiP1-QvAB)(P*hAElW($);GmwcURoZ**bjky+CyAC6rV&14Ogxo%7LADe=UNNs*XX7;X$+h(rD+3a&8NY5Gcu5`H9kJLrb)M2Pb1t_TL409(Q1D)$)T-S2ROipD;%UqQUx$={YY7Y+k3YvDI{mvBG4hQ3&O!r=OgDHCGuOmGBxD0MXxWOoNN>{8T8uPRs^V&Aqmq1R+Yl+qayuQ<5-7aA^D0#Fbg&FpLgIq`&+0V@f_5M1@QKXok3(7ZD}s+?+q2q@U%ATrXt^`~6r)tXDSAZ3sVJ9cjlod2^QmG92_EJre6UiiCLz14|PL;XZ*t*m^YFv3aO#5G=TY4X!6EwuW~ouXU4M9`fiG8;~+XkS&eh50Re<f8>kQOz2=QMQ;9Zax5a0xgF(cH9yX7DKIKfy*~cc&%?QFJ=dijm#BLxc3nu;_>-#GSxRXdtW}YR>J179xMuVaD9tS0`cZxkV??SX6nsP5-n1}FZ1fh#^Uqf?KJ9{O3itq0-h-y1*zf`-kTpxss1w8Vo5D9d(l0cubx29ag0;re`H8)d@2%8|KbvO|Vpe3nvk99Ds!}S92mqdiHiAM|CCGZ@02<}0uC*U1prY&9&_{_3&C>$;-}m||RvT+~p_t)OxrTLl%AV6db0j4}ZpAZ>JU7}N;Rr-)7Xc*U?O$L7JyvQ|btLu!^4L8sEb#lF-%wkBu<{!wLkdWL3HZ=2!v#~snfi(rC`aWdP8(s+X0X)I_pkY<lZ@KVa8sQdJcKDA5;apx6%yH3ufE!FbH_@%C3XwcXZi2Gd}5Uvo9*#B5BiBY{zfmI!v<0UdMEl&?^E75!5EtWEA;nw_m!)LSxH_ECaE;nzRLCP1qv+aEaB_0iCgvQk=z2{xqWH)(=F)fag{0j+WS{x_}B(P<J}567r|$$67YxaTE`yA-2UO8Q!Or%l4T$Z0G@*(*yiB@oxL#C#q~W`Hrvy@bRxF;(#q$Z2R<9lcFaBwh8MUQ)=6kdZz6i<86z^HG}w^7SVB9kFc<aXs7;%9U-#Uxr49X~{=|$90;6>$A?t~Pf=5?3iqAhcTR%}?=D1MvPpK1)C@|~*{Q&smU(wN?EKsW8x^93(@?Cxv!S@-ZOLQ)qv%v)ixbv0eKM3b_%JH=EpTY&xbpj*O8&7$0CaJfl4?c`Z;Dh;6CQx%YJ%K^47n8y|q=O~Q-Lp3{aV4IJa|HfO_Apc3K<AVFFV_d&;&kcu5u<nW8dI8nYHhzWxTP;pezrpNv=8=cl{?y>*9P+JX|mh6zpRDGf09g1iGDnWZ3I>|KI1XidO}}_v?_iGjFv-rwh`8o0LZ_D`@f=v2c`kSG{{;tN%PzT1Wpr<C?mT{nqdtp(LxD@i|)Z*3u0$5TCzu<jmtJ^Z6t;U-Zqv-6p<uu!{68Wk)GSYxmiVK3RS&X1r?~Lv2-NyrND{dliQPboH&){Td3uwm|i;$s{~dDq_@N>)Hoc2L<~C=H1mgGlAbwxo5!h6_rD^7ny2!j;kza?9jJE&Vkoz%v9_|4zAv$|B=Z)p4)!+tixHC72#Z9$*hNh4Fu3SjyjAh{Kl?;&((}8(M%a>>P;iSHvtf@)b+s-BX0Q4`s7~?bQ&x!*2ye2VU@49H%x~tzK*~NB4Dz+3YQm087^(*KRsppQZXhOtC9G&;ib)Np?T_8qt3TF2I_9t8T(qbus!Ta1C<0{WNteXx98Y3|n!nl#Vx(*b#)uFMo3IYHa2%>fo@S2sNIQpUTJjQ|-$akG?{NriFOtIXn+psk$q*fMEwci&s^4YH?6-fn+#2)faXz<sg`&;6$yX21M%yOwQiL#<$XX~o&CQVK`W_ri8_g#IuQLW3DB^)7H17j`cti+=W^55ab?XYqm=4T8VTBQViKqMoFago%Z{^QlTry$#5OoZ%S&4@lm_#j!e?@wW*N#p;;=zJ7nTM?#T9tU(b5F#v*X^5<LRT=5<W6%s-f0uK;|F6tMxvBDa-X)ySStk{q~LEzOde_8g5}%>bvx*co=1rp%h+|>QS930&JrCQCk6#rz`YCt2ORZI|GP61tgVaRXPov3V^c4|nNHHLjQR8XhR$IyZKv1k#KdyOYe1O1XLYoK48KdDxTrYP0F=?YJ7ZD#=ad|u<SMcW8M9INsr$9FOclP$G8oxbU`f%0`SUr1zWj=)s2=@v6>;ZgLE41=Y!pbcsF*a}Ped!``~m7FJs7TW;2(R$OBGM%ktWrVk~U6G7NBEu_JfaLUKx*WUp&@}{{t5`3#6q0ey!YCe9(cD@(lyE`f{@SX40Ie=`{n}$62rg=o?ERM;-ar2-DONI-GR6$m~_rWX8V$cWw6I*#5&+(Sqmx2F`tsi_Y8IC9*NC-)6TT_?E|J7zlxNQ=Q-eVsw1rCpD<e(v*?tcFWk@O1ImUKjk%^Fp-ykM1$K2;-p2`)HYcb>&xASx%2|C%zx%Aba}DSJnCd24^?9LPoZ7vV1#}aEcGUK6M8b1ClNR&u1q!k=X;LM24e-2hn`;eB7VsHkUs;W>$g`(h~+8DKoIt|I`+jp;9yL04}!>t1kVKMM5HC2=I)&$5?-)1D{oKd)@Vc-Rs9n#1HdWJ0j^J}C<gytejvls2kzpZn$u&#;j#ezp`n)54>WR0*iqj#&=gh9vK4RLWul_Vx(!~k<^$y>VU<~DlIxv)n{><2lbL&}XRf;vYa1bZY9>Bk3q=7IBhY6IeqVFw`IYt14rKCIsP)ohcJF$ywMXhdQ;<)Lw2J8^ya>wIyJ-PTnYTXlk{V7Y#k$nYq;wrVP!l@B#>Kw*{VbAtLDc9QpSA<)Ss9Fw=$Zdd<M7YgASx@xZk*#d;o>|{<I5&J%#SMdy{qy*w@rV9s^gT6#8^el-NJm2m&TpQhccRGS1YRo;9ZL{8MV|&eXsI02H`!NvV{^H(waRTaR#hM|82cNjPQUu+;p8%3~{6ca5!*|#*|@vy7M2r@@O0Z7U?~J*${Wg<qV$ujXdb_HA#Zk3ON9g68N-u=h;rgj=C8Z5N1zJmSff}D&5QW5s942Ny_a7nz8-;C`|^X8+;0VZ+Y(VVY(UjPg4GAWuma<QQZ|VQ%5E;cD#D~Mr4hx4p}9aq>hOds?>M(EnS4X=)=c=N7|6VVJtxuGxn6;k}*bP?_ve^4;^&HrcUBN(=p@Uhd8Y|gbriHgQ;oSVFxbExJb=svmk(5%Dq39%9d~HGfD@zG9W_+a*k@;Juw8HWk4p~kyU|3^&U!@sFxoO_%OovwQYcHaD$miGE_$czu-0|a%ri%%gIinSi|vv(8fO1g(|*~N9XyDtA;R0k_gxd@d%nPtphnC!q!n=)wZ#j4+jy&Y?QIj3U86V#+zCUh2ZOO_6O{1AVrDE`DH$P&p*jQm|P*%sbe1EsGgB(CS;>qWFdPyqv@4dxNHLosT9w3Hs#QCnh=e>q^mlE7`uN*iXyJfB8Nh)>|@#bR1Gy8L4<r{j7R^lw0WK6ilz<gA6a~SYZ#fBVTSWH!q$=BP7SJ+Jqy>(noXsW5bn`a?=t`t%Bwu?62t<*@O{51bYXfbTsN)b7=+_Je+>k5yC8wWBAJ(MeqUv>Iaqt|Iit^mvPGhzy4irNW~p;S)Ax~M;kxd@W@PNB!TmQ7cKT{HfANt6Piy>@i?83WsmfpAc8&+N*C4u_KYup2JcmkNk<Jh%?uP_hh9&P(UT7`^15A8P@}YU}$^eu2>+#4E1hs+@IjTSr3Yyc~OK1qYcmVj6a<Fvo_^W~*%B=w>4wr6f41u~007z)gG4f!I_uDL|FP@Q$C%s~?fN;M)wkJ0tXbDbiYy#Y;mN&jDZMFFb(y?R~$gAMSD(svi1e`@!fhGl}B&cnFfep%+`FN*EmevEaSiB_7D8~s!EsDFsL@{6}^Jh+LgmBgr)+|OoSqpd&h&Ef3H3^m!lZzgcn2^i_OoWu1xt?V%AinmX8OQX@3b_zKarffs{H%cv<+=Q%cXwhV3M&~0Q1g=>o%6KF&aFxbKAS&=4P_<OuWJ&GN@Q&O+r@%qhA)XSjHUv(ya3UA8hThB9mV)i;m2r#x+MozXenADjT3Xw!)CCJt-##*q*U{;4O2M8r0QN|?zGJj2PWvf{4n{_fvH|vfJk0P{oGERA{|(+6hmxej-x8oM0Al{?DgwBHV)J0{4=ge-P8EKYXt+(v6&aqPv9L7jmBWSl}M-@UGjH(#rn6X)G>&lfKTkcA?h3~VQ=qCftk_D5uT}@m1obm<dPK0-j3x>Z;CNbLTnMV+FmoUVMD$03+Lw?RNBY|idv}g>r*RfGvRMJf#1SQH))XQwB645m}TuYIeDS?HkI&1_N36I5}DxS+OEq~>v^P$Uc3Kk=^ltN$qv}M{IL{G-GnO8T$zS=*~`-JyOVjKszPJS)ulhl;5af%dHfB6<sM%{IX6Et{(NWm5|oX^mKUy*8eVn$jy3_mbM%0T+)9-D0;?vaA}#AAD5ZsBP{>om)<+GN2HQ%yCe}S2LeTE-m;=oPBuQ#eq6;X+p1lQ{VV=R?=0*JgP8VID<{kzEo`$$`G*d)3Fm2%+_+Yp$h;n};B~O~tEtEE~lvO@XUpdC6(3V1Y3zol--c?GPXV0ie_2+FBuHY|H0T<pwjO22`rb5YZ(#npQl67;g4yH}Wv~9MNN=y|octY^r_MB=OGW&zhhR^3JFy5Rh#K%(A3+1#oZSwd?;IPUc@}yRyt7a<FWX^>Hu8Behud_N`W7j|Oj4@<WO(dM=mv8ij`gmZqg>jVs@#F3qtB_>hOdB!PTeR$-*anLep|+51RC<$10*fMS;f+s_WlgXYz2fX>8|_MRB@!3MKUc&*jM;in>pR)rY^j(6#{rghLZecn?I&Ui4>5gFl}4x6uv}*zRyqZrveG6G9I-mJf#0f<(KqP~rF4c^D&&d5>46!Y)@}+9drp66rSZ9TknIJ#e_XKJJjGSyTp{8V?_D?YB?8mn5lC2`47@gK;y!S*yag@CGukmQ-*XMO8GdklEl@<kH;eBIBHQv}oyj!7BuVOrFep(>Tt0?;SB&Y}&_m&)xIO2&4LZyd(FjS%jPO3LT&3So<++o-ly=oS?2&OUk|A!du@(ul=RVR_q1#93R3|5vx%ZH~;a8i8<4&rY)-&rbjeYyjsP^(~%Lj~dS}#~ManIR0n{q|((2o^!1xK^C(}a9ut*o?BqWQcmUM0&V8yI5lsES|r-~z%9VY!CLKRcrLE_T%qyHWnh1q+k6P|GK!GoP<RvkM8)25M?cuR|z-`19>x=gs5Eb5QdfkOc0-2wM2ZIz<*_a=qm6EGX#_B3dpHo4hoWJ?r)&_5JVa#9-5c36kup6btUv)6|2Y2A>ha^ztgR#n>`*zMW=qE;H8-X~>~!`bDZ}RLMUwrKkY9F(p^PllALQ(W?e3V#elrt{^hSf%Yqxwr=imQ_z3U?(bah*UJ-)*338yOdXEAtipXAdZT`q?q5gC1L_kPJmM8UFDJje_VJ_nrw2D5`3HtL0MhPMe=^Oa%;k;&cfOtMQ|Kn{Bg|VbAH=Go1B_Cvxxf9olvo4xRhBa1?A|WU%LlxrL83ArYg_efeNOt<X7yPMQlCfnp14w^rEu+*TT0?)kMM-ojyKS`TVQStJ>VOIh==}w9Hi{txK?$-9b$jOL`MjgM0nhRMn=({p8jt}x5v#Bcm(P|#qOi7O(Z?UXF10j7db%wlARf$g*Bi3Xu4`JPppO3Cn`Oc6r_6;@YBY^TCxAnBc@JVR%F_#V;W?(2o;5ekEK%4HR5+Y%&Mp=S=L@!>K5kR3P~qQ(;K4jW4T8nqJA+i+n2N5Xv-J0iazSa<RkUt`EIUiMeDj1>L6X1Hs?sC22MyO5hmP$Z2YtHyPcd9BxV=gq(r&X%g0cxepGS2`lfJ<5D2vY2P{_drV$Coq`F2K<HeGZ`mo#ij?U=|0|%{??NrQNxXS95<$xXVJae=gLVm|zTQrApH{LuB3<2DL9FmFGfvyh<XCt?H4RT%`j$T;l{)kEDdTU!nN=K(wGM3$<+(}AMA%F}EecH6YJHP}tWVM_-LwiSP?Syaov4^^mS9@UYhoXmVx?zZCMMT5Q6=D|TKtlMW<y<5qQPpK3oWJXx{Y;!ZE|VFLn(9lLY;`GbL>P)1FRBt@GYVUi*(#F{8CLFGL%FK%7d)U9Oa6f>mv?9#tg!bAmCyqb{9t?LO1-1(&|}YtEfMlXR+PDk`baYw8(I31ZkHTQ@RC+UF;A2YWEvxR!RS1wH)frG^EYK7Bg4(t#VxDS)UdvC>X6W}e%9+Qx%V4Ucc;-!N|5TuaqK#Vr1Kz@XzfviBYh;bK36aoR(065y5B17xGMuRw?5tF_3v}3zdOaDpmOYdiymi)a;Q6cn?u@#!v}cu+6V+^7E$fGPTe1u!&zV7Z8*pZgi%`_*v&XpX^2kO_ZOWT#x1h=<#&qzgF;pXM%i{E%$*pS{<-%4*&s&X@dp1Br+EpL;wFiVUeK{$<<OkA3Nu+h(=zsOv;cXz;wUG3znWAA?cvw?dsgUZeZki%IPUxI!Zl}i+9$LWHoce~OYy8lJ;+?o8+}oC>K6aY-Y{mPXLa%f>zX*tn2Y~-PqF5>TU>t*y>^+a{Z>lV(IFnA9KtIkZxKi?4%jcY&2kZGdY4PbbI*nbSMT`2I3Q=fE-quQWx^N;k7gZ@jCgY+JT(xc!xViVj&|I$pKn&4e9OvrIQJ;o4GkQ?Zf&F>BS~<Sx`Sis_?vc&@k**_zZ|;egu7LUs9_dc*kN8qNN|6X>m;2|h}-vC;bFqn1_{pl2t$imZ8d!FX7`25UV23E)JCOJL(JgnBtx6BA^c3OT^8EZfNll4nk6Jy<S=JU8#bcJp6K@5|Hx+0BarFh=FZIdKU;ai@b4wO9I(-Dm}V3$R~aUDVRW;axl@vEqMWA+<HGIZTKEIMc0O8s<N$-`x+=eN++xtYAyDnZ1Yh4T<!sH`44DM%_ffRTX)q~B&XFb2;Qe4m6T>D7njYNsys!EC8&lo8gT@^pIQJO)TB|V`$u!x+PBZknuVwqJ7Ob7B1jE7<euRy(2jE*9@{JN^T1Oy38%7UHGSu&NeDM$LRtK&0i%0lk?TY^E{ki>=D@({NEQvksIG3E&%cQiLUL9x*xnkFrJu0>BFq)1pf|L;)=C2)#;eq7{r5}DYC^7OP)|*)vm6b`0-i_!hY00hEYJCDSQFbf6ODl5($H&l_w%7474jbqo2yM|~J88AkO?k?o-WKmE_{$&)wcGvqHF>+;L86*4_h5MpSvg@7aQ5Rdx55e8N}{rfQYbvUMk29PD>F&u6;hs<IYhyI78ry^i;~$Tt-`$-hLx^+*eNX<Mq>@o<*O<AU5PD%A_(z<za^IUIn&_XF1jtHt+i3Gh|*G~DVKjqp~Fshpi`R?ro#+}J)(C}(Xt9&nvW4dFkz46*u8xPLq<Q6;}s=Z5FnZ9xb#{DiZkj!G#)a$bU@_>Rmo);JsX&-9YXWTWGX*B^w;HbqtCS*)vVvkvtR>4^OMc9RLaGpbE<b6uA@T(uAwzN%&2u?cadA!KHQ1j7@A(6st0F-!E#eF1Ef4JI7RqB`G)BmA4PnbYtOyh!q=KL(X)Ky^{quw2U|tSQ%sv3SKhJJ&i-3y&+^R3$G+dArFvGo|4M6MJ8LoE*xcf{X{o!+kZmZS$|sf@ejvVu%6udSVt9BZJPovPD%}m$-5RD)I-2c*0sW`fA!FcuiZC(v6!30fRi7{I2biNQGJJ@fls1dYcGXM`ZfOq62D?Mrb(WcH&V$nH)rX*Bw4d2F{EjLuUCr6BAHG)BF!{(uUchUiPbxrvK&^M8)YL>qo}hu%0%d9d=Qo_8ms|K}Xr1!+?+f3n;+#b|F=Ts3PSo_UzYyM)g>OgWSq<_5_W{dfa~Xz;onaLSeM7e|2iB<O{KnHxSL@dNwh)3dxYe~syYc$42i9=FDAK-EUVd|KD!KCJKvXvqGwGz}$~SUzNuBJ&Z9!4(eWZj_7#M%xDab)=P8=|TB<}7{3GeK%Y+sd<qzR*lJ5q=G=V=;68Cf9{FyN29)a-4J!UiCF`p9fV=6lv|ItP~fy?7hx_~(7bwAV4flZ%F(48z3pbV5yi=d#nMs8*-D)5O~q87|oETX7{qItp>n0r{9CplV7$bvKC&#<bRp?aw3Pzb!G+I^nMJc)7Te-sMGbW9%V(Ui1e@mn9;k83Trg0~c^^`0J{2;qX-2<4?tBH*<Ybs&;*hQ^!KoBOar{(jZ-5mU2dwz;V2+I5{Nis^S^{U`^GO6X;3{65fF3{6DBM&`fy@uA)Bz4$<gx^mEwK9(s$9;E(c$C8b+Sv-nP?H9ytfpCq$<!xm-@88JK!0f#xd7S(z16Gx469#8k_>(si(O+bDYn&Bl@d4d95OT~wCq_ev;@#YB%$w6V0+3DVR{s<MEQ}q{zkO98T#7^JO4;)QkfY`)=NRY=BoZaCx_}(H4WJXm_XoJ`|X5~FGmW$-Z7mg5gK?3USJ4qCAl_FC;U)^(hBM;D3@Zt!o+jCjcMvh?vM2TxOEJss9su!&8$07=&5x%XXt!`vW^{W$Iu5U-rmhcA81C;oFbr16f%4hKt3=}Gv#kYCJV0Jo!=iVw*ATfDOBdGyYnhC(~d^|CI7o!3~0X0J(QLb4PRd;Be0rGadtrimJoAj2J2$ZMEVzEk1k1+JL_%VkOcDBWd@K4<xk8=ut_$x<wo|`BO*??z?o?nz2H#tYR?5v%%UH7(;ulZA5ND(7$w#SV)N3;6p6JwCy#$@F{;0iC!LDojbHRdmSpBn8^6b3WhP+Z4z991{e<UUt6>i{B<6$w|`515`!DR4z$bU$(p)#<Km4Q7a=1UoSnllp6yNMA?4b)4k49ykhydvO4_E#br6hoW2%*qES>o5&1BO|WFR*o}iT@ffNQ$};c5G3g4?Z~AA-Hnv(;<IpU0jAhn-r6U6pTmm1gm*`W)4`GdGwXpwxAfi@HM)dKtnSQ?FlUn*vS0nxh!1UN}7+ZiBX{SMQGpRhvkEo+6GI;HAI3H{3DY03oTQxvb!DAd*;9s{Je5br-S0=oFRF*>;Ugq<a`xqze<PfO%GvRR}jBas!$!d_baz`^c@MN8<bt(lc+E0}#FLo(87fj}gvcJsO@*aBi=c*c}%RMh2KCa4gSmR2T=Y2!t`aUWTj|Iq1^HgNJ94LbUX!oHE#gr<4MeybU>`zwCC^a10CJR@}JJj+6b)_A?Wo6tti`*fAnLhwN*@AU&co1T5RI{VPRAm#1*n|#QLV_^BbWi0%T$PJWGqh&JBD{#RdEP4R31f6mNFtUlsAk`?mMuQ}=BZuw6`hCURe{nBZzhbN3J<g<Nd;E~58r|ope;bWoV+P0HPRSfeYFT+|H}j7B9xADb-;UrK#KyM53e2$;(~MRdpQi+!-#cq^26^(WF;D?ppmr9M6AwmVHNMBDiWu?q2NVna=621aa)yf^+<J2D3SCQWa8`8W#`7-mW-SwBoU;pfPkkQ9grWs#;ZXvPsP*JMYqXRJ}8F8Kd7ZWCZ>w0)CW68Bd};&FhQ(QGaJGD(N_-5fD%l`3CTvIc4zp$zaGvV{5>iNW5ZGDMR5Z$Vs#W^o{5#=)$s%reC^3{UsMaXqX~7PWBK-O3cyx6Llag@B9<K=>a%U<CPf6X?$HDyk@TkUd^XYt6~JaZ@%V2X!b3>oM>G9n8f|YjdXB|>l+_L9uXTpvTY@6zc(7%R2Spz%`knYK8%4d-i&41_IRZHvu1-(QeWzQm7te2+xtK=}8wNV%=v>SCPHKPH8E|^3#kqi>`DZ4|gC_fO7Qd+1E^acu@cc@(Az7w`U<%7&@VM;dW~Rgp+9Uc5xC4~*!fuIVb^nw2xshGj3r}y*KF6ZHHUaH6k&M9Ro!nu1%LN%JKB;HPtu@JdBHg=)?mE3>O*Pxxlb7-J8B;;YYa+w-apUHXK|B?p+;xK*{0GIliY?OERVkF3ik}}ggD$YiZ)3wi*zFAL;=r~i*@qaVIEIi^p9;o{pjORBQfe6G@TX`Fetfu6EYyi@C?m7PGyPwP1hLBA*J}K<t#J0r<G(ES3#1^LogtusEiYV3L7p(6jq1>9pnpZOnISCqJo%~dplw({Gl*38k4o;#?*@i{j_#oTorBi}(|iu;uG&r~x2H1X>D1RWfsb@e>{|Tudwh3^_X)6jIuozMDJ+T2A@3``84!M%MP4Lu^&M*<W0D(Rko#fL3CgV!fxn3vMG#_VGgUArl3MUz<xzkI&JdY_bR7A@PeOsLOLCQn_);Lx-gU!&?PJyrzEHv7`F-7EQ+<n;NU~QEnf84d)_Xpp?~`}pag1?^%VSFJX1A$+J=ghjiqK4Yri1(Tgn$^e9w+jBzx#Q}I4h0Ppt-TlHPHtffJ4#U{q%vhJD!+D=;M~VZ<0%}`A;jy2`3~o0t3mQ%D>gI>I%|lFY-L#>W}LZa?2NI87><xdQ>WY!;oC_+Vi>JR(QsFc6K&hIZcn7P*IbGVYCJP)^JXJ1k>gfz2XWUsV=}nw+)PW!T%jQRzTrbt>&;i5*li_kC(Yd#&dT}RH9e|oWj`j==X2n#Ic62?tXZ2u#k%?YLDvV?A7DG&{$tBQ=2B3W+-zoY$&X=4&7CjasGg`69rC*VQuf>v=T%lK5FwN@wZZg4(rgA5;p)1L2;6^CUqGM4BQ=n*Oc4<&v1Kii$b>&e!vH;@AvL#xid^6HcAgj2$$hb9ohf3VmQmGgvNHS>Bxe+0q3i0lXI`Re4+3B+@Sxiu_LPC5m>3tQ%XFUNvQxMt42^)Z;?~|<@MaPemix9sSGwW_Z(Y5{*<9rEmN%W*cEl)k?aTvA{AE|I_>0;98-5Un>iGM*Tn#D&(!TB+4hVeHy`##sWETeAHVk%h-4;VSHQc_nWfU^Um7=Ch*63r+Dbh*SD;_0CXua1!>GugF9hHZ^@_FIuelQW_lRZtPAj@aVv7F{K45`-$;>6V_`vPY>h63ru5#$(A!5td*GP;dKGLfFez?j*DOt%<`}cRpN;4e#=h>iQmLy<Fm-~>DB1iMa(gg!MPX~yj#t$&p&%O|kGAt#av$$2*WUWPFsKQs$KCC+^5sJ%fP&@;&N&R-<cv#4T2HX}X7n2;%n2k9F9-`P~Mso~j*)!FXl#p?SFZc{=U!^1Mw~?fpB6ivujiWmgSj*^RwvEvKfZf{2?Blr6p3C8y91wN3$2D=~^C4OMr^&*1ItL=$>^>W|(}XrmP}HhL22pd(H2a3y?b{C}C*M9{F0(@IU-UWZw2HPpp7XufYyOwV|G0sY?!1Y7Vp$CRit{E=GwR3spM%|-!;zmT=z0Q?0`M^V+geOmzdI71>f}&*=Y68udIFec`hD{$!+_WszvSKJjp&+6e5q3DMxDq%fvhY!+t{nz;QxmyME3!@d8;r&pKS0|^~l*^VGU{?INL6v*ZU*_#!!`7<Bt)vMB_aGF`dtVjX}m^ntK~fkV~5_KstWdPXD@>3mRTYRY0}`T~~vl#&q}RXBpxnlxE0P10^KcPF_!S_OfG?7JQ|N-;NR&V%k_!I&U0r;;_$QE+GW{kRo`;yuzKF0AY^UHcq18&upTkAsMZzxzg-8J8r`prKf-2;Jt<rfYNjh8MiN;ZSv6@RCFn2O@nU-q=jz1HQELPr_~q>4ZKoaDJd)7m-7%N-MEafSa?{QR7W)h*zHRXf6pq1vSy#tkNvRMxD&s{?<d_!+Gu~H8i5%P1um&akgKsq#@2~De({f`IZW2B=H#1&28$Os*tbt@=J2ErQWWbZdq$fY!SEclED0?{nnG}iT}+WltWR;A_`hFi;h(O3hq_t)$MvcXc`t6n;0r`766t%VEr`vW{C^GX8>=g_r|GO@SHR;7i;?4LjkcWv`*5XpASP~JW#MMvbZjE|FBrc?uZ(UxBj?!~)=|bbDJm!)2Pj*Ig$$l?`J09(s_Y2kMyPSLG~WB5YURcupzS6ky~s+j>eYCABz0li(g~Z22>Vpr97w9-t+7CjB7$HT+8;I1o3x_8+BSh2PhBJTyo&ZH@zQG%`};`5sF^@t4nni9i@(f@ta&!6K@6MrhKpQ(dZgm8fL`NBb0|J5{<Y6^r(7<XvfmvOYjU{q6Vxnwc<t{8wp0ZgHRR}`k6ynOeS8*{F^C+SXd=TZZSVA_3$YV*lWP`L>XdDx`p6eDU%6Ovvjfg~Z_J^}sUZdHdEb!Mzi2dz&QCsRR|o7}F=iL`hR%!zuO4iA2a0iAW6pC67x$bP^c{D{oBh>O5H`5rxnR{pV{ZI)HdP01M<`I;y+Kq95h;f+;gclK5;o*xL>*K4VT}@)v7T<_>&B`mp!dXO1}cWZgxK>#Ro=o@qQ+(te2$_ik?~euMTb?+hWma?FXpA|bWeHNM`y?W(EC-P%9xxpcTxhO(5M#0N6N_1Bnt&nq5Iot`1~d?gQ{yvqN#71dD<Uz<e&lp+A-Ocg%>&^_(T9;vK!4?g!KLT0WW9_NZl6TyaHwMmIircQM;n4%@vtNXa7Cns<H59c}}h#W-nIv&%LhEia#}k$?qmtgY855Y?)0$>Ee4d1D5O{ikcGlj@RX*#5d)^n##(}iorT=yuao!G%ESPH$2l>ovXwn4{^6p$6@gchV=nVg+VVV$hn*?4C7^}F^&3V&^y40J{|dOf!uIV3Wk1Ec|CRxUBZM`v-+*E^|f824yw*qU!Udkj&b9Bb06znN7z;$Av}-<Y2-QU{NuOr0jN~d8}Ua<ZwWRpm&v4i7ka!x`QEv3GAtDcCZ{F{EuG9Iz6P|tt5tzMxuFj!=HaCCcP%cpseJLA$DR<N+KTs3F)|U=Emn8G<eBAdpHGjuqr9ru{{a9;Pfo5(9$)*;Vm&c#VeX`>;Z^lSb*wM!ZV{jq=585lGtbh7qymZfl24k+DUeK5@lTRQ0&O_Chcc^%78(!Qro7JtV0niWjRqf`+V<YaOe>Q9NlES#R-T`3W49ZD1YXsg!R#d&lk&^?yCXT6zIwAe*P;?@kV~BQNRSQ>?fD}5!B@Hv4`hdY0t2JLhQz^3`^kN~k|5|}qBg$M1=y^7XKj*#D@c?ngCuI%Jg8m>#W-*Yd<L?eQN{q_X)5^@aC>T@IidHNZn^YAi4S8eQ3iaCFipLOOIC8nY(Ze8xkY9d%0`kXyZVrFde%fxYLCWtUY>U6u`RHArw`-i%<JefICHM1W$ud78kONkTg>-rr<zLz<Nwh5QA9*~A?xRd7|{fgG9|*iCH9B%9boyFV*?N5&H`+V<<K}cXFt&T6yg?NpsS2<mL79+|Lmxa!jgVrLvjazR%9eCL7|svW`~?smEZ~ONnE#vF#?ouxFX36bqBd@sYgD1>3#l0&Bb~%{1q$r<5`#sK`bOv{#+tE50_D2@PjOhoQa!DTP7#R`c|z6I!hCckrxL>gwJPEAr3(h|0+(}0{)IduXIJ(Gc6g9uNh++Z5)(QU{9{N_OOojHa&ARuCgR0xME*9>J?N{(zd5mwQ%tx$D|@S=(THR+ys6Tag(iz>11{CRZ`*Pw{(>zv-Q0OE=l{9K}&GRdtbj5v=A9SyQA;a*(RpJt@2=pmVWFS@i)TRe2AlSmgVe9c{EiazSWr9Nch<v0Ksm>c;zf9Ih_yU^)d~n<CRKwV_wY&c81KR`hYGn=1RzS08@xBWzMRf=vy?}8S<<X&$ITGR#ZenN;Vmc(d4Rgq5pWw%ZmD!mqK?!8z<!i!uj;O^y8KvmDz_Y9E5m?k`g+7j(m}r2|FRKjTja{&AXt6C5#4c`B!i-0xH9#%s|t>-$=n`?u1lr4To~X#*05998@_0XE4q$7BE+8{^2{J_HADiLSN@?c+g)bYO%&qwo3hlnWY<!?avw6yFubEQ5{K^2EicK2>=J7al1)1>be6Tpe{+DB4FV*5-z(NXh2hy%wGZ|lv$2@i!xOyi2v!cB6mv+q=|NOr1J2;3mX-8@-1JhENP)WSCN}?UNP&$g&2Y)Yh#T~l1#K14HLt@Rae3;><$`=ze`Wl!7!GKG80(%Kb)EV1q8zz`N#X99WO6Y%tvK6y7u%sZhK7v?^9Ofs)sIrJr`Q~BxAng^*J9I)k>k?6vn}ETrx?3Rl%Zpz@ADVTx4ER%Cqz~)36s(hSJ2yUD;;&*EqFx?8Hgf71CV<518et23upfZ_SO*r<~)(Szg<wVkf9;@EeLw24AM&wsmLWaQ~Zv5=2d_4nBBqSmfw0$!}L+Y*a%<JCEna4c0+7>b6%X$8Q3VWRx=7`Exp7qdG9(4fs4$l4lMGYLVQpkhv{2J4?*oQdm4zjRY=~(alXjea9dqjjPV1stRQYR06~4dILai8cw$>Kt0DJ2(faMr!xz|vZYi&dT6s1ySX0aA{N>`)9~c>8@d?XDcG`@{9^=hshJ~c9~CUHz0hPuVTCgZ6pBO>hx+}`D@7o@GGgtyp31+N+6SnX(CZjx%n0&#ViHJ--{Q{pphQlKo0nkJyrOe8-2I?uTxwfDa;wNME$<#$nRuIFkYwxs<=@FsE(C9br0*=uSggsAgI<lxQg2Bp_$dehDCQcjJzO$Vtg?|8w#jT$g!tK=+u6dV<}?Xc7Jv<HM`@EEN;J#p-x8(ka-bgo2MNl}hoNmE7p6?ds=Ee6KQhlrH4bTD%vJV!(O$$cj%G!GPn`{fH7EnO&uWoX03m1}vE?=&%KgJA{9KkoBN#Ywdt{&Tq-+*iZWS}nQX>w)K_M?=wqu?_aIGd3#%61Ke!qgPYENkNPsfYPjK0lGAji%DjnI3I=Y$Zh&>`eKJXD8@Da(ymg>sOqRws+sp^6jge+A?^+k25|!1;-rHmo49oN?z+9rTnqP`Lm(cL_taD;W&VI~;kIsk**pAq_L-!@7lWRH2e9mk7Nx06!9;UP&`ag*sU~bv+9d7RP=gC>whq=(E(Tyyi48#HxOd<W+Y<hj3JkEHxXbi5lYf5vyNw0?qBUL*@0cWSHsSYc>&&=a);dHeo@a$h<xpVD>J}%R@>UgYQFuUhLX@OlWRX;#_QNWUuE<MS)s(ZY#tJ;fs60*z_wh4WX4ag)eq?7D<6egLD^=TrN2@ZmFar6mVOa$AblAUo0s6pTj-MzUrMWQt*W)wApV|pbNT3Om>S!COLlYp5;-J;u@ApH!$_Y_b}--yEp6cgi0q78YoT6+5GGuSlLN#GCW(Z1GwBjy5xzof&>m17;t+MtGCo}f9zyYBu~!4hUOdT$AYO3$9xV9LoVQ13KBCfp7)}p6Fr38T1$My2>sd3y{u!bGDrKqa5<vB6<i&xHS3n5{q#8j5QUF*FW>7bINXi|G#Fd60RC9@Kjz-L5cH4E%`D(@xs8_3l-K1@V2QJ^V63&A+~YMT*k53Qy+L4}S)`9x<~qNiS_Ki3^M)=|FA^wn(rZ47l6Wu-Uk>(kTvSQ#e_eDI6QV)d;2h`e<4?XsYQgk_r3%P(0+mQg&lXe|hVnKoqc<}njCGuIL@Y@bC=M?t=WQ;^h=wp^%Z^<tZ%Us5O<h}QYNGzhfoKAiNz|Tn$%CYK^Va4?-D-+1-mD~;u_F4-D!BZ|`1~eYVUjpZK_!4P<732BGjeNb2LSAJ{;vpAn-*9T>pGwPIfZc<sq78?&{%@gxwLOV7=J#7>D{`;Hx8QQMA8{9sq)#m;h{OS?T$SVIN?e~fOB?}RjWt8rfi5QDLuJ_c6lQ);a(5OVI6@-d-rFxd#a;zOE@n$Oz)0iOOP~bbN-h~oFdu`dAZHcnC>W5hwkm;)zk`y#E#A#YsqS-{vgT5m2ZPV>$6^*^MSg)C+8@oxl!)+8~*{i_+~}XrajlaTnTM@S9wwa(JlB=!rLP$Oc)b!kKHLEcmBE%y05g-S1=XGBuRGs0~Vfn=3!W)(FJCKYJ@)f;Y%TSyN-~6!O0s%m3~MfZH)sUtA<NIn-ew<B#+YCj`CR~`$xzflsSCttK~j*2;UNI&h@3g6+g9&1ldk;bJ}_crFMF{E7VAdw_-R;lPz_lhu{8bwp<gjNU<bO#5L!*lJ?(YvC<9^r{1_)g^YudyFWxuWlUwY%IcjyC8W<lsxHPFZ;ylX*B2+=pw`t(jkY`LNvX_EkVdpa!C3oX)4<U0%-YT)06ACu3J0&plgo6}(thAL;-v)ZDe$Fxm<{Sw7*^RXbtC~O=ss0vwJM1NX0SiSY7DlpQr0m5v-yFAYA|^jC++oS>eY<nTxeNMDEVn5BI=#5-WB~OXF+I91Il$U4^U7MOv~;Bz1>=*RO-&flW1c1q-<Mr;UzC9AT6kep-Yu=hhBGe(`%C^hqSoF_5as!nfDCOMGSbYLRQml!j+jxd3*fmflP}){Q7PF9i_b|87rAj=24euyL-YaLKc85oRQ*KhhzS})5^CL96ej&FMtLU;wXvVw9=)H=3gv7FK*LWc5=Wz4w*I!U=wh<0SW9lAzq-!)1QzazZ3OekT#)jrDL+3@)i+bQWdEkxhI**c0UNlqZN8PtwQgan(&ykMW?`?O!u`~NBt=%D2-P?Zhz69nWkcy`vz=ZtUnrva#|wKc#iv*kFiGO+A87RZ^e(fI|a+JL@8p!NA)H|)IoLHI1LzZ$n6&|X3!OEqUS1p-(%HJ^Kf3<@rHU<cGo49b9z$-)K87P_T;<v-M?=e{Pv&S%n*QgeKt0w{evtsR}@s(b$n#<mk2!xrO0FQ?&B}r5}+Sjhix|rPxVo~Ip}cZeCT)#5LqMV6!zn_t)SS}fC`l^JnmXAC?*fix(favyLQ{#CG56+xBWLtji7*O_KjpWS)KDFJMRAM8F-!@Q-N}bs&+&ttXFwDHU&4#Z2|?A&<GW$GVv>BK<YOB^_NFC7i$DZhoGa;-wJ9!IR0_~TP8R&_ej8!GyD%On{&nGvSya_e2d$Wry#c;aG|9~Z%)ODj-xSri0h-Vc4GGn@dCLoo|F@BQ>Ln21C>R=8kxgSrhJa%@xs<diskixn>lA<9d|$N<Sjzo!&iLwRmq=0m*&|any?uE0j+~I7hL-cySQsv<V9}QMkGQnP_r=5wOz<FF_n?TJhs6OF6WZ<%V#E8`vbgi@g}M!O-Y-Ka-bg`)Yfv}G{bhK4$gxG;b#t<=^#?qkU3+fI2_UYL1<^SC;NfuS+qouF}G{<2XJzAHImW@rolnUQw$+#)k)8UcLE8(v@oEOkrwj3s~KC^x0&-oJn5(Js=B|u(hMb}4K=@=x`|x}(6O;PH<90O#cDsA*y5}`kQRPbu{W{xUAAnrrD4rlGI?VD7U+xOUaY50vQ4$U$su0{JSWBR40_4;I5q8@AWskvr8EGF?n7O5IIamc38Aji!>o*`|FHFzNhIp^4F!E9Zqg1N7)Ga>2ii;9gFfaXDR)A7>33zy-rCfDQy<<HtSk3gmvB$+itB5aB7b89qDGXBf_HBO?>pE}%Ns3Q5VSgk1jj{$S`?d*0TXh{%?MP;Q*Q$wdb<S+!D8cR&sJMC?AR1l_uFs8-nxh+N@PQwuv03Wal(^Hp7#XSD~P|2G3+73P^$YuoCH(4R`k^tR5y;0=v)rtDm=Oig9a>i@N!KlnDQ2RXiI@eh|G1?XL_~G%zN#h0@t$wwnO?}Om9t&7OtDVDyZR%F=W8YKUK^j^V1S+;}EegOPU^q>S+sbzCfJIY!>+U;OjABhA1dp<YM7SyA!)<ido}>B-$M}@q#2UCC}JT{~jWA?O~Ckpu7-6Pj`uT!RVlp=NUIYAk=1KjQ6M0_YxSbAmdWk>g+VsHO>tL;!lyGmJ;^je^*lvUOGjg_qf$4J=sdM-?iJqhma+Wd9Vi#3+%dAVOr({!C@bR7~JK$sDP*|94PA%7@)44C3eqsI$7V!Sr4<2{6KoO;Mtcpg`rg%Aak+M&|x#Bc*_=T@LkwpgjZOzdjT_ok#jpAYnYk7!CtEPf_EZ~hYOaf*+~$U*>lFaSf+=jF%3D&`guIhACphO!$q8dkujH>^<jp%pHza|8v$mRA9N|l{>SyC@C|Gkk~bX3#{hDzR`mA;-7J>r*-$p*qGJU6XDe6PmjlKAtVf?StD#*DmfCMs@~<c`68HuV_Tc3bYKX`0#|Rf@3Xu)OggMl;#%P*+7L&mYg9%HAG4bX9#A{d9XIAfKJ_<@rBEH3tDkVLk!`3O8J`EuH^Q`anknO@Ia|fH1I)HC!wiIXG!xa=oukG6Di5iH~kwQCHVa9q!3}3}uyfu1I>3^K_u^S8<D`JU2JcwbtfhAwCtFZzU*raOsF-y*9*PaT46XXV45uveQ(F>vmFH$BK^(Q`USP5aIgmLxd%6UUg{SYy;*Mc&Tz@W}6EqUepB$P5xPF-s%+kIB|4oXfL2%*kbY*P>=4%q#fB1Zvk6=3q`&FIXu_ECtD+*8e{0xJhjg(VYKqC~ofh-Pm#Su5Gylu6Mx*<0JT>1xy2QaNX|85uFIu%F1HTq}LGjs}qWiKt1It|0x71x;0mf(^X?@4h#3flIWTshW$finB&qAon&<0m>S_-1S&RHE|a#;Okpo-goa9cy=9%76&C(MMxdv+_wn?Y-r3WL7bL{Rq}(fN$_e{C?g?3=-ill$kwZM%<G!+&uv&?80m53c9k3clf3nA$OPZQcP;CU)VL>I@%%<DqYcoe+94_suVFC8v$$&GA2hoFH*g|&S|**enTJZ04y}t+sji5*U)wVeiZT<=oSyi)2hn#Ea}q*!aaTt5r8myOEVSyGOOpQZK@{k&6trUZJyo62tAE7}&lu2bLz$1L#L{?>83%cVY^adIQg7`~ee`u9<LI$xiM$M%v18aPzS_IbPexCSY4d%d7XBG@lYUj@vFT*|`HggWwL9nzx_V#yxcjH{g_I7Pp&aEQ%II17@{ykM5jGe;Ro$r0=V}8vqqxL9?*a+b>!pto<z`63Ko#h-|A}QSACsI%+2qoxtpM8&wd+gC3Q^7PuzXEZv_FYB?cwT9n8QBQ4yeod!u^d%yN}5_$jP_pR=l#%O%{yX9I36rXDDX)4#K&rw>83jM0z5`Ez$`I4iYR<_?znkN>zPvA3M7p@m?AA%xV;k3_=EJ_aFL~{m#dY4J#xhwXA2F+f3++iqBlV>aW&ACW2w}VYcWZd~}Cu@`aWmBM0CA&`Mh6y=kTrfHkR>#*^}hlCJJqkI984qb+F_Q1tnq6VW7;Act(){tf3-l$xUJ-5bpXe?{|Y0OzOLwQf*muq5`s3?<<<iTDGJgg0E>svRzk5gl7OU;avCecc{3cxDT6zD4KSLso*MMM72q0{H9*pRa93G*(<g!V-plZfkf~vguuB)(A(UCqlM&Z@lS)OIyE&E-uyUs$+44Rrnb{N>J|^Ld+Q{hRZ7us@RcN#4S=6oH6wzXrzg)L{*`Ir4Nl!#u(8Qu42U47rL&d>}fi^^}EJRZqhDW{^ckP+^}h^&Zz=now6fal4>ntAt)?~DRM;f)S)s5e>+`=bZ|Geg)W+ij1}A;dHwh)-zJU6@L&A+eJAvyxLqd(cNm<V0^>8zLkOgzN{6CzEA;w*8#IUJw0#tFZuqaB#ZWbac)3TMEgw~^P_~u6AGbkYJPA?GGt3F8gAT*fTtMoxeuJ7o)XmB;ECf?*BT7TDD6R5>tF5|mn7i@b%YqZJ-5yr8P>P@3W{D(Qj_-Jg=sBl;6ZKXswg~w_sn~rnBCaWb&|r}#sgSfWxAe)J8TAum{dq!nZ0bqD=C)MCrb2xq0;|#?sdmO?WlwVw4<6xM-R^@Hm-1G{ir=3(J*>*0!e#+dUK2y@M;d1wP&};S4Cun-Z|Ahfd=w>QhvqM<e?Nhec!ivkn1`cdPNt+Bw$V2+&&w(35yXCrDB1xb05#kBc78M4?Id7noMZj-@9%k<APlX5x`8655_bCH>7$2RJv45FYq;|hMu{ZZ-K&WCn}wP%lXVeElCGsla%>f#JqY1LIAALR+0>6r{OS(~C27?)joK%`s5)h>uJ23yn*nx%OlbQL<RKh;%-hUm4Pkz*K^2=%QV9N?oMvQ$LsJ%qoNqm&Z^3O)I2gvk<qQ(twpt6)#t1x`3y;r{3KpXdvn}@<-zPR4<A7lxm4p%3hR|KGgNL+B`=R#M==~ksx$pePo#uDUo72Xj4bV)rL4oke2G9AQut|2fmq0}?EK&IFgoGCL$}GNBNEQFKAl+M=K{7|Z`e?tYrf%(C((Y2)fj6D+xxlcY%mUXPRni&aeY*vz`hrqDG<T=xa8f`Jr^q}(G8-!v9AM@^o2b;As@|_zi)3A=6;x<rJ1nR*8^W+b3`r2KOkxN`<Oc}Lj~Qpc?HqtA`R~J!uK*SqMa})!enXkRaGg@lB!jH4gq9(?)CltWa<lnHRBcy?^i`wK0qKG%-ec!O<mw=zkW%*B!VS-gw(Yvf-fa0n-%W&qK@A90Y<7y0Ae<pO)r`RJ*tC5TOG&Kce}clTn!48k=zeK=q#<JwND|*|SoutNp(;<UB)GiBFr^3A=R3~kbgc<11eJ+yXJJAA#h+X&XA$!SR5BS?7%DI<;Xp@mkZAcm{yYA=JC{+w&d8F)hNooEqRpBxmejLoi$C!|`Py?8ci5bHhF--<|Emr~;7bz0liKl8`nI6NgH^2W+_cd+94ajaKNE)9m}Mv4cf-|(;;`S6wV`$cm*F6Ij@FI@J;o{4Ght5e3b}9Tn-hpvk(?v{rdwEvYi%Fypc7OKUs)}LoC^p=z{WjgqHaWh_7boR@;0*kvO#CSVd0_GU}Y_Is|e<}P<L_NRxXiczVPeXEX2t)<J^U;Z$gtGX$*VCI?=a=Z?k%l2?C0WV`=A*t3T1tFRs)X);`BJ^-Kq$THiF;!ZUGP9UaP)S4&lvpg7I&v^6bC<|escfKe<<gVuXADqIAQs<Ohfz4i`_t%W7)yj;7EwX#lWQnBz~=utM=qMNR60&a+2!OrJxD={U$R)GAY!*H_8E&QYMaZsjt8uSWO`*|%QqONR}r~mELwy$`%8N{{B%M+cg-bUon>E#>1<nJqfDDrzhU;-U20Cb+YT6n!54dH$0d%*3ve`7-f)K?OQpLPxN54Y$y^-wF@QuDf$DE9(*byC;&gLwc(NB)Zv%RA1!?>ouvbr{V1BEC)pbz2lb>Q5M|gFOj=kI}ly475-jeY6~+R`owPXnEx>wPM4j2&|Z?L#s~bo8);~>rT>=kqNNF{9mi6mkBOk4L?MjImtUQN--%!#BQdnW8R76fLjR_q|D;vkfrC?^bn%7vT)XiAZ#w7U>q>nM01E2PrGmb;PS!{Puc$iYWLcJQ4N_-uRDlpaln1zoHXmlV#SN%t&`2Osc?1j6VVx=Z*3;i$zTNbUd_U`&f%H|66;75#Bezr?iO2fy>5^EOY8aTza>eiVcm4JvwamcxNgdeylCe9VcRk`O~f_JfdgwJ8L}bYIw`uKw+>ld4?s~glnDVkaIRvLgXGds1OwFixpv>brZ|6zmH+6{?+(H`SM>aG_-S`8l?w>50s<}%=#2A8(BCBJAuy|Dcj4M&?34~pta_m<S4;{27R+1X{rvq<$V6*mr;x6M%%qd#-jzftK7tv7|Knwc_H-#%z!38xzY0k*m3Q37i9IGJ*lzo=Fx7;)XqplG`FaVuE)JBI|24HTTEHKN9^d53{g&;kSclJ$zgeFd$F;5U%?M-iO$NSP>+4@W??!|nl;AM0I1^HQE~(nO$bxnAn6fv*7Bys(&-R|{D@ta5K_y?=bij7iKSa?>Q_?gh#J|mf&pvmCXOx&ShnomhQoF*LQ^pRJh|*KW><xn({YM5R>izG^g#D|Xs)4542ZlUZZr7bp11aPbNKmfYX--zW<5xuTthq7g^chFkG}8p(;#uW%RFCO;_s@?N3!PzL5Yxys&)}HeEu{BOf}yvtVG6j-j$0EzfHh-J5TR)a_~5gIK$>MI<R;0DOV)G}H3z5BBTdJ<-$xUUcb{bjW*+Z$ep0^uuK9}nO%BdUEE;oObSq?ziY40<dg?4j--l)g8gYTIneOo$0SSE;TG6$}fEZtbpG0cZ9CmUG!XRJI&?bfa`&4Sp#EmR4HcU=hsBb)81r4<f()^n+FMTgXnv&kPztw8zX9i-RQ?AN-T>~xF0v}*Q3A-KA0_3%Cj!lEF;xL&1WgJ6_VH!VO6(^Oo8*Q(kY$QC2c+7`ACd|qgW7|?Xi$CxIc7Ns|Btw5~_$<!Up>WyKbK4JmOY!kM4)uBmhbyjT{t|6M>nV_n;n~w!Md-{F5IWwG(j-${n(Q*AvceiWzXNyMI<zi#H(bXOuzj?VI;vdeU#twE7-Q+Ri#uf!TFcImImgF0ul#`JM+rT@r=EE1SgOoPI<hk5!V`Tsp4%Rv&f4xIAk74pFcB`?>!R7u3L2y2$gBpwHPq0wA|)NCxH`Gb-Q3x9F>KE(oq5r8_a?aJ?kO?ah4Z6?T0k26?w^;PeKEaMvLEw0unqYBBEm`B09e{!uT^jG-$!DY%?AhD`C4f?cE&d267ZWG-!Ng9roS6yI75*}G;3}Dielpw%w5ynpEf3`JP$+PuId(XB)9S4#9<<*Lv)|%t>n4{c4U`)IB~JgbU;;!5}<|W47es?!O!20!PKt-Y+bSz;vSA|nZa%93bDB2cGnOKzAlv|t<Ix16n}U!=gxgMIUZ`=YT^L@5lCiI%qQVG_yW!1b_F#!_dl^)U^FrPgS<dZErW<+5CA85tXhi;y<W~%8bvvJ`33!ZN>5%JA{8g420?O(kqZ^8&6YTLBDwv0?>)d-4fi1vSEiXQAg}u}M5pB6a?R+vN<cdU9S9=(VEU|*ZplP1NWzw0jsY$aUWh1dS|9ELm(H7vbV|lY4SP0N6|_$Sh*XMM?v0dqL5S%jt|;ZTogSGaiH+%K$<GW$laY%tXepx$J$=syjn2hCh$`|rz2D88gr&}NP?|%DT9uI*HYg%;*XY~Ea9h=HcftwrthPx(yb)8Ft9S@tgodvA?b79kQZw#t_j9k#-je6*q*fb%QL});X{aC4CP_8%&=z?qoLl%6*^W?1j=T(4Y288Fuk$Wl9x!+frlh5Gr$O6K&9R0z1Z=h~|8U<pqA0FaDudz%^%rYetj#3LB_;U1At!RnyeJ0)y<ZcB=|zk#iHYr<w^o$r@#h3+=HEV@K^yY1@;GP%T3kD~u!G!PWCxZChXP{NYcMFi*4j8H#H6e{w6D_3xxA5^7Vz%pG?E$blOL|KH9)J!&P0m<Q+6o<<m3C+rzxflrA4!Kcn#$Ks%Bp=iXyc9`bOAb^L6HsoV1Y}n?2zLTL&oatU9WsEW|GulYfAuzSZ0`lkc}KE+fc&VNILY+j$tTgN2^Biy!LI2%1oKGGEqNRNREWC};A#TpZlm_P1ZHWhNZN>ZWw?3@b}oj7<}GF*gLgERdUaH&)FU-%MJQ)4RZ4Tg64w2LxVVc*Da___JUU^gm33qv18l`X{7>O&stdT)inw*g^|4M2%^!-9R^+?E6$4^)_i{!a6$g4~|%<6(<{KT$o-p<&i9+*Ms77Xf#<OocBl>TN>3Ot*(jo_`6eC|B%QhXvUqmOsU|K6Mz3YHOPlA&L%0mQ6HdLTejO9^?;t1_-`6E@rzKn=Mw~ZWVT$~6%jY$-vWs3c6ngtH3|e(-+C4#{&~_^LuaAlE8M9-G)irG33w>RA|95N?`fV|R-0JWlE0yce!+^zDBYr=Hc8k@+SK>C$}v9#GmCsC2~8rfxZ%C7vA+mLovGM4;YhUTU*GZEe_JUWN`yBmy6UaG++h|?aBL@fi!jMbBMN$>MgGJ_N{(I>27aV<w2qL@FVY_G2E9nd;ofE`2-@CwiD+xMpfZ<dEAeXe$H`@sr`)JQ1xdF?&Wp<_(q=Lb&@NLdv5J2?fk7I~UxBT#+M&{GmVt9G=I<RccM}$>@F1%o04%mgtOV6ujNU}L+M@E6PZ)BjjfIKq(u@y6qKawE;qR}4rD81OrF|LaJa{V#ilISG;J;hxTnOM;9uJPMSZOVKNmnM;b;F5(unY|(kEQMR@o!6V5j%Nz4HscSN}?DHn4@Lw7+Jc>e*6_@l~*WpW41#qj{uGn-_SgnZDlf(PtmrZ>Qgo$;NxOsX>DhCmxh5kn+9~<Q0)A`QxI-N$hZT5Pq0j}^i3TuIc#p7Za4Hb@WKeus;9|EU=@kK_`p$ye}Tm6Ife!rR9|_wgNim0CHuab2#5e$!9#g|B#53JQno>A#$D4niyOGblpuO(mBF~6zhh`4PU2zD>1f>}24DF44MT(3S21BQ8h#)<$JN0Jb{Tu1bJ_|^1a5CJK(3|%#+-{PVA+pbMZrTFM^0>}a>fhvz<d$4FWWA7a!T&Rd81zJ)NuiJbJ`*5f0kE*{P6-q2Kea|eJm^rlS}*`7dK)O!#rUnS6V6mN}OL?2`(odvJfJ^Y7?nO<v6s3xq;07BU(!8*!ymCe-kLB5sK-svAdIBA$(#A-`XR6NyO_O`8ehv9nQvwNPZM1BOLmfHWzFQ>*9+52BC6hz(xWp3PR*Z1CV53;}&K!3LVY!iUxhSMWy!{&j-wA2-43;*h;|4TTs?aNc-TvM;Z~e>VN&MCeVk1#)Hdo5C7r;OXqEBCcbQl5)5kU*Xk~eUoU$!#Of(<v5;k$lO5yqj)J-se1-vAJrw)`8<;1`c<w7Y%{9gAH}i?1k<~TJ%8y8QkEtFcl$C2UIrg<}?sYbSfaxw{maTMko7eG(d0R^Ci>s8;E;AMN)kFGzaB=gWj9}W=f>-Q{G&mRyaP%qIoB3f`96^&`-X^4oIAREhR4k6lx>2lAmE8TM{y5h71(N?1tA`-!P3Ys(&bX7hd+NHZ$fTpz!)LA?7Hjq1@YOXJ%uOy?*&z=>iDd$0>zoq!%zi&M=D|$=9=}l{Staf13vo`w3q%H&#v`!0cDvII5pJr4>HL7$UHD7BHzQZK);xs$HJSTyNCFvYc)?hYVge%4izI7J#beb!PObMS>bi<15w`geRCs_<->vjn8E5EQh&Le2C~yE+#*Y6&pG;DmF9pB$mG)_~!wl^6?-H6D>)7=M)yo90$CGwuzs3)~5IH^GklH4jG@q?^Zzx5+TfC7OKIku1&a8`!rXP<5Qmwz1$7Q(viZuyjr+et~Q!ZQo>^4d&XTvC)JJCO4m0dNiY&P&^Fvfrnt6yq@t*N;@evv-Vm0;fyw<4wt54sUZD#4E;<)*ttdT8x(+GQc2ZqbZYEC<haR|yK#{E}?&0;8#+qL2f@;AI>#GP%yPK*CGXTsEJ21qF&E$%>@ivm4U>l|8ciMxc0k3+oPvo|W>Tt(ay(>=1#*=FxkJtrST15)}5KtZ`*7i0Sqay>pBRLRw_1H2jc4extvxWq=Vu1PBq41&t?;ij<f2fWs7v37B5`85~%(sf?w@{QMBC&zfpT@_|O_$tvmcfwi@Z>3606m;;p&uZwf2U?uj#L!@=yJq2esxFMA?b#GRT>u@X@tbT@BXxSsn>)gN6$;3E$<UV@FF6ELU4IfD+044P<YZS=g-k#+GHWuwppX!~o1{I6KsBNJR_(1XpqW}5(U!hGa{V^mMheQ2}s2!3d@JTkIJ{*ybml}?yJu~<NVCwrXIj?amD>gd|mLm(j(UFa;Mjl7A1}TS(gR${t-MG(xX0|!mKX_G^o&|L(&+CQHIq&Cx0qNg0zUS{M;cTQEY1Cd)-CY<vXA@FoMB|_Xh#4TzZ^jZv#ldY=+&B8Z{9<G$7T`+b$Y5D4Ort%%9U($TJaNhS&4L8PT#Z{sM=ZsM`*86+{1Ihb9?^V-oAl0s<VrcUuH74=E;{Fgq1nnWW{1Bn&$lPI?7U8zro@%Dr7#2=Y`p$;>?AZFv=<zExi{ZZCVu6+kBoH~2#>HJ+8kG7CJyzu4LX-rT5m<{_6G^xGH<mha{#4eI)ijKv@Iq;G-IIm%_Je>lR{ppM14{--|8K5*y@8C9ZThl;I;q~d(hv3heQF{qa*ENFn}GXcqAV-;!I!TB*Rh}<ze3R#UmQ6^(K@LV4j1U)Clm>Ndjbr>gS(8mr&Bd1rHFCW4?-F06Og6#iTa#=4>(Qk<Bdwomc;kYtAINPSx~V<75llbzxzOrx5Ab0)3O}LKyqMm)9wmR*4?h0V(<>ru!TxTXFi_{aep<Cw#%X`~4ePkahbG*}^UHJ?=P;+S5Q01!<t$)ILm$os2WCX!4Y+%VE88OkkHN(qR_}>O^y4Lk`L9(LS;yVgXRFO#*@Gf(22d^D<~iK@Fst(}nuC2J;|leo?Pk=+hMf8q7yvx<IiF`LWbyH*sF~B5~&meKxTRGQ&t9hZ6l)66~NzK$B2V%+#lJ7>VY*(2x{9!3JaZ7s`J`Ff-abA|42Pyv)a}>B%EPkvV|VTN_fn*fL6GUaY4QTWebaP%+7q8EIN?7yhCK(koEmAI+OQ5$ltU2VCBtjU%;Ac4XS;wM78xJ#UYKr8pA1U8(b%HoiQOP%2xS7Rjf6gq8of-dI>r4ftlbf^VUa(<_OpIj_B`wv0#er)B_f<86H=cC{Rfhm@NkuEqAWMGca{=H8=Kl;OyifR(9Zzc`A?79b@-rPnC6CQPg;-;^~>CK21<jL_(oeYGhR1U>ZPr(OmB3NC>oiW(RM`e78%Ksw&JlwFL&Rf8ULLILMhTNdNgC-^$<!Begr!N<=_oWx2qB6W^7Qp7dp68$fDJSBR`IJtXlQp0nP89gj+pi<h{#2T!{Sr{apLYt(pOc<QuU&s_a*WyUskaahDj2F%(3H{v)=tjM*BH_ah3Oj7LIiZSh(n6#9DHe^kQ@8KF1>`duHztwkZTJKL2FNW5OhUl9o;V~t4-}IFw1{)h0B}C1UEA0r@K^`Qh+6Z#aRYzP=y8O1Lw~^#?r=wJ2>$J~Au(BHiG?YLiNEAQX=^GQ|Fjk`FROMJL~sfqlP#5GTF75gC5fW;0d!9gFCRPfWmOUpn9o7{QSQ-3hTGpHc^7_1IjZ?pVz}Q+cT%W<C<%+J@Q8}|h)ipSAMug8m5TJI?pLdMPL5LrnfpaYnLBk#6w|TOVGRwy75ce+zrmjuhG3dRT8%gtPFh4Nzc>BEKlK^%KmT@{-#Tm+@_U$3S>C8fF8X^$|3@KA4W&pOB~xeu8Z9qU2hdx#x3S$Qj*%V*x37=04<eNZ;zGMy!#ysQ4wu@JWFG}F3*{L`<CfMYC8<vRkMAA?n|@pfCm?M{2pvR*2}$8kBxh2lDYLGhO&!elbXbaVsaQ=$(GlY+ebCWb0N4)+#&eA6Gv6)Cadxy?K@6XQn_eo=+RGl9Oc?=}Po0y)NgWJo4_OTqa3Ory9NHLVZeU1|EJz2KusUNW_<DZXFHC7J?XaepfuY*bvdT&w{P%xB)SFzHVhq}vFws}4tfy7fK(^WNYxm16v6F5@NK_-zn}1a58vQT?JdVt8(2W2I6cn5c>A7JSyka=E3pJowH6_YypK^?`bG%Mkx>(3@e+1T=h`4Or^oIDPPEDoi%&41=7V_>H%2V%uoGG@6rByd}$WALt*SoiYUV%!z{>qb&5nEVU{Bp$7hnkqzv#1s1_f<y>vzq>gM<B;jD9Q|ymu$Nwz~LZSUe}sbQd|N!9`+$SGT?%?bEZrDoif0&po?z+PLyCicyZwa$)FbI-?vR!UP_d2Lzx&03_2$WkAkxPv)fWU7M0(sqout4g(K<jV|eG~(Jl?fa=YioeBGe;GL3rohRJc=-N>X;jfJ)Q+w5#5dc*t$Hj(Zli|wn3f<*6;$_|8#;w$<QXiyp)vA#q$$`0tWVcwgJz0>qya3h+JgKdo3Ji%`1>#x1Ztl7~su9wPIcM-yNDYq`84tX4x$kD^GoxQAs!TdbB3^05hJQ|B{70Zzb9l*ndVL_^G=V;%cT178S@pC7-@pcZS^)B_;p`GrSr^xBe&MmTPac)yXf|6cee}SAjV>P2j2~L31KYFq=_1=urG}lzXwypDLVgM(3#2yxTbn3qGU=#DKi|Y^FE0tzc$SXz;V0#$GTTm{ukj~P%b3A0r%o54Ndn&;D2DT^ez(G3-c}h9WHt+q;{HipNlET_*MKH^5x~p|s6PKLApQxifUG1c?%=P+uVCM!zh^b?N<}JNlGzyU1E_Hp>M0%dJ88r68HzPxo`NJ%>rWsFGh~@Muq})q}mXK)czfLwN6>;N}-Y+VCj{Y)AK^}A1&w)VH(|_tb{g`r%QR76+Vgab7J2sGHAGLvK3W0Kjfy`#)wf59~(o4HUlnjtQR3M%w+U5wqVD^)tZ@9RCtWESNDNHlciqbQ$@W=FrsK9=%ngt?nh)rXRQ~}9?-+x2>g*@2_xKcN;=v{Kio=%LyvoKEu0nVFl4G2e_i0p*|#4jTF*n@rqZ8RQ6<eb@cZ`XPGAWkg$pHVcu%4?};3v)R$8G1i=KU*kYam%84M*2T^1ssS0>SAREGxRSL*q5)_Eh)Q(j@?M%>V|?+_&UJ&G{_(|Z}Y3`=5ZgzuQgGY`b^{Q$TRge&DycY3tMse!r63ibu}oZRHOzoikXGIl+ycnE-p{x+-TfssFc=y;MEs&r1fl;Kxg}2hsJ(t2nEU}Pnn+N$R|bjq`<eXIAMXmrWElW<#J}f&*!ss?q|)gXuNoP@=INR9nOgJ2QejZ2E+DpXQwLiqkdqk^A3iGI;Z4=5NPwNFZJK?Rx0T}gOhrniL5JhxyyO%AMXfuK%Y_3Ck#~<&=$CHd7*=C7*{plY(kFwzo=r=Qjw`SHGF-3dd$g>3`KYhr%r7}a}m@wBSqiUNymyk(tjExI2iecay%Y|Dv)u38YvqC`)d#Cum3auw=kLU0JP6|r#7Kq!nUweF6Q+Tv+3fQ-WTA%fTym(mbCyZq`cJidp2H6_QoLZ>nn&1%2d_e1BYRblQ0?u=8e#7=Oo!|=ETDx9V*Q^YbrXI5U1fJ<l4vPeRPlFxRiZ;;D$R)spq8YhS;m;kh!>U=FcTz_Pl{#qwD$3?%Fek%?4AV-_V^H7OvyMNOdiiFj{7b@TrJA-Xon+9C4E@350=fhk{3U;jS$WW!y9<6wFD@9vpQ<c-7bLSO(Xxt;8xpzX!X`*FEo=?euR6Tx*gb5Ti;kS&aE7<jz)6J`kN}xhv~4<_pKDA62;{5|a}NP08${j}oKKF0v!dx$`-_8V2Ws9H=NALfnZtcW#@G$}E{ZEu9l*w6WIg6ay_8$)*m2Gy4v;*HyF*4DllmrM_M1mdN&XoD}Eh*WUSz0Jxgt{r8LmeRm^j{%c|}eCQhIrHV`dx1;{}0psY7RN$CrL5D?ITz6+BaI7wXa5c;?76dIvx(cS~CgRCwHoFJ_<H&H<buq;Xw!{EAy=0UU5KQ}Y!C#N8&EkIq!cxp}k$5#xZ&@0VvI^)Ez{9B))4My(Rqsqzj0WEKz-<c>KnNjg3s!^Lce}b0IftB-l3#zPx}FW$o72$`(Ya^G$tGe){9uLWEc?GLbn*3e^(^y?xq3WXTKLTOxwu~`SF%^*50|Ji!IRUDdJ8MIHXC&w+>QrtxNMe5yq(MF$of(*gY6OP2CX+FnG|8?le0TSKoFGX*pCr_^g=~mo*^y4rrs0{#5RyPcK5?iKI~HNX`4;)S@u%b5z@7{512EwylCP3sk$&jml)HcO^5<A3)d(|Nwn)3I~9i6p9$zS`mAnFd-bz|s-C23->NB1bF$ATS$nAtE#-&bk!V>{X#2@`dLY?Xc_l+31~VE-QHvIl6?ar&1RVxk<oEY_`R>dy#KPmmFV}?guc|fA;sY9aM6x~dRLdXMG8L)5XjZ$H=F+{p@a=bGt815K&;;5fHs=CuvcKZmWU;NP&}DEnZmL*t%tQO<u#Q{RT?L0A*ZY=lq8GfWq1yctp1N?w@H9jn+&y6(>MlQFu4v4({)OKS)SVqtitj)g7mDCqost_l5ouJfe`*{mcQP>d?DD#z(eU0BAw3W5xW{+xPWxy@ZIRL`kmSINR(nWJX4K#aap{H>n(acjY&=1IobLbNxvzr)VeswL^N+hTbU6fb-oRw7Y{WhI8qjM?Q*0}Nq==7=q?bF}f`dE{#g{o#+aRtZTX7G|*PcZ_C$He9{4J2)Fjq?dPvk>d6hO7a;Xa01Y>~_BJJF_{%K;&!O~G$c$ykwmArbVmkdry+doMQ9Epnqz_TaTT*g}02>=OWA+&FewZ#DX;V~(2SH3?(#!)dr&_TVJ|xU)z&dJ7ws<lz+;g)Z3%2Y$)Mi~!ywiI~2t`CdZ6s}m%<ELfWkFvk(TSslivCO+2EQR-$DG<Hu$-UiM&{*YZD;RB?zRA-vf7FgFIp<MO8W~#ma8_DZ3Av$Ha5tPERBu6()Op%)|v?wHQt3}rFb$`vdfLCk?Lgu9s!fPJ-4q#V_IwFckSPL<_oOonm7eY$(*Jh;4V-v!GuI1P^LW6o3ag}CEQY88*&9-D^Nn}#w<zJpm0p?85qLl#<K$3uoY+yQ{yY#*4r}yGwvV<<!=hJUER4Ny9Jp$*#kGFrQ!}zue{fI;Zx5!=iUwN}k-5KBSd5u)wbF0c}@*x}~QO;DT4WSL`7MU`g>+(op=|KwPEOQBgcSmUQbnMMVvfuvXeb(B$k#nv<yomQAg~=NL(SZ4Q!l$*%&O2~{nc8gkJeYccDx6&~&*pMfks~?yWNd~cIaJc8$0|d;mLrxtsJ6mEqpqY&_GV_ofsQl$S;V>QZfYvA7Ux@hK~2Yn_eE9X2FjSBHBIaWT7nB6llToz@#$_T2dVTX$n%Cj$7SL=`5;Jd8;y<(`|IOu#rspK1sM1(peG$%b|F`V5c3(c^D+pcPBc45Ba6q9m%}E1Y{EBiIj5@2Vo4=`@k+ymd)$K#enS+(=NCzHFLuO8$>hio-C(DSt}e~7?sa?z^fs_N4R9UYM;}k?jvv*6ciRf-DsmBjc?LU{n&DYf6j`rFU+2e39wuXxjgyn;Qhfaa#4!_j${(()rsET7m8N7u%XyNJR+=>k;hLZ55kS||a@mIvIn-m!+&AB<pO$uq)Ynjz8hHJw+>@w5?!qBoZe`(x5BS`LWmD8|po9CS3qSi7r>NoARwt^BI7~7UeXiVgW@&y!t&m41PbZQ0jL}XA&`+MAnu1YLy1*F8#+)A9?XH~$+`uz%n||Rjj&K|p(eWLRI~i45>{pg|y6ETpg;PVp(MFn?TBxFg7k;1m;M(@qHlA4;XU{-t7jppv>>jrmjAwpW<9YiLyy}&qil!w)ob;v;hFR7Y@5|#24NCP@84TIY?q2^w?o1ZJHkOq_Ix1Lte)hwOvMcieF#u)(y7fmKEuYx@z02{2Zh<A`+t}R%=%0{0B1|Va7e&})W~`qa<M3DlQM-xc;XqY^YAUHK#P1A7bX||RGcr4S#lBE<7w$t@0AY(2LDUzVT<ZJpZ$2OE`zsrfbeaj?2KGBmMF4z$aAl+CZ=ULp)Yo`agS~7$O59*9z6+z={(gP*Xruu%?PwTaPE&)PBvWzVk_Xr&AHat`r$?Z(KrZYZRc1(()!v$$4J5@FqVuT2%Imm@kih)6E4_9P@+J91KTm>H##3ljP*noX3?;l+mbLfmIPY&K#2ED>RDaRtkM#Ir-Br5%BbDyXaqtW5{>FKa9353h>lTC1b8m`#Q(UCwy1t&8%FIqaxT_KQN)4>t<BOXRH0xOhWiy|bz=+&sco1|Lvm73Ptf74^wgW0B+j=%1`f$AE9K-o=Z@&C3L!5OqRo4&mzE>qr(xGUywnQoy4~Or5PuO=Sm7cN`FRGmT28P<8m^lXxVX;QaCysUcih4z=;|d1ZNxEtD84~E*`qQ=?ER&vMdsiK7M}LW`7s?B!q$|xBhA%tN38VJ_z$21}?!wS25K1q>ZHdR80BN3+J6M(~p_UCt^4>!z3T#JGzFi~b!W_1B%a`{GmzELqLc*UH2ce5ME1mn6x)N|Qy=^RFpi%rM<DBKmuQbHj*E2&r?hAvH?mv3l;zsbZrt1M9GHhwbh)~)=%97&pK7fCL2ntti*HLUzw+A~Z`5XQDA4tuI5*9$O`eZ~mB(r?#6i7|={S1^Pk7=r43Ua;<TQ7HaoCaa$${Q;#ho1q?2{uPaN3(L}RBD-V*NN7A^HX*X-Rxsov(KXNVK5YnqRU({BCxwj1P;J4`nW<68B1n<;!eCwNt&8;yeU_xL*)8?$ANw$$U_!dwUpO`^a%}FCaFH-Ue6KhQ06Gn6z;?PVY~iwe7)Hi<&{r5*Hqf%o`$Q+>m|u6W9JD>&0Ib1SP$oCCDbpDhDjJxoTZ6kl|}Px_{&y4o7bI7IiZQLidBm}B-uWbkO4wlDEDMeLKdx&I4@miR1<uf&8S-P@Ulw)m~ftHQnys7J%&U4ZD_&e2ayoS+kHZaLQTfSb!m|@qFoQ6(<hERwlqZm5s5Cs3e`-|ju~$YXxMVb+Mg9F^jPynv^cT{07CX#m%6$>{>`eOXbu>{mN^}|KniX7(vi9mrRe`qk}xwzAmbr9;tm54?2p>NoW!z$4vRigg+C`>;NG9X%vD(L0s}m$OqiKJOhq&a*9qomz<?k;M;hLsK9p{G;#28Y!9-Fa>L5bAMw+7;lm@P**ZQK9r$4o{D|N1$`gMZ!<N7D`>G=2@(x%nCZQ9|=B3sWY2dMWd>CQ-Fw@qulvMh(=E0+Qc{Y79R1F^pf(1Csp&*P<gM&uf8FzOpw&z71LcllL4<j(%DiUeItkJM&b(PrLQVBPw9>BEG<zfL{O@TcvbB@E^1Nd`M^G;<lQ8uCM?P~Bpy;zCZNh($mz?rU@85;$Tj^1}!x*bEPneJg&wJDFD+z_;`DY5Gi9cfNb*wR2@xUX8D%9I!^4zNvC_`+o3aVF)oymh`~S72G|PHgca!wW9}2W>hH1Cn_c5S^Z4Nr<bh%GCy+)6!3ksrVa<!j~cE*<iR(Kt$P#H1!i}?8v%T%7*LKnXmBp6JxJl`bJ@}cXNdS#I$8$6*|<#8^6TPNIBFVK0`1kj?K<uP52=C5U=YFIz(qvVE{s<b{WZufqksd$4$24rA1anX4>Krpkorp0)X5*TFkviAf{8%xHEPhM*9xX<U~3jU$ZEppk46v&r?7u4p?n%Oj$O>h)W<`;+-LX{BUpa>s$ew|VRdbCvF&EcC#2fLg`XQxz!QgAdE;}nV$)Ke@PU&~CTD$URl*P01Su|_NNr^u#M=TXuX^6RpP37Aw1ZT5*jz|HIBt#0sTV*Uv^}QDZ(zb10mntSl9#|}uTuUn>Ju#EcVDPr(vc&fI$W2n!)%4lh50z^U*(}l3vmYQGu7w%rb=Dz-#p@A9cC}R3`}+FvRw*AX}U>RVVx`>PYX$AB!7VhNTjOuhYX$zgig(YMWO}|ECT-QQ=w<(QaIc^b}4_&RoPla7@>)vem{;+CnjvQZ6Zi3Xrw`G5dw;rwM9+yK@@Ohh{`5f+vfF5Js1=f&POssdtL$fN*VMsJ{M}wahzvCLpwfN8g|b}*7i5%h_<D65~gpI!t1M;Okq*WJ#!L`mx+PxO{zK{f!V)(eZ4%LJX7$JBz*ob%X?FiB`5H~1lN&pWnty2K2=9>C>rr_-9P(xgc#HaQ7hn@TN0*w2mZ=fE+t+nb{fC5T}^>RMlRy<qBmb_0}fE>!h$PzpABdj72NQm-~SS{Sr$zq_U}+fApY)b;Pp329=_7Q#d8Te?&Nn!?G@d=MAVNd{=D9sQP=vth6C0!oSo;<BG_|~T?(ZQyO-0i8CD*WBA0N>IB*g*>m*6cVvTK<j?{DGWNH`0$RU10%M4<dig#k%scL$Z-${{LwyZ&PUkd{1q(JEwkWi(eyO_BY&(Y4y2y-qO+PH0^%4|!j^eJz8t!pj9yZGS?Y>_?!WhQT<`^w6cZ;1N#PXN$Xtg9%GR@R?gW^toivyxEbuoeYg<}O%j^rxFSfOlWgcR&i{>jnGJN)>$orXvVVxr3G}Gh}DqJxMgTSD|5y-_k<H0=+*AL@~JR{PV<G^}O09QCe@;zP>D0ryw60l)W9Ep0GUQ8DDie=p2yYmar^kq3ZpY!_4cA-luV$0Y@ADv@A^rh_8!e<HIrh6?}r+MF-1j`gqAC$4_DIk}n2}r?#>VpaXUAkjA4q>e3W8+jU9vJ@g8Pkkr3|u--=JQsqSu4guCH0{)aI`yvY-v;4(S7L)MWg--U=(g>sk0CgA%d$3cQgIG-7j|mOXOcH8puA1_85|NHLiN!pFC)BPZw`lMP6aV?HW(aa>AbAIgcWDJtD@g04Nb!qOOCI&e;`!f|%xwlLUF7WlZqW{_yeAeaG_hEVU6d;-WPtn`W`H83ohl=q%Q9eL*g`0MMc4T74BsW<+CSR1HOIUZ&GE**ij>D~L+#~HGdB1{-OYHUnx6F4Ly0MjHZ>}a4C5aI`&@)(EA8lWSZ`S@i4~J-+adgm;meY;e$S6O_U4*$WeY)(!=T50Ska(+R|DS}7`9er=+b8Tf#`3VIr=KG#7nB7w(4%ac0P6AxbvY=_io5<&~Hl681ARX2<IM3E95Fu@LkwI%<14eE=Pd&1TGJiDww?q_SC0G;PAxBm$=3-f?#wZQu0UgW6|(LGJv45RaP*%PH0Wo8}0sC9Vw~=J53V^H2*!km9t`#(r7e0OG$0DA6>kVG*1Jf&=G2F`+OQ)u&{&Xrn}wL*4O8N_Iar-``UmJS&NHOwzTVMlk$r&ZOlYhu&@)Pv0C<v|I=k>Qj5O$7vk)}M7mGWaEc{#ed^yoBNK0PR3*i^T)i^RB|FJnPB=x&NaRR^b}%eV#IDCbWtlOLzZn^xv@7dw0chEqO(<#*;i(7DVY4#XTeeMU%MUeO+4eL=SaO=x(sk{}fbNXwS*<q_jAIJW06c$8{qU|u_WD1&QUG_=azAes?1R?d%H}dnvhg7|)J|y1foNt++IKCQ2<ZfWx^lXr;Mc1mWC|??$VvNu$udIaOF`Iw0@rt%k_NhlmD&Cw&;X@uIds`Am0@T_FOIn^_IB0=BP*_R>(C`3ai{;KBpip;e^f#~a-(LTw|^FDRtbCM75OPy0dO~0B9`=er9-|F=pC;F0BQhwNI|VWr*BaaHAe0ubq*oPWe3D48+aALSfncFy{n5#pbYf{auaG|&h$h{_H6wHA>foxOHIfy24^Fhf{ieKewVjDZaq*5$4E+U5>fBcA@<yN8@27~uIv2-hIVWsvGh(&d$?@*(}ygM&>bqqAH(Ut4`R5$=Z?fYzF_#`!Od_zd&yT*MCt``_FJ8uX<A407i_b$T;X2xm0aE+i$T)G{*b90gnUnbeKhudby_|{xlm#YBj)Ss{(6!W5zRN6iW8yCEy+x{`NVPrE-Cc$)6sU5>wvG1IBj3+cWaC8fur-(pveACvB?Y8fv6}AV^RrB<4xrHBH<4y7v~T#TatT<Q?evYli#boT=}L8eXTaIO?fbZCOK^Fb|9I9@}rZE0rMv?P8)1cr89cq{Uy#}A)p8<5x0);kWr(5mBzORMv=M72x_9aa<EJZEYEK7pa+ZWBf$SPuHh&vT%KGcr3@fXpQyR;14(rhuPzkceH}Mzmf}8^vWZoEmeXpV)&p@)Sf+_PalcmRRo%te6|BamkTYACJA~|U2_=~Jd2R6B72j(_dikNi98ZJvtA}dSM3k8q(FFyN?A`%(Kv`|cV+tRFIxl}bYM*A7${M;=I21FSU(?q9D-_UB9V)P0OfbwS15QeS_>8_<x72?Hdh_h}pGDkepxNr}9pP*{*DK}X-+KspC<-Vdol$bA?ly9aLi<lbw-$;s*FY+@1CM^c3Bmrv2*`cmurvc7we0)2jNj7MkIu<c@e@x_)t)64)|--H3xLq~sF5WBiNz8q8Ry(7x<AjWiI1gUvignB^@)6EAlAiTg_mT-WS+ls1CLqKbc@~aI;Fb})tGi_)(@b)*8(-E<9|!q&1O@6hgwH8R7$n=0h#+wGWar-y}T*0%1ijH;R>t>>AlF>&%&`iMJU$EYnf8167Wcok(Gck81E;>w7)lxLcXhNXxY_{x^heRhR2DS76Kn~)R!(h{gWBY-hA4qjvw2--?)4%n*IOyFcKN@sK<)^VE(6KD<CVS$jXLTt`ZuDmN&~Uq())i>kvmOX4xFUqAU?n@JdO~*93%h161VqRYL)2S8XxBI^86qNqYX=;tv=zi?K5WJ+-m|vHN~?1{O;4pk|X8kH*onUcQo|T?23RA4IGJMwK3U(r@CW%tO)l%$=)dS*H%9=G>!-|42X>11E9NS^_E4OF(iTXwb*j(3|)x?{2^vuGsi!8_f+r@y}}~Y9f$k@2r?VM?5w1%guFEe+BtHBM>1f!S()LyAk)r?ZT3-bX_A}9(z!df#|-1#|&)wKXP#j0&ou4-HkwFH>ckf8rC+uN&o1ZiGZSn{;33e^6iFi0yr;EV;m@tF3%cvXR~+61w<_W)v+R+D&-EdDeE|N=>xMT=}Z}|h`BLXK24tSOCPOSBfNb@oy`QX_0Zt?5UF|&yDO7D?x5%2vVP9mx;vd}lffjk0DFl|1^lhtILD#E<IcJG<T{{3UClAv$<-lNwl;xxu}@+S1WC#cWheN{pNlWvcN|A1*bcrLUn)PNUWNJN-F3Ps<JQGvA#HdLy7u=(qJ4jzul(!i_Ym{J$Tf9pmuKkZ6_sN&L;L>^N9&!c2hZ8jsg?ho;|u%Qr0BTWJy@B4LTZoMbDn!jQLMrcMOfVA=WiKAQU&{Vzsx&C4Oa`mzbeoM;^a>7Ghr5hV+Qt_<@-&#8&BKPF3sL_uXt6`=(zGNv7C#UD9l5@Nr87pMOj4T6XTiPU}Y?R^f~g0muT`j`ahJ<7*M!KW&2;N;y&tVzorFCC`8C7MPuyaQY!5L8)HuLaAOW;0NX{eX2}60s`!{x9&wW{S9dHexW|eApv+}}*UPhE_mfily{xVblBcv5K1tL&SZYd22|2vVwRYn=nv|v=3y*LiLmu&)Lu2l>{rR1+MVK(fuWs3d)RXzZht2}DCoo4+1x$|8!M^c~w&u?ca7wwgSw$c_Wbon8?f>CxDmf;FB0BRn7J1WyopR36FKVQ9l}a8086iKrVHLUeGeP#1oKduIrpnQbr%+J!$pj*+yJz&$BdCQq3kT27-HQM(0`%!wOsg?+=ApPSYtYbDUM}8bne#WjnpUTSs@$~8v8T}8ybrqgHOQ(*t;sfD_~|D{K)1l67Ky+}(_l*=;Jv~Vp_2SHMs;YcXJ}WZQ{W&}1vTbWL%QZ8E?-gNdE<4mAB(LdEqL#OZF_^Ex#PFY@FIau$Cw*5Gt1hXxdIFCD2eIKXiaLsCy);;#Z(8E3R3lWa?l4TjK9ef#WEC{&o{bpLZZr@f_)elEuzIMZu;yZ{bQ8sbCi>Y>!lqu<32<5GFa^bSse?}$8}ZdrIJi6fNnw=8&0l74*sZPenNtM3XQho>$qfTj23#7?RKERsuKg)bj<OYs8s;D1<;a3l`oHG`(eyoH^riE|Gu;V3Y&B=wiwqox{T~9Rp4u}xJX7huXOC8`l}`R3HUFqs(dS;$*pqo^Nn%0{Oto<C*L%^!0^b030Q&2ovYCI-)0vcycJP(*2W--cU&wfs7Jk_h*0z@?%+%_BP027!{rGMKcqQ?10!C=bV;{Ib3KRZuSUU0?I>(Uz^J5f#Z!ki<BYTwdL$5lBr=?y4m`$`Y0UPYEAvSGGulOxuec#3h;Q%RfSFHLdc@oe+|o1xX_ff&O5XsI)D+j&Nlf4AGaT9Qcz5$6MCFj7Vj#pqlJGFF4Ypag6>^nyl(Vko-fTdh#5#z}9-B4N)AIY9KhGuD9!D@=mQa?bL1ThX_g=!@d=AnceADnOH|hS$jUz*qGHsr+b=N6W^xN?1JjRcntEQAQx;yP>gPD_jnrK%G$GtPHn#+vdR#iB1Z77C!?_9b(VAk?S@GI?{k=I~iTY&qg@tucCZ;~T`6okYs8uVv6x7k>qHon>0FQ;c}1d>!!!W45(DD<i@((Ck*WvU<AjHHp#g0U<R$24d=gKx0AW8@=>%KR5T{?9#4X4&GS{e6V0A}QqrwKa06Uui$;xLiyt{wYb8@nX<N;ghrjEL&WLOPONGF@j>qNkc_q&Jx)KjqSU7I&5mc-^VPS3M8L{PKk~R;^Hys)xwc;^8-pk!pgTCtPS2q^Xq`(c3mzF8>9GekB|snT@(sHg{rKSrnh3JrNXLf?fxA3gz4uaMk9c_W0fM0Z(J0GS7H(rUoK`aF~ggt)UGeobJB$Nt#A+0uUKSkEy^$5g{k5reBiOQ?<s!k{V%U6x=?0Pcdi697Sz~JsLj|KMa4N$2<r3tcgWx2m3Xkwzu!;Y#H?d4uMN!zF$X<qwwO_X>9P~jhlck<M!UEA1-bd~K#KIX-Do<n*j19<F|HNa%%1QSuk}4MEcoV#f};I{TDFY?$fqE{5a&|Va6|xR(s8dxVMSsh%0_Ei7%78X*9+x#bc>XE>FT8Z+YkRbT&d{I_Mx*CSR_C}n~keUVQ%NfdXOddP_TYcpfwD-OaoibyGY~8tvy%1ya=MJAl|yTDAHHR7&Tr;$TT^$ZZnWJ1o!S)>I=txn%n8Vc3EdOFVY5FP{txq*d&I=r+yzcCt8UGl<OB9<|>=KIzFx|CPq>^Wc+VjLpxUv(?42GLZRiUw&S?o-n@u3d@GZ?VSDywiw2zr`pF50YUJhpeAnir?m&TSQz%a|AbIZtZ}!|zd-D6o1P?!58};NB_eG`d30nZ}{0E0|P6u}+Y@ix%6K>%afr{MY7ETKK#q9&eo;t&`Z#JZL{#mxlODPy@%_OW53)QFNRwv3%U4>)PH?bTEsm%0PMAjgwP7eRs^z3T-%9G~0zhBTnw&9nm3Zr|H1tI~eJ>2~gB$ddP+Q*uwf}i!Dh<i~Qh_GUv6P1ZILETurQPe${ClGSoQDIhZHk)g=ke)(6)<sOPg8k(ak|PFpnr_DaMfUE=2GS&ov7<bN8$LEJap}vE2-_p=IP}Q33?-uC>=8^u<g!v_XhFc@v}6cjYhVfDmVNtc6PNwICmIs0Mx=IW3+$Y2;L4}e!1)?Dmz?3s>xX{buDzDyucP*IFGLzT%0#0FD=Aqa>Tuxl9(X`H1;P1ID;%n0R9nUC>Bscl-C?|rk>yT?I0WQnGcAIKRta;U3JXU|edk*O)bt4{X+p#Y6KGeh8Me|lVeM%%tw=%$O_2@>|3HO%trYxdy8-|a>7XKpO!r^?36BkN2ch#6!_zPrU+$!?`A6`%D|PdGfDxjOezuel5KQ(e3puhxUkCnOK00h1z{%io9#H8j^p-XvKQ{<2jR0Gm$B4<+2UJ7owmI?^quxh~ea}o5bnzJl=0>|#QeD~Dly(Tl1|sd{UV!lGj{9fE5Q~cE>Me!lRDwZ~Y+riLD~+Ym2yZ?QBxQfOObexTyZg{>UZBzoc2LH%wbimccH^|E`^~B(Q~TCcA&7M%h!hP}7hJhqhy$n-M9h7F2xE6!nUrg_Q0SuiR)KLel}J+WHw!U+mRv_uK%)Ew6H<8CeH5C}<z^xW4aqADrR|;(#8y@VFc4NsR#gErL8vNN4Iy3U2!-JyYmGLgVN@1VkZK?DdM&{>&6t}DxA$6nqf=ph*8Cr~T98(49+P9=7(!}7zQ7#cf>9H%G-HXGp@|QXAY)hw>o8zQ$>=(1ccf!gEWW<PzAgnZwpDEw5LN>x0@W|mHB>qo<{Ty+DU*4t3|=<Dw%GZve>>%gbU>XC%e1G4aA7KUS}A(S%y)>`w1DLP<x`f%Tl4<ziEWk;1&;EsmuoMVh*e3mLqWZN@_~of5DcRqskC6oBU^2EKw8y=>N88$;`eoh=H%IhL-y<5Ac+_N`GeaXoAI5z&-2o?O_&fEixsckx*EwRW>NCp$s}$iP^KbkvPZoD?Kw^{^5|Fe^k}XH3nTsr?Y_*t0PKWyt9&`H#L5vl75whuuqOH_DSDa`!2e#wL!Ok0I=I?`B5N*=)|N=yCdiXyi6N)2+Zg;4#G5BZd?F1$sK%Lk3LEZl5PrMgWVK9C%onraMq|R;*wJ;7`CT`Oc=tf0Q<`1}=<j?U#xWsF?aO`l$Xsu={9DixO%X)h1u}RG_##vj6y!1DD_i(A`BeE4_Fm?5kB<-W1e8``?l#^R^-=6<Hm%8A52Wy8Olyz?!t9~oED>w!ZjpTE402*4e|{o^M6oNaMd&x=_J(QP?WwPA2l^;ueKjwmTH<A3LVMGJ`n-)d9hVUSqx=l~IkEw@(9jN_Y>#+ys!x+LXgcg78Hv<Ly2<0u%vv_1;cV+ZA|isedq-0!u<JS#wCd}EmEIk|EO_FnNII>@;Xt4Uy{xa?v-c4WacKt$0XAxrbhW-m;I4|8oOXLpzO47d#9~3p$y$C2piq33E9Ck6#M#3EEG7j(Q@xrwhKe$gTrCtgU?~jN<drt$<th1-9#l4<?aWY*=?QB=yU;v3v~+Qcq^V;HEs{rL$rCk&bBUp_)3jeGJbVy%<Yvac=UH5BGEsF2pte$P>oX<N=67l+&P1e-8YDa+nLCRe0wS^y23r_N11Mv<z9-7A882%Hb1*=cW>NH!&DhG_e`R#C_&c@j2kGL;vTL4*;1Z8b6h4_hdizaB39x5%4W8P2Akf6D4X4tzk0l-R!Ma;)8vrJs_ASCLn<aex<ZUVa6wul*n7A=GaTi#^?g`{}ph(-c)zoLs+$L!kjXw{XJB*^o9qO?;6y}a+UqVoZjgn@do^N`fJ2?nNEX{%T39%{BZzYlssPYGpVQkv=l|Q4aS@hy{arfTe1a>Sy&%97tns#ZfI}z2{ixecKkj+%tj13iVpawYQ7Zbk9ytg!Jr-_}|yKPlq;ZJTf5&~W=QWa#%slo0t3cEM7EM<M;z!MM&%T9ZN26FFy?4=UQ^NRrhVfU<HJTMD~zc^$2+L0`;NvaHmg>yCAeJ<lOaWvJ<g2yv`8|&0W5=1UPI3__%d8F9~zcL8Gna~&ZIe#wvv)o~A$R)$!Ss?7Bfj4W-twU<M|DKa{-F`89B$(!rHuB)c?wvq-0%kDiEpSzW&WZr`XuwVllSXP}@qxP&c5Id34=fL#|6jBY&*a@=)GKl+gJoIPIj?b|O$dUNfq%#&IvZ(6m~7S_a_?Bri4|E*|3tl}Om3*%1-6F@GjVC{qqn0=rLZk5uleKPCx;)K0UfUp`>F0={DloHMlf1>q+NUQU6z^<;+rtXxo$p5#-f4+Hho6|)$=>GfOVI3^SAm<s8i}mro^SpnbOl_4{vg<<8M=za`_c~!4Z3(=!AIi_%1L?$)G&5Kjhm$1~=WW5^%A@>G%aq5~wzbO83Q;NVVPi`IwIX4b^Tg&AV6=Al(>(ee^{FPE%>p!2fAS8}M=u>pC}dMFD>&P0};pzmiM$TOM*eJ%?x)eCMxD556hExGH^Q?oFr*0a4dujD^n<wG<Mv3pOH;ZY_E9R$;3_wH1omAD*WV>X4{nZRD9~jwIe!Cm^L&EZKppUM_L)6BJz<nm?DDp+3U{SZB=SYQXTQ9D4T`X;9Py0LYp&BUs{V?rW7j3MW+L(3a>jL#6e`poPn$(Ce*T(-;rcK7T%TOT6NHlk^Xtly0{s%P^sAIy5D{?xsuaxnD0yIqE%$zuvv@>@T%(7_@R!r^o9ImltWXJq#~?2XjGNqEjvYoE7omfFMThzYlRfU*X1p;zcdjj|?$fV64Dorrrf64-7qIAwMM3-IdxJKRb42E2Z!IB0`}l+{iN~XjeW<d<%vs1sZ)eaIITzR{Qy0ADAn<nirOx1`<Nr(R=YPhL<FBii%5<r{pL8>&JXrjFQ9>(xy!3kVGB0YoAP~i3~KQY(?@PjYz1Yut3@@NU8!3xyx^*rBOjyz;#Xoukp!CgkSY&%5#(~-X`l81tOlbr9Os!9x8}DVz$wjq>K8A-41%(eI`XCGI%xwz8r7hqRx(XAvhD=2cohU-=&;n&FMIIfDZIrn)v3s-rs}{ybDYmS+ZQLHSYaz!mfK=pmmV`B3yX<)RNhHlSf)Qk?SLsYT0-YBD{9H6u-yg^zeT_D9U=9euKRGT^TY;9qz-ZI}`J<l~njehoO>uLqAFvrv(laSOfU{vO@U884?CL$rjM=o`RK~JW#t;Fxg_?CFBT3XhWYd<|i%m6qIikuiiIj>V~-eFw`az^mP}jRzMVYKw63%4D31&QgA)K2Jc8_S-XSRGMJPv?m3~74wF(XCvdX243)T{RH<E&aB}FD+JDeT5#XFCshPED&iFl@bM@%#rcCBPwoU6It|MP;jCmw21I@XbX?}lj3if#8r4zbcwt7szpj59R&6`jY@am|nKsiZKE~PAOKz{wv2Wz%~8rSB$`J!()esuInKSB3zUff%q#G{;o;Zhc;$`xm7dih^;J*_5nhNr^yFtj79rj5+A6o7T@ACXGj6_sjofpkd-6>Xk^*0&Zb!U5$Y$QZ91@8am|f_nn3sNguOoT!ZV73m|^oT4|1I!n-W_<cXKcu3R@9?4C>%14syrjT!tiLFp%5($%a@zN_Wq-)%G`t=1A*N+Y0EWcp{euzLXf*i~|by53$C;|r>%q0n1TfTnEo0cZ!w2#Q6@aGA(oP(cY&F*6=TIt8=#e4NvoR()f-?%V)vMhf0;072^U~E+r+5z}(VsTUPs~t$ayF&FKXCGg#+;vI3MwRt%4F_c)EXYEn-`P8v&ufHGl~}lyZ}yO|01#o~Mi1y0q)*=b;I*X6M}-mZEqFXqbEU>go=SS<*~qQkA87?%{zfz}>GXJ(dqtnwHZ;&uX}XEUwM8i>vS~X<+pO4C^ahh&T7peXj4%WGFZt;0z-Rx8Q!~6t8;+k_Hf_wOC1@Jn@HR}~_#Fn@X{8PRGGQKHVupEL>Im202VD4p*ou3DOXn{JEn&wOxX$z|#--O^ynMa&+jw1g(ZXzU5E(sG+Un{E(}s+IZMynlU+p_P64!=16p(Sz-?Ej(>~`aNez2@mNu6VYEFxgJ3_%CIUyA~yBs)C^VRFMWghii`g=iI0oS_A7J$@3uyu>M^q>>OmlQolJ1_hj|!G4Uzy+x7R>s)&p^BYp>9ZrIazs8}6`t5o{u|*?Kpoa^h4+LUH3{R(=39D#LYAQgcr6du;b0!4n?iKeurwF=^0T{Y;?Y0An1O*<nl8L*>LwqX`oqptd#VRUWVBsx2k*U8&&=PLLnv3zp$dYNnJ}vq5<7zy@ifwN6zhitg1RQ=^zT;K~h1I!w>Rd6n0}BFzV|b4Xdo7IJOP1QOtr@sShDg-uOiijVxSw0glBg@aB|%1`8CEAYndq92(1Fy&3N;1K!)-f-J%HBP96P<%00<PY1ssWC6ga|Q(@CWZgRJ`={^`_inhZLf=dtu3O%WnVE4Ujd_MlTdGKP-a_heqW5z+h{<N^^>aqWkpb_0P(k(D;lHly(YJy+a&Al?;rT+xWzzhoi7o<Dlpv;qy(-w+hC&Cj=c<K1I})UA9_7RC$3@&vIyT#=zg32TB1CLig3NS7X<E=ZDH+jn_A$Lu6*-jv2r!Kc9D#MgS>qCt10jePbl%{&3ghG@!%ay(N)*OQkbBnh+i5*c!Ii%M8xVQhau%w%627`?{zUl7wz(&geDU*aXMZS6aP8Q;q*|8laC<PLOt0Vo}tz~<@vCZHFDkBol!*@j+-<VOKExaFNe**ac{T@g@=K!u<U!w}!GOr2PQR`2rgz79jsioPPa5`>S>6+cCma9n&MLCm0t2{*6M4Ui^^_Lg{L2c5LL7*rIr7%h)#ZaQYH-}_)Bk*VD+Mn8CCw!@Jy0Vtx*A5SpD<%;$Gza<h<Fwmlg%${T*r5f#kz|_Sg;r$f7>6+d3GHm&F6w!dt6C@qMrmM*An8zT!E!cq1R44KBWdpq?8KwP}#i(0*msniQ^o&DTrht4$BikU3Gh2R^?O{jGqY269Tu>X&i3>Tna2YCOD*%ynbv#4tmi`QK@h<*G{|(Z-3;lBlf6HA9OaehWLwZXK7{*+fxJj2H5z`#i{iwG}^Oq(qm#<(E?T#R+Jgem~?=nFRwbY7Yaa?TRQLG2CV}Wzn`3gAp0h%KQYi%{pa1ha`GR+B6t-*`j6f0$MH{|DAQr1S`>d9~utiZtCbt9f>!t{?<Jdh?yLvWLi93dZQDc)g?3d{i9^&|~H@~)1(oCZz6RL=(4)e<wZAnNgbjkgD&O$44(kmr8>A6M*&lGo|EWfSuGnYva8fmd+sd_*PUXQr$UuGj-W?K=w-)n`m^%GwL3vI&^=X@=`iZV^p;THg<g30-w;0#}@l_-Q27Y%_!PaU${4m!yoc;1^CS@OLp~u_^#nO}hojlUZfm8?#*SVncVsf5wJAN(Rz8d^RYw&-6ZFiY>uvE63Gtru~QBuAcOLVv*mKbi?)gm`^sjMnb#A($s)4m{<s!k&PYt?lEbBWja*E>`BZlXT9ckfg*?Y4(XNtLo6Ggc10}pK0dV1lcx$CXB_}*-phwOIX(n~1B|L3g%kYYr_i@`&C_e*W<!PS){KAJ&xy(Z`MVJ`qh2b72u2@vh@1%v(Q*g*xnL+W<xY+j0{Z|i{>zh&Td5zMcOjDVYFnilbTX~O#p!Awm8_XXK9jNsNKk;acgEWM1&*cC@Q9T$m^YTfQRM^hjKvq;8TtLVfdVtI257T06VvI}&bm%>2TocF9&zL3SNUR(5=zb6obMyH?mnkAdU01MKudUe=}Z0J7@S&*PgS^-yY%GYgK2lp`kTuT;KQrec##QbKn(1QK{1#%P&EvMq!K>)D90&g0(u}dfvM^(_y!VzBcU<qssZOcC>iMRZ=WIaK<w=c1+V1X?D&p<xdx9bW>HC!!vbO`A>PDL`~iPM6%@GrZO<b|W8=6!Gi`MaamaSldKqmwVOuj2&@19rgc*;p`#WV$K@d(9fj}g&D2)-h0wLOyJ-D(=JRT~w+a9l0E+A@K*M4_?|FZ^(`uPOUL`VGABXHHJemS|6p0G&*L@wUU?#S&&3~MF*wsOh^RQRU{H9%9*p_`y&_(LbRhZZS`%65)8Diq_oDDK%SYuv<|0pCVEy^4G5CQ;O@eEa}(Z}hyX0XqyynkbwxF1PriuQ-J5&1pS4;`UHgapQ*hKak^&@2!?+303_&eZ(j#r-dKS^gW(+SUqs9pr`$P8zGsw$SLAc8P+X$eTc0x7NTW>*B|l<3k>fOt<UTmitFhW>tcIA{#G*7ycMAJD3Gf;?cGY++tr*4ynn$ogl<|RHGgMTDdz~%)u^ZD3%cDuKO6rR4718*M{pe*fC`R9SW7=rAKvEIu*x&E8Qo%84OC88!A#~L7uS70pyYxi^(wFdXC7|i6c8{vrKqFn*=;X!-rRF*MtSpS;wSVgEJ8!DC1|Q8R%(^Z1QkcVIvhk>2#0-KxA8l)q{12XOxr)t%-_Z5`585Ls7=(Y_LzgJ^2N6TzTDmLx~u4d&5EU*LOT<3TF5Z)aP^+9ND_1GWD6m9kYaL1^Cv$@=hl&q@H2Q5FoeH?Fh-M%XMh@iSvrrL&L3UBdf+HH5V~!h<M571f1XRmg(R<fJ~_40Oc)Q7WuQ`TA=Vnya2Am=2Co1d!>0fl53K}rn)sj{*H*_nr2dB#neO{J^Lc6E^i$oH()s_0>?B~VE0X>&H`R!=yCO&0d!!B(!YFd^rv|hH-(HpF$U`RB<wUQPKMDbAgi~VTum<cbVz$H{fWa$Cfu<AVfYQpI{4FX|L6gA8E#9$-(1BF0{Fr4&36%Q;or7e@0D@{2X&tqZBpBXSEY<%m0#ae!KFqa4(YH}zRko-<vDSFE!~T@N-z#k-XMX<~htGA)3kmEjaJH?bT+-gFgXuTt6}!dRSz~b(k`^0n?h-g1ANw$nLh7Lf3@r6J32BgdM((qTgWY39_F}OTq&{t=gutDweiZuj=^9u`TEDNaK$1$psfeUlLB>0%Ty}ne6Zm^VX~rl-IaoEy6Hc*)PReDHWCWYv(vPT(CNL3$?Xrc;7I`I0Yn^r|tM=`6bv*T^7C7?fBpK8=X1qC<UPmTsKnZo1?^+Tq<D++GDLFKgvLr7j7UcDY`Q5&M_K<yUU((}uUp8$w^^JmGPtQDKy;3%h=Lwk;lA-t%7rPa7x(7yVT!h1QO-rg)bx(V0=<1@tfg#XlXrgn3kok#M!DP}7Oidev-aPYwPGa?GeGXD?zZrAwXiK-B6?z#vG`^Mdh3$lz)22r%>G<(6dByP8#svBCH~onq2(>*TMhaXN(^baR`~xyG{YFnGYl28WkJjZl7ejA7$Ny)Tu*L7~5t)6|jBJ?Zw+5G)-3Pl98bclPE?J~^mphpcq#6WBPsI5UbNK?LJg_we64~M(!9F&6#fOiVgttZECM#zdB<v*p+Rm?^vNSWYpu9H0Qx+;!`0Nxs9|Yx`zMu8ZLBd^X@%ZE9fv->P4BvY?{eb2%v(SK(3`2&(T^aY0NV{_Jz3uxeAwyd()m;B^6iBr+(39E!{QIHB?48r`Fc@dRV^Kwl)$smvN8NqBaR$QLC?Y+m5)K8T>Q4Pb7^fFM&3Nc*rj=?4zuhdk@Ha(AW-T1N!F&{E{_4@fVp&TO#!)n2zwgPtsQX`#q9YGxxS2}17{=Za6kx!nK5RQmE$}T$eIh(IU}a_(!l1yUx6y(nNFi#ZNXbQ<fBDNRefD}OA=6_Oe5S$BumhvzPe65KAGAtg=j$Z(yk@Jz<_6%94nr1og=1OwKbY>0cwxD?WeM`7(Z+&#t(Yri1*88;3`Oe?7TnLXnDmFx)uX9<o&AQFyj+k`-kY4gMc0J_qX&OIiQOd2BmSitre1`LZWc#gLjMWThga;1{gwfK3de`5LG-_Z#-k%cuI}Q`453j+j3C-!sz4M#QXs<nK!Z_TwL3X;j{6*BNVTS9$`E(!45`QmYU40KrO5tC-8M=C4Mr}cE^#Zg?y+7)$<MV*$itvKq?DY2mZ_y={#ivR1>7O7Q>z{G)IMgHkH`9X7PSDrqN>-G<iSuz7kgTF{nPNqNuu4p6OK6-;CFEu@=ehg*bnoM*k>F{f$;;Q<s%SS+GmatuX)20gU4!I@M}MDPRVQ-Ec|_ST7T>BBF^pxtifj1I(Q3s?9uHZ0uaa&Pj)q|q8H!iQeqc@G73XPrG;rX;R8Mnar)@@Yuq!0v=De%F?T;7uMMlTWw6_9$g=x6wmzl9BX0DWo=?u{UVNFN4tR%_A-q|v+SCJ7(mM`5)G-m}yCq^=m7wB=feWNb1*PruQ)^L9&VHhb-?JbI3J^8%6-0MINQrF=u806!y^Rrrl>uuY&Uep@Y`xChT9e40=J!fm#+s`;&Fk_DrV_+A8ID$T;z2MyOEA<4s@x?zmEnuOIWgLAhlHD)X}8^a=bqZ_%15h3sfmM(>=REqw$gGI{VaKN=_CzO;J%*K?^!|mr+(mMS;Q5~omyaBo-p|ou5#WFd=e6+qRzaxELdocwqvOkd82>aVl=&td74DHh~&G`WPdz<J~!{zX4ESAMVVjR-wzV@z#-RZw`v0twd;i+k(+*6bfk?5s}G@6)_5QCjNz^?*F!e3Wi`)d%h;bEa2>0DdAQBbtPctL8;oVWy1?If3XrCg5A_G9q}LHF6fR+EJwuQb^e1fJ-PZCe=lRGB+6?lu<!)=en~60;Bif}qjq|;L*oYC&cTX6X_BJl?=bm$sS;k-}55(Ou<r4f9GECj-sP0VWFEebqk=iO3zD9Z>2DCxxsT%P^j`YA!+8j5HVGfo!tzp80hYYwE3P(?}K)7znN|>PQEak836H=jj!m<{NkQYOx9Hu-eiC{aBN{byn+igNTWzejk7U#zcay-~aLOy87RplAy@QGC+2j*fqnJj3m86&}Xx_V$1`qzt@1nSI)8%vP{I5=QK(g)y;khx`cN2U9uSLb3_RPH9Mc>JM7Nf^@vbZ4Eu_{qLa;;l?`Q5cl&ni!qib@8OdBk=+xHd|azzP*hKi(K#QxcqChd<d_?E-%vI8Vwy6D2vDEs6IuPzFFD0R7ST0)w7vOu_(M`P9<ZM*f$36_6G;RLvzcr-?#ww!>cJlSt@x}QHk)VBqw)(A#@K0#^QJ~@KqwkmafvqU?zRM&m?b4!8{mjO}IvyMO;M2W&9Ye)e_rRdn^LjTxn**bD}5le?kcaT3EckLL@LkOa(Keet(|P<lTtZ{8MH2Miq*O9xnHl3~rPaJ6u}BCtVY??TvsV>MK&8qH{LPUg&LkqIE1MKFzljpzkPzK$40C0^9=i%RRIK&o_|oozOA!g$Ju%oa2;c^rkQ|rRA=BdcYx#DP!&>4xkbW&ga|X<71<s^0OQx&r~i^Z#FK*tq7e0pTP4=^rCdwahaYkN#;kkvz|eREAq&GlRX0CGKx9hUfzpLpFB&zc|=9+w7<`RaTbpDSwsuPIzu)26d90u7CQ$^Ckt7n)oY1eXM~sDo#?sMHxM0kGAj!S$=e$P@qbCIDnIUqxDFiyXo(#kw{H%YL`QHR_f~#W5&kQg#=S9zuBMm(lKn)EET@i+XZ@@2cA%kY%zsaPc$+lTP4`zjM(mq6Eti-8FE)x?Jg7k1XP-b>KjJFzO#8<Ny6^N=*{EEb<_Bu$6CA(EKGoQX>hgGH)l&<lqdJuZg5x0j#XxqSL2ijW;@noreXKI?PL(r3?_MUaehP-rq-MXBkH2%MQ-e8R9SpL*BlUuLeq9?w#C`zT4fMvKbjqe!!-~cO;ckXLlFTdbQXnNZNknfATXVA58G!ORsN7Z09T`iFAfi)R6bz%^+Rqp%+#R+xZn0~IQVP>vB_`NY1I*pjcm3L49}OezGJS0bA;demM$eV5O0Ia*9UU|z5EliBb^Mo!6sEKeB5jQ=WkY^ce)1MF9iDYVHdVhH4FJ~jU#j-UA<}fDq>y-%Tj{C-M2HW^3HF`^{GAJOyGk}I7U$FaFa_Dt3lwsQNWxJGhlO%N!$!Pt6pJjVPAiC0+1*1WGvoSP0@d`v8ZO4e^<`qg4;`*yYZ$Q#g9mVDn^l$3VX`yy0~$HpT2MYVQfj~j?(e1Y3&JXckcRw7-Gx)s?#33uCGy-nS=zza6!PtJqO|Fu!`o(7mvFWO1{V=_hVO&KLhBktx$V!aepO>X4i<+x=9%5LAdj*G?3qX7n9PW9aN_#*c2NkI8Q50Nq)buUd=+}Rq_(Yf=LX4YyMg-Nz{qSj<B=TOLNtsfnt?y?lU)6%0<@Dm1eT}uHt5Inwy9L+nXkH6B4s%v6>@4W03zWjNuA?MO}<ccM$n76ij?7+=-0~BU_4{Cd3Fn}afSxx78n;*6%9l8of&NT2r9Wmd$8Zwm<~De_d3z)Ezu|cP0awj3hfdi#?E6zH$CMz#sy@gZ#)li#6gbWl(ktbQd6UKYI<d6nwu8mm<I@gd0~hCk`WCVQL%A^(w7Bfw|%ayuXYYK<2uD|(sFRnB_$X$eu8KiN1N%f%JZJ=CGyHnq0)L*$8$6PsLPU1_~nyeUhyk2mWua7Y0#E(jbS0I%46cSIth)VUIOKeykhF7RU0+i4#-)a;s{wdZZ)B=Y5?S05)MdzW5=g^BbRqDZ1Z^AWbZn$JbX^D*+p4YFK%fU@c`c^X)-COWoQt!Ewli<=SboL1}%u4W`%gOWb`^`@n{gYH>=M-C%$9z09x;)L3PD+kKW#RL<#DAf1KRZSucG*wPe2^Xy%cKH`+QQj!G*epxPrUk?XX`+mF<#QL?}W0FOYFWS7u=YJ5#iQ%J7vd)Ni#5(5x(0`_LEsJ>2mg*CTPJirlx)yV<QYb9W+fPQ7tW#}%62)~sf(-bjbBTB!=(}!LZ_8z;qUZ93k+B&U&Mrm6cWud7)Z5yh8jpVIXBV(X;eyN-^)jXz)#Qco>C9Tb{q)XXDi_1s&9nbM4XT<G$=PKx`!ph6W@2BRbkpkUmv5C1MX~;+99sySpnpaKAd!)f2i?&SoJtXPv{F#BzIXm5#`pl@)7{v79H<S~oMLn>Wq+TVbu91!Aql3T=W~y1G=c_D;y1+)aV!2WfO|$ptn}@z{JuxBrG7C6aQMA){iV`$hb&qh6IxXA6iUsRVx*c{r94sbZN%}v0N;;e%%)@h+;4Ee!IHlankk$`6da}w(m)qROqm0xCY5O-0<2%I8>mREDUI{h)K5xhBZ1KbIZS&Zn0hAa(DHI3C=m7<Hj@G6f{_;v71532Nr1j#q`$Apx)qRC;xX%A<mK${k<OqZ-*MKY;F0z~FE4@3GnxV#FYKXDY&aDeJ=khvW^l6a?rM{MJnYIYzCtRQ){6@yA0uHq+^02S0Imhz!u$}%E<gnM*)&#ZmQ3|{NaM}a(C;y8T40E!Ej6+;IZc^tPhD6zL%p{>%U1j4}!{ctbAU@qAB0b5<EEmW?-7gz;y`pPZmS?(je(Wdd(XS-z6W3^#z``M+tebha-m^@8Txp~PQgnpV!7E2PU<UR4H<<t~eYf1`#;;JnzzpJ|z~6IfiX+w&?nux%)2uyEkI}z9Yj;ncjq|X$rAkh{2n~I&)esE!c_q2l=n%*(L6YEvr_X}kAfjy8y1v0p_&3aa^p=D~?$VHCzo3}(70~o`N^k{y_IN(6eiSAlMf?Q7W<tV-<N9&qhyYsuy9NAzpb<A}g&bOyPjvY1<y$`DxV+hIo@tI0mzl?*YN-9iY~&-s834-@L@$2I5*UI?2P`E2N?|=M!$rlZlCX}qVCN}obe$WUs5{1gX!mgDcD|q8Qs=d22w17&Te^dn%Hw|4nXuim`#!rP|8*eQQJIw)Iay~SM1`z=2FXlf)Dic(WK6}go`YCrPE<N2$9R*cT8trccI^BLs)rINl$=8E&nb9A@%*xyExggPISByE;2d9-*7(R#KSqGzBs3{<aHP;&L>E(sgA#1VV(JWVPl3|~0DN~W!)Ouj;biqNCxFJYoD-dr#b*JWUud0m;oc#)+^uQ(_^*Hk&!kR4ulJWeNX%b{kZ634KE;{()Qv8;{H5FJ(zu8T%J$ix{+FQTiFnsWK}hh|#a1%;KeSo_l{j0Zm4M)6`xgF@YE`26u;mYu`LYiWU`1|$F}dGPRmHI&xWvn-I)f$-vu-Gzo77!Aoxj6YAU;_*pfM<$xu=p`bJ{>l;aBqgX=!gdOCtZ{yaCst<Va}`vIab6zlNm5$7gHDv%-~71(LME%Pp5i(ydDSOBvu}J?5w_0MX8ujrIRZof#gza`o{+dS5u22g{`cEj`fF_bl6Yw&!f|BuOOsJcl##Nt{I`%Bv4RuAK_MbNYx&Nz`A^1@TK9k2U?Uwy+7u5^}U@i{1HW2;9%wH~z%NvMD`Zk`8vYXvC=c>fIyg|8JsKKhFpTC|or~*QrtO-R-RQbGUSR4UN)Tloe9zNXFZMa*obWb&iF7dCVmeU33P*t6R<$LcFxMj$p2a3z-MJg|>rFx=ov${yI*}YG5HzJmHvmR(h>r8wY|0v*Mrs8{-vFbsI1%T{QC|HO>At?u2~_Vro(P`)hP{WBm2)Ert%Y<9qH7V>!Ge<Tbt@E|fs?;~o)sYqg-Va76|aXJ(YL6NFo>fL}5g<*cQ{u~+D%Y9Q|;x*rjkEuvZK40ir<BKpOJ*S_L{_Zp}yARpSDaH;p)*)5iam*~4SorsL{|A`fV!`nW#Van?eB&|+fCKNl$GmWy_24k8goS<C|P8g7%7PtJakh%Vy#LVf5@!UJ@%@Qu2x2YS)I=e9cvx|<QL5MKki4HlxyxrULVt@A&3s|0iB6;2Yt~AL;R6EXUJh{LMboUzYA8IvG^hcoZ%553F_m#sehA&qR5T;_^@38bWA_DbPUP9-SboVOZLa=%3ggD3^wNxno=8<?fUf%@+XF<7M_W?#4ysh^mHAghcr1;WpwQa67zh(e~jitNq!es1LTJ8P<J@?8Ua(v#dO0b($&#62wZ%*6&R)<Qt$`P)Ezk@?(UG{>;Y<>POnN?FnMZGo?c$+cezgRR(yLUBc{W?^Ssm;@`UNz^P39H1xCEll9W;U>KS|X28rPND3Kd0+K0?sd{I_Z#R6jpu_=6#mDLGgBkF7mOQ@J+gc%2~*1q81JEj~fGtnw^IWK2T7O2Fr_`w-n{_Y_CQFrw+R17Sr%>8(dWoNtD}ONj#+I6<FRTsp}~R>*k!)MFyJaVry4Yg+8Cyk+Vk=e~u=pVmrQfrmnwv|3!3Do;3hXURZI>>f?!+a_yX#D>ZqW;9nB*Cn&q6$MtTjmn&F-Kt)K{2DJ;D^LUhm)!1jsX{Kl6@>#B;070Ay6Stv_4FWdMzDQLiFaCU|I9Wd4>#BQP?<XhkQwU%b=9-<Ev8x9ycME)YF!*#fh;{ZD#>^-R9|L<4V+r`Uz2Ua483~Zix$*Ycn^)M%{4KTqFRg{CbUpB#)04}obCo~)5%CN;N?ov}F<P!n5Y$fa2<1k7J&Dsy4e#FI{lVyHMDK&XwYlCpPriM&Jp?^opq&uh7+&3)ZfSjARu$b|D;Pk$S3DE#zX6!$0f?C{2^q%&VTwg^{waK};k}=o5{v~{R?^^a3}!*xVRi38d)H=1$-9p)1|p$^OHkMyMseaV$uztRgi>zFqgt#l_%j44Ug{Wa=>{B?443wa;B2o*7h*_<kruI4!LErWAUaYp&bdX5Vewg$D5xd<Rv5_sN9mC;&tZec;kmV)vA@^I9+I+iioFEa_$C{M1a!;iPl_D7Fp)i|-SXpE>C=8^NiMtO@$(RuDi)XI!fdD+EWSw5$7}}MwYqtu;E2{S$OZA`KT-|96oCdIDxU?mE)+w@!t>NKz12~YOmn8~C@GIG$b5RhPtgSmYq&WzA15MqkYTBbY8a_stU-zTA<c@Q?o_jNr6VsZcukM5aEi)b_hZ^@YhtSh*r)2>d>lI+Nf^X+P<)kPc}!2+V3gGtp$4|*F>Ni|&PRSwn0{#@7(dBNr1+|o0_R@?`D{FtDP$xLFy|}>6z0(sfVYa5>_qRqV*5DbkLG+$KQ4E?N6+!rf3*(3DSerd1(qV!gQ13PTw|X6igm(iT(IxygB=h4MYuD5s3-=vK(_Gs;6cv(st4hL^x9q45KQVlcw39mgFs`OIIZr}aQ^WEvQ%7x0tN73h@VXdJx2PlmsV|D(J>{1IT_i%qrXATF!_3mcMYVwNUG(y$l~~U|NQjviP7h+%|NMKTqzykofS6XEZ$~-Nw19bROJqE0ufOmdOjucJ?+WjME$&`9WOhAycZr3fb*QZHTrdBrNZe_BndSnM~!lt?pe`#HBqdLc-4SK?abmZFw#E=E=SGo2zBgqbBP*N*PD#FYForxws3*}SB(W9jX!>K*3}iKW>6MF5yVM+b3gdln|4+S*G_XGl88h(!=u&P5wqRT6|4C-`F12<G4fqDyej^Ul^ew6YGjyr+{M9G_P<Mcl|1eq)$iiz>ijmRJ{p$2L)mWo?2(XFUQGlX`n3N*#Kd+;>7heXTKMVPv21*aF<Bu0m(Bw5+2%lw;kM8AMTU+33?MAlM&iV-QGipaj0SujrNtNWBdTKax(ud;)xkK=*hM~k1LJ~81s5gDW5;%u`8-v_=>tvHcZ-9I<!x6!8j0xL<(Azm*~pg8xJzd2?y*u#8fJp2b$HYq`M7;b+@)GdN{|Y5!p1%~HZ4c-D0j2wb8b7MUFL<Hfp>VPEWhxmxBI&c4@C3+IwFtp+DWVgl0ORHE{Tr>FGBWsooieUH|!_L7QZ$XnsKC&%vR?q_FMQ;UGyiS=ma~8d@Zr%iU6JF#GM9j`Yg2sBMw|}Dg>}{>qOLQISWlDWgGsOWxRt-M8GoiN!d_R2`~A9{r~aObLDh0`Iy8eDh`@^?@RkQewU4?X-Ud4O?hw_m9D-DqAkf6o1&@$J`XQ3NYuwdo(O4eSXS5N<3-B%nGF4^2E|@`fB@m@a4{MUEajq~1A2@}6~k4Ph%1B>*oS-ceeb7#qrTUOqVI=zpMA0vv`gDtZyvB$S6&Zo#;-^=t=3MCv3{D(oz_oCz}43zRQc2a^>|;wJS9G?_N8qa0PAUKGB@NKjVLVX=D@k30yHJcOTcl$ttq*kF#-ik&Q#}IcM!@W6L}pqBq381a`ng+lek1IOQk)SbGGWwMz-t%{SZY*Vj`ISSCP1V=oE+7U>Ub`M-!|7#0h;y(V`@I;9F;zkx29ixX2Z*wOg9roQ$%4Eu*&x$KZEgd>OQYN;mz;?Pxru*Dt9!wYYt+kkh`;G#H}p?#3Wy3=naMqaI>!MA<M-&J)wTkxS2+>uWSN1DmP}>Lj@FP%c>>RF<V;usE|RG1ggfd;{s*pU)N9N2S!7X)=38k4)3ZbfTA`vcB)L`()QGzdAcCSS|KgtJ3V()&EVhx61v+D?{Mgi!yGpScmnRd#{sONhd@!IHhveHZvSsd~n?O?21IV5Zc6-cV;f^&XmZ=zpuw>Uyn4loKJT5L$GH!pMHxP#1<}QCQy9T87QWT$cx>*1+6<xW%PRR+ES@noJDKO(R@)fg8N9r*PQlS#d6MdSxr}2BoNzq>_V}-WJ_!4SC1WTD9ly-GC;eyX_h}ND#9EPCrvM7lI?4YhO4y$#bRH+fPf)`-0!WX5w=<??Tzej1un2X?e@viNAg8tLF^R0CWntcYXyb*#ROnCKRYxMi|S!NhIvDdXHl%ACy|+K!D;MEq@)Vtb8X;Wdr6%yT3Bp%hlJBCgo&ZjvvuFyeyBcB;lPPi?DrYH^MatNdCf*MFoj8Pc;38O;>nsAJ(dau0u!8oZXmGZ$6%&(i=k3@?ES>6sBXV1(bg|)KRS9hH<zd%j+}pUQ!Zw7njCiGY@pCLkd=E}1ffqg%^+ffQ?(V37+C39C*J#V`TyBA0mh_7ZHmUlWJZ4w6Ye~Z&J%dz?e7)P6TFEd-g0+*xCyYcvi4#^IyX{N{yH{arQBbN_*6she{(0VuiU^;KXv8uJOqjSs3xCE{=BQ+^x~u))S{LsD+lSp<Bk<DyG_q^jJ<pc|C5W!eo#V%`2~^!I1hmspGv>nyu9h8ox{LAm_OG}i^jJEwn3CWLE^!+*m-96T;8ya@&_CZ`|TfxFQVg4=Dl=ojbR(nEz|)e6(Gsc69nN~Z@Pm?e2)<p8YB0IvHddTdU<L%OnZc>-T`Eg!A?d9FC8j2wKrYVu?ok9$tpbizb_vMfPwNxDK2UYoKG}rn>O^|8{~eLPy@P0E137GK*0`w>gZxQ30XzQGZF?5HBU}baCnVx;ji;#L=Y}B!}8g9u%%+|jrpv4kdy_b?d(nQRPSi9R|JVJgA88QAxH`88Dy6m*P1kme(Ol)V@sfwBJjw%KaHsq=SV5Th`&~NlZYXBQbW7RYhBxKrh)p1p{#cYK}W#-^<v~`wk#u3F&bB(c3a`t9CU-X{juctHeV64`7uBx=ojeg<}japvZlwkqkOG!4W;sXIm=OSzLcZ53(mE4-TV~NJ(A_s(o1}KvyYKl)mAv@x3ZWPW%DC33J2;>$fa3^GY|XR9#$5l=zD5H;lZCOb|L%1<aj53+B(HQMuI=>fL`eH8C+7sz|h6d7kC|Tp0=O7ufp93hIOJsS`I*3Q%Y#3!}RwpjZK1oQKdxdfdf?@Lr}kgremyp7($sFiIYD?m4UIrwkkvH&!0KTZ-JPwfq7bpLw#xv@}GDpfc{;`F~I`3pZ{38CJ9a=asQ1B#9R0FR;*>HVPkqFYH}|8M?0>$o5~qfY1#jbF=6U^9GN#rE$`K(wEU|#8=|T*2BcloYr4mbF(?%ROHLPJw9<+sp0r?)s<Dp(^y<h{e?XLze-|z8OfAwLcoc+~44vIA#XmBQWW+oS8rX<pxGgtL40zbJVL=(pd@aUs$9w}g(L+Hj@3q2o^Gf|pyziuKpvIBb@77m}#9&ClYdntlG<sv6Cw~JkgF%1aF5X!JZFykIUA+LK0Gq?mpO$PP2jm*!-n`;7ukzmVkDiwV_GZMG`gV~Ba=jC5(c#fVbqvL4bv}Xu!S~t-#Ls9j1jgWs71_WWtOlq?(raa4JxB3TQ8_0{B4h#7*4kt8Widp3#_ofn{z`L;S`cs7jHQ6UKM$q}eU8rYaUeYFKbmE2b`@S9R~Y2FtB`RNR8F<VW9V+a%z=yz;cv+Y+Mw~GqNx5_bg2d2@YL=S89TuXWgoINre7n`Q@P4itLyo~5vgq*9k}+irb_&CW<qAI$J$n|0$g27WpEZw0#@Om+v@lIE@HAtDw;x!bp{8>27jaJgbDc99G&UgG|P$_^v|JYfHv#+Ovq&`W+3=R&`290)3Kl{eQQFJG}E4d?r@?|q8Hd$3iv^<B{WN~YW3599<Wdy>*Y-Ws+p4`S$0<>RPix6eXcF^gva=>$~l8|a^J>acM`N@C~KRy;dn7NN)cKNQ+3I>*p(IFl3se5-M7T`1PMZdqlSc8lk!&a&N+MoM7fz)n3GLXNFBVO$VeNR>yG!k7Oo63<i54a%Y`}IKjCJmcu3_7WIbunS=7@S<C?*$5;(OxID}?))1{`CrW_KxXJ3X5SOs-B;hx%4%Q!GuN5Tx`6kQQXW6J?y2N$}^yS_^0R9KE8<g-TGTaCh|)?=2wi?=U-3A(b{J%}ol(l@rpf*x3P*KmSZ+8G%1^zLgdBb<t%76$@KZp+*9V3_8Wad>_>AWBj?&o=`Zeo<2|M@sn=B=Aw9g@hLp)T|0v6YJM3S;aE7J}Y>&&6b2Al(o+;8&T^pWWm^m-|c0B4u4Zi8+#n+mL7DU=aY+BQp17G6z$@Dwjlf!?>F0#UyaqmcB?fZTW_ZCCU;gtCXBcqo<%aEiYVMhBdH&DNk1)N31@=T8HX7v6LJSv8hjDNGlX8nzxSpo!GjA7De6=+HGh+5P!*tK)I`x_UV#kzo=&{AC|oK2q;V`5%w|2)V)vD}p)MDe1``Go-WvK6(iQzTO?{}W;!f7Y4ZQ@@a<av94{%(K^DjS#dFpxT?CDNO>&n;+0Aey40DMo2T-TBiYQzisk8KfBY^w58lVRaT7B~#^T)eTOBx<E+Y#jIFgys?$2m{9>ZBi5;CQ>;q$df4=o-*WPEph(yFLoZYk7bunfUF5uPsutbJ-=D@4zC|2pJm-VyfrJ?8`hj*XPXONF-M;8eg8X2M2#D;2=V!<ty2|R0SBoVt(kqYW2d*V9|9jl9pMORl+WTffo057_k3!|Bf#7LgceB>+zogM15T*OQ;>Mxwl?n;c)CHfT0#<;9zg8cL23oNpy`QYWnH~;#zf9$XJscbct*>cB4ahb#@-y#neaYmilFkp6Xp=o3GyKm2HJMOV2Lwa9b&CU<Y`Wui<m7z@09G>Z_wTDip(@)9bvsxLT1<JKLA3!gFUVrElxRqkfgs<x8yFdk-~R7(bUveJK%8gTRr9SZ9oGbl=vUVIQVQ4UpVyDblPK+UiBqhtf%PCI7pZ2oG&IabGLpE=FvK>i$D)uShKyirX<4=rXE%;2^pnB;;2{QY4NrNJAR3y0hows*(2f`e<4Gq1!gA~M*gWV+#r$>uOzg9bVCbc82oT(?NAOBKo5llrc>CRVlNRu9jP$rm?f}_y@t7bFLgW~wh4<#8}K}c4x}w40oD;GeR3>f9rJ>(Wf5}7xC8>9yUlrx*w8<#6#%BSP`?T>;jX6Wwqqo~VwO1O3a%R_xlIDF+s3?+)2=Z?uvT`w4-LI|!uog}G}d}-+P4vL#(=Lsc^-UhMWe9EIc9A=EYvriOLEz8OTpAe>uYq{4oe&@|KKWb8xD6&s81?^RS=C62_Q=p1ZpW+YEk$Ock)+*B|r;N@dK2m4I911DR3%+0V5PK#4>W#8fel4MCWoy8B5c-W6z5dj!H3xdjXbw3kiN0{P}=tvK4B5&R5(y>4SP5TMnBq3Fm$app8niIN@2%s_|!dn$tx^A1XzASFR?F4*3LYpmpq4gq;hThY|WhJiplTghwfGei&Mm-<>OQuegOTF7-cbJkwnr9+lk)Chh?*-dHWLV0JVavBvtHPLvBvFi=@jh{E~ORx>t6=a>DR-^z!;!JD5<E!S*@&0N8IljC~*_<YVEEL(Fexv>|no1fzsU6)|`JAEQ#dcytY{2jgeqU7%ZRl|9D9k45z88Um3FhEerezT&1^0f*+nCpXa5;6LlT$~{b@jD)mbPaxggGCrdRN!7tY6AWsGu|+<oQC};hq;X}BbM9ppROS|C2yW7Um+!Z8WpF;&fBpz9ioL9lHC*_q+?McRPc{TMnhL(|3o+d*(S9$asq<wgR-oeT+J7IjKj33pxoXLKKE?&gmFvkPTa%%5w;3&hw`AWUzgM+eA?%WY0&n9oeLI2M7;-GT{LkB(Cl5yuk_C>z8`u)<~9kc$QbfyNihc6Ks63Mb(5_H*AB`6M+syTtV053Yg{%Jj7^}>!+m1~VYIOMVZ9maV%h#4Twr@RDGR7lRMPzgpzGp~tsR7V{*&Amg%7uz`{{vkI|*+)P@xcy4DK?Ovh2Y>f6bo$1RGLkx^#zQgpCRszTowUWiKf(q>Rzix|}=E&f|Oc-Lkew8q+!F^+G82-{aea1dtShJOIU~DQ`s)^ml?4lHcxwh+u8fo7|iyBy8C5X-7WLO5$@DhNq-odgV2w(kxKzPU9R4+kIjAiywr=;xs&8u>d`E-gB(9fHjK3%I95{?9p7jxAYD-&fmvhfXHMPaNV|OMd7q|aW8GZ{kxh+0gcdq(K>2)scn1=BHI1!IKjh^DpviocJBI85Am~h8hv<=Jya9lvDz(j9_DJIq8s^p(ehi#zGBl*S{CfK3oF>a8vy=h<EzvFCQ+;nOW3nRBY%n}O}S%A_Y(k)03?$uz)xsoW9xiyc<w7Xm@GuLX{2(aUckA-?8v1bJv=8%Gd`DtrMe<o*h?}Kx%XY2nW!3oH9!b2%E?Yglv7VVbENh+ZbsI33fjv5q6lxh6ys+#J#s18Sl(lIkf=|PMNsXsruZ@-|AC$~X>Q;U`9>hG?TzoZ*tvxc1wL5b4~$B=5+m+Fkz$VI7E9AL{xit{Dd3<cE=Z>N?<np5b*|6WUg;^<P^0vc&*3NQyyl+Dupi@RWuEh*5)wV01bLr5-PP*;E%lk|{LS@oa!M~4b-}i2Wz*80?mR~w>@D_Xlsamcp1Y&lM1&&~C;$}tO<3UcTebsw9{Y$}j3c*ES$spz{(GMJr2)oGP!c0L)l_A^8nINNxbHnxe2#>X+O2G|j}uOFX&dhm>BL3Z9-aEvixUQe_Mpt9|CEvY42gF%S4Zy=G>Z48M67&qoU8wrG@4toVK+Gsi2{`#T|?$gaoU%-XY$%<`BVtY&J0B`caG&Xy>(!iXry-TLkltT#`hamKFlN;<n<A_hyzpdbpEssPuHo<rk2u8&0@=Q>h`4<qU!M`$uW~WHhs+<Lhe^@ULP5#ARd~p=-|G8ge#spLOBg*w_`tUL3llDJ%WtH((yH{KDO98GvB(DKm`E}Xw0s4o8Fjpa(OX#rgbjk$x%V3%i-#L<B6ljEs_UE;d>T*UUFbNMSMZyYy+Le8i<3p`$@nZ0-C%B7L3KRPRUSpd8mNu6crT>d}3Nhb;+k71~V@x>3^=RI`^0{H=p^ST0Q=_Qv!buJea@>FtKXBqTjLPTY%q^Io(7%*W#3KP3h_HJJWBUvm5iy5&7kQNfo_+)K6UAH*QmqYT0+@o{)UqYGc=2F^h;a3_8oui8to%{sWf(2Jk2?ZUMICOVZww?c|9iu>wAp`ZATuE8y(N_x6K%eX$+Q;>=v^1%$cQ<AH&5h<i_vHSJSGPC-exO&!ZIhMAj{8GUQz6@*~{X^3yXFCoAdtsmhuCzctRIdtp!&~Q%s2E*v~Lt=S;dcAD@v_es|LdgK*S-4F2;$hWo6JUmnYryoN%PpzyL#~ZFW3e_R0y*w9-GCH5tMB-mD!;ghJiq+^$X>8_hi4Hu5!Ww<bKCDwe_$)9ia8mPHN(i&qmb3DJ4Q9brUVIZQ$NLQWK-TTZjdeWqlC!^dsY9vS|kkmlbE!^AxpGi6K3tbybqVVpa+dOW6gABI^#1w+z2(<)2MePb-G~nc8^O|ycoP7n6Wv58CbZcVn-!1$`k6NX*B=fv7{=Z1Q!dR^zPpA5U~5{r;RL!hl*U!k$>K?ziH^cTa3V7?T<G0gF$0~8nmylEbiy8J(5ZcY`fBMvEw@4d$hdQx!Xf`3u|0e95g+)G3HD5mXMo?RXXZ>MLT?$PIIoJndT1-N-x5Zyo1y?8~l#7U*BeickNFD)U?t-f&II0&fsBm#IEu2RADag^TZ`5wC?@F5A94Fr9R`!RJw5Uf7M3RO%m&o2gRjFMA;Q&L<7?_3ty3SeW;`wdmQgqak^`~FUtsAT<ongZ;b4@-qx5#A_*~?Yle+Hdx62K7SO`d&pLb%>L8k+XjP(^kuzPFuv{%J+(xKHV5xgMx>4LPZHbJHP9uz3N0=*No|A6fwy~r#nbz~HRoHy(ddVDNa1(Mh9SPaUp}V?Kl*Awo{&MT72JK`p3Q;Cr>6<gokS9?&5JPW_%9W^lE6v8f!I5LEM;2HChE8i7PsX_U)`g$ts-MxUT^bH;@?+@W`rbzGL;>$ctwLan`&mPBhAdAR4~-%<3oqXvC2c0|Xc13ml2B$3$GnPb)!0bo(rZn*^8_j+>h`;->OAOro^hr)bnl-b;*08_5$|B3f>|-I2&O${W%ZggO9n;y2gTONvxeK*S#Vz|Kv5He9`h*z(IV0A>nhr8w%=WgJu)Gq(&M|N1*PzWQD(gdHcd_yR{+eWGI`JaH%h$0h&l6D(?V<|?+@za6Q$k@m$vHchucZ3l6bmdO{ca9Twgp%i@gpR#e?vM3}-PbpYe$)EPZb)Rocr^q&JKXMllMsfypPg=&bMFna!wbeRLV;qplHUPwAUtH5B~{ramGe^;Av&i69wn=uihS5+wHt;5*lPfligi9amGVzY#h__Os{hv9qSZ!o@Bcjzn|Plwxs&rlZ6}f@903_FY-fDIaWQNRZ(`=)$__CyjAoOGj?Qi!VFe`xNTfh1Y*qF6kTVXOxfA6}6gJ#r?}bDXiT4F|XO}l{-D7C)b3RW6Fza`3FZE#9?MK;dv1(29(OpO$u~1cLqEMe@DuD?)I6B%z}+9Mb%P>2m_ON0vuy$*c^zbv@64Gt5;nWHag!?NWDE)TI^!S*FB&>?|}svQ?)|ZtW|=aNyLLW-M;nbjaKWfT4gF`dR!5eSWOKkNRA{BDj$SvAP@ZQ*$yYUC5#+=A+Xeb0ORf?`00yholXJ(^W>bCaol2nfV&Ac9m=RDeP9^(QgOV=;_`mEKj)}5^OH=5_xL8$L6Niy*`k4|J-(OspgZgoVyzeX=&q{_4=7rBW(8b7D?9cO1)@8sWIYIZV3%rZ3DOjwQF;f-N1_7kr);h|_iS5xP&c;}6ZD<r$n^5AYR4|GKjAY^PT=gHZs<sd5o$VDL=&e@<@LnvkcP`6CIf<mlpfiG0%;0b6q*O|g7y|-rQcIIqyLxovp4xsnWvWpsen{k?9P6K&J$W@?;dDX%O^9`SS20die>*zoY3_8wr7ItYbxg_Oc4~qZ7tlyk(-K;W*cIvcq>nBuzrXP&;Ux%c6Z6RI#-bo-E#kPSS2<gqs0|hc_07kf@5$X@c@Wy)jIrTYP=Y78$!WMKfl96mfy%t^d14Aj0VuPO)8yjRP;Zx$ZbFmO?*Pi|Ki-XiO}M3KNS`V=PJ0bPkI*Jna^IF{z4lJo<G|BXPvOZI;ejqj!R-*SWRb%Ov|2Ap=LhCWygC|Cc*2n-=%*4T6vk`X4Db-)fG#>z0D1|mImTpP==gM(&=v^EHA-?y1e^O{BN_}0N~r9CZ{-ecO(d_8sTGiVQDuMG-s!=brhXAL=09P=DCwTR?E6$5{M&ur4EY7x$luBMB_RNFr^GFBLh&QkZNMc2$<;R?rsLLDO1%*YnznZAl??H3<nl9>n0uM?1OPKM6&!5O87ijE(uFQHSM<$ULn{hj-Ipi;lPK2Q@AB}F-g2dHJx=~+OvmC;10lH=%U%uKYh=FcgRA-2~d>fKRdKL+%KA=&6dLH)A1O0xOQ}0pz9NWPeI2lof1HK=lS@e`7Ut&g2Y2IF`oN&@;g`}8~hsAjx$pw5gy?F|9aEI-6^%r@%C|R>sgOqWHV&p(r~|gJva}}Q&7noM?)OMLjcK)ClG`qB<q?sc!_&^!6?g?cA#g6aUnbzgsR?h;6k>2)>AZ*<A<A&LSaY$p&qmS?)y=gN}COG8TlR!{({0c!c~ugH~s%0LxvA~(R%ZwO>?tG6H)lYx?86QH29r@M`%vHG)&YsY}=dA(+1ghe@=;e+gTS@X;bM(g05!|B>>Bm?A|6CFDY&BP%CoZbxl`Gr$>Tv5-3WmZ;SM_K`L(;*&j9G-yhf2w8buzeqE?L$zGahp5pS;x$*{iUZx`I&n=!sokaIbo@PIiPDR=M7QPelLpp--aaPFwKSk!*aI`D5M!xr~;X^YGD-u6Z&C5itW-ox9$7NdLkfe_&j&+{wn|)=pq$wPVD-gW1PuBxhTb&X`sb|%?G{wh^oxH5Q^$@)Op<|~Hr#yX((tBg^GzH;ys01@g)weMe%|5vf@MIwh>tS()9l%BVs^j%?GIM{3sMH*`n3C<wnxU}hpi8h`zXSH}zhGjci^}9?o03%78eWYBIrZ{W34#!hdGOVuvSw{U7D86GsYB$LCpAr7^(b*_c0;=ku(t`PC1mW5+&fDaF_HPce+f$ewy<{;4rw)M0ssyT3TgN?nHE%bUDa`9y3lWQZO?S7kZw{&a;YO@+#dlV^g>B6VaW3-0}!M~$J%l&Wg#*XJsM!ASt{Jg5<tJ_$Ta-InP)pK>ubGQol?j%mAVVUgHOjRP2PyQvLRmGtkci9%pv0vk&BA21%0pE9z~o9>4tyEs<Iky<H$)J<z6bs;u85IZj==dC=~wvvI7#hUczoNf?x*<t2smYl0{Y6EWh5hmG!>!QaJBWW|cM1{Bvd`6ii`?+qNg4i=08;(h4hY6e^MZHUa6EM51xXc7Cd-IeN|9c0NcF%Y799pB&YyS~iQMlF0pF;*_kPm<Z7vhE1HqRJji8{FTULq_0_AmIyse&&iM!e-9jURWu&?WtHMj1Qi318dH0H{B}RBHBOjBv1ZmRH{Lq^n>bS@N#wjG<H9u>b^d;*5j(mH^E+L-D!gLynk!KMiAH|kw36fejUDTE6wbq#lVs@kF}q!o(XP<~c4qtb%x0XGoTHe*)c%~8j&Ah<4T^ixgo(q^9MQ5ZdVYkKU)AFf-imUbMQbAwH10w7`!vEc-`U;W0y>hY)C<gk`bVN8L#qxNSHm7Kh;bD@Eq%%1jCE?!I-F1AB!<0O(6Xm%wIA(`B-h_Caycfe@J2NrBbd(I))bC&@ucH*Rzj9KMp`xieJwe}UOf@R<w%k*JR8%fWaKiCe3a_sfIfnV;6MqP{&6gUD`eKJTAw|>zC1IVe(XXIg$7-JBSmFkXQGH<1ajV(R_r|$_5&^p99I%ijzM~V-e2{qztPy>Xk=LK4BsL%oU)Fv@cMdPBVwbb?)RhBAcw7!Gcg@>bjkLF0Drr`Yk2t^q$ufGpu?AVYs<x0u(5*U_gKgajeZpb(=xevShF*-QQiglYPERs<WJG+n4mo&b%N5|sQD}V5qB@PBvu<xbhT*oV+NBEM!5E8kQ@$&A)x$T+=KrZm=RTls7{NJx}Poh+M3TLw&)U=u70b>LhhRjY{a7oS>*GsEv{bPVxET-9Yk3)L1j59%FwWngL-oLM6<uvE*dq{v=4YjpbpIeza9aFINLlSYJkaw3~9@yg|e3;+@|HG4nSyI5x#_vB`QpIU1Vv5MXh)Gs1^~`$8m0B(~a%b(Ptd8Hzep5nz|}25<n>Ie%&QMOZLjO>)_k(6<MUdKz5TD#cwKaEbR*>UQ3Y8#hF@;`IM(`%F9JuWX6b%_oh#bulV{T#@=^7Jo>4O%a+~LWn`Y|C2$LX!%*}LCq^zKIE++1kjO&m!?Ff+H}}WIA!y7BX`Xsu(lJ{1ZS!5cgaR3Sx0oyw>4eBWP^hAtqkQ*WOLgj3n~0`cxzP&tblSU&bO?-BWl*P3a#L4kO-e!ch0nHRGO7*BoP~zl5r~@udX4wA<tm5%$&vQNCnErnKsaU2T*lD>wD}R)J_`|vrw2cewmZ{W`11%2zzr9Hf@h_8cy3_Za)?M{+|nCAf<z8RP>Fg^Y>mt416wyTC6W2Pu+W7@7oJT{b$5lMXUKKuvCXcO0rOt}7_@hT^nYbGTEL#Bw4pCK7F0YRvL*}6V`*dzMXg~;E;<nyY@6$)yQ*Qh^kZYL7f$Zo2qTp~rx#x*0-~i<h3dkH(@JjSPDOpGkHqX+WkH54LDdM)D7DB3Ov`sBP3Vu*a#VKQT5WhBdT#zu?muZ9y{gax|Cx-(@?D!-IDZ}&u%_qEaG;6MWh9*;s4E{Sr~}qrg4+9*i{Kamd221+W|16j3ynznZ^StnY#fxjR)V|=%|dP(IXHgd41zPmDx=!maTOIbX~Kc>PB>0lE~>}gJMj8SNwFP-@xuAkE%t`9@qI0BDOUrh52bp0seTx4myV!TqsR)yQ5j)`DM-b~&(bv0<zDP`%@M80`88k-8r`PM$yW&AFv7j*Dv8YP3~t(@+cGB=D2elEM>&6i6c$y5bSe|sCOw-XOg4<jKhP-)xUfZIHOTFv7N5fJjeq{SrBv@$_L!34n2yOzQ?jS6cV)mAglSf{26OgQ^2x8y9@hmLmjQ8+uVw#JZ`$RiC5;}q&*e6Z)ENLQ&EYxgNuFlW2tMPFyX_PmrT!T4>p^HfXhw-=+P_UF3FM{EG|7))qNcDr@Yh3&M*`P_68#ce3)U)nKpgME@Lf+R^y@x9+VK3`uO25K**|n5YL9;6SSu}Qqbo2pRLkDY9PMH_^(l}o|7}Ef9^yiycO9hUK23ij%o*jzq!H-Uh?7ne<1m;hehyYrJ3URm8Beh-`$a`rJ<>?y)Lwf3A-4mP$_vtG=9G^Z@fY#QX!*d&L6$Zy-K?GP<m~@=!?{!k-^X2DUk>#pN8BUhZzJf4x>n??2m4<VP%Nb&Hk;eK5e$E4nqX0=SAHTG@SbUBtyfn~VC*dub@kL|aWb+=g$Ah)@^Pkz3BBaY1JE+i1gb!(_xD!$Aq^P02e1bd1{>va!eRm3B40H5THZ?_v>no8mpjOhGdCnRs(<5|@6o<~)!X^O$0`K-n0?R1S)F82p+T59=RW*-)#;>Hnu7@k7E<xlm0AwDQKO@<uUfJJ3^$UT-xMjZwKb_u?FZ2t+M5~=dzEVmb?`A-DVN*xJ}M9k$dGhJ9~<S<AR6t<13r>!Q8xKO8CYk2iMq{82S$U^P*PUfQtZc6RunJerkwaZ2%yt)R>BbgLQ*Iq;J2V9IAI~Xt*+2bueLVO3-ORdtwWak%PRGTP1vqBiQJ0Cr%-6~aelB0?Z#j<d9HNpx_mSq09qF9#eN;dR=Qk`075MmdgFndC~CUW+3|btnfMfitN?06K8(5fgViqCeg~Y%wHW3vt_DJs)u}+IR>!#MJigs2yZ>OWjZdCfn$dQuh7@srid-D8F%2DJW(Y(qC@T+}BeXMTWuZXtBoK_$(H_rBjvv{8Ds1|kWxIQd75muF=x)3EyL$0st6$SE>^_U0HY0aKlxnbuNCdsMbiTla>YcQ^3-fmJ5l-Ft|NEzPX?oDNoIeWuo|`H!Q%^9aGe?K(-G+A{HW3y!dVk<pmRA63YD6H}shus|S-!l6YEN^Wdo6IiQ~<~X@VmCEM;vxQYODYKg-lmiwMKR1)jKFZGi9})M>4hNpNedgj=vCK%Rz3}nhY046411=v^AhT0(VL!ggEzf%>x|Zpnm$(xPB&ij{(#2Cif^IdZ+d;scEqw^W$P*m;+8`THq*edFBkEJJfplnakakkUlUn_%D=p6EywJAMco3XJrU1S|`+Pt85QPmu*~KV>!HAd5iJeXY&HQrA?8|)<*kN8hi$Dk)Or-kmOnSKA-ipep}Gns5c#WVHXqTbi=vKOzX}=;qEpu_Vh9?J)bn#Bu2x>)IXiSq)6D9KDBq0$*3Sq)g!ck70fOtM_{w+fLn&{VbVok4k7Q6z`yM-@>xUEil)aJLm{WfY7xI+#}B9P+8{xc{k{9e%#KtESfaLe1N_ddydA;y{(TwfqQbu?^}Pz!{ndN$<4g>;zkBAL`c;!obn-;)!JU#21}MoE<28CE+iR4$yX5=;(%PL>b0<aj81Se}w&(nwqWi~kz*4B_))@(@(_-Gipk2`ZM=N)sbtX}0uZ`z>L7cj;X)+*TjS~`1sXSt<mNjKH#35sae?mvvTC|3?u+(C{r@e0;&AY9F8-*r`%XG6TrjKHcdY#of#Kd9QQ%IcYD+Tb$6M5crql7X>BrK*95LXwYTNhf+apYIf1g}hZ|Ivr#>l;ND)AkYl?e2(8FFxsVQBs!gb5={n_(S=AYiglRxB_^*EqVpFS8-y<lO;ejWw8(NWu}!%<>?iH>6EIbz}GCEo@jFy0AG=cxF}>SSF~FtYk8b-q-Mt5Sp1Zc#?WD%LwSux)T&D*`%ykAsN&1KPd0;!A0wWGj~VGfpo}5@sX!6E8@{ok%rT-F2MWcU-Cz+rE$`;Fe$4b>txMTsPmq(nkhWJ1N$?nNh)!|9UjT{CGVQG<BTZj#E3ktwLJ0GG1sr%U%H*j|KJ147na6lBOS_90_6(Af19^!0)j%M5b?3JP66Mb=Z6htGn!G`axpgVZKFh0~GL%Wf!Cbo04?0)(F53p?DB2=*q!SVAIc=Jj*HO*fq=vv*2d^EHHo?M;;-SFPgB2FVD~!^T!Hu1wRDkN?Iv_3x4==5-1VBgcJ{HcoZkE9VB8jGL8gY26VQ8&3(zYDFFT3cr&wi;KQER%qkIys|V&tv~_o@b~i$VIk_;rzx*y=<4=Jp>Y0mTLm&-=(_Ok7d?Y#&QWzp05;M5}iU006cI<!sb4Czw)=bgASTVL4W1%aWj8f7MhlTplnSnY)(DYr=D{#!TP@!+@D&85b<h-ye-9xrKWFOBU3L3x%e)-Uozcb6W_}!#CKY%qxVnW_BcqE4J*@o@%5h1B7!U2x!G1pd0v1ZSYZV$_^a22dpCof-5AKc~%Wp;u&L!B>AihH19p@^e3-X<3dUOf)x>JXr-s>fjjrb6ecqz*|T+6=`RLNOs%B35<hHl9??z+>3^xOQ>|o*d|%DnD>ss-#9h{fSxjgK4BSvIQyYSiALI}h=r^duMC@2-vW~2iRKS%6u^k6uz%E%Kl=-G#xW&6&zcNEF7a;&Tb{mKhkQ%mtC>kmPSTy({edhgsx912F)hR?h12U-r7%wMRR13Ub`j!gW>%}YvxE{Eh3|Bbipty_Dk<V(UD~bB6Ht-@Cl-4k|wa%`#U1Q`un&vn1qFa!@@3b4*FX_WrLA(ZWzsZQ+sL@WL>+w{3kaDd+B>U+EzWGFBG=cbvHQi?zYb$lL@Wn~X^MS21E<~x?Iekxm3CgPiG2E&!e(Sc~(=C*f@6Po5!BO*zE6Tz&VYocI28dL&dMy00bQAM@jMTp&!P>%M0Pr5CIyR*fbx7gsIw3LUVG{=K=9>x5EJ#6y;UcXz4_24%H6v3Q$IYK#<EslV4)g~@)OaFNc;oH~o?)4PfylcxCznTX>Kz_SFU;~OAlWg{G!$*2BfQKbQO<N$v<!C(P@Md61c`5#BzO{*AEKq7a*DqxI&3<fs^0?twN61>8~lw;V$^_$uGMYj>Luh2iC*8ByNJ?)pD@}PVZ_C81m|;Qy)cN1L`u!7+jnn-WWhA)GmqZ<(Z0ixp`?^-*Y#6ehe>9;i>d>vhQXi_EY|epybe>%43jb5V<)QJCq1K$_>KSn8#aK?!Y>}+BQSLTg0qh;YsZ?AeA)}R;qFq5RF1l#jAm=yoWLBp;p3x#Itd(*P@1YI?omB=W{@TFUjfNI0rpptnb$vC^t_{!163jltLe5TZZDlVTqzI1)%|N%_0Ug6!SVJT>V^R57qWcoM}B?K4*%T#{Vj1JfqI$rVE`CHBE2z1_WR8-2KO*GC=F~Q@mRIZ31#Hf&6fHo+^0BDv^j=qVDA3I!SUcIZ6*aVStxungwd;iyubMs1y=Eu*pb^k%L$h@@8^?It6Icou_MpG=3>Vpw2kTwA_dPCy<B=WW`VlP9$KMr;zGK&_nMuhQ(ls2{k{(2?H%fLaQ3?-L!bk_qW&r@_=>#W+_RkNhb8O@yE3K-w-TE#L;kFf+#|vjGo`I<Xd9>Wrze1ir17S%-p9%NbNb=qj=KDDhgDJ(P3kT!ur$ptG6R5lpRD??Tm=8R$UPui+xNFWT~neWt4)aIS4;uEosl2s$;Sk!c-|3|zY5;12YuhwL3c*6mzi4IM-d{~W<qmI2+PqR5^t^~tU2PN@SL0JU9m7}TVQPGa4$)XsEErK$veqy(i=+<aZxFz20jo&vVKu<JqNeJoZBH(Kx!vJTrA{8r`js0?baRpRY-6}g?ok;s?Ko?wp3GQUdbvg!*`N?2F3S`7h+Y^ybpf8S&J7+c^mqw`Ds}+OGy)jNd8$g0UHQsU2Yz`6#syf_^~8|ib-ej^^cyQ*PxMcMp%W+jlWli;LTb7kV}fDN7K{t?WBDsToy*f&dLkM5nHR4CH78`!jT|z@AkO5NN3|t=30yr`mz2o>{G*4%l{6mDUiim9-WNasTConRung7LqS69%H{d;s`26~LT&?xW{_;FuU!7gbQxD!7Vfc+7^CDgDkq?XzXdjdi>oO;ZPa%cUdit@XQ|fv7mym|odtDfHQQ!|hitFsTTT~dlBt3#i;UeAVR*J%;aTL^1_xjxGrkwLUVjN469{-f95_bCZpH^uLege8)3Vw6I>y!FGo6e13z~25b&ZX(D@5PvmH$NTbs5&8;m%ES<B$%7u1>x)I@r18NgL*aqcl(~>IIEiJ3jLb$*3FZ3(gBk!FkAkjkT!QxJ_VT_kry-UFkPQA(SuZQRIfxNA81mu8MtPv9^sm8Di1{*WrSeT~?myK^y}A5bY>wv`*KTCFl*+6;Kn$K~iXw%wfYP@T+G(&fdnJtyf;ue>+g%U=lstin$5OjDWI_8e1S!!>D~7@7M-(WR-UpCw^^sxRo3GRUm>OzSTw>qD?4A6D8(39T~LH;x&gNP!$%IY}21Jv^^7rq{k<o=4X|A4WQNoK~>)#aH&BF?3dW8%VZ^ajUfsT-dAYt5WGxd+to#4807Zy*4R+B`u<{Q^`g<XK!@i3?xX&5cHN>A<NiGmaiJz*?PI&)>+y9W5YG!hs~UP&{Q}N$(-6+v#dTTAhb7no1-(2{r*Isn%ZeS%$d22ksU5i&eO1R!xfpjZ*w0*dA6?WJ;kQAm_kh)0U1yFdn`h9>f2y^gARtu#nWu&Gt~>p>IUk4B{{&Fc1;0an-(NH;%quttQga00+7(?e;pv``D66bswfqW|HlF<^e!PZIX0U3m)nAxR#BgsHWvdCN9ns<FXVJpgYWE^cbxL#8xT!&5BW&;LQofoi9<kVmZhhi@|IsB<WMUbis%*qMaC@M6mWi4aQEL9pdChj>bMr>a9>n3T{I^ZsqkoPHn+zGziKU0<CY8NvdI~qlA1qulz3+q$<hyVNx-TUQE%bwF-`lH*!v=xlI=<+YRGj==fZw$Z`{eP<&jnI70+2?gZ$BaR^MzZg8o^%naU<J!fd;mhJZCS|a^u{aA2k-O-#e-4v58V><a)iukp*B(pw7!j^20F3E1|=1TZ8j>*hs}ohAF1nfYP3{X!$g90Q+^w1qf)j^I_d@wQ~9%i-EOQ{BM{NQLnrN1~@tF%p{6hkt&XsLvm3Z)6UCZHJ#5~S2-G?77Ir(TaF3|qCIqduegf+)|;b*7F}yF?8aKh3#`2qg&cS10en^wRiF@Od9GGlRrlFkMNAv_i)t<iw^o}82c&FmL1)~!7ME0j-r?C8nJ&{M*$B<?pr&+PZaTShF>3|Zxv4SdjSaFADpAs#rFJpUQRb)6JAGx%vboqZdV2}20Szr`MZ4gfbk>G4+~Z|y!D$PRf_{g_ic2-Pi{RT!pyh;5xcP|6(k7Ky+ykF64#DA7kJ0qri|UT>`Awt8k$mO0sb0J)aek($-=@Yw(&L@X>DUFWH1Tm}(x8ELG73D1xV)FpWmmjk_up(w$FN&_(fieNYaP7^*2XcXw+w~DuWuAdG_(-TvEU%JJYSgJlEg5n?VKq|xT+_GPO%ww{036VYoZA~T1TGwC!Y|K8|&o#wSh(tff<a;%?9=V(QlMF(QL|>-H~f~_4Y^ZWmKxNOhM?7+klOv(8><sEHbgAVkq<Hd6M13FEtzCZ7jy%!JU??vA1=#G@8_h`-`-F1q?96aw+gUYBp>g8Z~7ygAJ7RyXzDH@?aOTTYW@&CG_agdb(gvLsm<zmM;wmBjC1Yqq1-(dsYnIkf0*K+4x33q*q{vHQHdJ2*-Z8e5f23@@9M`WmbqQSA_e!CE*6qks&0Mo!n>69xHcQJ={a`>ROZ2LTCbU{!*|c^%4ZU3%)LcCRqGi@-`AhR{45bUm3}gwbf`)qS=GM7$)K!M%aY>`}mdJqv9Znd~1{TL)<a8dJ%9m`u@#O$vnYxRQyUSPC6jlfskW0?ZLc;VG?@kr}-OVM#zeGkr;t%Q#qUo&=C=aRJv>*LbdeYyEzyF#F@a(DUPFQYC;$(zGcV51v=2Q{AyF=4VFq|Q<OjY4pCI=@;c~%o`|)953<+W**{Suj4z&(4fvUvX6ml2_hNXDqR%IA1=@swJHB>bTP5mZAx1w_*gkNuHCFwrMtdsV@id-f=vz1#RXJad4SyYItV2vfVRv{M^w3g)iLV6501Hl|+K<lSL3G;D0&_wwi&A-~i%y->_6MiuW4(ydUOeD-53oW0C=VPM)-J5dY*2Fvu6vAGFQuh~^TQrdg5yXwLcKmRx+&|YE;CP<rUXsKMRSz~`{+6j)_!@5Z+DqY6k-Ii3`oE$>PNSRvg48#xEUv}O6@XbaOoSpmqlQHLns7Vd%s`iqL~feFlPsUK8UBKv9J>X5xshB!>2YkJ*g?{AQ^a{Kk;*`R_io}4iH3;LS@ychuwYFxpuMowFMt}67%?rOw!H`h?Xz~_Dj2_6b$Xg8>(lmv&?m}*4mzY(HPR<4lQeqj<piO<3_ZDl~yJ~(SD5Z7yzHs!7GfjS+W6zlN<hDpxZZq%I;AgIs+8)MUj_u4)Kg905po$JmMhZ9^=vtW@4HeT+k3Sji`Rv;bDbDKTQmRKqE)ve=Rbkwo$?dLE8Ufx;96ka@wDv^GP_ep8CYh)oV&I8WXPY7@0h|S|JZNPX|ck<w8qD46CVgcRLNm6Dyixc1RF9L;AWmBs`23p*Y%LZ(AH<--R2GWddq-CB|90eFlF_YEX6k^<DY!Oa5X|#qwP$B|L+jY8&)>O0u!|7qogwRX>Y-xF4hcNV7g8^;nR_MDT2J%;+wuk;I~%lS^*X!8p`Z6jG@oGG8Z@srruy>+pzjtL>c09qE^`C)W%q&EA>IG^tU}!bK=@83<8pX;te#g+(>D^g{4$HSZc5q&(N$ngfbl_$2F`CiOn#N-9<8_uNMXAcl^vPx+t*J`Rne6~-8^t$d7$6Q@~L+-T^EPt_`cLgUS@dtDX)T#%TtXGyz1R<~MHlw7Tdxb(f}pDad}eR<`9)1b61X}yyM;jpw|%BTvVRjYAop~*Ujjgmd$Zluuzh$n_tTT;CuYL*C-&bvHAZhV?O{?_Nx^(Ip{o5_0GDt=s6bNf7r7ju;qim!Ew#^pL`5|nXSnejio1FK|L-=2|on!(id5K^4P!pLeK^H52W{dHqd>AR_1$f(bYfYv%>?tkg?Q*9&ahSt9AUDno-X+{B|(z_dnsIsK%C}ZEqcC|4_w1xI%s+RkKvX0|+avn@E@Zg*4LTG+pXPB>y<oq{EnF@C#elS-^vaNE&0MZov2sgf%)`zo@Ch1AxO2c}cC220)c(3exnsz`9q@L!KS-4xlb|g4jqyGu0pm@D>!?^ir(9lAK-Cs}U_ZcuI!7$N(sfy<NBiH1ImaNHbYi=%ySnB5^i$jmb#^9%(VHH#rTNFcq@O`S4n|tOrIq*RMahK#xkPn2v7{>#?$?S0^8Kq>r1P>sfQFTA^+r|hoXkumq>_m)h&fTW9h3P_xVjk99eEcK+IOg(&8KxN<T3%PrGDoErqb>~^BA;u|23^d>d}DLvA~+=!=ohp_NWt*uC2F3YOhoPVLmE@rC*(%e?q3nFHqG`p#8?MYverJfNSw9N<Zp)uv)<w+p_2cv3v@{0f15vDqFYedUO8(|4ahr?N641|L3Tn(l~;sXD+GSc<=SJy-@t5c+&HrKp2=v@Wz?{{qKCJM#K&zk>+lekOr>-mJ(+^b?>^(KDG!cHuobb#zrHC6;hqn$ZwJ0MK+$eo8&pZRE%aO7&$lP&Ysz0{W1_tiNdPVL&fLAz?fn$QqVu3hAn14!^al`ScEHH8FkPCl{4xjBC>Dz)iy%>L<1YjWfMfMZ;@e4!c^*BN0UNdxC`1Pup3xOe#}sSC-_;jhL&Ymy{JL<}!wiBB3#peJEQAl{+QAUmdUn+IqxwhmC5necQ&3o7-bGbwWMTX{v%1Ghn-5F1F^OKZV8B_AZ3qMgbe=L$xB4wh<KRFkNtE%nGTXot1mzS3dA5e6DE+eN@tX@~iV#;nXa-~a;g)Zye};{F&1WwiUii5c)oWi}M4r9hKYxBU-9*FaCa-8PG^)7QQwVJX0pEq_SBRpxpXy)wRJ^jl)UwsPzd_DAq&CTH`|3J=9uMqPcgA%-8C3hyTd24CvW(~EH|^M73q4eR*JnrA-RR||2++;&+CrO)W+Mmhm~At7G*5Ah--pX#ZrR<=ElZB6kZGG0-9j;MKqPO%xA&7s8x*@(E~7Q(Pj~Z2I!dGtsmo5Hr?Cp{I!-_`XpbzQtSOWrhdlz%)(Rls_6@ZD;qw5OHjRN#jgQ4IQ~B_XIh$q@Gq2f=77~_h`v26|+2}>@RcYp;M>D+EXIXefyMGg7cDlnowO$791stiJ<Zd+Y{;>jw<R5{PVl<!>=C<%iqKBFIyXAMhmE&WBWJ@?BvF_}`AfICWI~W^-z56N({|ChCf0&FMnZ-(i<gYQEw-}&;6Bkt+@_!Uml^AEdNEyO(nEa(p7WcQ+qeT#g5!lw4V01=z<Xq$c{%tFEKcA7GN9g@JR1N4177nW`%Bbwi1P&!h)A)y30xcUPV=Jp|avo_Z5!O^U5zWbWQ2G7lq@7Djuq^#^7#lWdQ7)%)6BbWcFwAy+aN;Cssovi%pcHkb9pqY@W)0p`MAa}b(!RbDoiPG43n8P(oeq%EE+_28KSrV^6i>M_H!z$T^4D6K{;@MdwOcVGaQH0BVJY{GTc&IE6`o!9_1tf#!EH=DfHY(^V*FqLiyLq_!r$fbg`%MQGnjV|pI1NL)OLG16Lo2+Z0^nMst8Y!u0VVeg~15f3cJBG4_hDgmdn<BiLEwOT6P1mlQEeBpn>8R6l&A>HoeIXXG`EcF@@Au>6#Ci_tEBHS9W+!PZB+2<TtvMN`+Zdsh8;K=CO}gFR4wA^5vSy;7@dOVXj)Kc!$Ax??zoXOgm-DqoKbl0gW&Uj`k*^Hcuo$<+>1E{W$P>LdRfpSYIaTu#!12u@pW4E;F32M(|d3uEwxaqDXpXGF~02oSX?SwcQ7ckM0Oj6~fB#ldwHP+OC9!DaF!%qnfds)<!4q%|;i~%_ypM<oNkGaTo9T>4xrTpMoA$Crx<j4%C?EX0L_}UB{|)L$$-ABcmJe=_rpOL$Xb;T9%neM~475R;{5yKv%UVG#AnG*WbR|YM0_y`T)t1HzT2tK8dT<e*^seYfX?UOys~0nrUSse8-lVH1BwlgKu3y=&GIcZvfEU)Uq+Tg@z>i;?M`|Mla&yXYLQtIi`9}53G~eJjnP1$@a+ALdqdufgu7a3gLwACn^y;)a&u)Is4rB9i&iU#pU(Fc>S<-5@E78Tv!k_j?wNbCaeaj$f&ZCwlYuVW{yI)7X_tZ4!wHhgD^YhzBFBpz4=zT%-ZE{e(Kx+^6Cgl%CCtDLO*eKLJ|Zr++?hjn5FYg7oA~E5V%HJI>vF~B+K(AIrl?>*@(sGH*#Ttf!#&gW3VFWy6ZE*%teR$3`u8Uqyi}*53~|ynBq2}PKQ(Z7hx|6>9Un!R`00{p0|s;)y$I09jg;w59C2XkZ#v#4N!yq@Xzu}V1TCYPat9CnwMUWXi|y>hnjQ!HSSlfJ+&Tq*c6e-`Ge2agPsBTuC%5j-zIrk-ZvZ&+v-ufW@#tnW|@^Sc5P7V9WT&<QT=0G5;hXaNn8=3aPayw?piZv#nIVXg!7&y<gbftw0si8(H~7$S}qKkR3#*qg|;RxpfsId3xIGfqZd%{OOECucAuoRn*#W{_pMQ#tVqo~oiMQ&Tm3bT-GiIZ0>(3x<v4#A$jmqDHKWqcxQNOg?&}`Q*we#jW2!+JHPu4EP`vH<+0<fIG^vQ0*zQ#X;^dqNqTQATESc?Y`};n>%1Cp<MEuZ)0((l9j`^cf;hD(}QgS<0`gEr92hj(Mrsk;IJ@IJ--t^?Llry&G#Xa2FCzCaRwofB-+_DJh{-#@AFW#8-SB@&g<T^c=scs}C?M|z=oRBu|P5xHse)o-D4{ZTxU}O8H#_Djc3UCuu<2DmByKcE%d(a^ZL=%un>LRfrr*^-uw3_=gz~l~py$?~2d^{=Kx){1-Vt?d!IWIxEV&UvbWP42<U#t`UFmQK>8YI!~Zb~MztmSdHuWL)U((3BnP<__r+=d|dZ;bTnq#OJ*fnw&}hdUc=VU>3$4AD_sY|#{rEy<JL>eI&eRmOm5q8KU)u5b9lvMx6ojXR6-sjIYpmSr*$uEAvu_CB$`n#-?%s4A)8Rz7ACVv1p;iRq2|c}eqR5ZE)5zABi<qR8G4vQJi)#0xfMLh$k4y-HcKQ0v38#~`Q!@s?q~7@crE$Ph#Jq-*qeiJhspMj+(bR?Qbmai-$SMF)vL<N<}ZBH7SIZ?#f!^2CTq4?vsZ76C64;QWf7Lb;|_G)a8uom6FM1`<ynqb1TI;4|C}HGkbGH)xIrN`o$f+?RWipxvIm(Eu`W+JFUrQ^|C296!PW4kfuNncLR`HT0)k0;zo840-ATM^G*K@R|dJe+_lTD~S~<d@j&DbsJ^n{_`~d^(W$GKF=`ZX)&z~Zg!_PYa)$YEaXSPdBU|W(avghp3P$xO4+>(Z60eWI1Kue8)C%eJFOx_i{i0eo8}fVmH-hC{c3e@lIVYz#7MyGu6FYzuFNVnPX!FADHWF?<wqi2nZX&-I}TUd1>Y|vVZC30_(v^uknp*aOObn^EAFCdyGONh2;IX<SdTHN3NG!XzRMkQLToqbse0+E#SET*1wAq+m~!Xy;buouMl*G1Q_L$Vm7VWZn&L`byUj!5y%X<D5j$^=8H~@SWzeo8MU8snv-=~l^sMO`P4PtuuvmW}{M~90*%&ot8=Y=v6UH=h!j97WK-_Y)8-qeq0nlJpUT^YNB<7Xy%kaQ#T5*D_$;4S!rN&q-Vny{f(}=?bTO~Rm-g*HQ5_Kkq@Ry-BQH6I;UNcV@Q5{#0(*BCdD(M~CB0!Ueu8odRzwsBB2av&7*8Q3j02N()%oV`)QfrwVDDYBM3~BTAur@Svwbz@Ea+}eqev+t>!<C+3&yd15g-F~u@_29{5(UFJ|0A?1`7b%uOq$M!Dv{wwx8&3$m`epHPkt_=<0*V(*|^FjVzmR>pa_xJFB2C)(4Jyv-UyG<D4FyG5$5ZxGb!8-`Z4_K0FH!}MW>P5Ro6a4B-^qd=25Jq8%I-MtVv9hskjjTOi7Lw{aeVKa2nQ*^FK(tM-^iHg)dQ3_f3XcH03&Sx!@oCuV4Me5wMb5#;}8tohZyj9)*54bK`G2_y9f}dwQ+`3Y_}+y^d5CaZ7X4`t0X+S^jP~9`tNZ|GcPr-EWRMH8g`OF+Qx^90{zHj@ESW)JO-u_&N=PyLZ|3)o>vxZF;Z~`h9<BM&gP}F}o}Jm_sVvi23ipxwqTpX{CU~F|?}2i+*FEWQe&--`)B%#^0;<KUFg1t$oBhIvbwIsZ-hoSOhHmzdxqRN#SYSIO>Amw;JhO4($%RSSVF6gtd+uY4Wq9%d+b;k$Ri~mSE9sQ$UIWpn^7DCIr4w`etY4nsJdva=&GRArbW5ik2Rz+p9Wx_49pBxo!Mu0FWAG8$97<x*j_G(TZI;NJw`X3_HKBBiJ;Yn5>D$vA<(WqW@hbk7@K7r+>LakLEL|pQk%Kt2vNt6LOoGrT&I#DunWqQew~rqtKcDI>swS-W={=@Uzg08d%=Qu?Wr!wNN{(LG>0AClv`DDI-kwVx@4xaF>37Eb3cjRez8atoXQ`Ts6vw3P>wfbvPnhW0`CZ6pLtqnr#0<!D#JADMXYG9kT%hRvb8l8(NxxxGe!xwWE$;l(Z64nCbGVDL;Qc1^Bz{n{sm990p9Kv+C`F$NeRPiJKt_E!W)(PaNm9Fd_VK1mC(vb7VIwYREy+PP)vkz<Jzh3MaLOz4Z(cGr=v8Yw*i>OTS_|+@{>Kgd71J7UX_hffbY!%ir;o8^zZ|%~Ntj=E-hjB+mQ~C-rF?GNL-}<=1sjPiJ{}5^!etAg^c|l1k3^5Be#4Jowxv4H<6~Q|YAVXAa$mD&L=`n*+!KN0*d&W;y6wpbsY9U{<9dKy}Bq-f;)D<Vwp>anrAZ!fTc1#=KE$TCboJedD4S*Sk%dp*;w&v+>bIHc3lQ<HTq05K!r0fVZ(m8<JBZ<vka}#Rt+!)bvnbqV&q)<R1RlE+t~8@z9Nkv*K9dI!Is6R%{<YK?5vybBp+j+O>s_yel!Pt#IC0=j36K8wLBZEc^5sW8IPz-#s?X4(hHrp&0fUeq)=M>m@f1t@Gs>F-qR}K=7JexUbdpjuLpWd$SU5mUQQ+zd8Udj4m_xS5ZLcep@_|e8KmnQx(4yx=)KS>nOzevbO8{!DFN`Amy!Ns&)0yCr?mvq9n|!3FrVP?&pH)HteOC30o;ae}k=~B`;4awmcrF2Z;dd7VeEw)vG*!y)l|<V=C}N6T!i8G@?5O0)G&JYn&SC^)%gH>UiMSY^oo-7v$;)VY{zok0jdoMB@}MLWx6?$&b};pYqJ`g4KFEx#t$319}*x^s4DqPkOvHb|?_n0W*Z{HZDWZV)WYn-%%$d@-b#>SenNZBG~Z^ka*%7+1!!as?f%?pSx3|oJZqV1ZN-Ac)N8+?^vO~`0VdYK7nJ?Vb<5-^dtd|x<(m*UpGX(dt$pjC!qZsc-L!mhi_;NP}aLOjGN|L8ahpG4hKLB0&VZ~3fwr=Q2;h>aCX~v;~m6aZu#nQH)w#3WIC}v{#b0-cD1E3-tVZ&1TG;Y;UJV-K3WvR;f&gup!doc)e<fgP23s)LTdl;Qy>p|2Xe-6jVj+tGN50!^^Bcy_iRgP;?vH$_nmPndS*9;bYkL-N1YxfGwu&GO99haL)u*uw1`V_C)&*rebq_{iHmKx%DIxq+u-)1f8H|X^K4rgTRbC9|2y2^7Z208rF}YK7Y<mMSmYAyO`PgmVz=^{AxS*cc--<*F+kHsE(gE=FVE9~tjqu+wCFNkQhtf9SnU-n{Qk$S8^3MYTs@Nl>6+mwnDdIF`A4vy`?T7a!e1u6DZ^&ovn^tB59OIm9wt@{mOAOL4ufJH8$qlYws(E>gL!I!CVgFquyJW`SQIq?=Z$YOSu!X`IJrS(zYWE*qwWCYO%7r@?55%Eq|T|?SL0GeRq9Y~shziqqJVs<d*vN&<1kw<V`?!_rXqz;s$zI}{x~ZP`HcBEiYWb_z`_lM6G&h)Ba9+H|A`e&UPA~|N4BkLSR<9wZ_-Pbl##t|mj#4s6$mK#o^bSgely*JJSe$}$C66KN%fwCil73{{I4{6zi&)!Jo^KWCuzGV+}May9MN)+wDQyO;|l}To#iW1c3nS*U{9l!3Z|o+c(>l~8g_idQHI}PynWqK9z$qVe4qGPA(YD7=h8Q6bB1<->dPLKxO*8RBrZs09avP!HF}vJKoHuGc$rLBeHbD_Vs&D6S|%-FD3qVNwd#T4;b3c3Er6;lV(jm$a=Lr;jr<V%Q0k82{SrmRYECs+t0WPwu&{u*`Coaa9X2KBbAxu0_*-ugctmh9|IX4Z4O)XEcbEi$<>lY#18la-FS+3C&&Ik+R(O7qrP)5@Whcm#_~Q*P^%RZ!nK83o*}))$#5Nc1(kqe^+Qn@5mw)6q2EyGYk=qLF-Tqx-+Xza^R?nF|z5i%HMTFUyU4ieTwb#6};80ijXXPO2<8E0lG_qR^gLo*1EW${hTlP)3UCnPYtW~r^Y|Ow#t(Cd{h5G(ycRwpuIcG=Z87g1#l9OQ&;VKWK2`zL(>A_6+ZYCez_~6NzHU^icom4BC+{y=A!i&qEqN2N#DL+Prue&I1W)=dv80$c(L3a&&IO1F5vS6&#8AP5P6p9;rGC2_8==|2JXEBqsYf@M&Hka`=Mz8d6UtY)(W^U891q}xlZoHG=WWXQ42bi!1zCX-|d^*Hp9m^fr@NR`S^bU9DaVrAhj!4BK9j0!53_t=a<Z(*_(hg=_E7U`viB!Y$cn+s9C}#z4=O~4)9<GCY`Ls&lkgt8(W33PMX1S3^)NLoCNg%^Wh>S*`K%*EG47DNJj^()`l*lnP_{9hCKf`Y_PbuO`ZF935()Q!Un!TYD>56wHi7gWz5jsUF!laS(Tu@PLJ>4^Hyi~xF=KLiXKdON|rq`f7Jx#RGIbIYfNB8m;q-KLGB#vJ$O>H)k=uie`U3AQkQnG7?_|)&GIx@6Cg~x^0-gw%;*-u;CO7W669igK{B>Y8=2TqDl=eZG4T^!2QzK$a{+XL3R1Evm}BvA&jp^TV0Zy>(b=bDKd>7-oW%}2UD8!Kf0vNmY-J|^nhZ_8LlXxbrjA|GMnc<64Pl`IVBpf(wTht*20{%{xwOV7Q${;9<jbav2EtTPiuAJvc4MU*$Deq?wNnOQFO5%Z3obU~u+LRdZHZ&X{b@xA0h2=1H#TwQ0v;dNi|k^_hXO38oY7SKPy)t!<~w6`(i9~$w*RY<pGRlT!16sApc*+_N@I_1hcN8@_d5-a_Ykf{6k+)-rAXbI&p3{nO$F&o$3Hru4n0Td4`9D@>BgWcl?S2|YxaVB2I><|{g-uRliv!3aov>+}qpEsHkw*@m>$S|LHqA~swP3wcZykSOl@F!h7fvreRPZ7Ds$G1?JYNNiz7J2Mz1{(g_^V1*b=4x3rXrYy)gVc!;mJ;jW)%-mOCwZk4%I&AMkAuL_so&Pj!(BYO*Zdrl&_t}FRi<e=YMXBIuw#iMC(A3|0`931))awxSXqG&XggJy<@Hg<%<iu~JJJ19*!gwcP30o3;$7=H@cfFw1d}ZN=881%>kW_g1HE~h`y)4=$j5v}sb4s}_6ng}6^nX}=`By(U%9B3RwjALoG#J|>Ca@01}Fe*txtt<uCCON+QMpl%KC&I9aBYX;w>c%(XW-G3aI<Dksz{y{j;s5WR7sHt|M*btqoqbZN7B0DQZB=pA^?kG6lgmNT5u44!JN1@_KZXQa{r#zF&VfetoV%V*va~Zc#X1;7Pxf1MV^7)7l8Z7k4IfRj8NUi>}scWLvq&{a6CpN_Ih@K8EoN1pr<#^Nt^hYk}fAcIvIHL4!dKY0$f`LF^fc8%h@vMy~zgy#Wvj$njR6exj=95#CNkVzIigy#UdQ;-<Q<0I8c54%;x}5JjVGoa_1H{$+p9yAL<!Rw>WvP-Mr0-LuR~DO{9DcSR0)Egq3C6E3HOAx31hq+W87Xr`O~_40kF(JR?RR-JD+0yQIxn1YHQC@t`X>jvj60L%0u6i9YU44b@`%MWRN4Epk7ZW^Aoi_?@eNemIGnvTr=VM~sUWwrDUI@Fsybv0K;tJ)&DsnUSp9NBT$(y6^i4J=NZ*l=qWX6bT3DiX?5E%(PHMwZHme-dMK=WsJNm=sP&tpCJ3`>zOik!~~C<xDDVK*4LVrGgp=%ms^d{E~|_!&C0VFbJ)&Pgj?_+0R=3<7MP*7R122qdJpgabXgoyk%ysU&CVVrFxSPwHpzu{%bab1e1S+^;&)|aE2?S>*xguJ)POY=MS3?%a^U3cA16;6bKko%dcPc2O_K5(vPiS$p_|STf<D4`ibV>piipEYMKb%is9a+tw3M<;b$X^ql4te6blMn>2j&}vo=aC^K)5t0XM}Dgm+l}g^OPs<;QfbX175JHCE(<K<6{Vy<RFlZ(6A{0-{tRcMT&!xzp`x?%C<qD5+&dXS|+pBd=ZnZbj-!Np{Et2TX@J7GQ(8`h*m-5V_AWC5B-yl@+?e%nQ-_uS>dQ5A~Vac=%)4mvOi%79sT9wr#=Mf5!wF1Y<ogVJrQpzZSb$*f}SVj#pxOmeyD&Rv*`Fv{t=9)u;JUzr&QjAG=3k&P}BmI`(`(w4QEGuD$MR8K&gfXECxuhxCf!h4Q|O(U`!=r@R!+_`^frW-{<D(49;H_H*$!>%ia54&tN4aol1BX|(3^E>|}_!{LlyaBA<w?!)kedCTUmfG6%d$&RB4{5<b#(~%cEKlKA78>6O?@+)G$z;a0U={2mD9Z&ejSnI>|0hj{$wd?WoWZ_5>DM!h$z$iIclF0Vi7a#*jKf&$em5#;M*k_T^4KsPsjTE24R&2||m9l&cNEtx`n;m?~diOz`F4B_FhT+_Nr1m<ZN}@ZHJ+?G)bEU8lmwBF_C5?w^Jm!ns_iU3VgJyI%tuZkcF^uDNbWQu%`LwJ#gNsK!*<(lk3xzeM72Y~4<Du)ML6`?u7g0((@bHx;3G|?k8Kapo5J8d@-pdeS*r93Im=h0{#U3rL_gU91t<-)8#Z(L%V7|;N&AU{A`;TYecRC!unISO|y7_*!!suop8U$EnGYX!TJ0nn$;fHuStXd|5OD8ri+zIMLld2iTFWNJ<bqqWS5ULjXsc(Qo+8{@*lXYRqwUoNg%NlFslWT!Yz9^)r;a>Ty=o-+XA!SbIe^6Nuh69S~G4|NIdiMneZJrEQ6p^ZRmOV%w8F~xIioCiF0UR_M6w$#l-kE#&CpxbB{<n>d`0(52ex(lV2?dcja4Kd8g@1hF06aj4xy{dObWgs3gdkx9>4&bLiUV4$QTT;;>{>BuCQO<V$l(8Fy5qw*-R6RfcK(LRVP$=A=!q{dXw(0|k%c?b9v=tHiuE>9E-@}|V}l%MHF?C^9S~d)Ul<zoIbstUzsB1mo4V}@b929(--a%0zd#3xOgkAIso%e4CoGo>GUd9tKTW-kVkcn5`8}03k(X-jEr9S(jQQPIZ^A;<!L-<dz3+JDkb^qvWG~xw)R!pda|ebIUQ?RvoOZ65DU3NSsf@tb0{C`*3B8M+6{-RbeV0!b8gTX=N&y9kHTYV~e3URH-y5Gs<rUBAawI(3Th@Zh=ul9vUrz?MtYm2%zu@~XR{ah->)Vq$GpLITrCBvd@js4sF7R>ilgCS-GJGMV;d#RH<sM&oudJ7iSFbFd3$%Vy-V1T{_=^-suj+;~Fq`k!fhIE{bpA()8;avt$UVez6&}pg#Vn_z?E$=SE~8wwkcU$-dD;FajpnnrSLw=-{#hnC+2~x}%hz@w2-;RiX3O=kwlR|Kxt|YDcKu3*c)GSIoDl3=ZK+EX_!7=r&0}u!1`+S|r*wI4TIl=7wh?}Tbytd^agc4`p<?P%m+W(y;X2Jm_Dr&rWdy#Mn2}U48G-4sMF{vkJJz$`_%e%W%dK!#oY2czBB2xGMlFshbz8%)MF!Q>7IL&sT#l+mXCe=iD>Mm`1Pp>8tTJtmkw2DsVA#@IJP^&y{Vl9BGFw>9lD=Us)Y&-Urj|eDfAgzdSNaqJnrg_Y4b!{YqIzdVe#upq_8#KjyR=P)g}Gx6+&Psnr<Be}QBLt^dutSbuq~uWso<ju_Wc*`jQ96KPJNYHmzIbF!lV+kKde=Is=KlPJKCq$Q{}#oyA8$1B}&#2!9AmP^dnN-p6fKp<3J|e7i;)icuaz6<6nb*n_g-lC%U0Jbo9FJxT18N7ug<k5?H>&6L<vKMG4^&f5F{M(u&0I`KPT3@%5+vv7-@P6m)t|P&jad&nzlAqa8jl`ui=b36zVeSwAmdK56T#XVA{fK`lVA!k`T_9<+y9rYX}=yW1D%k8M&{&vfx2+S~dj=%5)Zf+Z%akTCC>Z@}}S?ZoWx?QaZpELjynvBQ!kq;{i-R-;@Hd&N~|@+3iB4u?kE`OF2YFt#N00{BvxrX8;uV+f31^Wz%3*Og1`rsNxxkoZik-o9^&Y6l1)7<+Dm-_*z23%5{~q{u(>9fK?mku*&F8;K{&mDJKPQW=6HEGA0Wu-)y^&+~eArCXt>0Sc+1g)9IOkt^)X(iwpLbQf)`9SzgiKOGuV`(qME(`!nof$SMSQRPt70S60lt8gX!8M!o>doPwdA}sos#(X9w5WW8;=$2B)3~e%3RC5Wf*jO}UV2*0)4;Uh`9#P7|%e0PW>VFEtW?trYD~U+>yK+D{c|!y|B`w}n_J9U%%(GRsrkRhgpdZ-~2pj~&%40;)b1XU#86&vMwDN?1H43fVL)|`hrCf?TTnPpS>(DBm_aG}9@=kh}Z2lwj*0A^SKO1M;=_Nb_4`LdgZGlDz2=)ehjlS7kW+dLiL-FN8oR@s5Qa?T@&Z2xQgPk<jX5l3);j`3Jj5w~Y(tW*Fy@lXY6X=|;qA8RBF}ZS;@v(|FjZs*?(uuBE66&jhN&bI2*KZ$c>fIh0R;G$I;+n(CGwS&6_mA{=f`Jf~kuvAVRMcz5?53=mT@cUZ!po!GyfqVhF=3thF!tm_-NDq`Zfey-NoKrg!(R@coQ`UMXxJ&Ca_ap^1$fF5!tg;2F1C2lJi%BJ`CSa9EYhDKl(|6}*t3_&tHl8g#^@WQ^(LA@hqP@Bc77j;`CUnqYpPeHtCR)nv}HlYO7lukp*`enJqOb9q|H2V>(3O`+FX@Sj8b;6AVVk3{1~F&vA@$b`db_Qdc3%7C$|-$0zg~G@D#}z7umVv|2O>VyrZc^D{s#6mM`?=vr7{g%4}z!f#)K0#jN?BLoO{T-tj>qX&rhO5n{EkZc-ACKZxR!x%-7r;mP6q4yw7?w#;>Zicf76mB|ioFX#+8-FJ~gTmd5xpBqW4=6EPnb@k6Qnr%``+{1sr;06psBB{lluh-CyuRfW07<g?wNZ|-8CaBhx#99jxD?)8+4LTiP|EhD}=z|J3suiVy+?@;grV4KH#@@uD_jWFRQrx(rh3celGcb1F!@%4WW~KDX3>va1NW-WX{t?kTS3w^+kqz2le%NCQ+{UVyk6{fCe6e5%@a$ZxI|nrtNnJ+QldDb}0|x7eK;AL}2#ylBn)VilN?z$kemXr@q+vFCJLFZG2TN<N<jL2TMc+(T4y(n1xv<lw;29fSB4#BQ3p?O(06Hw2@4JZH*#an`1w6JxdL=BI+lGz7Bs$P%*bK?pMbpD)*BD%-1wv#%3C~GoQ!oP$_@=^5>`+Ay2>(T*Jw-=dakwM5{|%LI(u!T>)8F8M=w!mo0CLJU?(FS@0*B<U4Alef`evelbh!*yZlDnfmg#8$);DF9ehXK=;<EAHoySBPbIaHg1CCk>I;Md<1nyu$ewNbUf_<3tG1`d4kG<4UOXIoh!;D=9kcRh|f}bC;rGMUPhqzuKveo*<6`nnhSSY*zZzs+a;(j&Bzij<^AL5H>{*YISXPcN4t?u9@8=RA@$W4OEPB?Rb<IuKOBqMn|j7s3)6XR|nH+JSXi05sDR{`ZQbSlb0E7aQSLq^wBDI;qd>`&(gm%AOTq0Bk=TJ2PD4I%I*#InQ{b(4PPCU84LznhuxJzAk>qU$}}>Y`nO3$kp@(7)U$zVrt$Hto0ojT9^nhC|s(2d@A>mh#TWG2cd!alVQPOM>BB3UiSCmUIJ*jYst<n?~UdJMKFD8bn~qf{R~r%z7J?n-$gvuv0Y$P7;)G$X#ZL&Gha?m2=-hhWxv77i4aqtK(68KaufNUY`3_CK5^50-;X+U?R#y%o1Pq_w46BB|6AFc|rx9*j-X80l*VWAPg+hozGb$LVLf1v92@@D73qYqDJo6s;U&c|87t2S>O!jyTI(zX$jZYkEOrFHvB6ZLkLMy)+chul20|HdGtEK&Wfv)FO`5c00C5)b=sNqrIW6*9K^N&aNxqI_q2~z6ioyWuu)+u_U9kcg(%U!+;z31QTZ7s9}~cboX!8Uy@Oc*E0Cy`2ZtR}o6@j9R8h2HUWb}G8ewl>MK!o14}FncwtF~A!oGf*d%q|~Ac0Da7|#8Q;E^oHW?m}qeHNHajn+bW%RcD;`(r4h59UOl-azoE$JkRx@-&xq-CrZEZPd$d!>YMqy?`dt%?QodIm$ofTXvBwvZd|~T@|GC%$Fp3ikI}dQ<riC?{?<`yVWA!bqBeS@vF?*_<UQIE>H#>ge&LobVKmDKtXjZD#)?W6lME*fVE%mly_uIaI~%Sw_$wL7JOKRfIktR|F`qLkr&=0OR=UlfcvYSR@H~}+Z1E}(hXf*;MZr$)HBc?IKA`KC`};!!C1^Wjo{A(U%2D<<qIQj8*_^7#VO1pV7GII!G3}2NBorJ+E69uu=N$;vXVp8=!u%qpPcQ*i&RumAXiCb)g5)0P6!J=ozH4dU!Re`6QHW*sE)qMTN+o1fK^zuIQ~X3J&(=Dv`R?Pzr8Ft;V6&Et20*1OPU*I+EGq?5Ub$#gPGYRes^;{D`@*j_yp9zYz64WKGSIAk^EuiL!LR-aY!D`7AJne^CYMh?eJe@k<lW5|2NRfyI@cvHMFQ;^PCR+G5aUS7bDhjafX)vuH9lwi!e|ql_HAhNGWnjVjui-*}ed<8Gb$Oh!$&oLBPHw=^wNkncgt4M$!en+BpnP3)~TGZ7Sh>J(sn<?9Cf?T@o;!eFAF2qaXz|XQ#oQR@8q~?d!m5;pXLDvBs`-bec_?%W`y7#^#>O(H)^RMP}HfUQ+4VLfj}4{&Uu=0_0Nhuu3=dnbjTxq1wwrqh}`JUdoq5;C6GEFtv_hN3wzCNJU$MD|jFa8C?z0kI~07P=8_{8&Lk~V^H5oAukDZ8wmGa#~dkBa{m72b3Bit)Hl@wc&KeXZ8a<+|Itt$t9W6<oAYLoctRNs+SJ+d+&kb`Ysz7LO+bk@)X1E45MyE*fps;8r@IEzD9K+OU(Z#27s=Rp=$u(WBEnXNO9xy6C#{)8G}sraAQb6kfbsQE0F{H50#4|3$-2Ukx&^O{{J5^oiWZ$cbj>@}$8T(B$Hb#I=&$zoqwa<oUWu=1iid4<d(3k}A{7iq5?{@5IED7N=Dp(!`p&kAJsdybwpT|JcVB3CHT6}gCj-e38*{m55HBhDCKn40(3ae&<cIxG+$V&O;qa1cGbr(?D?yJZ#>`1Bl&SBWst^J@K5i0*b@}|rrqYe9hR3td+ho2EN_6{1y&h);(m$(pIyV~nNccXV^)m@5k$3XT`ko0Wti(Wwmr}zJc1PTuYfD`{-Q$)$PT+bx3+`#Lw3=Pp9H$lUZQ2rhFTCb5^>ScvQ)5dw+gc<Jy8R<O%Ol^9Y0kE&srTSFC)${M*Wu&iIXCvf46v^zGm!D(B<&As%PP+>Nve?{+-;bt3&x=GV)j$EOOP{$y%d3Rs;>tBbdUW%ozN6Iyj-`XIZNU;doK-8y##h<AZYnpjDJR`(-g0ZM&qxib$uP@Tie&Pb2&&Ar0oB9=K<84Gh#6@I|~nsyh9X4D+T}~Ia7@cEjAVatff&Oe}I_F=msp=L2;{~X|#6<=b;oX$t`k`m>73I%gU?&L|}L%o5MOigbP5#S*$wk7BHJ+Y2?IsE)~eyH2c1nf+w*VF*LmBuzhHnAt5aw5$8S^Cs*PK0jJdH0-1Jin{%vbBvX@^hQc}54BEctuE)0zROOkxo+oySk`&T|M9Qt^V_5(k4`?iPuT24%oPSTQJ!cBX^7z%2SZpXPdN89IHV6C6t7njA2e7$U2qzw(ny|+19T!G5c<i7=yocv7rd=(Rdp$CM_&8SFYNJW}#rJ~hC;);){SW?zVyysXM-{=#an+$eTjq+DLnWhBB!31mIaCTF7jLI_Gx2j<J!l)-v8*mi>p$~lIKvjG&PFX1wm2fsPo7M<d1ZIMctWUUd<1iBI_m96+ZM4`vDCts$EgPaSRhl{B!gx20AMDa1-ai{LM}aN?oPni%)1bj0+5IY-^m4qGV>TFK+(s~jZGW|(QFrBCToCC&9*zXP{Z2z8QBbvmJMJUxsfxthJPTErn4umbu&?gm=QHH8!aeOZk8FPbOc@4CU;+Ll8X<-y93qH=@g+KGxJPEArZr8@oAc0+$EyRN<RGAG!W*$Ij$iS3iDOaTg~;F0m&xk?D$|MlF&iM^Q=XWm8Z(F^NgKml8!@r1jHyH#U$yC%XgENiCHM^$PDzT7Uhx=+?6%Y0P(|?ne^oS-o=jP>#=kxHit6$fX`=VH~7o)$Pd)v_O`9l*oF3aB@uo_q%y^cFPsH)MTwR=4(M=>o|L6ch!UMAK>~6)oh!0yg^%r*3X~dwUNQ5>l|`-z;$nF}S0SEv_dn(Nm%Zk(4UCX03A-*_Dy6&v?7Vv1B%B`h6&NR{?oC&Y)77MD4H2V%HGJ;SnaMl0VV_EwOv}b@a!3bvsaZB_F;_4s@Rlz;VX^C!VtRDQ#n*iruWC@$*QYOW%WxJzE1;Id=Qx6a;K)qqcKy%5{fAp?G=3K@y5c9Eb16?SAmcQ_Ujj8+e<uk`ixaSiP(kHWn=DLnc=Ny3@vVlIs9eA7tWE)7C;xWY@cC(X+(=R_+yh;4AJ2IhcJGqG9cT0#uCiAo8Uo=r0?suWEu9iB|D~ALg{_kT#ZfEEj9?aM9!)Z^q;Nm|*7WL<Gw*hi+t1i7w&D9fKOD7vtq$`?)V{5Gr)cCz@ozQ*T_9+M%(c_~W+yf&l}cn`@$Wnh236>EUu?js51kFpYs<!$Jus`TPynXFmF{qlx9b3o<DuD|KqH5&&|A&3&=x(V3kZeaF|fy=mia4lU}n8lwx@G4qARK43)SuvJl_<@_Y%Q{p!s<S%*NHW>c&_(GT72KE$4ObLBr08x+VILlwxe*sHE4CO(!}N%&BID7tcx3+!#7Ihoi7J_Vg=$2x@~oC+AbQLB($Q=yMW$zN^aQGf1qno0%@9A^{lRC;|TN{928!U4KQ7OL3|KG8$*jalSULcj)Q=zJOYC8**?cT?&?0*{pKUC|9mKsD?tZMN|f()eR7(+$QpNqpGE-Y?>}Olsk3?53bpRba8jQ>ji!MwL%^j-Xk*mnu%{|x*YUA+6ap}$_A_FQV&Vw&3KmzWyblXFVtgtFR|hSTfq_K57c88oZ3X$V;bH8wN2cpImfWP9PiKRSqN!<{GcC1qLur6{y3tcCdnoF6w=TEhZ3UHw)T7#)L>d->kr+<%+)wpdQSd*%Ig7G1EAm8=%xa(9sB$;azbki_YOj<vIjIxSmJ#AUg6#KK#hh`yAdlpRlz2epOQ!W&(ekH+x{aw9Bx#rG|=W4xJUNr<AN&yf^&7t`0d6Lys<RN;w1p5yU$x}NxVGEiHlcm2oe1DGKH#{Mx)7)J9sbDj2dNT^AeUt*w_kTi>SArEDN68HayeYp7SSQPCh8)t!WuTbX<&xps=w$OqiNr)O3g4_SIMvP+Xw&F7yK_s1s+Gdp7DImpdI}S!8(8DhgC_-^LdFz7k&1Xl_F)VNZz-=hHq>j($MZC}K{^R`~TJ%B*TB2;icCqy?1RaM%PbmQMoIs24d*zvPG7qPG(4!>3|Ps4Lr{{Cr1`^OD)_e<<nY&b_5<KhlVl-b>s~3~r>xf%zZ56ca^9zxF7MPH~kI>xlq0skk1hG<DiIq9_uV#zUA3F+oSkO4hRgL&UBNjI-~dvc}Ec_0bNLA9wdf&lQa3m;pQ0PVUX>hs&Rx<v7fSpnlm7Taq@cY~+N*M%_4~e~D6irhd9jQ|jm2LOD`^NF>5NqQimq*SVJ!KDK^~?34Z$BUq3x@JudT8q#*6pxEQ2)5iY!Ex{QD%;yU4^3Qe(ZCMhA&kpk86jykk(v`+mSx^U#{q+g-q+XH*#Rt{bWD26|1*1$FP3~J<YFyZgdWW_pFVLVC^bZM`j#G}LTZ*sh=huc=V)Uk^=g1t1vwPx=f9?g{UAMxfI9J%rz2BIlH?|4<=E-vN&rT5~)BVJ@N;@NmqX88`{pJa}GJL(!ro46`5RoLJB-jC14ER(#FHaxz{q!yz_d0*m>6!KL#lg1*lzkHv59q4+S3#QAUQtX+o7>}(mjqQAx_jV&$5^8$b{!oy_W^_(zz(O`TPJro-zMI>YNkK-d|Y5m^y~>woT*Jhtq>_cw`J?4w8Qd92s1=8YqC$A#%ky6e!=eqO@o~O0zcj1+T~5ozCa7H$e3Gb4ag%76Z1jgImhjx5(@%kiGz2%x0Pt;=Q{CMr!*C54<N#6TAb{7l`%XzVqX@z3aNY?P7h0uZ$$&plx}*N!<ah(Rfywnj6&+gEwXAzWy6db%6Z}Jzk+?}RlT`IrFTv`zIi?FEwh5{+(;QS(O?j<F`#t`Iw5VRv~O!yAU4lE>13PC&<R_UM$;ru^Hg?HQaV#73=7^UV(*T-&%!m?FAQA1k-d6p$YylMs<=ehFMtX-l1nH$@fbNo*AR*ow3*!P+%-L5UsW6g8U;FQ0t^#OJ=vFh50=?icIe?TSH=|txve1|%y`jZPz%4(gvQ$wDrAx$^+eN=#2l&HS6XB_ONY!h+%ZCo*y<m(_;A?9gE2>oqs8v_BL<1)XebTL)ui@c|83!kZOyTS&;kudFAhHcwcyWDkl}0l>k~epz+|c*^W80XKz9n@?1d_VATV+S<L4DahdU>we2o3w%iDpz5UXnr`XI(9)iG!R(}*gz&90)}gdL9v!HOTTl+Nrn+D3c&U@mf4&IM5i9?*|c|4UnUU}5a;`oUCZP=Y=Mp#Dzq9e~!345(#{wk$W4{FGE2eTq+7iQ+wb4&)~a_+d70!#p9L8Cmp5%>>%NLK|Ly?Mg0sGRDey`e$n50KIAD28KeJ3V!Y8ycbemSfaQA`Cx({&sYf3<ZD9}2mAW#6bk#*n23rkl(0rSLRH0mgCtGdD@t8et)L=+%rB`-oBJj!;jLRKyM%MefKz>}IG(@`EF<f$1!qI-UzK((Y7M^;&`ILkOCwlW*xXu@y1;*qAHRmtZe1SlvQ}O6A4^B8jFB2|nnrSd={6nACedD}*tZ%v^WZbs^}-|tZkr9(FvIIbg(PlkwPT^y2Z5-)z=xmK-n<=Hb-r&v%j(v{p(Z5&Lp%hmKyGyCliQnI^r#*SY-)JQ09rw6&)*ITX}0))4$oqk|Ka}c!MNF}fO$dV4$1!I3h_~Yl1dBR2w6I+&h7@kIv@GM!ClJGd_T!iy}R`aeXb8vm^iTj*6q;ktIpwrDqHMgV0)!U4C#t|Ptvt2xuhb89+o|YW|~jkEP1M(&8X#7nMv17<~Ak`KOPiq;C7DGvI`3z47>}uUV@Nbv1Q(NDi|Y&bVW19fHO+C8_a)<xRQvB=iVpDi5eHkc%~A~3QzRA^zHq=b+P1f_cICxOO2`jj0pdb%-??6c@ZAdW9BtDSRtVf<b*_oMzo3r-q=0q(G<d&sOXl{Y}{9NQ*3?3C`Llwie>C4_i=Fmx#c3MM<zt51*-p3hM2063eDu?;N)S5wWTI`ZY4M&tVmn3k<DGZJO6k!W_rf0vmsjPdPfH`&o@x4v1x|FRO}f5Qo?_PCMxddBuUaMX3Y25=lPt9pa%eT;whcH{1}Q?r%G*?e^Xk=2`GpL4z;xrf%c@=%m7%G)vj}^axqL{yQ&Q*lO__!zZuoa+bQb`qqqSj+;%Dry7Cm{68TS(!33dTPfg_)hGDz!J93u`D@ckMo}Fvt%uDLVcHa~>>*;`y9Q)#V>b*B$Q>t$jUKU~qIGR4Fa{SmfgpIBa<D|^~2~h)GfN<S6cykz6<K-w#X_jC*U5dq_dZW3^u}FDs<`SQH<SFWEGQ|D4q~o9;ESU?u-q4&;OUL7%ui??-n*g2`IYg26KQ=ysi97v^7HpdmD6>H|wctvT#OadPn#9g3034PS4E&{AEour5-AIHJ-bI<4w5F20f*+GDrp;8&OwF6}=roU&p_$AGm}E{OXn7g0FL@p$Olbp)7-B)B(4@|u9*ijz6GZmFB4-%`Y&5|?Pk4r<KP!5C5>NaDdwsmT@E}W!SCxq4t-&YlKQpmYi_vw^{=E9UXRL)EDbNR>1pUmhGtZbNYHK29GiJ1f=Fbc{RGD~CRl)f6<(f`*oq|7gsVOj8<etCit{)^2{2h$sq4?6lw7D!mGtN-%icZ_d<$iFkV-a1=G1{1Q<fzBq*DHn`4Z@m&<%}4MOnBU#8M$iX&puA|pre^00)~+fwZx?vqSo_)jtDFL*cmc|mt>S@a<~~F?$UP-pJ|ar5=oS|YE%3&mppp*2I`<VNoaIQOZ>ZdtbtI3F01=EIu3R`p0he};r$8^`u)-AGP2iLE~6_?E2E$5QV7z@)2!)KwJOVJ<*593-f9Dw>z9fjnv@RaJ$ksQubepJ<Ic3vfE7GdLf)uGLwD*P*BoQJyrTub<PD`g0Yo$nV;J$E17KCQp0)p7N-rp$8^(jnV#(>dsjZC!=h+MF&lIrB2<L&SNEuO0fublTZyz04jk+5FnB@5=;3>K~L$I_>RM6P}H1FGO1w)3k5l(f_L)SkCvNkos<qwE3n*=PrROrq+oM?u*;>!F}6P)T8k1BVZIG>|b8b=c9sc#k1`;S#Kl>uVkRVu^a(2md!3=Z!PO%xeuA<*yEfP><v*h+WI>6_fsme_^ed_58b>5j;i1(oVF;N&!<;Bz$*fM76!Gs+!9yD7lWH4=nQjycqo^GRa(vqCIgf*74CJB`;eQ^pV<F;UH*wiG74De&^`j8j)e34}lKgy^KGoHna3u&*YW0~v4O`(X$)={c>d15s86mP{+^y<3FI1(#G(>e$%NTN@`xbG5i>vu2bsLrv`okqVqDBdTcb(ynM@dUY&nG-jnAo5FUJ(Sfh~)h5^yR~iY&6bA};N&bsnO^bJ*fF)yr9$z?|h5%CqHi{4!6->8FF~A%W=(m{UTdGb?Yq5l{O2Ql#0&d>3taU$v!g}Dd*pdL_ccbA&oAjNwowVy}_slEC;E9#r<dMa7?IqiOz>h!G=X1}0fIU)NgNBi~awMrHU>i=OO~TI1kEifBDieQF*ogj_v^|J$wdO3&K^x^Ef;;>gy<pli^2cWDFAd>5z{~MZK2Icg>;45PfjIde5f60(WEMC5!3}4&6n{IdP=soDv+zG&*NVVUe1y2B_9>0?;CENh;2eRBfY>p@#5t!*6cBrlf`ZbNgEQP+>5iL^rdh6BUi@K8itp!sT>MnSrq3Z=o;&sxdEV}KZ#iHUC8<-cQQB0`{$@sbiI9`>Vhaic7e?qtR`W1MRUGJA#H3U@X?VIEyFK}yFn3-{%Ll3eq3lU}yi5K|#AL(Cc1Oh`UD0RD1<AHfzTp&;#O)ld0SY#bi#6wOq>l<;q=E4G1LW8<63FANg;AW?mY4L=r|ju7Xb~Rm542cdC5j_`t&3TTW2f@l#y{LDqqUC10Tr}ZH_nI!cRkq@K!RgVbdcs{_Gf;TZ@hg$n!Y{oT6CEg3%1wfi<%m`Q#<uTy*S@O@)0Ap<K-7^QZ`5ojHz8bk7wTCI%xo;!Mx4K>OmO$qQ-m>+m{^4d`^<mu>wYm;N5}OP_ws8Svi~e9h3z=ufY&*=nVDZw=3s{YL{8v?i%zrE@ShRyBCuASNet)V6R^sd8Hw(HBxpksK?+G2__W}HqB&H5mwOfenYBoIl&~#4D$P?cW$fw=ns>sFsLI9O8JLJctOeorhT5Cc+K=6wOAOT{I}@%QbF;I(DdEj>I)~fJN>pQN|Ol67yh-OL9jG_{hvGte<RIyI3UsO%NI;%A_bihFRgdMxA6;_3mT3f(celq6=~1J0X_u)QdS>Qew0xrP^-fSf*2v_wvLqsn7s2!4|?IQHSs2;IzDmspH)~1lBWo)<vZ|Bo7pJ!2)Tl=GSP2|32Z6*GqjbF0*I>A0m@Hc?)D^$By(sAJZf`!dA%EClV>q^yEhhkMJCH5Tp44~)MgXG>bxWQ$P@O%)sG=rE-B=*&PQ4Dwt4b5w4Pd&DlKL0YbS%gYih)TkNpd$l@njQAr}&%n8R9Xw^$7fE#$dvEko1RsfbB2FuF_U9_GB17jla!gq%51S|`=z7T3(IIkGHt&BOkeSjyfBFmTwaNO(I*%qAMdR~s>10;$7v{+V1Y#0!NbvDmpWShH1W^Y^)cP>q8{Eoay4_#I6uQ8!kb?u1o%r8Tl32-@0LuPLL#T072_Y&uZDlz+~@HUR5P4-Ir`2Bk=^6wle*(W@2#;Fb-;iJU+20#z$>ATg|j>Vq+e77bB9r@|B(uk!Rr7)u?|5ju$XG<8_XuO3W%N_-}TR6M}hdwz8spoI*Ih!xzUH|PNEg1+|{DG;(A(#81><_#|<%-e6iRb7pbJ?cT5>kUIwrxP!<5<9qg<H3;(zBCDB>ip}QdUP)aZ+P*=Fgjs8-3Z&=z0@inUD@qc<!N`bw(W>iqwLRe&y6w}9`Xrev9XBq1Y}lBmMBq$b|2`2Ucw>PW8O-NsgQCee?WChoib+w;@eF3kiqn<-_G6!xC=gt<)JCYgKhsXAKFo6zaq$fnE1U+wHRexk%f7<G*wcufGj1?2xK{@e&v-JLokE-F{ro@+IRNn#7!aji}A7OqN5PLU5nx|?X?~WKr(d0OS=!w#{Te_Eov`xb-x?y_R;@1A@Q$&jvH1nmA)t=ulQz@9gQPA$no>W@NCy#jqNd&b#1-Celd6FX5e$&t4lb8$XCGg{?+?QGjqS(;Lm7H6P_ePyB+g+WFLvmjkI*EiMc|T_dj+Fk}$aU9I8E7*J7E9rw`cb)=PK~-rf$zRKQ3?5K~1ALITo@Rpeoz`Mw<O(>e?}^s%v?6ZXA{x^<2(FW$<Ml}JCixYegL1qeYoY90`ddgfYXcYe_hKbvC<!bZNr+p~4}h~43#hQk#QH>|wP##&sZL{7#Dl2>qz000S#!sAI@Qm5a*8a&Oc60UOtJeNO$MayF@l$eyr59d^vhwUUcIjv;iedY}kbM>0w>pa@{uw5G3u-ME%{m0(I%zD0{0Y1DjvH6{i@xjVI{X0GA>n8AXka{E&_TY1lksjh6!A}!(Dolc)$t+nm+VhZrvc%J2?VBf5*L(Lcp7zIapa15*QrgqqeYrWkRGk$bnt=JF!O1qri46qVoGqWLKL&H-&MYq$d~IX41!$NUR))Z%eb1De)01#@#q1j(ERP#U%Bke1H%Z&HIdBY#t)q-tonK1H6UQe3lNAvkrgFQwf`6H|L<AOU4XY2}V8(LhkHD%S{u>o`kz?&vF3dP4E!BuQS1PsVF;r9fJ=v(lbCak->6n{Q;&EDM0ZO|Hg9ygv3Hsk;Ru@zc0q_;Wo<P1|*Yx?zfpka{!AP>f26+8s?59;MyO!~B$qw|;zHq>0n!?gkut5==5HYP@%xXn%UHbv-HGV1TM?o0=M)+{kg4q;#-tA8P&Xt5O3&AJlxvBl3D1RtH^kR8-Z{Z>^Jz6>rwHvI7ia-*&qyF>*?saRZO~4Hpf6#)ut<b)(v`NBe7&L7~nu1c7aO5%~n|zAGjz@|u=5qIMmT;G%#+kKSLv58V7)RXonXYcFE_SGZj0eFdqQiw=Zs%>1aixK!({>=|hOCM_nbSg>Vs9C(%tz)I%0AQHzDt)cl*{03c+OV*w0-}rnsBO*DNj0dV?GPmeJ*0o4Utku)ifQ#0QdTmHjCrB)=Q{L(qqn2ws?Q6B54rPI#vi<FL(>U7mUk)Yy<YdgHc{aU$xp{dRG*dJ@zPGzrn{SVqEe#<|NsR<jXQubWJ@pCq8#~_VQ)T{d)}kBDSi5p-RNbbvXcDF1m#ZAwN*{^dL7JL)Dy6_X!FL9Rea|7xPq33F}4P>UwQ^anHSU%$@3dhBUMrc1lYVy|VRiBz14r$AuI{-@YPYy<o44(VX<aH69>M7g&`X;S54N3cp3<inZ)^WPPQEC(7OEz8V&g^o*X>kA6lCtI<8Pw*DUHMG$H*I@LYUjcQSMVkmiw?|3ivcDUgqr#voon2+zFIg?_sPk^w7y)k9Uf}au7PDI%)@dYHn`>CzpG_WB_%=v8-bX2n6f$zXZnhEoh%hJMAg#z#QTODTEaKAichh=TB0{q8FmA9__JKM)77NN{{0Z4I^B7B|IY;InjaMU%agKx1hM`_E>;14nBgNA%|WBbu59&u<K+ZG<(>wg9Xw#<Mo7Y2rKyM2%wKZp?3TXON46A+^l>{psip~7xfK&~#vNX&LmDP@u+g(s6l*-CwmtCfz&bh&2`t9NKR!hMsG9PCieymlnaAcLYx^1}|@BKJo1LuY4sYNS}qPm8TwE_@P{1xoWfnX2LkI4TP8pJk;U`Yoc$7`?RmAFF$hA}f0>F2)Skx~tj=f0Yc8&WHQK!Cfn={gcEAfj>9W&c%&#E<cf%-joC?!U}Gh-jW63?&Xm5#VR6qlsTDm%yHMIL9u)b0938H{jNV`1p8<`?Vzl&cNp2`?P2kwAE-CxR&Q~rPTIf8kX5r&>8Ei=1b3E7Q}1<YSyPJ1g3dopnR^2ta$w3m4FZK&+nBmj9Uq6`4+Ih4XVkMYB4xb8Ff?6A|IGr7Su`Q17{+bz@EyTp$HAEy`2Cma?a%AU76JZ`-fmbPJz-MZ9=&)lCz2n}Ze4}pX_pagy4mQc*Upg?c^=+0GIDTn+~#0AHMrhl632`cH}3hVy*0?Uwvx!}QS_0>1x!RTHaWlnB>)l&)F=cIhO%j_&kT-v)}b$X$I6=<_IKPe{`_QYBbxt(Y@dnnMoDPRx!g(GxjKbxOz}w*Z;i{xyAVu4t&w+51<c>Pv2V4YdN_Re?bbZH247E1wO#xyoGi^#17Mzu)i`3R(4nP9l05ErTR22hRIhVBpJxLE0It+N`UxxSV#@}qD^<;`(`I&o8*UBYtLjIDD&ui)`3B^dDBr0%dfqeYt|4W`3CsytZ)n2k7r+OeqbIC3(eN+-IAoHvZsitX5%_rCKmERMs=-Zq!NxBSkZpVB|0b^Ht0{@8Y&~%XRI8jY?tNIS-U;KdF=%_gB#z8LSg*S)r^)ZT#1o7gPNW(DS0i$yvr_WE7iUym^LBHGPZ$CqLG>(B9}z|7)!~4`YR;E!@3)DexJbcx?L4iiTQtjqVaEfug;EjkehEHrN<>VCoIAyn+NR^&wHhbUeUN`E7x(7|#qAPeVtc;>Hs!inP%$9JFVzc*H=0wtnrxLB@r^uvB~e*#7kDI1?(pmb>IFpLL@~Mj$fY&#AMBr<5JV%v$Aga-Ho~bW)p`s@W4nk(=O<vuWkGLxdQ1h0GU^kpn#Y}9wrh{ner$7h0)PN&6Z19o`Gc{e{2i{kFn%Xo4?oQs-zcqzJpSE1L{AL*c*|ysj@>JHO(1gS(2f}!t%K-RT9O_t$uz%3rU7#nKwM~C?XnBwaQ0S5VEmdFkx_PfrDdukw?rX)gK)`v5*E7y@xlWmq~Q$~l3v}*ZGP>j@fY!0PHMKvgwgfwS?v%0qJ)2o1jXh`^fs6`!DF<U|0&qyVV2a_f-gy*^Oc|m#e*ak%{k$XOfPG~gCbLj!91&y_W--F4~NBS&+~BGo?=5>g<}7sUbY)fdkD}W%*7?!C|b#-dK?v4Pm9@EJ*`iF5cHfS^Ec9pm^$!!z-%%?X$I(CD;p%&+dS6GdHUj~Y|v%tyVJjTek>YLa6eic#=HjWJOO5u|5?#f)}A23%VfRRD(-9hA!f5UQ#!HV=;Omx8IL0b^7xB?q;@@~WAt<)gXe}@k{fejFb_Q?$t&w`dw0$7*xf<L3X!g(v&CpCeaYC-&w}sc?eE`kkSTU>p3#a4G7Eo*;1?jG(y2T*4wC9=!wo5E@g|l*J8)4Omshu6TzT?QcIUyQ$6yJGamUZfjr9N)`COKUi<FQpV!||(ZxI!CHl@N*n47%Yo<4ST53&KDiK7ey(EPr6Jq|VE?N6q@o1WyC1cZnqbJ+kB@LM5mS5dm9vq*E<FAb<lugmJIIJvW29@2;=*d@a?Y&k|1r0w<r%Pp1=cPmw+vdjs9ut%c*dFtA*K85U(Stq}`wbIqDP&=cwKfHJazWt4#p;J&4UCQ}6R9!e}B>rmOA$drJbXya)QC=v&u~utvQMZ>Ts%+$s>j0(7z}W#uo8hLEB<--qnk~w2QmJN`?r<Qzp0i%B9|#Y42{>aYECh{Tx&w*rTwGHnn#}C)`aGNMG<eiiz(%3LG{NoHW9xzE&i|pc@#pkV&MM*?VS&(Vi6+I?t->|-3W3;z#WH}pB#{f8K1op%2lLv%yCbU&Ml&l5?S-#wunaFQ7tJIVKE>sv)@KMet_`ZT);NOfX9kC91^sT0I(w2P2iNl(-#g0@8Zf*I#u~a0J&(A9F-`_k>G@F}&{<6gNbwC%eT_3&NJ2~ZGhtd{Lr`QjL`KLX1pwCp`1?uc>jQr9k<SQR1@jPs!SfR%pi@Wm@%Qkc&cP_v&~(<>U9e!S7j4YpdzDb4nFArLhBoJrDgADRXE*l=ZfDlifWjSIDE&3+I=KrT&q@|-Zsdc@o3O|DVTJN467-4jBSZX*gz^QAjTH?|`*C=<mzmSJJp4?E$DRC))=$CgWKoxO^mFV$Rar0oVugbUsOzYieL{`IF6o4DpqM_d%$eRIY1L0gS@p6shu!p@ct$gxy%%%w$8C7oUGo0=9J*x<L)RpjUSa!dceNL7xY)u!It2E$g4N2!05Ya+#TL~nKVi3B*Zx>qf0<v^d+Y#CU9?|Sc@FR{<<M0)waAN0qVqQE&oo`H;#e<#^*-Q9!tR)TiY^`pXT3)j>oGKg%5G}=*>AJf3SsC!a@zx3Dd=7#7B7NIe!U*Gz1ti*S6Tte_Bo?^ChG+Z3=mF59<*zoGB85eePPJ?p06ibgiKvTx$T}U7D0Mb|0r&X0ArCME{R7+r_Hhn2S~IcUONWwH-XP&U!iZW#-Y+LbtFrFn{&V0aP9D7GaI&1xgL*{A>YW3Wt?*Fpx`#pS-ajOnc%<W{gLrJ7vq+S^cX6^|FZomX=>Kn3CmoM1d!7mCu>lB-b{+A`SlcooF0Z{j2M|mPYxB%r>!$C@eM)7OW3vXuh5tWGYp9k2%_!r?ho|eT_#>UQ&OO$owRzH0)IN*vSfGh4sw1zo)(KcLfBtcxh5(kZtEp=p2R7Bh%)|VzxRlz7qcC7=W1XFL5^HZ8*OIqW2jyqGtPv9fB$>;k$1%qO9wUux;DR@l_@592|&J5GE-+*)X)$k-u0QMEo;IqxwH1P%mFJL*$hmslM$B_?yZbF=RM4KcN!ajbB{$tLVO0P6b(k}ATJd~OJMI1AzY`aU+mR(cEk>A#kv`q*VgVL1b2j`M(2p?9LfF%DZ8)wD+&CwG7gz_waLJvT%zFrg$rB1%u3IM7&q&ype7U+&C?%UZ8jLX>Ala$%gUv^pg~tiq;PcJejp}mo;X_4$JksXOaaHpFqNeFRediY{Lm@ugp@!}!C`HwZl&X5HG*LsFeh^Xzudnq8su}frQ6;5g^85lqJ^G|2S2d?$YZ6!f^ESLvV0mUb+h#$dg+n=w<P~;@eJ$5v-{^lx&P53uy6)^JaxtYmD`1x<<iApTIF4FN58vVDew@#;YxT7<zYUYL#=j%2C4}Slc}*;%2i~H%b#P0$*7<z(-SL-Ot9iwn$iP2VL5ORgs#qxy+$0t;UMN}7`AzsKXo!K=H4I6QCwQp2?2fzXG+jU;lOnaKdLZlsTLCxeN^W5iEvOqv#v@ZhKy&M*-=|S6e#{Hy9QZM!hWY42YB%i*Bxq|#>uCc<S(<NA)>*JouYqy;e(3_rg#R&A9lRy7!kB8`*(TKnichiRSq49yRqIM3M?6kOsAP{jqS;E?V>sEt$O`G{D?AvalyM3$GenX6h;@Bg9R8O1Krjt(mJ9&xGwAv_t=AWP}cI2Rv-Tp#Q6F?y?pU$uyCmu<J=!K)Q6*1i4x)|0I;3s^~C)3H7q5wOttQ#rN02&OmvvCH!HUyV3geh?q%w{8jsEw1pSxC7%rZZ#9WXrDWXRsXkr?qcV5c3%!<meokCg4qQiU=m?SKDyNXfjmLd>@(P)ahcM&~D!y7B^zsztcvhLGw3Tc7QLW{W;`&htOx@f4Vfv^a3qcXEHwZ$EstO=l4BVBgZh2%BhAFzts5{G?<KZB%r_l&Bs&>A-r7h0z$tgzEP0T@EsL5Qwnr_L%(qYU4A*R?Yj{8XBMlJ8=Szw5Yv07rx%LTx%eT&f%xB1Cpo(#bWlGujSDSBG`Cmg6va=YB%X5rd?4D}=Sr`v+3V|Mmot)){;mw(jdVP6X>OGbOD0Z6Es#xUR%Yb|mT$41yo_N62u8=lZo|fK|=Bb&6^pwZv@aZdmLz*g-Yc{yFXwapgKwS8ZpeztVBdPsTV1Qx4EQRu?!3%>-QBupb&e0cFi4l=Y>D=VMSD)XDqBGfZBXD6xlM$AyahejH!EL)7UNP(EZQInzU^1_GbRH>GF7I4~lKlRMr!<?BdM4E824f=Wu!%TH*p3!aJO*^yrGvI5(ewKwrwz)q^vp5A@L8ErDB8Xt~!?dtN;qpag?b&bobBN0nO0q{_yf5YI|h*=`cZ}9|%Hr~HMj4bg<=O-(b{Do7+djb*<RX#~0|L@Sk!tcJW3*_JZfwbA<)V+a4dF*H`xDvrRzLMZ*vbLp3bv%br3#q~$n8v{}t~)aG4QdciuH0PvZi62y)ks%$hso_4+6Tqm#AwS``tS(QG`-w<RZk)iZx!)gBTvSNk{4$}jP})~IOg=AfRFxm@v`PTk{RB>P298Agc%1S1Qg-zk^=kNG66&1x?{V!5PP`Oi2VC*+Bv)O6w##>FVgQKK9jD2*tT(LC#?ST0X_6!V+N^JG_KZha;b12NPwkq{^l4ylG_A%t5jjLH$)rJSrW;eyvRX(x%WHq4=AEao%d!yvbaJ7$Aj3J8wY*u%hVYz996bUB(E)e()H#Nk!8ZCRAUkcs91w%5>NDiaTw&?w!RLz>D!|-9G-b9e9s_yKJY8I;UIll@Oap%?b0iBj!mx~(Ea-v$AqkFa1KVJU}1CJE;~toHx)5@%Co}U3gZVBn=WG?Be(=h%@#|hK6gX47RVi92QGA~y{ns=oS%c%B`mpjm;)28J(P-lT6RLwa0zuEGl7)#4YPm+o%r++kQ%lR4vYON6i#2_%(`e`*pd^*YWR@wQ8_gpnYEDzFnunO5^ZMocP<Gg6a{98GG3~Vd=E_Xze`WQo*2E@RpO5>F#vfAU{6f=!gFId_~S$%62J0M#Sj~A0sKAABh968C@jel{h}U}Z4YZ$A{{2xW9d~aq7G#+(I)4R4+}V`69&^oc+?H;i~XAeJc6?^bD1y*d!pemmcU^eSlg}Qie**x8^yEbG*L5Q?;G6+;+aia20vj&F28}~dV*Y}Iq2D-m!h<aho`7xDo8=a9Pax@{oNN!Jpvkxp30kRs6zn9O6t#V{NU@e7O*f4%V$&#FmA0uE*MqzI(fRE2Fk2tCY?!M2|YQ`Z`rzedjeV7r-yYkBaiuv1f1;Ag2Us*eyewPl}aq^O3<*yGl4l-GbqDWg^d7Rk#Qy51>#q<EdL~cDgU%_GX^zf`<M$DbR+oYbl$O6d9aoPL?(_@YcT5D#s2?pZnN&UDFjXKKL~0IZk1MU0Xr!-F^l=cU4oS%YqKt`N^*P6y9iXj5~~8F-#ubcT5!`$0X+}lIN<jU2usy$B3p?O3g4~h8w|jMkVMWtHMSVTOjo@G#~{WM$m$m24|Q}pgb$FBAgdKL9?`UUUqggMVQSlOhpdvAzVk%FBMvcAAe<ZW8q&if{B_l0PjOir=evK=JsK(H@O5Fk=(<uxh>7Sa?na*kFi*ZzeUVabVdg-4iHc;-IbM=8;92&0B)+1uaQ?OAIJnb`9eQeWSD)pb{gYN{e8mOq7VD}>2RpY)swq4K>~is1vTgXnoBanW%pqpPe?f^{oPnA|tq?HN!?0YmBgW(ra<jjBxkBY#(3+O>vHy#S3Mz@Z42>7g*g*$-Ug8b3aTiD^w6@qpu!{qt2qJ0U{v%fZCRS~d!9z({l3iH}i3v#cDFB1Z4sBjfvoS7j(Lm<I(Cz?q*riVx0$z$=Iv%*j)a%&s%tHq1J5UZf8X`#~<d~1)c<tIqer;3fEk`Lx1-N=(Td{%+a*zIE83DpGzPV0zqOmrnf+fdn+IOR;QzIRc;dAcf+@xmQFCZB$Tw@^ct+fz4KjS@u$JlE}&5-ZiI*78Truy1cw90wyr0tSka9`1W+2*7>SN{C%QER?iO;-)6&8u>R92Ju@6xTj2OBkr9TA;J6&X+s2qa{ou=#uoe4>)`R@IBfv8C_YF_)XyyK?FRpi2U?8n>b*EZPB&ndi(EAAE7BckH@B3V}v3l?tZTetM?`hq;z*+_$DSB21s3hDOWs_alggq)ds6-l(LFs6iB4EF0|-Kmi+RPZiNhFDMcOc=Li`>>=X}h9fb<r2O`P-qWp5i9+11zFP&w{*=seY?!6|dz9}vjT2-_h3ZLc{Gs~7{LW!3}$o2r{+}L&4-QuY++roAX0kQ}9TIDyDjQgsGSec19O?#Nu?Pt_4cjUUUj>0s&Q+1lm^)%vIWI_d{Tl{DVnBU(gt^grb5%Xtxly~xshgEN-O9DyyFt}px;AvH=m_kz$P5V?|(@;>>IwF4i>=BqoFf+BHzsZ(7yrzl_Uxi%9f9l-;i3G*M;@N8h5TB;FVDWdO6R0tE;P+BBORe2U=XGVTfz<el*3iD0@Ax)-lcdVWi_Aj#eom}?ES%s?b{VT5RREBD@Jr-$)>KeajN@{}xqIR$Rjg#wqZ)wub8E&?Ck(Pb=x84tjX2_RpX3<eq~WLyou|{#b&*Z{xXvL%R?~7hM)KY4{Egr3)H4T><Txw051<SAcFi-zK^{By&we?fe@Cg;?rpJY5bX=m8cDkcPV1)c_koa29h$_dI5k3i$hAY!w(U0`An~=A|DJgeHG3?D(^)~yPZnL>?)@P`%;cx51-%$P>fJ3@x^k<`0GONbV)`=`YSfQ0AvJBr`XlEO^uC5p+%N@rSXG61!ImId1FYU<>j(q8ISsEJowp;I!JRUk(CtI;l@zblE>9<&qNu%Jge3fWL3bk_&WUN9Vh$>1nGC>FyNLYKYwgWeqEm&HCoX+se?uLg_2a!~Om~P2tJc5j8d${TPX-=_(eN9LKXs;#%0`)?(~hqP(&>T)5?7Mp*{4s;fWIHn>Acls7uD@Dk(DFFxc`c(=Y^R+Cf64)0NixUde<VD|A5^d$<C^LDKXj#EvkKkFHWdRB-ysL_k=m(&)(E`5Zl6bgEgQogI3Z|#06{dZQjW@m|b?$7Z2BL3*DAA36N4Nq%Jyzdi3yn$B%r85q+ufOkOWVhg}8(Q&y11%f^=Mk;M9WviCvARJsF;%hl8ehGlHqkgx`SW;R8@5%IwF!J-5m<X4;Hk{KHo6VObV^<jcmMJw)!PM!gbm*j>3D%@WPJ`o|_VR&npo50-XhXo1;jSiffJ@W>{4uN3{_6N3SEFX2(7*RK@ua!r&d2lhPEb_yBD0?oA<(UP7VW@gEy`<sNmy)MHbtHai3{lh56_qWEFxYEB-qGm#`IXrMC!1@KfLA2JIw$9rMzu%!!KvyvPWeWU;<kycfPF&Atcz2LzRr&^h=tOX^Dru{P*O$3V+ziNBYDaIy@;!N`(^%#q!lT%v)2>SN%;yU#w3Oh?5IwBxCpPj<&Nll>iFo3lx?dVQc5Q-32Zx=fg_(wN}=gLlNlOnn{|#lY>Z)ahT(zw)meZS@5govv!6gb?RWYTm8}OQBKVz7KKh9cxfZ(gx3_-pWDMC)!;PI)-ZJbT&+1>7?4Z=Ze-kKKWm$pJnmN=H;9I}YB0Bq&a}M=Gg$GMAAcW+Qe&Rf3Eg2<)v|Qz?f~gx0Cr}qb)osW#LsOw(0OOvpu8Gp~0z>Fy!5Li$k?9#@Wn=a}`J6j;`C7n&?sZG(8rgc+fiVGA)MtqDRcgez$MFg}3HECu0)#q^_{=m9_Y-q>#dpbCB}={NA8YL5JdhwFK2+R?e@JnhHHdUjJd2q7g$93`b`;cjAbR!T9k}a{OB+OgI}{=a?<;FMY95dx=Oze_J`3OWbPqMy1vq5oX~`Qvf))yMiK{v>io;Tdn4xAq07^EOf#%nrlD(Q$Cj3C96d&&9bNeWb0~UFf%#S3`qzoiLg@l;&veqN_V2kR2@*!sPQbnQ<!pamI0u@v=*lm1aHmO=p;=hK<Zs1Drk5AnJG*4tLZZDsMcvyLjPc5Zrh^dC^@#lFt+z^oE6|fp}vYuJo34AWg<lns5nTWEjx61xPro&FtH-f1%2hjQ&8RXkmdSK>7Vp0(SanzJ9vwlaDeqOJuQ-&V-1UwoNZ3;gAwG>_Mzg;c;i0#5_Ko$xZC>J%c%96&6rr>OGAAjO+(o&p@3<D5x53j5jC=)sUcB@o?&=>S-!T4|I9@MRN4NpP(cJYURnz8eqT;*I;B=jaJ#UC&5{El>p*z;5Efvb;w=`?Ua)rX9)FwapK9N9eE^4~F8FjYG5Lp7kYxXa8ZCJ{y<2-mWl-XLah)-7l7i9~|{qAE$m3@^XVW1M+7z7FR;W>W#4EqLD0YTII240)sXk`56r3LOe;h2)gx%h~rDe=v4v>QO{m?y{eN^56Oi6H0tEFtka&TMZ{ay;pVBHqUYIcc;78hvwW&d9J^5+Fjaaj3JyCGdOUqSbd(@kgdU5?7bQ4d{YY7%vwJ>HZ00FNRtK9^k?S62D|T&TNz0WiH8_E2NGKBs(;u!F~{O#ANb{V!dmMLH!%~Ey8AftW|+@PYq@53bx@8Fw%7AhhIa~Usjq#-l;vCLbqm{pBC8YUC@wLS{SjIeI&c~#JoPH5xl9AJM$fi?8$zO>^N*UYJFx*p0s?ky1F!yN$tODScA5)8#yx(fLbq;DC7|pz`--9Pn_{$5s)hPK(_m9x84Ul~(vMvgdz1Pg_e@j~0IO~!1fgsG1+<+KQsYe&d%;Y+W;H*~L#ww{)0V<2_r!jPW~GTSu8PGg-~{iHVcP;*SE-iH?xT9>4qPn#d1;y`a(7cqbT@k<zlNb<$V3i^STbQ_a~%qVF-1>`{7oHUy>t1`OL%E}QecoIy=`EZwS^DizH#YYMPS%(zM%AGnji_6CKP@Sh)!$1sG(zW<lMN|Uqu*XUgj`JHfYanS5MGn6Glp@^gU(mp=%y*Pt;qG5wjs#QxF3aAPib{+wX6WrI~1r!rTj1wZucfqHkl#IkDYw5}Bp*@&O?`;h@y|BU?|&xKu^G>>ZPnmgV9SD9;89zOa^<TS)s4%<VNenV7&(p}lu)MH?|7?OK8#s!M2-xtVa9fWti|iBtrPls@&RqvyGMRu-w}dX_Y%cfNzSDU_l)5(nKn9qBxEJf6y*#@?Y&*KRA!eyqUp^ty#GkH;JYz_{6-P%Y*jSDt=yo!S60JNMu9b_vU=Pt$M>xmf^&Yq-%lvW~1wVPe{|`P1yHEhmZ5a#I>Qi&4bbXuX=Gjd~S)eEu#f*dRZNcD+eip69UPLMd~_k|ndDq#_Dh^tG{}^C5KlaW2LKxgiGEsi|0I*_Sib_~PPXwhfO%2XaKItbjZiM~*kyd)KnF=|#T6l*WJFBpFb7LXr=bSI^yhD2b+=t@>_?C*dq?2L3HF2*0WZ)zI{=M=d)eHMRHb60@2@kwUa8L7@o^voP)6Z3&qbFpZ<dW?7)_X(;7hA)Zi(OwU_VMn>*q?8(%gsiQQnlY8g9MJQ(dvNEQD`WJ}y_Bn+s>PYT(JJK|bi~%*dxYgEnGF$4Jtf<QYf63s8Xo#7#^QRgiOLSG|pZEQXu#E#c?0v~zVc#6;3Woy67;69z)YzsSE41dX|4Q-beTV^FF&d0S+G1SBu3;U<!+q13&I;rrkm(^WrVI-V4qW{XIC)CV9)d}uSTW>>GE%C*^!R1=Tciury!bA88yvcV<g;~LBwiU=127!8WKyxFE!JFt{vhx`@KrV&e)-q9IYl0zjAS=$sN2<(#f?c_HrH1!SILq3E0gibs)z>l8Av2UkXyIBH|AX1p#lJLo8({HhhO64LX$FIDcLbz_w`zw^a|FBmE6gEP6_-QnQrwG1ev5%uyWVY`;2ci3{GGuoWd^JIL5ZbhniSi6SfPW=H+`2(EptD*+z^zfJQBXRUHhNEB87^Sei{VE{5oy*y4V0idK}eQhu(zj}r6L+(Lq#oD<RBcQXAEst&-?_cC@qto`nQU{H}O^u1R94%iPnbBbrLgLbq|XH{u5*Fs!`2mN(aY9u-cIZ5atW*~cI+|CU5I8RNlx6b0zwn-R{6clr{&j_C(WYwPyV>2*Z|F=)DKn)aCBR)>cK}^@$x_{i01)2r0OYY8v-)%vWQ=MC<dPi?{0Rbnkg9F7NDW(EO$byH?zHlM8wW^PNS}(S&JB!KqcMWf^ufF?_R<stky;3?~hJ%3x`fj0L#wwE`s(VTZw*|6do5K6%txjK}eNyHlC<zC!qQ6$3{1&pm4<?DJ`?gs-6}eCh>&YoeGK`xzWl)L65RffaiI27yx<KxdC1~7<x|Q9SvVt*1Z<f&4{3uG!1K%Go019vP>@Eq1@OPjmNDX$4b;w-I1iRfzkFg}MMK|?K^_$P{&$5ALF*+Knjm3nXhvlQ<h@jbuDb|sQ4+b_`=7Yz-e?dsO&_B8a18sT|nK5Zvl4$Gt^@<_kyzH!<3Q3mJ;0F%Usu|oh4sS0caCzmJ07$-_1^0>`84|LIIUZ<iV6GW9Dy$T|ub3b;5J~w0+Y!R}ZsrFL!n#!kt`<cvyq}E#mHNf5HqCj82`&(`$h>a>0gTmvW#3K|mv&?x7kOF`86u~Mn{5S_OjAJwKAY`+=ROdja>vo})l{oDTe351;^RI2Pz1RICLH%h+S!B1!&As!IubW1Lf&Z`A`f2p>E#+mFse>Uf`mX17;0nZ(!oq`0%F6^iFeoLx>@rps}Bu{r18fd&P9Jc@mF-yIp|ChLQBO86M=sh`vu5;hu02L3YkSI7Qfmek6I$fpM|CTRM{FO!Wnic#B`^nnn`k&LHQ5*ECXtu4!y1;X+G9#Y{#_J<x(ufUJ)h2fBbBtV69rppyMsgpZ*}UL@Gq5a0y0#cqIVoz9K-cb+c7l9M|R=V0z;<HL%VyrcwNfX7ABwdSh_~79%oXQbKGtIw`ed-f4XR#FCUEo1L&O!8n$ch<GAPn&_!LZnLFZQaUo0(%Z^BLWRL#1~sz?d;ND=MMB(CuMV=kD0}QDuoF8$xhWzk7=fP^M$OA<y?$d>JLn3~-ReLQTNKu`HqRZNg&OKETkIj)iB-5K+s|CP`Z!52J=WC7uy?+fLckJ!Tso$bxUz<P7a^K8ssK`yf;>Jli5zf(KAAWg@%Mi|&eR+43}GlqsR4-sBcA;*0}dz-HjdwBDXrLDeTU}x7b`m0XL17)t86Is!D*vSK{W6wb&vf5)oB}S5hFdzZvhVgSqYlO3|bWSF#;pNRP%E=fq!k|WbjpRPc{9M$Hg&GN5YPIunu2J>q2)gVtX#ywj>Pyz)Eg#@gSaIXz9zFLS_y2ZGg%)UJIbW(9R@s<F}A~eJmNk{Y~I7nuWY>aO=sh@yltUUZHru7acPd{3IB|adHGkf23#v%op%*Fsff4iLsJsz&FtO&1?_SJOW4hiPfExDTClB81pda`LCe<Qpv`(!h=2bA2~Jbo?n_p!-8x2<6u%X9FyX!K=N54U$5AaY>(#$D?q(GNJjTzybo0kJqS8o>Yv(<#3vv22Kis6Wd#AjWNsizAFbYcNA<Ubb(ZK&97EA6n(W#k!T#?h2$y9FoA+j0xThB6b^&xqBBS6IcwqgN?<Xdc1t*Z_%B(+)4(g^Mx^8L40SIvryr;u)(HM{6{^y(}RpG^#*&niu-*YNC_k(x|q9mEFDVc!29Q$cVx5do-c@63@n<)hWWHl&es!MtaLMTJqssI"
EXTRA_B85=b"0DtWF_;fuxKB7jTQjE*;on~$w-YW01RXYDWEjk?}k)ivZvs&9Q5#SeCO2^fvX)ZJBKB1ypc6`ZSguLh!6(gmVMlki8OM+y!su5S`kQS>ehLSWWGp<T5!dSKsMOuIYd-G0%3p=BggQYv0H&8P{Cj@O&Q?J<Fh|Ev8$j&o%l}6}L!%?D!*`^EyM{~f*Y#};oFzr1htFM_avaaQ`%M#g0ksrfF+uD#gBMi9*gFz^Q30R{_;GS%5+I^m|ttF?m`n%KR=*mY0CjoX}0a|;c>?mZSs5Y((a6UqE!X7KhO-@#MRRZoSkVP{BoPkbuH<RLmSbr?G`;aXi4Fc}U6XsHip14*(^5W*gFg<*uoJ+$)%(8aXIT*Jc*2Y%+imM<-+G#2*=d<+F@^PI0I99wX+;kX!XL-W!T6IBkl{Q_ui9r<-nX-ear>%(M5QfSNy8E31wun!lV8%tpT~wyx3LKt+qk1K-^8QO`B|t#$-&YEV=W{_zX6_GIb~*rEt*bDZ;hRB(H(ZSZ1a~&%d@C6hA8fv5toHdMH<Z?LR<01#1U1%Xch$w`yfJtBRyE#hIw8=!zEP_j?*xlq^c=dci%`T_>k<lM@7NE<jTGSn(9fgjiK?lRb>`0TFVzB$UJ2Vno;~QKEDI6O<Uq2Do@!X{m`1!N{vd1>8JZr{7#j+H&PNnQP!x5gsO?&Iqk^^{%$GZRpZIly2gkLIY~x&V>RwANYv}U&f1ai}Z&9Z0b|2D230BJY;M<Y32hIk_8Aad^D@(v$8zOoM`V2!0!;q<r8YriFYMFe{rf--yjruQ&&il81PppCfQ?#MofPK|iD|d8~h|)Kg9KpgVb`p&ye>3@!c|xMr`WD}|#_&<v>@WyG&+k=3kqOnLk+ROI&o{u8Z`uUB^#)h8{54s=ENPnN#LqR!1{II|-);_*-l8NqdzE}bDIxWzTrZc3l<5n!pxMrqi3X()c%nLPI3aX)<n|dz;#`H>XyMd|SU1sp5G~>yV@fCUE|Q}MRb<eWBF+cvo0eVPfI$qAa&FvL8zAn&I4yB>xUe4YR(fQkv#=pczLB&T=+h*xgosGYRXF0@XB+&E9{5T2g6W|kcz*V!p&FZUwa$L*fK<&CPI?PPWlDin_;!*QlufZuiZJneK_fNP<=8r~aw%I`EhTOiKE*HxDP!7j0}=KW0L1-x2ZPd2pr4oYJ#b%DWZlHCJrV&?F~SXHxQ^}$Eua9_soi3kD)T+Sr>ci{7Kb%79VgBn*6C=gr6hrLRotzErxtVCwBH>Nj@z{G{Il(^j?|jlncJG+TNma%nIa5mW<{bmsFRK_&|M!gQtREjjCv41PS{0QR@3=I(e;6Sehh86DhpgI)I%H=5@A+hvAEr`VQbgO#1LxD98_T~EE*<?<RE%kAI2A+M+q7OHfiEc#q^=FFEx2^8EYQdz1<o#r#Al{N-nbEfjLb2+Lpd4&ZpeMwJ?5u)`6`gbX%xaqk~PHNwbr)Vz=OCPgoNMuWl8&>od#wOwx_MgRHeJXaA_Ar$F!_prgT`TCP!(L7sy<igtJqhhGsonIcjr?R4a6fdX}%hj`Z~R9w?cdtfPBc&H!Z5E^z`TcKBeYJ83&<pi9G@wR<0?+IGdR;?oVA~2D+NvtB)#l!sT96i)ghNzH@?%piI)2u-%`lR!)#%qJ-2wr#R9czLz21meVuU2%8(fBa5ZS7g0s1h&r(sB6P!f~NeB}^gDY9!*r1%{z81*|6P^51X!Q;|nI75dL0>48+r`CFb58_7&bZ^kXNE~PwFdQfVQh4zH<D$?h`_q8Af?~3kGw>Ql(HtSq{sL%4FG*}NwJdOb?Ujar#`%;#kxspaMLFNpf-VE`M5hfNYsjaQ2O7;Z=@AQ+o4l>F>7u8SzH-4}&W6>c@4sdJQ$Z=DIUue=A!S+1pZg@#WFr@Hc3BT@&?oD~dv!LcwGjW#HtDk;~LmCSb=!9NzU-h$zm5=c_L)IBCT~{CL@Q%_y7I`>q%|s`|{IfHD6%j&?1^a>!Kg%OpFE;h|;YRZCleZa|Rl18By%2O}pPid3s0OyYaP;uJyC7KUEvZb}_!ANUrgX`HH~s4*jd;CTH-{;rTsM`VK2Ve~J1Cc2r^ERmQ5tGl+=jDu#FD(319%XfA(s3lYb1@i(7Yes4q=X5vrHjs*3H26(N!HyV|~ndI$gI;-07Bv%=U=m08`L{?v)|>e5V>@bLjel&+q{Ms5^3g_d)Pm287n#8^%!sJ7xY`1M|n+;xwi-_lff|$kt#_0;v!?L7;%wA_s6c|BNzMTq4F(O!-UuV$;-uA&-drevVUr>H|KtIIVMZoVL?4I7)w!sdK@A{A%$eagKcsq1Hnp1d3>Mj%J)WNxh~TF9gF$rxf&R*-C%SWd#N$VYQWBiI1FFk-IHP?LhJ1?h#H6c#_|0n8fRuW+nvJS&d<R|1s1d)YtTG^o<{Dpv=bgG>)PqR|f`VPtJ4tYE}RJ?s^DDALQ-f#r?&Q@e2GV!5gEy!#4;%JMNvh7a=X5ymD&v0(6srk=-YR7#<lBaekw{#j+HH;ks1@s~_2{=J?m5S``vF&=bzt;-xRg?7it2sC;7|1kP&3nE~&3qGge(SiFLFiPCV5|55q8QW#%D%jJO-ESZ?UHt?GP91S~ded8XizPc$6nj{gm<`P;4!0?iX{^$t+yV%o4NL^vi?0Li6r<^U~zfP@RChF=8^j>1enH?y?M}~c96b8svRa|iN|J+ju=;)jAJoL0jXI|9a=rWgph$%6NX}*Ztmn_nxKdv?$8%-FJ9Ku?Yrx|Et24xd?H0<p#qF8$bu~(j#ofc)>r7-S}>=xFFmaF$)`&nvQUT67gUvZ~@kGxJmHjB5>$#|p4_0ayZaIVWC|M*cfPjuE)?ci)HE;U5f%Zn%s?PbOBa2n#NDzCyXNC3=R)TwmfcwR)mK;ZV;aq(i|Aqdej*HW}kr)S2$=7OPacjpAjzd^UCO&$BPl+4@|6;KBANq(tbz?H0emno8xS#=zILs&oqle%dsir-jLC2BhrINNIk4rK5rRgl{TK*)1pBs6GSULs0n>UknnVqh`z>bu~3Jw2v;0|4iPRC&t^-o&BcRbGU`q&H>l!K2imIs9)r3SvQyYqx195wknw`%2kTe|ZBScQ`G>#Xw10hG^5+GIOIRZAULd1x14o@5T?~9;uAj{dZd(NaW-*6!(LMKV6J6z={)Viu}wL?QgfP4%|@M#H<9V^<rp5_g!IZ8BjU5a&c5vUHNiNE5vv=-oer!kws1iSRY=6aFSBb<G=hj8uj%tZk<6(d_#ejIqvGiKk7X!&(2vdjC0B<5<8;q`D7SG@BuHNH=LH4oL=6RQ!bMNvC>CdGr`mHTStO#R4{6E5xs3=^95#Lt!L^3Z;4B<Zf?h8r=QvxNgaGeYXblni&q|IyyAA<du9i#OT=vib`bvFq~DZO(nP+c#$qaRMHSKT@sXcAV2q_K4D>)|D>3JzMJ4t{Udpr~`zJ!9l#p1(kybJGkFK}h7o*+@i&_o!TL!w0q8Fa?=F9K(r<JqV6CNl7{{jE=9RtQoV{6?WZG3p|-^d9|XWel=(=9{M1`dvmvMw@SQvE&V{9F&;#m@){|9{lg3(KnYAsX-KNcI+HgeCDS_kb@a{An_~%@;uVntuyTjQD{44@q~Mf}K4c(dzAS;#56MTv8y;v4hq+i_a~tSkthpfx1R6e#^Jo-v+&zP&BU9H5p67{B-Hm>ZBgt%!AT)o#V>sYa$35VK?4@S!18K0@<tmusQTjs#^~?0-A>rt=($o05HBlYQgKau;}5hl^kl)zS2TIomI|l`uc6K)f8d!Y{pg79I2&a7#Vn%KwrAH`Vtv%YYspuI#0D#+MgP;8f5ItODtYuH_x?7jB#nA+vlp^8UBAV1nj8^4EJxdRPf?fg8Us@v^lEvaIf<2?T2^Yq~0AZ7vSHy-}MtAomfp9rYL8=-;vIskK#Jp=m$gHycB;6o$I(-L^ufCV^b*YU+~i<p_zwV=#A@gNeNXB@D0?ZXn~By8~FV7TB4<D=jAx+f^bzyZk4Z_4Oa+hH3ASq7vn>kuxoB)C1uKzMb$Is?k8Rw8e=_YAxv6JpL4iAX_7yOK{RUs=@N#YoDWo}S|rUAjLKa?MFHW(-|n--1b#59FoI3Xwf*H2m3t4+EK-f+kXQhD{Plat$h)Ie8m9o(^SadqmTb*Z87wf%GpaU@5g@#iW)~yD;vxcZG5Z2yPl-77&m4}Q!l)@;X`hTq<$&=-I>#J#i9a8ol2?9;SCbA@K14?qI79pD06#l~2=-?K;k0&+9I!)+oX`~`C^vrGYANA9NWQ@iC*Qz4`feXwUy1eWi+9%BpNSj!vv5TdU_Z43iVSZMV7Ol=XB}kqzB3Hx9r*0kJ7gL-UiV<G6%19nLa?Dt?Fn)#=TmvJl?1a;gus`BQoa{IuWlBH?D+MYMWv~$&`fIsZeoeU>I{Z?WlX<_2C%1tKF1y5I#-#N#>yG@>Jvu0{rzIyXR0SO&nB(xCPDN!LOPb`gWqU<W}qFVT!5HQ;hFvu2#|6fcVhd9iK`SlzqB|vpIY1L#z3p#t6a`zi^AUsV*ud<0Elx#fngL(i6Zb{P3=qc#O!>6R$;W(9zZk7t}7qRdR5sMt=d?&E`?}a*L;k;yO?~+g~*vsYEQ)(g71_P^<PRp3>SG6=Q8@Zk%WWIFC-aN06b-7CqoNeKKaUaEFZB8f3U`JzVB;+h7=V2LXjeT;6XSiUwc}Ao4cc?>nh*^Y7PHjwIQTA$!HFSS8{!A#DO@IO4SzK!_8F%B$mI96ZVHKCZpvH0k#8Eg0nUZ?yNS)*KtJboM%-c<pj%&LqsBjAi#ZF&VqmS@02!iGr93>$OfUasP)MYWV<XNk&o%WlLOGJ(2_1rk{!^K-b(FzKsEGA0aTpV(MpC{#vr<C5uiY~$IT~A`2+G@m~WytOG6FSOP^l8xs(@pG^v5jpIO8e5C0!oH@a%S>{qq9p1cGJz~ba#5YA<PZcaa)ypMG=l2_iuLw011%hD@SNjdp;uOHC)z0kGsOIUx^i-mMfi(_Xe9Y($B>ZN`~$IY`qvHDtFf3tfZQ-zZ)jA=*bBjH}t%SnY>zHiE7BQMusyy4NM8`_=|C-)_a&s)it_cI^E8%FjkEx{q=y@B#6tN&}u>^xAb?P3lS?!zyy8ROF&8+M-DZWK!0&DYB?Zi{0i4Q_P^7#CXx2W?>8B*yiL>bb#p38{MaD0Ka|m4LVsiE{LiG3r3z^*MS{QW#`NYbcbCt6;xth^}bs=2+5X0x=q{9*KIO{rVyRx%md$IQ=JXB<=c7fj^Xkos>v^XJz(qo2Q$eC;8zzF$Bt3o8Zz_+p%Q`SPxz23>`*h7XBp~s<aiY#3a7V3i;vu!}lEzOg{!h>C#kH*M2EchrJ<frbV(YPt|T4P9f1Lx=FgcDoESYgIrLov;vCJz3yka0E&x2&|3S>_B(Qi6+RcUxD?fb!wb2P#%cXdQho3Ww1`+K{Z<CvQ<vk=TMxTqd73;|8gDE!q@FoefH)iY1V*)FQM9$~R#7ReFR+Uw)Dv?TeegV+@z2{#N7-@yK#;u=DS!IcAqq^@lM<Gt5Alj)p@}d*KX>(yG)b(zQ~2lYKk42dgt!`sn*k&O>z7+>#TuO_QcaSHj|IE;qlm`uOEd|$K{ytIMAu@h5`n$;N~bb;9;e;?@rLz|6iN%U?CK1Qk+>R!?14?DNkntWhaS~btJZbpmPapsGfpH-AfC#63DvGSRCnnY>pu<71iIS4%&Y0Wn7}<{cj$U6z26}DXv<afo<N-14JS=<MieI$PY;78Jp82?l0xawhKd%NkE5Tabp?R4BiMm}HJEktwQObSNAOk9zwx|`{zS(`9^MSZSu#MM%65xms;a&DvVCAB<V<GRbiRL%*mgpEf+h;CssbIPEYhY#(3&v+gOTGvVh!jmGPdqWd|}{M5Xn-)+WlMc5lZJ_<Ga{CONMI#!xlaozMKJBzO5c^M-1vxZvPJV@3HIH0z%c*u~RP#u#_b_sVWANK8vp2PYVfK*aT3rJ$AgWA&uabww2R^7OhtguIKTn+)X!FF%jA`TeiRGO3{Sm>|zF?%V=mL{~AGF)5lk$sOBae`hO!y+he$emuuX<|E0~@%6nYZ&TD<-RKjanIk7<4QKCd$uy~etPn>h`!E_@)6JN7M>!eN#7ptI213J2~jz`}O2)P8az+X=;Oa#e@&XqS&UbMP!nK3JB3Cg<ZvA<+DjevbJ`Esi0z)#~W&4Hjw4H_H<6*L<-bNNqr#pChho5iM8g|_gm9{)lT9V9&+%s_aG<9-ZRYn`H)AF84=MVl;gt4fMi_rN6sS~b(3tVq1)mCj%y8DX;eFI9dUV?laDVP{|_c4nxnPW%NNW5<53JsN2boko?I<zu8%wvkA$!+oD@)7f~#6=?|2j;;6=Qlvg1!-v1MAoNW2q)2=T1s(aA!(_wZ9dvdQt%;Q4N^=-47u4@L#un;1ma1;sV7^&XQ66mXENi6CXP~;&RA<eHkczr)ClgP7s35q|N0h4DwPQ6pHrqXA06<J?2PIKI94#$l7z1ejyK(Hzlb+$T)&@*uY%j?lNnmmLp<M-!9-8z=Wb%5J)y}a;=!3&QZCuYw<oB}%p;IR8-{pY1<bIlHV(47RznB?+4`D&b!Wnw?Gv@2YF;#l2^q<xgZyBvARx4m#adyKOh06H<ZFMJG&Ur73h9tyjh4odRA8qGyznCnyr;p)LXX1sbr`xs3W*rJ3sxcwGrVii9DLL%sD$?Qo*2c^6A?7G{t~ht9B8L#<kQ4N`ydDB7E^8u4xQ(YRmsY|Fm#{Nk8>`XG9c9a3|5@qiymxxT5j=z<4p@B8i@1|83sx=JM^5qo_5roU=Qk#t{Jf6wdw`2eC5i8}rS~dzAF8*jVHish`T4(5p0fomWmgGGt87`DMP-fw(R-RBlms%aRR~nmmKP2lxN7A<E>aUd#cB0KLcw8-)y^Jm@O;#uk}+Ej+R8^1w%@~ULps}u3&040E5lN=?JLWrQdOf(){|+RTSXD+BYRQ~&e3O@5y3AF5o*Fp5L93MOX~K!*e$EO2riS8p#a_dk$<N^?IOW|;?g5-7IqX_!!&yD0?RM6Pcyw(DLJe}uc=juaF(0SM<Y>Rm7=-j{uRFDT@ova-sqYFfw{-m6~IwWjh6>Cl+u}%j!J@)%Q4{YFP#+z*gscL0;BBxfNwju_xN>D;*->=z{WsC!m_&-%VEl_`et>+Y6?+J?GceaBpcSdP_FgKb^qBAMxCSUE;pANBtI?c7?c1`QSha!zCkqx?uH^r{ALucC#MjeRVgbH=yS%d!odVmoj{qkw5F`+BuG=hm&67MIJ^$$=ZHZ+SgGW=1E#YGsl@aS?g*fSUmw%YY(s2tCew<)h3qXk<)tSIy2N?kQW|}uuiQi~@t-gVv%-~w80`1L7gXrD@2#wT94iD=h-EsVR1;W$KmMXFL>9)lBi8ZD=Gg&RD%VFl)l0UI8BX7u*M5gfYY-xBFwTL475L<EES9*u@$<|r^&@0cN@x8z1sVFY`bJA<Y?aJP?9=L|?WX>~dHT41gM3DL*ZmEzEN~E5LcRoHfJ$0)oO~nx1eaNcg=$?PnPbjRMk$jm#kk2CNZK#ubFSV=TpSR%O_vg`VjWr%X+g#g_{=}l0zQh%FQwW8$@Mu6wcFf)5cYG^d1x+cOhE)v!qQ0LTJ2Iq5Jljc#|>_xR$uz#-ENJOOfb;!gf_w)R@hE4I>65(2)l;frl3c3P8X614-gFQnSp00v1g#G3qH(vX_EG}sv7PjV7h@r^fd`kFP1eur#3)r7u8VR@g`r8TLIOp%X4Xo1&<(zjB*E#pY_5)65DD16mDL_PeKlOs1Wt0*V+2uNOt=6{E3|+)oyM${^hb_TE+5Rn-<8I10QUV`z;e~{ck0t`6=can}%F7O`Vrtm~LtBM}UjuqIloxU`&09^2z`Mj{>Qh<e|~xpV81;7_!&+cgHoqEyRTi>ouAo-eA!N@4#8+1eQxoEoy)_`663JdA;12e5MU`8{|SmXc{w!75Tp1UN(1s3=Y9aPv+MZ?5uPw*awusIPW+QRZoY_7|a;ngD;^9Vs-_R{(xFl>BTy|khorSqRIixoEd)B!^X8?+>VC$Puw=m!r|euN<?m@P8FslUZS2}4k;mARzLRH2JCc2PV=WgCV2vU>FBVDV}oz(zYm{ie4lO1!Kfjn{W|QX`kGrtrV5=Q6CcazgxXD-ZZqo{{7}c84YZ$MhVNVXN;bl#6MaD`-8_s95g`69+19#uOxvW%W|RBz0~S^xQ)tcOzwhLhc#3N#-}1SaW;oT-exAEq9cE;0SWH+MoE>H?6#liuCS-vXbj-#75>3%rvWR*8@SY;2ZV`iOBT}dOc{H6p<F%n6A!Nk4Y&l@GlCpW(Xi9hQ;nYu(7DbCu!}Sv&UfC|Jq`O44Ou@4mqq<jb72OlwYi)0>Vl*0-cu;#*Y?;lMf~rXwXSn_+s?3ns)|0(U>7jqz=s(wB2cm;kHGzJX@wx*MsNav>A2Nsu4`~zkB610#N$KFLDKlDN!i2CCQ_Y&YxD;2x?=5*_R>a>;*`ev&4nWL;;ZLs&0$DPTrM9XJ9k0d-vz*b>{zZHp{uQ;ge0+d0>}$rWA@Gez0`TYdXAsvney6c$6Ys_*h!`N##R8q<t+@sn+yC}<-IUm?*zoS=O6ty_u#2nV74o$$3W-Sp*AL9BWT@9a&xtq2?}W#FwFo(4!}KUrzmj=59us$U#fWM^5sBnehfY`OW)oeWMr_8?H`ca`XM&QVWFHFDteVpp7!7l}@P6d#`!WIfG6pZy9=)V;c<iC6eNL0Pi?><4lIrO7A^7cB1a<YiYZPVLAC|pEmg&h{=sr4^2q<#(xQG2Kkb9HD`gDBd9vU)sC$CN0<}A_6ohEb%izbouQdUq@b#;^+T3@a$yWG>kD$ArBuHx4xw2WIuA}r360;KkNV53ZG;id%KA~2KXbMy(|@y@FLz-!S$m~`ESgr=+|2mJjvrg`e!W6bo`*62{-zL!|OhuWs8DrtbBn1XQCDxTHLm2F|OJ|L=Ogqxsvy(2zF_%frOe}#;)lriEw45B|i;~Z=$un?5gbYl2C3RXq*ai~`B66!--_|U8hHJc8y!`hA*vbt{H<slIec}<iW-O6Eh|3~Rxc``S9i<kfI7jSDex-(w6GHD^45bi;Ba)PR<gZyFCWZmr8l03BHOVHsr(*`yU;1jkTKk0i)oiv1+s4iUmp_HFp#Jq$f+??SEoSV<R+bSG1OasVQv~^@6;E*OtIcb{71-dRb{%^GnDn>+LP1d}FOFYhcDNFQ>tBRPRT|nobzds}Epz<OvHB~-qcG{Z$t9R&;6?-+dX_TFeLi0SX_VFhCF4wlr7>Z7#qzKEOoSB?{bK@`3-l~4#IcwF6Z`534V0Y>6pZB?41cUY*TkAbRcHsHr#_%HC??}EKGcRWnas6;42NVzM4F){Ma?W^AQ~oEEfbXaWM=|Qjy<TMNjz+k5GFtR%6Q<Xr{ql&fVW+ST$lZ!aQ>sfQSz7{5NY~XdsuIhZgE1;|1jtb*#qQ(|`Ii^l9~A&@7Wzyw55`xBbN^Jmw>3IH?$gXA3&s_UB3it{QrHCMF&1TOc?m`7CgDR=dE~fHhvwaNEVUHKrn5x_&Q2AXMowk+9z;?daES===h=c*534S}J_Qv(5+9L+#ffJ`+lD4Z{&YN@`0|p^JZO@G4wivTO9=)<bZN`>zDdK+5gh5~45^5Onz~vs8f%MKHMW3>_+eLmZcz^ItrG=P%@7$|MK~Sa0ZB2o(Wkb&j%6wgHAK~}eqA#p3VZAx*HVRfs4JoGWJ8+ZeDSw{?#jsPoK%s%a>i2i_)T-=SbW3N2(Oq}3x{`!jqGynso4j?vPb4~PW4K1vt{%V1u}l8Zb_pF`vJ{K05r8K-__@?y2mgFf-Z>YRTi^YRNd;#BQ}D^b3x_rTW7`O*=>74be1vdbd;m^0(P=4d#~*6N9Dv}YX5Knu3xd_V!GVWjJhgMnGK2_)jLnSo{+U996hFIihcuyEz8DjWz7O7qexq0lXkm{;WAbfOR5N4zzxI(Nhih7IH_FIpq;^-CU77K2aOj^U&!#3KG8C^iW<D9>S_kLfmp=|ha5|=wO?}dDBKWsUWoW@zuJa>M3!pd{L~Q~_Mg%rC(p<qNXGIt4yL@(Z+gz<ySo3*Fp)_0x$ko4`>V9wP}aD}Yy$!p6E}5-4}VR&oDa6;n{F>sJNM{cz)HH`h_-+Uw?dttY(X7$h1hHdezFhsfc(BbhnN5^%UytWZj#a<Us)5u8h0GFeUV~%2-(1@nX5GnX>L#*V+q&ukd1yS{zF5frD_^9s|re28w5?zC%UZX`N%Xt7J)?I9>*=YCNzR@<4)($^Mwk(_95zYWVXxv)gR#!-@$_$pk%_8jKoioTN(u`6*)F^916vWELTkqSmOz=cvn_Quh0lF{b69}CMZ@sIgl@L?9N}uJO->JQ!GN)=sVF{*)P_2$b@odjw1w6BtfD*H`cMJfNOj)x9`m2<KH<mnX4<~&MAGR;FKi2=wLlFPkc55-|P8>^8g$$O_~`ptOEBf${Q$-_%7ylrvUMW-rXkiy7A^^^Rs-_CzF_Vegruhb+p$<F)dXF%?ZOiQ(Jp-Vh%~ZDApB~`*Uy|r6<M|*VIp@18)k`K=m)1tBg19R~iyOIHqnOhByWZb|V?gkaWd+VT>?mYi7NZePcqy3XoIuyu1gR6JPp@y#NV!S#NJR!4$^#6mWl9_9wnkRadi#Y@5blDt{5JE<HbQB!E5{D;g7a0%oT@mNC?sB!V*-V~cVGmg;g+p8;>1ffVt##5~-X5cfl{AL`Hwg&k`;GmPzjY~pGi5JF-SovF%O>U>}SAc<TIT)P$;LPZ?_)7co}b&3M`PZ4+RcTjAj6vJie^CqfGMwoBBMRrQ5mJ80AL&>hrtY8g!gKEVwmfTgeb+h_EE|Tg@<AN%mbDnZNBlC;RzrtlNP48MX+QR@9(fQvBxMYQ@>}0dGp+C_%QW7P3s_Hc*9lGz~7j|UxsdN)P{08}|FCIK}XPC2tLm~Pj(q$o%fS5|!aueZZ42a1fZB~^(Ea1XbZ60GSvrCq_pl_GHb=kG9Nx%$LOo_v8Yv0NM-eHVvDg+WN>&s?^d#+{F!&xR~>6n~yJk^+ojX6i1J2#IoEhn-a^VPrq7$Y`-87Lb&av5Ho2w<<|_M7ZP;=Wb5gK1t$8Y<_HYFH3BHWftp)+omz!!9)5cf4;=46Bspfo|{E;upSo+?e}jzS!X7oaXFs-DaFsZ<yIhIoakeZr<dgkhsOts0Vpi*ZT2X4Y2$<Sd?VtHHMR(qt3)NuFSJvu@KBljh9fo`P(@;rD_ZC)iJ!hSWi%7Hsruz7w#+Zy9##`K`toAm6on%a}S+V-6t_9MY*(u9u*+p8rp`^B<^cMTfyo90gK68>h%;Y$A?j}N<enM6fk#`4zqC}uxGX@1mwx&nfVbYGmbxQDee^22JN~$d9P3QA-yX2Z!i+PiLljr&iktAcq?@jgb*hAX=<9?*j?@E%pE2y#W4YYS?UDvT`_T9@AW(!>n;3!^ka=HGYSH-gWY2-xC3ahki#Zx!qR%XpJ9%U#$F{apb#{HRZyG(NoKil($&E7AT`z$lLP0H8t(H4;X5giH}^0vys9)mOU=0rgk|5F<AN;1siQQWewU^+FtaD>{s<Ib`)UsR+#T4yi3h&b!s_Q5<a$}MSlj!RF0uxYlQQs$C_{@vrGgf^WU9i?dH4AS9~-Li4EHndWvA&>be7z`re|z?PK(m>Bg}&_C*%u6AwO&#>1{PNl&wi2Hc7c(b=NozWO4ll>6uvNcIe@yBgLu>l5y^-33bJay*Z@e5)&n;DCbbTRGKKV;<N{HsYKw+hkO)Z&YBps%ct8<uA4d1SU|^F7Mk?GC|9~~@$Bc)h~m@NK7a&uU#K{sx&nM@-Z)@+_jE}u+k4RBuy6$51H9wM1`=RQ`Acm18xl&EC3!&ukwD`R<M;Pwyi8vv<MzMAX5bGY<gO-*Z_*{PmB=AMDxeQV7c!Y58s`c}i<jXg4~NjvK6k*juA(=9K1WVXx8kh3rj2B&kP`kYVh5oi+i-5;dOqMIhL~MOiY+aWS$SAJ<cMl1vIW;q8xg_2QTlVj@QK#T)AhpiS|ZqU9YWqn0t52=i&lbuBY^lu{zwDvZ!ZE7{bKMWmPHWO92>TiEDuxr;$h9`_Qip&P??n-usQ|@!x7o`K(8H1AwWB391*|s9^y<d>3DuIf%aHLvy4AY61(LM`<0Fja?2_N<{T_sY7M~$d4*0bE{5cYf2j%Pa-qY|fo3XHL$-JnxJm%``Wu(oHzYVD86F_mi?2;XZ(A3jrljh7-Q^95Ym9d|()fu>l1R?h_93VB+RW&M_oMRw@Q}WC3QujRR|@4FkzM-_b@#zvBoWQV!Fn{KRPHacx@y?yDv9Gr@Li}13fv{@8+Fg343HL=8e*SmE`GD;_K_5lY%O)$zCW|Yv>D|)XbW1+%wv8pujGREk#iDvd*@P6^3wZN#u4vS_EAmb4QAtp1(JTtQof@(yXtET5Yy^Tox6D+5=R~_`7S<|;FdwsT6l@dmg3zmu7N{Pd?COLT8a&NwQ=_aaAjNclNjLSEWH;wTtZL9OF=Bey)SaQpe~m|`<@5c3j?f0`wWz8+S^jAu|+0a{IJ7Gwep#34pZpK)6+GPOBZsY@V%;xsy1Q~zCW7`eJ#qw4IRTMVe2O>S@aS?trMa$`21R=p-%GVxvsM~2eVc%7%Hsj--2(0S6#RQhgYTew*<2uv`J@6)fCd&<djd5d2Ke&GY(4%_a3Gg?%gLkvc}wDeV#)Dqb!zV`MnaJb)SmYHi4PVhalf(=rH=Ry3cT-Z;#9>Ua8&{2W;jM&->Kz@n>4>ipp=uyLzZE3M0m*`>Xt+jd!`b9L=qkE;5As#lEK&dCM}>+j^h2F%I_cnw9J=GwCKaevI7qgt4qcIN7VDH3r^or7@6?Jv|1r_yz+gT}3nadk7=M$fL}2n6oc^=qR4+KIY-_6`By*O#}BbC4<X&r_s?vmYqcF;*&V<d}o|Cp<!d}M)B>dIa!2vzq`WHe>8bcndES^S?ldLax}hWxrp7fq0&OY9HQ&DLzfeNRbw8vV1knSJ`n7V)+ZQ5F5Nw;wGA>+pBvrQi!aKz)B|CeVxr>2I^yr_>{8rF!$=<YuQ<n>oZE7L+4O>jn9oy;8Nsh$SIZk#vaaU*z^3tT=2>9v0Q$YHP0MexPbb??8W-8soulSai6EQa*VGx;vi;qGU<J`fiUWei0=#1V(xmifYtc9Y#XY+;VzjNO9Qa;P(1el){IW3dRs^bW`gv}Kr*$y^ZmIWfxvVURR!87+MkzB@t{<Q=@M^N@X!Z&oO_mD-f(p=$Elfpp&JIkpZu+70jrYrcuOvhQtL3?0)|B7K%HqmVJyLh{v7m}V5}kOY3SgTU6A1w@2P7cHk6lNwwoY?R5s<1AMFdhGX|?z2060kyRT_mD{tbV<R$=L(s{Lm*InY$qt9g!61gsqos|+O84@19jRaiGZT3=IyvUhf>*E4hhpe}Vegib6Q==D3(>KubZy|?|B0k!6AicBvd#N3xofQcg5;?u}<2|05VTsythsPm+vH=Li&kTjOq?v;IlP|fB`bX9e4>>92<lZNV#E}tS`&qBpINKb<%J|XQvRDBMLDu;XCa|2t!O+nt9Ww}93sxg?-%FOG%-3?~d;$)*S{#@aIzDZ8H3&^G*;|rVa1!``QrgA<$(Fm{40_z&>zN5xuSf*vIA#7<HuB+p~x)8(I`{c!8e{ksOP2B}Z(5ZTko|$G#pVvcG(ik$T6G}3X)*?~hyP-41S4;gZUbSTW0o}1!brFhvxYh|=DlC6g-wJNeF6^>e5?Lm!#x;z{)}c8fXHBM?ALs@4`%lKT1}@^3{Wv#%oP@E9dt}uvOOaIvK-;`w0u0bk&2cp!V)mAFksH5Vmx?I0AP9L`t_U<PMK7pBoc)H%49fH-1mi7&C6ee)YW<D%BQ#IEJD%Q1ybgbf8Ygm+Ft6v<H%yU{^DD2pQx_aKyhZ9-Hdo@+81q2oa+3})b74~cxUoxey3(hM0|7V$gA%uXoVLC|xs;L|>S#_^`Rmg*i19~+UshLG8uVp6-q#s^$>Vuj{oJQ+;K55+4NFltL|rsxq?wSP)@2ZQ1AIvsK0{T@!pzcXxnsuV*r{}R+IvbsLOf~7Ir$|Y-kJzmeUPo;c0tDjBRo<p=x|ZTP}0vj&{j^<k?f<c{lKLOL`4(m6`n1+@sS_xdgD$o773QG*XZ^PNvw>TwqWH^y@bsQ0k3OJZ;Q!hw*)t}dC?lKl1x$2+ZoCyP;MF2D_w)YqG2J(FjIm#MKMZgvnL8s<9vPK*rfWO6x$FJ+ieUv_5Q`DHSQGA?6i4Ovah5JkQewD)jysnao_S}y3>_PZ>JB)heuRF@{i}o6RW(Cu}im5*_>S5-k*c--K>SiGm7^m&Ipj>Xjv>qi5dOU*7IH<T^~@=KIoYRfoMI^P1&I996%c~?xJ}DhI0s%ncWA(Bx4qq1K~hIpzrX!QTz*RL;})_zd2}EQweX8@Iwxi1W6<;;VL-(2G|K_Sq`Q2V}^gYh<5xiyVsB;t)D5tBVljW0Y-?<qjo9Xk*_%V&0nXw+j0ak2t?O?4>6fm){zIWH+`bWh{A5H8Vn*R`XV%#QG9tj$USjxYOM_FPdqgzu;#bTq-ET+TO;+f3rR)2T~`wa*&jDSo1IVePkq~2FZDrwYyf39q`ormbo5==?WFrI&&B_Fyk`f*?Pd)66=Afd*&X+F*fF6$XJfJ8jtQw6B0G+p&*^%eJ^RzZYd&qMJ+PGg^0|brbYJ5r>mMiO@=)U=+M<SuO<K>0bEi1;U^4r{?Tj*6kMh;lSl~@Z4TdX~7fl}CSZ2opW13y^GQJcid3?VBqdIt415Lg3e=Ra&Osu~PaO)fD;9G|cD+?CL0k#-9@*BfgIFHi3)m{@Xy+0|E`rQ;-l+tFbUC}9b&k5^xj%%JY(f4ax3BlX6=CWJ|GW2lkiKUfI04+wl+eORwZ#UECKoyIbgCz7zE>O#Ri=<y8KrhJq6Hs25to9(`K>&KiUlGoDME2|PJ^a7|UO@o5K%j+@DcB6uu`LfJp$=pM)S0iQZ3kK+>+p>krnVUTtm#+_!GQB+!*DjXK#6v<&e;iA(9gzEOmwXSNQyT@XAH%8j^-}{*z~}J#-W>F4ip^8G)Y~4n_SKbv}~X%@4D)k*0;}k2{ICNq<5him~F%q%JtZ3f+vQ5Z>2&?LX)%ilK%ylEGvL7P(C<h-`sw};95K!i`TX##;xkW+;SJE6#c^aT>>`#2T{0~q-v2Y4eZ|+^)zc2s9gae#Iu69^B%1n@m76}CIhNOi6O|3$9?29IozUgepbOpD+}2(1liEfP}PkT$MHczGhOO)x6B%iG+`-9h!UMoeq{;UI|ZdDwHeiL6SMs^1$)g%StDK2&Jxrhenh3nQL{q&Q5nV>Zyq}0lEtNN{+W*1yUa1FBYGXankfMiV#b0OfJC~69-~Js-iVeg-mgRQ^lF>{Ui!=9kEK>!)aGN}B2q|+o0OzO2lql^qsx|&mX#hK9I--taCm^wak_50^V5Re>Z`08Gh#N)&QqLRZN*02o|io}v45@suSy0F&#Ls=v{}Bs&HL%4zwsSEb^&*z0WlVk8Ld?rYWlM>Yit%ovt$`SeDwtI`Jp$zFRpu&^PkmPVGw!OPD1jKMJqZv(`v)l$rT+KLH{Al^TYI4ilgxAoqeC&JYm1Vp(C}beZtCg5Y14jood(y^x-kDJ(>5GAx%pbk63vD5c3eO5f`rHuu=53;$5B;%=cud(8?BKFwI|~4jz2wl#|le5hvCr+Sp2Y=|#`%${!e*-{JDRM*>}Pv6E-EXl@gA+|gV6PX_-01gCUYL_Fty;N}aV9hg|rLkSW{!IStgpW8q&{_S^lB-C$ur!6v<aLgQhcY&s7zLe&bd5mRK0tf=YvP&lmO~bE7TzWe%5Na&cJ1f_*eGOMbwf^%ETIat;Q_h3yVMKW;BrQ%M3l<oKrf0YdHz9(8K5j@tR#tAQzF8wFF9f#$Y4%Kr-tPJ^X&dG#h$sPA^O4c%I~wHEQ%9r*KZ2$VrRb`er#IVx@)d0(k6mVSPv`|O|EYX8pUfc#vo{>Z&sL#pPccd!FWeVqH;x7Y{MvWZ&_?NPviQ}_U4*O`<{HAPO~tH4?Q(u40AC)xDd!rOl8WV4ya9RbZM-nXHSr4r=4c!=(ANl87O$TOT-`-7>DZtA;7P8>rw|Mv3l25hECG^;HNzwy%y{VW3j0Hs8u$M{Pp;xB60R%!b$cbvx0elzH$)#SPa|GEJxfypgfg>ONzxkpt5;lF4|i|6DJd8U)A-!(t8`qf2tLyiOv=0Fj-MK)QAkyq`!{Z0IzQb27z3Nuv@!9N-83l^_a(bpubj<>vi^LZQzu?NvqOR`COaZx#QUJxH;R->-1$9T%VxUp-;~nouBiJvSi8qJ<K<+n#)M4`;oW@2J2+Y_hsq3|*szS%S8Go##xfY13_*)mcTyvs#s@>Oa!e9kU)h4xc;BC>)4X;$z%vM3UhyCW8rkVxT59TT8An^XF+b_9a)EX`AQ7L*XqCMZPDdYpx+y>ZF_|J2hrq_eL01ZSZrJ6E?DM*x+5bSMBq|>yOi0jGVmve@_&4xYT?&;xWfzOoTyNh@4bYYT_vaf2&PN<yV@#&za1MpaB*tkjwMNtri5XNvSoj#&UnI{KtYAd|SOV1}>|YS%w~H<FfIn^xS=I7fYz8;<r~k(!i9$wh@r0Am^1JD`xGmP^U)Yb$l*)H3se0qrvE7R(5FxHLQM4nk=(RJ#wyuS4Dt}m=*(+|oF^A_2;L}E(5MzILdIyWJJ(k-)i{&;T&;IF$<p<Pkz&U|^>FoV@&D+e!!4+wXz5uC;^|f3M;5^lmtibcBCmtu3?0z@WUCSC3rs1IO!|yimXHH5e*yuztpb+O1MlJ}pPq?iuMlsoy-s)$ch>o=+fYwyC-8{b)HII-l=veDaJ~Ng{0&Kwmo9cR3w-`9F>1}D3#J5U?*|RCG8AixH*&jHg#{Uf2DTioTSYi-2ygkV5`V3niJOimJaJ<aa&Nw0_PYMLy1zK7xcUIBxkP5Sc)3Yq>Ka2%C9K2tlzOrx*4makv#Eb#uhrB1%rbJrpWIcQH3s5V)ob}k)&~9+@QnfQ;rUUtsb~fePHFE1+xoLr~_~w<LUr!-KG%_wH?_9bH)?5~N=Vx+hho-G)?I6{=$`h_KP`0nNT4t7=f)ha-bSzXA$XIKViEk=MP8;uDevIB5U%6pDsIR%UHZaAU?Ypl;7YL=IV7;4gj;g=aPXn3Rb3s6t46;Mi_AYP4SL@t&oad8B-<KpEWbFrPO~vduJC}}goJUiH1dNSM%6UqTFqM3M0!J2;Lwvl4l@7yDhFc_l{{t50F?ROq^fT9tu>p9oAxgkwnUFxibFLF_QGKo6nyG`XuT=OB^Y1BcEw&u54H&T;#SNls4S_b&iQ#^Yn_<>7H{c1gwqPO-dueKs#F4G8!P+=k-^_^tdEEM(&F(tR>sQDTY7+R{5xpzZU1iqFt}4n2>Rxy<xkt@Gm!%W3sHsrb>d(9g{(Y}#Vg)&@;#WLWPwgm;O4d7dYam)mE1JpNOlXCw3}wAbj-!20q{uGAOM1FuJ4!^Ga;0_sEv1JqPvkA(j=(>`3xx3<CO1XIdH_T35Tpal&lh<ry2&?wLfm@Sx>s@^d{g@yOdLW+wg~ts3de9n6!m1;E!6W<C@g2=Y3uR>$AWRx$aR*2uSaYIefDUGp|uPu39`6_NiIG20m+=|{d23^VsDOEifoo|x~+`vIYs(|n1ro<&s%B3TLHc}1Q~B&6cCyBd{>T&G|CYUQ<bfP1VS(tjh1ibP<R>!+*h|%sPb*g$LB3m;+pK|GRGtiI-Yjwa(l}aGp>)liN}u~fYAbJWzAdy%*@Chkud8ycwhUOI6`}7EOH}7`}^(P@iY&H41S=ZuRrgExlrH$EJTC@p-w#%lu#KSdh_el-rEMDuswQJp?_R01AQV4K8r+v{!~-|*U6jL+~WE9!pzk0%a0l$x2Ij`M_>nCLtvZu_kdeh41%vLsX`RC<59{!u_6-r=UJfjX4^EuX%3eivyz<P?#07NXg7b%(OVPi(-Y!<p$a%|F~SNOxVh*pAq|&jMN@0D)lW$!PL|Nn5kaJ;RhhLVLHH{UpeXfI9~dq~SgtegtQ?jm9G(8JmV7vkLr^I~w~F#5+(VZA?$J#f90H;64NO5-@p0FBV6#3*rHpMHX{#q9xxTu~nDo09I{`WLxGZo*9Q7(J9=d2?_*`bOzP%wPwpU{HX7j&Vtn$;jT)(AMC1ZAW^LR&MlX7b}u@&j(fe$0r!2DM5-Ipy*Ka{G(ORS?;)1EZvi5uxa4oPKlgWIylPg>QwTEq-d6P?(Z-T`t}4cD@9<%-Eq14nNIN{ji3GUROL;iU11C56&EQz2zVLE3%{%Z;phjGnFXzN52Azo7^$L&>ofq2AOZxM0mS4vq-d*;>2=Ka~O31_4NGbl5Vyj~>C*|3zxJyJYdjitD%cRDE7&(HcRG7xN%b1XIZMNwUDcFglU29_K1~d+@d0W&H3MR}oY49LO})CE41aUP)zqVANk&x6JVJmyW%9I0~r7RyTgPH13r%kXT=v#KmD0!(SoVx~PU(K&{NhvU1(Ml;Ux1I%Efk@2)zXc3DvjZk#qk!|iHKc?)$NcPKP~^$H}%9&|R$43hUQD6tgf*qcGgB{9^mef5*qMzztusdH2kI3dp94u1-l%Q5<VD-}FXQ_p=mC#Q-)`KV(LmyZ4tZ#0jI4Z+%c@MYjYsSc>60y<P#9?*`4qVS)($S>aVU0TNt-yo(Q2=f2kFVJFaz<W!W=6QXlGRFRHAX$QKTmH{wJMb^9vEKN5CJVPekR5^f)p7%q5b)?H@t2+B!-g~waZk5Pz>IrnR0DqWx=nE$Ii$uVCCVByo{hOYFReGm)~kA5h<KXvfAvK`$egZvFsocf=eHa4pB^_p$l5-SE!Q)>T9{6WKo_+#l-|#dezUp(leqKA_%|<ta2xVvDUp&_h2b0?rkW(4_PW)mN}y%$IV0vgRT^1j9@8PXvkca6;Z%=kWRY(H_y)@D{B1-BV_ZUnj?&b_RynPzU*L|KIc!Wer}5D-ao@mzKJn7Bun_0_X!#rE5?wLwz<X;ZJI_mifVKAI3=k}-I~0U>m5n;9q!+&WOgHm^u|)+bVKz344&pBdoQtqjLXu*e&)Xg`pU3f;<V&t@VUq?NG5eI0`_1^g-qf+F;PKdXf!*SA9kT8(ku<8_XLs6u$I>Ko&~)D%Dnl+4QyVEIv`@0y2eQ6$-$^2g0o1i5f9wPV6h;omYi(_tz0>pn0UTnMz;<6dr4KqN4i7WktgdF>F{qO2W6~UY-k%2<Djc@XD!PM$KwOh#_-SWqn-|{RZ-hS5k&zZ__n$9}@9a^>#h@=a%rGwdz#oLO%{uOykJ2Zif5Ejc<`X<MFc??HdpFmFx*GSwuGl8A&BD5etVHCtcS7o1k}Qpf2!>_^N`{{_d>=@)?WPe0%hz)`h@gpme~hp2U&-D}dNdY)EoCuX@eyQhNb0*L1f|=jC0RsC=}LfMvuaI%hhLYbyE?O2+7uon@5O*O7^%>8*os<b+7-Gk92Si)RfwE~4pp8S52iQMClobnKI#G6P5#mpVEq@r*oU!d=x2mRo1?0bYd@OPl>!J!ZG)eTL(sF3QWPp8iYoGCr|KQ%EJKG;%=Xr*nA8>w?4tr#QJMea_?M7*-U%&J=(d*PrPfk2(l#_$9j?f9Z>xCZuI$?-O?KVAn#<ZU4RF8|sGj1Je|usi^vsNkp=DoHS5?ewfpVGtaE{Q|i>bYdl|FqN9$F0B|GalEv`pK41c0CDKtQj1`tELuQRe9LZ3ad=R7`qA4^ZP5jnK|lrQRnb{Jrj)<4VY#AVwe<b9pzpFt9;gs^9=7pnL8bP87S>qA$<3M-&%EE01p1sy6~`SrDPHm}B`P=mQ7$*8JI3Gc2hS6@w}siI$tuh}OXxG4MB7`4VzAtHcOEpJ7O~2`SBzmO~*cC`oJCjs+bMS#fOz?LHO9B%~Qo1X4R7&#(iUua}AQVPG%v<{T2dC+@xI;sq-X<4$0eQ!duwR=9cfWzZ?qyBr@WZ0Fv>nqdbYC`y-%Y+*PEBYAI8sc>p5t&oZZ)GZ<ysKD1E^7=s6%V}UEy01s8#l}89TcIMMg9XXdZFXkAuhQjpU3*bMx6)6j{SB_BfTvGBF46BQ31{Iy;DSQ6k$@D$U_hl2ce2WVET}F#-ze&&6Q^(qbTr}|ouUt#xCZUR#J!xUgJW?_C2_iqxl|ctf+KFDzKA~PS#k{}Nm-NW(H+I1y|HWnk~NCW>vDZVw5aS54inuEJ2paS=5jV>O>y<-9J;QoF+cqJU<&Yq-55ZxWE;|JqF?Sri!m@iK?E7R1YrLVFLljPB%Y#W3%=U?Z$7jc)$U*&4^I&=?=cJqu`fHqE4QX_{$7#D*IWESSoPR#E3J6U0|Jp#Q<a<-O~9z~(%NC||0d8mQl1;r_Ng@FEYWl?j<xFDV|(FFC1=2&a!)W3gxDl}K-|KadipPchUpA;-+1jUq6Gg<mOxy*d6fpU9h&2tUXUF(_f*mj88-9IHW*F{?}{>C2p?THNsNM~>2cD#*$uSeoU>T=aUUu?x!nF7V(#e1uOt*1O42?{R-+@^F8wO2FXvz3_~PAi12yii0pi%3og!j(_P6c8aD5sCSeP|+RWnJ1(@TQ+B@7NPaC=|++`M&zH?jvE4W#jo6j79zAV~p<6kFQp5)q3Wm(ERePkB6Vgr!KS`+p7`AX!LWv1rdaS*<OHE-=#n_Ij%?>Uuvzw1d&>Q-6r9!&IlM*=;BmptciP>1JU9`3<X&qM;(Ydc_|Kd%Pbw*3n&bVZnmlFdr@AO!0k?Gui&PfmEHUSKB69E{bXt`I(>LoPZnSEFLrv*g$L?tz4#oX?>4bn${UPKSwp_@)xG@QN_w#Cw@G@g!(MRj>yroS4>BluH|jZCckqP=^wG<NSN{3R~%(-xa5U`t6-q(WrEfWjVv)HTNr7TTj#D-b?K3A{$?<MwaLh6J)DN&$G%hmuIE>*kl0+}iC=Lzw-3rmcj{2IkoDxN0(dk%EbSu)4(bj^Wn=ZA!6bz>^O#Y2T6)%^#4@NR?zg<Q;r!2{Ic`-jP=~ujJ~T?YhGb>wTEa7?y5EITThfredv>~BoRIzeyXp>kdn%ob`MI;>D(yThYbE}{#2irhU->!rmN>O$V-(ULsT??8_l50V_oF>!0-2*PeE3MqRe1jDlSq25@-*tPsq=;$GJU^^dn`rb>BBJ{dO@b61JzrgFm-}_vcIo4<OJFauAJnwUU8wX8#rUdx9>|$<i3^atJtcl26og}9|#J?+f2XKETOAI37p?a`UeTy-Jm3T@!C;a?&+u+d$+j2D8IQG>}%sAcf@4UND=`UfLE_qDGGWqCCjJtD%<<Zi5TiDtDE7Cv3OHa!e|73t1)L_GcZ>yzc!DD2v89>bMS9&%2H<HIm3u=wCTP)+26}wTTUy{m{JMARDnXOL)}@JFk!8bYX0T>y#C2jN<i1INH>7t8Ot<48WppEphndJ-_&{jzripLD3uYfDllt}+Xp<|A5Gk)GgrB7D~U;G#tD8&5V^}%r+aN!)^K|rCU!gF*4Ax4@%V!Ig*z2L;=R4i0v3xB7yeiA*H=ed^A$TsB}CX*MB&UyR^qvGY_}L0Pb}CVQSC}cN~x&cs*`*D_J073@;!#4@AA>Lr9ZWgE$JWtQ_h`W!_mk*d$NXD=}*8`nltM*5eKJbRm|kZ*hoASkOfgGZNJyA7982k79w7(UW#+dGluWa!l$*I_27Gop7~DCSxlVo{lR@G48OEIKAfQGFugh~{8>#Ji@e*_AT2%6wQe7_tDGw|OkHWSR`OrInK*(}1G{;1col)xAW-YiU%~62rX$(Ry3wU4NgLV8g}I3ujDBW<tEOS#LH%z<Gtpw}J!7hsdVvNuj`;(pc9|K9b<Emh7XRt+f%5$S!`+>9tINI2Hgor8aa`Q+#RV+`VIB@sotsVQ>2u;RTMXcWmKdrh>4}(khl=CZw8KRgogg^<8M5NdxZ@XwuDcYokEw`U6gqX-Az!nEl=yf8HJw=M2~;&++(03g1=|oRFLXMW4fqwD0EK<o=;!|3Ax}24aA}l)>h3Y^j$vau*jtqap_v7G<<|?ab79-h;ReKNesn`T47%$`EqznbyC{Y@VzaCqe_4S;a}t`I?$n>dI|zl<LEwf)-8<8#Z!`a6eFETn5lcYHQpKa%^@dqtSUSJV5r^>Ao=!9(|3&+6Z_wHRxQuEN&AVk&D=D}`-5jd!hTd00$f}6w_!x?@pv%Nl^q$wOaI44yg7_iPSJ6p_Hg~f+4$co<S-AkDWuR83X6%Oz7Y}G|71_Uv7g~5S3#;(!m0XP#I`7qbuR%hND$aA0Yzbh7_vYs~wRF<W2~kT`h5J@&y@!cfK@mK_xLn!j6O_OCFj>m!_o!}+tWP<Xh$--vyMkCKnb1*UynlvDH{$3cYa358xC`a3l%kIde4*78IKZ-tdI$VF=ecils=3C@J*#?awi3(McGzq=R+S&gK=G;UQ}i`XpJ>^JO;?%V$Rn}#X19Cjl9343AeQL+og^oV@LxwnK8wlnvdP8+pwVwk={@g3g6y9VP1%wf5Aqo1k4d%<=otOtm*aETg?dG1tG0|?*%d@cCs0r@yNTVIkLm<PCY%%zx(cJa$|+i}$ObUAXOBF-5sWvF)R!%mt$S$!p<vi4fOZwl%i9kDM2-N`?U*6}^_C}=kG@>SAYHkey<yZ(f;o-A`fWK3Ol%3Y{%E@at0Lr3k_S@&{A-B24wvHskq^uXk?K(Fxj~yXS4NPS`_7lv3Myslc$AYy>1Rxt4~GXdFJ>U9+ZL1V>IiL{s!DVvT%cWK%s``d{)!8q(vCfT*Y$or1UzJ4S#962A%>9O_pj-;*}S5Z?CDKD28jy-e;Z@I^KEl?5~buq1@XohdsZ(MGWJ$RBolpOABhlPrjDN2s4b|RrR#;bEI0(o5|Ok182LDiL)1Dp9jt946UC7-^LBktm?5L_9R9nHaI_@cIk}1b7`3f<69G8RM>wx^j(53LAQX`JW+dPW<#EC|+>fqzY!jLQx4x{|ME81oxkCLWm2dg4<A<YBTd$Dy+!i^tBbTPsog@1$zo`E(+xq5A3`&5EPiB+?lynkSf#_D#(=0%3pE3^Sl{lLQ=)wKi{(^7HrTs~prcsR6x=UWxwt}CZpQz{_pYdPC*vQ{Z+EkmPbR6qB#Hyul-gvyG#6wY&#+Ek5ge5&ew7{XkVJH3)7_<Z4<jvwQ0RxBvX|PcSHQz9X1N_l`Im@n-OXR>#xWm9}pBd<6j2eSu{FM?>E3S2I9rLi59!VViVa<0Q8D4C?*<iF_y^A*;$E35zSppU9Dh;pM8w8>8_)S`&X#K3AD6xcY+)|OnWk;gTQDpgZ7xOEQ(f>1#2jTj06wuP)KdbiY<TeUV$o?&1I&O2?N@GJHwt`u+k}l0b&lrP?)FZh%1a#`rW>CKV@07DH{o~9kNS|m{Ky1|laUxkK2aaq=S2Dd$=f+$tIwn=Z34-UA*RN1K$E8nmJFS<?lBYPe0O!z8Mt~>C`eKJbrIz`+pzteB-MaH+7pBSLSKiINT;gJ;BYXNk<Cbx+(fgnQLe*i#*f~{5HcwH?=c&<GigV3Zie4AX2AS*Xg@}t2PIedM1xyeEsmW#Z8yN8RMb8v4HNUUtNMjc4$lEnKt&hhRBX7<Kj@%59p#Ql1U5*rNR0hGW3M&Gg=^BI6DjyhU>jB-+Q@9ym3FS|?&yOGmbXYR41O{A%$>f`?C@a8VQu7r4A{;@-VP?XM2shyHRF8x=Dx8thttXydBwM2A$m~3nZ^$t%8m(~X17qqS{pCE0CNW?IPAA0<`Nf|U%P?Hlo%d=*vCaeg2B%tHqmKan#HD7l%k^8bDs+ru-Kr1RX(;@<)S_@tNW&x?!aRmX@9?G_h3o{nft@KpFWj;|IN3oJORn%IPR3q__{qtow31sz2n!$pcEwux?rgl-&pX!6r4X__OSDTV0CRw>RO_p6pLt}-u&JdObXJXj<>dAh%NLa6Npnn?Srt^_J~OaX%^G`*45L3aOu9#&IShB|QN(<#Zed~L)!Gf0_9lJ?o<XM#DcG1Vdva@F1mYSPuvMlXoyOA5%m53=7@)(CyUmycm8!5)%9%R0`Hi0jMr}eXRCmB!HgH!SaMoS28T;7)`Kjg$qm-aLma@C4+4P-S#;rs%d_jc_yBtgMP!n#D@^eVb$;_}2vuVEIQur)8#2^{X0G=OIG{5cTFqLm|f0GTwJ-Pa5<5t8f`2hUo;~|&xjU*dBv<qEWuY~h4?!XaO2&V7kFFx7xCuD|V!Jt~3!2}r$If(l7i81ZLB!~p04#0I*8<rwa&NQkU0x&UOg(9YTc9_P6g_T4b0(XT6@(Bb(qx-O3cnhn+!25}uzn#gs^o+8<U9`AZJ*LxTYtRq*0;=1OD}@@=BZ)Z@Aq{IjW@U6FJ(-aVx4{?_|Ku9BE4Q|P^YYHs?ytvQNH6t-Fzj|kMsd_}RrkqSCkq-6f|oN9*1QR7UZ{^hTA%~E5jj)7?`iKY--J)jC{y8bq%3XqF||O<bs60)i~lx(>Z#c9*GWi4v|>fWV5<5-9>t(tuay%*<p^RNSgV_ccOqt!#d-;ACx>=;x)L*6{p$-im*q}I;PjVYhP*oN0uoVJts3%R!ED6*&)zM(H$Yfm%expn+I$?4^1idEvtPGaHrGx)k9xnf2<C+NWVI3i_mSdh#o%`XMp#cgWu8`+qEGd(@e;0uy37}Y9$hq9>lCer3acUM_BkBN*|Y`J4Py3~Iuq|ybx*K)YG!VBi5nmnH94sb<<);*Bo*^i&IUU_;^SL{!dRq(xW6WVYo}2qcTzI|3~NhF83vS-j-0Zt3zn{=7Lnkoh$?l2yg;-IFltOcQ5rzIXsqWc#ld98Ue{>2g<hD6$b4GzTi>{X7BkO3;wup9VkQq#8Pt&|DNw7oQ1#h%Gw8U^Ph7!!CO+j{DPX7vaC&AU$^_nLwYf>$m~OlHZEgO^)RkD0HCb>Fe%V;b`P>;t8t0U%(rkjD3n!1V_Zd+JQW7PwM)gsnRgNK=W&xU~mE69u!aeFI%4Bx$wN*tMr3DU2K`SujRdh+hDi39i`5TWMse3pq_2V6UaQ{@y?wz-01eMa)n5qHTiyvFvb~A05CNH0<g~Vy&q^3zN;Qx<K8f8|k9FdRTVEx3qRnWyYFgV`_$SO&ieTYmp|N5O!;Qk{I&OQVvpt)pzrn~jm;qoI&#A2@<H%2o<utaFk3!EN}I}xu7)<8q&4LTgA(;47$LB822HY^rAH3r>Lq?^P}sq5v^$OcVP_Qiv;EJ&_2Hyhmdp_-k)-CfI4Ym4fbFGcxnfq^pIlmRZP5!1YQ7a7<A1LbnT=VRZqTS=k#A74{ol{5w(FhH6w4zow37jOf!a}*L{h223r?)rrU5JSAu;{-@Xy`T>rL=Du@n|Gj`)u_?OEm-aL3hwFD-Y8($!SDDr=SW-t6-0{CI0*sBrLlS$i%|x4Al19I<T+I{N0R!`lL|)Al8A2DK*KVldUQ;rrWEU9F6A)i><3^YU#3ZQ$jHY2JA`Lb)cNg?On*j42Gq*4@1T+WrQGCXhXJ~)Y)OkqxlMiOW}t)`+;Gxt947h3;vzQp>+Ljh^$+8_sB<0`K3giWS<>E<_5ODr;90YLzwT^li8E-%ZF@}Z&Z-?v9f;KU)kls7#%Q`sAU-RycZ<lNxzXndl>uISAat+H_!{Sk<qcS{|CsOKVQ&AY+D&U8mzqDP3369PFS!tNUF{vdD(*M%R*acGA#AqL{GEU~r@nK`|HH6f_=MQSqmZ8EM8fsd&ZZbV?p;PZ@*wji=FvB3|LQ}k4E8Dey`G1WLVTXa==s5=8S%>BI`LV$7<tvd&Yb&|(hM8|@PvxDn1UTT*TA*;il6|7z&UMTZ;#fYicR(-ph5B8HH{<O;zZpz<H>syE<#*H)8tn-KAj>D*9skIg4fDv;$8@&#mjzIB57w&R{lRL`kG2pUsS(m4nd79Y^U=j>2`f>Y>eFXJ?h`q=2itrRz;hiwj^+}EvR0hUDIi(ZyegQ-V*JrGAlctW89JeUcVY7=9kuM8%j1!bdAIxh8<uI^nC@YruXdl9779OT4cd-aMJ>yaK;3l&nxT8kU(~4^U_%MFfjqF;8V6OTpQFAp}7?rcGri~*II7r2>i5jp$^61JvnlSH;_HBxM#0mv}m(`MSw@aoj9oPfn-8bZ(%z`*VnwU2^rTZa8?L9GreOAa^YsLe9Js1OEX3iC~|UT9hF0PcZ%cpeIN>Nbe+@+OdRm|Ph2#WN&?Nvi2aDXaND3D(raX1jX*k9gr=@AXIPws-aWhigSy#o{Ri-#R?113*}Y@X^$UlnNf$km<}O?>(W`Fydpis7VV~ocgVy6v#1W4HqZI)d-4-z#FI~e*K#kY+^kkACrP9M@D?WmYRvA^0^lZLU-aqI%=28!Vgx7E~Wyc<f+$K84)4#OwtQ?NXZ7*8HwWNs==@vTR6U2=-X%_s@e)K~CKeAN#R$0SlVMu>MkP*en@HwdAR~+R++Px^z3G#7SVv_pWDetV(#=6VoXQkg@$g*3L-#2hTh?Ta$&i=k*-BsooDX>RC;Om{5v^N8H^d^r82dA_RjxUZm6PLZtBIYP5i()rG0Y%W}`jOf*7PR-6rLwrR)3d>%St556oqMPGrc2i2E_7hEFNlW%rk~?z64F$@vN%g2dNJ`xw>O7~*%@8(`eC$g47kblK3~-6-n1W4cIm_u<g(G3j!tdb%9TS|dePT`H#Kbc*iiG@lW9loeDfTNoGNoa7BE5c1y50}a({qByJ=a=#JOE9?q3O?J3!x$`wISeJ<&^=fe&9xv@xWH!cJsZA=s9P<S+qa`?j<(2rTZ{l#q0vMO8Z;dRA^FA=pO3$1ellWlbgC5wauNv&r+<QQ2V<=o*25-i5;jmZc{)RC~^WHEg~i8I)1flv2i`OHTdw-Xl8od@UBnLg(FnAwfw2lHCC`A7zL%_N_nX7-|5XoCdSLxnYizz)3SnIC~bhEq60k-Q`>$`RwE|DY&&>j|{cV4f+SS+V#QIj&vp1Q<Qfq;!aR8+KkYAAq47%$<P*J91E_~u0lQ9ejW?zFJ~zI)sg57?14Ck9RzN$5mpPSyeGo^zP4$-VCVWwD4K;gBDgPRdYS3kHvTlu;)LcOtRba}j%LT)Vf`P1z1hi9Hvc`Fbv?<-hjy1aM$Q1dNB(jj2ET?HQ@U$eu}19~Rtvo|!yNLtu`ykH)k-2ecarcY2$b{KWLV3#lX|!+l_G)6(xjp8oVHLkpl!_46#~mOx;+@ta_<@eo;6PGv_lNi26XFiUvA=>8g;>PCaGrdng%>ssOLFc*O<+IlPPO(2G`Iki&L;fGKmy8cAHmJcfH8KxM(aNaApU99Zb|1f>f6v1<b9B{eRvjrPt>usXNaC3#Avt?ilwGr@8>|@77?u@Cj`IE$gPu8y;=-MiZ(h?d=wSC|Mp$OdF4jDx)3y*0+E6VqVs6G&e>}aLawu=Y!N}_3GY+Nt;8S^1A9q`8q3zd$c}DxuFFSlN$DCkPFbb_5?wfZ5b|h0aCDTm>Gm6@w3298|nuTc&4EV7ygz@b+y35QL$q7i{!&kV1ux>TKO$218^?zbEjhV_Y^?xh960nR&C{>c2u|KzYWbXLG0wm&$w=eAzP*a=`B26&n|!WIFOS@C$V(s%v8%yPlWw<<p(-61m|60EA|Ww?e0A8WTuPMviA>(3v6`}?h(G-C+wc3aHPn>kAqY+r#rxOQa;0^&bzF*l%h#RW0G~iv-I-@k5+#6^{rGCB=tEl@xI=!Q>f%qrogqM_i&3zj8Z>`Ga{ANzRwbg8z@C`Vyx5(dq~2kU+<D9{H?rXQCi$eYzjxw?g`G5{Az`?2Pl;j?+1o8<L35yL@UJIIsM~$JB=;um0EE`RNZ@3Y04EU`y1GFN9N{BGA`N+Mh-pC9{Gq6ePhCEUOa&ykel<&X?Dl`DyNVh0OoKNNZ2FvodjYCfPbNWmOtf5kAs&EoE0P?@z+7ZJQYl&iIf^SHTwO-N3xaCR%7FGic4N^F<igoKwt!QIW7O&9Ujg"
REF = Fraction(10**30, 911028224077255711518281176868) - 1
def times_sum(P, i, rates):
 return lag_add(lag_mul_coord(P, i, rates[i]), lag_mul_coord(P, 2, rates[2]))
def divide_xz(P, rates):
 a, b, c = rates
 cur, ans = dict(P), {}
 for n in range(max(i for i, j, k in P), 0, -1):
  step = {(i-1,j,k): -2*a*v/i for (i,j,k),v in cur.items() if i == n and v}
  cur = lag_add(cur, times_sum(step, 0, rates), -1)
  ans.update(step)
 assert not cur and times_sum(ans, 0, rates) == P
 return ans
def flip(P):
 return {(j,i,k):v for (i,j,k),v in P.items()}
def correction():
 a, c, m, n, t, cap, shift = EXTRA
 assert a > 0 and c > 0
 rates = (Fraction(a), Fraction(a), Fraction(c))
 data = lzma.decompress(base64.b85decode(EXTRA_B85), format=lzma.FORMAT_RAW, filters=EF)
 idx = [(i,j,k) for i in range(m+1) for j in range(min(i,n)+1)
for k in range(t+1) if i+j+k <= cap]
 L = len(idx)
 assert len(data) == (L + 7) // 8 + 6 * L
 sbl = (L + 7) // 8
 G = {}
 for i, u in enumerate(idx):
  mag = 0
  for b in range(6):
   mag |= data[sbl + b * L + i] << (8 * b)
  G[u] = Fraction(-mag if (data[i >> 3] >> (i & 7)) & 1 else mag, 1 << shift)
 P = lag_scale(lag_add(G, flip(G)), Fraction(1,16))
 for i in (0,0,1,1):
  P = times_sum(P, i, rates)
 assert P == flip(P)
 M1, M2, M0 = apply_M_ops_lag_exact(P, *rates, 1+REF)
 assert M2 == flip(M1) and M0 == flip(M0)
 Q1 = divide_xz(M1, rates)
 Q = lag_scale(lag_add(lag_add(Q1, flip(Q1)), M0), Fraction(1,2))
 return rates, P, Q
def mixed(m, n, a, b):
 t = (b-a)/(a+b)
 u, v = t.numerator, t.denominator
 L = [[0]*(n+1) for _ in range(m+1)]
 for i in range(m+1):
  for j in range(n+1):
   L[i][j] = 1 if i+j == 0 else (
u*((L[i-1][j] if i else 0) - (L[i][j-1] if j else 0))
+ (v*v*L[i-1][j-1] if i and j else 0))
 powers = [v**i for i in range(m+n+1)]
 return ([[L[i][j]*powers[m+n-i-j] for j in range(n+1)] for i in range(m+1)],
1/((a+b)*powers[-1]))
def order(P):
 return tuple(map(max,zip(*P)))
def integerize(P):
 den = math.lcm(*(x.denominator for x in P.values()))
 return {u:x.numerator*(den//x.denominator) for u,x in P.items()}, den
def project(P, r, s, shape):
 d = order(P)
 values, den = integerize(P)
 mult = Fraction(1,den)
 for k in (0,1,2):
  M, z = mixed(shape[k],d[k],s[k],r[k])
  mult *= z
  lines = {}
  for u,val in values.items():
   key = u[:k]+u[k+1:]
   if key not in lines:
    lines[key] = [0]*(d[k]+1)
   lines[key][u[k]] = val
  values = {key[:k]+(i,)+key[k:]: math.sumprod(row,col)
for key,col in lines.items() for i,row in enumerate(M)}
 return values, mult
def pairing(J, U):
 p, factor = U
 H, D = integerize(J)
 return factor * sum(x*p[u] for u,x in H.items()) / D
def weighted(P, r):
 return lag_scale(times_sum(times_sum(P,0,r),1,r), 2)
def correction_terms(old):
 r, P, Q = correction()
 def same(A,B):
  AA, den = integerize(weighted(A,r))
  BB, db = integerize(B)
  return sum(x*AA.get(u,0) for u,x in BB.items())/(8*math.prod(r)*den*db)
 dv, de, df = same(P,P), same(P,Q), same(Q,Q)
 assert dv > 0 and df*dv >= de*de
 for w, s, W, J in old:
  bound = tuple(map(max,zip(order(W),order(J))))
  U = project(P,r,s,bound)
  dv += 2*w*pairing(W,U)
  de += 2*w*pairing(J,U)
  df += 2*w*pairing(J,project(Q,r,s,bound))
 old.append((1,r,weighted(P,r),weighted(Q,r)))
 return dv, de, df
def suggest(gram,linear):
 from decimal import Decimal, localcontext
 with localcontext() as ctx:
  ctx.prec=76
  def number(x):
   return Decimal(x.numerator)/Decimal(x.denominator)
  n=len(linear)
  a=[[number(z) for z in row]+[-number(b)] for row,b in zip(gram,linear)]
  for i in range(n):
   p=max(range(i,n),key=lambda j:abs(a[j][i]))
   a[i],a[p]=a[p],a[i]
   assert a[i][i]
   t=a[i][i]
   for j in range(i+1,n):
    c=a[j][i]/t
    for l in range(i+1,n+1): a[j][l]-=c*a[i][l]
  x=[Decimal(0)]*n
  for i in reversed(range(n)):
   x[i]=(a[i][-1]-sum(a[i][j]*x[j] for j in range(i+1,n)))/a[i][i]
  return [Fraction(round(t*(1<<164)),1<<164) for t in x]
def family(rates, degree):
 out=[]
 for i in range(degree+1):
  for j in range(min(i,degree-i)+1):
   for k in range(degree+1-i-j):
    G={(i,j,k):Fraction(1)}
    P=lag_add(G,flip(G))
    for u in (0,0,1,1):
     P=times_sum(P,u,rates)
    assert P==flip(P)
    M1,M2,M0=apply_M_ops_lag_exact(P,*rates,1+REF)
    assert M2==flip(M1) and M0==flip(M0)
    V=divide_xz(M1,rates)
    Q=lag_scale(lag_add(lag_add(V,flip(V)),M0),Fraction(1,2))
    out.append((P,Q))
 return out
def moments(old,rates,degree):
 assert rates[0]==rates[1] and min(rates)>0
 directions=family(rates,degree)
 n=len(directions)
 sz=tuple(max(order(p)[i] for pair in directions for p in pair) for i in range(3))
 lv,le,lf=([Fraction(0)]*n for _ in range(3))
 for w,s,W,J in old:
  V=project(W,s,rates,sz)
  E=project(J,s,rates,sz)
  for i,(p,q) in enumerate(directions):
   lv[i]+=w*pairing(p,V)
   le[i]+=w*pairing(p,E)
   lf[i]+=w*pairing(q,E)
 kid={}
 def pk(U):
  p,d=integerize(U)
  o={}
  for u,x in p.items():
   k=kid.get(u)
   if k is None:
    k=len(kid);kid[u]=k
   o[k]=x
  return o,d
 sc=Fraction(1,8*math.prod(rates))
 pv=[pk(p) for p,q in directions]
 qv=[pk(q) for p,q in directions]
 wp=[pk(weighted(p,rates)) for p,q in directions]
 wq=[pk(weighted(q,rates)) for p,q in directions]
 def idot(a1,b1):
  da,na=a1;db,nb=b1
  if len(da)>len(db):da,db=db,da
  s=0
  for k,v in da.items():
   w=db.get(k)
   if w is not None:s+=v*w
  return (s*sc)/(na*nb)
 Gv=[[None]*n for _ in range(n)]
 Ge=[[None]*n for _ in range(n)]
 Gf=[[None]*n for _ in range(n)]
 for i in range(n):
  wi=wp[i];zi=wq[i]
  for j in range(i,n):
   Gv[i][j]=Gv[j][i]=idot(pv[j],wi)
   Gf[i][j]=Gf[j][i]=idot(qv[j],zi)
   Ge[i][j]=idot(pv[j],zi)
   if j!=i:Ge[j][i]=idot(qv[j],wi)
 for g in (Gv,Ge,Gf):
  assert all(g[i][j]==g[j][i] for i in range(n) for j in range(i))
 return directions,(Gv,lv),(Ge,le),(Gf,lf)

def add_lin(old_extra,rates,sz,dirs,lv0,le0,lf0):
 # Compute each cross pairing only once; retain its signed components.
 lv,le,lf=list(lv0),list(le0),list(lf0)
 parts=[]
 for w,s,W,J in old_extra:
  V=project(W,s,rates,sz)
  E=project(J,s,rates,sz)
  v=[];e=[];f=[]
  for i,(p,q) in enumerate(dirs):
   v.append(w*pairing(p,V))
   e.append(w*pairing(p,E))
   f.append(w*pairing(q,E))
   lv[i]+=v[-1]
   le[i]+=e[-1]
   lf[i]+=f[-1]
  parts.append((v,e,f))
 return lv,le,lf,parts


def scalar_product(x,u):
 assert len(x)==len(u)
 return sum((a*b for a,b in zip(x,u)),Fraction(0))


def append_form(book,x,parts,initial,grams):
 # Store one triangular row, in order: reference, older directions, self.
 assert len(book)==len(parts)
 triplets=[]
 for three in [initial]+parts:
  triplets.append(tuple(scalar_product(x,a) for a in three))
 triplets.append(tuple(scalar_product(x,[scalar_product(row,x) for row in g]) for g in grams))
 assert all(isinstance(v,Fraction) for e in triplets for v in e)
 book.append([(v,REF*v-e,f-2*REF*e+REF**2*v) for v,e,f in triplets])


def joint(book,base,old,which):
 # Coordinate zero is fixed at one. Only its three diagonal entries
 # are bounds, independent of the iterates in the remaining columns.
 tri=[[base]]+book
 n=len(tri)
 assert n>=3 and all(len(row)==i+1 for i,row in enumerate(tri))
 matrices=[[[tri[max(i,j)][min(i,j)][k] for j in range(n)] for i in range(n)] for k in range(3)]
 V,M,R=matrices
 def evaluate(c):
  x=[Fraction(1)]+c
  values=tuple(scalar_product(x,[scalar_product(row,x) for row in A]) for A in matrices)
  v,m,r=values
  assert min(v,m,r)>0 and v*r>=m*m
  return values
 def score(y):
  v,m,r=y
  return m/(m+r) if which=='lower' else -v/(v+m)
 coeff=[Fraction(1)]*(n-1)
 best=evaluate(coeff)
 assert best==old
 for k in range(3):
  v,m,r=best
  # Minimize the numerator of the difference against the current
  # quotient. The Decimal solve is only a source of candidates.
  A,B,factor=(R,M,r/m) if which=='lower' else (V,M,v/m)
  C=[[a-factor*b for a,b in zip(row,row2)] for row,row2 in zip(A,B)]
  test=suggest([row[1:] for row in C[1:]],[row[0] for row in C[1:]])
  trial=evaluate(test)
  if score(trial)<=score(best):
   break
  best,coeff=trial,test
 assert score(best)>score(old)
 print("joint gain",which,n-1,float(score(best)-score(old)),file=sys.stderr,flush=True)
 # Compact witness for an independent, outward interval recombination.
 # Matrix entries are divided by the same positive base norm and floored.
 for i,row in enumerate(tri):
  table=[[int((x*(1<<384))//base[0]) for x in triplet] for triplet in row]
  print('pencil',which,i,json.dumps(table,separators=(',',':')),file=sys.stderr,flush=True)
 print('amplitudes',which,json.dumps([str(c) for c in coeff]),file=sys.stderr,flush=True)
 return best

def comb_pq(x,dirs):
 P={};Q={}
 for c,(p,q) in zip(x,dirs):
  if c:
   for u,val in p.items():P[u]=P.get(u,Fraction(0))+c*val
   for u,val in q.items():Q[u]=Q.get(u,Fraction(0))+c*val
 P={u:val for u,val in P.items() if val}
 Q={u:val for u,val in Q.items() if val}
 assert P==flip(P) and Q==flip(Q)
 return P,Q
def eval_d(A,u,x):
 return sum(c*(2*b+sum(y*z for y,z in zip(row,x))) for c,b,row in zip(x,u,A))
def refine(old,base,trials):
 v0,m0,R0=base
 assert min(v0,m0,R0)>0 and v0*R0>=m0*m0
 vL,mL,rL=v0,m0,R0
 vH,mH,rH=v0,m0,R0
 exL=[];exH=[]
 bookL=[];bookH=[]
 cache={}
 for t,(a,b,degree) in enumerate(trials):
  rates=(Fraction(a),Fraction(a),Fraction(b))
  if rates in cache:
   deg0,full=cache[rates]
   assert degree <= deg0
   def indices(k):
    return [(i,j,h) for i in range(k+1) for j in range(min(i,k-i)+1) for h in range(k+1-i-j)]
   lookup={u:i for i,u in enumerate(indices(deg0))}
   ids=[lookup[u] for u in indices(degree)]
   dirs0,*blocks=full
   dirs=[dirs0[i] for i in ids]
   assert dirs==family(rates,degree)
   def subset(block):
    a,b=block
    return [[a[i][j] for j in ids] for i in ids],[b[i] for i in ids]
   (Gv,lv0),(Ge,le0),(Gf,lf0)=map(subset,blocks)
  else:
   full=moments(old,rates,degree)
   dirs,(Gv,lv0),(Ge,le0),(Gf,lf0)=full
   if (a,b)==(365,800):cache[rates]=(degree,full)
  sz=tuple(max(order(p)[i] for pair in dirs for p in pair) for i in range(3))
  lvL,leL,lfL,partsL=add_lin(exL,rates,sz,dirs,lv0,le0,lf0)
  low_m=[[z-REF*y for z,y in zip(row,g)] for row,g in zip(Gf,Ge)]
  low_l=[z-REF*y for z,y in zip(lfL,leL)]
  xL=suggest(low_m,low_l)
  dv=eval_d(Gv,lvL,xL);de=eval_d(Ge,leL,xL);df=eval_d(Gf,lfL,xL)
  nv=vL+dv;nm=mL+REF*dv-de;nr=rL+df-2*REF*de+REF**2*dv
  assert min(nv,nm,nr)>0 and nv*nr>=nm*nm
  if nm/(nm+nr)>mL/(mL+rL):
   print("lo",t,len(xL),float(nm/(nm+nr)-m0/(m0+R0)),file=sys.stderr,flush=True)
   vL,mL,rL=nv,nm,nr
   append_form(bookL,xL,partsL,(lv0,le0,lf0),(Gv,Ge,Gf))
   P,Q=comb_pq(xL,dirs)
   exL.append((1,rates,weighted(P,rates),weighted(Q,rates)))
  lvH,leH,lfH,partsH=add_lin(exH,rates,sz,dirs,lv0,le0,lf0)
  xH=suggest(Ge,leH)
  dv=eval_d(Gv,lvH,xH);de=eval_d(Ge,leH,xH);df=eval_d(Gf,lfH,xH)
  nv=vH+dv;nm=mH+REF*dv-de;nr=rH+df-2*REF*de+REF**2*dv
  assert min(nv,nm,nr)>0 and nv*nr>=nm*nm
  if nv/(nv+nm)<vH/(vH+mH):
   print("hi",t,len(xH),float(v0/(v0+m0)-nv/(nv+nm)),file=sys.stderr,flush=True)
   vH,mH,rH=nv,nm,nr
   append_form(bookH,xH,partsH,(lv0,le0,lf0),(Gv,Ge,Gf))
   P,Q=comb_pq(xH,dirs)
   exH.append((1,rates,weighted(P,rates),weighted(Q,rates)))
 old_lo=mL/(mL+rL);old_hi=vH/(vH+mH)
 vL,mL,rL=joint(bookL,base,(vL,mL,rL),'lower')
 vH,mH,rH=joint(bookH,base,(vH,mH,rH),'upper')
 best_lo=mL/(mL+rL);best_hi=vH/(vH+mH)
 assert old_lo<best_lo<best_hi<old_hi
 assert best_lo<best_hi
 return best_lo,best_hi,(mL,rL),(vH,mH)
def main():
 if not __debug__:
  raise RuntimeError("assertions required")
 run_self_tests()
 print("basic tests passed",file=sys.stderr,flush=True)
 trans = lzma.decompress(base64.b85decode(COEFFS_B85.encode("ascii")), format=lzma.FORMAT_RAW, filters=CF)
 assert len(trans) == N_COEFFS * NBYTES, "Coefficient payload length mismatch"
 coeffs = [
int.from_bytes(bytes(trans[b * N_COEFFS + idx] for b in range(NBYTES)), "big", signed=True)
for idx in range(N_COEFFS)
]
 basis_pos = 0
 blocks = []
 assert len(SHIFT_C) == len(SECTORS)
 for (an, bn, cn, om, sym_ab), bits in zip(SECTORS, SHIFT_C):
  assert an > 0 and bn > 0 and cn > 0, "Exponents must be strictly positive"
  a, b, c = Fraction(an, 20000), Fraction(bn, 20000), Fraction(cn, 20000)
  P_sec = {}
  for i in range(om + 1):
   for j in range(om - i + 1):
    if sym_ab and i > j:
     continue
    for k in range(om - i - j + 1):
     cv = coeffs[basis_pos]
     basis_pos += 1
     if cv != 0:
      P_sec[(i, j, k)] = Fraction(cv, 1 << bits)
  if sym_ab:
   assert an == bn, "Symmetric sector must have a == b"
   P_sym = {}
   for (i, j, k), v in P_sec.items():
    P_sym[(i, j, k)] = P_sym.get((i, j, k), Fraction(0)) + v
    P_sym[(j, i, k)] = P_sym.get((j, i, k), Fraction(0)) + v
   P_sym = {k: v for k, v in P_sym.items() if v != 0}
   blocks.append((a, b, c, om, P_sym, len(blocks)))
  else:
   P_ex = {(j, i, k): v for (i, j, k), v in P_sec.items()}
   idx = len(blocks)
   blocks.append((a, b, c, om, P_sec, idx + 1))
   blocks.append((b, a, c, om, P_ex, idx))
 assert basis_pos == N_COEFFS, "Basis coefficient count mismatch"
 NB = len(blocks)
 bdata, old = [], []
 for a, b, c, D, P_lag, dual in blocks:
  M1_l, M2_l, M0_l = apply_M_ops_lag_exact(P_lag, a, b, c, Fraction(1))
  if a <= b:
   rates = (a,b,c)
   W = weighted(P_lag,rates)
   J = lag_add(times_sum(M1_l,1,rates), times_sum(M2_l,0,rates))
   J = lag_add(J, times_sum(times_sum(M0_l,0,rates),1,rates))
   J = lag_add(J, W, REF)
   assert a != b or (W == flip(W) and J == flip(J))
   old.append((1 if a == b else 2, rates,W,J))
  P_arr = frac_poly_to_lag_arr(P_lag, D, BITS_I0)
  M1_arr = frac_poly_to_lag_arr(M1_l, D + 2, BITS_I0)
  M2_arr = frac_poly_to_lag_arr(M2_l, D + 2, BITS_I0)
  M0_arr = frac_poly_to_lag_arr(M0_l, D + 1, BITS_I0)
  M1_mix_d = lag_to_mixed_xz_exact(M1_l, D + 2)
  DM1 = D + 2
  M1_mix = [[[0] * (DM1 - j - p + 1) for p in range(DM1 - j + 1)] for j in range(DM1 + 1)]
  for (j, p, r), v in M1_mix_d.items():
   q, rem = divmod(v.numerator << BITS_K0, v.denominator)
   M1_mix[j][p][r] = q + (1 if 2 * rem >= v.denominator else 0)
  bdata.append((a, b, c, D, dual, P_arr, M1_arr, M2_arr, M0_arr, M1_mix))
 print("base blocks built",file=sys.stderr,flush=True)
 V_iv = (0, 0)
 AV_iv = (0, 0)
 Rpoly_iv = (0, 0)
 seen = set()
 for b1 in range(NB):
  for b2 in range(b1, NB):
   d1, d2 = bdata[b1][4], bdata[b2][4]
   key = (b1, b2)
   dkey = (min(d1, d2), max(d1, d2))
   if key in seen:
    continue
   seen.add(key)
   seen.add(dkey)
   w_dual = 1 if key == dkey else 2
   w_ord = 1 if b1 == b2 else 2
   a1, b1v, c1, D1 = bdata[b1][:4]
   a2, b2v, c2, D2 = bdata[b2][:4]
   A, B, C = a1 + a2, b1v + b2v, c1 + c2
   invABC = Fraction(1) / (A * B * C)
   if b1 == b2:
    P1 = (lag_identity_3d(bdata[b1][5][0], D1), bdata[b1][5][1])
    M1_1 = (lag_identity_3d(bdata[b1][6][0], D1 + 2), bdata[b1][6][1])
    M2_1 = (lag_identity_3d(bdata[b1][7][0], D1 + 2), bdata[b1][7][1])
    M0_1 = (lag_identity_3d(bdata[b1][8][0], D1 + 1), bdata[b1][8][1])
    P2, M1_2, M2_2, M0_2 = P1, M1_1, M2_1, M0_1
   else:
    Tx1 = make_T_rigorous(D1 + 2, 2 * a1 / A, BITS_I0)
    Ty1 = make_T_rigorous(D1 + 2, 2 * b1v / B, BITS_I0)
    Tz1 = make_T_rigorous(D1 + 2, 2 * c1 / C, BITS_I0)
    Tx2 = make_T_rigorous(D2 + 2, 2 * a2 / A, BITS_I0)
    Ty2 = make_T_rigorous(D2 + 2, 2 * b2v / B, BITS_I0)
    Tz2 = make_T_rigorous(D2 + 2, 2 * c2 / C, BITS_I0)
    P1 = transform_3d_lag_rigorous(bdata[b1][5][0], D1, bdata[b1][5][1], bdata[b1][5][2], Tx1, Ty1, Tz1, BITS_I0)
    M1_1 = transform_3d_lag_rigorous(bdata[b1][6][0], D1 + 2, bdata[b1][6][1], bdata[b1][6][2], Tx1, Ty1, Tz1, BITS_I0)
    M2_1 = transform_3d_lag_rigorous(bdata[b1][7][0], D1 + 2, bdata[b1][7][1], bdata[b1][7][2], Tx1, Ty1, Tz1, BITS_I0)
    M0_1 = transform_3d_lag_rigorous(bdata[b1][8][0], D1 + 1, bdata[b1][8][1], bdata[b1][8][2], Tx1, Ty1, Tz1, BITS_I0)
    P2 = transform_3d_lag_rigorous(bdata[b2][5][0], D2, bdata[b2][5][1], bdata[b2][5][2], Tx2, Ty2, Tz2, BITS_I0)
    M1_2 = transform_3d_lag_rigorous(bdata[b2][6][0], D2 + 2, bdata[b2][6][1], bdata[b2][6][2], Tx2, Ty2, Tz2, BITS_I0)
    M2_2 = transform_3d_lag_rigorous(bdata[b2][7][0], D2 + 2, bdata[b2][7][1], bdata[b2][7][2], Tx2, Ty2, Tz2, BITS_I0)
    M0_2 = transform_3d_lag_rigorous(bdata[b2][8][0], D2 + 1, bdata[b2][8][1], bdata[b2][8][2], Tx2, Ty2, Tz2, BITS_I0)
   mAC, mBC = min(A, C), min(B, C)
   sA_13, sC_13 = mAC / A, mAC / C
   sB_23, sC_23 = mBC / B, mBC / C
   P1_w13 = lag_mul_xyz_rigorous(P1[0], D1, P1[1], sA_13, Fraction(0), sC_13, BITS_I0)
   P1_w23 = lag_mul_xyz_rigorous(P1[0], D1, P1[1], Fraction(0), sB_23, sC_23, BITS_I0)
   M01_w13 = lag_mul_xyz_rigorous(M0_1[0], D1 + 1, M0_1[1], sA_13, Fraction(0), sC_13, BITS_I0)
   M01_w23 = lag_mul_xyz_rigorous(M0_1[0], D1 + 1, M0_1[1], Fraction(0), sB_23, sC_23, BITS_I0)
   if b1 == b2:
    P2_w13, P2_w23, M02_w13, M02_w23 = P1_w13, P1_w23, M01_w13, M01_w23
   else:
    P2_w13 = lag_mul_xyz_rigorous(P2[0], D2, P2[1], sA_13, Fraction(0), sC_13, BITS_I0)
    P2_w23 = lag_mul_xyz_rigorous(P2[0], D2, P2[1], Fraction(0), sB_23, sC_23, BITS_I0)
    M02_w13 = lag_mul_xyz_rigorous(M0_2[0], D2 + 1, M0_2[1], sA_13, Fraction(0), sC_13, BITS_I0)
    M02_w23 = lag_mul_xyz_rigorous(M0_2[0], D2 + 1, M0_2[1], Fraction(0), sB_23, sC_23, BITS_I0)
   v_dot = lag_dot_rigorous(P1_w13[0], D1 + 1, P1_w13[1], P2_w23[0], D2 + 1, P2_w23[1], BITS_I0)
   V_iv = iv_add(V_iv, iv_scale_frac(v_dot, Fraction(2 * w_dual * w_ord) * invABC / (mAC * mBC)))
   def av_dir(Pa_w23, Pa_w13, Da, M1b, M2b, M0b_w23, Db):
    t1 = iv_scale_frac(lag_dot_rigorous(Pa_w23[0], Da + 1, Pa_w23[1], M1b[0], Db + 2, M1b[1], BITS_I0), invABC / mBC)
    t2 = iv_scale_frac(lag_dot_rigorous(Pa_w13[0], Da + 1, Pa_w13[1], M2b[0], Db + 2, M2b[1], BITS_I0), invABC / mAC)
    t3 = iv_scale_frac(lag_dot_rigorous(Pa_w13[0], Da + 1, Pa_w13[1], M0b_w23[0], Db + 2, M0b_w23[1], BITS_I0), invABC / (mAC * mBC))
    return iv_add(iv_add(t1, t2), t3)
   av_c = av_dir(P1_w23, P1_w13, D1, M1_2, M2_2, M02_w23, D2)
   if b1 != b2:
    av_c = iv_add(av_c, av_dir(P2_w23, P2_w13, D2, M1_1, M2_1, M01_w23, D1))
   AV_iv = iv_add(AV_iv, iv_scale_frac(av_c, Fraction(w_dual)))
   def rp_dir(M1a, M0a_w23, M0a_w13, Da, M1b, M2b, Db):
    t1 = iv_scale_frac(lag_dot_rigorous(M1a[0], Da + 2, M1a[1], M2b[0], Db + 2, M2b[1], BITS_I0), invABC)
    t2 = iv_scale_frac(lag_dot_rigorous(M0a_w23[0], Da + 2, M0a_w23[1], M1b[0], Db + 2, M1b[1], BITS_I0), invABC / mBC)
    t3 = iv_scale_frac(lag_dot_rigorous(M0a_w13[0], Da + 2, M0a_w13[1], M2b[0], Db + 2, M2b[1], BITS_I0), invABC / mAC)
    return iv_add(iv_add(t1, t2), t3)
   rp_c = rp_dir(M1_1, M01_w23, M01_w13, D1, M1_2, M2_2, D2)
   if b1 != b2:
    rp_c = iv_add(rp_c, rp_dir(M1_2, M02_w23, M02_w13, D2, M1_1, M2_1, D1))
   t4 = iv_scale_frac(
lag_dot_rigorous(M01_w13[0], D1 + 2, M01_w13[1], M02_w23[0], D2 + 2, M02_w23[1], BITS_I0),
Fraction(w_ord, 2) * invABC / (mAC * mBC),
)
   Rpoly_iv = iv_add(Rpoly_iv, iv_scale_frac(iv_add(rp_c, t4), Fraction(w_dual)))
 K0_iv = (0, 0)
 K_cache = {}
 for b1 in range(NB):
  a1, b1v, c1, D1 = bdata[b1][:4]
  for b2 in range(b1, NB):
   a2, b2v, c2, D2 = bdata[b2][:4]
   w = 1 if b1 == b2 else 2
   A, C = a1 + a2, c1 + c2
   Pmax = D1 + D2 + 5
   ckey = (A, C)
   if ckey not in K_cache or len(K_cache[ckey][0]) <= Pmax:
    K_cache[ckey] = build_K_table_dimless(Pmax, A, C)
   K_mid, K_rad = K_cache[ckey]
   k_iv = eval_K0_pair_rigorous(
bdata[b1][9], D1 + 2, a1, b1v, c1,
bdata[b2][9], D2 + 2, a2, b2v, c2,
K_mid, K_rad, same_block=(b1 == b2),
)
   K0_iv = iv_add(K0_iv, (k_iv[0] * w, k_iv[1] * w))
 V_lo, V_hi = Fraction(V_iv[0], ONE_I0), Fraction(V_iv[1], ONE_I0)
 AV_lo, AV_hi = Fraction(AV_iv[0], ONE_I0), Fraction(AV_iv[1], ONE_I0)
 R_lo = Fraction(Rpoly_iv[0], ONE_I0) + Fraction(K0_iv[0], ONE_K0)
 R_hi = Fraction(Rpoly_iv[1], ONE_I0) + Fraction(K0_iv[1], ONE_K0)
 print("base integrals complete",file=sys.stderr,flush=True)
 dv, de, df = correction_terms(old)
 print("packed correction complete",file=sys.stderr,flush=True)
 dav = de - REF*dv
 dr = df - 2*REF*de + REF**2*dv
 V_lo, V_hi = V_lo+dv, V_hi+dv
 AV_lo, AV_hi = AV_lo+dav, AV_hi+dav
 R_lo, R_hi = R_lo+dr, R_hi+dr
 assert V_lo > 0, "V_norm lower bound must be positive"
 M1_lo, M1_hi = -AV_hi, -AV_lo
 assert M1_lo > 0, "M1 = -<psi|A+V|psi> lower bound must be positive"
 assert R_lo >= 0, "Weighted residual R_num lower bound must be nonnegative"
 lam_RR_lo = Fraction(1) + M1_lo / V_hi
 lam_LM_hi = Fraction(1) + R_hi / M1_lo
 assert lam_RR_lo > Fraction(1) and lam_LM_hi >= lam_RR_lo
 Z_lo_exact = Fraction(1) / lam_LM_hi
 Z_hi_exact = Fraction(1) / lam_RR_lo
 trials=[[365,800,14],[2400,4800,14],[1050,2100,10],[7000,14000,10],[16000,32000,8],[365,800,12]]
 Z_lo_exact,Z_hi_exact,(mL,rL),(vH,mH)=refine(old,(V_hi,M1_lo,R_hi),trials)
 DEC = 44
 SCALE10 = 10 ** DEC
 lo_int = (Z_lo_exact.numerator * SCALE10) // Z_lo_exact.denominator
 hi_int = ceil_div(Z_hi_exact.numerator * SCALE10, Z_hi_exact.denominator)
 assert 0 < lo_int < hi_int < SCALE10
 lo_str = f"0.{lo_int:0{DEC}d}"
 hi_str = f"0.{hi_int:0{DEC}d}"
 assert Fraction(lo_str) <= Z_lo_exact and Z_hi_exact <= Fraction(hi_str)
 assert (1/Fraction(hi_str)-1)*vH < mH
 assert (1/Fraction(lo_str)-1)*mL >= rL
 assert Fraction(lo_str)>Fraction("0.91102822407725571151828070458080721223504369")
 assert Fraction(hi_str)<Fraction("0.91102822407725571151828117678074807993135629")
 print(json.dumps({"interval": [lo_str, hi_str]}))
if __name__ == "__main__":
 main()
