# SPDX-License-Identifier: Apache-2.0
# Modified by retiredrats with Codex from Alex-Bouchet #399103,
# 9f9b058433a259b1a1c923e1db1cc82b176bc558. The new certificate
# allocates credits on complete six-side contact profiles.
"""Contact-conditioned comparison for the kagome bond threshold.

Preceding version for Alex-Bouchet, derived from pavel-voronin, PR #381660 (Apache-2.0),
including its lower witness, with the planar reduction proposed by
sturdy4days in desk note #3220076. This version computes class-dependent
positive credits and negative caps on every fifth-degree control.
The local test is now degree eight. Only the new lower bound is checked.

Modified for green87945 from magnusbjorklof's PR #324834 at
cf6062b08883cb11f46f501d07949b19af334e3b. Changes include conditional
caps for six contact types, absolute side prices, two transport speeds,
new seam coefficients and pruning of the Bell transforms.
Adapted by magnusbjorklof from rongou #295763 at
0d42deefa05e730c7019be72217b50435fce6eaf, Apache-2.0.
Split the path at its midpoint, refit side allowances and path speeds,
and compare time-varying caps and costs using degree-seven products.

Adapted by rongou from darbybailey #295708 at c162f2626ca091e2ac7fb6a41f1c63873cb1e720
and nikcron #266248 at 57a30ce5c3bb0a534fe17a813baa8b6cbd384bc2, Apache-2.0.
The disk, gates and signed strips build on #249651, #251599, #261239 and #262943.
Changes include a cubic path, quadratic seam operators, variable one-side
ratios and degree-five bounds on the pointwise minimum of signed measures.
See README.md for derivations, prior contributions and error bounds.
"""

import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import comb, factorial, lcm

import numpy as np


def require(condition, explanation):
  if not condition:
    raise ArithmeticError(explanation)


def log(*args):
  print(*args, flush=True)


@cache
def planar(k):
  """Restricted-growth labels, with only still visible blocks reusable."""
  out = []

  def step(state, visible):
    if len(state) == k:
      out.append(state)
      return
    for i, label in enumerate(visible):
      step(state + (label,), visible[: i + 1])
    new = max(state, default=-1) + 1
    step(state + (new,), visible + (new,))

  step((), ())
  require(len(out) == comb(2 * k, k) // (k + 1), "Catalan count")
  return out


def normalize(row):
  d = {}
  return tuple(d.setdefault(x, len(d)) for x in row)


def opposite(row):
  """Dual labels at gaps just following the primal pins."""
  # The number of occurrences of each block to the left of the gap,
  # modulo the block size, is the same at two gaps iff no block separates them.
  blocks = range(max(row) + 1)
  return normalize(
    tuple(row[: i + 1].count(b) % row.count(b) for b in blocks)
    for i in range(len(row))
  )


def links(site):
  x, y, color = site
  d = 2 * color - 1
  return ((x, y, 1 - color), (x + d, y, 1 - color), (x, y + d, 1 - color))


def pos(site):
  x, y, color = site
  return (6 * x + 3 * y + 3 * color, 3 * y + color)


def residue(site):
  x, y, color = site
  return (x - 2 * (y // 2)) % 6, y % 2, color


def primitive(p):
  x, y = p
  j, s = divmod(y - 1, 3)
  i, r = divmod(x - 3 * j - 3, 6)
  require(s == r == 0, "missing white site")
  return (i, j, 1)


def tile_hexagon(site):
  x, y = pos(site)
  # Alternating primal and dual pins, counterclockwise.
  return [
    (x + 3, y + 1),
    (x, y + 2),
    (x - 3, y + 1),
    (x - 3, y - 1),
    (x, y - 2),
    (x + 3, y - 1),
  ]


def diagram():
  hexagon = ((0, 0, 0), (0, 0, 1), (1, 0, 0), (1, -1, 1), (1, -1, 0), (0, -1, 1))
  cells = {
    (x + a, y + b, c)
    for x, y, c in hexagon
    for a, b in product(range(-1, 2), repeat=2)
    if abs(a + b) < 2
  }
  require(len(cells) == len(set(map(residue, cells))) == 24, "period")
  black = sorted(v for v in cells if v[2] == 0)
  white = sorted(cells - set(black))
  boundary = {(v, w) for v in cells for w in links(v) if w not in cells}
  start = min(
    boundary, key=lambda e: tuple(sum(pos(z)[i] for z in e) for i in (1, 0))
  )
  a, b = start[::-1]
  seen = set()
  stubs = []
  while (a, b) not in seen:
    seen.add((a, b))
    if b in cells:
      neighbors = links(b)
      a, b = b, neighbors[(neighbors.index(a) + 1) % 3]
    else:
      stubs.append((a, b))
      a, b = b, a
  require(
    (a, b) == start[::-1] and set(stubs) == boundary and len(stubs) == 12,
    "outer face",
  )
  edges = {frozenset(e): i for i, e in enumerate(stubs)}
  for v in black:
    for w in links(v):
      edges.setdefault(frozenset((v, w)), len(edges))
  require(len(edges) == 42, "number of kagome sites")
  factors = [
    (tuple(edges[frozenset((v, w))] for w in links(v)), 0) for v in sorted(cells)
  ]
  white_pins = {v: i for i, (v, w) in enumerate(stubs) if v in white}
  require(len(white_pins) == 6, "white seam count")
  mates = []
  for v, w in stubs:
    # A reversed boundary edge in a period translate of this same disk.
    hits = []
    for j, (a, b) in enumerate(stubs):
      if residue(a) != residue(w):
        continue
      shift = tuple(x - y for x, y in zip(w, a))
      if shift == tuple(x - y for x, y in zip(v, b)):
        hits.append((j, shift[:2]))
    require(len(hits) == 1, "stub matching")
    mates.append(hits[0])
  require(
    [j for j, _ in mates] == [5, 8, 7, 10, 9, 0, 11, 2, 1, 4, 3, 6],
    "paired terminals",
  )
  require(len({t for j, t in mates}) == 6, "six neighbors")
  for n, (i, j) in enumerate(SIDES):
    require(mates[i][1] == mates[j][1], "common neighbor")
    require((mates[j][0], mates[i][0]) == SIDES[(n + 3) % 6], "side reversal")
  require(
    [mates[i][1] for i, j in SIDES]
    == [(4, -2), (2, 2), (-2, 4), (-4, 2), (-2, -2), (2, -4)],
    "disk array",
  )
  return black, white, stubs, white_pins, mates, factors


SIDES = [(i, (i + 1) % 12) for i in range(1, 12, 2)]


def dual_permutation(c, shift_x):
  """The half-turn must map all pins to gaps in a common period translate."""
  k = len(c) // 2
  require(k % 2 == 1, "odd number of corners")
  sums = {(a + x, b + y) for (a, b), (x, y) in zip(c, c[k:] + c[:k])}
  require(len(sums) == 1, "half-turn")
  ((x, y),) = sums
  require(y % 6 == 0 and (x - shift_x - 18 * (y // 6)) % 36 == 0, "dual period")
  shift = (k + 1) // 2
  state_id = {a: i for i, a in enumerate(planar(k))}

  def turn(a):
    return normalize(a[-shift:] + a[:-shift])

  perm = [state_id[turn(opposite(a))] for a in planar(k)]
  require(sorted(perm) == list(range(len(state_id))), "dual bijection")
  return perm


# In the lexicographic numbering of the 12 black centers, combine
# whole hexagons and read the outer cycle, discarding interior sites.

PATTERNS = {
  "eleven": (6, [[0, 1, 2, 3, 4, 6, 7, 8, 10, 11], [5, 9]]),
}


def perimeter(black, group):
  edges = set()
  for i in group:
    h = tile_hexagon(black[i])
    for a, b in zip(h, h[1:] + h[:1]):
      if (b, a) in edges:
        edges.remove((b, a))
      else:
        require((a, b) not in edges, "overlap")
        edges.add((a, b))
  link = dict(edges)
  require(len(link) == len(edges), "simple boundary")
  start = min(p for p in link if p[1] % 3 == 1)
  out = []
  v = start
  while v in link:
    out.append(v)
    v = link.pop(v)
  require(not link and v == start and len(out) % 2 == 0, "one boundary")
  require(all((y % 3) == (1 + i % 2) for i, (x, y) in enumerate(out)), "alternation")
  return out


def polygons(pattern, black, white, stubs, white_pins, mates):
  shift_x, groups = PATTERNS[pattern]
  require(sorted(i for g in groups for i in g) == list(range(12)), "grouping")
  cycles = [perimeter(black, g) for g in groups]
  perms = [dual_permutation(c, shift_x) for c in cycles]
  for p in perms:
    require(all(p[b] == a for a, b in enumerate(p)), "dual involution")

  internal = {
    v: 12 + i for i, v in enumerate(v for v in white if v not in white_pins)
  }
  vertices = {**white_pins, **internal}
  ports = sorted(white_pins.values())
  factors, spokes = [], []
  for i, c in enumerate(cycles):
    require(len(c) == len(set(c)) and len(c) in (6, 10, 14, 18, 22), "simple face")
    ids, arms = [], []
    for p in c[::2]:
      v = primitive(p)
      if v in vertices:
        ids.append(vertices[v])
        arms.append(None)
      else:
        (mark,) = [
          a
          for a, (u, w) in enumerate(stubs)
          if w == v and black.index(u) in groups[i]
        ]
        ids.append(mark)
        arms.append(ports.index(mates[mark][0]))
    factors.append((tuple(ids), i))
    spokes.append(arms)
  require(
    sorted(j for g in spokes for j in g if j is not None) == list(range(6)),
    "spoke correspondence",
  )
  require(
    set(range(12)) <= {v for pins, _ in factors for v in pins}, "boundary ports"
  )
  require([pins for pins, _ in factors] == [
    (8,9,10,15,1,2,3,4,5,6,7), (10,11,0,1,15)
  ], "planar polygon layout")
  require(ports == [1,2,5,6,9,10], "spoke positions")
  return factors, spokes, ports, perms


def labels(rows):
  """Canonical code using a nybble per live vertex, in lexicographic order."""
  n, _ = rows.shape
  out = np.zeros(n, dtype=np.int64)
  names = np.full((32, n), -1, dtype=np.int8)
  seq = np.zeros(n, dtype=np.int8)
  axis = np.arange(n)
  for r in rows.T:
    color = names[r, axis]
    new = color < 0
    color[new] = seq[new]
    names[r, axis] = color
    seq += new
    out = 16 * out + color
  return out


def locate(codes, keys):
  idx = np.searchsorted(codes, keys)
  require(np.array_equal(codes[idx], keys), "missing planar partition")
  return idx.astype(np.int32)


def frontier(factors, codes, ordered=False):
  """Transition matrices on the live partitions. Keep all 12 terminals."""
  todo = list(factors)
  degree = Counter(t for pins, _ in factors for t in pins)
  seen = []
  part = np.zeros((1, 0), dtype=np.int8)
  program = []
  while todo:

    def cost(f, seen=seen):
      v = f[0]
      exposed = set(seen).union(v)
      kept = sum(a < 12 or a not in v or degree[a] > 1 for a in exposed)
      return kept, len(exposed), len(v)

    pins, key = todo[0] if ordered else min(todo, key=cost)
    todo.remove((pins, key))
    require(len(set(pins)) == len(pins), "duplicate pin")
    added = [v for v in pins if v not in seen]
    if added:
      n, m = part.shape
      more = np.broadcast_to(
        np.arange(m, m + len(added), dtype=np.int8), (n, len(added))
      )
      part = np.column_stack((part, more))
      seen.extend(added)
    degree.subtract(pins)
    live = [i for i, v in enumerate(seen) if v < 12 or degree[v]]
    if not todo:
      live.sort(key=seen.__getitem__)
      require([seen[j] for j in live] == list(range(12)), "terminal layout")
    require(len(live) <= 15 and len(seen) <= 30, "frontier size")
    loc = [seen.index(v) for v in pins]
    outcomes = planar(len(pins))
    links = np.empty(
      (len(outcomes), len(part)), dtype=np.int32 if not todo else np.int64
    )
    for i, q in enumerate(outcomes):
      work = part.T.copy()
      for j, b in enumerate(q):
        root = q.index(b)
        if root != j:
          old = work[loc[j]].copy()
          new = work[loc[root]].copy()
          np.copyto(work, new, where=(work == old))
      code = labels(work[live].T)
      links[i] = locate(codes, code) if not todo else code
    if todo:
      uniq, inv = np.unique(links, return_inverse=True)
      links = inv.reshape(links.shape).astype(np.int32)
      pos = np.arange(len(live) - 1, -1, -1) * 4
      part = ((uniq[:, None] >> pos) & 15).astype(np.int8)
      size = len(uniq)
    else:
      size = len(codes)
    seen = [seen[i] for i in live]
    program.append((key, links, size))
  return program


def check_law(a):
  require(min(a) > 0 and sum(a) == 1, "positive probability law")


def evaluate(program, laws):
  """Integer convolution with common denominator at each step."""
  mass = np.ones(1, dtype=object)
  den = 1
  for key, rows, size in program:
    weights = laws[key]
    check_law(weights)
    d = lcm(*(w.denominator for w in weights))
    out = np.zeros(size, dtype=object)
    require(rows.shape == (len(weights), len(mass)), "transition dimensions")
    for a, row in zip(weights, rows):
      np.add.at(out, row, mass * (a.numerator * (d // a.denominator)))
    den *= d
    mass = out
    require(sum(mass) == den, "frontier mass")
  return mass, den


def midpoint_gate(pair, mapping, rate):
  """Detach a seam terminal with probability rate."""
  mass, den = pair
  p, q = rate.numerator, rate.denominator
  require(0 <= p < q, "gate probability")
  image = np.zeros_like(mass)
  np.add.at(image, mapping, mass)
  return (q - p) * mass + p * image, den * q


def delete(row, j):
  return normalize(row[:j] + (-1,) + row[j + 1 :])


def undo_spoke(weights, arity, state_id, j, t):
  require(0 < t < 1, "spoke probability")
  new = [w / t for w in weights]
  for q, w in zip(planar(arity), weights):
    new[state_id[delete(q, j)]] -= w * (1 - t) / t
  check_law(new)
  test = [v * t for v in new]
  for q, v in zip(planar(arity), new):
    test[state_id[delete(q, j)]] += v * (1 - t)
  require(test == weights, "spoke recovery")
  return new



def numerators(blob):
  # The first 29650 bytes are bit lengths. The leading 1 is implicit.
  import lzma
  require(len(blob)==155232, "polygon data length")
  buf = bytearray()
  for i in range(0,len(blob),22):
    n = 0
    for b in blob[i:i+22][::-1]:
      require(33 <= b <= 126, "base 94")
      n = 94*n + b-33
    buf.extend(n.to_bytes(18,"big"))
  raw = lzma.decompress(buf[:127004])
  widths = raw[:29650]
  require(len(widths) == 29650 and max(widths) <= 54, "invalid widths")
  bits = ''.join(f'{x:08b}' for x in raw[29650:])
  start = 0
  for w in widths:
    if w == 0:
      yield 0
    else:
      end = start + w - 1
      require(end <= len(bits), "short numerator")
      yield int('1' + bits[start:end], 2)
      start = end
  require(len(bits)-start < 8 and '1' not in bits[start:], "extra data")

def reference(spokes, permutations, witness, sign):
  # One integer per orbit, in order of first appearance when traversing
  # polygons in group order and partitions in restricted-growth order.
  nums = numerators(witness["cells"])
  sym = [[None] * len(p) for p in permutations]
  for i in range(len(permutations)):
    for a, b in enumerate(permutations[i]):
      if sym[i][a] is None:
        sym[i][a] = sym[i][b] = Fraction(next(nums), DEN)
  require(next(nums, None) is None, "table length")
  for i in range(len(permutations)):
    check_law(sym[i])
    require(sym[i] == [sym[i][t] for t in permutations[i]], "self-duality")
  ts = [Fraction(x, DEN) for x in witness["spokes"]]
  require(len(ts) == 6, "spoke count")
  laws = []
  for row, arms in zip(sym, spokes):
    k = len(arms)
    states = {q: i for i, q in enumerate(planar(k))}
    q = list(row)
    q[states[(0,) * k]] -= sign * DELTA
    q[states[tuple(range(k))]] += sign * DELTA
    check_law(q)
    for j, a in enumerate(arms):
      if a is not None:
        q = undo_spoke(q, k, states, j, ts[a])
    laws.append(q)
  return laws, ts


def kagome(p):
  require(0 < p < 1, "bond probability")
  q = 1 - p
  weights = {1: p**3 + 3 * p * p * q, 2: p * q * q, 3: q**3}
  return [[weights[len(set(s))] for s in planar(3)]]


def operators(rows, codes):
  """Twelve cuts, six consecutive joins and changes of frame."""
  cuts = []
  for i in range(12):
    detached = rows.copy()
    detached[:, i] = 12
    x = locate(codes, labels(detached))
    require(np.array_equal(x[x], x), "cut projection")
    cuts.append(x)
  sides = []
  for i, j in SIDES:
    t = np.where(rows == rows[:, i, None], rows[:, j, None], rows)
    z = locate(codes, labels(t))
    require(np.array_equal(z[z], z), "join projection")
    perm = locate(codes, labels(np.roll(rows, -i, axis=1)))
    require(len(np.unique(perm)) == len(codes), "rotation")
    sides.append(((cuts[i], cuts[j], z), perm))
  return cuts, sides


EVENTS = 3879876
SCALE = 1 << 55


class Marked:
  """All Bell partitions in groups by the set of block minima."""

  def __init__(self, rows, codes):
    idx = range(1, 1 << 12, 2)
    self.stride = np.zeros((1 << 12, 12), dtype=np.int32)
    self.base = np.zeros(1 << 12, dtype=np.int32)
    sizes = {}
    total = 0
    # At a non-minimum choose the rank of one of the earlier minima.
    for mask in idx:
      self.base[mask] = total
      r, n = 0, 1
      for j in range(12):
        if mask >> j & 1:
          r += 1
        else:
          self.stride[mask, j] = n
          n *= r
      sizes[mask] = n
      total += n

    require(total == 4213597, "Bell number")
    c = np.empty(total, dtype=np.int64)
    self.paths = [[] for _ in range(12)]
    for mask in idx:
      n, start = sizes[mask], int(self.base[mask])
      count = mask.bit_count()
      c[start : start + n] = (
        1 if count == 1 else (-1) ** count * factorial(count - 2)
      )
      v = np.empty((n, 12), dtype=np.int32)
      work = np.arange(n, dtype=np.int32)
      r = 0
      minima = []
      for j in range(12):
        if mask >> j & 1:
          minima.append(j)
          v[:, j] = r
          r += 1
        else:
          v[:, j] = work % r
          work //= r
      for t, j in enumerate(minima):
        if t == 0:
          continue
        dest = mask ^ (1 << j)
        u = self.stride[dest]
        # Drop label t. All its occurrences get the same earlier label.
        base = self.base[dest] + np.where(v == t, 0, v - (v > t)) @ u
        step = (v == t) @ u
        targets = base[:, None] + step[:, None] * np.arange(t, dtype=np.int32)
        require(
          targets.min() >= self.base[dest]
          and targets.max() < self.base[dest] + sizes[dest],
          "Bell rank",
        )
        self.paths[j].append((slice(start, start + n), targets))
    self.coeff = c.view(np.uint64)
    self.ids = self.rank(rows)
    require(len(np.unique(self.ids)) == len(rows), "Bell injection")

    # Index a marked event by two distinct blocks of the exterior wiring.
    # Within each pair, the tests follow the order of the exterior wirings.
    self.before = np.empty(EVENTS, dtype=np.int32)
    self.after = np.empty(EVENTS, dtype=np.int32)
    test = np.full((len(rows), 12, 12), EVENTS, dtype=np.int32)
    num = 0
    high = rows.max(axis=1)
    for i, j in combinations(range(12), 2):
      subset = np.flatnonzero(high >= j)
      dest = slice(num, num + len(subset))
      self.before[dest] = self.ids[subset]
      q = rows[subset]
      q[q == j] = i
      q[q > j] -= 1
      self.after[dest] = self.rank(q)
      test[subset, i, j] = test[subset, j, i] = np.arange(dest.start, dest.stop)
      num = dest.stop
    require(num == EVENTS, "marked tests")
    good = np.zeros(total, dtype=bool)
    good[self.ids] = True
    self.cofacial = good[self.after]
    require(np.count_nonzero(self.cofacial) == 1961256, "cofacial count")
    pre, post = self.pivots(rows, codes, test)
    usable = np.r_[self.cofacial, True, True]
    keep = usable[pre] & usable[post]
    require(int(keep.sum()) == 8754747, "planar query pairs")
    base = EVENTS + 2
    pairs = np.unique(pre[keep].astype(np.int64) * base + post[keep])
    require(len(pairs) == 3936952, "distinct pivotal pairs")
    self.before_fill = (pairs // base).astype(np.int32)
    self.after_fill = (pairs % base).astype(np.int32)

  def rank(self, rows):
    # Rows have restricted-growth labels, including after a pair merge.
    last = np.maximum.accumulate(rows, axis=1)
    mask = 1 + (last[:, 1:] > last[:, :-1]) @ (
      1 << np.arange(1, 12, dtype=np.int32)
    )
    return self.base[mask] + (rows * self.stride[mask]).sum(axis=1, dtype=np.int32)

  @staticmethod
  def pivots(rows, codes, test):
    """List the events after minus before filling a neighboring disk.
        The last two test indices denote the constants 1 and 0.
        """
    length = 12943313
    pre = np.empty(length, dtype=np.int32)
    post = np.empty(length, dtype=np.int32)
    num = 0

    def add(a, b):
      nonlocal num
      stop = num + len(b)
      pre[num:stop], post[num:stop] = a, b
      num = stop

    add(EVENTS + 1, [EVENTS])
    count = 0
    block_size = np.count_nonzero(rows == 0, axis=1)
    for k in range(11):
      merged = np.flatnonzero((rows[:, 1] == 0) & (block_size == k + 2))
      ways = np.array(planar(k), dtype=np.int8)
      dest = np.repeat(merged, len(ways))
      count += len(dest)
      q = rows[dest]
      q[:, :2] = [12, 13]
      q[q == 0] = np.tile(ways + 14, (len(merged), 1)).reshape(-1)
      src = locate(codes, labels(q))
      # Map blocks of the split partition to their images after filling.
      m = np.zeros((len(dest), 12), dtype=np.int8)
      m[np.arange(len(dest))[:, None], rows[src]] = rows[dest]
      require(np.all(m[:, :2] == 0), "pivot ports")
      high = rows[src].max(axis=1)
      for j in range(2, 12):
        keep = np.flatnonzero(high >= j)
        b = m[keep, j]
        add(EVENTS + 1, test[dest[keep], 0, b])
        for i in range(2, j):
          add(test[src[keep], i, j], test[dest[keep], m[keep, i], b])
    require(count == 528528 and num == length, "pivotal pairs and tests")
    return pre, post

  def pivot_min(self, weights):
    vals = self.connection(weights)
    result = int(vals[-2])
    for a in range(0, len(self.after_fill), 1 << 20):
      part = slice(a, a + (1 << 20))
      margin = vals[self.after_fill[part]] - vals[self.before_fill[part]]
      result = min(result, int(margin.min()))
    return result


# A strip has its pins in cyclic order (inner i, inner j, outer j, outer i).
# a,b cut the i,j lines at the output, J joins them there.
WORDS = (
  "",
  "J",
  "Ja",
  "Jb",
  "JabJ",
  "Jab",
  "bJ",
  "bJa",
  "aJ",
  "a",
  "b",
  "aJb",
  "abJ",
  "ab",
)
IDENTITY = (0, 1, 1, 0)
UNIT = 1 << 112
DEN = 10**16
DELTA = Fraction(1, 10**10)
CHANNEL = 10**10


def append_word(row, word):
  for letter in word:
    if letter == "J":
      row = normalize(row[2] if i == row[3] else i for i in row)
    else:
      row = delete(row, {"a": 3, "b": 2}[letter])
  return row


def strip_data(sides):
  diagrams = [append_word(IDENTITY, w) for w in WORDS]
  require(set(diagrams) == set(planar(4)) and len(diagrams) == 14, "four pins")
  trans = [diagrams.index(normalize(q[2:] + q[:2])) for q in diagrams]
  prod = [[diagrams.index(append_word(q, w)) for w in WORDS] for q in diagrams]
  require(all(trans[trans[i]] == i for i in range(14)), "opposite side")
  require(
    all(
      trans[prod[i][j]] == prod[trans[j]][trans[i]]
      for i, j in product(range(14), repeat=2)
    ),
    "turning a strip",
  )
  maps = []
  for (a, b, joint), _ in sides:
    ops = {"a": a, "b": b, "J": joint}
    out = []
    for word in WORDS:
      z = np.arange(len(a), dtype=np.int32)
      for letter in word:
        z = ops[letter][z]
      out.append(z)
    maps.append(out)
  return trans, prod, maps


def strip_inverse(weights, prod):
  """Solve for the strip attached *after* the one with the given weights."""
  require(sum(weights) == 1 and len(weights) == 14, "strip normalization")
  m = [[Fraction(0) for _ in range(15)] for _ in range(14)]
  m[0][-1] = Fraction(1)
  for i, w in enumerate(weights):
    for j, k in enumerate(prod[i]):
      m[k][j] += w
  for j in range(14):
    hit, *_ = [i for i in range(j, 14) if m[i][j]]
    m[hit], m[j] = m[j], m[hit]
    m[j] = [v / m[j][j] for v in m[j]]
    for i in range(14):
      if i != j:
        m[i] = [v - m[i][j] * z for v, z in zip(m[i], m[j])]
  u = [r[-1] for r in m]
  check = [0] * 14
  for i, j in product(range(14), repeat=2):
    check[prod[i][j]] += weights[i] * u[j]
  require(check == [1] + [0] * 13 and sum(u) == 1, "strip inverse")
  return u


def mix(mass, weights, maps):
  """Integer linear combination of push-forwards, without division."""
  require(len(maps) == len(weights), "strip length")
  z = np.zeros_like(mass)
  for v, perm in zip(weights, maps):
    if v:
      add = np.zeros_like(mass)
      np.add.at(add, perm, mass)
      z += int(v) * add
  require(sum(z) == sum(weights) * sum(mass), "push-forward mass")
  return z


def divergence(mass, alpha, maps, trans):
  """Sum over three opposite seam pairs. Coefficients are in units 1/DEN."""
  z = np.zeros_like(mass)
  require(len(alpha) == 39, "number of coefficients")
  for j in range(3):
    v = [0] + alpha[13 * j : 13 * j + 13]
    z += mix(mass, v, maps[j])
    z -= mix(mass, [v[i] for i in trans], maps[j + 3])
  require(sum(z) == 0, "total divergence")
  return z


def round_law(law):
  mass, den = law
  require(sum(mass) == den and min(mass) >= 0 and mass[0] > 0, "disk law")
  return (mass * UNIT) // den


def round_down(mass):
  values = (mass * SCALE) // UNIT
  require(12 * sum(map(abs, values)) < 1 << 62, "central range")
  return np.array(values, dtype=np.int64)


def control_law(a, b, ga, gb):
  # The intermediate probability law is chosen freely. Its definition
  # here uses rounded masses. Its exact law is m / sum(m).
  m = np.maximum(0, 2 * DEN * (a + b) + (gb - ga))
  require(m[0] > 0 and sum(m) > 0, "middle control law")
  return round_law((m, sum(m)))


def smooth_bounds(events, d, loss, maps, strips):
  # At every step d is in units 1/UNIT with total absolute error <= loss.
  for x, row in zip(maps, strips):
    den = lcm(*(w.denominator for w in row))
    num = [int(w * den) for w in row]
    d = mix(d, num, x) // den
    loss = len(d) + (loss * sum(map(abs, num)) + den - 1) // den
  require(loss * SCALE < UNIT and abs(sum(d)) <= loss, "central precision")
  weights = round_down(d)
  sums = events.connection(weights)[:-2][events.cofacial]
  require(sums.min() > -(1 << 60) and sums.max() < (1 << 60), "central sum range")
  return sums



def accelerate(ev):
  # By cofaciality every requested marked merge is planar.
  # The reverse dependencies are the transpose of the forward graph.
  def links():
    needed=np.zeros(len(ev.coeff),np.uint8)
    needed[ev.ids]=1
    graph=[]
    for paths in ev.paths:
      for src,dest in paths:
        indices=np.flatnonzero(needed[src])
        if len(indices):
          target=dest[indices]
          graph.append((indices.astype(np.int32)+src.start, target))
          needed[target]=1
    return graph
  F=links()
  B=[(src, dest.T) for src,dest in F]
  ev.paths=[]
  def connection(W):
    require(12*sum(abs(int(x)) for x in W)<1<<62,'decode bound')
    h=np.zeros_like(ev.coeff)
    h[ev.ids]=W.view(np.uint64)
    for src,dest in F:
      np.add.at(h,dest.ravel(),np.repeat(h[src],dest.shape[1]))
    h*=ev.coeff
    for src,dest in reversed(B):
      h[src]+=np.take(h,dest,mode='clip').sum(axis=0,dtype=np.uint64)
    ans=np.empty(EVENTS+2,dtype=np.int64)
    ans[-2:]=[W.sum(),0]
    ans[:-2]=(np.take(h,ev.after,mode='clip')-np.take(h,ev.before,mode='clip')).view(np.int64)+ans[-2]
    ans[:-2][~ev.cofacial]=0  # these entries are never queried
    return ans
  ev.connection=connection


def pairs(k):
  """Degree-five product rule for a cubic times a quadratic."""
  terms = [
    (i, k - i, comb(3, i) * comb(2, k - i)) for i in range(4) if 0 <= k - i <= 2
  ]
  require(sum(w for i, j, w in terms) == comb(5, k), "Bernstein weights")
  return terms


def path(physical, witness, sign, ref, maps, trans):
  """Order the controls from kagome to reference for both tests."""
  p = Fraction(witness["p"])
  p0 = Fraction(witness["anchor"])
  baseline = round_law(evaluate(physical, kagome(p0)))
  target = round_law(evaluate(physical, kagome(p)))
  beta = witness["beta"]
  a, b = (baseline, ref) if sign == 1 else (ref, baseline)
  mid = control_law(
    a, b, divergence(a, beta, maps, trans), divergence(b, beta, maps, trans)
  )
  # Rounded masses here DEFINE the two free controls, prior to normalization.
  v1, v2 = witness["transport"]
  width = 10**10
  x = np.maximum(0, width*(baseline + 2*mid) + 3*v1*(target - baseline))
  y = np.maximum(0, width*(ref + 2*mid) + 3*v2*(target - baseline))
  return [target, round_law((x, sum(x))), round_law((y, sum(y))), ref]


def derivative_bounds(events, controls, sign, beta, maps, trans, strips):
  """Degree five after applying a time-dependent seam operator."""
  require(len(beta) == 3 and all(len(v) == 39 for v in beta), "seam controls")
  n = len(controls[0])
  norm = max(sum(map(abs, v)) for v in beta)
  loss = n * (7 + (2 * norm + DEN - 1) // DEN)
  result = []
  for k in range(6):
    total = np.zeros_like(controls[0])
    for i, j, w in pairs(k):
      tangent = sign * 3 * DEN * (controls[j + 1] - controls[j])
      total += w * (tangent + divergence(controls[i], beta[j], maps, trans))
    d = total // (comb(5, k) * DEN)
    sums = smooth_bounds(events, d, loss, maps, strips)
    require(int(np.max(np.abs(sums))) * DIVISOR**5 < 1 << 61, "subdivision range")
    result.append(sums)
  return result



# Both pieces meet at 2/5. Keep a common integer denominator for all
# controls of the same degree, including the shared endpoint.
KNOT = 2
DIVISOR = 5


def subdivide(values):
  degree = len(values) - 1
  def prefix(row, num):
    result = []
    for k in range(degree + 1):
      part = sum(
        comb(k, j) * num**j * (DIVISOR-num)**(k-j) * row[j]
        for j in range(k+1)
      )
      result.append(part * DIVISOR**(degree-k))
    return result
  return prefix(values, KNOT), prefix(values[::-1], DIVISOR-KNOT)[::-1]

# Prices and class caps are given in units of 10^-12.  The common
# normalization in the pivotal tests keeps both multipliers below 1.
PRICE_UNIT = 10**12
NORMALIZER = 256000000


def classes(rows, i, j, mark_a=None, mark_b=None):
  """Singleton flags 1,2,3, isolated pair 4, joined 5, otherwise 0."""
  a, b = rows[:, i], rows[:, j]
  ca = np.sum(rows == a[:, None], axis=1)
  cb = np.sum(rows == b[:, None], axis=1)
  free_a = free_b = True
  if mark_a is not None:
    free_a = (a != mark_a) & (a != mark_b)
    free_b = (b != mark_a) & (b != mark_b)
  flag = ((ca == 1) & free_a) * 1 + ((cb == 1) & free_b) * 2
  return np.where(a == b, np.where((ca == 2) & free_a, 4, 5), flag).astype(np.int8)


def contact_types(rows, events):
  n = int(events.cofacial.sum())
  q = np.empty(n, dtype=np.int32)
  x = np.empty(n, dtype=np.int8)
  y = np.empty(n, dtype=np.int8)
  high = rows.max(axis=1)
  u = v = 0
  for a, b in combinations(range(12), 2):
    ids = np.flatnonzero(high >= b)
    use = events.cofacial[u:u + len(ids)]
    u += len(ids)
    ids = ids[use]
    end = v + len(ids)
    q[v:end], x[v:end], y[v:end] = ids, a, b
    v = end
  require(v == n and u == EVENTS, "marked wiring order")
  require(np.array_equal(events.ids[q], events.before[events.cofacial]), "wiring identity")
  return [classes(rows[q], *SIDES[(s+3)%6], x, y) for s in range(6)]


def profiles(types):
  # A base-six key records the six simultaneous exterior types, not
  # just six separate lists of possible values.
  key = np.zeros(len(types[0]),dtype=np.int32)
  for t in types:
    require(t.min()>=0 and t.max()<6, "profile type")
    key = key*6 + t
  used = np.flatnonzero(np.bincount(key,minlength=6**6))
  digits = [(used//(6**(5-i)))%6 for i in range(6)]
  require(all(np.array_equal((key//(6**(5-i)))%6, t) for i,t in enumerate(types)), "profile ordering")
  return key, used, digits


def distribute(values, data, base):
  # Compute integer floors on whole profiles, then distribute what
  # remains using a small table. The final check is independent of
  # all choices made in this search.
  key, used, digits = data
  low = np.full(6**6,1<<62,dtype=np.int64)
  np.minimum.at(low,key,values)
  total = np.array([(int(a)//DIVISOR**5-1)*PRICE_UNIT//SCALE for a in low[used]],dtype=np.int64)
  require(total.min() > 0 and total.max()<NORMALIZER, "profile range")
  budget = total - sum(base)
  require(budget.min() > 0, "base payments")
  def side_min(v,t):
    b = np.full(6,1<<50,dtype=np.int64)
    np.minimum.at(b,t,v)
    require(b.min()>=0 and b.max()<NORMALIZER, "profile minimum")
    return b
  def sums(table):
    return sum(s[t] for s,t in zip(table,digits))
  z = [side_min(budget//6,t) for t in digits]
  for step in range(8):
    left = budget - sums(z)
    wish = [side_min(left,t) for t in digits]
    need = np.maximum(1,sums(wish))
    proposal = [side_min(left*w[t]//need,t) for t,w in zip(digits,wish)]
    for j,d in enumerate(proposal):
      z[j] += d
    if not any(np.any(x) for x in proposal):
      break
  for j,t in enumerate(digits):
    z[j] += side_min(budget-sums(z),t)
  require(all(v.min()>=0 and v.max()<NORMALIZER for v in z), "bonus range")
  require(np.all(sum(base)+sums(z)<=total), "joint profile budget")
  return z


def budgets(rows, events, ranges, prices):
  # Reversal of the two ports exchanges singleton flags 1 and 2.
  allowed = [range(6), (2,3), (1,3), (3,), (4,), (4,5)]
  types = contact_types(rows, events)
  profile_data = profiles(types)
  log("Joint profiles",len(profile_data[1]))
  tabs = [[] for _ in types]
  slack = []
  for h, row in enumerate(subdivide(ranges)):
    for k in range(h,6):
      v = row[k]
      def lower(a):
        return (int(a)//DIVISOR**5 - 1)*PRICE_UNIT//SCALE
      def upper(a):
        t = -(-int(a)//DIVISOR**5) + len(rows) + 1
        return -(-t*PRICE_UNIT//SCALE)
      floor = lower(v.min())
      given = [int(p[5*h+k]) for p in prices]
      require(min(given)>0, "baseline prices positive")
      base = [(floor-8)*x//sum(given) for x in given]
      slack.append(floor - sum(base))
      bonus = distribute(v,profile_data,base)
      log("Budget", 5*h+k, floor, sum(base), max(int(b.max()) for b in bonus))
      for s, t in enumerate(types):
        low = np.full(6, 1 << 62, dtype=np.int64)
        high = -low
        np.minimum.at(low, t, v)
        np.maximum.at(high, t, v)
        require(np.all(low <= high), "all contact types")
        credit, cap = [], []
        for c in allowed:
          extra = min(int(bonus[s][i]) for i in c)
          credit.append(base[s]+extra)
          cap.append(upper(max(high[i] for i in c)))
        require(0 < min(credit) <= max(credit) < min(cap) <= max(cap) < NORMALIZER,
                "multiplier bounds")
        tabs[s].append((credit, cap))
  log("Central slack in units of 10^-12", slack)
  require(min(slack)>0, "central price sum")
  return tabs


def residual_test(events, controls, maps, nums, perm, table, types):
  require(sum(nums) == CHANNEL, "channel normalization")
  require(len(controls[0])*sum(map(abs, nums))*SCALE < UNIT*CHANNEL,
          "residual accuracy")
  pieces = subdivide([mix(m, nums, maps) for m in controls])
  require(np.array_equal(pieces[0][-1], pieces[1][0]), "shared knot")
  cls = types[perm]
  minima = []
  for h, r in enumerate(pieces):
    for k in range(h,9):
      # Degree-eight Bernstein controls. Min is taken AFTER convolution.
      pos = neg = 0
      for i in range(4):
        j = k-i
        if 0 <= j <= 5:
          w = comb(3,i)*comb(5,j)
          credit, cap = table[5*h+j]
          pos = pos + r[i]*np.array([w*t for t in credit],dtype=object)[cls]
          neg = neg + r[i]*np.array([w*t for t in cap],dtype=object)[cls]
      den = comb(8,k)*DIVISOR**3*NORMALIZER*UNIT*CHANNEL
      bound = np.minimum(pos,neg)*SCALE//den - 1
      require(12*sum(map(abs,bound)) < 1<<62, "residual range")
      weights = np.empty(len(cls),dtype=np.int64)
      weights[perm] = np.asarray(bound,dtype=np.int64)
      minima.append(events.pivot_min(weights))
  require(len(minima)==17 and min(minima)>0, "conditional pivotal test")
  return minima



def verify(witness, sign, environment):
  geo, physical, codes, cuts, sides, algebra, events = environment
  factors, spokes, ports, perms = polygons(witness["pattern"], *geo[:5])
  require([len(v) for v, _ in factors] == [11, 5], "polygon arities")
  sub = frontier(factors[::-1], codes, ordered=True)
  p = Fraction(witness["p"])
  log("Lower" if sign == 1 else "Upper", p)
  laws, ts = reference(spokes, perms, witness, sign)
  ref = evaluate(sub, laws)
  for j, t in zip(ports, ts):
    ref = midpoint_gate(ref, cuts[j], 1 - t)
  r = round_law(ref)
  del ref, laws, sub
  trans, prod, maps = algebra
  controls = path(physical, witness, sign, r, maps, trans)
  channels = witness["channels"]
  prices = witness["price"]
  require(len(channels) == len(prices) == 6 and all(len(p)==11 for p in prices), "sizes")
  strips = [None] * 6
  for j, nums in enumerate(channels):
    v = strip_inverse([Fraction(n, CHANNEL) for n in nums], prod)
    strips[(j + 3) % 6] = [v[i] for i in trans]

  ranges = derivative_bounds(
    events, controls, sign, witness["seams"], maps, trans, strips
  )
  rows = np.array(planar(12), dtype=np.int8)
  tabs = budgets(rows, events, ranges, prices)
  del ranges
  types = classes(rows, 0, 1)
  for j, nums in enumerate(channels):
    minima = residual_test(events, controls, maps[j], nums, sides[j][1],
                 tabs[j], types)
    log("Pivotal minima", j, minima)
  return p


def check():
  geometry = diagram()
  rows = np.array(planar(12), dtype=np.int8)
  codes = labels(rows)
  require(np.all(codes[1:] > codes[:-1]), "partition ordering")
  physical = frontier(geometry[-1], codes)
  cuts, sides = operators(rows, codes)
  algebra = strip_data(sides)
  events = Marked(rows, codes)
  accelerate(events)
  env = geometry, physical, codes, cuts, sides, algebra, events
  lo = verify(LOWER, 1, env)
  # Published in the site ledger for #381660.
  hi = Fraction("0.524426190759")
  require(lo < hi, "interval order")
  print(json.dumps({"interval": [str(lo), str(hi)]}))


LOWER = {'anchor': '0.524380633',
 'beta': [131858635732813, -71028494117177, -15637222308970, 29924364152196, -37752799271185, -42460481864016,
          8012993467269, -73515856587301, 58999856819793, 20450844640488, -7109206039670, -11117520250061,
          7170875518328, -129285645616662, 69018576767022, 37978459402940, -26871882143366, 10744623400738,
          7546653904651, 10130424022352, 67895453841250, -58624433714133, -17607222340372, -6008342304707,
          37866347562269, -11944334489484, 125967360760346, 13816524176222, 18858029603205, 9129580573869,
          -4185917733003, 42423785922789, -25975424917387, 45910087010654, -3409248154555, -4607399831475,
          -42028993111933, -42817494525766, 4311629340822],
 'channels': [[29445620506, -11593492872, 1676417077, 1203980707, 68853284, 167207851, 2714462187, -375012719,
               2557847779, -8931335109, -8162919354, -248587646, -707969690, 2184927999],
              [26702936088, -11485858704, 1517266728, 2143102721, 142425610, 202668079, 2901519766, -102308115,
               3650312292, -7595217149, -8483423732, -493759052, -1039102212, 1939437680],
              [28745161314, -11110536621, 1457278250, 1561089920, 100149583, 368097419, 2594754009, -371361524,
               2742744900, -8325678961, -8557978533, -402340148, -805243475, 2003863867],
              [27288646874, -11478370243, 2147755930, 1701353257, 141479606, -19913337, 3396647281, -495373343,
               2777323395, -8577554148, -8156408863, -119018435, -963581930, 2357013956],
              [29157090313, -11527453287, 1111920625, 1664521168, 68907428, 135854083, 2559885040, -237647052,
               2680493331, -7818770110, -8840075966, -378119091, -703807706, 2127201224],
              [29122989393, -11591472217, 1666434349, 1651807349, 112399564, 285064992, 2649907137, -369773832,
               2656278206, -8628528334, -8610050890, -349736066, -777102291, 2181782640]],
 'p': '0.524380901997',
 'pattern': 'eleven',
 'price': [[416263, 394696, 379369, 369411, 364052, 365522, 370318, 379700, 395049, 413005, 435128],
           [638597, 608808, 583733, 561251, 540922, 522746, 499874, 519847, 580606, 678330, 815479],
           [418570, 372550, 337920, 317182, 312454, 317517, 316096, 327358, 354635, 393534, 446118],
           [524188, 483573, 451925, 430534, 418240, 412643, 386728, 397968, 451403, 539534, 665800],
           [415071, 399312, 387944, 380308, 377363, 378090, 380111, 387057, 399518, 415673, 436404],
           [277418, 250265, 228569, 212152, 201251, 197809, 206285, 218641, 236227, 256804, 281281]],
 'seams': [[131869702000926, -71076067212301, -15689620601553, 29838862148485, -37636658661266, -42433861584189,
            8036176163577, -73664712470193, 58963272535596, 20300844640488, -6959206039670, -10991814084593,
            7055023156001, -129348837190031, 69163436808224, 37976844433525, -26768843768148, 10605196777979,
            7615893520489, 10005667578669, 67952868633651, -58642392243559, -17527577760840, -6019659148483,
            37730689114441, -11794334489484, 126113522541882, 13723429559371, 18784455709105, 9097684330383,
            -4108955448625, 42334082146180, -25922022926555, 45823144008136, -3318865348684, -4530218586138,
            -41988953082743, -42748005589926, 4178127261933],
           [131802575717559, -70942766892216, -15673335756141, 29792565126135, -37640972486465, -42354130396729,
            7900404095180, -73665856587301, 58949334049367, 20300844640488, -6959206039670, -10978313418830,
            7097099017700, -129241286528868, 69168576767022, 37842761102191, -26721882143366, 10601710742726,
            7560325989581, 10011137351424, 67829109824550, -58605909728207, -17457222340372, -5869473249700,
            37735086702608, -11878012635373, 126116739654326, 13724754713802, 18775665046921, 9072817160021,
            -4053484853395, 42315049478812, -25925257076739, 45854134829423, -3369299529277, -4547726158193,
            -42012267385136, -42738723789207, 4173661142749],
           [131889061985885, -71075187555583, -15669345486424, 29858437157976, -37666060071826, -42468121720311,
            8044200033402, -73591905453440, 58991067239325, 20386087768052, -7040090526962, -11027608407216,
            7080875518328, -129365703351659, 69074761544306, 38029345238518, -26849110659853, 10693466662293,
            7611068888419, 10084582441555, 67938281211267, -58664447901001, -17657856794170, -6035790314636,
            37813230411759, -11846072084793, 126051167438975, 13771718914579, 18804802884318, 9081081614208,
            -4114119399494, 42366966051313, -25947404101119, 45861033819964, -3358254364590, -4546810124829,
            -42002801687933, -42741366291246, 4194653663850]],
 'spokes': [8035885509673295, 8050551912411802, 8191162756567676, 8198381594158023, 8056105462435773,
            8035500194841851],
 'transport': [8082349432, 150885521]}
LOWER["cells"] = b"".join(rb'''
EI|WT%8Fdmj0tfhwe#uQtq3uiC/~y@)S$$s_j=KE!&!!b_~UY"(;pwx'WyJkL'&0O(=F"P4}~/#Nv{<Jo@vGDZQ7qCJ-K/pE}4CMD3W=5quwf*oj"q8"zpEd]eN:1/oU$L*e`d0'I?YGL<S?"6Q=J,^|u@*HKNXJ>Qp(LA-!_o[<wInF
Rh0LuLW9A_m=;Cc6VJ1OU*\YDO/K)oZ@A8OrS%R+4A|^<gc/{n:3+L9Mi+8|Ez|Z"6Cz7`SN%[in3Is6b4K\1&!iLqf@-uH'W)$MoUws=OW8lkbp?)T"<;Iwjy,d/Qn{AsN[*+TZGrsxB02jn>lKO?qMM80Zk2nd!0V5nG>+B>B3/uY/
CB4kdj,v=bI89R/Xbg>,UhtD-9V_6#F[Kcw7e7X(_~{C>Wk{EeFVQsyju%g4bXYl)e?};WQdzH(7WKStCa}iu!|5aHSc9Vt7n'@;Cjb@73ok3i/^>z_0d8BKC1n3nLP%6G)_F}|TICbeG{dS~o<Dtt,d'#(v9chV}fyQ2.kmER,?T'ag
"U>uVji::MBaNmoKXdR-^fw3tX}OZ.K,i96U)`x$(T/??ekzF2}ODsxB0']^P.4teM:lYn1$~MSXIT&eK%H9Tv+b5`DzlRz"ga1m8[;96RbQOf+D`0}Q@U{P3Ohtcuo\9QwE)cFl_VVAb0DHM^;?\70!6JAnzAu/UM}|/$,:w7MN9-J'
;>-D[Q9Eih!v(7~E/`lqTg!)$(/%RqGmd`SJ|#J,EM4N[<&,]c|zj-0aG;"w+PdA"<;yJI/MehzI'F-k<$|m-*VWAZ]|pND+(l|AuNrL6fF{:,CL9Fk273aHko:.+!TSR3U]cL"k/mkL])DSndb8OZO9+ODw?pr>=9i_D~6mFn+&Ggd/
MISKK.aCcu!j@oqeaty1|2#$H{;[UTMIhz~<rf(DY'nT`<9WOoTCp;D>[ka%GVt.UXaM{IYMHP{l\DUM_20G/wHGd3'WaHss|dSdLRGv{?n)el{2nu#K=6!bEyikuRkj(%BZjc*))Qk-%|I^,@xh@_Rnd7;ES0KR=7b){!{:{(xje#Sc
cFfv+JQ|JJ|ww__\)Za+nbfQ-6c5N)7$;}40K]vg7k{6lNdzLySx7saBgMh1zMIkO0s;c.wI,_((fH46=i^(kKuX1p>X-onGXD%<vY3kH)q&/0.]gL9@Ss@=^/ffG0oMo,54lMBfF$vg[Oz6sB3/>PX[ZMXiLvH4hL<(o7XH,CgbCPj]
@#\'KRp]MEK7/3Ts@6Rn&XwXH+G`jTh(uveg]~[o1O7ru1]!Oi,*GAWI10-zVyPf&pu#hq][_m\cpgAqR8TefcWJ9I6Jq+g)o1N*o$Bl0([%\8RHjQUibjXKGhe%sTAEAr%QuX?5v""/?O#L'0Ez?tIU?qmaI$vC5]#y;HC,<Uj@O=5j
Kg0R/:c5b-o^iwXf0nrQoPN9@6QT;Ig5@o<F+gm(ID}@"D1Q*Omv1S{8(cT]iC#j|9u'{A);9e}cO}G?4+E.{nD/y*$PVL#U8N}!!8(}!~OiB0i?<&Q{R((hD`e,Rc|-pk}-JhEjvR!5C7`m~&"TAp{K,P9?DV%>JR{'hC|Ts5D\s!iV
M31LodMVpGEy.`~q)1W_+8A:<d',UGlM_zI{q8>.y~ZpXO*!b?,([6-f9+fCbKZUW#jV7;&1D%DLm7VY2DJfZ=Yhu>?opeA{^wjY|H@H75S$tR2eqxq.)i2>kOB$ThUvk@CW4TY<&Er'o%H2;':&3cvZ[!-Il;G_b5&Fb3KvY\[x"'}&
V<ug!muL!cQzKF7S3dA_nA>Z%nd$7U<c%Y9|VL9sRL<5Pew%f::}iD`%sKpb2[!b{`?FY~?}O4MGI*bL;CD+D2O"p\W6B`'eCnU-NoY1@/~>!,voQfP!uT$aO$e)0Q~XDSv=,n0.86O^nd&[L?D?FM6TTHR}w^k}Kqj1W]-?7ZyZCj5G
[PS[U()@aUp2^!?GK27lwmiV~QMv>{25us35?"%'DE-+;&.RT+H<|Y*/Qw2}tvxpufYzY<obI[h=Y,)DBP#"SS]@K=CcUc0PUEkp(cRF2W`_j!\t[|&9h!'E;>.oFqy#%s2;yv@;Zhb]f\Ww^3=REAdx<?|{S5Nnc2^q',9XUE=jOp'P
|,=LE.%CNorZ>_]Z<eaXQNE]{nXOOyAOH'&6$G#9tP#KI'\fK5I&J1!~]2&$C115S#qFm/EE;;D"vQkhJ$GL9;YWsaw(EADP8TLR@2cp@65U6Yg]JbD[wsAeBu6Cs1x:9DTTicbQS>`kQ(-[US~u20b)cL'R:utF`g!I),vn(7Jo=jF6
<3cE|K7,!<v~9{!_mUF(z<c~{YJIU@|x0j&dZQ2ib`35*Q;^4<t+]J'oq,R&9kp<c1rgi<!_zwP|`LaA4i!6C+2[[y\m@39PsuEE!<l.w:DhK-c+>jv(yVZ1TT6>Ze46t}8E?|Uc"5(*aDB&|qRHp]q`Qh&[v'pxVE7y`QeL:z/s"J6c
Qz_^/N+D`.,",d#rHv<oW.2TK4D.NkTZtn_1J$;>,a7^`s<LgR?Bg`F-3vp@MV%%xQD{1qz&UT'B3P8Z&}T[Dn1pucI;UeoOU|i@LoBo{eI><NkV!i,v6#hp-C+#s0z?rc:cua}@;GAr~c)uMvc*l)2u)HnY$`#n,N\2vb5+#:?p{X0l
X[bMN,vJnZf#B2KM]HbeqbhH|SwASMl}7?:q!-gh>>UAl'`%Ug'sZ2@15k(R.VB/mR7yi7EiX@O*-.yk|,z2;^)o}X<XrkmE6_squq|#p},Q}0>Vn(\"[c(d76ADl{~N%MI=nh5M]71cr8NJN&-wRqxi,Br;1V{GG?,4HED"x;WO`zA[
H<SPuB9Tm+VR6:*9P`/D:\NSvDJ`"^Z!um%vRZ~n%3H+e:yp=/?g@~(PSj`Rq2'5sJWws3x&>/kr9s,1'$[D?=30E`bUHgs0jY3Z&,XGWrQlph,.7cza@G`S"M`Oe+A`Qoc*up%3cpMoo"?eiChoGz!t$H8oDLc:EA!1m,~UD:+EnvSC
U`GiN|&.4#9)rqkO>\dEr8"xFg/i,>v+n\;H;|E6''K;O.pyJ*v~4'bNqYH%)fB&e6E+c7)gpzc{ytm7N!OOO5C)euy];%RQcT"$he:nt/F8|HKo.DEhb(y?N&,DL.1urW3E1}*$[K.Dg(6f"aihAj`$oPyCP%*|>g.`W%H;$!x;)k'I
];,qg3K'\l?`!9[.z^{Q6#Dw1r1N^@lQ*9>byp[Cc*MWHi1^#e6Tw(]?,7JP`vEQ#0[x#(_4X0zBE,2<H.bi6$J%V/`7+2QOW{2#qE~Of&EV2#Q}JOzz^']NB^$<5,CH}0[#Vw,yt1{4w!I/WJt8xReQnZ&v}n[S<@S<;j~^,B/am!LJ
m&.S3"AKe]_xzJ~,DSzymR?>s16V=Zn3IBpjU*3Mx3*YP+nY-=bNlYwj#!L_dUx]Y(3l0/*ODD{8VXozj"5};8W2pTrKINa|bYg+K!2`1?v@zc~m="LTF"E-l|,UW|)I~7C'ajxrbKk%aaL[\u"o3U^}v.>L{1=$DxiD&K;N;)+0Fg'B
;=/v?'@`p33(KZHIjWjm\@q/$~wAymn.2`pkpb:IS)rMOc~EUS7+Zffl:z-dN<W(/[n,{T?Dd_:k"_E<TQe3g1@jQvmBE>~':>QU]/2}=[H(b%q}tfr9S<L5/U@&|5h2oLZZC9!;Fb.{0-9{-ks74%x*S3U&w@;,Z`b?_SOV"C!dGt2[
gyQ-^u?3dr{Z|/&KX1^)46$XEp+kusHEpG3$!d@30rk\?UjTS1m72RMUP2>bJ]5(r$$(s)i+0B<kls}{b'r1&q<YfcbDvIx\Gd_G>*?=X8co##{^4C#w79gx?Rt!HW1}/x2Zg496^%',{#z"M_7a(_Sft:L}Z&gb"_`$U{Rkr\J_374N
~6Og/h18,a/aq}@1\H?4`#D/[mLm#mm$p<2LWFv,C"8faSL)*]38GdoAa~9klG[\o0B?,o@agl&\QPdvY:~x'^UP|/07~12oPw0aJ+F+ODMP~[5<HE50}@!Un#":'3/]=%`<l#HS|Q[f@Jg=pNVfqD:"T%G_Bm8MK?4eo{xu"dD2$[go
4FzTP[@T*lG`M$tGiC/@4rVyrx0:kbA}gvItv&qkRR;G*H7)YZ'd2ZQKtJRte/1jRBRUkT^YP$B`ofvtj=@N@I=N,o8h4h[4M<nyuJ(A)r7:U1PQ05R74J}~\FrUzA;/,kaWEz@:W}E^)7"7n8'j[@HQ?oKMB=da/6M5~=VAHC]PBz;$
9A6lS3@7[mqZ>^)d!"Sa`A_';BHiW%37:U]~'s$<-86+OJDdC_DX:l}}i;Og!u5W"YF6bo=eD`>6@Jmw:j@7s@3&S,iS,fj+9vrltzwRq$$qXE'\U<:'j*{n+xAF+6OTRq5pT_w}P6vq!(!!1+~^p]_mv%"mi!c&xl-l~OR0W.Y:@+V'
?%#r}>{<AD)BO[iES]1y]4@{`03Ha?![B)gk@CjUT8?Xv>G8_/Pv>]CK%7^1G7=lyi2i^4>C$1H)6dw'a1<id%+?0M35Jd!Qd;T;th_XIPx:kgN-%~|*zX?I\g`/MQg'N/FHrT$|kno<iFEJ~7>`)E"SK6mo:$.E>V3w/LX=W(lGCzhF
5-(Y'L+{^<f\J59z=[=Jq0M/~&_*onKK>r&|Qm|3Cg@cTglKE#B^*v322JI~U\Jb3g^2/!v[%!Pe.NB}yw92"_HR>H_C^eI;fZ+3Us}@X83$znQa/.,]vY~}/(}LNW-V(M_6<6Z7Lp>m&w]9zxs.<b,boFK.I(Yq&^HjA=#%@k5<?J7a
66>wRt]f^JPE>K{.V7d(_dJm#~fD>a^jTg2$F~\}2iR'oTGtRxrJCLk96=U8f2jwpV.;ZQMgK8YZ5K^!62[;h@$@8IlFI\JZ5l{t*,'lKQ/c@>q_Zd!=L*2$iRLZ<?I-O5BhMOa_e&(xFNF|KRfOsZC&1,q0Ge*:CKt27Lr'qs7~&C=m
q_<S=GL14HzPb*HdhQOrldBOp83&YqKRm]TCcffYz_TbPsE+T;$7_7_L,VNSwM(bl9oA3F3Wm.OJ@&[)|ggdH2A0a#3Id3Xp]OE2c=8qjJ~vA3XPym0kRybu@APdHx|/lDB@6[mlei7,-YwJ(%.2/.+HU<hic&@]K,:2r,$RZ>d-6l&?
Z!U)9.x#pB~7)Pd60bGKgrM~oQSnb4`ql@LmiOPU'~,#MQ4joKDKPF.wo1dFiK@S@5JDn4g>aPxc+pRKJWY\Ozt5c3ag~<j_sW<aP]0BIHCqqA]\/qO/hzAED8.%tW}^dm>WbEuOr^x8$aZ*:lWZR=LJ.1ajq(DV.a/<{-:?L5z}%1R1
52T_Wp8M1#dFAW,AItWF-%!;PX*D'A7qNbn4FE_GO6tc`]'+>4J$]0TrG;?v8M{~wSAG>z.CR~S2c*9ksBi-hK.?0I_T.IFCWGlKy,Yj_eY*?da+-s!h.fzj?D3~6O@K9X7M8:Ll*4Z:(^Yf@RNI[[\3~?De-#{B:%Ub]=U7PwrB|iQp
<nxvg9,-?FRWd7<"KntT=GfNFdA/a587%IzHSbNsNwf-1'DHP[En{WoM{1QhfC!2%QN)GItJ0)0]+YcDqBzS/69@{.1*Wg)B>1o;Tl(TbkE=*&bD<&[kuKi+F1!]6Ksl,RRQ8oyV;11>0D"*5Lb)y<t5~b;,S%1oGf4U%pppD&%[k+i2
|e!Eo/lTWZE"P}!"~uooicVmkV$NuX.Q(RhnjOuh;zFawkIlAnnLmc>7XhDs\M'mkTZOErsG8<-xni]s%twDC7Dh|gJr8%6V@Wa$[I-hK,d"%=^h-P@^rZLhGFTM$_.-p}`25P4iO*t!g%F"Y$f_$CgYdDkzi.3Jrs]wx;Um82MI/E~*
x1)>nzc_UO;H'!t2NS#cQN`AUu34gk-WBugijJ+;4-&-:'QSt[!yZjL*+L1%pdW9=4ML2Y"g==n:+hCh`$hUjJ|"rw)2dUCVzQ4H[x<gz9'/aZ0pqrDzIFH\VsW\,b?]CnE_Q<hPcMjL"y+zB8.=MT??8pbR!D&R$E6qiQl/EZ(*ei.!
r6Rz|1<+_L;/cH$ncAW,kVS=0qzk4*T&=p82XqK,pelVoOZ{l;.$HM1Go0GU;gPNu8jY%!M/V+~Nij*HL8D"Dc@[HklvT3xRyTKR*^_r)I#%'7PXKk[+3FcKmusl`~!KPq;*(kwUz]ElW6~\;vgl|Zw^r7<xaLN~*4Bxiz!#0@/x#m-3
f^w,P[`n9&PU'ie)~,AxG5up?94__nlc6+\3\7r3ChQ0/2OIHG=Nb2J=2t%t|"7gA";%n[)4\7:(NhB/g#6?hT:Bc^76N>qk#o~slqLtA$</~(0x6g~W".f"wvmj[NGe3q(D)Kd^k4HlzFRNx(H*.{tF+-xd2$;5A}%<xO}aG|)qJIqg
|+Z3ue`$p60GJlS[:.#-`I<&sL=j)0PsEO(QVmL,;I:+@]@=5@i3/Q;sES:BNg[B?+-!mz(!=cx4Dg90`bZsM"aFJY2Tk&~JVDr^N[kv#x/+3(FL#`N$K^2MDYD-!.UHY"y+s!86m[qyl2i@s+HfFuUX{7zHJK[Ai8+:x.7EnAFM;TfP
JyI(b1[J]]*l@#2T&]"P2H{.:nszQe@qcijkQS_Rt%aEh/-Y>D:=>Ap<2K'Tl~q~7h_U|XE?O\qP*OEs@!S4#?A!l7@g-XAz*l,e,b9|Y4J}i)tM1N-`6,ZzM]oJ#3aCITk1Z#%Pw=C1Ym[1\fy0!-RWgSl^SL7%Lsi]Z7Pl!z%}nYm(
EbUU]^~)-A9~9718ccmnUS/XjZ1IT_-6+2E0`WsvrD)VBMY\^m_R31Ejd=Z\y<e,:TjJ#yboHr\$K'Ez+^.[f'$[1?u4ji#71Dj'EbM(^eBt$9LCgsUy\(TDK|<@z.RBEier5)1e(JQufI!fLI]LNCJ6J4U?xh@NYXjgHYia$kJb9~v?
lgTDroz/G7vNjdl\pBNAv4mthzF90KGk>pJh$UHMG3QA7\Z9_M7zJX}T37JVGUv~$DMn${e{>-`d/$JQ5.>^:n(8%U2S+(L{u3o8Osp6Gt44L$n9-<0kV:f(/kin^H|{-zo%(VCsDQ'V5^na3Bsl%0*>/r+oBqEGaqhS2nHonXeA1&l,
Iq`%a$Dn2|GC=CT\lhE{ZC16fUtG'l:*auy;2>OlgQ*G,+oX$u*]Dx`f4-60WHSd9&,)bRJclTL73paPN<D2Fie"`8_-K`8k(lvb_M(Rk./DpM=+9)`IsyJxXZIosBa*7v}$`O(a<v]*Z82r@H*KB0S0vd]e~QhR[SWF@koNTg;J/-8j
,Ea'rb(*?n_$c)OJ&U`L+0M~A<SBlEN"?kPSqse4Q=J^bK>z;+T4\a*\zz$:y)NZ_li3Iin9BU[JpyHU\+UIjWzlJ7q!AC7k4b=tZB)C#uosB5>)j{dM7g&6W$^|x#;)s&0a2+YXP#@K0aT;.1`Bh)%z!2(<76znmZn#L^OD/hb*X11A
H5~I-lc"-G#X2wi57Ua!80p%eUI+-*+OFUO23CfrA0L6#w&rcJoEBZ<X)#Tz6hzMIZCz|^ma6'Rrko\kL_%K/5DdN3`QJcQqZLluM.SQ82QBmJRgV<98;XGP.UZ1MCD2'~4gS|'PitKP"t9a"3:U&IyYb!U*k^8Q2oL3=:Q|0O"qM2~T
RCo|GrhK!m_f'rHV_V^l9X-uY"WXb:[?UN"%D%eU#O`Px0_s?1q:./Ab=PV}#Y|UE)OpfnS%tKqqQ0}$X|@fXx@<S;B^J;u%m9RkGyi%H.1BUKUJkO|]%0@{\Spsz!!ivcdcH[sa\R\Oe?^H!^aJ72M>aYp`{JEv#@hCi\@jV6P6Lh~A
AjH(OL)o,e2UKTZ6%BYrh='e7hD`>*OHYLS7i<;]j)aU7[Gg{_N:9P{BQxj41>N\92=IiL0x'qE"F0XN0>*wV.cK>V&nz5h1[>=Hiik8huY4k,9)A)lsr+Vn72@*6#Txc`mk9)|kX!>|Vm@/W"_b<J)ShWD\:[U4h@''az*}$L_<0}%,
n!.93r?i9"@h9:9y?$dvmBDDpzLJvjQ@h9)if~Y-i>Ohu'xTL-.N{@JM6H+6}->7obB"V]rFgm'hPy<xfs?8W0tVGt`0^}=me&J]/Cw`9{v&,5^%`iwGC)d%i0={;"`^qn/chlR!O/p5Vl8G#'R1^-jQ0L;u+n%y~`.-I?Ar:wRF;gCp
9&)'xn+yRE(OI*JPi23~=Vq1X*2`I>ku4@'1gn[%@TVhax6k0:joA,PReS@T]@x`%/~+cH5hJ-67)7%Cy6YO}yW5c^r!*"/'g~6:sHb8p>P<cWf+AO)E]zcf[uR:3EJH>;SPS-nw+NGdw(QQb~N!Y*2N!cK??9p}3h%6@&55c))GR-k#
vx46r:Qw>.oMpy!E?`*}]ge5UrMhBSIjvVLD`%!OZ/vUrUoXKsGy&vO2bYdTO=O?@XYVa6-;/xWcw*Fvw,Ls8j})9nr=2+5xil_PBlPrYd9G(K@./KdXge<@&bP#6Q5\iAUa+yu"MSeHaqL~LLDyFBBCUTt9WEo7|Nf"/L0$FUq'B8\d
a&GD]QX"SXz)UQYE.kYMO@L+,m;_SH$:+Stnxnbi8o~/r\s7/@BW@k<cb;EBvo*#Lg:O4N^jx2CMac1{-MM:0c`,K~v+N=,afPJ4b~CR`^sBV^j&?Lq`|<3&mz0`pR/w%I:8~dSp]zn)WEk]*(pWsbv(1Jo}>|:$AA/+g|9_/[R\m@Q.
/s;O(l,J+"zD^ood=lOyme8G/~l-Et2aI"&S?]&pRB*0{$?i/YYg`|ndL&{Q`&-$Y^.;KT&~^C=m<j.Y\]D}v8##)U+;<pSHrV$buY5Qm'-<@\]ws]Inh1/w<zC@ZU0f_iRL()#sC)>i+%xz%n!4b62wb`eM:4_UmBr%jcOd!.NIcg-2
8>U9=9S|ld8Q#92LomL3T-.Ri4~V{bG>uXjCx}MlZ0*N&hO"?T;&Kt<q?2kzRGs$OD-^C7Y/}`P=r(97.PW:#g1)7=a>o6[a4Qgwb)k!XOZOie%^InPra#2"@xwD3rS@i+7-D$n[&ApX^{eZBPcYApqtz9Na>6>h]o_Sj1QDiODUZ%U^
gcgs@xV2Ssav?@,7ew#x_1z?t1h*6u<uCX'wh')Gu&R!\*<.*|R5'kZ0{x<sl?{2}`,>+8fCwK}LBe"\Sy)+Zq%*~qY]P?OL+x9n[^^;LAMQgNjQeXcx]``H^#hnXo_+6crVUaLHIM8`Z='2>-jxO$Qh~+{.,XQiK=s|fe2ocNDj<Ump
o|t@gjK=sBGQ{?FE>#[j6/{k}kH_R<<OsP`hZsGGP9#*i[Qgbidsp6$YhRtAWkO0/MerLd*%/K6MDwU\,d7x<h}Ge^%tl2]OSE,UfES1FE%4[AOs+'[(qX82~p)\$=44Ivz;b8jdtBkmBpS/@z=2!#vD$r]9)XyB%'TWc[(SJbu0t~B8
%5dFuv%ID()~Z5pPMbHIko9`mH2`Xx5]u}Ob!3k)v?h6M*RP'"l@Ewz&JK:$\v/2q$~x=`JKy07.F^ee%3]9SBba?8"XRa?<;k^)nENzb@ywdFe}mAK7z&y`x>vDfP'\VHUF>l;5:{n]~y$,Zu)n?[Q!u`6LPan\`fpb0!-/$:`BAT#1
O2um>#@w>IZz)z<9IrY~F_3oi25$3<PlgvDB?/>N#]J+#Cl{3JEN^y2|{,Iec>4^<NJ~;;.N\-T)uFzcp0,LvX=8+@-(/,GJc\]6~)M(r"nZhpXy:b19!E!T&@CVDGYicohH%7Chf5Z<*ANl(Tt,i,DKs1#@$Id9-Ag0/?q^<^yfN.a^
f~9IWO~Dvi;N_'DSTm}9z`E{j0,.[/E?f_UdM*yb)KaOJj5VVw!kGVcv.P~oSgrvOE,]B$GJ"c=nmKDbetu!HT,fp|U^h_rvQZu*C9"2?s|{LN5ZU]t/cfa`[=J;CKL8WQC.%;PpB`<\MB{v0xL}pjo*_f)_Ho-(KlE_tr]mgsw$]V(P
`DAYb|_{jY,(&40j2t}xR*)8WC.Kzj+jfc$x*u^iMix$9as/#{999ZTCG,4o#JX*"9~FbWha$"n2q"9lH|5r4sC9Yks}!O_M_13-@uy\sx5^MBjKgJkB@-5}kN"J.\#o\De=n.o3A'&SAc!u8Yz](2h*#K7{#t$g8Z+!rD?m4=+v%%R<
ATW&.-$CSfd=`:ynWl0`RJ`y5VY9O8jw~tX5QY.h)!L,u{w%|ygYT;eI~9Mwlo~@hd@[}!,Z{\[Q\u2t2m(2^c!8vKO#11xaW%s36`;Z3>1)8%JevXI1!{hSCOVny<}%v8{e2g~`&F!TU3{Y1Mxa2KOCvSPW/FoQ"PyuF_?5xR0P?t9(
>c9C*$\4jk_*F^uX"bypr2W--F|FGJ-I$@+KVpyiD<&:h'tNse[]uJ*l?7;Zlznkqj~{\-1-DdeH/CZ|^i[>R9jPpCtsxA%6SssJ0wK+/5=2!8RY]g`t/^cyoDDBJc*(.6A4b^/c7[|)3-f%OZoGbxnkb0rp!$zs1OP8*>SK7tJE!M4,
-hB}F":]&9:hQv_)(>szRfof$<M*Q[DM[^H8oJv)j#p'zf2a{BXewWZmz\gUTly!wp.G)D(+,"jxo<0vE)?n5n.Qn?cz\rh@VDfd39p]&?/^GhH!6h#Mwi>4rj=4\i{!Vg-4jbMqp@=o`M7H>^A5Vk*z{Cc/tqwHIY5IG_Pba:o'CTV4
kE]"Qv#+=%:zY~>$!B)~tE^B\`tm.`4~JK@tLfh*8r[Zv]P7PL[`hQ6+K{LedL"*rA5+1N{PB0p?W:!wP'ICxRfhlT/"FAx/LQ85cpx,C:s$/&j@nn%&Bt/iqPZa~gCh~/5j5.g!4m%F=^A2SmH@z,3_r0W|=}Mg#rQ#uDxtV$bPishI
s9\20?z*Oy]\[9U=z/*tN+*&:MCcs:@"bs\-Wc\jH<xN#zUvM*xu/TQAUJ+K"$hyCo@2TEs4lvX.\oI=&5c{N1zkI%!uXr{u<P=:4>3~m,3j3!&.]+xrmcaA`v"En4*2.BK)4OuA>3T<L.Qx9fGpIOn{I,HmLmnr'mH[WFW]6Z`pqCP+
SDI39{Fx2O\1md9XNM$i.8-i@R[,0?$VbkX<r{+wmRi?8JAuYd,YmHHRBk=(9OdfkKBS?{;gPq@%]p)h<\TqIe$oh)s:$|4srxQ!b#\LVM#cO^<hI)udWc"he-2IMk`YGgO-v:1G*oIt.azTQz:vH\]rJ:~jA}d8sEH\m'wFz-2}$CA)
9<xhn0tl_0K$,%*m.LQ3f@&/B899}5}1g]I{;`|8E8T',6zE(r0LJ";\C(h.l]NGooW$~.3'E3n]N3-z8G}k<WC@jd'aUG;$PlPMjCTKxfq6(auUW3Ae#+c5hP)8&sbN><dQ$-X24snJsk}GSaU,U{>\A:ow,<;UMx07i)PED]|ITXjm
8&pj6UK!md3s*1H!d*Y;/P0&D6ppWT)Id''d"s2|zAE^L}VxN/b)yxvI{U/492HXai,D+N`R%uRIDsQ^RT7}Yya>2Ig:'}>5"_.T23hq!{9g31.IKX[87;TNL'*!koC.`+mL-c)8?zM3`rMR{wUG(UZ@T`t501[5.JV7S&J;=m.w[?s(
1oILG+:-H?A+N}p]#_7V\!GUBHVIZ6w@-%"3LlJT"9OS.Yh^/+b]nI0utHob]wx9d%CkhjuyxZrV9GVVHr+E6-y7xGiIh,:GzIky>br>~./@{?L-f($${Aa~Ca!X~^H+|xc_C9tI_G@Qm]8uu.iC?wFhH917(*AH/p"Gnv23Le*]|7o?
(&AS7VVDCtfR+r"/XE%(P`4OV8KSp?r,ZMgMrS^c(YXd8%il<TjWKsImhFn~6Z7kReto;zaU]o$Au*y%[n]4<0_1o.FbM(,{25rF$WLoQWY=5c%cdJ7*T/"GCt(~p#*si)0@$CCdeK5+^6e">N7BfWa[kV&m~b;|jaOKDi*)~^tjiFon
xy@hyCoiMicY5,Lm!(a'Gfl6pD\pQ1"Jl"a(65M<aZO\8[*{0~T4kqxof;l.Z;3ezRq0jec\{,S$xn9rp+{Twv)&t$w"'Do`2L'4su_a\\G+`iv{.y~,@([bB-:$},Ly^1,+2w}P2d8={_slpe2V(A1-dXK]!!2.(9qq"[?-eq|u{2JA
NcHZ"8<gj/spT'9*[*%EVG7.@(_ic]^=h9"]Pjlw"PL_F.DKfz8fvBWVc|nULadDh@P@doou*UP]S$c@O^]`6[cOXUjYnzGV/rxYtKNJaCY[,dQB5D;}+sH2OEf=lK`4mN|:j~25x+!q6DP|FY9<1e?29%-~?1cW1^kn!@]$4xsgE*5-
.*6xOj9Q~&3E]XFOtX?>U.x6:j@dIn`'8:t?S>$P)"\OP%Kom14jk&/sjs9hEN"VmZF`>u16:6w-w~3RI<%4X}W<9E@U9YdOKnAqdKW&U.J]>"@YKy0+eGL>x+~|5w$"lRMVr_(ZMW,H`;K-c|Z!Q7q^uJy=5JF5WTL6W`,)?tp'&vSc
yT:~5~D</YVkA7m-g7yF;+vmNT-z3%A>cp-T;a5oKRr^-WES1\,aXWs8oID'al49`4Hv>1'Zo-Y:L+"hip%^B_sd/:sH{u[]n60\EMbG12/95q&,r6q3C)UV;LhEj#U&O&kL%8[TzL7)Rm:++J6s#nYn;\k5FFA":`V6Vs,RR5GC.H'H
mE.+<GY{%(4Ng3eZ*Z("U>qFYdZ)[qW_8$z}PA)nt!'R{M5i3=WN][6SMQabHJZL+G-/9)OReX]M.0G\Y,Gx}$|9{^"Y]:N;#-/!n2J5:}pWrIX~J84Coou">`>2M&=~U5;)?`&~G4E5scccoU"Krf7*X7>a2)l]c1=KT&"L}uEP&dXH
_MhA3X^Av]@\m8dFs^j3/$>r,:w>"+qnvFBJI+#Tg/23@D26sV6G$<u8{P6tkt|I5't+]tw<LES@QGa#->?$:]B#eY:"LPKk1&5)b$!ImL'@{1L6UF4;xk]LeL67sy%]G~=(1-9w{e~q>}|0rJQDO6oNgSbhqO1adQocL95:BM<>;G?)
mVm}\1u8l}^D3SDX<W%oQU3xRlEyG$){W+4fC~N[((QX(v>p)a(Xo]DPLu];0_Ho87IDcds:EzsQK0#G3\/zRM(CG%&U+>(4`Dj[Su63McTso*%|.9}!pjyti7;7_GVic5YplgcZ#!/6{bC\SpWPFGx;t_0qORt&j-xzc'N>[v$:&_dA
3vfaWG6#]c3+}+!4d]gXKZL]y&Bg>jDRaZjN3WUhM$n4LY5y)//8Mzk]Xl_+["m(O=`xs$^6sPLf*E4%Qsfn(s{Iyvg+e=;Jy:K++0zBQGn=&WalK]#(hXftgF&kL_vD^b=4&1+]v+vAQ.Z3fDi;mOUmnSiR:[9nXw~LHjTj8U\"2u9<
,p){|}Bi~&Do~g6}-]/*p^8Ie;9qm4TsvdGAqF4/~m,T*dzdzAzke!_(j)ru7*3l%J0bIGGj.0}j_CMKB:dXE4Z";:vH@yCrFJ4s%8.7ccfmN%}Y`i7O'$Rdb",3/}zD<-h0F^*$tlp.@Az6&<l!g7;%W5GC*`kPXEF#_Uw3/8EqL>ip
wvYk.L/LTGQ;a$+pc1?<dg`8P``(2).W5os4PBi0`NQM8;0z-XF(gH;dBc9%oM}'E%E~zbMnWG4<PeG6=$ONtc@;l>/>ZYM6H@Mi[Z+lK[J*%V~466Fh69c5"fMBvRFjhZ~dq/Sd,sEaL5"zQ0)D?6N,:Yq<zCWD!KY<ww8.C[d9T%R:
F3"LVPZ6Q~?>L^o,w.fe?YuW|Kc9m)y1l|*b>rcAT>]ET6ElGCwR$Wx=}qf]ba+!E_DlW~BM:Q5aE@>tl3S#7I[r`OoZb)1Bv:GWstZqR(IAi]8$Tt=-M_9=ohPl;>#i+fW)tH!ZZl[k>bSOefE3%=F3yX@%oV<5(::g&uhWQ*v{PfB[
3SKaQ)f(KfL&u^Xj}r3$BBk(UPI7F#X;vojWXvp/{Y,%F:Z$SWaDNvgNRI/*^Fr+JTKc]qv|@0,{Hf<dNq;:cd|;r>Q2M..447Z?K}m1DAw@$i\su3Bw]:<)SL0EhYn:!BWGDtezpzGyCozfr}Pe`p3La911e{QQBwr<`LETeO:&ueGm
=hWo},tLgM+y>?I^C9p3"HsTBQQl%cu#,7HS%2OQMQk^kC)$2bxS%/`]Slfhrlwpp\"5a1d$z/v#=Za^,s645mE_!V/h.<!_Mklz-tF]Zynzv:15TQtvrc.htk<7\>})jyTqh7W9,f|l:y~)53;M%7q{v@5Jv(n!"$`pD!ldlF]a2dg:
%L0,0Nsd=B;Z*zY9@\(L.];N]G"vF`vPKJ-}Zw1K7GO?K~uX~7ri5*xCLV^it~wj"kn67oe{cW2@[O&qCO_yl+)Ex:C7oyWyif6,rv@(8L?7a^J>Jr+T4"TJrhDq6kx39H*nYrL]B1`Desi?{&,E}oem?K.)]BE|:o%#(`6ol]DVsh40
4?#`l>r_u~.;fwK1.>H%E"avjlPs$OeA5/rfOUo;3_E6,=mC>[oUJpmCRphl`62\D+'9E-ZMoy7+[,/fo22HEdwY#H==fY>pgr/?nCqe>Pv.@W*oj<1+wC*)m.{YpiQyV:y#Zb{LjuyxmKjt5-n0:gq#M.tCNa=iO2IpN%3^I3$EV*bB
0v?my;BAARwe_c<]7%HH`-o-^PAHeF'4[\?G7AZy4v=-aj+<c/1;=N&{B@:>8Dq\v*dio0Zz:}qCHf:GqmVIdXG?BhjBBk^H=X#9cR^z0f3OMD}\Wktl0_xB~2Zw>65zW&#"^g+\+&RHGQ.!gC9s8P+.*hd?^U:`Nm+/c[Bv:=MDD;[h
>bB=yp4+e5vWHw(cuIi-JCf7pt&F]9G}-FhFi\POnvV]'>@QZkoL>OuTUbm>"WxmoV6!xNE#79C)xyV3chC45unX`\$M@A`u,)FL`>*K~.^T\/S5FX{GAgX6}o;*#y,|g:9PI>2,6]$y<^Ok2T"PK)a0m6<*hJD$'2J1W_V>t09A[~[-
h{4<S`#xTa()w%-BZ?|]fU#=45p&6#5-`l5@OTk(Ij~JVKjw.5[|Xw^&^CmWaF^G;KJeLdw'WFIhiGm_jlDBXkXG'$D#eY^)81@>I0ziW0$0EM&,[iGqD%TddRZxLia2ji<e>;C1tvcTeJwfp`VX'w]QfFxRQpZZ(37ff!KLmw4,e9mj
cKv>,b]#DEhP*i3)*`#bqby9lI[Hp|\7OU]:S6lx`|xS$E]R6E<QaDX[@"Io^3zGV`&aJsI`jNNefr0b}~!.1Ee5Zx7ZT`i/X%VzST_ZaN9OPDd54"'EVqEM~I,Jhb4BR$(_}FJy\BQM8@\k"D8WJ<.dk>I9MET4gH6QX!-3JN4y<GyI
yfO6A.}kJxh6Ba*9{bX#FpdaW>^'<T(4kFnW+;dLNRNZ[1zVU]ZclbK;FK[b]DK_]PQY^x$+(H6/:Yw8k]+5jy_OI[gg0Z'+D"|e^Gg)L;2{F6K<xy\AdCaNK<b%9niZ6QS3S>l:wuEvM.h`EkE4oB*-yCdgs8*tKG*_#RBtCNH`3%@Q
F`'zZ_Hr>){uuuB"7"-;,<}=1gt_ci)=?\[l5=LF%.CCiJ+>20k"~S<x!j{V2r148"9R|E4]bH'~nV(~['S.AJBDJUMQ7QVc^&i,[?mO\E<xX@Zeyk;K8dF:rZmQWx1bRpt>%P!};u)(Om/U;B@w&e!]>QN[h8fx?Y4RKkt(|\@u%7tj
{\}0<7DU~YJBpg{PB\:Lf>XQ3x.=d)*v/H$jxo3#A;]=-C1%f!mn(yLU^XZ>@W+)1.$<=nDbC[ISk]dRE(gHM}#"cJ%+{V0ksu`9JM!v$\usA6>r78V.!w5s!-{nU2Sy'^KPM]'Hr)ihUMVwGRXrc[D&)aKt*[>-jupM:9.ax.=|lq/a
*}Mmr`do@LtDc)Y%{]iQ@?i#Ps~3LZ3l|a'\:Q(`IFm@]"w'[/=M%#H?-HVGMMg3W!=@4\6U?<3Q|VgZ2%Q\!LoT=MHKNIb$;TDPnB3vciQQr!dSjJyr`..&C7k*(Lc~TmF!B&3wH@1xfh,?e5k{TS@^J);Q!m$QXcV!Uy5}~KUhc[ge
oT,~fum0k+WuAX7,]zNOySn36=RFF?~L:H)!\G+kd%m\x1GFdWae-9k3%+^"'Y?pUXf^MS[`+xH`Ef>0%0q:_.b,"I__H|bp=sS~7.WS2!Y<j.*^Q5)c)_?Vc!;+'/s*gmPJ|-YGK}Ih-,=]-6<Kv2r,+V]hzUGf/_%6{=$ic>*pV"_2
gyQrBL%9/4g_zh/564Hg0YWF;%8Ot4Q1YOQQ:'PTrCAL(J(c}TGk,,JEXdm8%KMA"B7]Ttc.0&;'Wr~<{kA,$7t:gOMgp9o[c0!_/>*>7AfbG)?HsFRS`6D.76\:B){fb[7Q[1M,FH|Ts.rDeAr{XHP-5D~f$wTh(m1M6gn<EGU+h=yq
-WL):ZE46befIy'i!,/xcUfx-f%tJ-pq4J(`l3NKdHoDM9ur!jQtSWpAp~b@EGCFN9n\N}`g?>u4n?Bi@l(=Cf^[Ua(J5lj3'#r5#}r!*Q!<PAr4Ib:hyWtn>M&MgU3%vO);?74yj`#b^)p_&eeYB*O:S4D!v)5}^PM9<1$2+:*Y_D%S
#4OJCLF=lQY3l_AxHhU%j6Xvu0Uy;O9+rH`aJ?S*~1[f5LJxc#yVNgMWt\$%lJ\+/FvNZ:$AQJ&)aHBmi?;`1:76m@VL+`mdEz:^p]W\3w*F(:{n,}aX_,kD7OHgy1C!3W`_77._683l8pG8Ae!o}O:YT;~h+ITin7/xGwE<~Io[itT&
8c69@/L78p"T|a'5J.tiy[I^&l)AIte&GW|IbRpq{C&qOz<lp&dttnpwr'`zvOMItcQ>z-<nG"s,I);2=_sf)3*WO$o4:>>J689?F83:u=n3-h+r]NkW)MZ|]C(HZq_RMpnWps|2EF|5)"3'dnHhz<SsVDGpJpnV3E\&KVvqib@lTM*:
DLdcBR|mi/um1+x+q`D7Ylpe[D4jT>Is>v04XOR$v58OR5^NiO}b1#o)6{8~_-4gKjp;YR.]q`$fbH}v]JeD<r\U&3vv)4u!9^rYXlZ%u_FCCNj,-(4,w7;3(BVfrn/1>:CVB$`Fx}7{RzA}Qc@I6feK!jxZ-K*<ep3*-"*gDEF&x5i&
wt'n=$Q+Vj`Pto/@:la#.l~y..M0BOw+v]I=hBxyT>mo1{-xM]K8eL-w1lAL5<9hGN@|s&Irt7'k3K4B=*ShHbv\h|}0ms@f!%8G]nU$%&`UR:q)BPVcwT".'7:5W3?BTB?Fn&:9fk%H<O@51I3~/THT8kwtKL?Oepo?"W4<&dVl'%07
\t,i$M]4[H)^B`D";:1A]$H\:I@79'H}|\thrX]-/;Rjt4uG|s`Y;[ph8:>'z7#Z0U[WUx*!MB+#s`<6y6\n4b[d2E3j',E,%6B7eC0ez)X#fnHgOb)5KR_4Qmb/}$c>WQz'3H*6bTb#nEr{-s,1soG69Hf&U_Q$(R7&&Z>'}7}|>*g8
U3;9t+1iA0<6)HETLn.=<48#*Co<Y]_1h.;-#iR]bmk6=NIgOUyM*DEhU/2$+;@,}_kZa`:,?v"1i?/Z5#=BVw5'#H79FdL{I)ri5)JZn_;ybfUxfFqI*:#JOt#<uVZkhK7Af08->-qlPilt+@T6a9J}jKw&?BX(tt$.'x9;r%:M,A.U
?y(P:]3JM{eKqYU;i=OSEH3\/-^9:\,J?m_=-e&12da#jyTPM+nyxhKcw<!@{k,>wP?B)FBqu=$tH^|w[*E-O)qTyjA@4/;[n&vFio2|o:{5-(AvWN}V|,8!O\M3\yifcy,?GyD<zK82%sH$)0Nxv0ub5U)P`t%zjJPok5|2G[\Pq}8>
B:C/=""|i2qDW^&FR`708M:Ctc<'^I/R\gIOdXBAu2"HvVnE2Tasvb0j!F:#Xw)jXbN[lLN--{z{&8wS-6Mw:{s49~>/~{|TuG)Ho904;bF;\$F9xs@}np0Y/@)7?S_:g~hn0d|/Jr!mV[#@6xHF?M#J=@j)l4oaG]y_#o_/MW4Wx6~M
N<yU4'NZ`9_`7d`BA+i*m:RZe$fa|{kszR9<12'F:E$nc(K>a5,aonV%zozPWSybFHoW^H^ECLx9B2^/;gA9jV@g&us$+R)vV$d39sP'0#FQBkZ)^%.UQ.P!8x&vMe5_eA=-"~?s_!,Q,ZU=a0<iZ)R-8S&,n*Gv'g#Lw}%V8b&&Rv&<
Pi4C!&J[J=SBmU?T{#QGy$Wu{<2K.w3sb!c6p!j'SX|E2Sswc:*?eubz\r%O<D3?7*WLm?d2;Y|.&UD97f1{xlgh@vdeEI1dMK2:yo2r&D:NmKaKsl(:V?@s;Ch-")5#.H>X>,)v^k.IR"R=Ry5k?O*5:a<n&)+'.n~hOgY>s!q!CEHf
>B-F)WGuj1%r+Jal1_PeDr'v7##s#G#%x|^Np@xG4jB/!2`[aH[fD?YvJ6Mceop;~K%6gT}tROB!t_TWzO*#W?MC(n#/Og4-[O1FZg$A8GO94$D(M'1Fh@4wh)!6F{CYDXr+#CX*`JysC]~WH}i,oeJlX[CzMe;^5:].gP4W^PgvDx}*
nf)apabFwkTF[\bLxsHW7>G>,GC5z.H8BD?'uurTIx.M<,f9%[5QZVR/zRcJuW%DFc0^w^~~{\=Li:v/-k]/gh\f~!7uJ>#"lsZ8T^g&Jcr6U\*W-a<-=#0dbDxo(h2V4zGJSsR|^UBceWC-\CT]-#\H4EjK:zY,47\vnkDV3`Pm/3~P
.t3yeumX%GP^)yE`k.\LfJX([AkIUj3#n(@O0,3#d3(8](R:3kFG^wA4N3kay@(p]$Cd`ac}WGqdah>GR\`j+h@Bp\(L+0O{U>D#X"ovBdAY,@<bol?*}+trbraN_i~$7ywX3E1.dnTf4}qzTFNwc,55*%'1yQ|j"]b/.N*~ig2zuF17
I&u'&z^h$;PnF$xZ'`'VGTy?!bs5z*?WCwF#.C.3Px3q*g/B_oQI[)Zoe9o5iUP372Bsl\B+DZU&!oW1RAOrK>HTkG1ste,iz>*_yJ-mvDj&2`/dfe<GTO&5h$A($tzq{QIHoB15F;WI6']f9XP)I)@qb-10xG^D#:s=G{~d>Sia9^CI
t,!f(Ai\:7~%HWkN,baK/iLEke)K27(fn_=^Pm`5N."%G#VCg,WKRo3<#7)>m*/ZpS88$7E?]Q}O?]1t$^amd*r<SIXj8iRq^,k84r(sR.U[+NTO;yB'nTs!z"qFuppp2{I3Pd(C_Mo#>w5HLq6*v'f,O;u>@*T#.C13&.C5$S~daNV9
Pjg1ldT6[1+V-Zecan@$lH|y4'GDy#T9XVZ+H#zDU<ERIvvWr7px3`a'Fvvh[1m*[B9Si"}Kd.=%/`\E!cae]$U\y)HHr[?r`sc@{LqoIf^nA+L*`_s]I]VT]o1\OI6G|BK;=x7Vnj$uO>V9c{zTv/.n}ZR?aP'N:T~S0L1V;,a@v#PO
|u}OFk6DdLKDL~z^=[Tr1E:JNAERm#EbZ<n=ssxo\auh%:DPv&:;aS-Cw~&J3E$#f>s'{/4,WXqnQP2sm\i:8X0G(B5vFf>SHE=8!!y.HC}?oC948WM=Cd^/.x5c+Y%\'qN_`MApg\3+6tK6{m`qz0>+#pJ`$NB>q5*[VZr|?1be^vLg
r+b#RzII6Trtg{I7<4y2W.~^-`Ra=j~Oo;}a,x2";_6+,/U%@rsK{#x{+=*"P3dUUM#=eI\P>{ZO*Blhq(=}ggKJ=>x!B#4H7,z+8!X3vo@}t7#L:7!(0M#/uQ*l}lKk1iaKoiNdvw@Z*Ab8q=yt3.K'E80efQDXeYHBJ$Y)ci'E_=V+
L+63XKnFA8Nxv!}:-klzo*]/jm\Z#kRF_g5dwFzKMc~X}ZmNF%wk2ow'/TC~De-21?S;Kkjl[;h/v_#e&$\Gw2`5iI!}s{t=J@&{4d)U?}AtvnJg$cs651FUF?@RkZY7&SU98Ojn]NG`WNDZ@A,6??w1~i(xKgVD[EDZ!>K6v!0v*elp
EZpC_>:L1*@8918F%R{U2GY$`y}#i"zr04-;}&zGd|>EuyyD?db=l'y{j+g!,4ISU,qEv5cPL"<*$+NO(}@CTxlk(B{Cm#(YNtN:Vz{'P%`7D;Z*_3fKzTAk{.K^.oC7$y<4GN@H0$.ovP<7>a^8C4=pU@m78hHDlWYM,aS*b"EB;sN1
3jS$e7qR`C!FOGlmYz)<N$gBeo4):wdA_zuZrC"aOU<;Lk<<u.x(41232@ZoX9m9kE)FUn'EFL?:]JDJzI}vJAQ=e&hb<T7HUSq]9l9IKN3Q=.cMu}pvFrFE?L#^h*@aa?Xd`v{sd"Y;(cVqAy\/zvkk.r^xBY)\cM~>53:wWpy)ifjZ
~"f%wz4~ay`)Ii;c;s}P/h||S!oS|lA:DUu#tU`r2dJh;W*jGJq,,u$grz9c]MwqCoq`U#%o^UyykQNZk0u;5P$1yY.:'"`e9,#-bN{??!@Z)N:Q)QF+uXA8-w~m5O@!yKx4c#W@QFf^8T7K`nN#G\mH>/Q=<^cXGE>[>yEV{"]K/*}H
hmN'g8,w{kx]Iu?rHe#CnUFzF3[k@ilac<(p^NWm'4P:ZV[m.kqI1<6B'8km$Jor=Z|p)KVi?8R&ce5P>vuY`<xHv?KK5p+ryXsjk/fJ+z.}Si"6cS,R:!u3i2g0SME^17\oiJRb@\?/*YIFb:wS7id"Wb_eMsfH~bG>EyaZJKLz1H2f
rCpIe5/uiHR&S>:Z{C"78\:5yT~'@wJc_r|*0.X`8IM4gScwr7@Hm+Oj7SFLMGGH\hEJ)729;M+vxldq^\F%1>p9L'a*8^/_-!EcUCl:rek45cL]IAbsc6WPPVjLS#{+AU?F*{Y)N@z+_a{)&THq]r\%TY*Ws|`W->5RqfNU2eVV'}qK
V>.UZcnnOw}F"RiGH^)WZ!?(Sd@{,zy61x}Rd"/6G@<osibMb/tIUAmq+qC(?g,DOK1vWMox4i+qhtdL6d;gW'->:-QG`5eKM9y7JI]:IJ=1Ej"b-Cwt&lh_4d#}b6HKI@zn\>s<|q:K'%*PS_kRza7o"+%dWC\T-[q7pL62eEGa=]4m
D,'n6gKz*3%.-#S4QoW!(9(]o{(#qZ#x1|s"F%QLMS(`Z3aZ7p0Nk+0C-4}Hc8KQ8fQ>kba.tJhOk1F!>/r%<,Y2w*{4'\4"qYK1`{P%:~.=[g#S.c}Uf(TPlhDG*9It>>~$55Go|F(qC,Sq)"/cr)nlY%S|tj1o?|xuYe$A(>z3&;fK
k}/re[>$)&ZP<Gu(}hljvH)I5@|,.XLZ'>>d5*~T7?LQu_v"alt2@ciHhs!ICX8HtD{{FC0&,Dsv<!}Z`.R&/2reuy-_5dOs]1e1e,a4[4~s~HYKOU>(?\0!Gnh@'Zu}@O)MlP0)5%Y6},HLxD+jauV&+#@nVsD|&nlm+.FC[Tpb9Fi5
{,h..KN"w)_7AbXC]ISiu=sf-W|:wNt3`Mq\fsFYR||c}?Ei/,xEDo"c&]\8Eis6{!Z-TqmCV5Qs6LW4M]~r&3`81:t7.8sA](Eu^,^h,,*O>b"u7XwTepfZ,2tlMD}N1$h%'.4a95"u)tw%gH~<&v#_0#E;#}i/H6^7fTk;RFFOEvK-
n+6usjcQ/f%skI2xORex^*Y!YV?l'.@Rh6Vpu,)3)us-@9K{VL+OY+P/1P\y%=90<p{/|+w&"fF)Fs[rmka<TxQCa-Hq;U!WZ>4R{FADQK.tUq[t]P]XU8NG%W;8mZ9#G7DIx#Kg1@A0-Ss9occAW6VK.33-yUUt>2U8Kupo)J]={O)/
ymBvaT.WWh-uewa<cX1%bPH[=84??PB$(]/)qDiT~=9`NA2*IN/1x<i9K:I]<bq=/.s[AgCbC7\zY>_A<p][nWGaZ.3T_^#!V0zzQjoJhZ;\D+VKnE'W2`u;#}_|X{c$+o/lqk>I"x8${3jqVmk=(\A5&>XNg,&5*RX`\q;$#l+Gv\=A
D&?QGg>A^xkeT!+jkd|p8fu/bqp<H{hT,#IYV8^6l=,K]pF{+j62^Mz.uF4'(~Ae%`tMq*i2YiZ]2w:r:tZHVU8!eRWx\Xg%}-iBDs5m&X5N7PRty(h!>akFeA*t<U4,lg,g#}y9.a~^a./M[ng'|=FD"TWN&rB2a5#eB6ow:uteZ#-&
yB?0V`X4fiP`f+@}74ajT(|u0nj{ZY/ZD^s#;+O~0~!,Y6]\vA(Yib7xw2Eurs[GsGh'g]zWDq^Ry#&<9pRRLTvVk>77Al.0!OhB%C"'@e<)]Lx^uJc0@YK#\%A&Br$Mj4z\`k|Cz0U$#/-C[.[Z+2|>z\^Y+Mz-'z(M(-Qw*J9$xVzY
D/RD:vl9V:l:B{rbL{]/cUQ*@}*@wM2{'M7OR.e0K=;\{k}9,}P#Nx1MnO(pT}xU{I;'nr@JC(093s&&M'GNM,Z_2nOk0^o5q:[0G!#/}9_}_1@%V1r&@T{\(ow3e"2'?cS0qzA\eOY3QI*?>=pbm7~x-UV`U7uI!L>=jn!`qGHRtG(D
Y:B"B^%sI>JX*!^CFVOdCeHXC3CsD/w.WhKRhvFjT3Fcu0f|:f:j<Z[n_yigx*qsf[G{""5.BWvn:5{p?MB`PZq!pe^(-l5z1?z'Y112<:4{{SL%a`#6r|9GA8*R.*~_!O\iT+;KD)_U5H5/=vNQ}X|49?S=H&0,cg6MP!NJ6~bdRDY%
rpTcNyk"5m)}ud?.v2x?M?PmbW|n&.K\]#;G&Owm?[X,HOeU,tfN'o*}rSH(OdFt7J8A.c9Q?CM7NU"eAErDy+)IV[NDTs}Q/Fd-x&S=zF"OY>,,QtYSwL4XNo?DZ2Dd6MIB$4)gL_X^^qHQ1@z0AZj@]Ym3C~3cp}X?ha9I-A=[{=re
l#j8|BXTUk/=ad=k7*{u?oshXQh^'Myx+Ndsm5u5%Wx5E9QrD)a1n>Ryl#+{D#,_A]wIUamTg}QB>oM9"9r%@157OYz=x,k-M|%(4^2rL0Cz:`6@4X.Y<gKPy},JZBh*Bmp`VUI3";.`*a;RW~}~vAo(4*W~o}obF.Ca{jI~LCnSS?"V
O?<?[5!Qu9/OUU{*4+}M2m\F3XV|B8OKll"[,,G\E\4r~h2_}pN2;j<!k-?'uOy`'ehKc-=8tN-$*WPxc$Ch^;"06]ME4{ZH)fJ7cd*(XC.BrT98.v&}XH-m"(Bwv=:M`m&o#-i-"4j5vhwA]v;Ko+<hsTMTf(<JtPERsR0-0o"Negw^
qYw@4kh`3'!b:>A7q8N%$^9>U`=5f{Eral=Vif'Ofv\FG~sn'3J8/Ah*,1g1BX*2XEQ6F1#(/3AuHx_^cO+A0}08(qdzcy}|6dRv;:Jo3K#@|9!J%'>ne"]6.9PtAy2ua^sa}DcA).4h+T6:eF0*nIb9l;gz'$]|!I)]]WfX..8tCXWC
,$>lcjz?;Y*Qf[.~FQ'zGQMoudO65vbN.lTviDV21;8?Pan,S>&A(a_.eJ;&8o}[fiKiNVGe{oejw\@+N/O<T<=P[3Fs[xOt>a<1<gZ$eoy]ARvs]GD\\LE]v2T>Z/\%(8]c'<H5oTKaVxvoD900wE)a.reA9U}`h*ip51W)K|Pd;).^
|[hW,se2^DSK[0(bfT/xOZK$P>#fjaN4Z}egRnof`Zw.PCjfm}rcH;o%`h4+7[@'=*lwN77u^Ru12#'xYq,T]/wg:WoH$gfWaVYFLf&+H`xpx6%Jm~.1!xgayFj)8z47We;!p_k)x{57gN/myJEmb?F_r;*-?#q[DU^,,{k"3QXay@Wk
J2qs*,3s7oU(I|(pSnom#;cJW'V_yjb]T3NK3qh_a_5p{-*kC\u[(fs6,ii8S7!W#Si_$?wv\duxjo_A6~>vAu|i-T|{T3CzQK5~st&I~Tbd';B%(>SX!}I[">7Y:nIx0i{!MJVa>QLamPX5z0Tv5*Eb!YCop5<ZV'(s~wn{$GQ.;.AI
Ogo%QiEj+f(!#R3y?o-YEfJ~IS3?lA}^W{HF!J'Qm)f)k|qJVsu*:<L4MH--y=gD$+6]s}|U4!GH7|)dVfq0Cg/!Qi?GBYQ7ep5lS`2%SYr,8-6M'^"m^Ef6K4-5YWLT${/AE2!p=4>\'l]l:v<w^(Ll76!e+R~P_vD9uNo+9d|sKMXB
HkG~Q1w9kQ?^>##{U\26PD\"j-{x0)li9ee<y9gHrSf?tQH-bP5TxWS16:CRJX%2yH@gZ<>zqIKHox@NLz-$g*'-bs/F"Rr9H.cicF]YL;^P$iR3+!5|HY\r6.bQ<Wi1o&ZVz`I"^;m%^ayZ7ui{OO;mWIuZHGfh3P\X^CxYy0T3)<BW
|vV-*sf5*_T8m+oe!6)/lbo|]zu`WPt12JU%ka^c[7_jwo`{K7yqH&t:a!zWRJOUXH>AS*%!}#,Bo#az*jK`q[w-yJ`4pWK2mOq?e|n*ON+Lii!+uKk_n>FMO\C6].q4Bq!,%HYaou_3#ac5@>oLSka>|_DNX`JSLF@`fXcErEmMm;q?
78j$=DJt.3zWG=]GPyB)N+7nRBpWa]MGtmtVb~TQ<IMW6H~_)3;2B[!229kz9-24}gf'Y)s/Kvi}5gLzGukDeQJP86vuijraSRs#=#{(7O6kyH?o>l!cOynb/W>4pTpGSZzODhMH:lke?gs(YLFpm!f8@FfJbQpBEGA8XScziCTOTN9I
xUf*x_*A7="pj'\o[T49<ol{SA}u{S5KEUS7n:7R=}/pF=ZDwX+HPZT#rdJT?]exWW71,|9$<g;T9f?->(+J@^A?(N>9Nh/N#?kp=.fX6]=8fW42pC1&Vw;is73i<-1KGAGb3H"rj4QLALt0eT}9(!x7v2Qzn}S,DsO~rL0!2y|LX*u\
^VIVpz9_b8Ny=z9f$/6j2JFIh"@2H80>XNMjS(wNL37fAS;#(No9P+%~_GU.Q<N/bd,i,Yxk.Y;\OXB#nAJ*)+xeEXf0EV{.'d[EY]P-`~#tPJjg12::@bpF%q1'c\WH->Ir_SQw`~vI+'}f2+(%Ay"gG9DHPUb?~kYjE}/Dp&@P`wzX
@?~X_`q;x4u=|(jj$cLvr#Q[1:-!{ta"/~gS6`[&q3ZJg5cH"g~7_~7'AOCT!A:@m9EI3_N7GMV#&g=iko>5@[H]wgF8Pfp^Iha"6CQ;w2-6zd6O`5h~c"Wim)6tI!%i8.QLe,O;Fp&gUJf}VZkqO-rM?+5Tv5'E0Mxa/MX7v!#>H]oL
-0?5#g<}qD+MmQQSq(+N`rz~~m.$3blJQaLWp/Mt/b{#~&6CPy}LjW{aMPG;6]q+:;78(ifv4^U&~fzgNWqk3:pR!2sAFfc}w"GKu#tMq|&Fi]>_c["yO[7bm\,PF'8)&0UbAnQ1c^`r0+R91=#$`Fap5Jq28N3U4Q$Oi@E^192x7_?M
qld@j=xhW(ch$Y6,?a.#/QvU[OfuZPnj'mg<)?q=4?L^m0iL[c'PI3}tSsCKb`:v!6I&%fSIz}Y?s"&x-pIg@\[n5rg*32rtri'wwh@m;a~kXrExID_Z6eBmHuq}B5BO/9YoVp@H4iM?Q&}HQ!Fc)CU@^Bmr!{w<SAvUw~(:%d{q(P7F
%zt}Lmr-\H))UkvtiUJuYPMCq[ZvkES%#)E^NLm,U#hC_vPU>Q`6g<;1K1)w!UqjilGAq:bK/D8-9}rLm7kUh6Qp\'OKcJ,ZSv}<2Ws{b#UB&3`&C^d~LME+J\S#W&,0X?.Mm:mwz:ALQTk|SGD~Uh}AhB})"YUF59]#tm&HecFT4gY.
(mUM?lr1[t2:vLw1L88+gL.(NU8U}<!d^0Be,wHq\zD>-l]B8_ckaA+E\_tN{9wWJ<PhlIZSXagma_+SHK@2`T^c&;1IE)'.8_e;P:fzq+O4+]z,Q9;bSi@&j1eqMz*u6x'"m8[mQBuWH6S+/qHOyr:@AJ-LO<=EXysV\1^$k5AEY%#V
PKvvnM|1XhdU+glzNy5c)fq/))ui{"55,L?U@`!9_vmpG7ziB-qB|0]!Ech-],<vr4?HFMn|zx9"@_\J?mEzCj-EzI_;,jSj/+s>$!i]Kx0M_:T%4}T'?_^,P/d}sa}KCsCl$KC~Z}P|VxAa(oA.51)qOPsr4me^];p6uDy"\5Fc2{W(
2H`j'nC6x1-\PD*2rGGAqGq3Z&.e<obKCrN:VSo]~(%>UTOkq:mv)'1wGf6Bh",}G5Y=`k<x],&dwA"07bnutn8XP1|o=nVWN*=E|DRQO^hl.>&I|&qA^4<d85b`V.}M]0B8D2<J:^iq|]dnWP?=Xd1`&cz[uXqn?UD]xf)E\-J+7#L"
]b$#PhF^YiDMgMO{AYueO`m@R>]{k+7B~ih'~FncLyh52tqi\hO|Uv8lpM6u-uetmH^+4ImP[MSY5>{YATrX$DhbY5#q(&xz[I"+N]8U&!ZKE`3}rP\6=i;8rq22^KO?r%{n@3>Ku`,C%HY4<:r$G=L2P]cLVR,e:RX{jtzjfMmc3V-I
]3uw~v:QeQhiMy3:IQC[>$x+g/cD+m_O2K]XtqW0@<0*k}B!{4.2tWdwMsbpVwm@457!hiWY73^v9.z;cv<`[e[">P|0'&ubq_Y]2+,Nuf,8X:6ogOkWb7}bVt8aKW`${!Ac.,"[Z~RpC[ln{gkVN1iah(>sW(FwS5_SA>CGZ$n~gf(c
nFKW62HSgY6Nc`J#s>;`\_,XyB-d"t/8hORy-+:e[Y9>uB4p5}Fp{CkMlL953Ey;3E<h_`-[@~>J|}3J`I[ZzHZ7XTi--0(`nSQ*cd&HO|9aBm|%b1s[Gz$tN-0;b@xOj.\$$S%3m)~L3"qbN6TA=cTq)n?VfM>`Jt|@_<qJuO}mbR^$
%z5D\em:M5SUJc<.xK`A6@sl?Xu`gBZs}^=*C^vh8(X&$xM-]J}Cx!fjy*KI.sU{"i]4[JnFaA?)s][o/1Z~J7s@$jYv6.uC;+RLoCT#i9^a[*_&_1{B/C2N_3RyR%T9b};T$A9nHAwxYWGWpSVq{Z4AU%r)@lr~0?],YPaTH:L>05dp
n)n>k|px+S[;q~uT1Z'qN\.9mJF.xvZRf:_dB>.:POHPVAj^VtT9EhEOc2oAhx!$O6ns4fse,J'zes#<1T(A/W,aOsEVQ}M=B3<IJm|;)%d8tLGB|qh$Ft-~Rj8{]\q[x4=Xy1l/1;R6!X8'AcH|!`:DwNsY~lnmHK9rqq2[b&!T<Ub9
S]";_3;a<((n+81#!MINv`Y4R@]bwb/fr8elrA=pr?F;^W^kgJ'Ow~~b)F6<MR6|,*F(Kk-3GOY766PNZV3IU+#XLmE'LpQ-tDu7Zrl,z@;\YQX:za_>4k3CaTmpyPYLgK<l+>v)k\="q@'2}/`\-wV~GF@"7/{~JWY"d2U!b%\]];.:
]*(By(iHPC!x$dM=8vw$>coQIS5{Y"?@3-[x,mib`j|35ULt57*X_7_Lx,&,iUpM3BT\|nO=9`)vTG5+L\M]M2C.EX#2@~4;Tj-="K1+vk$ln2Wu%ufE3PX"jK0kzoa|rI1C/sU18'OFi"_#21.slq/:6G$PUr.>I}]h'T~2v|Ei6=f[
ETX[,}xfDB$CQpSjU$0{,manC_6d*i9Qy)#bNwE)jMn'$?:WQ`+D\/tY=[nTJfBtG&o6DUl!-PM__%N%{`G~1A/HBStYx'H$C8G>~$#qW+pwwM*|:Ec/l]izE?!M;%C"HABT(f;SK_G%lrk>OkpEjMwtqX/+,~r\pO0Z["WbT~#yol+8
xw-nCo\kR"3v2VkE%gX`/`b`W2hGe<z[;)yk|8BqGSe!]n\/1JYnH,Wzw[*"[i+'sf$.xx&^f9L<K>fg2Pl@,fqn4N85;J5kH7^CF}5.upu</OZ@Z,Bla$lkQZ/l[V#[wpqRmB^S%8Nv6!u}1hj@&X}LIq;#-;0tJ:<$,l.8fRYK|@XR
~S#7?.F@1te4nC$T7@o4S:iu2*U(z43*uIV%[B1Tz!j]4|%tuvF7p_;}J9>>aVh5@.=m`Y%UqDE9kj.c}peX*(.U:NO2s}r1p'l+-f[rw+KWqco!mddLQFmK`ixi7{5vdP.#Qc1o<xSu'Ty?tUM}z!VoF^RxtBY/qn,g,0ETt^/7'DkG
:UMvB=@8BL8)dAz22^B8dVVH-KfsF9VKy4@-~<tJJ,KKTrLA;QZUrPKl0]s5h"'y-++dDp*Os%=W~7,K&I;!(9#00}PI)`p^ms0$]"c`viZ6EFm=alE@A!Wlk=tvrPSxN#B6yY@P^5Z9%w?@3iWoMh_{V;}]SCqkoNJ>V|7xZ/SbSh7/
e;i,6'X]yAT4tkt;I&w@H:-1RFbB3TX.\QJh[.U?g$@0T,HHrJnCM^JSb7F/.b^~Y#y1F%_dpc{5eB{=D'c8):T:r+`IM}uG71dj2G8p}V%2Npe)6*52M$W|k.D:_Y?1Hex#S]h&oQ-%!U;~sE`>W[\\vL32Yqb$/_]EuY>}oa/![}\(
@z?Tc>&/ZjHyyy2"&&1C<'J^26&XhPQ#A};u-mYerUNp8dr`mYd7p)U_NBC1wEx'-%%I.]JZ>=rD6*R%1t{N5d?MVRCyJt"G/R:gel4Zht47;F46&uN1~_eF%JCSY8DttVDSE5o117(U>R6~<wj3|6)/Je@Do=JGx~if(|)VZ(DJA7d"
E=2`t1VhRU2gOxG@]kU.bnhl]V=w,u;skf,DWTq=)X=^06`6)0WDIdW?vB~{o7:$sq=JbRp0$>xwJGM>K]2++~GO9fF*XmV8r.|QJ=o%Od$>_HO3'GE$N)5/<7v2)&JO"``2w-m27~q7mZ|jr"xT<B<]`kLC%R]#7^6#g(v<-"eZjraN
Jf.[`q6FzBJj>#CLcjCC}^@Rm:MwUSluJ,18rKf|Be/q<$^V+Sy8!/%k^>uo(<UOqoK'7wd=li2hluOb$e%+v*9`Q@3=@*B#CK?|bC@5#6kN`Z-3">E{oT;rp.XWw%:yJQNGF-7#]CZPoC?P(-uNN{y(EI`lCc1:LmVvp*<j@,5`u4t'
s7m@0`eyEQ@CO3X1y'n@%-=J6=+Plyw~}k'R5ZqHt6ZQ?w+O\K<8.kz(*C~-b!"GCg\ytT`XV4M^|>(/]7kD(XzHmT76dyE>}}k|=Hb.%?:MrKx#^+q~CxogKX#HfXjAM|y\78\QXw7J~<wbE3TaV)@\]ZoEHW_=S$"W7UaDd23.^$~;
!|WKXOzw8KRzm#2/~V8MoSL~Cu=%{s`s+SORg@3)XYjcDI=hD]@K$%CskPRqYIS;X0[/7%k$sX5^r@vC\ed"M'+e)P#V*^sR<(=F9.nc0dd'RHzS%nzTSliq'm-Vj(D-?c=]^xVaZP8};bUeUF`f#1fqpH?Y~z^]LE$ZKU;tqE-=.wEl
R:NIdV6%mzsoS#d<-_=3k'-|tCBG__Dev5xYq`Nu5qsmq,\Y!oglG6}_Mj%0o`Sh"G:Xd=>]=\5O>clE&~n`_";RIr6q|L7lm`:A}!+O|7.5!r{#W4MT&8MjX7+{Z%I%omnE=S:w^aGPVmQca'1{sq#vq5f9*.GnW;Tl>gk@)@H`Yz6n
]&cFAC4$5D5|yG'rtM~uej`twss.__Lr~e_5x?a|be1O%khLc{*h.qE7i#HF<'$3V'@qwZ|b^#DV}3E)4WKF#)--]u}2dO`5]H,|X\(#[b&^c'~r1~YE.#KgfV3jw2Wrh_#\cV(20t"$Lqbz>D{\zrg't0:'IW{nJ?TMLOMt+n/A&nF`
Ks<Gr0C_Z"qF^)aAl(d[|b92^oz=%7:mE}`gIOF*dM_?(]C/CE#ReH=b(yo'\74S4!ZADqD)+6EQS8]1]L>dyP!I7NOl3xCRFO)?%=?6Gh#JtamCQ^:W?c6wq!_5)Ia\P5O2T)^~R9Y1!8[&7VL^;);j+!sq}[0~JVqC`mY0"M[$KdE`
4uW*9}(A'wVlMoK:BD2a+()o_AS\ffhtSTQ2>ElBgo=;Z.8pP9`4\\aO$%VoCqc+(YV_Ex[\6X#dw5~\){7OJiF?piHh[Ix6/Z4r78gf\/&B})iT<,/4QPa,#*=oCkd;9Z~NikOb_<pQ~ZjW(cSBYEa,upxwI`'\O|{-%s&%\VA:z~v&
t7eEuhNAV>eaUQ2c%iy(:?Nb^a]vyq^g?GCBvq@^?07jvV;$Nmjl=yp9M1qm@gx`YO0^?A;g,_OLk"]ZfD!k&8,gYc&8C+U'&:r&4>C5x\x8e0}^#.*H?)'Bi'Gd>dvT%CN`k*2sp)<>drzx(%qVCV\3k-LM_289J.!%l*+|C?XdR}e\
4T%ifr3%o_-6r;B]V>e93>2UV5,u&T^clA6xncz4}VtiijJ3q,h=2g=-i_5oykUfWiQl3]8m)XU7ms.Q}\M5POUq_@|iI3C/FxC&HJo+HvT&knf6#;x:I+lUc3x;nq~n"]S.OB[`mW_Pr+fJ@Yc}-.;a[+e3,ksF'EpwB:kx[7n|jq7Z
nt$q6>"x7oBoB.[kx/OkNo0fK}z+6O[]&p2PqN'p('Y7f!T8:IV3L2277T6VCQ1!m<uMf4bfFt3|+%A7Fd$zizo1O\%\L"^O,E>_mRb$:Hu{v).ln{G#V5BZ+)h"S:h9*6:R[07s&!]J=cx%Q|,4<KTJJ>w)PpKU"WGcB'E[QJ17G8|#
j(t5=PbU\5\yUzN//]4O[P*zjEmQwZ"aaVO+{>xvgh.C`C6E'mwy?|:p#4!f3pO7^q@.g:}x6*%H7sd%-IF_awMYY31{1|L+NBV*#0v}kegv[jZge/!IF(Z,_tSmNP#giJFHtS2wlx%)]-vz.97Yn%jvvAUmtJdo>?son{R|3eff{U+<
wpY6|Y[jstyyn28)yH6fx7Ry>|jA?=9\cWU'8A5As[\ne=K"Es7To1c^o@f-U-Jk)mQ+gx]z\Bb6`%Cb}$Y[r8"gSoQ@]#Y|>Yv?^2p[q,F9d^oUV8iQyFY8X=&dqO)};|%+^[_c2v^XOl!^o'(J%kF-iN.17!8YBq7^ZYcwk1h9W5l'
Ko:j\q?g?mFSA?K'S_6K8SB}a{5spC~Q]'KYkOt|}`=g58nwSe?vHM4Yhj!SuSN9aS-SvQBuD'StGT>id[s4Yq4=2`Nh1&b0k"RlH!$A'i@?8^tBh#ie#S8qfM54owxn'!&F{?Ybk^uN3TchT@r?&Nhg>[?$I+S}rs9kRAv";uLXzzZ3
~^`2:^=PzS$0{I3{U`{kUlU}1){"W(PPY/n!&,82]c0'O#4?2%Y!,"u3)7`Lczl"@5#Sip|)e*J<7h_w;#\,5?;-(q*h.t(FqxrT)JGAe#cknF1+e#~e"-D|`m9X.Arf9^t5p6ba(647h]z'Y6n<-k?S=#s],[B4r,NbYPSKEH0l8*/k
SaTu!k!O=,/"+kLc-@.KKc1`?r`L0EleOZuhIiXC+Ja8.R&;t!Xsm~-m]=0%yXsz#RZV${DC,l2C;\^d):7?zK-1!qjsj8Tl!cjn<ws8YPXde3nmvvBV;_lJ}lq9TF>2q1Qb|[`9dd+A+fR>D{.8"Y[7vg"_to%CF6jnk`?"DAqEv{r*
\uF7'^5\m*;R^&wT=nK/D,.39ugW[Z>?+]W=hw"|D0K@}4ocT'81}H]#(DFvp#*W[09=r0q48EfZWvoIqx@LZ{z6=0@xY(t@`b}Z=j;t6TVDJi2Y+SML!\[/8q1v.Uu,M&VSEsaX/$&6Mua9A907QH0ue9yp:r&*MpLZXv{+,YX5o)Hl
]1\q-6vY{uk&6MD+}}R@h9^d8(Oq]p-{e-ndx6P<-o+RCq.Y;O`r0PU0n!W?C8#,b]mUEQ/S{x&3_Gv)Ud]._*`BO*'D6)0G)lZDCI^[&O&"@cDHQ>RT{PPD2RtkS,!c&`9I!vf\4p&1ni1+6gPyswE{)MY(kYA_<jcf}c(5\h;NZ(VR
<=T4a.:fa;:w>p}>U!C5,?f*-(s?[{4qvO0\Jznz=n:)sPe<h"YGHNL4+XYo'qeo2V7*VP5^V*6Y/N{18`\sQP;0z;cFd+TE3sOAXu^dAk{-*FGt,6;@AL1qU8II:UxP;}oR9F,A:ZZ0P6UAA\r[~?y|aQl2_b%n0$^*Z"cv2yYLzKAK
fq1&ZK5+>=5!-QJ#/g61g(9gD@YJ/baqg5cHN#J_'x{o8UV<3Bj5b`k7@VI2iGguPNcE5HfKwm7mX8)fh*Oa6?8L&$/,s=`~4{P:imT55~,-ZV!zQam^"0}p[ksh|nz?-@=-jpbNMwB`33_/-Rrv&=I"N*A<mT"@HP)9x0V}R3!*x<id
#?X5:HT:0.Ap`Nv&*W?xZ2-"y]M!",6?KuY/KCy/\veh%W}Xg"[g_Q5_rC!Bhm3K}JVk?LN.{TYw4rcr9<I*K|AY/|VW0bir<DQ{]32AUm*=7>tFF^xft9n=5A]_M!f4+kgDx0`:Aq)B]xbo{e^L"p:mghSt@G`R4KCt.o^%VdL`!gFo
]9Rl7DG1%)\U6_Gt+|=TK<-vj#-KKSB15}7iNBfqC&Yd\QSg"^gEsl85<Q&I10TT$${ej['fvYAKk|o>}o7g:bOJL_M.U'YiikHa$n}f~G0N2'7{RQgq1&Jx6>^QVe|qT8npB`}O/O4w4D'[n`0M_@GABWiL!,[l).RYq1>c"u}jM5Yj
k:"r0@PCzf1*YxLaDm_]V>L).}kC<Hul'=T2kyG!An8nX<z-gEF5b0U#kK@>78wkQ97q_y%v\YE,`W?eey'<?G/O.?#gEwm(cgXuf1"!Ux<l&]+P*Nk19TfErj>)tO#6'I&7Ux?Fj_`+d)5!LRPsU3oKv;~F(#H40)i)=|o<(=WLtu4G
y0NgLBANdYn\'e@\YfyL|KoVabbA"bj=}D_4#[8}O8)X2<</p+$7blB-~2&h]YeaNI4v5%<"O\d_+XF$[AxG+Us;0;9ER>9Uke"a~`{PUtlJOeYR%jN97o2k,uccK;')8N9/Oq.<.[4Yzq<M&4?D5d'M7;`NAof\ff4{Dc#ucFsKPk}c
o|r'K*Oo5kcbz#3nvP>Yaiy":1;<Q?Pm%|"gf?/O4>)Ul9}{ddvF_m.L]UP@IJz5#gA]e{W,h[%Ti8%<Ep'%E'A*A=,Y,K6u'I8k,BNw;hE%c'JXjOKXla]pV|P98LOKp(#3GQHX[ef/<Sm=GDt*+i\g!)cFj<?"+i5@:F,vz;Ny7j!M
>Jtv3<0.9qL],eI;.1nm6jrbM&_PEO("4(emRpGWL>U*gbL^"z<)A3G`u$O)yH|@^mjRxYLzdGb$2{8~z2a$zTx)jz9P42W15,`TQz.8A?BU6nPY*(GAh%*S;X>G;YX'JQT\UxP1L"KDFTtN.yFoy[B~X-#aiP[kX/[s}c,=;#t*g;oY
5z1M@BDJABi6DdLot!|R+j7E7jj(aUMpaG(2kghBA%1Kl,R6we+O2SfwZ.K.3}{gA(<"trNtsdSNi^~r5HN>A%="Ec~VQu{L8S+-3%AVE,X|rHK^\]?(3*(2A:G0Hl#C$|XrZ!9_<>[<RCU8s>q5MB"c00";x^3qqzQDCO/hL%PE]}l?
Z#y&K{eY}!NWNWN+T!q,c=XFY{'P6ao/ub^l=t:W9:aC>!rBvr%0}`(!)Xo6oX.\C1]3u0M9Js0oZZ+{=[;hh1&qu;H,|oKz*.A(Cme`JV$k>i!Z#")r4^u''[vWzl:1@_bna(76X``%+lAB.n.JmuEDalyFOS59|=+;O+5o)@kNle"'
Lk:k9:W3j"N+ary1`gN1eg$4`n+hInUN,jb7mg]";r%js,0I=d;+Q.gez)-jxp8IsidnzGcYatc|EcY+;9?&<(^q#_sE,c*e&s$n,NCVj[U_HBW&F"Q0(i*3/8mm9ZCAxhjJ2yC$!Vje%m!B#3s6a/GP|/\vtiF]FXS|9=V5Q:w31"=q
"GKsH<L}^x"izIO%ZkijqgRu<qS1n#mRfy`C]O>M!TK6R6n]>}{0hk0V%ZAF&mI]c-;gQYNEk=HO((G;uB!nf[cPg-?<CIY)|YkBo:C@|~?6-*HQfGphksDgON&baRLm!J}bEh?_TvX<44Obz;b7}QmP(',3z,EhvWEA2\;7wi[0M$1h
\:+7(DuWDv?-o^e[&s:4G1|INKUxzh"G.AgSPa}'bXWjz5OD0!qI)Grn}*fl~CnX'f]$s{(J/[]'1~c2m\\4UB~-fNb1'd}G::%>"e\x_*2j`Gt_2xr>XID1|MUo}5f^WfI*bW=#!U^.j;s*zw`>,ZSWn.:-Un~EaxN^=$~rG80r"t*@
x?a#]p~)h9JK?Y?fQ#w9?/my^cAze$;l>^3CSho|_J=[>@J^^A"}f1<#g%7)DCCG7hz'.<RP6MpBX{,ranWW26@,KfXSom^+ilT)p1+bKg$\0>sAf-N?:DJ+|R`~-YZpQPTDu26ZwgZiJ>#7e|?FOlISj^I@Bxz=X4g[j)p`<`vqE.B2
]eiNVCw'i|%7^OScdv.^K'~L2[o~+9EGc9YP,-svk{j6n-"kI,<36Tm$RZf`xT=]#mMDE\Yw;\-)BN&G$P(7!kV#r5$9]\c"g$:0S=Cxb0AzP.EjHSv#r|W6u<d;JvuXS2%@2=d+ka~"@En40k8lYo]Ggf@_6"`k8~jr:1m&j~5,LjM=
js0r,4rF%Qh?-lMuG'Y7Z74~uP[m_BDj1WV{Z4^PH-pa6RoizP]6ly_W3y>:)B+-|WqSIcL3eRq$SDE)%sk='JT0%JB&(((a#SI""W$[co6mq;dd]Alf>ZK.vi]<'X_>w)r"QC%xmniJVoS{M7nIH~UP*Zt!1%/!M`Rz>;dJ8oUXt|l:
Xlk?44wHJ]UU@B'.X:,q9.iV{]&<8.Q;4G^PNAhu~*zD)h.(:WvH)Q,`^5{I4sUQ`95(nypx@_<<:sA(dZ9aW..:_'R,f,#c?!y4p:<\[P~EL2u\$+]rR|{d'(6e=\ad>[?W'i)2(<E8/JCQj<E2'vcbyF_y'iuY]%v#i^Y^x!2lrL*f
;X{6zI;!K9o\ZGM;^H=AY\tKU_OTYmJNErR).fsb4='=PpnBT&zfpyzksrKc650s$Jiv`>F`"(x`V)=iPZL>&V)5Zs08K0xT0kWBPztF,SBo(X_8`hPy_^Eq%zci&NqN:oegn=dyZ5}`HQTGL^vwvd,!T>)1k;Typ,T~rHdWK]^?\zPI
.v8xtQ=EiJ]E|.(IZ+VKE`c\^9QkJn,32O]rj.Yv7\\.=I,X0*L@(k[g(_#Y[3gw5=L?XSID69,xDD^dNvz*WTa-Kd#=\*=[LL&V/`O*:LJY?h-KHsM4DD'/8"IRTfR$8+{-icX$>gA}c"r$nvXHmFF8f!pRwNa;5/pUL(MCm7t~G|uB
~SP1#i\h@KgZH%gjim%a1<V"k_(f;_+Dl4L!QtI@kVqkm>4@NAe#!:kqg2oI.J"'++$)`\j;KNeI{8.CjZz2%<|'<kP0:Tt`evXI;w1O,+Kc,H?i(ur?:+.owXIM=EWx`n_jf__Yl8NmL5<}|'`fnw$n+Q(Ca<c*]wyzao4TL?</b_Ne
32o~%o6,{`HQBjwIr0)eBGjcOcUtmE!;d_`IxCO(W45m%}^,ml#PL#rj2|VMcVS"h"fHnpH)!z\KLdDTsjRenAb2u#@+:J`<tjfG']$|")F*OkqoBl\E-$Vs.1t[)hXs6HhV-"[==:w+xgnHN2.R`o?j'M,FPW4~H/QT\DVSXGPm/}?T
u1h`<),Ii_Mh\EPho}"~^-w%M:v{hC#j^^6mP{i.0X"IK5mTQYxXF9f&.00)~6n~<V?ZN!{\l`SMg}WdrLlP5ie&JOC{ZtuDIh26:T))9aT4q]/$,1Z7W`Sm(Ko{]#4Z`4yi;Ps0v}5H_w"sVn(!~30zTo86^Ds(_GDfbkWvTpcs[!V6
q,('h+zoDwDX]6<D_%R5#Iu6^^G%nqMXji?f\QQSV]-+1TKAySxz#F}aSaCKFVrg._RMTF@2Cw4pQ~x&WY|6ox%PSvQ_WSE-ju|t`>+=#yDG/?*^ziL#%bU@ZF0]pc|\1B4q20mfs2{c.2'b]xgZ)d;<N4>*/1Q5uXP%-,f`pE0p\o4#
8!2|mjIPNL?$9YQ@CW(izA^|/NqUEjJGcNF.$zQ1->E&?eXpn0WUo6>4w%"/rJ?Vf5u[29)#~Kb|yf[b?^sk!{%]TcD:#],NS9'6~XcM:9o6"co8S)6t}6""c}o~#97e`O"WtC$<1%U&4_CU(s6{fG^6_am_I0e*_\[Pk!!!@gI"cr",
1tRvxlQ-^DvdXF=3`gEii$Umm_g7u)I5_7lQyOK+UvNn=b?>XVY,17F/6hURGXN"O*'bNjEGOO|R1gkwe)0FXAMBgSwq7x'K"o8$:_IJiS|&A)Cw2XC-$E`P>u<LNbA?T/;b(pGw%"'oZe8{"G]~/!d]AH@amw+jY{>[0<^n;';^qKfP
,dij8y=Wv-iF.h7&9msUyfM1T<~$yUm0J3OkMDTs%{CS4of|NiJn<143D"iQRZY.!Ph>W?k>beYO2!'C+ZD{PK~cAro(7DU"9|Mtp[@(g\+o~$W<gV1oB>!F4:ZIU{6VM@#+E';rg&76>B!e'a"!x4p:f=iYDG@bX]5ETH[aiird'WbH
9c&x40"~,]Dkd-|B>qX;aI%^)5HE+nN>'Kka`m]W<n'lT/)xlDwn~<C9%!G{?O|&J?_X6:!B=a/&b>n/T'lNhvq?gSSJA$1H^Z!J'9~u$Uq_3R&Ct3M3Q{1hL_7{`2JUbq\X<ng`@&>d.DAvxfjQS'P#rh;?L,x[=xu-Vj>0$`Xo^32J
pUs3Zf-<^Q0P>3G)y]pU2W0=kp_G)-%c=q,x(Pzf7f-7:1Q6q8vHyZY?4w/g!=8%a4m[5LF|DHE"7b$oubGO-Pzj.MnI0]B>&yQbq_IAxb12k&N>vS$ETB!|kG={T-[Z<w`fFH}>Q!&9i&AzA7B,X}JOc;N#CDMe8g29`vPyC-g5o/E5
wUc)UnPpd21IA1))Y]SJ,!+VY]*K73m7H!8h8@gQc>.Xf2T|Q>Y+)OmEHv/\OK*bY9:wl)08AFy%"a{y@SX$-4=Z_8A4gc6yKRMouMwqO`Ut#V2)EyA5#soL]N.R'QHXVN=Y?a_$8\%$:EQ/"q4glVHt\f?TJVp}}_iS}Y@!0F{&[w!A
LOzU/THz+/TNLt)qY($WqbjSnv{b{i<ZPtji"h#&VDO[4YN0;)=GNm.vPqQbuO)H>;.>ZFKr?&rjRl,uN}UYYUV_l\FpplqQa~e]6,~S3Bt|irgoZu:sN1W^i%`LluHioQMJTcfECq]Z#`\K3;}ZoUMiV2(<iA2NQR[a"X;o0JR`RGJ;
r^TaT:`!&0A9yGn|S$cCIZ}}`KHP#=},tMKX3BQy+I]'v\+NWWS}(=8?,Dn\rp\y@QIh&fT;.]$U]}Z,C{I]#S[jW{#pe"I;Z,+=y]SP/t1QHg(%Yfo*&Xq%HQT}OSst^#>]w/.B<AHeQ&<QIv9`(g=wzq'&(_W|X/L^8]`\0@`cll$^
xr`S]J:M]gu;ScMI>'$<>^T5.LkDB4;1}Ou=<N&KkvD18y)^4*GmN\\gq3oxS[>y~1+N$PgvQNjfGYvFMfgO:w_%L`V^=*6%rlV8HaJLdyQ\[$ZjzH4qKyA^6bQqP#|xG?S<gg4a;q:_}]Z\&7O[53Lidm{iETmqd/4UOVq-(YGnQS<\
qArG_V}:7HFKi_dG=|DEQhpRbqZ$OFE'o?)nIC]9>`>$B{aqg2LRMRMgT/dG+@|\!l|jCv.cj}X'g[t,!el9gkdj=j,NohPB0Fxu!J[\Q8F$8"IPNpH*Q_gV+8at{-v-)f-kih"#V^gT=Op^v4>.h,KFiQi6Egy&9KcHO,y1Z[[CTVaO
}Ve9M7sw'XQ;#XYg|k*<*FPZ(]'%O9H,cV:'~Bzq~JN=ZW~mB?}QD&19BS.Tc*V|CnOAL]$Ts`}W:8r0~L*3~ATJkZmrESPIa2(A^7/bD\P4<3hQ{:BBP?<oyw2L#3(Y}OH1>r5{_U![-z/RA4,_!x]O)B[\;DZq!(Er'JcGud0~L!gA
L`uB*c:eQ"7y!5Idz)!El%KLR.bVm;6&J{Y/?}7ZNqj:fTNQs-y%`:;d~(ck4"3Y<D*{Nq{95d{B!DlTYT|!{cS=gqwMBF2Aii3*=g(ZZqGGt%=J,_1AN"IG=/"NPZ)*a+($MU>S*[K2f*I68]ZD\J5/nja';#-w#ymyM;#m&W>Zy<YP
SlupV6"`g=(V03`8Nt^PfGxjbwnYs=XQqkPR_<E~kn_:~0CVdu]%$p1"\sC:mcDO''CttP-*V(:r0UJ_]r~&i[u9LGBb;sD2w*ljYXH\E|E:P:`^xpShw/EiV>M@Kfj*q9aqO~Ub4ro=0vU:RKhC8~swcgaVa<PC"Q#%%yw]hQam"+0\
}NP*t4L`af\Py[-bccZ'D.4%2\"Sa\{ol<Cgrf\3tWbPS="@4b"runxN_G1F=8'z{<QY1c/5hDEKb}M}N}}<^<-^;8xn*BB!`Jtq(*Rz#FGdwVID.DpA]f->J)]QzYC=^;*nPMgQk<"T8tU%^a+D9D~U)dDVBl:Y(AV{ZY5(V\3OSH$^
Kw/&[@q\5Ikq_Bba9"bT~^S`bK[]/ZS}:QSugpLj(P95k}{s;8+f(xZ~Vv'@LdU25=p7/3DTykW}EI+qu`V'b#PB7%'"yD:+t|+6ge#_"R*9Ta.,3'MG%B#Gam")}UuPUp{15/,C0]rOU//l.qIiOFZlqik[c4r!wE5)*s&X,"Q/Hl@8
xmp!AXaguRl>VeB:U!tZ[Y[I=FpyuwY-Zf%a{J`AR![L^+bulVZ<}*q:\GoOX`],I%Q&@\Es@d\^0ocdF'-%-RWO_Rc5A.~#\>^{6tOX$[hE<,GdV6e,T,>nd2Uo=tv$2Oz'mcu-59CctA+Oazjr:Q-%|07GxJ)pN)2&N6B(adqU."Y6
1)^F,w-SPb4]=c[[|0`$mhYU9SM{a#lKV_.q7N{1'*w%$~@Us:y&x3Vne->*2CiNHK8e~'$&3}#jJ-c^@w9PD-P\(f;Q8-;6p~jv8sqf.]wXq-&jeq)%v`zdTSi#;56V'l7Ci=Y?b$0S6{J7m_uoU,u}\bdFgyjivBNsB*s5Z4n*/I9f
s\Jo+2Me|G~kmP]6fY-!c@U1UF*l9HI{e3-@i#)g#\-O1:.VCo{X,Wyb2<!;s7c~U\5e?icTe=:s/G>DuEtek(rds5+crteYRy863@dVVGgI=XI+_v%`O1T{&rczsQE<,Yl;|&%8w{_GR#=_2]_(bwU_N!U^I'IRFIg7lz2[$&>;DVbH
mOIlGUK6#sy^qZ#XsJaeQfp=+025"x797PY\B*H;%([%1IR_QTxp;Ov-`wBQ@?%aQPYDti=70WiL+/2"(CC#W(14[$OI|[x=`@&`q^tv9AjeFm9;Z/=RB6v,?2i%q8C)<n#FkvB5Y^.lQ:eXHOwFbt`1RLJHMK5ztCc)\<0&<tLMh3eo
nge{5tAUM,D)Q7S{5G+56r'InS6KLD/q=(B,52([E.$[_L6PJX/9c'+$=ETW/o'Ub'K|zhV*T"CO./D<?g\j&hw:OeU=<+.yPcp$5*#eB/h'*[D9};"n3x84lIW=q+K8xJoof}pAd--4}."H|xW?0u)*XB{rEIOT~3JT'mlA0TY{t&wX
b?Aa(m(VGcb.T103_[5.([ff{!&oejXX<U.`X*e&ZNe7y).64&Ivxf/W&}8s"5^M+D0&"&Hbo%Io$in3v_SZT4EHgIvuWghQI?JyxE}PGCY7LaZaP8s0]j;wlWouU%kjKcn9*?@')dnt<zU)x.a{xY-2}nP%Tm.S_]j4ofRDj[%"m\*m
=Os,xe{K.2)B~NdN.@x8Dgj.XDiD]Y$Ul'Qyp1spo~LA&6q>vNe^mLA?Y/@V|<cR6"=uPJ7+_}M\z4'MR<Fei1)j15>8ro($BE2.j4xync@0f9j$th`4DY?_RDe/l+7}U$JUxHsf_/KEb\MQ|\h_[;{<I]%wS}qsvEdd.1?v&#gS.H9H
cW:._j"U\NEGsz=u[t~)Rj!`3eXLW#vV<IN6yi7n*>o&S[fPe4?y%&Gev>;eJ's]_;E@H1No>OpmPep.?6\B:b}cB*iM2'W9uEE{d-*a|.aTE\K(CB${UP1,wZU]gE*3`,$9B&l$khMUGVfO!'!pg6a]4JE#6;T-f-&wyWg+O<{}h#Bh
f7VdJct#y#Y&HdVMrDlIu6`_e^6K%+9fR!g,A>Jygwr)N"B7&*iJm_Vh8q/%s{.Dtg71ILM(Q&5Ro%8K,~eC7{]>B[>h5"?&%@-Tyf!*PrGPPiT6G[{X1VHoxojNxki~+kNDY2$X'jhs2cpe$pM>iIeL?L=jJy`Ux9F"x]/!}w0(lk_h
U,Yy`/qD4U1`93U=f"[`\%;=>[6PuO%^R3:An0QA`\"]Cc._8NDY!ihYvV|9hl>m2,:p]e)h+*B|5=jqA8,@SUn!K20yJX,`PVcgf<c<ot_SCC(+2@IkWI[Z4PqBWwq5^^zb$,:!N?RS+#Cv&E7n:[}IO+5E);jOT|beC4tnSWN,2??.
?vucKKVsr'nnc4kR(ZH#q`lL1KhcdJ+kFd%ykL]j\*|;b9.@e>~5<$Kx&!t8hiJjvQXP%2?uwd0d4zbE@#@RW|DL91kH#-~>Vb644[y\R^/gYU|9YAA$./F:CyX`YU!Uch?Ye:B(<|?tAX;fib/Lzk]uEIB!dEmZA;f;u;]m=0Etu.H,
:)`//^?BPFw+\,_f&Y~VJh{p~/f;-f}"-6DbgVa[bEWmb-WY`/fll19WEjtK"0WqKD~C%cYEVhF-BDR>deIur12'eRgj.!#38F'ieB0tn:`}Z)=Gj|iIWc"rt>{h^J]qdmXm?}iTkD0g[Nn9Rh<jnaVOAh|AQyq8Is^=qGe%d~xUG~Io
")RIBJHa2V+F0PvF8ayI6"V"P{V(!p|H%X0K'gW2ex?@gMjQ}RmuI3tWzT^[#x++!'Ot%2Zf.PJW%hj]R;JQ9ZY]e-D=s^/QJuO*:nT*}(neLp,>)[i&/([9jUs+aPc!8\7e^"Ib0foEDfVQbin^T:?6v15s.'.[C4XR_s]Pb[5>t&4Y
?rjl+7LiON15n.kKYqm:4={w/"[=qdJ%}C=%(BsH-QejSG,nGb34h]w~06N6%@6'9->"VD\-zD7+p02{0k4R[l"/}_9q36q}CI^V1ew#5:5;f9W5qX+wD658[B)XbRR<m_JE?lVM,K=5#|Ykr^TM\T{MXerj%2\,ZZUw/Y}_1)31aNQ&
$~wQkS]G&XjA7p%.,w&![mBYR<r=8|-++xw@?431ClK\@UPT%f?a7Np>^b9>"Qe8Qc>u^W{`2:lNgW+hB?{pL8I:0+^0>Y[&ctjO,rI@b^2pTgtMuQs@6c'BsfO*CS;0Mw6#.r5J)f:TZ:z6uz<Pv4b+67>zHku~wlW8,`a^OC*'A/<_
d;jq)IM5k<e#acq^|]n3}HrE}7+KJV)7w5=Y#EIaeXC6sL"$=I&qPB!aVP6iQb%7bW_'Go/yw/!=&iIH7q,]h5J>=#:EV6~z)k:E=&4!:Hns["=Pxwp6avD;fSs`xsOe#x~2J+O`yh;=3u\sQJ!%HpG4hYHI)a_h+rRNc5.^M_-x}'&?
=^UjPmvz:HQLGYJ]s[OoxLa-U0b95p*RfVK8lveG7AB]6p`9}^\L(9#T;pVKbn[MX#I7V]@PH?hx$Rk{y`Co8I%Q@>PKf7kVV)w*@m<[,22^#PSxleb8PTKE1'DB"}siHG{i`oh/;9q7#9xtkq1?KT*7+lU^i2NhHR$/?4ZuWJTX&~4&
Ui`;J)YUyuQz,GC(jx7]>o;pdB7>+XJQ/!r4k`8.pkaA)iaB2t,AOn\!WdS~NOFNHQW^rk>T3_d.k_OF(rCi\2J)ouR~,Ax%xKBH^9y<RI!fIN@jYU#QnB1M7Lj,Pt}z4/@cZhLYZXOAc'M,U2H?f_uqK<VTQFXF7>:RSewT?IzTLBBh
}rrj;0Pc46"W|NiLQN0>$M^|^9tpd+H?H]-gQ&<\iVT[/v("Ws!zP0*eztGvDbmFrO>A`Xwk>c^66znN"~XK:3IYY'u\!$ZnJt\K+iJ"CX6G1a1$fssRF.yH8i,dQuo1>T[?e(JrEP\z`Z9~\(7\L.hAzL@)h3T3]7R(E%e1ou\34To&
Oim+ZB1uI.h-ve:.j&;XKFmX3}Q6_0(""wQQ.Qo0J`?[,"n%rFGw}h<*Xq'1`kB9HNiMiZa_S_'*X_[F=,k_4Yd8cuHntIOWSz_qcOs8$rI62(lMGY#&r\XFLbBCR~V~Xv1rou5FgLEUS{hL=,1`1's~hCv=@rIt;"[LhsANz,QIlHG'
b}LNspDwqY%BaSt)N6E"F)mo33n}oH_L>+m"vU>W-Y{WGX|)c&#[^qOnc*3NnoZYfpl`%<!?O_wsWP!j=Q_n2Oq^B}EY3KXuB&iE\El++?ZIWSPV`w~OM,a$tc("Fj;LRw<Zm[cE6l7O+-S-_*{h9[H%S?bz,)w,f%o0>lwTD"*&;rl,
c+$pqa5P@Y_t2UfFoER4peq/%NDwNsn;*U:sSm_7P.^HJeBTq`q_SMM\\K;KM"Apb;R@)[hzx}b1}H>>]mWL~@w]i~%@'Knb982U,"-`nptEBI;bC9~vbPKqMB"^q\:;%5D&&@2wHb25#bmHDh6k4|:sZM&R-FYOiXb$}Xsg2Rbg"#Q)
ap@{FfaKKl:#Z(XR7K.G4@OujRD~diX43Mt|5\EnHhF^FpbvC[Xc7|T*/=_CZXhul,FC-N^s7c/FCmeRw~(D1rT[~At\VQxW^'*B9Fj1-/2al.&KV@b^0={;c6$U39*sad`k9|%m6/SOV\'j;q*1}Vj6N>g-#l}Vmu=oE*Iv1U5h+w0<
;`mbi=G0jL6X3P!hW<]V~+fbO5yD"=6R5i"k8f!b_+AVBkv6h\;"Y}{e]_FGRo9/bq"`qMqD\tGmE$;H*ZOp$\z3w!+HYH/gBSKeGQgxj>C}Y]~59|>e+m`ampA@7+3Vqb%8}.1H.Dh]F-/2bkbpOc:eGiNek^dlt__=2Z1:=VjF-ka`
,O-~)mdDCI@^VS3vIX3,-Z[TP{:v%o&"@@<B%|PBy1&pt{LiOP|>LG||@_%O[r&Arj9[R#J|"RD:Ou:H7=Zo%QQ$[3]D|Mh&YCTXbRM5aB4Wx]`ZtYK'Jgm.5=Hgt+vK#$'^(O1],"64~>tJr#Ju}~8O@M:`STMQz2AuOo^(6dSjyVnJ
%JM]gNj8gh]b%'l$FH:$UDMc|}rV&Jnij!fzsDk1!^\mUR(ey:7"Svl;(gf+bio,Jdy'Une3j*K]M,2<+Y5ipF3%D]+j,g"k>B2FeMe/@99Dlf+]]3#b_wBYMvcg/TPr<wZqY,p9B9hR@}LC$-QpT&l8M:ChXx;x/CYztr7:m:`t_O2.
%+MB.~N.,5PaMXUf36H=y*ECO012zE*LJlH*3zQG4)4m*xlyHU|Owql=vO6W*~q@:/O8,ij<Y+A?HH)|HRu6vjChOLeGCx,"_50&><#}~|*e.bcD(pjui~&55aXJp(-*o5:T%BQY/^&kG<(x7Oh5!.CA8o$-AtEp9,2[(t3,2;5?#x+@
\d]Wuf(WUZ^3A0?y8,M81PK'o'xp\U>4I*ovjpi2ij',GcqFe2DYC`R(uH)k}nzxT1b<3Fe%DidcRKtH+%X]\BoncEZ|GZ/["^uKqrcP^So.#6,9H].kxP#Xd.~L2#F"L+$.@d/]E?_W%kqVS.8Z+1FJ~^eLi*$_4_BM'9E<|(L`$ZHS
~8#1L+UlBV=J|/<I7,BN6M&C9,?HqW?n2){RRk^}1Z_n}|7l/nl@Zn*y`rE.Ttmd)hpi3Sm-;=+f5FZU%wqN5[G\!De[qB%|<5{K-UIuN0Cg26~h.Bj{a|5bqG;W`m/N<VvKj"y!:kyc9/\r:u])?\6_Pj5<5Ij#iXfLF3.XqEr8~f?S
nm3+Rmj$O'ab=b)sl%ZY@@=QI.J@v.?4_!h\711<I;+o4Hmnu,4tR9p]4le1!nW'HV()l@xF8rO8^*l$vHe4Y2U%*+}"JpUrM,.Qp\wV2+WO)"5@@K]@i;lvOb@7&'N)uqpYdL`Ft~,%3KYN\,Dl<E1?V(+,cn@@)QGG4,tr3<5C>g0,
`|z{+b<jE.~9C>.clcK+:\cYJJW1}vi`$,ljU(I`F'V:Zx(Z9v1p'J~8v`g\'@,]!fc*Ldq"EA5]<{zLGb|g*xHCF7JKo~p_aRW/__@WBnR2-:oQ+<fF*ZWi$L:+k/WfLT"YCvX<ZpslSyOT6E*!DQ,[i(3"~PmU8d|(Sc+hPf;Oo:Rd
nJ~=0'BnZk{c)Y[mviT46o)s,=<CkYiaYdt'xN>YtJ0[{}LUWp"|$>OTR=wi*+%VxpDp]NTVT]{BG0#$F\M#k*A75V<!+>Y("iq0p5ijxGv!:/)"R^jrJG}[8G:)"r.Zf?XkTQN7P\$bqq~8ogi)VHs8U;.\NNEv0[`iTM9v{TC$~oAc
6:Tu]3%iQ>th={2bEg.^0\I-08,:\q4$Ad%TphjvKGw"n9VJ$--bYJ[|Dyq3_)A2,%'ejf$}k79|QraH.>z})'*86wB%i91RFMv}>7av7U(-LJ-c"mCK+COo>KF.iLt,-tzA/Hr)g?D%`\FxhUh[lMgqdTR4VeA_n`!}BaY8V3td~{k0
jrL<eNmRtuLcG6.KS~=A?nokfSfW1nscJmkiwG?o-`+m&wx;VYpNLO)tk'mL[hX*v0v~|(i$W)@4@)RbYsi'S=XBq9@z"6T!;](Mhd(_h/{Yp+Uv1Qzpk^0XZTOCw@J./mPN/F5QQaMfgC-Y~Gkux,0G|ZTp!alHxV9<-_nUvST6Yyt(
Rcm(SN7v7f\:+f/.`h3xWlZI|lU|.`wV/_OB(C{Y{I)^>K)l.!|NO&4%NSA`*N\=3<H((b^>41dX==?_LWu5R#U5ggET-|Aq0C$8Xv(tqmuT-Z9Wt$pTakW,+]Oy;'ygU_Do"ATKVFHAL'!*PtoV4-O7.jO.vqr}IN;1ftyeuP(^/rz*
mmySIl:tnVI*BP<Zsyczt\$)XqZC5$w2v3I&6#U#RZ5?iVY4.`fGkPDAlR;f(R[LzSpE?BB8rwu[}7A\>my2oWf],+=5$gzSri+ueHR2"n`qiVcH02ES4F>`Wm9tHv7I0H}4X_UY&W3WqJ\BUz9Wu[Wv6&2T6v+2R|f.~Ai\4Q]6^ifL
%Kijv/oRk5bXaLxNg_)Z:kNdGZR,>^P!grPpF[=)S-_6Jx8UwS={xobORjNw26#)!/dY2gfSD6w<].IXmz<8MviFa7.yG<040S3jZx0Lbs>Tf@&Ovq#/LILy)hC^of&Cw]z#|mY9|Vq0r+ZVA!<PVy'sVc]}ZsGI?oQf^},/}d3Lzx8i
|tv&LlOXlfDE)9U4DYunX't1u~NECb4(385-l0a07|I9E5V$|Ey}^tiJi7~HkOK1-2nd|1Np>VszX!EPlR+(eyF*CR&j[znvN=Kq&dU+7E90XYkE*mW@"eXjya3;0%g2(:s&\$e3B5XR9P(UBS=U&/V/O"=@b0Vfn$x6cfe\Qnl}cB[c
/3g4o0JDtGG0O1ioV!2%"N@y#N_^cS4tTJv;}|LM~R+Z8PO;7#a=[Q$2LXz"'NsPaY9bS$;6YN@D<7s`8Sxkc"z/>v);pl*="UVhi<5B3U=ng36^Sl'{9smANN)&qJ15>5aU;l6p7$Gtb?\n]3'=]}g%m[\"a~/VA;mDbD1?CW"PQOPl
-qVrgAcxbgxGGdA9|dRlkBj~y8UGYH*~taC.$gC6I9U;{lfH;tmtui+LB^TE{D8tz;<$>.4v,dw2x9jz\CD'fN4?Si=qqKV8]k:<\L!bqmo6ee=\R[r1x1,%P_1BEJ~3Sf:({=TY8Q^q:jeCU2w7Ym**-NH.m8/hTW/#esN.8<4Io?Or
,*Ce&7C.J%z-`P<#7Tc)WhMdFpV<(0h0XViS*:gsaPCe3fZa`|+A:\R/N#eAU=}%#gY1G_$ss@~>Wk^fHOmBtpOB?UknEa`Pj]+#Mk4\>op;/PXgR63X'P4!.E7aM@0+QbV-=v30}mclDGVomfvm@}X!GV_v_BNQKixRsYRpzI@ZG2=6
WM{rSli|Ww;&(rOn3r0C/SD'lY=K*(FhgN.gEh&!/^P7R!{,,i"VNVt[lxv6_bnm]H$=mi7t|VKIK)7d8O:BMB7IerwK"aIrf&\*UO[3Ixdk+DlCH)c${2}/ZX!9h[Zwfv_X$j(e/B/}xdZM*;*=`L@6(^"[cj32,RNyuozb!qXs,Bd\
1eio&w+ZkB8JSHP7ba#`nj2!#{c6"+A7F/Gs#0YX%t%Llvhgc]2/2Hg$BKN3*w&f$hh?>Xg^rbxSH0@+@UXYD5<-"GA0#Nv+nKj/A@b7%*WCiKp:V&WlGRPJLy!D#zX=t6[UFLQA?In\}?/Yej/^IZ_OB"KZ~5Hy!eBfmy;XdfzjdQZ4
[]CHBfm~%#XR:vRQ_le@rD*-d+/|X5bspv;Uk,A#HzsT]QeIofp%ZMGO$=!V/w*<uC!;cwNot${WaGKhno$ic4wW3kkm`Qjxj]P1?]\/%IBGOSu&nO[kBGC+/E+hw!yqh|xi9k8N0BA!$Nj'zcAY5J$mCFWdI#uv5/XSB,*$lH<o!L~%
ZnS-~M(#xNi)K{WDN3v#69h$/^}5q[N'Hk#W2I|-/4))j%/-WvO2=Bv$e#o|:jT)7rRr{:JHsss9z=&ZrUR+(st@ue9HnIJi?f-N7^nGPKkn%<_UN7dG9FN7\VE^./.jcQ?Kq'`1!M5_mB\ukG$Tw#4:^K\/"}].>XAQ{bD~q=24SQ*5
$\s6ZCnXM=N+DA-+{M$7q$+dGilreI*3^US.}lF+It{3fzm$NMg;Iyqs5[b]#d'hd:hIMir4}|utT4gGLlPXV4Gdf%}laMTf-o]`^pbe=mFQ8-'GF>imaE<jr{+I3|)Y/Z+AN6(=dS^e'.A*-PE?4l8sTAa:_c(K6\(gw2-`fiV)a.cX
y/QDb1jX)_9)](99`%fF@qVjR<I5!S4C._T|}:To/hcIV@8eP@[:L](z%FFSp9|y)XB"M^zL3cH68Icm*hA?-e|*L|#hL$v,OT[Fa^wr|S!~"!+9z[e"*+R(u;VD,d[ay%IWW}e'&|-QcN:j4q5[|^i}#dfz$N^=o#I9)"Ow:2WJj!5o
2aPKbP>Yh1>O9~x"4H@6fOGs|)[}fvHJb"iPoY9-tk6QuLL4:{9uy@pno">.y*jnQ'[wEIEJRcMZcv`:n.2#Ik1;HWw[(];J./Tt3*/\Lt/z[5C>t^y$+p+>!oMwz2KjaEOjT$.=<i[:XIn?g;i-8q\(hqpi5LF*2SGOU{IsRtY;zP/d
"6QiQf:m!~T03GbY"h1&!2ED3]y4K,CdZ/Pu>9s>hNZnWKFN%Je"XP=F+-8y{qZ'cT*P3$z'g`g@]{^Fl,0w&TT,OkC4"%Ou5&r;kJAuDnkTtU5+Csdj3wMInPfFJgKWEY+,}.'/?#8gV\!Hh~2Jy{\pCGg+gV6tsbL$34HGE;mjg!ii
c{f-lMU_Yw(.gq5UTD}S[bw=NRYU|`g4O=c["6{Q^s#BwX<{32-PD=4ZY&v^4%@;D5WjLng}l49J9_P4ty,?ADE1VC4^W3aZ<$%6I*C`}b*5I])6MkIK7EaK[TaGfKS+}5KI#(s`f/)<8}FD>=3I93w.[P!cZU[9{7\ShK'W`3|#Vdpp
>s|\S(ReW?$D5E'1P]BVfa"6tkn}BMe:xl/^O+GiS6pVDD]ZecVImR54~mgDK?}s$oB0%W;2|u}L.a^5}B=:ACa*|(2!c],]g|*wyc6*C*9g!]U8Uuv(KnU/6Ze[.^WtH=hX\Zg1S_.ETsN&)0NZDu#bjG2HH_s}A;B3{ia'q480"+c#
B+dtg/aph~98UC^|!jwH^R9q@,`6FG?i87E]KqQb/:Nop%Ev}*YBaL3U4tg,vn3)&Kh)341+eYpSfmHg*BU?=55'1j"X8[<gV(T>yz%mUv'q|LCpJ&J@>p<XtQ"4t>&0?JOOG}J|#-8&Gb=48VCQ3,a.IWs^WT%*7]>c|ex6X,@517r9
jntzA~U(cI7iH!ANNCwlbeN(;Tmbo>.F>q^IN4}6FW=_H"|'oXp%?loTWMRLS^sMg:/aJ+~S:]vR>%MJwR`ul/3#3b!I7S4.MTBV$!j;ZiNUv\~^;0W/2#KB+2?%4MG~&3Ip2lar*k(=AHqFD9Uo-MRs`+G1icjl;OgZL#IJG?P"HoFm
a#~}A>pn"i^/G1u]KfwdwRGw9owP5[%M%FTS_!-`wu1gyDr/tQNN~0H-5&3?+_}C352g7r_XL]{kC]M%XC.*`>7%(n:EgV:tDqTd:4$IZ=%~z+cHAy(L};d#P_Fw{MIRzfaZfAC^3!yU)%y}q&-5TJ4R{CF8'e8<M6MM6fcB6RfIC0gI
.HV{(#~U[+Snfm-60(fCq[8S`UW8E>3P[:FIkqPb[*1Kc446`\(uYI7l[O;5~x+a$&BQz8@TuRhhe0e!BQ@"i>&PP|)_IOB@9Q4,v]OE1j?h@r!h=/@;tSgTwzS=bA~:e.12O7!'d8!+^.7E]]z^{c_hz1Pf9M:,c>XNZH5W64DUhx3V
FMz7^?}kO6>Fy"SXPo|zyK6"6~I~mOzd$}qIe_'j-wPiXUud`+/O6_~[rKOPU*`YhF+8W0<hB|ptG%jtz|tLG+GBLYJ,uU'B0XsnmN;`9]d}qlKL\]#~BLFHsi/g/=kB)mnX@p8.`3$WnNiFcSK5bxXWmV&3#h$c.+}~);s/@[>+d#c*
7>?H!):X7MinfJo"S3pfK<Hn8%*55v?mn7LmPwjfaPuQ7GrhAvllH'qh50NjQGV02mh=eXSKQ"X@(z7-a%"L)<MP>PGu/UF9^Y^XmHel1wviM>O!\y@'_K9d}IEn4[._7VI.9@#]+;k6`)YhRsVG(3%q1AW4j!@>B"F#|Ye~C9})?21n
>0*3mH'-K)_7}iIkhg{j0+2sSQ90G;'x2thR`u9~w1fBg^">]A=+"XMFjzap4S3@%S\i3O[RtTs3]5G9$jNI<K9o)yFpD)),$v:M(D]q>Zj$f<".o]M@6<OV,5S#V,,o-BN<<x'>\y-}!-4|16W1Uc"K|JIF7t[2!.rZX`N4d2aYwJ=-
m/_q}6I\ro`ES1s!P>"Remk6NOke<87CyN2Dy8S|oC82"8m\ampaiy"plEC>{`)W8_/j^]Ul%`"2$![QZf4Dc+m]AT~=_"r0M$:h;x#YlN~E)]3\oZG["76Hvz@IF<LBurHn1z%9\C:hmH5S;1P<CFaE:?rXU\6S)FmPlZEUI2c^*-/0
/r)G2e&%s?0@t=WKu/*Z|+#+*`]>_4N70qG%-luO:"}Aw52pBBdP|})-"<6=3b]AmVS!39*{D+wc3p]E4E5g*$lj(%'UblHo-,=m9*Gf*zOyq%;K6/2^m-Wu)c(}{=O\bee!l*,TPCFECkPIF/G_B4/QG<0xmP*xixKZEggT_ggRhsp$
bC1rTJ@Hp9/^9E,Lh-1/<RCk?2p0k~"=L2n9?`@VVIr-P:3lgwRT5C*N?0f,<kqHNM,Qn$^%?q#p(mhV(sft6$gZhUteBY1HI>`c$7$uA=J[{93?2M]b&7K^\"64F:4+b)~[`J$bCh!Mt7Cf:g*z"81pO/tDMY?>.{'5C-"'jRkZbjj5
O#lZLN)YMPm2e4AHi`J.D[rl%7\1,$y.5A#3GVH7oY>%"dvzIS8Cr$0,OcGd/=rFD#VjghX=w`_U6yLKMVZ5k;R!2TEY:uNk3$A3}TkpOeYW3n$MW#TCGo,r#'D$i#HF]5uJdc3pTj-(d\v{Hu.i^Q}`vh1Pn=_v%dn}cwW~T$3L'3ia
7MOx,k^5fn3>bOeHPb5M*o)VS\N46MwS3/WJ!&!Dw1*gFm&Z0uK_5)EZ*Fw|}9ZAC7QPk|;5Ihb2}kz0-}uVXt:qB:V/Df3}\3QhFsKGi%B!U'K\61V#`!Efdys`PKKH}Etq.=cAi-!HHxaSN6n3#[b"BimDG<Ol,^DveKORqe4h\S>j
.QD2%KOGW5VO|[eymgtLf(b>pFjU>JJin63|$RGxzK*0SL4916ifJ5gBkj%=>;EbBb7-4@@B'|CXA,X_t?Iun,~OMx]os<jq-otN7}xT4Jb_S=KmYH~`1]7y$c}&SXNQ:8(?Plk'<4t(mua&DeHFA%OB93)Q%"z#93$UH}9`%Yk(R:8m
k?X^/5*=5A'?Q{33[,d}2jkL<s(ic?P}W*v!X4.}fK3_n/*Y%TovC)4vi\/Kr'(F#WAKx\,~QJ3s;>B!U[?MV%Q38)4".Kx!H~pexdc|;E/pgKhq<`BV!|Nj0JWG}.-q4>)"dn$1URAv,]M<~j"Of{#M*9Q>",ky93ZBE"TrLvxQ<2]:
2KJ_<{a@2QeO_:ACav(Nz*}Fa]!ef%P^M-G!+H{h&amVf)h.h?_CA8(qZB(;Wn=]TW"&F?$C'}vW@x/7tfnj1>&Fytbcp`T+nm/!RoM,S%!'4m52-QN7oJm%^D[wQ)o.|||KW(u$XT@l1KX'|KY+)G5}r7|oz+3it?mqT%2%T*#n+'l-
<Mwe]c[{(A?L,~H0W8mI*:=$l^RECo.&>V{PE$vM{ggg"Ya|D)?sD:#8IuinI07LtQ;fj5y"f2^PvVzh,S0Dr[m$q0'E\fR}mnUk[tWh*:Mmj<`p#FUGKqE?P=+4M;5&$%Hjt2L(1KpG+Deny2*6?La!1e!f5i,6)^JeP`g5&+-;2sh>
8s0.K4W>\-TxM6y_3D!hs"fc-mZY'0>[0+'MI$h]"_0RGFo4NaotT_C:C2_KzFKT.aw(rMX1'Bi}~|k+*Nz]YaonfQn^CF8qVQ8vtwo9%Lx~jWlh5Qh6~tVyOtP29:p(ob*p$y4anX;\!1H.V_PuQKH*NXUch;G;<~@F99wY)\!@\Hpj
=RAXaa^*~C#aX#exr"fDIaMhlrZyfAxc~8fQ.!C@\LOLAz08YSyOWFmMhuHG1Gz'T8gQPvA0XYDQR}U}o-bev{Q.Gn=}L!602v?Yv@,V<NW%jpNXp-3CG.kl%W))>|+mE'YP)z,Fh5'%i-*-@!mD%bra:l=;rT65G(/;Z[B@[*tX?z~O
!8<'Q.GJy{vH/#sJ2^/f&:0WaS=4M&?LPw>aRxf76ef+\fi<|;6bvE!D@Q@sX#l@n;)PZM(NI*;e{qlllx,*L[|`\*u,mRNe*PkSUOd$i5@9}/C?GWt(KQKnUyM2aV&t5Q2?q">pdmT_N>d%NMM16*cR[0r=rLpLRV'FO}xKC/aOgVFG
Db7a\kXsEbU,Q!-AT;_DN`PsSl4(.<.+5R1YWe`AoeL]inuXd#L2"Tz&=J!`),2M0*)_<I@vvs63!sO^xfF%il#e}T[B6@!hEloOWg)?#=%J$o5g2q~_'vP9cF{dyw6GgwEddzA3el4]A7.Mes~YT9GAe6`=.MA;=L,".}dX%ekCz=b]
O.(NHhjME\bBODj)%8Uz#06t$%}18U|!}DkyOz$LU5ic$EUR5"9f&oTO(zkEn$Y\fSJ@8&RcqskP<qW(kg>*8o[!6W}R3q#QmT[P!$KloBy14RD(6=#.tO/H&iqC(jN*MzHqf6|#TV[/ZLqn/mw!C<C03^+Z|aUN9!a9VkT$O3aceJrk
PIuyGi!c4H,rwZ'j`-9Uz.eSj5:nof/2(e}|=pB0`n28fff7(0W+.$?6j:l0(xtsgIR:_TK?PqeS/f4Meps7I2}/suZrVWg8!#W^;>"g6!yR`DZKVEVIz{g?1pGY=CAxx@HUc`hZV(Q-mn(:dTKoG!('QS`svk<dsEP>gS~=t;>a]0x^
*`F&w*yCBBk:\v4-jr$bb#%Yu_`DLEoD^|36_Ef.R^\PW>m/y:mA;>q&8T8)ZgHP"-4^MH[i_nU9n(_M+FfB{pp?/h,{3r/_(cls&FTleq(?j,AGl).@Bx=*yBJ;`!wee2JVp)/|d"[cn^X7{NhG2!C55B>t9qsd~\;9D@d4Nla_0df^
>\%).V*iQ>*}=7czP,YRRZZm{g^%x3K`/++%UF6Q1v$/N%8$TA_>FLPGWi}'=_@_K5q_oTNiKAtqn6Ae"[\E+;"4`gjW<#Bvh=wOF`~gKpy&fqbrjUh)7u%UH@Jkd">'FBZdg[TGBLW[=[RHvHHyy0#Q9:k}v[h:Ap-".~.'8]X~]h>k
2<rW7vR7}BOe?9(>{,Cn5E;OYQ7sqYC&<:_:n/ZCMAG1J|(=`Rt6!>Hn$v2w"#{m%/?G#T0N>.kL;]W^>G$-'e$1G92#^V!^P@lal&HC\9RW"mZTF;g@unlvqKfRyh<GwoGnpCY}~EN=S'|&$f(!;/0:8m,d-Wd^hG?1H+/l<IP],L:&
W50uSSo]9dp}(f'Dfh_kB$M\v4pTV+/Rp+3gH\,yD8m\Vdtqz=?~c5mm?0bEgxv?_5NoU#`cE*QQ>jUn;ioB?a8Z7:\:',a&AmF7X~hhMJ0u?F|=3.!(i?6by?9d4w-"@1LYXYxIAVQ(>m+sZ3,#<*|<V*,[gB\h7xJRl`&P+!]^>'co
yU`%|u;-L}$?>./7GMy0/BF[N}9|`OieQ("qjm9GzRn[YA&+p(=SI(\m&3i)LOVNMa>j/+xk&`/`Mxj7kIZFHxxp~@+LZ)v)Ah(h]E1Gl})}TNZg>pr6LEg_2G`Zx62>V/^%"t>P/bPh=7%cHfjo&Yip$bdFVv5B!Wmj&4}6'?Xv.'L=
N5{G%Nq*i-wD"twS&+[QP^xc,%r^LFQu|<0,T-Z/;V[F}F]~4niSLH"|7xpjzWF_3??jo:)58%a<|_z~A~|Ze"'dEr2G){#Zvr*5p{u&E2i70q<PI.F52'A/.xm<}lufQuHDN<,acd[yUvC=}-Gx.X332'<^(}/G"{.9u=Ge8B;(U}-[
pBO7(Y[6@d6%MCDxS8,9NrR+V5t7HUgmJthSH;Qnd!+FL9FGr4QBt5y2vV~.x^lRk5PhHJ>\W7.N2`%"W#mFbBrG*xu[wsrS^wxT@$~--y4&k@A)]1VY^YyBPk?Z}t1CVl+`|hIMPUsDV%0OGnz6>0<0|-T#5JI@VCV>FTVGHpwZC0ub
"j=lzkNg0_&.K{zg2]ZW:)<@@90\}TU'}52{\zkKz.6T\_h0spCaqLmmO9p4Db2=h?}fpR4L:O(BcQfTC5,DEt}68'{$l><BE+4dEA5B3ErIXXdbVWzXsGpf#I4[wMDD/^J&/!KYo\:JFE)<8xg4z>;[br{#}i(5A1PzLPL@T.Kv5#=Z
_wWu:C:8sx'or{B.'D3G<`$i7,xKswf<-k:RnT)2T'%6pbLT$c!ssTuX2_4cqk>UQq(U{0*gg[Pr23LRL$0&m@9<'6ipbB+WOtMtA*o)[zR]A!JDjcqrU%;PLE*%^B8/exmi8wEq/'P-9x0M8/}XvR?)rq"/|,w"D)P!jIu&sJkmY-H>
.8@'pefhtLFVgWwE3[grk&o#/+gY,9.mC&"JSkV18xT6h$^{"c^};M\}RpYmE]r(/MwIT@9I.&/0JBch,Hlp$cC_P#B.e7=}w#%uC=-y@.hcv`yf9`2k?Hs4fjX](+gca}1X'EC_f..K~9R6$5`6MeQb<itB.H-=_-,#V0rp1U28uD$J
0?T!q.vlnpU#$XIX)8[i7/SI42pYd3y`7XCNa>g<05,nXt`WLF:^Dd84Vgjg)V?!q%.zB"N5MA%F/R.;*Dc{^t/<ard4IAI]fOz"JV7_u8]i>k_~&F]Z<Zru0cEl"?)0O5<?6Nq&j&FV#=?N&ZBgF1!j$eCw=FI!-XE7[4!3*Q]tQ.%i
?y$Quy`FpV&N@92XE4[/2ZgEbTI#ty3!Pkx%;7""ygbqS/>vcG;&vC;u3kj5[7>)5"./&x{:m37bZk0j-c$6WefL_[6M%#&;F`098`6tOG<&~=vo`%zAyG4afE|3E4#@8qL9?H*KYI0tbtbc!GH`jG12K'Km%%-K)Uq1F&({mJO@[UQU
J>EWh14W[YcTG%Lb'svAq\%/j^"J,eP1w6TbF.m*%){%:F4S<j"&Px5PB]86Og.E:4cIa(>C)RbC[KD}`m6{+nK$@"C/\p>G]=3gfm{<,D`PBlK`9oLu"dwi->FO#LY*&#K#l^T,KSEfhcw%lVvCQCJs`LKA[\bUnlx\p.1h/RzT#up&
U6j(B8<J(3/]Fm,A:[|^A6HcK]L|nlc}Wi|Ce;1yFYS1wX5sq7mw+S"1OO8?b7cRhr|$6kJ$;4YKEvB7YnE^ht]O*O0w]r'4EEw|E|^;g?:f]g0r0NXEo%JJH<Tk8cckN8.`J=Hmz].\ExDN[^mw5H[q};aQ6"XS45iv"2{'*69l<kR6
"fzUDD2Je6]>fST%->H"@${/nLOnTq@<8P|X&)s#!bJj$Vd$R$=LuUPb7y,<$NitI9MJs/t_x2QuN@!e6oPcV:&6H|P#^mTMe2JkjV{r:xSgXa9R7(]I'oH8eV0Ll}~-h_W=n(K6s~UsH:[ol.H_v.t0|D-[)~<nE3Qqe18PgxEab2vS
GZxHP]U1%QFk#_+xBBbZM^0*X:5Zl9O@7q'vz'Rl~GA_jUBAsP=+JGCZ9-li!3\]oA)M=~56Jb}Ol(nn[+BT`{,E@N!pAqq+G`'%z}v)v(Ohs1sZmiAH`qyi0j)>}+$9}R_!D3(g$"naP8xYsXKxL:j|+l`D<^h*?O}"8ZN;9G3GFCxQ
$\.]<T\-jZpy(LM]J^8_7I"k0:@/Zl0aYv&e`inw2&ngoAF$~5|:'RN/<"8V%KSes3//hr-Sf\G+1rh03\zeQ[r9.}uP_8{>JZnrGGjWyily`<|kkwbH77o<K1:6rv4bBdaE7Y\Tih];&YBbKBlm7~kY.C!P3GjuDS|(LMXaUcJg),:d
\e.;bAZW3]|<|9Ey]4XDl'OYE,f7;^/1-I!34=<>i*/:=sn-@C:/(TUDNWmI#%2^R2>ymm+a+YAtKw65t.t40-.Y*pFK$ZlB5w8y-(85Nn3P[)f_|pj)*klYy8('=}]'@Fql&3jO_>b/`kzAG"n*Ci5Bv>ZAPB"s/|iXyYBWbQl0"&.W
$},Hy$9b`cn&e'6^w'VE=B1*(?m`S`W7)TQ6yE^Yx5#rj.]KIzfnB^G2AviLcn[gHr&;<~`-+=i~>]4EN&J'S-9)+"-Y><~NY]'OWPtJB@W81T+wh5NO;"Zn~(H{$WfqDbKgyj"%^H$ntIT60,ZLMSL;.%lDHMn#.~@#>1mc|T`%su%S
w]Sjk?+{@X?2?di=?O?WXj}b21S(sK&_D3uZsoN!g+:pFejM-M;jOjJZH9;Ffl@x2J>b<IC$m3|P@v'"sW1kXv!6n_/:}l%oZg#kI:sq.ac1%>bY[#HlJ;L2n$Xt^ck''-26\d4I+|c=3~1OZtD%Q\gDtQEsR_&8J=P`-lRFmb+`M?#a
V\GL-l=DyMu2;Od]ov](;37|}ddGLjMY15e:oLpoIIQCac67Kh,c(tSXmlWGqTmkw0$G)Z1Py>((/(p{D4(Byu|IV&oV<Jg|ICg5oW]RI^C-SLj[anu>q*(&!y](eXN+6cu2`4p!~L1*v([LFdLKwdWiMK`FYeDmO`h$LZ~8?0'?/sK%
U"?6)Dz?x~3}$D&.+uA(2Vnv]6G0m7%Fy-N&P1n,bzVQVWg.0u-H7x![H1DaE6wh0-b6'_$l7ZEg1P`#ls&OUgo\K2%YNDU>;DEl2Aw#F7}s{?=7&h>#0;j?b>n&k\+Iy(w_R.YkGi!J^"1Ei>]aFlT**9j_{dw}&\9-N~^'0dXE/;X1
-X,{Lo&TaU@n22m-A1aA|:dDdDxcZ&M?i=s?v39aWA{3{SdSrt.]9S:'Ur'Fx*.xAisIHj$_BR?5S-ALP~a"Wm/eFNQjT=P9M6>c*auhXY8=}ja2o~Y!?gbOb,'EHw_,w\Go[/D!dAE@~C`-MN9!oXL8aQ;In|@pCN^qPDw*m2{Y+`k-
2"n;$^xvw{4~`c)1Ft,WWT_!E0YQ$VMUMxMO<CY^&h[3\StV3J|[.nJp2S[mj{E-@-0vS]0v*psDd"m78kKa4Ah9CnN"c)w"U8>hKyGtwy"p{N1('%WBcOD,O13+zQ}/9yEj2AE+-u]Bq<2AFkcw29j4RY%U^x%VC}t2))R(gM28|V#i
@~@6+Q=(d&qd}c[|RM}C;^?g'Z@Q[N%a;1K3.v{?cm^PI7H-ikw(T%r&zn?!UE,qJD=jXM3?{;SI)yxZeLOU(glFY'0RCIZq'u4B2+8H|XZ"p3JQ:&$rKBS-y*3@Kf'Sgct+sLm&+Elpqs(kRlaVj>(F/o$vMPO9[$dCVCmO5Jny.2#V
Z1@`nm{:SBu:Udkh6S#_+giWpdkOx?H4l3TnAx%/.3Mmtc_m+Q;"vI^S,@NMe3ADKk:y9&8?'\"DH#L}JidbUOu7k+6RN+V'!Cs`t&SK/Fvi>_~rbLRHx8(~/WWF0eKiAcJH.:]5MMHfx$i$,aDb~`vsi:ub!\)7$g4*7*NK2|zI"I#+
1?3v2L&Yn,pk$s4tOX[e@e6N<0nz>(w:y[\hS=S:#k+1>s[UXbwC2R!p,a"Arv^|u14%hEQnAhNw?2ANJOq'l=d#>;,/-}SysmSSkE!;oXER4;jS9DRt>cm8/;F."&tM13[#x^J'lx[N('uUBk1adOgB|UWU!M2\]0ro[`j~<3l'3P$>
."~AZ-#dq!9"]m%DEm_X=HWY5x-AlHyWkHc150E8eLMG<HKqHBxygeI!a}^eO-<0*!%]|C>,N7#Gwox;^|]I<KmIDwXrdZ-<!FDyIg*8mL>=19k=xSBl)pB03*k,uEDvv]v6.fT00@DrWI@!,&|)cWYUf'B@}H#~N`DO>~G2l%@8X-NN
!/9C0v|(USV[nI1##y6hwgMK_[rjwiy27"Y{m8Gc&dIV+-2/p`k6q)jR6\T]@es3u`iWk_jL)v<ij(~Yz!m{FUs]fsktwN41LIcUpQ|RmpsU\m[:^^aN><W+L`Islzm5c;0iO&Amy>)y}zbp0MX=aqa#%)<ZhWW3g5@%iGn:/cj6G&C:
qZ5?g[ma2&>#I3x+bVxy0%8-6rKMtH`q&8vA%Q)!M}n8PB5(^ZZ'/C$q)T?q&].X-FT$&JqRN:5a'yWh#\4JK=wK!Me$_@)K<iwJP(4;RqTnzdL*8n%?&PfzRHUeD&XeJlA<(<J]rMv=6v$I1&}&O:I^V7u3.#EzEOq1C>wM*g,vo./%
94vN2%$$7j:.%iU&7Fv+&m|@(NxB!cB)S6qmO@G)Cq-JV}.VD2"\7ACzHSD<7830z^Id(HHNTT74h(WjQ~PiFv~:>IT._&Q<d8xK+*[P'Zd:`E&|~"3p}C7*q}<A!Y'-gt&!>lZ{yME\D~c8h4htzk&obP?qWJ,wr<!_o&5PB3[b$79_
w/Ps+z7P&y0e64lL|}?z|${O,ijd-n)pJ3&-bvLH>x>oqU"{x#uj{Xq3\F|5hdb"$bI)xLa?PEP-'y1wTi#NKz|Ra~'d^O\l-`>*6;3Oi;TB3nV&@3,l$O_oVK^I<@&ft!Vh};,sbW>`6Pa({mx}"$y#:L$XvC7eC8WgABdO6sbEK[5'
D/%_Abqk+AlXSewi&oMz9Ag^$]3vl%A3&Sok~HFYcJE0V7LR~ArjcWo_gtTvk#y0!1|H9~Wd],;/<`#Y=O2t8(5D|9VGvF-rzcFUbOvN:G`]Vor<7Q6_p)rNvlN.P]5Lh9di4,d[s@q53-QL,f=}<9{*HZ):pHpI.{0Qc\G!&+XF'(x4
o6S$#'2^sWgpMnSH@t>.#,(I8sn(QYgl={3)<-o>sL9:5DKI#.48}pk?Ue:N,N6d,h~XJM9)eZhD>Q>f5M=]U*1=9AemjgE}3-dY'Pbja8|i6K/\Cu7Coq[h9Z3XCg?KUbm=]&km&!D`>0?97S+q?[_T@p({Xie"dJrsf.5@j@9T9Xzd
%AE/P+#%vcHSswEQ\nORLTj/#^Y)}x@)n`f=7v(]:8j1J9MLP):<XqRQLFD@ye"U+kbaA-6.rQ@T@eV`O@|RT}EY6lG8G"USd)+|/VK`fH{TQYbMPee~av"Uaq?/\Cg]]!V@ES(%Z9[#bcwzs]P[#s+,d+}S^p+SbPtNg,JEWaYLU{|l
/JzO5mOo"+{G)g{Vk*%C$D/f"m5B0<^lh$pS<?,7<iU5nR)=|d@F?t}9noG5Rhv7'`SWo,+c^olN2"FZUt)N&~i;v2W-5XVi.1SmnPbL^KWa`""[k1GjX2+nBOX,XRlI@%G/rA-^Gac5=]s%n5:DpKjcsVpQn>V}&Mw`;]6X>h9&<W=q
&#e"[x1ABIK`'<(,%z9eO+>Zd:Z+6=&:9f,1jX_?iSi?#UJ-o7Fer`DnQ%PO?|&7p5Bh9\|;?NgH|iIrbe*dP'NCrR,Kh/(>hC-jpn(tL%.;rGWE}@0qZ1&NI~U]]\oixUO+z7o;?qj_6BFKHfNkg#vSJHB_6)@aZk%[{CTnwGqr<NjE
Swh~-mTyL_P5P4Q^c;@!YqBst'{g0D)9Ni\4c+f8lQUhKs!.QQc?U')Ubj$Kb=iXnNOe5PH=.lQPg'blTdZN,w58{a2hu;ji%9lVpf-PKvEkGmQyZgLPk&@j"KI_.GL=WXR(uPs6;nchA"/]>)03`=r|(-C(Rj1|%sz9^8ckSvM>FS4^
+c,\$i-bd<p:~V8^^KJ++/*f0_((n}tj:}C.zidOdps5R?:bMN/iT^](Icw+HZ`{|4%o*paFJ)Uwp0CI0?D-lG?Ch[$Xh1G1GJg!nDmx`(;,V^d|}P|(|%vk%;7wn/:'hS30~M<W/#8XOOo&XWZ[pGJkj'#Z|(3=~PNCi`Q%g+{I*3,*
d/O4+o3L$!K*}LSR6cLxaj_M{9ScQLgQ~KLkn-MBAC&,&^Z2osnhFXzEk2-SmQ#JW;#n/nF69rMMCV]W,7T$~uC#Bf`%-b!RY>9q<}ZrX_wfrmM}~Q:CAYYgK5L<#v#'.{A#e10OG==1fpHj-}J%{+Lmn4rAgj\cMWW#tTt(p(fb0n%0
l1>D2=<W,nE\"[ej#t@pAM9V!^p~@iXXV"dmkjzpJ5)+(Ng8eZ7j7g(8@2]@I/F29Qfx/HpLM;1EFQR'!TQ,DYQ<PLC?[+P]nxOzRRF#NgA1UES5`+50(9gs9>ish?gw%^@)~Xj\)rOGMz%|!8o*U\_S{p!}}6%[&^}_MtvX^q76TN?W
CB**?AGB%Lj)g\b%31`*;]8{}mr!}v9TAd7Sm@|,kC.<L9:;ln]6`PiFII[a6y`Go.bFfPkf3lR:|nf'1IUA\,[pcwG&hJ\!Fbm!50%.}KsWlk{oHRg*Jx~}MC3`gzU&U8CT|lt\K=$xd_#*c.Y/5Azw"#m<:h4hq:0mN2DmGF|d(]"B
`P^<1$WmeX-&$dO?4$1qri/pX\F1Q{?n7w@A;R~*Fz4Ht@O/t96[&]{&4:L)*<3teTep9\>vOY+RxSbzVB@f3u).Hy6P+zDc@'Fe8l^SobI#+h[z@Km`g+t+&cKXUhbxN);:_7C]2xtn?*%de,YBci!*;J"W2epC(%kC|zg}yBn|Xd:C
QiC"v&30-[~+4m:g(B!=-,m+[xCZ0-}z76|l|y,!4[Nexs>jf6'P,|FlP'c^aBN<s`4UL6?S?`LSGD9q6K~i{icAVlbpg7T2Ua9,Gd>DkZ8q}Rn{#8QSZf'lkx!JKZiz=4@^@"6AC_6:~F#f`BMA^!y~1S0:7H9iZ<gSMr}T#rI6(^TW
A6>XAIwr}dEIvU=59`f7s'szga1WI'!Fm_;yBYE;D,{RvzCsFxCf0YHM[.,~I:yClmX5S5Y]AM`=Y\~C5j`q#.G6"l.XydS~C_dMRWlck)"k-MWA$p5^2b8,Zpf~5RWqyXNrPVHJ$l.T|HSYl,zP-P-H=(gdO,cboO.m1^*wkD#>#Ts&
9,8'G..JOcrX9#27X`[]NZ<yI@x_IR'AN,$p3HW>Je07dfp6[B/0iupHo_*6"9K%GVx98MZE!ebRjcIYnE#Z)I'Lbs<B)dHf7$SyuO>WO{`mVp%1*r<qM{d^O=oD,;?kYtJ+f.F[[#gAsWKKPHjJMDfX9MVB#*#?di'YacS.**%g:4iq
{\:oR:eojEbeIv~K%?7G:?v6T4Rl>_[[.L*)Zw*k]Ukpp_0<1Op3rl{P].GK=[CEgeYrvQJR{>,GW`RE&eRFV[m;^<&a.\\j!x;@O|$PEMrca]_G46A/!t:p.)TyrZ6BC#+@Zl7lqWlnSj83)<37+6F*2dTmDG/VGK0%:{!8KH2"WP.)
":whQvX$m/]DW^W~fcT;yG>rx>HKTCip#P]S<V'8't-LVgBt,-Y|SJk.0p!uD"6Do\D+eBTL{3Yyo(t#LiyMSO(HDsv]phN8rH^?Mch)PDKTOo^")T~{#y.iM,Mg=9pg_<'O;$p4P::$A]g{A~rm=b7|L@~>QzVg?R>gbvTtQb{aBv9d
s_*!fjR{v>|8v-Fg\>7%cKRi%jwt-nF_1Bq-$gEqd#^la"v-n=~D%k'u@BeQ##}[;3u6;wLJH{Z$eg|[H_\tYKcr8*Zh_8>n:%vfG7F,l1)Bo2^nZJ.mB3o5!}l"G}2AU9aMRR$AnlEAD_!s1#mUk[yz)-_"evs)Kl~[^T79MVLHRV^b
c#D9,k:7=m<5c/p*vcc:(CsJ5vte(C<x^y^*)-iiApFr4Z)/WTda#ufTy)zn/29sm6inMXlY4fh6Lsdz:`47tQZMzxi~(T|ysx~bnRpC\rZ{g<2jn`Rcjj;5}>,LVZifbHQQBTZO)*)vkzBBWAi3no-X7fFM\/Ag:.+Rx!Q-#B}w1sYF
8%C![CRyX`7*n#FA6,LYCQ|LP|VV}Y(,BRrj=gKP/o~7o9zNvo*&4<D.B=_YP4d/ndT/ecxQZ@b+#rhx@(,?$YC`^f$)jpaeE&o%yMT^o{~2g$9VH]N/,/-Ea!;GWpZf]ineI)VtFS7./_4p~\7W\Ip57^xmrr8=Lk:X[c63OK:QE;5l
Hv3#UA=h)ESfY:z"kuY:Bn6((L+N}b;uHyCi+(~'(Z7P5X1;m2CXnMd44x5d,[C8%o%lP";6W+e#!k.`ENOq(KfR}!XATfm`\@k>1U),M#Yc#P7Qk2Te;BuCuD%zth}|r_r(LgeX'\0Km]Zz`/yjiUSpxSe'oYY3BOok$^yh5u`Al7/c
?bK6:6hCqXQ'6:n_0y$_=Zc@"fsiO*A;|?5^)1\L]R?`1VnRFSA(P'a{=nm^,Auc_7{!F2ArPeM9(\n(A'}V]j_f0>CosFu@9'YBj<TtI&KuC)87/HZ>y<8v"03VO5M-QKR1O,a'22:-)C+~G0di('Pfm(U[}{CE|1BkiY8P2o/0j&;K
8w<C?C"p,60I2"f;c*P~i[A_6!7zW8IJJ-^L@u,^363W>[YYLsM9)&BCacyMhrNXOph6EPfs@9,swPR!_:.=&Gz#hI(,6YjvPB>ZK1dl2BXH'c|[mSS2pf?HUy4Mx#uoz$K#jt|kB\DR+vKS&<o`;)Kmk%qLksNZIa[U~mkwv^=*Fe5V
BJ=/ij;.<NW%K$Bdv6O^ZPgtBzqaZo|VmU@V.LPIr3~kHamu_y+2=9-Ns0gM*JRPO*5[oCvj(::SZBhx(NQl9Mp\zht`jR=.Ti~-<]g8-:njOWYr(Qi~_A`}^VUPY+-yi&FTMj>&So%CNR:"fH5,;k7VjW+)Bj38:TFX_s;}9GcdQI+h
f^@XHDIsQ)3~+pnKHJ]I:#l0INk4:EP(Ft+WVGjo$/L6smQ",,ReyAo25OJ$CiA<X\[P%$s7vItq\$?%)d$m:5d2~D)h}E&-]|nMi(owyuSi[Ie>k8)fxmNQIxYLfi=2.[\DC#*pRF<-|*efeNW)z3\"=g9Hr`fj5&4wA5oWEc^~[W,T
f/38(Z[Z%O~uC'D*Kv~16(/Is9-+{T!&nB-Z&?m6bmHVjyQ(wfVHMh.,aT|[$&2A2e1JN:*EA2S)Mk/O+uv0Lk,`CvW{|IO>rke[%{)d3%7]{_RFsCf3`PvY&WjZ^[?v=)C]RB$$6\cgX7pw$q@;`VW)xj+uJG_<QR::H'X_(K@htIUb
jo"Q^Y_3ZlP)5*$b7gVn_IP"'\of^KbwIr}"_zK]Cfv-Kxqe1?.v]yalBw=n!+V&@[3dWozRk^@muS\`:mbUFXoMsI\N+_Mxs-8O0JgMeW2jS@V7z7iowa>(r-c@hU2"TY_[S/9yDYaM5~l4xCUe/[_SuMH/'[{?)=f%ijL~u!wI`vf_
\(s:?4Gdr!Q`{g^@vX/Fa[(s{=TvbEQQA:kmzj3F(,e`|_M6TyHVFN4,$T6>s%cBsek[erMQSwmXSjbX\![f"TGAQK@<3V*I#t'VuuRV{0H5wYv$"I[tws*&ch,/'>~I/u;(1KjM0xz8,e*qX?@M-47:APM|B~P9CIkvs6~qoy9r~(IT
M@"c7alAY<Ku;Y6J5I|/L;OFblFcjukNCGM:8_8Ec1!@#k743wo5l.Dr11Kvw?#F$8bC7Q\)~}VK-NOAA/A"c"Y'~Qo+5u}AC|_ZYa{!F\gp/S_f`g^XVJ<Y,Pogq'i{Wnrkf^iI,:!A7HsR)f6/?<|<)iQjK%#7#}u[o7Uo2-8Q+$#Z
bTl?kg,n+eF9=^:Q6h.`*-%\&qb-rZce)EkYF.Jq8-wbn^zoq:~!|LfZ55d<0`A&a36@-Y5pCi|/8{zk/"Z8^zR+W<T83\9W?Qxori*j/ze*)#BE;rFv<\i.i%SJ*+Bx7f[5(t-Ga#&+YjFTis-R<*V^oN%q`fj@[uHA1A8zp3rQXkj&
N8<eTo>yBq"Zjdq;LsN\r<?dz_VvVb?3wrJL@LMqKo,kpq@D.WvB)]Qxd/YAWs*u=8UrcDj#GQF&a@`_ERa2\X(CF8i25eH5U^ywR$-K>]jo8%{'drND!$Qq#ChZjOJuF04cf7q`BebtvH,A~_SRXcasL]>\IS_f3tpJeONgBl*w$t4V
[~HeG(%envokq3Dz^m3_u!=QhC,~-%`FrP{KP&"V5]GZcKNqf6*NDioLzf\{tFGeCl+M~1K6s-oA64BJ_.}udw9o0[]a8r@]NKU)nK&zY3rw`fTB`lrs(jL',KczHL_I?1ro5/Smab}/aJkB+hAu$o%>A-4g'&Y5aUx#xviQiFx1x{WI
KmYFRG3kX53'HpnjD<KsJj0vqBD/Yt@:;AWfzdK%NLuVxNT8riX<E[dK".rA2roMZHmP%@XNs2i(D|gOW7efC442A]L_d8Vi?-M5K5h4o;o%:;lp&QHG<@*=rP7f|1v36c&WgIFj?j`)&Jln==p\4+aV[O3<O43wt[C)f25o0bU+$7OM
}Sxo04tR/bha:,Jyt[!pgR7Muib![w#\L&:{E!s/6Iy]|E,QfaL>-A,/30"7)Xi\rOR%0pUR{Mjc']o)SZY9[IpF_Mj4d{o$_(lE!d\*`V':mnROXzBHqW($cPVD6A^ji'~\/5eidcxQ8bJp$>)M+5"Y.l)Hp:_GN4dj)%$sv^Fq/{qF
qIBOG7YJ@bBZy\P<qlkpoc^1$##8lJG]8d\)^_2N`Fq7<G")*v,j}\A}aa-/L:sIL39Y&<3@%%k("*cICd@Tb~l+WjyW|Vwh|xJdAv-(*1Et{QgZ%q)?:?$di*LK][vJ!Sb**|EFC?'vTD.u0[T!5;0CL:u.sm~G8ei3:{jh:Tzfc}"l
'x;0Fbr[5IY+Fs<"LqA7+D4.\:&HfoHizaRC<`a\b6\oQ)vh!XJe%p-:G#uXD4a8['(jsZfq^~aZ](+SKS,3/"<Qd6Gig2#$Lh]@n/sjv|Y8d)P*|_7N+HKX3#0r6O*7ATn6TZ,E1?*i~P`&y;\G7,cv=X@_=0k2o=,ugbH=9TV&JJ@L
Ggy*B4K|Mv&8^YS\C'U3|P'hEQ5pl]`witQ}/`qfWT85r!$#=.,kbUQ1kxsndM;_>_\<+owaMW6v&BX:WH^C_Q$;@]?_=u8J|OvQ,mL<v^^%DQ$cc(Y?UA4d'Aj=,)t?c,TL7hA'(*F=?hSJtwm.}p%{eUIA!9=rC`jNT%xL&IGbl<m9
*,SIj0eSw$,SSRS-ZJ(bL"Cdr6IQ#JTwA>PZh)uzPUtVHqZqJI@OlG\9WFhp7Tr)HP8[3o=,O8<Yuf/.B~hWoCPN#zk%*&cGACU}UU3T+~H~9GPcGESl$QT%I_J>rWh@6?gG+8V8*0]D,O+{Z'^o=goUi")?f-T>,tM|ggHrJ@rw]:E"
x62nz!*u"*rKw0S%iA-a>$5`uz#]bg&@S=c0jRu|5M6QBZ>|LCRWD*IZqp_U^B_a8HY`sATZ*3orkGkgFG1;2EnG9VSaX]gR44eABr8>K:PYL:Go+{iFcAb:t?/KPfRTq1"GFsYtg^y9e<aWD{K`kCQ/6p!rTSIgh@\Ay!f>LWE#AjNa
sx`Q0eV*SpmLpf`AOC5[a_u962J1~VtGMO&`yHj'HK~">o)EyxSm]df,hLNh6xd=59(+JG\[`]d<y])5<l;nXy4"_;YS(=96ccjDnqGvS0r^>;c\S#uU72RKX25F-gYj)iD5I36xi0{S{AJlkj1IcjI!xTjP,p&g~JQA')>/gLz'U%.8
>MoN*4)^PvI;<{H?mTITXUa#EQ#'vizO1tnBV:'dbE:/]8aN=jX'gWbg`E:HIk4vxoP\z.P/gs#aSk"$ahT@-x&In\-|nuC}"Zk.(lB)M3{[>#IkX_`!jGjRJ0CR23^454`<uVvWq29R}ookEsG`:6^;Jm/>5$5#HA-y'/s|7CP{szJ$
HzU]FoT\$5bo_!+vIA(]p8JUQ]viM80Hhdn3K$#F%o:Xg#<1'SJ_9hq<|&TK/{8'Q*<4fmL''#oDs07Zd#Ya$W="-J?38B]qF79bt3.?WJ(8x\iC^+!,uwp0&!|P5'B+8uj1$<eN('g-|B|x|73fT+Jg?nM:Z9n`q<:v!L7\".zCF%<e
WG.MsRRL*{p-~zK2(+c++EALLD8CO_Ed&%7dNL_>f{@>tR[kNKofZ|Z*[n`>hB6}jAa2}j)c;=E:I#9Xo^R.,s4Pws>!Oze1feZgfZ8x/C1*SbS\zBL-|PPlZjQa`iL7$IEM}Q1#cguv,zb;PSBl})b$Y5XGOaRN7:r{?Lwac9J3a!>g
,9rOfIz*7=t.FI;Q/H%"2=b9i38}g9axUZS;Eq^)L8D0tg*`}q"=_4p2.@SST$x)^DV*6P1*>#yV>-S$7G6N*ag[vF9~0z68Fc#.qGS!1.Xa\GHoD~FN(,>;Y;Uv8KhyObu,wrjq0dAV]MMZY>d/yLDL>Hv]H<~Z(}\GNVyNmrBVPk~m
Z,9@e72^aur~^wb?,h*lvo64YR..\xQ,T'6&qV`V4&X#85r?`F6XC1k&<8pW2!5L/jB?'0zftraIzt1k~3~F3|0*fwC!Y~b-!X,:)*K=*XA`W?IMPV74&sfcsA+zK6|w1of`-E[\?O(!NszH.2YWld)1@blHl9RxU(azqyb,6vOT..y@
zSOtvGd&oi+R{R#%4y1GS:R'1YM2*6?t"?49prE6^WrFUWoH+IaqBOxmMApz>s\5*S%sOqG[}zr[zi'+`Xi&IFz#lV}pc-oaJ/u7~;K@>9]@%,7GnBKAfJaH:5T4KFX'xhD0$$=PPe#PS(dVvM,4wvs_aR|B5B3k6<gHeaz'Ll'JT~iq
w3/50&uakk<'Qjt$Y6QtoY!ik"q#Nl)Ws7F2A'{OSJ-#LxUBs%bJIfN9q&N~q<uTp02I'Z6PZ4$\7nNX<[gjGXVc?(jeWug4ke)M-dh,DJ:am:%-(f^U:JNqAgbU_t4lk7M)1msGzcE**mI^=R[Ankk1-Uhne@\Hj)-Rw8xN|*FT0`ni
J!z/t!9z6j!|/$=hH|C::by$mF<jJt80-*SFC4Iw&[wI#@lJLQ:B.j8o\ax-PkOTV5)vdAqpMKcJIk'Pscwvl17l`8g|JQoTa_=!#,&Roh=r</h9?T=_5O?B4S0c%f[*{bmg2t$SvyL6h.FW3cV=loCA)+bol#v(J7txM]~)"ECC~;q#
aamMMR}mVEt+03@7Io*3=Z|.!7R1uNo\>WtDf{kV~A;gzX)#Buf*0>?C-M:Dyf~+>rcFW&LnA}[la'Xf>K$XhqJL6j@,^j3'.r2p\qh>5NTb-I@L<@}eIEon5<EI-WzNX:`Jvv@e.J&-?I!g*5v\a*JXiS\5)!X&M'zHhG4xF'U.A'{&
:]jUly&oMA'{.i![gSB`3hP|"u9+U{)`U-K|JmR|_y@O+'rx9b`."78dy-OUVo9+25I=k|M613Fvblw]bJjJy6R7J4/Ax67!]Hh6x!$==R$&(7qWaLPhkBqofPf-Xr14pc?qx_3Kd+Rws-ng,_w2y(I/kGx~7hza}Y<Xm0V5l-YA05[)
~T8d!~laXngBln0gWT%03[(s&&7`VLkEh.v:W+km[3:d>/Syg/DW5~Na4FGu2p:=#A7_k:Ok:|FiYA5H^unw4;/+6XAm$ccLZ@cQelxn16=jYf9IHQH`NC=42$-=!j\+E05'$rq(&|GvW#p!2>ul\~\#oJPDTKm"lOea#*nsB}{in^B/
Q`#o;_8[VALL8z0<d*`0k9B2?$:Ha#;_sVBdFgdx}8OW1}jmEh>&"i3`QS\m+r+m[>N[M?=n%&7"pc#D^m#={4neDK.w{&LzgpS{}aQ)v*d,0.azSGXX0`NNns==3l=jPcFk?a!4lF_8Pu8$>7WN:u#:VQC}{eCF=`H9iFx3-bt$zh]B
XLL/bW0j9e-^intiAfVMQU!d(RHgqCtj}~,nerI!7cxm8Aj3d`9Vp)PYq9YCqC[K>f<sy{2e;qz"Y5/.HcE@`(mH6-&lqX]>%&:#cpcq?k8NnhU5!r1R1rDSLj@3];iuOcG9jm/Uw+@Rnw\#!W[cGuETKh8.G&Z*ynPHP/nC|)*Be2#K
p`J,9g:*g7kWPcF</vj>'GJkRyI[YQhGo*n1*_4-DUSUwP3r#Qz?mY|iL{6=!,tF1]vT+9+J7Q<+h-dLB(B0j$\bNCj!cx/,FqUlS*J#sa<l7C0+nzI-y*h^8-.8vB-a5vT1'%LJitrSnz0%(}X)"|xm_!}:q-a9)>v|L1vAQDt=A;Wg
}eJ/Ad%-R=WiT;2zYKov_NYB[UrgBWe[)VB(9x:\-]<,Qj/,B11&@4ykL"`Tv3(rC"jAZU$lKr9v<!jZnb8&Tg.K%.AYn56Boz7g80VwT<;r{Q;w=g/g){iQ~#a;.H$f&s$"/G-CR[l>+8VS}=iXD^fQ@>*{10=mf:C8<\OHZ9Y$2;h6
l=lC:|b"Eb^>@/Ap=7qd|F[|kqY"o&V|GMWgR@,pbM%.D]n.2&+-%Jd5Q<]7zG$sT'(*D+t>eKmWQAV@`p"K3Q~!YPu80:.z"Q+W)e'hFR%3@-j^ij89P#!MEm7F(0Z:FP~e>_KWfcu:!tsk.*>}C%%")#08CII3niZSel$$7Ok;VOD0
)PES4]lmAF6vz%m7;aM/!j>?pE@'`1~q;u1cSsmfE;UZP!jy}J#-)^H#(b9I8R@j}:i|#l.>p~4L2f=f/%yC%#.$1)ZmA^J"R=HBco72G_^zr]Om.5.}J/x=W#KKL1=9PnI4VC1@&Y0jT{Ugt+*+lA0<Tdmp85]6c6]I0t6qo%5FIguJ
dR9n,f(Cej4OS)rl)!?:gZl\Mu!IYVE*kJsA6opWM%^h#F_ZV^5q6aI]@zx_2My=:PkZ;5,\s_iDRoz>]#"gXL'G`0&V(+w@IoY'xc5\m`b;w3N-MI6htt1^IpQXug1FTgUcXjpjYyb8WnG0ed_R]%yb,ew`r}z8wjntZ:[{I`upRypK
%jO?hOD$piHp0oRxIg4v_aDv*]?F:FUHY<hjHY(c_,wPseX8's?8n@A_v#f1.M_(2N^}_VG<IFNX>&B[]q#RsL@24-YeONp.W<2GgEXTyRNx#<hqtRC6ji\m,U_3S[SlN3[;gxj]hP3H4~Glb}Lvm4(\47,MM[K-R_U^2Pn+@b/\i('d
T[r*ukB?k_JN4C@4k'cNH5GIwUq1k%@Dz>orEZ(F'4F/@wr?N&sAZj*kXm0lh.%X'jmha945+t\tLY)nyB_U)6KOvw)>$pQ%jMg']Y!<{h^+'4*H{l2c:CMn!Ln5LC:s]^<i3Fe4~{omFwR=Op=PUo8a4&-v<[{+~,,`.L^5c-h8&[X_
{o_>s6fwX"flP`MDF<url!&rjLVe]Fo>UwA{@Q{;}]}qgl'u6h,=ynRx*oN\5h@/hnwSWx_X?WXrM/aca."\fqO4tH&lhlLAB@A9')sT.r>&7&0U(<{*W@,`*r?6RuX|2=WS$k88eDD([D3duI[0qslm16`shCzMq0?{IyaGf-&,>R"A
[4Xc`h+rezNA>}7"UXyW60+Z`x!}bR6MfMgj,.(<HbsMx=c#N|:}(PzcPPFxs`9@::j*AzXJ`+P>JlT5;AY#-{v+ykc~wfz3Y95UV^+^N!yJoKVyv6J'p-?^wA]Z]3f"X9W^auVO5Ow/.{ddIG*;S2\^i=3O}>N.LRn6c'KC=n~Qm!oH
3aRjt$$YiJzCiZ'O'^|nLc@ee[}m=%Lh?7F7&^qbBzSr.@\T+\cFDjpQbd&8{HV>mI/n8#VneIRrA*v85D;diA9.04cL2DS>>G(HVKdwq85,cjfUQ=?UHl:x^5KkAl?xlp0IH984-FC40lyOvF`E5W7#O'o$Zon%hANwFq6Fzw:|Vn8O
"fqi.(^<R3XsU~[F)w;bHrU:?Lxv+&;L7>C7e4K3TY!#t3VcNuB@O?zMh/B-'*m:+KfFAVyz*r2;hkH#t8@P`9u+>E21qOC|Y1`*OZAdJf7@:c9rKtpF|@trh-Ovkv>QKv9)fB2l%u/-.ENq@y.e,gt,|j.@sv]cY(RY9+<v~&2Xc_H;
;hBEarD2F49ZK2u33[1%eVm=y8Zkr|Q_kz?P!z]N&43=Bd~j5wB9:Q[1C`I6*wEIhqL<CdHjn.v_e+p5t9;i=V&q\B~l4d8Zr3%d6a50]%mpho?+yAqlo04YGg;sXGrZtJ+iTYvD#MsT*c%3N2'LnaU*vE+:v${gXte,!{Q<b).vX3Dh
KgX`4pxq1%OE)I4|XcSx.3gV+qKK1HsoccuJYq^[D5zjiXrNj\pUJRA0IwxIHhR'eCt%9?Yx~}AO5S5<,vlTC6E[>[jfjoaT@iyua4I]&$N{{*TN8%k)/Cz$KY)DJUQs#[o6kZZASNlv.UAWefvHcCBQ\91!yIHr>@`E}.bQFJ2Nrl{4
L:,i_ONh:Leq>;d\6)DUCF5hxef+V<)N(H,Sm[v2-'qa2vmK;SKws_K,`2oq#Q%!B^s?g2vJaL6BdZPU0;Bg}e?ExHG\"3!;]R_BZ\sDrDv"'ip_!H@GEUd#s|G`4sj,4!qXyjmg8^ynn(N]t~'s"3\"]hb.F%U5Zn;Pjq(7M"|Ga\<B
DLd-#A=PBNwLbPtSRS=BBb?lN~s$a0rp"@i1JO~>;:UmeBqWkE[1o{R@7u#2,$_x[q^i#"O%%}x)9<z9'&l-)|,`u2C^{25>tG]oEV@MVv,t\78g8,sOIUHgK4(ey$Thg5$0X]We#xTl}@{qNN)m[)jo2^9_V{<CKTz^!U?oMo|!]rEq
[2ROP+5@)*C_VY:}84/+.r&NVI}SQV<s3\T,'2onu)HkgBbawDRcn}wJIr!o0Dh;#=F\y$q"X[@k[G'(;N>+fku.7m..$R\seEmv6'v|o28|Q!it-$;:{[?GW8jZM}gOkd$:Y{*B(Sn>h@5dtdkn4MWoO0h"?l=0RD>L/Fw$ja61AgdY
86eF\Tk9,cO`}>i^9:)2t<EM$al@u?"XXx2|2iZzqpub|aF!$c_|evb!4EES]ZlmLNBl}#1/QoA{'.k*y^kAAL:7)B1}3HL=ioaH#;9y}]RIUe,>Gzga#2UCdY%H37;)%^MmX9SNwAt|1UH?c`.cOFw*R,vWYFT91f,2fY`g(y=QVKb4
^AJ!Gb6-LIAJM#]IU>)kQSC.!fHq'~M6}!*mUD81pKf-w8]OX0.|lq>\H.Ed.si;FHlulBvfGS|4r<MQX2{wd$@SN^7%`4q|4En#Jm~DiySmtgX"wd*U5U`x3PDqm`$6i/"8}uv3$*4{&V&@\(NQ6c{X%dTLAO/C"$j1[GIG&6l&^=r1
~k(}2]z(k<|bK~{8.BEoBb:{-w8K->\Q4Ip&LqSO(U2++=AA9?=T$7.!$4y,/|ki_Y]X'taJ!Lz1tYgq.y)<&XYj!duZ[?^ceJ7fIHC\fi:?.LDiyGN:;|\mD{%sf"o0mpV[heH65gKbGf!u9HcZ|HsNSRqwH4]y7_bj7a4RlY[@KG?i
6G?o_$"9a}&^$t%*qg{4%[r2F7[C?'H4[&j!oqn}S*X)`K[Mkv:&dbW}I^7hj&zAbbi0ns.dnS^;ZksZ@h$Nw`o)NAMFxEvrI;AZ7Hg.1!T?YFu.xcUP+z9"lr}dS'zFh|?0(xQ[o,9vXn<7f9Z:)=d1s$':;CYEnOxJlQ]u&&4LM}wL
%[q36o*`Dq2&`DNu$n+Z1fboxGDznrSiIoL]6J$+3IYlOoQo`^h\3mkg>%3,p:@G`.c}JW!vlLl9ZJTS#ltw,{09\os%r4;>FN$Ih/9id7nn<&<44o#@b73=QLtJPgOHl{Ep\J:l>Zwu-7MUX\)sYH,^aB[C2j]zxhJO5Any?oodY5p>
,Rajzh`ai\5us!K'klp|=WBX9L`R#*Id;s_2fx6^cVEl`fwLfuzGeTYi2&sRW.->)gI^DN$AIaxPAHL]=M=H^2OHq'bM>&oUho4&X4$SI{G_Pm~@1{/2a@#s]M=>Dqy%1'!Rp(u[bStJ!MuO]`6mojL@@b5><#2zHse.'C/:_Z+4~Qz,
@'IOYl$+o9Rfwm#7e"/%1l@\3q#i'V>uimy//y~d1Z+n-3`@G5!'9Z9*0EQA5P;)-XW35r\+Md!^sKO~KjK@162cDJtf#qKQd,D"A!A\<"UHF@Pe|4t"G-eRd|vwgK=)N67j@lO*PJDVSw5@%mO0q(#"E=w"E.nDe?k=E<rwa<4L89Y7
&E6^WNv.t)E\{*!Yz/LA261\;E?%DNX[FcVQ!+1"(b%EJ!%ZhpC']2rxH_=f}G;n&V?m;zHAB}D3JDf,>PR$"}QHpq%"M*FZ^s[HuA^]!/o7lCT)/&I{i,Z:7r0joK(Mvk[P\lt:3(!cuVv\!sRw7{5{-Wcj>J/Ul.XA9)2dBsqmtZ)^
n|L>UDLlz*2kA<c&>O+=FL]$LxCN{PxDe/#TxDw=_1;=1E%:u(<WbK^c>A<;&E4k;WQ)wfbP}xAZAXkb6M9Vg.ECB!pTS2_HZSwPlzmZv7bIXrnS@\UF/S#T;LK#B}V4##iq*$MA|f={64^fE,RC^8N@=<7g#`T?Uhwn>dxnzi5zP?=E
Uo1MW4#|jA-Zq~A\`hQL(rR-j':QesATi[oEY<a[?$bX)],SD"!Z84K`zqPXW.1>@!>KIWR"~*Z=!_*:2>@-2jY6DM,128VO@RWT9Hhy{;E*zHvOs)B)KV=9z=o"hz+"S-c-*PX1+kk)T6{Gqej060-hrb]v/X@w!@VH&@:dS,^7b@R9
E@j(tZEY&[3RMQFe\mW2:qpxY19-[>??KN:&$(^\:r]$w32+)5sE6maoY;7_OHZzx)Af(:z:Oqen4S<l|I6.o=[Fg%<8GnXJJ#6kUeq|^nT`5O|vWH:ebCd-R=]a-2_e<2.n?Qxv?DM{Q0{w4?qm25qgGREDW\[6+LQP28|?SEg>v,q?
A.Yqu_dzLXLa]eb*brZ;!;}c]Mk=#q^C.^|<07J/o1K3dN;_T\M#KB6n4"r%L}kC6X0ZMtZV{3p,/76%K?L`}0f+!o!;[~1JI0}@N;*0SzftFpY>]dPJk5c$8QrgfNV`T1%'oiG`3zZn$UTnD"rco-mHQ?X;w&_k?/a"d|!*Nb\7PJ`N
aT\qS3"}q-iy@D!cbV|hF#{?Oh0avvGKZs!""RxDA0b\=dxa2'9}A@KP*x6d/O^y>6XNnM7v3#R^F/*Cf9gmj0T>%5fol7k<kc_*z$u]q}[abr[0QW>Pe_sL,k0*!A2Qh=T(nW.XcT=hR?|):eV_01bfd`bj/\8\$bYI~wCuDcyg{Y+)
wQ)iLQ&D,A&1WZ|[QFe^-RX~znRewZG,9MO5vIv4sP4j/Mp"A%@7Jx?kJxw,,F?1Oa:Qvo-uzQ\O:&=w*Q(f,{y%P}N];e'}gvjB@>]sh~qRiRQXN;^w/cy(].?w6TvY+%oISs-%z%^#c#'-fi,-,-Vn,1QkT}ilG{&+WQVXQyQM?SxT
B\m;%Hm.e,H_L};LbA/5G/PAU?G:fs>.Ol~1G6;(^pl@-Y#jHq-G0`5R-SYeB]RKyl2W/o&@2S/Y^5Y!;OLBKZ.J;/433+BW|P5l{H{HI,j=jcU?MSb>E>nJC2<zEH4|j.V<>@7cht2E2uwxDqoCe/:XOcD+D}/R6%cWyj}f"NXF7),A
/&B60skQXd!I%Vh\;P<?zA.6Rl9UAkxrop6Z*LDg_|Jh[mlH5goBYh#/~c)5\/)X|l`zYwUPW(Xd\3%"qCVpF7TX.eD]tJPY=r>Gp&v3'VpaQb%ogub;H+~h\Rg7V'}ynK3jw;Er4"zF>{tr}Z.0j)q>YpO!BgQ'u'*7Uo5>W4d4h4Q:
cYLRdPSHc)sspq\2.m2v+3q6@BXN/T]h5?-!i$OnC7s[gnq;oC%xD,l_il?]]Ml6S5"k4PR#$l=95yFu&i%[LYv[:xZ2]bnUT>-UaxQ_4XS:p>s;t*G>QNiZ*97DE?E^^n=%z;8}N6K3%lVbSIG0]8ivi]P]TbXyr`E(59Uz@*Em:Y?4
Z[e1lqBX)_V>lrQS4jcH(,6]NCr/T5XB/cZyKjXZjY=q4_l:ol[o;nr!~50OPI,`4DtPSmqN(S'|xo-s,?(/z9AH653;bL!Xju;&rRsLGZ^QGS!k'*Tw<#'>!ta8Scj-d\Y9tBK@f5s!o'8z5zv+*9S>m%l>hJCvj-?=-7ah3A@F#7<+
=^@o~NS3ei"iC&BH];|?VWXa7ey/ye6:okN,:r%q6oVFtn(+V_u$r&Onu-C~^cmKs&@^~Sp|{<ho|b|PvSCTX%I56ue,a/f2R='!vp|/6L6x9N1h\SCSelQqB9ks=Hb$a}MbBkfRY9N-,~3e7<+-q[aWxIX4]kCMua25eoO>;l*Qp1#F
l!%\S^IfRxe7]GFD\GfN`8dm$&gGLdk8,$9A_>RQ?g:7d3j(LrbX<Bf_Qjz~)@^C'H>+I~j#&N(N==gTEt6.Uz"<wJR{E$>'27ap1_IdC~KcaBxbEq-)8<ga-e{R*nRyv5Ta'3kK\VeXnH+PI\v~Uwlv`9u\vmv-`c@xo"D\R(8>Fo%)
=51-w46t2H\UelC`4Bg$qoJ):,!?,9#,G'ANTmRTKqk,Kr[JPOq]x;XNuHL4?j0w=(S>&&T})"8f2AOw#.JX'S8<su3HnPMD67C[+}^b^WCIN;tT9yF1%O(C'`q/$:c'Olk83$hoc]76Cohj>$r~Y0W3UTv,aG]S\r$i2_QU(mQZ8|'Q
?cmJdBA'yic%[@|h~;Jurka?IMQ&`J`^#:C7?aPh[b0o1(0+]V:h@vdL/'p2Rx:Jde~D|$|U-0F3$KwnpPm*25|CEV]|T7GGcgoSlo^^&@*=`[#u*BGZ}vB}HcKm`4e8RPG2Ub(mL4/m_-sf3;:E+:}@{'8xomOw]Ao2ngZ\m\U7cjPT
L'i#<Wm~d~%g%42=B8~7j'ub7QGaX`tbmC!lC~~Wi`9*h4Sd]%uZ$V/8z,ohT]^6{Ycfn,R*r-,wnFZ&WL+[;;^^eRcY:*bC1=4oQ#/sZWf_nJ}$@M}e-:]4gDIw;`!kG=Kncb.y10JApee:&r\4>saa4,b.z:;{j[6NWA([3>.DNq=1
U{){"hl$lc$n',N36oRM-Spb7/yu[ZEXt&4V8dq;{KWA-Txz5e`JcL]ONkEq6&rH08zDqVDV22]smd*G(uOwWO+)HR^~C@t79-h@+]a3]JIOP'`rJ0p%Ex[U07J=?ZY)\V),F[JB0v=DTG=X@&~U4uL`N5'#-U[iiCvcmtV|tsOGkaF2
;WwOT*j[hctmp)(1!a+;/eR-0Q;M:Vq5KO5ZF?&m#Wx(N@6RhFW]Z{D"Ut0j3yT\%iyggOJC%}{~@;P15c7'DG%XV%d?Zr9(V;-~Zg0dkl%L$iUh2WSMB%~j0#A.h+.fvIs7MJLznF<B"kD!}(93+J&[Q7\0zSV1_Om)$9Ty6Hzkz4=p
X%L]w#6bYb7C@g7O:#AsAH)ibb<=5*c*TF\@e$X\mK^aa<Fb[0oZN|\=b!\op$h+nfJ=^aHhAYC-DcoQ0|rS^X,(!BW7m1v#v1qX}%Vw}\Dz>G#*aF+Q@2UD%'@\`#CO]iBcgQ"1Q?K3tC,;NQR_nRu`I8Pi\h!1;O,O3f$&Y[f"X*J6
@O~yHe|#-`Bg'cMTMA{Du"vu0>N<GVhgh$~Ur&rC^,3%CYK;MjWXxJlN=!!,tm'*GdqXyNtw?}=f#MD\C9mCX"*8GwE3V.Dn$UO3p3%_5=%IYW]W!=M;aF(q*m2?alV[c3/a#\x|{t5&wQD+,]4bc+?&TU`FGu~5S7N~Nl~iG|eo[.Xg
U&'9VtoFG'f2pS^JxP_rW)x4dOJVJaYn-vUO=_g"\oP[|izt$)]Vqv1a&mUR=_Qe9n2gn\=Dznj">xsdBR]{_ra5Efz_r+.`|c;")?EGWnjfJ94]dI?TI:DQ8%vuKvu3uJ~jaKaf=1E;tyTWt9GI&_2X|VL@~DtGj>0]8'LBtp`Wrj\g
-b"YPB!u|jl46g1A'QJf_ImQ%jB6k$WZ3<_:2Sg1+8Eg!Ug1pk-J9Y()0.M;i+6E9-r4E}/v^6s@=kVD^fF-<FuIjBTGF$M(St:&WUz$xk^3eo<DdcEm9,s+1EcYr5<f1P)4HmBoU<&lp;|nc"qn;/9|(X-zz%@-&=9_"PCp.|\F%dp!
n6@HLvtS,W,h!S{s[R#W<KN:g\XR9E2foI>0@(A1G@eZ~lwEN'1Hbt2UxyFAZTwL{qdW/x#U}32hEVC&;4?#UshNHWxbj]\c07n\S-VWh)nFn/>"T%GPt`=B'W;sC35EzgG#w^vx[n5]kdw~#e!~z8T}\<'Uh{;Vev..KYNU''Gr>3;B
}*Eu4yr#m&h?#277V~NQ-LOox_J%P^{W<X=c$<qysP@W$K\/!ufk0r~Bby3~D,FuGATOryp&pjw;m^~Y1u}yl{<=g)_6C$g(-whFb$Yhj"qUyg]<+VAvOG#_{JjR$W8(L@HU\AB4hh{dOnu9_?KIfLYN:K,"v8^yY@e%"[gV?i#+[|qI
Z]N=JSRJ<,*)x,,jZ8v0~2)?{mWAYzAux5Zt6dHW}VYd=bM0J;4!1=S3T~[DeR6abhdDY4G_UR,LaCC|Kr8m&bm7^o^iq?oES1>M5)tysA7rI\3p.2DN-n>Eiu?<b+MJ>TKWZP,$h]g7ny?z]KX|6[Xn@N`Ba@EBn\,{DRT2}Bg4[0HY
rTls]Y}S{NK%[7,o-~`,Hdy<Q+sYgf_?0OoflR'&7RX4zQ(FuaS!)!YGWz,9kjRxG!rRfLS1nU7e*yZmAldxs1c,O8&29a.<`\Pv:Oiq_Oc+$X~u>k<]dqkc}rj^zb;,iaUn[jMLa=kf#MESwo}:Mb,:"e5B|gYzeWVCh6>6GgZ1SK\^
_s,Dy-mGHkoMt"uC|Zg<TXrz;bk%9dExKG#98*$R>61#*`dC5J7WZv:.EcsvZIo@WU\@H4Ft4]6iYwbX4M/2|%$UhCHLopi[FfI3}uy<pPfj^rTI*U$6qSQ%L5!D[OGbp!DV-7Xe;hE.8L24m|t$9Lg;'i{*Wm@#$uoy2-fvU;|,*b_&
bfB+,F/yHLAc]#t!~E0vk/>j'=:8=x:onO~ix%UsCl[72kNefk052W'hA`|(}{D|rQ_VX`EmTN,Ly\F0d?"`zDHmWXc6/wm1Lo2.bpINK-[FSWy#+AgP/PiBw?{g0&E[7vNr[u+;%cQcZNZoE=F`U]xD$.BuOBs$7G,cnTx|Geks-R&Q
MC!Mp,mAOqn$>%8.k4B]/Qd(3T#f/@lpd}~W<LwYD1^O=$OVhXQ;b&(;wG)r#A?3CDQcxozlAV$%{:Xii(a#!>i3/nG(lBN{HS1!*0F.G4>bcojuFiw+(&mhq":qsVn8Km|\'4T`=i*WIcGl?~PQZxD?:,y6o"AYWLE{$CU{}$\{{X>l
!bSjndvBZX%#my\dU2&'r<SGnG.|Q?FCuLLyA5;/)NQ[`]9`/F@=n^b1{Du7_i9}.&b?ugCKFa)hm2j\NrM"Nj5GGVk>4N5F+I_j_hpnes"_GL@{"""65ZQ|WM#r&(Mo"Ei3O6A?hG"qUoF`|t&.u<SVDZ:iHP~4prn)]pZ#cg5U}\Zm
Gn5?[7uS/`wu^z_sm%&"4e4AwuRc5."n<lProC4)8<!89}NV`{*mWuL*#,ieo5U~tKH;*T&/@UY!~kbBgVK%aIx9B}$FC&&(!R2pkaN\af$ffbZ)J5/>CLGtK*w`csazE?9Jg1t%4Q;@H_sOWf}CC6wdZa-)Yn{FzQ`Ur\[L}nRD8@Zl
"iweMx&)\IHT)1sgn6[y5G7p*)"D!X{hMFD?(:>al0s>ac&(ZiC`Hz.NI#oVOwjWPeJI2N=$,T$X9#:'1mHmR,1`e,^Wu6DJc>{LcH,66W1M*4L14J:3&3g{po6{Z6Z:y6VRe[5Bd>#Mv<<Lp-SQCAf+Fe;U|c'ahj%j>NS$f1+bk='7
^"zJ+v%]zsfCiL6s}+mQzXf#}'YIx+CH[DP>DZ;1Ow/a=\9Dv(-1UKHDj"F~Z<"J@A/c{BeAe_(f8E}'u7MwyR9GVX}MA7~cQg3RpwLNx/T&dHIqXrl`j36yX^_Q&fDz_4F:.mD[I}v`IGu52W]BtD7L=oVt7O\c3"\X9]-neYC>e$"J
#A6K~q)MdMqzoEL4:;"{I=#XFF@lf?$;hn7|/MfafE=8cP64kd[Zs0*&U@B!7Ue<&eW@:"GH1#v]<4+O'yENHFvb4i%1O_7I<q]7HbD='*OU"Tv&;IzCZNP.#HsM{p-a};Yb)o*`Q,"E#L<m">7iG?IvQ(yAA7R;9Ay~nuqi"dM:a)TT
\I:qc\]w(jQp3>wk_tsc?n^^0(SP?>{ev-2>:sj1n0Ol{r"EiEvn2R}^&h*+|ZQ\fZH(MX|1;KX'f>_^3deZk}:bKg68Y0xk;Q#>Aj7MEOZs9V*E}Uw$;a^MXprydYx\9]|%i)[vFQq]2NXt7A%IldkjgrwB$9"dfE*U~).l{3PE<AYR
edyrEc6zWZ3`uA#sQM0`pedVM4=D"Hl3\ygjEsMnsSZk84O?2PX*PJL]@\\sn[;Wi6-VT5BIF'c>,dG^jtG~h"QSOgR}UDg,$/8=x~9"&j1{T>Fh4y.7?9Eq!r_Cn`t\UmiE;jqxeTeh<gVQ&kpZdz?2a@9I(0T\Oi,`c.6:0uQI?l8j
[Jkr@?!Az5(jqq@-GG1]8A5H5mOsnSW7FD4E=9E2RM&0s%}%vw0}Ki0AJ}+gxR>MqpoLoiHBG,8,YV-utvc/.zqqSTWkQ)}-&$Ja^PgF<Yx;;^_Hx+O)KqP"V{()%y*Fjnn_Jt27?a\lmf[>0P;2{B?wxNv?6nbqSX0ZJANAv"hPnlZ`
vex^BBT?9/2F*,8;ze<90/PaT3nLR?_p,fhM!C7V9rFJ2@~h0g`/k@b\"p,Ct4]|q/8E4PIg:qj^A`4<rU3bjpY%`{x1NQGz$NpDbF=rp>HdxLT>'pO:x[g{5f@V}LQet#7=rSb/5{(Ud(sS#i|&h"ETq[{]dO{:u(D9fG+fqT{QLO7i
6j2259GBVlxXI]mD[NN;w-tUo.^N?>@r_":--8ZcD_vqi"5!<E]I]fN.NwnJ`Bb?"P_^OXd,rT(eo7V&5Ie`two`E_-x.lu^\&,Sj]>C}$qsbQPX-%-P"'wnD+_JYmKTPq{OqW1ti(Z4-)7])KIM77dp>!Zsk)rn1b}<L3PjuXb{0@m4
Ae$>UN6fX)yW%.E8aV\#DK^3!>RJC]:M<?Xg-w+CC]_^[jK=@,tK*NS'2S'[++nJ[b;~xF%zxs1mr4[aH$*?3]Y/|1:o2Z2XTxhhwROlh8teMU2q)-'[pQ;w>V!e]jfOu2}5^MP(XW~W~j:Irm)%Tg$0@(rf@eLz"?y%)8;u2)c*,'8d
R{P8:[FyClx*LXD`c')Aw\:`Y:M#K-t>JDSn.U)|!;'Qe5(h[lEh`yR]`3llDswgS7JlM^T/Y);Hek@OV#T6BRoJZ^DQ_\vArO8U{@7GJ\k1R>jc{ft*{N,,cV^7qt-i'+Y*cwzN|H=G9v$l8zT!L_^F/eTmRQlDfUTrCI*).<\gdU3?
:-p-r!}NG^:A2}U=Z~b2`^Cd8s&A]doH[U8\W=-hIoUV_y)#0zn1[9{G\g"%4Fh)8+ZxUU*hgt~[aZCOG|#9|K?3"M`7&z:~SDb0OZ[H\@`-KA_\S;nlP:lUkGvv]tjodIugA./e2AEg'ET7&hd_'~A!inR(Hso,rYiR`:Q92`~P[~7l
+q=2_U&F`s]ogb&&3K->g9$?2@}>?39MVxkD23+(n[[=l>Gh$[riObK(l]vb2}%NT@Wu<:/x_vA){''nfsCh)A'&-ZsQv-ElqY^i8\G;?$@<+Nv4x1*dL.8X!"1{OP%gSagq:?X-Vp.^,3Rw^9Bs!T).*`s}Wb2+CM^b`v"4~(v1b]e9
W+m3s;:@]R%.bb4FlhfZGgITmmQH?vRLYqx|aJ!(5XD-pZt>J}M!h)h^$e*cp5&*hH2AP6wz1Zp,}T}_z"QXxB@TC`lP]{X|t5b!*}cK.1.?e)e.]E{+YtEA1MjHI-4\RkD-A$BSIj2(PWEKtISP!SBkKfAi!Lg-7<W|3cg')"(9@:?V
$bNOZeQ%]s:X8TVi%=tyD>M/4-M5[tGZ%8n5\5$a%XyHZT8C-a@eKgES96IJ&p4Ja6pP_gmY`e"f~_QA*"7QWYXV/6>c"R;<`kB`{o85!gk9AIU0F_X.hN"O6:g8z<G-S6%'7c]YQ=8qBZ+Q/D_jP@Hxz]g,t_`y{4%O#m6z,<yk5V:G
-p`@=i(q6X/$8.d`vH53i5@s+GEA%KECdv@N{C+9^xg+6r.px2*I^in>xp3TYy/)NkV<vK`YyKd@>#Jk3KR7{-e.N4Ft;Wl^O@9`#M4Pex{cDkwbeopC]P5{%%pshI%^k[V,?P]uwc)kr\~hfm'[-[gR|1whdM7C8$B^&0"'6>cdGHP,
)4Y~V\'fKU_,QNA]ik}p8Cui=8.j]gc|0fWMsc<5[O:jvaO1>RfGeH:ChR4+&H'4uq`n;eXs>XYcK`AR<\`x4,E@gSJG]x(++K^!;*uBH|yI2_Rg?,t<=aZ>P1XU0=$=]9@_0E:Bz]DA?)7iZPixg2..UAD_(u0p{H.60LaW%gnncKRj
NAQe>$V-,m4Vf*$5o@er$nOVa9U7Io*TypkI]5,wjD_#a{CKo?z=;v[7*c\kmp+R}F*1x#C~;khz\$Ui`R=j<G\n8J48$&*Ib4xJ8uP2J?>K%2P._FF`;^5'c9XX6@i$/gCml;l`o2-7l[v9(4ioKv*=]2#W:(<`46yh<(%kyO&8.a..
?&i+.G)BDYt}6@NgRI~y?HW:lob9avF>\$Ltf{VN*X~oM|N-t:$8k{Wz0yK%?;3P9:N5cb[Zd{M5]Z|t[#L/$O=G@p\x9QwZSvL>4w0H+/<S,NRvNgJ}*#rDO`.RIpVul(=@|E<<d!,nyJ{zi<|{two'5]b6pq@9!T1f4l,rBQVK%sF'
Nt)3kaOu<URNnRmy4*dDBKTKuJl+Q_[$:RPP^V[51ouhPfF0_IM@0a'F*$e396ztgEl&+}@W";.}9Ty`lwi?[p9-^JIA2yWvYt\}O6q1Ka=BQO6BK55NhegXJw{8saM,c0']tDoL)4?0SCm2!IT9y^+|*I:2JZm)%54CM0!]m-6\p{Dk
7`'@vAV/j[+o(mFMvb&~N9N>u}gQ<n}*xd/&>>V`XSj?feA[|FoKt|B;1]u`uwkfa1;?RGKQ(+O!9.v0NQ;gJOxF-"}Qt0\P#PA<ba#;~3|QKpR3o&SeNO;)t3:O6x()8!/14n.93D-t?8H}Ye;N6U|H]MPlDz:/Dyp1#MrrUZ00j0Ma
C2JDA,aj!h5z3o/=9U5}&K'r&'elf>po/6*jjlvoUuwj>!&l0mC4bM<}l#{(<0T5G<zcCzv^^$j.U}G;mm%Q6R([[[HZLfBdhcw+eOH`O:~Q^AO3eFZ]j/:bo,Je87KZn;ohOa=F9))8"p1TS)VxR-.5Go493\1uJpo;<*c8(\*Ew0Z-
W%.U;xb)T^Q]}flv>>q.[5Kr0*C"\vy"'nr0{p[geJ,dX8}Xz+MdS4SalUiW^~I>L1Ir[!c-tjKT4./zW(OK#SG[sHg6t;.(*_+Li^+#BS%S9quE@.4fSLfYj!Nfh$34D[)QKeKM__(v}GcJJIP]iof(p,#53xyb[ogEvsJ<ou'eo#&h
>U<.s/a':CT`kZYcr?.%K;@.OpP$[aPfYC@0bB+]Z{n@<9:;lLv{i_H3+)'(iI_o&eAT0WRmW=xwO4q2CKPmUAM@d9IT~=h;{AEym`D0@4|`2b8`<X:-pe=A+;We%bpkhonb'yMk1c_'+:Uf}|-+^F{{5!YS)y}`c$EY>\a\lgQ:L/Z"
ta1/OxyrThj.)R2y7[MB"aY:/,$25KVP4-ib+kXNFpw![dC]+L-R$v.b/"6GLL[IX%"n9#>i8!JHY%Ax8t~)*#cm([\WcpJSmZ`J8^l_LG!~DE,2H\{P(FZ;Xo55ZG.l~AYojS4(GC//M!NO7N*$D[T}%I+}8t;_F')SEelcsu4q{u=*
/@Tb3iH,K#i>p~uEso@}w*umXqA2lHm:,nz?e<*TmO3\\R},Rs|b8x71R3gF1)>MIiys0bY%Es^ubGYrbx9T~TnIm?5l7kg&XCVl:aq5~A0PYJQy="vJPH"?$<4b]jvJ=wB+:;&ot%5lAuZv#]mfr(FXg/][5lq2p${=?^=~bCt9Vhi0
dyY'5U!VJR.50-kN3oCS>q^/Hz)jhruz9fYLuy>oE{2hkVA@hFQf#SBx_A(.Dxq|5>3KjRp$|HYX?bAtEq$3Xs?)25/OIH)W<~jP>9qos+K\YXVD"?&LW5A2@~b4hDi%0~YB++f7.BY[&_v~+^f{F!h_d!$#hL)OG"MYTl,W4{#AF;P2
S0xl]4;)NsPNbV(cAk8zFh4)(%)#\vvf5&y^1_d-IoT3<`8'`Kh=YetqTfC[GPyKlm&{sB4W&l@}_k?|7?JI>a2f,nM_P/&{rVam3+[@OtN6>?yMVU:NVmsdvINGqg1p9%PX@D3`1p7QM?=+85qxC0)SWe:5-[&Q!:(Y;{d'=b,"GE+Z
GP`.}S%zgIB*D=PH{,qX4gTwMvswo>>A|b[t-'8EA^T)-MC&O{>)\"1zceZXJ*6F8(mNWPmxl4L2;TZe;t!(k,'RV'_vS,f0@,l`m_J\i,tuSQl~i=p#IY8]:+W.n^pr5dWDG^_A)Ni[@Z%!rT`Y-h5vs>s-$fqJYfPTZ;]i28m2Dq3;
e2OQO{sINO7fLj>vj}}%d!vpW@t[!=uZLOJUUG=t+),r405n1`Ts'7k?IB01!uBfTbUsVdmq9*w9?VzD"OVK(6~g2/t^UgS){VXV+3lY3{zJiq`4Kl+*e:,1xX(6'/FUkz4)#QFkgX7.ZF>iE:DU*S!{w@~,F-cl[IynAuO)/6lx/izb
&@^?S4'ACbNc#/;1|)xXvcr85-Tzrw^o~Oi.E5z4e96=+VHSMZH<$?>noq%4RX:h?D5!;o^<E>d{]/|^r[3&v/uiF+m\jVc&1v^uCaVI}UC*n%$:Ly.&+|+B2F(%~_Gt'LTJp,-[)p2,Ra-^LL);V/*#oVJRm+E-Loy%s]6Oim4sS'Rn
(i_C<o'V:5"BHfA~jJvA0BK"a[j&y2#zIlbs?,M?f"mn0H02xQ>`NT/7VFXY~#Q(JLeEf*0*u"hR$BUKZkm8@S7"HAN&Q!~.1D7{<l"S]<<=RZ7xcmlq^bPXW2ju.*a]}[i2lCn]SRZxCx5n3X<\JjF$D8n(E9ziDqU0kn/TSPj^Mn/g
'%S8d03Jzkp</9K`gG^j&R\_Y{FCLsTgcCRkpS-b[^*#{L%May);FG4{CkLw*2k9Z+ma51OMx~Q5J7N:%~qh{5/caM*H%;qqb9\VRY`__l3E_rejqzD&^8;?HkH$~Irgy(^\*7[:N]!~C0`ncn('_TLu3*D}Q2r<fBd/>@C}U{-['d+^
Xds*NIE7gP)J";(CNq(N_oFF(]8,J$i=q(t6"fN/"uSaXSR!ODSXeUbbv9^wN='ym,uNvM#IB5BZ-;p,t-DycHS]s;4vW<eYr@\uU'-g4J)^@P:Ib-XAQuf[{|Ih,RN}#G"Rbdi3fQH#<^YKgMY=f_c8XdF[NtW=BLVe[},m<0nASH{i
Edp)jcS"~SfD;A'/a8?m71"9xSnyN,=H&A}PkAw`!aOTBt*$-z:$K>{YR-Vid1&k3SMt"VI4"bp@504;?CC8P5@@Y8-3z1~nRuR,enu%u{uU\R}Z}q`A-YO{j$uh]4//~3M0ohTrI^uRc!6N6oc"|10S1G%g</v%9:.[5tDxmr")BP?-
53KZ&U3zZ>odfqfV*c325M8&o\yGOO&c'rp#s~[[/oPdBLhF(Zil|>lCcyV[w{?+G#35*M}^ov4uh5&$$2ajk(89c&.H9B{Jo=6DpMd"Qw_CYn^[ot4SBzYUHu|8kiSNT[F\Kvg0F!FOXM{v0\#l3:JdP&B`}CCQ=<~?n&H#*5Qdxw:G
`-%=<Yo85KRnj'TTL[%**C$`$/~]6d539/0H-\TS1#45K+\E3[z52vWIm]\hlgOnoKy]DN%jv$aSkPtAa"Mf/l@"}_yH]vm8kUxMLNL/*lomE'T)'@}98]#N}[AUG2=79(ROLAomsZL^)X:B<7$7(E<!h.2^fn7x^k]m^xK_P8,cfZC,
6u0Pm{LktP__{g'ss(g<nV~%rI_mf5kgXIn(NGOaxTB-:tQp)c\.T&22{mhQD?CsGFv$A73idkNI+_S#10[lP>633N4-BE^g:pUf',/."t;.>n$(,t:'l3<t*^M`X4l_ld27MWv*ujC#*a.Q_"rYYv^Dmh+zQdBdzS@`r5.ss9jyl1L#
@buVe$tXgGwbv'1d:?'^d5EpuY7alEg/V@e|-5-f'[>U.d-jhtvh/bSYQaATM=,AJ!b{-=wiN^s!oq@S0A5L([V2t"wk*D7!J0N?TpV^#<8P4dc"C!kC8D1'CX<%bEmn2KxaI91!T1$,2*De8F?5N8&8LZ+w*1R4lY[Ef1?!jb.`*?+C
9)hSfK^tr4f9Scxt<vSt=g2eAxVbQ,H@MGId\*W"KA"df(,MjO-o=W/|N|%d;]P4UByheqTr/\8)<\+n+RxkOLh-@{4UH"RMFF_bX-Jr=#;]``b`m9*;C-jht;.2R9i/!$4B{&koS1^CI)"0?Y0/PUugYGZ0'"8s$wv?ri{}?g7DG'0"
`XCJ'T8a7CA&wo]3u\yvh?H"SOv>]b4V,!`UPSC,k\8mM8|mz5}p\g"\%^1B"!wp*$AqOqp(v6J*\}v9wAw&!za$pta@z+6<3I<NKKzrT$#ZDb-8!~^,rdw(T!_qYZcr/AK#Ai7?{fq+a@}RGYGi7*k*X,n[%l{rT{-'=+-Z`W}PQ$sH
kLHOu]2;Oe~r'F*-1|xPma3]dS9'a+l;v8!wvGA{z4ZSg]tc8hVi?fE?Oi?}k7L0oCRN]_gEH_LRt@-vTtqB'#:fN'oX`*zC!qlz?l'RMN}6lIOjkd&$nC$_DSh&r>!Vc)W&eKN]PGyBEU&MQ_4Jsa!P?bD)CH%w9QUy/mRJ';)yL[GL
._cRpj%<zpx5Ouw9\>H01*$}}!`]{z/B{A8(yeu9ccQAJX$w228d_#*F;N'7Wk<D>Ca^_C<fL;inO./XUt5q;>lmlN[?fU=qfMD2(j[yDG'E8qq1p(zk/D1N(Sd7L+,CQ/%U`b+}DWT;VuzARIA/WZU]lW<u@2[7Bni%?t!h$wX:4$+f
f}AO.xc%jyGt/FOPO{E0jQBw86ifx@h5(AZQ@[1So0JSyz*g;u1{ILWmY019g{|`l@!,PT,hF9^}L-J3Ro3*b*5G&/@iz3BCJ;Nst4qY+PPUJV1]X3WMcq$>r#HART=j0fyJ(IVjy'JiQv<CU{7X#gCajbXFF}'st\;]kVI[-WIFo)u!
Y(<*3W2!$3}W3``}3^{((PjHAG-[DL4".p)Z4E,>Ux`\7B}J4(.8QC1\2ZfY]12^p%K7hWE[baW2%zDL2ZwR~"Gp&mZ%XWj?n@*uz2nAfG#s7csuD4LO@zYiY(`2E,?P{6&D5s`!59Am<\u@u5wP#~Hz;iZIqzp)x*#&{/4n$"!bNhjb
%|/c5T\]Bu-Sse9kLS5Y\O\!YB&|w5^z/cO:I'ZU^ASKD'(BRT{ufgtxwPJ0i8p$ZC$7=!hI>S=:!.NuuQ]u$7>75`vY5M>%ktG65u(__Z|l2H(0v=g=DNA`"<l?Gd^H_|h<{@ukEu:#/n8n.]zWGz%2.2fvoeivZn3%Se\)PyzxU)8A
WzYE[e/.#ND+\xP)7CUzJN7NMSrt*RB!%HKBLeUPS:>p}.J5N1ES01nkwn.{VN0!B4pjd<2Z.#]E"|7],G!~}BKTa^O,UKIBZ##>IZy86>qD`chJfHj%"Z%N0"8B'J&\Vu;UAb/5N(o|.)AT<9bocDZU9j^5Y;:r%F"*@sx.cIT`-HR8
dEZ{{"w'?g/l<!X0[MxZ#@2=UMQD8zY&6_l+<n3M0")b~b()p>6;^+=2T<6A(!{'+of~(WsKM7muKYZ4mWTgzUT@1OCEl_VX[n[@OV,*^%HD-lJ~T?>aF(`y^hD-#Tzwd2x>[,XW>)A~RGwg5UvPd~n%i.I%Ou?JM!OrK5"+?x(F]zvA
x2=@kicH,;wD#w3KGRJ:H/a]w[G?Av,l}yv9_rhfPx2"\[lTlO[a>t1&v?Rrz$:*=0-p57L-H>{V+Q{}:RhU?TfZq4<5.DZ]!;G),Auy*;rb-BVL}{<~*~+O/OqebB&<$4QGEfg_-*n-_[rIH=dzcw-NKh[{5`_IK<|0U{}iEQQ.t2lp
Y8QbR\<CxeWw&Ox%"*x4-&%IhWd'SOjmTJ9")(!hR+xCLr!v;'W*X?MCVYwk<XA6ofh*h\unAH7Vj7g?P;#:vTRQLu*j"o8E`u8;^SE1nX/a[f;[gL`~{U}5}/;x]Tr_mR!/ywD)D}*8Y2hCvPR#ax<U*a?~fWUcHtz1rNcTAeS;t3Q%
c;Ip+%eE_P".pByhjAUyYOi'//KmWZC'!%;<ve[%^S<&'_'C4.|Ux%<,k)Ud'bpi>a=5"bq+;KXWH{pIEOm%z-r&GqiU|6I}9RUxi\Dl,m36to#3+o'bY:=GA<n@W4yF/E88--z~?}O[KNZ&^Hd{m11E5MxC2E}Bm>RNq'mKnX{v6ga\
CSO@Nd;1G5J\0XXMkf0ua$Od2&@sar})(w%Zoehje"==`jTy55Kd0@%c7I'-]{KI~OtIP@xc53E!*\ccMvm36V.%e~F~7iKub-`dkwj0@zg>}L6R_|%7oe\:ON4'~jd@kpGlfg^}lmj{<V\8/j(?@@r4-kZK.;0#_pDgOe'miFEghzFb
]M'8k4)pfE[.t~rQ(}x3\]>oSS^.t}y1pTOs0$G[jUL#TuQ|i}8b2r(Rx~YGqPr/zRG1%%I;;]!j]H%uYBaF*hm@\8v<hcITl+x)`K&(.,w}$GBX'\N+`CIrT~i.Z'x*L}o*kW`B;lQ=a&p)AO7=V+hmIGw.3Y]GqO`aQ4*nMC3:DtS)
=T}}ZQ}YN+vpV4\VpN-kZd1lQ4GsL%JuXNpBpr~tecH/Hc^I#KFTK-vioj(7$*EF'!8m$5au*/0x/nPLs#Ta{*@JkS^XCaHj}l,%{=webDFN02so~OTaDGm|d1zcQq8ac1dqN{>,iE'K)C.gSZ/hGkF-iG@hT9+0%*%Wg({`IN?_l?OH
&@l+vzO8E4%2pEobX"N}U`q%ML3~KfO5dX9?#vo'-#/l[~?UYU1bTwqTU(tKU?<Y<&bY(Mso_!ip|T^mkna<>_eSb!3q[q~2ttyFox(fAny1K$h@GJ+ydJqLMfjdR#z"E+*_~3EE26H+T/o+"_loKXVVWO\JR?o=,\yB9)954/Kx<m8W
Cz&3j3"&1U9(MtKC>[l#y:CxSxPa9njq}9}B^rn@e:J+iXE}<>2s&#J+\Hq't=lt[(h1;?E3<hG2%AX/hMd=TQ<Axd1;_c#R5azk-Yjvosp%u$[|E-pL|K9t2.Ntv\gTeC=Rha',-NfF0J2d<aC_ss[bpqW#`p3p7wOAG{ZDEor-3/;A
E-`{)9|Tp$+r%lc`/kHpsk}ncb.U\dO=hf/:FwF@onF_F#BMJ=/&4zM^.h2tn>4*o+W>v[z@u;{S(;@l6M]}NOf"[N${DEvdlj^~4G[AXy/-M'cU'?>@n,785O;\0?d#)Z#]jYOfd+-<4q{3ItXvjdPU@K*fB@*^C.k_Y%=H_vT1YTf2
3;(Jgm.E_pk1U;o(G;]V1JM^%8/4Y>3.'g/qAvU,tjf0rmf2RcBl2`acBr@E6c#uZ;~~tPz;9$YZj!Q@+2y~5Jhq,S4pE-b&(A3A{lCHkiDju8sk~=8x=;zUlLg8W1rbw~+dM}sD}_")h4e'/iR;LRDk=a15%lpR}*6<p:S@1i~E=+5U
C!o<S\U*{1|.lryYh5i^,g%K'@?vdLY4oQ|cXqVYdRH7SB#:1g/k?{Sm;KCo|];|n9DHyXhpZHMvLPol)$nfM|:hLTh)@JYD349H%$"8k&k\Sp-gm><MyyH{MrQ\Z,j;}G[OTz,;`]~NFI|/vP(ZjRO1lf)9eo9H1Sk^DX}cf2|;+iA0
Umuw$6?pC)65].bBkaewdV]AzL5@>c*[BCc9[~GC|ZtGQ!:_Sf,0fPRoQ)_#Z0YO1hsGOkj.ROGlQ{)moBe}0cKNrewlB<*XCm8+L)z0huum]:PRPtUCR:vy3`V,i}Oie<_WB]|NVoAa+'BIdIdnQ~k<*)f'p3<}ri,PJ%qk\-'NvTqX
(kze|J&}pn1hZl$Z?d5IF:^t&95A+u<@vS(CZn=o"L}l4a3V(AqIP^)^kY1T{a7y8#^4<wq7$.;6MMq,#L|'}_2L|j/O~kzNX/K{V7%1-5C[gN4hWdaWYc'7P5&tNH4~lDu5|<V1[0>n(|YoHWQs5O|dZc-[QFBlmu9y|&d`&"UBHYgh
(Li<2i2Kq"D@/Vt#'$c$%]Bk.+YV08%V/+ySJziyECvT'dH%G~_e1JSo-Z,aX`oMppLi"jfY=$2*&|=<BV6B"JdGEE<M%hhc-H@9k@wrsEXQ9JZ!m;dg+>gfC|!-T;kQ#.c_N5881sHL9d$>VI3<pImAylhB6?yzaTg"iP2CR`-jI$G1
q)I=-{?0XH[/8qKl5rHM#4o]\:2IxlnS\y7*iiZmWG2n>K%Knd"#_.1<|j#NzLlXU"[Cihd|Joko1F!"_OBjJemhDv!IN:bC&S)t`ch6&A2IE!Q%,0)*@(@|jVij44AhvU6U'P3/6S&:<=Kuw&As|2[p/=Taz|N%)R8#[+b!5VMmy>x$
+FL3I"b'(v!C81e\(&Mkm6DM%xg`E}\a:1%]bKe*\{uU`hX\3`%>Dw;mnib:0#L#xXgf%!P|lo,+PkDkg%hhdK/)0m<G/r}Wv'DL/TR?2=5N]+?*<UIpD@n^K:sQ\;CO26uLRc-)b#;8exs!17,---B}1,}8!M{Jot%;G'{k%p!hSz=%
8/hKLUEl?6QzWG%U1Q(RTe'ZaPs8e3WrT1i)@]yq0r~({3[OM~%Rv*ArLVC%!w\Nc"nX9F%jd/5ITt>tf+H,`3-)2A8J0~$)6fc2M*sh{'[\1ku%hzV&TnF%'Zo)MYYbQrm]Y}Z+W"4wdxUqtXC/l}0g^MGD#cqs-X&6#3v0}@`n#hUp
;%AMNQX*@KM-'\~@n-Fu]cc)08#0;\w,$yw&BN0*;i"E$Y=UeV4dZIv0~6dbz@9eU,4Tj+,_xCMxP#+{O1*]53J!eC@e%wma;1_?C|a&Tnw=iF}Vf>\P*H{3rr`Q1BS".=uYaTlg;zi`4"brU#V>{wo}%PT!|hVND}hFD#^h=C3&u7$;
-23:r.k;}{>?>whegorpC"hAdJ^?^5!Og5>'d7\dNZ#.dFojPHmZ!*1>x*SDUIRMUeUF5ys1TH}eP6~rHiUHP\z2jU}"vSJ#/*5_E&OPBGWHpAK|3S1;w1ymJUoVmY<{H+kclQOjEC08`^5Ia3gg{#=5Gi+"ghuxE@%+:pqOs3CZ~s['
1=,\fSwQi0~By\{S&fdcYqUq0EXp_rSYlF}J#!3wsB]&&.Rb+jzpF`Cz~1O9j4!YVSIoO7$A8"~7yNU&DyQ*r?vFvU;&KdotLHurz'w*F-9mD03?/.>z!&uzcp0z`"8oDCs?7c-87tP1%C[]yjGt:SVRd'w(::X35'_<TADdPZ85<HC]
;?4y<MY=ITd8-lYqY+P2'ALgJ8]:?5%Oy44QGlk<},`*n"}c+9`G_&ZlI$]Apa{LY'Xv~F3?xi6MY7t~dqGY2K[qxigGbYVyv\1c9+GHZBH,>Xv4k%/S|zQM$bkh0v~3e=)>0+#M7%gGEJ#6*c5F|p+Szag^yaM0&'-cJE+Y]bC?FrNE
Aa:G=I9\!,U<TQ'{e(GDs3_y2At-=I%"eu(,^U,%|\MX?f;*K]KHtMtcm'O[`xZ+n?@>^"?Xm'bA~*|$wE^}~UB^x:o^QEW`Q|&p>7*sQCuBIN@j@451Sw5ZOp@Ej_sXdU@3zM<>1}?H'W(o,d%5tfOaw9A(6VL^DEr8"#m7=LLAh&d"
L2:(p^v_CZuW7e~g5<6N3EffE3aPT#p!y7$mzie^iv==S[yb~Kmt/_[N/+OJM753!@XEIrrP_UB#wPT-R%@djP\&5Il'3xc#a2m8Az$l9~0d/^_oGqo~VcoQs~K?3sB.F{Oh6k7O._B36*j)oV=epqq=G-e~P>U'7yG@U%at,Z7sNuz?
IWq)V+\\E6VRrUny=m=I@`pCkJ\E'z?98Ym=cop"o4RN4B$vM>9/01F,U/!NqBha5`DwYPPtn\Ao^!u&cN.M`t-0={:w^G;F"Y;e~!Y8R<3+w[yq/|Hct->|\oS9}<4g`@:5j:uH!jn#xrq`p=@z"R%,@Ms)U??V'h(L&I{1<3j48GOG
55jeDVS5wJpdd]w2#c}j{;=E/.#+k@Fr`MB+3!8I5P5O=9qt$[DRVH"n<3s]lECow54~Jb,F)h1+k%f}ViNO/yH?;9gT3mfi)rxIX3.{5B#Q?(7Q@BF,}=Tp3<^*M0=Z7)l;^UaH,VmWs2f=cmd.e1x]%.orMM3ilMhC2<p]%s0"yOT,
9\U\0LrWZ>?"t=-8pl@0/_e$%-Wl">Go]0L72`)=bp.Vf?kln"Y]a&~0&5*CLydB:Kb<uSh(.,a&GFd~l3=yUb,Kw1&S,`~US@Y5eV~~=M)EPi}*n&gv@HEZsSU)5|e.^VU4M:@v(&'LjQ~:5S2Au!!4g*mE,&Jb\9!ZV3zzq{ADE_p^
pC@]mhYagp6zubXCV2>-wiujzI#ggRX)+_J;R!Dqz6:X$.ZnJA&UBYY;TM9uu2E@:r{ih}K"d)e6[kgg0:S],cl\tC+p["Ot2N&,t9%QgP03YjcVTqSp;a(G5Z{#m4riAcnNM;$iynD[,?-7.,yo;hjIWN^{8/'X*ga8Sc6?xD"iEE05
V]8>\lxs/zlxU*MRMvRzOO$#O'4c-RV3P#J!#jx9a.SRfW(T-D*r/9p-3F"h1ajV4bjl=]7C<4C=5n;`}ST^VT}Hu2SYC@p-_:s7hDCAN@%zBM[K`-=#XKw^*nu5.(EGY|<$4&CbC?h[k4+b+IW@k3O-^DCfu?nM0x@hS-YEezmB^Vkl
[yV(jBG")]Q5C>m!Q'Tbj#yLt{w;%84JT[Kfp4I%:#?=}?n6:U#IW'~FU,GxdLnD*d;?89'14W'@>Rf_x$`xaZ\qE\d8hrCEmZSMtr&~`QfA.Jt%<=Q@.7o#.'.YCzL0$;N\r'62;'9^Bp%d;Tyvz-KIM!vyDEZ"RS=K+QM":{Bm&_Y"
f`?3x*ecIl{fre9:huXm(?njkLS]2(v2c]#H|}|>(!,i`o8VZ*:s:&Z"(vfkB@~l*UEi_z"FK+m8*Lp_(^wV~(V)Lttzl#Y+Ye7"@nvyey?Xi-y0GM6i/\Hpm&05-QIXzm;;})J]L/wE{aiIy-"M/Ww/UNOn}sn;`iE$o*"!u"}k-(hd
3VAt#XEiT6w#o+<u[/QR@mv`p@7pFuoG<'/%cxf]RS*^zzu%gN+30$;`S2F7;?%^D4c,Z5y1?918*p2m?RCv24g#9lbwh+ek7q4hJ"K48+S:,<GG?{q'!H?2zm4'~&t$,}v6C&0wiL&0d$ScLlwuh9lYU(>XGwG;IM-L-%YzH_9lg-`3
-Pi<"#=EH$ivY[MK_x_mV9BWmYT#|66NbX*&JvH}7,e2,w5K@I2zx"XK1]J8'^~S~C']eE7L@>`($b0=RtmBhf7$!<XB+Y%&yKd:,XSzj^g<.I\E*ldzz?qIX6:|f*D-C~-Pf<^k#U^U[q7-fkGbtmG)"\7!0.ItQx|lYrwhrJsl^8fZ
<7'kIlA-Omd~T.2.(*~6-XVlkI;p^;{|Uad$zkJ%~U;[:v/4Lb:`(7^;S)wu(r(2Ka_=tG~(IRRGwoy9:>^xR(r:I?~^G!_ggYQ|KA(c~f>#w'.[+q9h2P-q@bc4<ar@CuX>?l9_y1zQE;k2ybe"yMG.Z7d(P/+pM5gi^J#zrN|5VLBM
4KbuY[ky4%KAxTVRg8Nwt=~&}ZBj=,l\HJe7a(jewkSll`7K;uw'1oZN(byS'Aei/ceb|FA;Q`W9?cs9G-7lG~@j>PsC3^EZwS>\u]uDZ1eGI8x699qf@ig-Qd6D_@B/c;@CG:36(1r4xCIq'DJES"yD{em9B/V,:_"W&py%0`jD,iV9
J\E84ZWBO6GG(q\;$]W%8\;Rg<k29v0uK0WysW$N:aSl=Y,,Gw=]AcOW[=X0V:oQM(HR&8;?=pO.x|LVY+d:nSSMbB`Zf>vBU`;J'?.'A?nyAW54~22]w,{.n@doI*3OK^HU92h=hKn*C.k%U4iOxhvIQ-|_<8BA$jr`zy\&3`Qcr"el
EBdkWIO8^a(q3T[1)7?W%*~26^4^s5F<_o8@bjUeO34lX5nZ!1jbZ%\`Z30e^|f\g5H//`*X`ZQe&fmOeh|z5QiFv?roW^oU`vcH$q_$^1lm)098E0po9Wt_rf$=e>xM:^_YRm$00g7k&JzsJ6V!$|3<1,;pF^1<tJ&\!0ckAA/yuh~;
Q,|*uH]2-1/+^BEE4'26rq)O(3K3Ot_ii=(w<Dm{9Wz^)zrP4VFb6K8=G!WLr(-|:2FrUz(6*:lg-g90SCJu1698nni5{w:"^1aGBhuy0+"WITBSM?Bj.D2Af2;}_We)0@w"xP0ls*]#z]$mzIvH\q[xR/=N_=p:(n}*AgB56PdhT,:g
YyhfCev"_iHU&6;29N{Cx"f!/ST56Y&%r%"=bnWY1!:Ep7K;QJThgaK{OXh)-pC(zA|[yrAhvx.[32o$4;^GWQCK7EuYD}P"/O*^DP2y::070]B+(^"(&Qq*2>b_(|vM6So_td.6X/_OadD3NSu27>G5!+?|3#G,Dqt.`Unbyuw|D7<2
\qyWW,$l~bWIb95qs9'"BrYD=ar)o5klID-!617?^q?iDx;<vaO>*xSJ!C{7#TC+CnW1)8Fe%-{cc$EX+#Gx&0ZHTKo#K5$#"'{J^I/f-.9.Soz~1lB\Addjh?#c|[S_5dunofie.c/noSx~DUD=_qc5$Y]y++hV!5M2{mx"?=KV]&]g
[_)*3?(VzUb{n;/,b>*H5GX:^!h_}lq'TroLTGsyP1mO]H.!d~o'\{#RUN?E$u[rc7cpPS%e]vf05dGM;B|8cu&UKu2l0mBkgYKX(h5Wi"3U=&KMy~gXDNqd`G%1FZt~^"aFDd4r=%-]={zEI2Wv;>q4=r2D)wcmwOul]gB-q`b-Ow@,
YG(m%Xn\P/>yC&7*T[g{PbBvi2=yBHyCV0?wFCAn4:0^^:Z21x4~9MWKu%3fiHN~cXY?LY8Qc'T6A4`&}~SC|saWCSM,Lr))98PvXHx4XeVNKjAs(w.o[6^DaS-d{\Br,*X'uBAGb<5yKe~tt9Knv9oIEP"<G~5ji<NW&RNvDF^gshHA
,g<66PIpYdI1=Qu>*tRl$#mOd]o/Jl$-QQ=uzwMrPT+lQa^<k@3L~IiOP%do7sPW(=e?IS:(40LG0yXELncm.i\_u0u^"OEk3'EHE"wI:X=JfE4.RpVXW6d'_F?iAn/4&|G'8)[4if!+4c74t$bd(J7\6I&6|)M0I,mVng>mas`=<}$m
[["Rj.cVU\5u2ii=QrJZ%,dKd@_g1M[CMQK)[GDo'-'Vn<Pd#I:t}nBd7{h:mf`$V6dbJ^b]-s@;N(cj&+fY1@<ov9{GJ$+>f2g#-:[{{l_f~[rpd2KI:88R<im<gQ];;LU"Fs4JoJ-;q\d`I4A#LHeanW/$]SWfK%VG4T^>Z]rDR5\>
.0pXx44K3S#!Q0UX1AYAlgm$*^^Bcs8>QtNt+</#|afhk:"jthh/w5Wj>k>Z7:YqTp;g&eml'(EmEP:+3N\=RD28=}ym$^awMCMy&g,B_2VAwol\ht\$?E7;At1Hf;(].*B6iIN-r-nUkP;%7UNRC3q,f^@;'u:o&U+-XhIO{:?(kp;)
72*-OL;y,FW^YI6E_D[TF9&y0uE>O\5AY/"E5MIRh'g+}sZXY.mH/~S\_>W/ToBB=34(t5SK@RMca@;6Q5'JF1H"?V]z]LO/rm+t#e|J;`)/u3]i6\zh{#i}/2N8I$G_1L@/.^AOJ%_ywW6YOM|?"M[:yAaAEs$fD^m6W:8iDY;x_:5i
rG!`Ddunsq<v"plp<g9YxA]!P7FjWod+]rK6"31>Y^^&_5KI6\sd}%*q7GlGk7.n!;)tn."Fdyc@&^ms\wF5v$<"X{6[MD4,E\(R5w:0o=~.,@1VIS~T5Yk+X/ofOt<t&grl,]7m"~,CXlDr65;/b.%u`[HzkWzDqFXi4r[aLh>V:Pd^
|'l%g'f1[YLg,1/>{k/e-2^U`%=Hn>ZU>9Np?+;0i0I<jO3A6R`L&[p7}m^}1Q8%eYtkmIC'BA|(;(@DzZdUCM#9s;dsT1.D_yzaCCv/tk9~!r=B'~ouH$IB!,s_efiPM7'LMb}EU*]'QGSRKKeG2UyV7)tjHlOog4tT>d2AP44p1IQ@
SwSAy>i2g9-U6KTkmYcf6S`!xdG]86dJ9(@Il}Ga_j=5%0.?ZZKgSa$W?F2ls\vdwRs[dp"k38uy([<GQm^fm:'//*h:E,\eev(.hOWOM&_nfW4z:+llh)uP&42<y5![4V5@W!x?Ed<"b<<I2rsX\M[mO;Wn5{)Rwjn(@S(3waAk!BjT
^3aJBvU*B'u74Nk@ssfe~$^=k\'Hlq}_&Uui#lmkyz~gIx35nqi?S9jY7C}0Tlfh0lF&(N52ybZv&$LOiG.Es\TM6Y?>aLFBIgz1Cqmp7k"$jg$7:$b]1t)uiP4~.+o:`EO^8&2i},O/c"71g|BSuj3b2'P2,dbD&g$9IGveHT(=3(?%
TwK?SX-s_i4|iX+=@vX>~o;QPmoZ/XuBw{7]Fvu6#trF$=6u>R,,){^;6mp,;u:uke$uV`jcig.y]"S)XWty@gt@)Y8*2NTkhs%!uGn181N8G:rrsQdQxeF*cG"@R6]k9)O8F`ZWN>#W[^5sIiTfh5Zp;HwPT97@AJ5{VwiA[(g]Gy}/
"L*bh%M"H.[|%T(%)_slA0,u52]5rI?_QX\!q2=+?!Y7rCJ74@d3Bk;vK*YV2lz'f:1~BK(|~O{s+-mXFHfYj4PU?#@#x2:G#=KreV^!!Q@KLCMFuh2(rBoeOK,c8zm[]=q+jM-U~,LsDQxc@Ki_uCB>[l/j|^vMVpm$<:/udV>g0w]H
r3[6]30>@lkBT_i=W*F/b%hK-\3ZNUKo_O6=0uk.+QMPq%n95/h!umTP7W0inKDu,CK+R_LOu"kHE;G*#RnN"JsBntCTNWmOY*u"c6O6=h>C/eZ5)X#yP!akom1&c=Jm'AW4*O*ic84kR>"G`73GZGbnEG_#\*<LSC=:J6N,?S]iD]3K
'DqNpjXKL4pOsQADf-PMZhbQw*q>G2pMHn,=e=[;IP{a2=04XARlWBd%eP)NT-UQ9`+khd}W8v36.N\`y$o/`*}o6%N!MB^aRIc\X{J.&IuCqDn_=xpe8KiBwZ9.Dfo[8\aDWuKcWn/K(fX\@Q'q>Kt]O6c`m8h~AfB\5>*PrHGFvjAJ
qfxc]>IE~xNOvh\cZO<\<k=n_Z<ND*M8z6SP+%6c2'&YIA`k~w"aynL@V/xJ!6~0FM0}ZP%pIP@)<=].W0p`FNp-b|>l)V'FCg\z1E/*_JSU8h+Y#\7g)tYT3+H/w^7!,Sx!AIR3Qa3o1oWxBw||,RyrKc}*6;`>N0x4.=;~P:b#Y#X)
bpmz6(WTni@rOea3Z(u.EX.:zJ[*BZp$=d,?,r4806A1AN#K<~j!-|h3D}^p1P=j,@-c)]):G1;KZ#:`S$|AMI+.PsQ1o\00-7Cp|aTeTiuKipn`_d1t^q1Q|5g._v#thE$])HmaUNWt"}%0mmc1fbx@:e]O1<uTF+3)'pXItWvih^XE
|}WQ=WXO_HtHA)x&kB\|#=1K\Qv<QB7AD.'+}Do)p@Sp;<w&$l;I06Kae\NE*$!G$/8m9zytte:fe2sqal:}bBHreC?x`UN;#:n"WhGLOQ+:|gZQXV*~1s5RQ{1g'UKqT!5#iW'?o!=p2$k?0<I{yHESaLHpE8e'SeKjj)AS*g9zJpMJ
`U,AAR"OY"loVs/CRFC+4_;'pxjvHZS<S7rv?ES_b+3=gb=|#UZqTvtdwmBlw=o@nK@j>/LsG\h9pX{O%LiL6fw1y/h&&DWkAb<E[}|Ii$*p@KBY(RGN%,y6u!25|;CUDz0(5<-970h@9Wxz|B|U?=&9tq;~i4dDixO$PO@ulF5=A>#^
=_;]GP?^earz)P/{r,W"|Q!c,n"b'u~jq`KWIkenF)R<1%X.d\dx'4Y*#?'p;f}#y>h{{u)[<JL/nvva?OT('RAIL?<`2*:n={T]nL8>>pY5Q?IM*g+>zrZ"-oJl(};21lu)O%|fp.,=_IIk-oCSfcpr)[z]b/f!c?F!dAYJ!hC]](+N
5C?Xnqqt7he}~11]#07"ze~kU~j)99BIjYhjb1SthD1$W&tK?DQ%Kw:5CG|M*`+10XLQW<}Ta6cq:;Q[p?:54xcl$F+h05&&!Z!#tR*ktp,6Qk<osAil"9{;d"8a"EJkaEB`Zu@AFz!]?/7koKl^O)NAO\BoR+`bSt["iFnYaaV6|S\e
O+fZ/C4XrYyYU0AN+dMOVafzjE_u_/s8Qg|en/Dv?;v4X\\:qjqu96A%~z0*}q5</aB.0=y,[n4yBD[1{@Ia)81]K^ie]4]j]x+;,K4:L&2}!"aM+K?UfD-IXo7zs@6%y1@&MQ&d.d@8XgW`kzwl-}A6iqOQO-=bRakzupfbmLCo&dq.
>$@XL6wo*Yptm6h(Bz7/KZu`/J:ee_]i]s};bj[.H1e*vrfBCQlX2=1atO"[:bB`c+?3`FN-L4<<?LV~Bh@z8a(:mFz'JvA~H]9-ne)KQi!P.m:\}~EwV:Z-r3Gi'!5o^*\T}3SWe+%Bpj}E_OR@S/K+"m%7*q(Y|;?QGb9[-yv4Q=y=
g{Xpym'f->g#AK\wOqjLy4iD!,-'tJuE#,VhCyAP$bT_Tn~WSaj"8:kr^7HxZ`M+FE+:`)2.E4PNcF]\U(n\lRzI|u'-c9xs.###)|70J~rr4iT!lX^l\Spx=^YvC)Lv]$^;j(*COwnc7A4Qs*sTCIq=G>'.f=W>:9IQ,]6-tMDcXc|<
Y*a9(LGkRzGkQ$BqU]fCF)^ZAy^Y@))}\T]3o2IfQfl]"6T^.jgPx~j#S>/c|rgXmH7);HM&kPG<ZMR|-XryT*AO,?C|TsyIftCdQz>7Z3u5mqJW|?ot]w.ORXZi4V%&Z[m;nqu.u)N~:H[qT_>uf*[~97BIuIj#e5UZ5eMX:*I7CRV@
)gQ/U%X?p:sbg/@gt]:grEh9BmX6e>38d#f{s^T,7+"m06%>dK+"8lAVWsy/,qwz=ZRe4$f0sy5T1@eEZw|J'fsBmo&J`*uD\3DHC+]:,]/fhfy@6`J|\w'_X!def',.e<7m$dRdB<nuN:n[SsMOPwdKU26K<]2>vGDMWyUR>y4@L5\$
j?DZICr#AL%E&6]:l+&*CRn}?^[@k>%J!)Og$%hw+'4Y`E2*/{J{?e,U7L'qA:C8Z7%H9ux.576x+\4|iU[oK|2Yb3qpA,|f6E"ul)G=")1%f6afx&KDR7g|ueYcZBu39+CBacTu={HvjQ@6W!(4N1>A?d=J!mcR2S.lU7VIq%#pLt%P
C7DYig3;?Fft9Qz>D6NCB.w2w01b^`5_rT5h0m'BQ[j^*vUD,fBj6fVOeo+Zpj=FDeA%R?J4NRv_!^?tx9KqvM&?2:xqpBQsp]qV4ha*+\@SLQ{-H\+WOPBim$><OHuyC^34wu94$n}2O9@|fxZC|Hqcne#&_+Z/IKT?4K|08>P7"e$?
{7fX"3nZlcu$4(j$OpO'qQ@sAhkVQ>3BXi[\"qaoxn7[UK3a68S^h~9bSA{Bt]$="[TLm!s+2v}R,V^+08.XFJ>PUrQ4.EQwL,5ECLJds(PZedH8VBl"x0]a\?sgq8N"F8IV3<~oR$sx7z8h(*B^:BK#cl!>Bd(]5~1RGB+!ch~(k&|\
IN(=YDpNdDG26:~p/{>a~i7b'Oeq~:ZczyVbGDz|c\022NQIHk?kD![;a\!cz^wmFNleg>IY>os:lvc>YE%}7Ud8Qe*A0r>vZPSG5;<'29Bo@i]H~+%Bv'd@Bj9izpOD~x#=O)-\!n`'|TmszIz{~MqnsgzkaY8:)ZOSkaQ1RIl*>VYU
9'#0':?6A$n+@}5FL)U<z+7$&](piRI.b9QLVJO]4sv9C.!uZ+zR{@3Mc_wdmDvLupar9S2c9C@T5:h$!@%:AwJ<aEM]<,%t9/dIt]BOT~kfZof~9h<9:A9oqw}4*rVs!_ZWp#y-&#\KL3x`{QBROT>Wl]cSV\+!(=j'~NHCpF,#k<oc
Qo;r$fmc:Fgb[M%94bJL|L\a:t?}60A)h9"@gxk>}C"8j5tB:j3&1K_6_UH/T-xMahz,t4-L%Nk6\m(d2`/4!:1ZSdrAg82eF:!5HHBDGumP9\Y2,5J3OCesp9K-Kk_s@+H3;k[Rz:i|CGXV=lF[9$Q!";IEv0p1Hyt5}+e%%i3N$P4R
(cy^qLMroaHy(gS[{"w/^2\{8R-%bpu{\+1/PTO~~KBi9"XwL/B;>z}dKkDe3xGA>-a<K?-"(;3s'9XT/b'okTra4jvx2[%)C"V+ME1&4V!sXJf,w"0=vr+?SGy/:NA^!(4O?={P-LQi"GB~Om|q<7w~{I["_1[ly}VAaT%&kNO~Z2<M
ugqmI?z3l1h3jQBJK_0%-NaSY}W?N>uXkkCd2G3/wbo$Do$}Y<&|~N{wiTrg;oDac\I[LRnRh9t>nIA:J$yXo;|Ta/LIFGZJ1S&NM\aqBhL'R#gsE)wUzG-yy[g97CDe~F=D9Al-io`..rq+6n7)N!N\davyN@TIiEhO]17o9T9L1^n!
)iq`RwJ5LkPt9f&Y_PGi*EP_24}a?_BA;?#XXQ#z,{KHt(~OFhha99DY$82vP-ZY5Db.}X9u!OsoxmXf!Us1MY@<f@W(FJUjSg;[xI#/o9[=2jrQNSQ(]*CuX2HC3p-{^=jD14co6~_?d4F<Uv..<_"Dw*P{mtb7:[TQa%p>7\~5@x.:
%!c'c+V:L|ka.(f#iS?Z|Y`\j|!;Euw%_9w;~JPIgIQ<uOq;[!*A0y{}Wjqk.A&M:>-5Eq(*4p:.4jMK6=ZI'"_CGavmk*uFT%C%=wj{iT8t[#n8P,nq2AbFE1v+2Gly0/,Gy3!g@#"I%!eT;RmZ*~F<+1^EZ5Rk$ls|``COv2W\B.{7
K\@WG#Zdy>CW$ner4[V,NEQb,!eTiDgv>PX(ugW/5Sg1m:g^GUKv"elz2MA9CJME9\O7tHd,RaOxsb~(K4%3QLg_}iA?"HY75@!:l((uA)0@*CF8bla/j'JGrZTS<r9\OC9jxwmxirbq=Euo:zvsTlj^5YWw{e#/~YfR!B\oHF=*!E5U
{)<&:bP=0;#Z8n%dpN0o$!,>3;rE{c-9F8SV5gs]*K1>fVYe]~ii[)ME<<T"G-+{4_>jNF]/N70NBBwF.gc?|;"'}fj_u;1\+WGvMgawuMSbwR;*4;y9^^jf/8s;[jG5e1sn.im[X#f$M4W,<'GEGj%)E.;6eBUg+y@2xm1Cm!%0<HuC
S'gm:2(&yH/S2FL(t]0=Z/siKY">S$~-Yn4W+~g:rAS2FwG'"Tu5gcoB+,f5b~L$9[@5n1G*#2S"A?{aI5~\W%vYU7Y1A22T5nDkql{I@~!I<.I6G<33Cp+@RX5=1A`BGIz"JON!zjJ<u`K,>]]sKZSVu'xdg=,&]KPmMjUV>vKT)Hn+
,,j*HK8[K~\\8N)8sq>csmUWyiIf&bHkvbXDY[^1MuoIz7%Yv!>NQE{24xv2Qz\=1PS4i2xBGHPali(!1uC9gdcD*7S,8yY8yv9^xT~>0~4D8F{Y?5KS;dcM:'qpXG*|(yJI{zE&1uhB8[JoUx2;51NwwlT#V|>>P]%HUz^K@8mGC<!;
"J\|I|k+"3C5`zHTDt-y@8g*,|MX>~x=Ij!xORU?:ulpQ,4F)jY$K:@N3;3.$q$&0r4zU1eBX-$r\jD%H}gG?]9g,6~,ZbO-no;C;o@p]{yFQl]AZ=IsIcs'SFpBst,$2cqd=m=54vk%5"1WGc"H8}X_+g)6tS_7vL<rfM/u3Cu#9D+i
tVO)k\&N5@7)vEL1_DwJwK0qDk.J4d$62,J>R;a=4Fd_B8W;AR>:BFTg`dlf@xuB8rMeOMWy(:hVz?S~0$k9A?ykR8CwIGhW")9T{v|GFr'vr=Ddy"%krczC4u)J,w7E4wRe_]cu1]Tn/W>PvNTDLFL>AGP%E\DPh]`ef3T:[RiZp45O
"$eh!0WNehhvzQ8nD(\Z)]>'e!f*g7iuWNZoz#bXH6h(x<k<8Z?-cw1Oj%&Ks4=Minpu.Yn)<0;s`v30lJ|M9fWFK-KVT'Ga}8#I`Dy]@:brnWXxRD!?wJJ?P~fEz87<(W)S>Do,~_Gv;tJ4TKCbzS|f*G(#aAF@4N2II!.ra@(5Y@#+
,y6YC}Zk6QoV=l<^`>~}ITUC6jtq1Bma/MjS:MY@1q|E/ac"bKg@auG%RHq,<u:0+-Nt83OM{Z-`x~1Rabw27GwYV[wO-@.+{U<ab=N2k)5ORDZ=Bpb+)D:X5",#]St%LWhrXPnnLz"V()rJxi5Z~Ic86X)#]n|)/HF5J5uP#jGYeei@
Bt7bp!Os7(U`~vss[mFHYbwi>%%cm-!k8=W(@q)gDI~R!xB~?w{2J^~&s:lM"D$pwbY;&@'RL|&viGrjy%(2iEX!9a<p\:ao)']q>gmLh'cF{Sudlqo<E<%S?);My])6X\|i8,]TW?z<7=(NWCczdsDw!6acK5HMxi$b#+~fWuL-lb`a
c9Z3KX|S8'pE@J]+lefMd<fMjhrHXb[k/zX`/)r>JEOTqq\(-N:3@sFu5tg%5A]&_]y8_2L&JUf$n`rVnN<7-!"*-)47>B>=2Nz~7Erl/v"V(:Wg,5l6euA,.v:JQo~,RPG<mryXMDU6>$UFW!Z&$$AqhmbP>0>]7>`3j`;D,Vj[@s)2
dC2`Y|x2p+UZ4y$C|Exbh<Y8gd^_4GMeGJm7iRlvThK.T(T^Wi%^5+i/|wg&u0B:0KK?XpcL#b7tPNPS`21ibB]_#XTJL5d:rixiNGw|8Ec,pc/fgQ"(br<w;;PPV):}<H1_3).E(|KS$0<It;I9'&~KWi{]rJFKQ;)E-(E<lHe:*VG-
2O_Xf&a^qU=f\nAnE'nTe1^v2ZYfPFMuhVx:44M6Uy/MAN6XEr8/3>l"pvH_e)1n\5_T%CGMuZx4}[,)jyfI{kj59HA.d_?pX]]PEpUUv=2V^ohM'r&zFd\;rekq_e96]WwI`qR{tzS`6+$r0rRGBQASM3|a~&(IQ2[_F>]*dt^;r0P\
B'FI+}jj!>Oc&!vI%,Mv"KGxmhB$#o_"XEr$DH)-7Y9!v=xa@`oJcY"o[1C$,B0@FU[AY}tV>{$}J]l-yPo~Om<c>_Ylf/+*EaThI|Arn~3b*(<|]</&x@>$>#t1=A+3F4JW1c8S{1Jh0;}>\Zv/<_FS7/#C#6F&tV8_N`<@iWO[C^QT
({}<`hLz3e'4w*:<Wp#5:4n`bf>A]9xiV;#j7}ZA/#<h!5O7@qGb*yKci`LAtvd]Vhn.z~b)_[bEBvzmMZRjgdvaiHvT>eCiwg6ltfN=^3#&Q?9c'q:_+g4b1(G_v|w~7$Jn6{*514-z8`'#r$3]t{`M39l_shB*yL3sIv\}xEHlmO=j
hrcg3P9'z%-{Pf2*s'9IUk5K0ar$Ay})hCGT|OqORb0Tu1Cc3jd0<T#>-I6PxQ.tZEARsBSsDU.4uP0U\Td|,~dCBz$u8;,)g61_RFA~wR\HMeuq}3.PIC^#npgv#FF`Xy'!?!H|';^l*#w;bI*R-O1FSh9tGV>*}Es6Cbo7rq$xWisk
m=P]Y8U[7dV&F4#puG6S{g7%9Bosh_%]*Zn2A7KS{?12`=C`JrynG^Zg;^PD1KtBV\*RmMq+Y]1u6{UuEF$,us[(+l*)*oJ^[<}Smd-\,slPOUTMBvgZy\RxenWGj2j[&H*B@%V+SW+ACYt7WPYrw<6hv3#1#V%\&0(jEXrfQ[~5@q@U
mFwX/$(HL=|kuHeQeO7RN4{x~/\D9-PopO0W>d0T~c"o0n=8T00c+p>fWE,p+bY|JZ})@zFm~Z4y9F9-96%&<ENo8oa2x^@o(LYLM}S1ZtbLv5D|3{M]y2*3.CfC6/j~~8k.cn|Jqz(/zPTqJzYy5mh<[9Kvl9wsh6*,Bp5fu=(-3{MT
n:9c/**)u_jr"r7Od}~*3VmhXgNNL}"8;8imE#=4j#V/|BpmrN?#UFn!P,ZCr'i"0XC`KXn|z1y'6hGZ!bRf6.)Q=S+Pe~kuZ(ioYDH]{;*2iiZ3XDY^ND[5+PkG}Iq[HHa#UvHF_W$f^1K-Q=Dxjt--(G8{g1Wz!2Sk|Wbq&crWyo]-
KF^t*nw74Tg#zd)Z3VP2CC.HcPa+ic,mD-)oh+h<Sd8D\wo-Ka%Y;t%VC08\KEgu)A/k+iBJs}fS>A<OqThYiSg/<mk}D{CJg:5;LG9+;{P$o7]8(~a{?@)~]WmxNKy8\I691n!4cnko^ua"t*_^&l79@Z|P,~||;R^IaTyR:YgZ?$~O
B8:M8NLCi[B(y"3j4zKr/B?4#,`GhAs=Ps,]q(kS2FK,mN|jixpesQ3OnaK7q3A*x154@)PD]9Jg4]3w2m|1`wT_upxlv1>\flG3.,6oGmyT2Ov9NEQ[@(f>3yYM8_4J.,.7";lwWks~JlPG(k@E>US*Y+L><F?MYg`,L1Aa7`,q'eqX
^`C$4<IeD.tlAK~\A+}]1CCrh-Gp|EF"J}XClfa=6C~%j@H}r[Cp]s(J4s0ka=2@4p)q*aa"x0CHN1Fx"}yNTOkMF]$d~|ZfcpCcN)S)I<dD'nm{Tw%f]7-F86)m{JM(B?kO!Gh_ngfSKgH7_wNum)>o'^0bkS@r~iT2+{.KP?fV3d,j
Y`ewaGGp\vR$+;UQhC(f@maL|+6@!['PQW+f:+C/I{hSI"1~U&-,DYNX/Z)-!SF;m5O#bt[*6#4bT@15p-S['e=8]XQ)ZuxP-4{(T6-pa.e9v-:4G~QE-Y4kpEsFTHGLSio"\S`^zi0;GI]C]TH-TrRb1MzWHPOB_s5r_`|xbEWYL4J^
1Gy60NN>RfT<&k|<~rJ:sXAjDe~q=x<M&9Li,BqC&mSqh3d.]KN~5zy50}n~FN&PT@l!%7\=E:7258;KK*<wJ*57Q-1PSJ(_'p.SaPW:6fM+c>`K*rKZ&2L{}tnv7"rp+I[_!"2/X|W~!umh+44d1^1|7fLZ5+8~SH6gV5=LU/"06hjc
~0DWn1vI3R{MXItje'3EK){EN_3=6_|0CclfGBZs':ccGx.QJ|!XF?Y2Mn`YMpNhvdlEkp7>)a(,VfU`<*Ql#jQ%va]]I&,4+PssfNEjDY0vy@GryUnLqjZ#$N?]p*j9aTzK4W^zdhO[m2=sp"oO9\it*hts>kjQxDz*ajMsB]31.{9%
}bL5()5C)Vi)w>+fZRP2z-$RPWC8~VGX%?@+c|_e=[@8]7IZ*!4NwqMu/]_P(;0*PE+%@e)R*CC`@)o::i$#{K-9U]jY+\%alR14I1c73I86e/1a]}L*N@'Q>h?zZ~p9ExSbac0R@1hFp.N8iS'%m{M<om";V!WsyAZb(AJmND2RoT/J
gBCx8XF_7SoR&7@?Ta%vRh_@"u6}tq0g^{8/^.0rqJ%@;]{6_;&F}Ewp3A;xcaT3ZNjeo{4mES"UJY0Q/5S+Q&_FFL6;u">Us;AAdy6O+/|}{5Pm#b659aVNQs_mKln%*Mgfv.7g0jqERs%&*D'7TB.bNL+OsS$>L5O_zfE"X~Zb}Z~H
bEE{&VW$JPwivc%9^`SIOK?<M4wAlpY:X/1bgE%B@cn(?|_jHY@9foYCH<_}WM@~-LzcZkKU`"rND@\Ed!+r%3-4^E7ip;/"d\K%_LkwGHVV%Iy:0*uOzG^jQjCt{Ufaf,@]qBhXIDl}{:nXLL9^m>0/FA"3ArqVT{2A)s'jIn],+sDF
Hlgknpl5bO%Fu2c^mgFflK9?\sX=01h:C]|c.Q}...l"i]|V4)pm+?a>_@NO5'2|&G\fppz#JWEey&c*|X5t[m'4"4i@'80?u3mrSHyU=2ofRZ@q:|%rx+8_^=mR@BjwFH)Wi\2rI?<*;;NH5S*#"|H.C/:8%4Sd,CsdGE})RAGzCtxj
qnT,]9j][I{P=f_5&W_r!"WxYy@SKFcm6):,78'sfL^!]-C!_GhkG3zN};cQP`!Fp%Y_jq[R1payfX9;/dF|!*^.Ng0tvCUYr8Q-w,Dq1N2R3j=;,x&>}x!txX--j[nt?Q0#WF9Ov{^WDfe*=~_dgsch-U]TWs*bB^|Y:w?a(vBC+QS*
"#QI^h:Y`AuZuwE(GuC65Ijaf!)$c}QL6r1Dlu4D@4qTnkph1(1tABhYfncIE`e{d?BkE/6<+udhS`FJr"Akv^)2(t7D{#}7ks{9Sm~nWnvYcd+K&4<\dlSW+OHC3,pQ2wnL|v^Y~[OO|{`@1.*`>.lO2B5>J=#K#.)[Q;[E|[[Y\.gr
'*AuTajn-o-T-}"?"S7yD^Qu,J?E1HXUs([`(gW~Rn=&W'08">rX=rt]WCjG#OpY"f@XkWB.R+/M!=:ZN&?"jM40%c_x$7im}HIN:c_zQ$Z2|V<Td&8IJiSt28vNF@LMo!Qg0yGcVox`~6Z-U=h91WTB|NA$x_x{j6QPyIX[teu>h~qb
wM5&1HH@Sd;6(q|$KH*ZCRS&MyZf%`LE)QRv|l^N'@@hGx7fu~Pwm8+hMY{N!a>?>fLFk$+K9S}%93*v^m#8j1[.[KKGdnVaPMdN<()+R7r,^@"]8GQ^o{1fE[GqEr}v+?>#_B+MQo?kc\qr@g]Q=J<!K=S-12}~xc>l7I{w&ZMN,E3`
ORlc3VFu(gZAt6X=*IOOGGB^AP\greO-RH'&%V&e{(fhI=JT}+.tgt!xUCG:2rS!&O$7<;j~Wvf8<9}c7D[;djV.A:;qb@^FJaq:F?T_!Z<T'HmyZXe9~Sb&hnw-\5z1?=4Ys)_8W8gNXr.LjJGD*mi5|LlS(|wDSh$GgdH,\'>fbh&F
>ISFUxk";,)F_H+#%$ySwX(U^SjKfjD?kHyGDnP3;R/N`uU+gRR6yBX,6Lx`:/]CmLZH(?sSdI`I<S:t+pel{s+fsqF&X0&;T1"Gm(yG*Iye6o##/\B_"NR|[7FJU.QK@WU(!2-G`sZHvPO-wzp?:o(Kxcf(%!",y^u]I$yJe>oUfu(A
geR69HL=~t^Ks93"k"Eg&+(dPf!.J6+ZH_D:T>r8$bS=DO(j3S_"7RU/&HXD"c9L+jwYyjsr->Ux9A2|sTs/l57qI=Pmw)EEd9PHR_edb}]h+jWh_3u1L,&w2.\~gufD]qucl1"PODsHV|t(*FVhvqcAO/\h}27_O7;GOP}_?GGY`J'B
89UVX)N<d[c2;KE[RzqPtY,#9i2])Y7AWY_N}'10|pGM8dc$4($l|ZSH>OD?\U:0"Q.QW(A2#,.9t,zdn-r%V<Ge"X=7ZUzZw3~*s2H4F`&gJZ.ny-EA~K`X)xZSrgr@H#L#o/Fus5}-x\I!`3c,p|As_r.%L6_P}"/ElxnC<HCPCQ~'
n=9|g9^@No#Mj+Z?)mP?1;vuc9O{V<vQ0dM)ZQF67!Ide|o}]&q5D8PC'LlM?w^pYMoylm+1H:{Z]`m|@]UN|BOaeG#4"U9SajrMLG6cpK:x+0B9&A[ui(^%5s&3|Q@v(@!k|X:d7xE[w]1Q7mA-}xazAN(n-w3\f-;6bAV4_4}V[$u:
9>+8MknD3U(T|cC4^&/$;5vn?"r3mj#OGPW$F-R$eyt$Zn]F7\Qrtk$Blb12-@/_IGy=M_'d[3aX%~^i:v{f_<pcN5g6sCu[>3UwE)lC(6[GpN{t[\MZNRpZ`[_h+_H+94u'`oZwBpA0*ssp@Sb55i~#YZIywM,3L4'*h;JQF!;=YQjN
^Y0}Gz4{9K+^uq!"]#dywQ'3cE!C/!q=QJ$jO?y9[%8U#uR8+}vW}5WE{$Jx}5D*Y;$vxw2Dz^4w3`1JT7aYtG>;BToy:VK=J~$%jux~S<*%`"/f"zDTu9QJbk&2IJ<vq22pBn.EPXT&"<QF~m~e`7*[tDLsEYX0h\YvBngEWNbqO9LZ
oh<7.WL\fW'Ue"$b,nJ7IPv6!\i?U)R5/y.Plzw\3bC0GME`BYy+)^3}hZ)w*kR\F?BdJzGD9QtH?Q\+G6N(KR`kg|f()h*B*m+Ne+Xhn)0CeFU[XN,ueaL3HF4+qgFlbDvO:#v"~>:bIU}!K@&f5![o^R-l9s8k5CrRrl0Sb~f)_:$L
+V$\GFcf"$C.f3qsGwsTKl9A{wsmyc}O@bX_j2b|=FJF_|cDun2mBY|"shF;4;gx071637~0[H@rR{0ugx[y91vW:]Pc|[+kD1}RZJ#=xhQ<xY{Q32v>L_t}BE1Me=(JxnsXCOcN'X~gwj'C0|c7sBl?Ih6s943^5I'~u/]w?SI9hw<F
z'V6,"J.+Cn=?rI*=hGeDPHQZr?qg`<c<vYfL8-tt<k?;qoSf/UF4B0h\^i=:lolT8;=t0uQ@csw4Nqjg<!f`cl9Ev]x<|EuB;s&u&J}O2*b-MKWU=>i}+CgD}ll],HIWq/Nh?+'&ikD)aPm2^h/nXyyV&\w#;i=F{\U;^{5451>f[xY
ASD0%dhA+e;8p7s"o1qM+T;nLzh'X!QI>tTdVNhTLWe%fH%zv;cUFd!av0"/%%Q^M3G6e2"C{W.MM(nHC|[WL@SHT2&%4*NnHB*J1Y&(/7Yc%*.&Z:d7Ei[!9r^wggAAdZ%-oNB%aJ&YAdQ,"v90&ej<@[/H$*v07_<uWVuAa$PS3yrc
]'kNdogl5xI@Hn$,|XjCz;m9Wo^N1%w(>j6Lh@lSy:.!8`RH]5r~j!)FJf1:6:%l?;f,vm.HR9!e<N1ZBitv>ecgL_MU\v?05jc[lJF,cs?\?OZHH){[A=!C-e6NDn9$%gyFC*a1!YW)i|<9TZKhaxZ|ha5{yE;c@'%niY+r4wp*p}1\
#%l4D[U0XX{zak1A"KZXZ9wERd=o/iD7FJJOcxMn^x6:4-b`F;bus1wSMJ)H@<V"~_E2dr56:$Q%&+2W8=[WCb#*fM=h2+qD/Y<@Z~0NLb.hF#s~+7F3e!Sa0M?wDUptnGV({Os}~'hO_F,[<}91lXtPn,$>O.([As(b"SWczFfVdo$m
d;2B4ET&8[]=SC.&?b}.,+6=zWwPVW+j/9O6%6%0&U<X7A%9z2g0p9!N&5}M{1KfbdG.[eL*.{L[Cb7qi^$=]EJRpd7?+ZG"ki|53_!HF;'C5_,,5en`mSdDA4>mqR4)Yc!W(3\aai[qV;+fW/0[&1J`#!`V(RF#3cJNuQ?G(p*i"sVV
2s<{Kb<z)KWSgp&L:c.@CHx03rAX$]y|k7+9j~z~N)$aG>T^+RD)sYRG)o@SqnH=_"-P!vH)q&(u6#A-&6]bf4/P4"_?GC;~kx?vout@N)E#xkf2Ld#PtSnoO:uz!9'f6awEnKa|As#mEbKHbJN04l34S-%}M@nEQ&7A=rJR#d:Tf=ES
eI8S6xQ2=KN/Sn-+bg:N\fPs-9qXa/Fp"v-R>[WmUJfh~&EhQUI"o`SRZ3;lE(B,i?F?iDjiV%u|U%CbSbn,xLL.!=.4D?^au26DmpJ][iK&jH)(?Dv:\ddyMb/4kCxiI&uj#(Ir*6=r(V!_Dl%(^bE"8ozBh'0B><V<b/syZ-P*?!DG
tqh>7CMo~yfPoMZ0?1VMx10fiTB&03!P58WS6d.Q`"WcD#Nkb>nQYlW"\DujDcjlQ9}~']R<faoa\WWzRfinE3jqNc>J{n@w_j`Uyf)6#3*hC?fg}4_p3yXb,'h6#!X&CDHS<g>pW]d[3ew7.gxkpAuAA7Q2l?fPxi;.p6bzj(F\Hz!E
xT9pv0|N:`-?~evRPNgn6L7Hg!^+<XY7n4W35c]@{!@,ZF>},ieJbx%zdwMmdN>X9EFhR?8x{H4,7}QT7+-d%a:bqE2GV6UO7Dh(7b|e[LS>?fi<n~Wb;bob)P{-M&k:RR2ZLNR`/6aozLq_80hYu~]0a7I##oIm0L,Dywg66a8ImA)+
r%fm[}!LfFfjB.YOm:EZUMn0xa^)uq-`(ZdP_SpBhKPYMoHXY!|OcE-o[jvw@{bMWO<vLb{DEV|M|coSL37QRltX!$IV]I*hGpvNkMc0Z{*2=on'F?',]7fT_dDb`SB`#W;j"9hX~4h4tyb&g>xZyt\BeOX:E'>$4*6,b6rJc6jX(wd@
d35Z:sp&]MWA+hIk2u{_'*shU-U$$OFPYnxokhkLk*#gn{J;*%8P{9QPLq}/([#~b+d;v9>#s4HW-h(+d/fGmgC!}uIEkyH*rcA@DLUds{`q`gwVAB,:mN>"/TAzvX=_E*dJ__cDft$:W0a<;5)|$N;+@$K^B=.$.ZBJn,fj8E|Wq+C7
"!6U8-0@d=ZQ;?1_crvZJ+up.k|)56+cIyI{hwfSN;VL7Y'&(}>e~`I7v1`1Yv=z-P/X!}Z|/n5#x!Hv#+7x*/-UAgMuF|KIc6_5"'f~Q>'q*Rnuj8~lc1|--v!e9_{@^oQ`@CGpDeaV]!s&jj/U/_9?n[{1=V\3@]`z/*s!zAQ5uIDK
tu&1MK><qyqA#&mTj^gXPE_qPaofZ_Ryre5G|QZIps},@K,Xu1^14iLcYMZs%^7CoN7qj0h_e"u3\8n;.;2:lAPm9F_4SMNgDj?B:,bHRK~%.>>nvN{I>y`QneAM{i6pp'WT8(a;Qc+8nII>GN@36w|/xJ!3z"SB\h+.rbctnha~S0%R
]L^2?8yz%)!Dn&)_'xi76IB~5'N\|`'/s6Vso[$j;uqQX8)I"\}Z3#NLdRxayVP3Qb{\.^@\UaZ=ZA3@Fm/re>hqFb.+hUpL:q}o+s?rGdcAkH~Lazy_EpWKBCjRb><+75m8w7>TyZ'pW}\5c<t`bu`t]+U!!4-fT~}|E],!Qan3)p7K
PZH7(h!U^_5/|F[Iskl`J,mekwOeOC]6Vb2HX<+e!1uc(xAklzSk=@:o6(}$-A2#f<v_[T+3z7U@-3,a*V\vhHBSageB,lG_h|$--PV/64QR?8c32bn^)5X)8@h4p%_p1R=ahUOXQXTp@~b=2;]aZ;d|z@?ac'eq{MT[q3%"4gDHT(3L
YMU_}377p[jn0GTprk|**qfEy8Fkb_EL22G=qG3]prAc}X't$p3if\2bl%Pug$42i"u6wpa{f5C@?0hzL78nAQ]K.h^1R_774}Q(#1*u^N5KemsU8~Z)JL5sD1z=e|(Je8WFK8DxS[F\]g&i4>xnAKJ*{2?%-vo]zNLN4UQlwz%kC'*V
,pU:QQH?_y5*Mgn^Lm:B7I,V.-KF|)AhK/nc4X8;8.KM1eCJ|`[wyi^dLHL|j(,{/\C%GLpd8}>15qTbxDmbAH1W=|szN8gr?]i#DSS5b{4^L6V$/vnO!.7%[3s'2FyL:sWp8_sZ_%qO|&1j$1FJ[%troEh./\n*%}JK5\c5t>i3/,rB
XUOyNXI*C9k"|ED)v?`nmns<xC*0:@]~\Ao|c;>TF$`P29Vk#8$]5#>(pcv"}oa,Rim),.^Nwrwxc)Es#Jr{oMP^[jQJ`NI&{(=Q`cD_Ur0r$3JZU:A+$FJ`QF{^8{aSr|4UHG;0MKBJOx}grx7(s>#o*q%7ka<T#{R_%7iUw7#1bQ<f
oK6,G>v|pV3RCNki:c2!\;p]}moqOL$A'XYw-,Og=bR#V]?J#-*5a.<1DApb].NpXV>Nb~|L2*|d&@6%u,)/d{*DJ04{1=Z/ZU[M+&MiWembx3~/':[mpkL=0#]x"q49k+[FDCuepARp^7`x.P3:&-sl(`:3eOI10V9wtR2yY)3NPI9k
I%ED]BU[K^Vmn|uIG2IT_bT.[;m;'X@!|6bz*ks\zoLYJ,(PB%g5!X=.md}\4[+6!>%c\R)78uPSTPZ,#cg'`A>B{r0n,Ch9=R.?3VwnJP.)Dm62I>;5?d_bVbk1FgK"ZnNfBFyM8VnCw3e/KK&MQ>{FG@3^l-{T"]PU+;t@9<KUU7U>
nMYgXXO34)c<iljaJ@aOPSiOO%6P.)UnrUg|QN)W|Q~Z_|Z_zjW[w5"3HR0F@e*=2$PEn.f/B]!yJJ@3LZ#-\4W!%vH2:-!/V8{zX|L}\_;u`"*Y*u%|J:/q&6b4K+E"6j(RVhce9Shpm5=TA%Uz@)i%{io,]]F{\B2:<53v@`M'<Q|4
IX9^gq+74zDv@2+z:d.3e+enAZMQ[<C(GZ=@YB$;zgVndd37r1/\+I%Ib<Cd52~=EXAkN:\;Rt,,F3jG=(|U]G1ZRUJ2rUCK+can9#)!~5v\ZVQ/"AcWm>dPnS!m@pp^G?k(5e0}%`@dWcIpAFVpp<`V)]de\JPcJ_Rv5N5!&Q(GP{a/
u89=2l7HQF_Og;$g6S)D*?),k6xsA#4sp{-Ii,RL8OwXIkm@SH<`2;]l*HAQo7gjMI711?@(h1\ao3@kwA\pgh8,EVN~cVwBGSj=e{-=I^_>%SFMfbsD.-Y\E@ND3c7Y?d(RAE4z$SMLO.=~Kt'RyGv@_oa`N#5Wh#,:z,_u&Q[(^gXN
pR{hK;*FoQP=%z~am8_%gA,/?=7/3m@aN(^i1-CBm&6^'BSHTq\Sj&h?<ZjeF&UNqm|x^rhv\~xyTEy=$dPpkEv.>2a|3\f_Ela~#eUkAvSZ-U"nP:`8\)s#J/UiTS#s&xPj_1.qb756{sw$>I;)CAcoV$>!CD8>KC~Ih-:f`)9tHq~l
8{4_NKw&3Ci3XJ'A,n+:6HQ`G<Naz,~8:n<txkLCESeE`)&HUk)Vp{v%wd9fNFn%ef=:f=v5]3KDKQbiOOrqo$v^|?Z!Y\*l\t0/l_lbyyL75[iq66F#d[o4W#awF)Y_JJ1+|Yx'7%`ixUSo')u+`JwXm&NsnNZ7filq?FoQ*gDR9ZCW
qD#Z4GQ~n!Gal4+Y1K8vGN8W7ka<W@HG\;m!rI*CX1!2TT,qhi<10f8[UI|`H)O+LiyP5du`J_T+-XHMyRe_V@WLGq!Fr1KhXU5-%vToVfYN\BC:qc=Gn:&}Spt~lO384cQ,Tb?D|i?GBi.fwncz~"PA4\w35~Nhd0PmNpH(`[ov~Z>d
(UkGM_#LkDwob!C>1]vltFMJ2-WEN.dkkl`f{y$=rT;GU@Q>?SNV?Bs_\D"QuI6e16A&Gtz!SLySgRJ<iS&f'i.nu!+S>6cRtQ_!H)#Uc(B\foTTc>J|zT}"o41w+9@U&UXGJ0W~<%'y.$UC%=RODf2W_%yQD@K^W1c92/22IbtXkZ0R
^D'VwrwTM#Z]d3sS]|A#iSAAbw"wjmlfuZa&r_A7X8D>LKQ`3iY~b65It>a-x}OpukmWXSYU2dE[1#Ki2JY=WIOReg~ti9N^xDZLS%H^1!s,HT~{uZOdf(wI0`""/E-Nr7nB:a[\/MOt}D~ozs,kOe&)^@!:z_}v-U4:cRZ~&]!["3F^
-``eJ~WdqFJ[Le?\Q\oV=YE[~U5~@lFydGV`$zm[hVY]@W%nR5GpX"F?*Tt%a+F+=]R2b$EYAP\(fpYhnG..Q]&I>pd&#yw*r6UGl2;2l.*ez4FDlUy=[siI-(qD9;6)Avz]P;?+"YW9e8!0=@Lg]+|P=91)"-z^5REP@CpWTOQ1|8;$
1%Mf8hj&c)3=okU>j#1EVh*4.Y@Wn=`5>nvqUGo/B2nU=b2D`H7}V2Pm{X+|G[/W8nDvry!]=05|Qh=R^1xHR>!"Jh"9k/O]eS<hZ3_EXMQ]K!.1*VaFkWHQIqPw"C$f+c5j;{\nj"\YJ8t*MhPr.7NW6C=D`D;bp;-|RK]c52<p2]Y9
L@Xb!)*g}X:22+(w'.nGRhyaKDo$ClDZwgjyPQ68+dCVi_NLx3<=\$qMAG9Hyl~[pQ>A%G5J<r]-qray:[rh6w$N6Mk9A5a^-/,L`?Tk|[Ge.ozSfcpc1C9T-Qg+yAI]QzOrQ&6Z;w6v*1=~<Or[ac>FnRg<;e7l{\0[*V]Gxk?W9lMo
C.7aHT*lQ)2T8hu]I=K%62jNQ-$|y_RmD),t-,,OFDfR|M'wl,W~,%Q4CA+hhUI$s6~xzD{jd0>q'-|"}"9ZGI[DyDaj?,8w`f0gRm\WdEOs_qs.BrSMoQV#m"_AL0oGAYD_pjr4o.Wm{$`,Gre+p8pK:L-F_DFT93/Z?nr98onC9]jB
5&Ulnk|Hv"dVbA&1G{(r]-!+?Zl_^sD}QuzQ[4Dt#zx:p7@n^n2v5(OTn.'^U:!?xSu:CopTr'.TA'Hq_{?VF8Q7.L.D}Lw4v4;l.%@b7*XlDN/aTR>#`x}f+DtR5a/d9"m&b-0=\UpE{Tq?H6I+,K95=#Jq]fb2/(r!Q4P{?p?yCf*M
>_fjHrN%#F]T)%w_Ba8xTG##VQm]UuZ8AxTpHtxg~`|Tx_Z\g'Jd$=Q9"*uO^)O1ec!cDjaihbOer"z&`Z`zwSip7_3bKa#U)l-JO`mZAdd_;\SMJ5GT+QJwk;vE8W|K+_DR4Oa;NvDw=~,qP@CS%o'AwRm^;=A+hMSPavz'{ciN:OJ>
l>m=_Uz[n=F?/vXk.iXW%?i'D,x$w&H*+Tam54h@",rP7|wQB+;fbw%"*yi[!j!+<o=eWoZ2t)})D;[jaLOIdTOWvUB]`4208OMLJPqB"B*La<,&ptGZtaG/qu&uXw78Hhvm5:P&DQWhm0\?_4u&o6w.IL+J|>ePU18ad@7ONS/T=.p[
Z)sh}UD)=5;S=&>/sJKvC$zEYcrtZnZ@`hp;Iq.'fxqid@%?cBG?A"h[YVkL*?W76VID$kp`F\0)&9~d[vH4yR\1m;Jng~VhE4N%w0aD1;F7o&qAPQ0O4,TZ8uSPViajff[=%]B-4y:G3TLBB8+]]!(m?!#cIk)~OpAno%6Ka4`:]^{"
vf+x.(,pEc(At$t7q-9)\]0[C`|syadK~8ifbOLLK3Vj#E|d$h;O&y|Q6:tWn<7K2TTKt_)!TfRy(;ne;zaP!;f&FnoAPJ@yW^#q0YG-TCM7F&,0!Nm#PyOn"s}|{5RDA(8!X_=:S#<8Z{*FL55nUc)\FXnLUZ:7KsJF(;h*+)O#L&xc
zv$,FL!$YT%17wh/%i3|u;5o/I,-A+]mz+v'J]>TWBH[RC4|~c`B)41yGea#^}mk*B\d%-j~^i3yI<7_94(_f|HVo1s"&F"qxP,RL=Gz2.~7l#Kh'$f[](>#}piYiPqDe9zT~w'~y>f!|\qOU,p)l)rkT'`8y9p]NSr\<uTSpx1YBz[!
-=?]W:>q*%%H7$gM7BdR:pNnn}vS[?u7kSL:[ZwuG,46@DI](`DM[+qEyk>7gV9Nq1=tdh6%\{x%~T*Tr$0<yN%;&$gRBX?MJxIS]NNmKSak8%rmR*xQ@m*27MHm%O98{cSXkjOk7~wXh"Nsi-wm<WIo2qk7)%Oy|z|Fte4"/+pOMwWO
$hj[|E>JYbMIzLSysP()r0#e[)4lqf[bdoKxa}1!W`zZgS0DsmZCsJm6%h$<9hl!a%WuGl4QN-h4\YNE^%:GzC{`]%|)NBcP8:.F}Jjk~A}Ypq7%Q}A+)j6<SNwhTzkGG{zI&^jdH!uEEdVwt|ua)SCm>ewhPLu=BoFy*n(Z5UuAq>-(
U0r"#/_m^>?8G/fFzxFAyN_bIu,]#i!`(~CD%;*EZuvH3y^,Zh8>WRaO5"g3%Zmh~P]%8fXz"j[izGrAfb2e"$S1H_wZZ$}F{7mi,#-ai#Nv=W;{x[?Xg-xiGkrng}wbY&Z+G,zITU@@#6_~xrdTe%le_iT\Zg>bJ4y|~BW6502fKq7@
Pk6<<!5g}jp2PiKng0w{(VP%HH/I#H{.E%zlAgkD$jv=ErCdzNs@P6\'}[`MAFuhD6^55*zn:ABudS9e`XM=ZzRj?{V;Rl;f}en^E5'_Ca3w9!&ZZ{L|*J1i^Wb|h):r0592_tR?Y{K[O|_cALrODD(v6`&/2+aR9&=yXU.uc|@0/2mV
jc2W6GR?ZhyfraGt@@^Sd>z"V\@/%!c}R,%jBs_4JGoLRtF){X\M)]y.?JXjhBV7,H<q`J~i_uaaGg09<vKTF<YgLkkoaxV15StV<B,tonQlK6;VyZ9=Q@qQ?Q%a[4K$^~SkJwwGi2?42f2w)bk&y1&2Jr6&,+u^my+l8@Tl45)L72D[
L;o8`$u&BGi;C7tw]7F+zqTC2<yY&5+abubd8T=9A2q9'=pcS:]:(ou^L;5soGR#F3$pFiDI^G'w,9)>x$:H*$fBMg=R9p;r}^g-*HfeO7[$PQ]^+*xX#K#$9JU@%F?RY}9DZ#Xlm@tn4G#*?bf|bfa"=ROgCy]5{fTk!pWqrRbI|DJH
lm'~[N{^erH7HkviESeW*>F~r)Y?CY0&;[#?--+!ga:P9&k!]+v_rn9/eSr7+ge|gn\toN!kNhX%zM%aN0&5<<j:?_8Kn>N;3v3ddpus\y/m6Y/&T#*|~ykQ{&N?>WSJWn~n~)Rp2J`@HkBC{mz!rmb>`oT-Hh3<MZZ.Y/Uz&Y6nhhC,
hG*Jg<KU*SQi|huwrns&4<=J!hK&b[J8v9yXva1"{u#6rc'a.~wRAtPA]noU4_|R{d=BowRymMf,BD,7g<6{'}W_(#c"~<z,S4'T2+PS/bQ>v75vro0M!4(x9L&{YEKx3SnK4i[5ty]<esFJ98./0k[8<)KSP({a.\o*>4+!~Z*J[6>1
K8,KRVsw1,fX>{?y_KhRE&/`o]3@8,D1DaSj1VEp\U{*)#D_6H)OsJ=U|`9+V$-Sg&iX&+Kq)gE8_}MXj2bVLY{P/_FQwXggMBi=R==!p!3F_(btzK_D[E!)D*kP@nB7^=BB"R;^c&!}pF3WB-eAP$?/nC/Kq4D#V'5F]EKHMN?BbFA1
K.b#*L>`MSK;YFWLy[u@UEJfh#lh(&VA<g#6P7]LJ2ukCax]r.L<X:CFAMaOp#Y`s,?.%oV5FF'\#)VdE2f]]-B]>~(l0d_O`Y]]_&g]Z,wMSY?6P\gFYJ[R1m2sF}\Lu)Im)c#4#(bB)U0<c.43,()m2'!}\t3A,CqC#wOYc)#,EN\1
Z#/gPtG$_dsx>h]P-bt4{l/U/P@nD"FvZjp&rU~qRj5FVKv-kN|L[bw|Wcc?0mFp617i~qThTEX/Y.c?o_=\&~DWX+%>_i)EmD27r@G9x8Yb>T(7L,zev:=pm#q^.g:<g}K>3hVCg&,Ha$mr_v<wFPBm\>*P%F>X}P:Y+R0bg#W"Vv/>
FYuid\xHNh?\o#+Z"t-GS7&9uI,`I~Ki{BM3w@2/^(om<}uNH[wK8p)#,<2d#}C(\F~mp8TmXlI~46oK'2p,GTP!ChGk7m`kz#~s4Qto4|ZF^Qj'U1gX[u9v.I"%:ReTPxDS[-S@M6GD6}wEau_$7:Ap{dH{aL*\>U>wn?MX&{p_%IDd
m(rpd>N@`VZQk2qVh@s[7#Qi-N%z|fjX(FK%@o=ZKMc]Bwa3Kj#@\X<u=%'hZCBY^h7BF'cFh{-H#Qlg["QQ}1J8Gax1%dDGWpkD]DjEYsZM*;Hcz*+oL/4FxQQ1%}tXEud161)~K+^aFLB2sxp5`{Uiw$.y@=VeMc:z:)2}ZZn2gA6U
%Cv$X=zUO<L9=p:59&m!{<-"DK0AsF>Y['/X+>)M*I@J6x;hkt9[o*gaq/:^w4!N/4-(>C%^~mEN1$=(43QDO6Hd@zNdt.x0r$d!4=DJJ/'w;a)J7byI=<.'#zU?=wmutzbZDtN=mjXfhgv/'ww^:*)|U.%)F+&Pe4ih(1cHe($,]{yJ
F1IvmC^e>pKzl9*hM{R}O^,|djVi,l'Be{Y:H7Rr^OZ.<N_^nE2r2CE(C^7{QV8/;/I=j(yn]Q;idPz-~`^b~|}FsqdBwBG!IJy$KS,.6LLy:",J,vh_p&#hnnYQhc2"3QbY|LmxQs|-slrq*WiVvNnSsF$j"3"H}z4WXnme'zyCp4*_
})8"b:9vJ%hHW*;HGX{K_MPQPn`5s@\yRPnzKvI/yhs<),Fs1QY=?\~\EeD^]M/!rkZDJoDx"2TRU.n\g;ai8+d4CT1pY5PM$8::=#L[f#DAbmB>d%zy$(2Yc%5(U)Wi~uT0NV_:P#s#sZM%!}C^F!R*JCikP}564,KoeA4pd)brvipB
yI8ybi]r3Ln0l+.`%i*c5_X68}q{ic9!{b!8PVzt_GQZDpP}$_o:"]VSyq^Z,Hyv_i*wyAJQCaUAmp$PZ$px!cS3sBu?iXW46I{k5J`);xW(l`.8SIWl^dGuj>Xtb1#`:oOa:f@9a30Umn(]c+Q~A~Sa0SH24]~FNM.9X>opZ_>s4$u!
x.EZ#)^@/ZDQ,1h',Y`UbGykXC)Q<ZN=Mb*TQia6)7p?(]0&(|`itO8bIVuV?Zg~aK9H.T"}oRBb*<l87<"jkgi@br6hV{V}U&j*HNZ{KdHRCSGfTZzu5jt@vsXK:GN8y:sel|3:_!'$m0_JIPiNWzo>c`s_)a</a&pNu$P]Yp#al&bn
|9s\qf"-hh%gsIA[R\Uk`Qx.>;aObi88rvIfsrKP~aSfc&hRlR+E#b\$0CNI%LonzcfqBfy2%XN%\DkdMWa0K-'nQD}~=C@Kb]5z=SdoQ;C3Ijr@:OAH]&@wnsPNv~Xo/0^HHP4Iy|4.C@H#N!qM'[ajBJD./K:`t/u+=NCX]8<U}X<@
@N#?H1A?'XC-l;=!XMf\7pOsAQe|wmU=AYrS>w{{\e"5f2)69C`MBmQ\\D@TA*KEF7(@'Sib-3K1XJoz<{k.|Z|Nb_^I[Y.X)rHa#r7Y?~XE<*hoDWf!7dWxq6/}d\!:&QZ`q:r\[at'|kzHve:m%WT=Q%tY.aAw/psuSe,)Z!l),u`\
)|-M`'E?,ByJLZ~(b+3obBI/I6?fBDe`gMD!TrC]9GIn[ap1Fe?&ak/aku@/n]^A%,A[?ooEJFBR\,2[=D;8s~eb$[eAD>M{Z&'m.I!M)L{}XqDm}7V~)dq'e_,|f2P.HkHPh'M;6Y1TBLOrtarWO,YC~Zl;:=mAWUCI%ED>jL'[J[<4
;W!:~ZQj\=QTNM0;Ib[RbQ].s]A<ie,?>n]<Ik#w"rY59MKGm}RLRE-DbBuGe3>H8(\E/h6D!D2TU6I3LYz=xR]o0JYHr[palo/t8S5h;A`kekk'~~t9Gj2EXlaiy[ucOjZd&G1|<mI_P;vfk:bEw^&^YbXeED)bKQ4+4yrma#uZ8-.)
+}<#L)`z0k6dN=CdVS9q!#Me8:t]D|4n){<%oy_03HV!$WP./^S1&_xo11U;M,*FRk604}@}0,C$W.T>^{_UvTC]f'+<T]HzV4Me9@ff,<(xz[TdBDh(F4i[aTe~Do9t-XI1voQR(e&p7eW]qN{D6o8}J.\k.gK{e@6^/A'tq[#qqI_H
phge(-^fvl'Ha;UmNdg*{4`BU8W{Lj;be4e]w@S~4L-#%E.Sj/_K$~GxNVY%.ZNtX'-:$4}+:et0>sSPE5Ez9D+9(5"a]*_~G-`Px~I'8F>:E(1P.'0Z_>%~tU3BO}ij|;z3amEd^qwbCeZ`Nb8~e{wo9c_Wi9J8/0hSYjji[xVB{tPa
s7sZ9j(ch)5k>RdH}qOcT%+"8xj-*K``)>Xj[xo^q#3l[u+1MB\H=i+fi9`OE?*{@Bv~G.F}4Iu*%i*sVijpHIMkUC%08W5vt.b3G*&8gQTIl9j](%tp_"LF>Q=*[$PT2O2PG>!tgf:6VD5[kYGf`}MC0lP]Y8I94BFMZJhc#"!@kk/<
v;k>2lK<4Z)Wd=8kYdK0(BPC9{JKvOE~pR;OAAY&GF$gwnlQsrF>0Qw"2f<nTDlpJ6PY__>H)/}Gua]'xr(`d.)HX-G?"/wCM9{h39v{<?7\:buu`u0,qqHvk}S2Cnjt$>R9-\taKT2=SN^o@z/OSY4g}Ug3.%69>-*|An99EL.58P,^
\;*h\7P23Vy3uh(\c~z5Q=[{F%<(yQM^2##SF*wiFz%RAyd]ID'Rwd7C\HE>e<F5+O|'"1l)X^D/Aage3obH2?w8|ny(9#)GTq2#^V/^Ih8q:pC$I#H#i:\KGvyi^T$GRMoP[rZ:'7D".AX{OhY9ro6N~;#.CxsmQ2olV>(%TUUo/S8]
f%r'-]8g0A6PV1c?Wpn14K6Z2%vkqYs6_;eo9@4&?x(6&j3]{?fE(?.T9>-v2O\IbD#y(c%vQsP7Ck_>_dLhWFh9;Gx+D85}}}G}W.OjKa2X(Zx.^;iNo6|;=**qTjl{u,DffbnA'pG^'ul/D-l$|YvJ4n({.Ns-&N~P\tmrzex//|?b
le"P8a^?:>}6e~0-hrM%n,~N\L`%UM_.V(#`/@w|T%F$+g,&Q[HXv<>A"M70v@cK.hdKp=c,_?>Y\+J7pxt.k]xP&FGu=i4~y_H9R6'GJ[ltjmwwc@df0s@LO.nt'D`7STIYTRW\F&+hR'JN!E_HV,o3'dG8S[enQlrEyoh5#:LrP\!A
!6`-',x?j%km*R?($PhPwLzPyi!@hjvBph`IQS"m=M]9)adXYmMwmxa_"IFXmC1'|/i):)q*F9326'/LoG|0f')$Ij1D0vy")npc?mOefU^hn<wFBT_h6/S+m9m#2ONk/t9<kryuEB4"8`Fq@J(Tu5rAu9,6Ntlr}RUia}`CSev:${Re
~DBWz|T:uXMOrhI)5F=qN6@%ORwW2%)eBB'y:Hif\#S(PV=NdEH{f~`T4rfG4:2R|d;93Ux&n{bT.!2d$xn,ek_>D.[S\Zm-9we]03;W3o'?ff'"fELR88R=\}k~X)Tjf^](9G^bHXB4<7b8.o02w~}?*Xqic1[8s#fUm>D9ga@l+|;X
E4uL4s+NOFyx92>.Yw&)EjDZ/0*L((,Y{r$CXB-fX@S`Z.._(f3!~9-i~vPM2:TrZ,q8=KIB^N\a?Zeaji1E7FW[EWn*}"OAG7S,4na'Uk"1|7^"z2e((WLG~:+rH"<OUom#eu@O7kB:>;eq\>),~):k&Iw&=S)cR[F3=hTz|f8=./V#
"\`~Cm&iQy=xQFJ%}W(D]+q^aQ;/Fy>u6.\@3F7{y{uZKaf:<f7-e_DT^8@]9sG[GJ:%G=Va&&0p:\z-<N{&J\u?!0Wsu8pY$K?rSaA1V5tVre9RLNg2AkskE?A,)6aHkSNc903GiD)uuIw~:&S[vI)PAguj,oYvLWYs\2xv::t0d(5d
|vf*+9q;,qVX_I/{"fmHt45O9lI!+%^NX\{1MHZ-l$b:q:qB3,9w'3(\b,>OY$s'!EMvC[;`3>P:;;2_k=O%fF.h!b^zno2-!['oXemZBG.06J|TLUi(BkL6aK*Jp*+j._LD'):OpU}IrZc^<8h_=h)zf)3zc!u[~ZD4UFmeE~8WB$P`
n^^twkX0=mf5K8Hq7)^mnfL%v-YY6J*0Lu@&6eB<OXR*<~[+%1hJjgViP#sh~:9e|+Y5P|oK7U./?\:e\T|cPtS\Q/P\w>b1e&YsV+]~-xtXu_r8oO+Ze1qScE)mYS'PNO%BV,7_7%?8i+5rzP+k$=bnuValN:X-OCrdiOQL*G{%Uh2N
:[(0<QAj]g=W^-+GCcuT^'me.]1G78mG1:nz%,/\2tk;wC4QfBfz&Qbc*H/wxhZB6gEh1vEt|3d=@l"1uP/y$']aHg#lM9Rr^u-U+YrOvlJLk)h0y77f&uG%eR?kl!s1'+O0}~x:$i:z5q~,wgt.-DAkDhlK(Iq>v"hEudEzC0x5qpPn
eRh98tIK%/W6C!Nib?C).LQWXc;|2yg(YY8]EU}LXZD!60Or/gmA>!="|Q4zX2@MonQ8c}j5aDY|P-bu+h>U5gyPg\UoqLdE5)t7HOo%A`8d6?~1jS<1dj5ntXfs4pJ\DkgQP%j3-f*tO)5Gi:.GG(2r|5]>&<8P9}e~\:Pf,&]ej)BX
~c;!V1#\U/,</F~jqNo?[+[v8KBhXCF2!5lvoW/]F4@Qrae?6NQ|%!%aaf9E_puHDC83-MMR@DNYNWa#[mK4,.\Sx!a3mt{SL2pH&D4PsA>"2&Bj2iFlXXu7e=!dT:WEOH_HS}{T71xV=}OaU0o2!p2j!TAUs'#eO5t=,LSNy68y1P!#
RkSLD^4dN"z}42]j%*uC{Bu$zubjkMQrqa48HgMkg+z<[UxbgsqN+30:E%^3knBelo8.Vecija/x)0*O'?bC9^3VdF$|]dSvR,cpk@%fB'W>'){qy!Q(AU;k-r_[c^_|vr$o!E!~p6N^34]aIm2K)2-B35tli.BD7Nod#W<DW9{(|_Uk
1Gg<NXy%(2o<V_'j]m?}K;{{xn}R{MAKF'WyB@B=u2W7e:mvHPS)efXy3<)_.Se*+K_N$y>aCe%|4Dykf.j_BnpBxn+pAd:\be}tV9E8P,O06",cB=fsqsr$HZnJ#[aKczgX\kT!izz!'E^dtIY%l*&/h;3.U/C'$d9\v#YGs\NCfF>m
E1?:qwoW$1~5*ueOTg84^nGHW1+B7Jahc+|&8\1i-O,X!Nk%/D|=3["h,ptu19`svcwe0@Nh_p)F)&vK&a|:\D2I#S|Yy@O8zE!HD3i~llE@EW{#r)0jl{9sV<Rm.xqQfMNZ017?oe@5JR1;tqbL1hqiFP`GtQs<*?h^F?"+,^/-}{RA
~&,yUsV)FdE:&=JF/;^h{El,ocfn8Rs#?|<\Rn#/lY5:RYNKmSS@5NS)_o3t4]EL;M{'dT6"4#C9m,*ZgS--,l_4'i2<5Z9@946#xo2M.{Z2FY8[T;f{v"iI9/w/*mWv58oH"QPyZHvC}O[G9_^wSf3v6'/V-NT*yziB;1[`&e8Q!?G!
M`Foue&6QAJn0<2oW:dvVW'%Nw=cMsv=KlW)/*E~1U#R.a-l%jZ[I#9V06mUxq_SVX/Ffuy?(.?1N_\M1,(QFj[n~ZsibY0v]}#\e|;]NZ7MFaIXk[YR16jnre?Xaz<F$:hS80h/IKfVC-7oTZwzMyajBe>I3e$=eH=%>\Au)o.BO5tQ
5WTHrjefFXZr#Rds@!A%TKa}2"~e8mce*_^<-l'Z=9r9Dr=v?HHXOc!uGL<;(}#<&o<!W='@9<d;ogZ;q>DfaP].5J"Y)9SSOuWqv}/C9g1m}agW%jGz\<aH(7w;EO'>{!Z!SuoD<34q?dBqZRM@1Ipc`T_R*wL;r\,g!lznKHP0n;dD
m9N*>?M}M;-PW;)#8K$OHK$)R3OLGRk`#.b\BKX_8SV\)?^S>h`&"wc/[.@A|Utq5j,6r3OQBuiK/DAb-35kcpnm9QS2BqvU!c{jP(=F8-KAxWR#ve=o?LBx4h#kIc*~_t8"37Pr<5tgH/,y?e;})g#NU;$$Ux(wTM:Us'OdHFc#PGT\
nQ}niVIURVF$7^B}%}vtb-O}L"uzze5W.=}21[Gx:I9l.|c.i7erao<Phj*GQw-qzYJ'kTwHr_r?K3K?KUCI=^7k:-g,C'8dY`z8PgqK0![DZL(]I=3wt,'F4Ay~iauZj!-6CmNw_yv@L|EQNN~K2()rramahC8P~,VA[27Xa*%zaGU<
1nUghyR)C"G+!{(;VM2,$i9YnL*9SJ~i0RN,9dNzii-p%|T[zk]M)l,^!'K@yy$sxZ%.v$\T@)RIe_GZToC`B;1[3oFB~tZp/ZhZ3^2q=+Be+h(OdLL;9_2u].yaWI;R%8EJ$*IGl:MBg>f$zKZF]>C=n$:Ujv%^$ue[!VpU(zQ06;'/
R!p:e&]/DWq7J;M:C1|+O8E\q>N$|w7?UDVvCI#il<om|P$>g-4c&8,YB3+=z/)lg**xUa;v#1dSbt$zWhzKc[VhfuAV*k,BxjVR%)MHsrx4M)eunS)Ak;MN|^o\Fl1.lv^n_=BJjyC#4r`p>7W<h`/AqJa[u"hTH]fP_>{}z?'{-^'Y
mS0B2(4S8hN@6w<-2ATJw]bz:Lt({!L0_vD#N6^#RQsZRqbZ^3RT%3fpXN1!xhfEyK3\1yCzE4(,J,;@R{7Is:]%":,9y~!.e1PNM0$Z@N$U]A(9tmN5<&,#l}D[#]d+=9iRR2jJ\2/U}AxIg51w\0oA`'HZ-}I*KNT9#`#-cEFNSY~k
c@vEvoYlL\1'~#XucX/)[csv)Eii?2<+%u?8q#GIdGddN&2,~j*{UP6MzN}MnC2U!;9>!#am=$..tsW6#D_xPPo)-{g[5ZJ^o(cndi;6jzu90hAP32N<";qpk0K92sO3$>P0+vDJPE3&4QzoCN</[Hhq\/-e"FB4GXDC!t9nB38~:N'?
&e/.3I$pQ*,,U@?#`{1r#-!bnXS97r-se*vj4FzFIRd^n.54C*'?tgCL,q}aV5.%X*hp'Y5P;BY!d?\~$qHuAgB-pC6?\?B!DBm)-<r>u*yJW2RK~mgx1[67#I!6\*uS<B&V11c6@=?n#&rI\"us-iXoFJ(r~/h<QhZ##\zhhqxt{&2H
/4!6(0,:^.vE,*f,*RK+bF04e'VX2RfuZaKdKPr3R.^!Xzm:4AlIr[+7x@ncR;`ei8KY=f\3cnNP$>s<:/O%uW?$F}7Z`A&.@Uq{Ya8kVEUSzf)!P:pw#6?MYY$~2t]X7L;JgtH7;VxRf8%!Rr(1cAnp=O?<'L_$P{8drV'e4K[D%skF
dVR9v>)9Y1Bkwkn3M)fz~oq0D*s=MV@69;S'3g;*Se=I*>z-3b&*Du$wr>\s^jah=1x)o%>Tr=F.6;$[5dZ^p+$4~SDCDH:6YA2i74*Mb,n!"3:x<KTqWK5GTVo{z1|LAP$mFc?J8=pJ^C6`/;b0Yz*BL8:~K%U!%#\ZqwF}78<DBX5W
=71s1.@gyW(GGpipU.``kUFAgp"m6%D+}D^tPOVz-0Kbcu%_cm$x(5S.:,'dD9%bEf{tf3yk}:ELc)L3Ni)S}8^n"=;E:glRsbvCK*/sM.+f#lXqIYF*M1rqTyNvl`U<*,p:Sud>Ifet|>jM#q`vg|}2%rD}xx5uezP\0d%T))#7I1GF
e^ZhGI@9/c|{!Fv;;?I|\WCN@Q=8,vuz!.[UMY>ql+Jrcp9XBwv"2<9h:b50B#xt2i3L$ij|Tc;q8SrHr&C|Ow&/m|x.+w}3iPH>cS{w{E[5_LM`.\]G|kGg?b(WX+P]XyJ%")P;kZyAA94+dJAdzE6Beg:MUvC?m)ud3Y9qTL;Tb5-H
2wA<|_DIutlmyh7UP\f@e9MYM/Ogr.usc";?o8C:O),ZY;c$zt4)B"0&e`WUIQ{K2"+BMc\7n{lrgi8h`#K={((e]Jx.1h`W{X.Jhc+BwO,"}^eRxbJ3wt3pGPS;s-u,$X51U`{j>0'I/d~3EOe);:pN%)m^$Uqd+;{-.<OBP2v<=^a7
~86:#VZ<:nT.\OeFh<0FV)uK4`&#Z`yT^0r_S`11?FFj'x8m;nq)JCK%G*^/UA|!SXEX,KTs.N^Da\c<6K"1b~sUMb0XXYvGh40HY%5-2DjWsN?*c6_#^ibfnwf'xP3I_<hEO~,>k'VP@2@lX!O5S!YTV_Nohk*=`pCQ:0xU>.S.+j9g
\3WP"KKG`;Bz<:%I*X'c\rdrqnc94I(6ftcJz2f]OK@L\_)x%H^T\$`:0Ifi:3^`#eCw:ZnRIhheZd{(_EL@dHhn,/=A"6?[v:J%1^Z10<3V<r+i9=W&}}!I$k@Rs1_Jsy+W)z;)mssi*~hj31,l[z=[&229YGaIxe!*nBDl!b61|8/Q
u@XtX$n{]r>8Ez`1N=<<|gUX(L+FU?S6i*4-yzsxnW{_HM}X#3m2mV(v^SaYCMn}T[,zl,x8?SARZV,_wVU6\Hw]CV;n"PhRxX'H%Qe%]"3!#0.OvI-!)_,&iGrIxu;u)o!;h@HQx"7=huNOM.C&>fm}j3o7VlEz4?BOspu%;"mzHj3C
qw9.6F#;VqI<N_PoZW}'Uolnhb(@Yvdel&C*b<,xkehdW0i4^0.HN.:>;6Y~q.PAKg(}\lBO?vWB=k#N||o9(QL.z6\b<aqT3)$>^}Y::gWzeaIfzG:hW{=$'kJaX]~:X0:G'92_%gS)Q2kS#QiA.Lb#K'V1]dhXEg@a1=Mjo2ZVpB?P
n.>xC!|z(LzRW'K\,"z7,Pzpvn9Lcw2p<r_d365`F-{]KLIIb^*-=jg>wpW(OD*f%WdmMQ^8}iUpg?_OQ.Y,(ataS;9nJ9,0zb_5N~S<?n9-S^;volv>VRrlh'4:5W*V"qLle7@hRF|4)`697TS)mM%W0(jPq7zTC0:n^w_GW`vI#P6$
Ai\ZI_8g$,Mx2(v0`<Z$TgFE#WH.?AqivCoBp*|A]XO]m5h-n;et`2f0`ZR^Nv>9p=FOPqlA,aKQ=v\7[{[3[Wj5M(wN5t#!W%RS=.A!:sEGjL^ey)M02X\}h&l_9,K6qi9'j9)mdJl;#b5s`<y#ZjPkx+n+3IX;>nT*Z}6|~t#/YNFP
G]z4"qq8u}GhA%vjC@$r9@K6u_M*x.5OGT#9p;X%ZuRrL`dY9fs4X-~*QyPi4}:oAJhIEO"?~0npz8POH}3a,#NcLSuwI\nK-I!I_H43D3Dw|oC!Gb0ki],PU%1MoB|n!r353-@M>Dkb3X~KF4?69E``zl\!'?J4GQQLg_b,<4PR`]ar
q>I~C7T2gl1,r*N1ernKkaT-4Nn_>cS0z.>]mQe3nc$&OPL8?lI67zK<`[@X\!CZ>-U%a=(45g8sAusJ?5U?B(<,+WP.;*<9c8C"'^@~1')gu"sz<NP0PGtiyPD}=QI/El]69p:N|(+,}mFs[+%<xS{=@$kM=MyUyUvub6tkH_5c;]Ej
9*]$qltZl0#cjC)*-6"lWKrAel6"R}qoR}S6-%0E|&<Cx?^Y,OvEVQ+KCY~gOvU&^MY.Sx<)p;11&vp/*N|k_NH6a7BgQB<+N6d4=j`eP0+u:Gp6#,3,,[!d)j-M^)z@bz]kxu>J*=!Rd<gF)~~a|c3v?ZXK8HvOdH!>lU"R{6&j^oxe
~QbwjkK#<_KPB~U7:fKI<A,e9f%Q02p:[pndL1>DcZ7S1jB*_P~1QS>`8dt&Y#q~DF6N@-t6k+=17C)R_=:WG7{S*AR$C<JVudf`:^|O?C5HSJC[)Xd3+Wh.g+$1MF!CB'|(eIwjN:zIlcnORxRJy`gGcK^5S.X|;q0Hmgqis]Mmw-n[
Hj>Y@|&|z7vOq9X~U]n-@X'pTUs_CQ\z3M>!UW9MBL_cpB="7n*(6#nF'K$75kSO(`CW9anDrT6mL*bQ8!@qD45:G!)A&N8i-4ZL:nD8f0CDE*9[3wP\|=hc=n+q|+:x]~"[v&Kmo<S!;563b]%`-%*yI3?8*~UqBl3L#[Tp0)(&ptZg
,-`?l5;J\5*12qQb"yFZZ=5TAT#S[Qw3h\40-]txYZxM+OT<":Z-n>yjL4b64NA?~<:5RfEaotvo|fq77ZzvSPm3Uee`d[!,3'*x&{8YodX)=%z$kXASk65`=eu1z#=U'RY]VIo$'DmA_}r[>*A66_F?PX=a2Gcj8tv"JEe5<Y|'0GtB
SGO@E#HmbB?@;*jl8u=@tL3&zJ?A}t{zyqzM&YseVKVCRrGA4fRkslW[f:nTg.K-+mVsbn~Y+[+YiG?MaF}%c&`G"GyNOj@LBgY\guxSQWGa{dW~jnMX"%joK~w{@ttQ]<Cdg(z.3Z{g5\p2J8\?>QpA1jk<$jq*w1Q9jZ#90([6oNX5
DO6O4mfmTA,J,ytV7)*gAW(_3h1^587NX*SSlY_OvHqLY0paBIS^?<`+9||8$#/=1B2VScyz:h!VfF\Sy`YvJVlZP}YaL(t}f3IW+8)>V98cPI{y+[]$CjI$T9EXOn2`-@K9;cRW>e@CMfyrZ'v%{}=yOc^\V>h22|SWE&RwkG)~Yhqa
&eor:Hi!NaOLlr=dbdVw&<HFdy&L,iDmkO[4-VoL#LM6Y,~H[I8^*dT[0LEw}EAc\7\#%bGq8D6Q9eCT3I}eeke0/;}-;?3K@^BwzlTQiPi$P1HpbZvL(s'jXE@\dSTBh`xbBE[eQ3Lc>dZw)X<2J#S*|"aW,Z`+Wh{#<FRex,l,>6;^
`OY!RU2+E!k<on2A9DL:KD$l|[>,2TkcE}D~N2@9.O7<Ue877!J}M\X0~i8$jMN[Xk#-fw|I`iy!ZY1[)m&TC>hF[#HjR}xOGXC'OtpNh.[tV*ME)fw4\}U~zKoIn+z|5RDOpBA"DDV5F|t'hP*s#,!U$E3h|D`23?xGY%ZH"L}.#C0'
gBH^^4Mbn\LX8vIy-99/1Y$.5vq~g#HA~3vVM1iAaR|;bcSRKTaIbNI\!?Q~#Id,fF#Bacd>O~Nj3L$Xv^MjC!l++c-fP"5beR6XfVMn#fCBG(zVH(ON06A,Z42f!{=2AxuG;cAg[?nV,R8abMhi"`6yM#/]<prq*V5dbz@y0W$gv~C(
UbQl?lR9e*ZVHmc/3,~!eZFBl^2_3e/pdU;34{5"x<E_&p0]f'+!<w4:*?a-8fYEWXox7=`<{~b)^<bzv;iJV)~n;bZv;$|E02WxSb+l:b>06rCtmEj;[i':~Brq7r9wZ`oZz$Fyq$e4Z`XfRoxH#m)$wG#Mwl#HZuNvai"|eF&uzX%2
!!W"a='<:j!Ccvd"'`+y9YIuQSQWEF4~s!DQgj51&@eIoJEOILt>%y0@XGam2+Ty='-Br!)6w579W3{Hgf;'[y@fB0v1c"SAN'n?HKv92bW\g.0h_:>E4vasw|\S1j2vo%$E,w14d+;[vstd,*'J>C7L//JzuQ.*foSU!W(fC3;J03RN
z/K0v<&G*%%Zy@m8PD@$/Y\*p#iGK!r,H$\^;B]U{R7=&mkcPM&`hI(Y/;!~var];T+:4{^W{`q,VSIdrx.F6f%(%ST.y4=,2:H{E+;t5=2,S6nt2-kaj*wv$Z^%B_~+wCVFUW$gI?%i5-]Mm~MRzM@:_0$z-p(UI|+<!<dlCxf^cPb8
N,8&<@-Sk+A`R6;/GiM$ppz(|2#OBtpTjV,zW!(DU|DJ4\=^Pm_$|<d9S5IvBy.TV=\5{Li)OT%/`-\~p2>/mi&\\BS\iyYtzgtu?dS|!mq%EVn=ap,V%Cl?)("P}MD*J_5bp)!\[-M,51L81[%<O<Rsl*LE[Hm&;7'TLsOc6-ayJd\<
*"^:j7~>pcHYla^[{cb^_X(Cf_-LvxhjwEXX5l{m]no(9uR-bUPZ83+F6Vq}yC`'MkrzX\WY*j~h(4azU..c}wnqB]BQZ([3m]h0aGs/G#KI#^H~t2$|#VjDntg_8Pcz2LX3lkk?qavW${Pe7/1a(8+:T['`,$/+7<yi%Dyi20*Z[}4Y
8`$g8~VMciAToPI?AL?q-1qx?t8EG=WqJ%'aBSPB0{-Zfq:*a3ZUi3+<q4{!DBah&%H)(MZMfJmF4)pRk,52EN}CP+m7|:$1|_#$![Y'Ss8sdn"7!$U0{mQ(T"`T-}!X'_J.Q2R&=UXt[ZQKY&0TAulf#[&fN;;y{VTp8^tEoJgr9cGB
!KpeP~Wv#;qI7:*U^4VQ^g0^X"tP*-5fNliIN_j8]9{LhP`;4?G.F5E#zNLMLtOY*[vaUGTpk%Fdq6CO9~?x>urWIph9>a'rUk`)-C\%%>FU;>C4MLVKv/zzv@caH+y]xu>!FRnRZMISiJ`OC#mz!$;(Al[]O?A10d*UwR8q1s\ZrFl:
Dq.rn`0KT}oj8G\=8-'$KP.hRjiJw"%)$VJ@>zw>&-tB$5f_.&hbqc"&s~,/ef=S8AUci~,rI\zYy}M_E6\~%_IY5#KT@yUuE3FTUxe~a#V,jWYtg]uHGr6|9k$izQLm3k7<@,vNX-z*5-%wV80q8A_E]Ff|@[ex,V_YNn]RRsg&Lr~\
^n\CuGL/hd:_Fv9t<f'5dPKy:\7{S[K_2%Ym^U\?d\R5mH4+C_S1E)J+p.aDa'X~q4iFn/^7mb#47&=3>{kT:yZ]4E\iqbT.Ew8iW!R2L@`((Z,~t\5moczLbR;=gXT:9|tcjhQn#\-SCK,MXuvA.sT`/"Zg:4R@uZ03K1'KZqBUIFW%
u=>w#'DB#|q*%@O%2s(>T5/26LO!Wm83Pbvz&DNv`b`WQ9<N$%~H0R(nG=nApmwwR[kaZ9#|QTvnV%,%)I[B4c}JmE!+GB4w`:d}$9J\ITB/U.$@DR&J>)__H(S"ZY3"A!gj,u]iz5$Ux)fOFZ'|3]@I5!x|q.D+:kLBE}D$7SjfB\}N
(g;F%OwSQi<<mNxoO@a&`F!~/tm8&=kc>&>n#={Ur~Yl&E"1F}D>v^ZD.wj*J`qsY\KsvEys]4rZrP.PETJ#sb0OvumC^s|Zv/JzRMghI:48a1`(xS-Kg@Mk~k.vm2(GWh71K[s%H;RIgB;%g*Zh6>2hXqGr.&n-n(:8O84#e8Zf/s^*
v0:DpnG]7QFW2n5sYCD`9DxF.7rW?}$ib@1aLO>.z{3)8u,_\hns|:sq9bM;g]}34?.?uOlK97%&#KzqK0-'/B{&V9e#l>Nn+TuB9>%vHs@.FO'ie~eK@SQKg8Z`0pZb8`w9W"B.<F}<OdqSd3iH.Pd(7T}'h]`VHtF80a3M|]k\$hP4
_cHY5,@c@{3.YBu!n}+!CGV0ltJ}491#SDUP,RWI^G_B=>"3'EwadT`5mAd["EOZ:E?.&Kv?TOw2>6TRcEY]TaiYEiF+dz}0'mduO??s07z{}lp9lQfS:gOLAqP]U|[b}'V'~I{}fG%^F:o}L`>./98$=/?LVms38A<T"B1/V@Ic3]qM
\})F{c$NX*VLmENiM|"V'9~\!RmhzO[.I{")x@y&IuqYJfOO5"7KKG@c`l)?LvVr'#%LpaK21fG)zy^$|~1$|2z^[B-N3H|?!$[c4e5LM,ikR/gjv-mME=5;6z`9P/P1m,!PHNtXF8JAx(q%exBm[|FiAhR7ud?!"/P(oA8b2RF<MB#m
O=\l@(UD-=|u-A%S(rD0_A^Xf`*?I!Q!h@T'nS.K%p1D9Oy;w*rxFl:^@rGlE>5$%Z.+P!(D-~%^%.:lCa|v62xM^AQno'P>LgzDBrRvFX7!NM-!lR@]M1P:Gp="|$0sF/1[IvzcV1!2N|z`?'`z)LNX'Y!51>QO)c(opGpIgS1"[^`g
x7C+f.6,9u/AM}$z5a_~pF_z2J;!GLN&#:/i-8vR!bEe70^pHbg+%C$mj4?<;zs.Emtd.1!rCO0?d`{N>)A|'c{Ut{lqv%B7QUX0k'afFJu"]W7&aZ&~e1-Zu45K,Z`^Q|Qj^QXh-"Kt!|:>|t9Z*;sQWh+47b.ux120UhaED6r;Hu:`
iM"f~K~)0y)F-R*M!.+u*%d(h#bSo3`>Q}dfo[of/B,,f^A.U\>`w4f@g?Ak'YhQL:Yf$COMoauON|U5%\H!lP,TCpuL!1nYE,NvVAR`%}l)4UM.]l1<ECm#>}vZu/zOcOk)O<{v!c8-V2&Q<Rnip7@}tJz-w7H5i^p'bj$+Bj!{nQ\6
(iR+7x@h%zu./iL~CkKY_jVI%>ZvOX%U=ciodLGT5#)9ImI6~ADPGmVP:j7_iX~n9NereU#vVKujYkM34w+h*+t"U.{k+$+2@(iE&gW"Mv1A<SP4vtpI|pJq+#&l@^*3^a.Y#tqa02a`jOshR[.@B&eb;pK#xU@>-d)^qG>.S>q*zTL(
!T2l/toQ1[r#[uOdLkz+MF(5/mebiAe,_FU!H!ZIyl-L`f|)%G4}SYjvq#ssuI:4tRD:`LR\;+?w1Y8u2o%K0b`Q\;zc#B=%W=IWm9oW_+Uesp[h2P/*_;l4AeQMQwtjJJ'Kt>A'pYBf^#>jY+cq=j`6b-(CoIGkpY3c}7R/%\1D[y,4
C}!33kkfD,'YM6urfBC}*Y>O-PlhKn,-p!jV&9yh4/nI"hZ"XtsFb;l-*6'dc9$q*Eh%E31tFNi-jXv&+>y@;RK!wHpNp|^r$at|dvlLp4!jtOa[=0N/}_35A%NfV{h`a!8Us6z>aUg(tF+j|Vpm+3!hm;:nf%Q,*dN'zHg}Lx_{DwSH
dS|d@f>QK(8Y.ur^=bVP1>W&nR+^X;>9G[zcPx/LhO5TElaKsT8SUbxau>ejjq+)nMQF$qm1DbGOmllDZ_>GVZsPX0?YLxZ~FxFg&1OD._1s`0c[wuppDV{;RqD}Q66)>*to9[iy:MD23qq~-{SmvTox1kekj}z%^80^sGXL9Pi1x'QX
52uN0-R%32miX-g3C|>6wburAaeN6MW8Af}f06U<">f"I+,I.>YPAlB$4W_aX}S>x/M`Qc-Uq>O,rS?!#W\Tb#NTIf-$k<<o0Z-%Y,A7JW)jd9#)b[F'bH!nalwu}<-;_}`k@dU\~;w";`@f@YG&NarguSf/vC`uhf2Ihp#PhG3|aU'b
6@KacqFs(PpC"F`.cEf&9%[kFx[BY7\ywfj^+c?hpLgjqAidd"K/Q2-8fC]lxA`V?j&v{/*l,]00:3|(zkGSsc%/obC~\d:CeEj|@}+V/Yx"S@M]mzYPBwt\`suD>C'J:r?2d2z7M=LD?1`OCN;,jEH9yY+sOi(>S=P4.~cv\neLO(o`
d>3;T$*hS4UurZh&^!PsqjTJvz#~J|CS1{D!\ZtwZmac=[:~#p;Mf`KnaY6R|XKx]X<}_ZM:,[a7;X&7.Yf/<GMeTX?I;fLjAHr*qOy[R+R}oP$G"%\OGp:r=d*~*t4SJx/)Zpd29MJjL6im*%yvuEOG].uhdH:=fKjh5f15jOJTtd8B
~(R[Ph1n94wS!*PgL[AX\IKB,I5Ih+c97N^orgg'G7i<*ArE@I4@lJ?4iUfP+-*{LjTz-)`/d\3<k2q`FZ<.SIP-Fi;dv[@`1rL-kN~.&&@bh!S^,x~Azj&:(;0\CZlh=#ynd5$Swkz*@=(9Ye-~?iIqa?!ApW`w4~x;vTVg'"bL^w.N
O2(Sg]C4gr3WxXj~n7]n"faJ~`=z1^9|SPA].:n];<?'.aonT+h&S[Sc<OI`f?y'pZ@#7Z-Dc?[%Qb4'Q+hUcIqX"5zg9S%A]ya:Y#m&6^QaxN:5|p?zhWa':VIz;fAOCNYKD3Z:O^.F#kHb-_}\YkvG-J,D<A&lg!@(t=K.0_7TS12.
X;"vtis#+XBR2t7uz1P7S!Q-voiDMda'Vj==|Av"\ci21-mt6.V<&\R}YGY*5mK}y6xi?o%8y&m@AW+`Fl#gJ(ZQ4=1Lw1p:#DBn{*dQPhq;\:v`+mkMQ;`WUmke}"GVu|-?7'NdL8P~JV->EhGpps./W>T]SEw[ogx95=j$E~PvN^]5
!TlI7<O,X;wI\\Q4./%d=$cBMR.\:vs<3$lmtgM:!n]AQ\JmRy>&RJT*)ephMC9h;D5e1FjAkE&qs~^szr1z5]LR/Z%V/)qA}B\8GZPoGd9JMkYtQsQ'"j#+rH#0~DrSo9bRf?E0Iv[#s#_t/#S?3+BlgGlcQeXe=H#!s#o>!-C_&9@/
*%qn,d}pgkGy^do=l6/:Hi@dO=>6&GxdDUL9V`M#8zyIFG(Al;a'fbV^GrsgjwBTiF7%|S?r&+`uk?|VEfnx<PG#Fwk\_0{j-+0)&U$EKr:b5S&zd\>U1.Gp>@wODA"#'.D@5<AHBUmt-$w5sG6l,QDe>7GZ49pN308nHg4JOVfM*^*P
[/Qa,)\HB9{$m-FaM<(\W-@-q6~b_X7a(Mw()3v~|aC>':FSAKTuU}*a)^2ApQE]=?a<26#d)x$Jh,'OJ`DhPEaUM*2{u8ySXA%N';N?YM]bK1-By.o;1jJM]v|S4Y<n1pqk.;g/1=Z{xfHxw=E_\bM./4#E-.&j}^>B`JFF'%aLfN%^
wrPr1N!5'E}l6Q8cUqt9d7'FD~1C4<Ykw`w@inq/aazn6g&MH;fK;Y*g'E##T6|tgbYBP~$fp@I>3y(Lr|}#EmPhn_SbzPIMd0W'SZNm:)5#57hep2LABYy?NPvIhP6fM's&P/+zS"[9t<ZY}G3zAW:!yN3`BXAaa/8?9$iewAV{280(
N]F/OI_'M+llEafOfA@w<iN9"eqh6J$%m4d}\i:z3r7SMul!"SM.H'%J}[u7T|HYQc:Gs_WLnD}PI{5\y(dv25IS\utH4I)EU\!m82V'C@B2n:'5Fb;%]E12uO&`5H%($g>6RaL2O1*56iXQ|=#Rg9\Ri-r%v4ZT^3'&|\f[(?;;1C('
4TQ0Epbl4#c%orx?b0Ua\T.[$`aog+PoW1taX*:*_\-:P`H$<)a^a3-Wzws?Q8C7E#d?N^U_qr>~6TOxgTtU&``'WcJJ1BU2$mfHu%5a_0F4u;LmwUe/4S{AHhR3UAP1</MZd5OU}w.gqpu9}W6;#[mj{>G+IA_FG&y/c41n3KUS;jBQ
]C"imq}F:|yJ4.dwmlkEt']i2iFABf#siOyiL.<`b"&Sse8p]>I4i5Tf'ot6##?Xa$45nxdJ|fT0pz^Q9$Z&DU|^?3HSirWx'tg'5O2-*o6ac!X%UbemIh<pA;u^rtiSzDZL&>LJj20psj:)jhcM@HyxnSfLE5CNHR]pd-kD)hpYu:NK
+;aDGJwML_By?C.$[_D%ea[U'&3Zz2uqms+w?DG+F+?0~?3mZ&/-aW]O>e6$Q&Nr0Z|]sYfpWUXzynx_N7&wVn{C8{\NR_yk4eN&fLY%v2[Hi5[2mSdeyx>=usMh-@|6eUY<jmS$2aV_]HB}brdQN&?pRhp+&~V&56+?e8jdMZtbi{=L
=:+09A@d,ES15E.~eVlJ5_uNZ}[AgG`%P|s(1[g`xkA'7336"Tdb-Rbr5-"V'RF`|-g+)8'U6dmAfDn&$`!FTuSPIrB!ix\~eLhOJ{qX47suoJZ%tGjm""{=VKhY>:s'%yzfPd!Y~ENF5$mDO7MR4jkm`#w"rV>z}^8PZZMIvx5?9*=0
H/.Spi_?2$VBEo>gSNRQ1L4WYw*svix7o{W4@WgYDFshpCU@=GaGm\bu5#yfyO#SQ893nEufE'bDy3nUYkXlt/%GLG_cB9;(JcI(&CjW&&ITgA#mD!4@$txf{X~++]zY~*rmk+CI`E?jNm&f'I2k!'f<-kV=cKV#pj4Y8m0TwwgU"+/T
5!&u2s1]~2dBzg9)]'N_(?~=ZfE#3~F&_Cx6&Tc0t%_VJYWR;e:>*@qjw@4)Z(uB\)is@jr}0BcZ<@`v1,(Q9zak[62Ckqn3QgYCW^JCc"<T4_%"BQK-Yu@&,4*7#-pshrRI<%T&AXlA\lb>_[\|6\wa*F7|QH7<BC7U:LY}H\dss=M6
}KK@GgZ]!a'A`\N&\W-H3kIZL;\4NFDeSXUg,'.-;;:VAVX=fPzP<>[.\<$r4_#s;*2'TR`Y\h@)o6T5Ih&&|8;je_o>X`%t^rx>y526l_9n0,NcmLmuI%$|/-)=^Dh$I|.5Bv.|w`Yk7{q%MB/Z}qmpJad/5?Rky]1RX^SH}/M9IOA$
39e[t%Z)Z!am~4Q_\vGKG0n4]Vp'ipL{%"u5xI6qfC1PP"Q.=z8)O3biKLLkfFLwYEMG@>8Pf,B\#Q>n.5iLT$upmIi%O3Z@)n={{"i`CuIsH@t\OW?6Fu\Gm@s]z_CD.28!A%"T&bQr#o8DFMB,)$4dW+`6PG`gg8_R:~_~ZzJF1Wj.
o@p|eZ&g)Ai'Gc7h;7Amk;v\Wbb4Eb{Amx<8fl$!0p[9KT/8CKYP7/Zj[9]E3}04v8!g8cSmi!%UoOU";p$!mFs#C*Cv}1N4"O/~5)g!|@5mF-]3H\A#%\.yHL*Y`m=v%5%hUE85>dOQtS28!Cm:mPc$Vq=A5Q&xeQslwv8Xi%}fkHVl
<$|g>7:-IpW3>I]BFwj.]B(g34%iKClK$:X9v$B%L\w6%r)IsEDAJ$odokjaC!8fN5T.r-x*X<Bt<Shl)*W%cR+?uT;RbiAj[OEH$x"v!~`G/MSu<2vSW;dHNJ{9D196n2HE?'Zs0}(vNKw~8.RW$8U,XmQPQO#%gpx+]U"RsKE6#):D
wpd-N=@W%88b/gvV@M-QgY*n4s#WTwJ,vn3Rx#2r;[$<&J9:]^Y5@1K$"#bZu[d?a!rr-xUy4@<Qs$25PB_Z!OJ]oPT(nwMyN#+!m?ZL=M/ew"Vs;o!@eT}3%}f^D[+>i@XQbg'9U:@1%K?AoX].IJR!QK?b/KfOsfSqv[sc)KgeAhxi
Mxp_av*NTc4_K<Hev10`wl>H;2KAOboz?X+iKZ]&^&Sj:u)}+6<fSy0rpE>:!,bOnJ:h;/3WMRS}mrvx|)@*~\Dd%Y`2*b=+4i2nSDrvbd#;,qPPZ|b2^+:xsH[J=&0=Nv_-j6Pha-JO=|)m)B[?YOp#iiu,K.Jz{J=R\-MG<h!`fSfE
YZ_v}t](%>I.TSFd7[4<j.dY}v?c$=5w<+s<s9Mq"1LFYN9"l-aZ@6*@qTTB=9yD#Ep{^?u*6nBT<FQ}.-NAM]n=AR7&*`ifV(MkI0~<e?G7Cmx0Q7xK^&YKi9i)%bzc')seFRakzq91Vh3zadtzUA}W"3rQ]bN0s(qSh3!o;F(:rO0V
fAx{rky#(=#Af'-69dOwY&;@:NbFL'_nc+OPd53jNIrh2'T,J10d(-N!}\wOD@Q?370Beg2I:Dz++|pBSrV1Qk;LyhE@AV=-.Q$6HF,#cM3$=hcxD2vSeT@Ly1&UQCw&HxNUs`-}H?Lpng=o1rGIoPd=48ncu$3:%mC98E1|[e%(MJn]
.*:lA=W(}DfTlwFx@xv2'qCS<J>G*CMTl=j2QOg5gmDoR'Jo4,o%$4.>d^\V3u<Q8P"A}?Knr`!cB|XLqnf`!2m(|-RIM,`hI`xt!$hY+6A"lO>KDP(F="scX6|[PsC*P!EU)aj>z#6.ggl=65FVmz+m47x[nI]M\"(.F?K+cxqUBE\&
b|K]$FMa=Bk{#\_h\S??`/)c+@giM67zX6uW;nu/*by@9~C}Kiz!],8kWChR"7xQSHp8j/t7hFU'IW7H7zC&UM[WpV9<'|]B\_f{(/g#G?\X]5D:\c;)Zhg{w:j%0,fV)Z48@\w~.K$#h1fPZiRaD#%r]W'j<<NG<u8csA.',{,<:&"?
Y-(Jz9jIWpVJ-WA$Mj^@UpG%GcfWi*Nn=/L6TC7D^_@[>.FRwCU,LWypOf8[PK#'M&nAvw2}.+Lp>Uo6}!(?0riZ|Al+)o;DQJ&85G7v6Z3KQg|@(@"llDR3[*u120!Fc}J:PlhqnMObw{Z`_Qcw&!$;*gD1nEz&8./vm=m4_{~3hku0
T@BK5x5FWwt!DrW}4W)kJp!?e2mj$1g;[<2mTjCST61;:E1L`^zi]UV!vmq~U06z{;qTDwxu9&F~0d2f"n$XR|PJzj4PXQD/3lXHF`DY#.G=<<Hs&Vsb9kJamYP},AFtk8#3qvxDr)=AU_bM=\&~*/n"<5B}!^E5-T7,yIHAD;?(a}hS
J?x<YM6pP8U<wab-n#,nsQRkPg%UwS1Wb&3}y>A?%nXVXIxz]bkX|@j9UShA!r$r/-J[JVCwYE=>_4xEUcaN\k-q9\zqO`l&4b!;,fvwCtGk@W'{q6]~:b]RhL0N9[#aA\}.Ze(aB%Uu%[&KABYn|2UCh#mdvKshU4<V+s,p@t#GK*BO
nZ-u8f'`yuaOv6o}fSn@,3<iT.a*AGpq2IOIs'w#M"vb&'&oy%,Fv440ea;ir{5n&D_&iV^tjgEwe8KQSOj197up^k:R+9}bc0wgZj|\*6F.rHB?tR5v~Kh6RQ..s4:.kMoG$PFx07^@WNVL]<)<AoO#'hJNx0?HLnjQpkL|>^*m~S|J
)6YGPB\^r,:}g?OC>'uP%\|bTN;=k>uQ3NHH@-uJx4$$.#X%)/eXP|MOiM7kyveW94Hc5<B|\7c)]DvkLOIW`@KE%.N`tV"ksJzhE/UkiKi2"dGS\04Z?vThLr{C.vT1<hsS{:V\'gL+\]s&w(iM2mu0g!&#'dbZryk:fov91}O/<Z]+
,Bzr[>9hDUqrrLG-M,IWb8S<f/S)sDSLe_B!K_W+c9I9BnG>H2>g1L8w+ee'\6mZhjKKh>g3hA\cC?j\3LF:%a8*obvsW-^mk~cJE<(<YnP~rVyOv5|!6vMti,i;I0CmTjS""sD_j?9]%-P=H70I?%LB;2NBe\(2Y/u}RjaawAHvDi8<
h|,.J!ox`dfREc8/*>EXs9EHy`!($TH<&{54H3j(9>2oe$n{>qsC]$Nni:@>&IfnNVcL=)pS1Wbx3*pp53;s*{wGoMfYXKk0[&~><6Ad"r,jLrltb"]\u?ukkZH\bQ}V.f&_>iI>,+I1C"X{~V)[l6{'Nd@P)Y2@^x_6TDAkS)O!btV6
JmM@m/zb!SL@>tSjtq2ID9SJA:^&J+GmT9A;7DbPS,x&j2e;Lx?=5#"!LmGlOb,PAdh>RB!vsgz_UsLR?lvjS3lFanTb\P.u6O,""VkoBdA25!y#/t`)Udc<0BK`S*gN!}dPo)U'j\}nG=^TJNm23T))-E$*AZ~0uA89Uc)%2EH,.FdQ
$H1o$ab,eG\ddB9d2ElpKWyC#a*}KMA9Dln'S\'EIwX'o1xTt:1V{tPybj`Ff2P=/V"6,}Gv),}}G$]B-ie$L}&%;)Lbc]GX+:ae|ip~MB%F/7^P/YD90s`o1\nsLSohcTy2ldHTC%Bm/[5&{(cDWFUV=E!s&>WlA*=Glo9bu&fD=9Ok
u6j0c\vO/DomHK33'{BBxGkxV@DF}kz.WTom}:'-|[}bwm!J%;5@;-X)Aqu'JR"([])VK*fs,~kwM(Qed*B9=.}J|d@~1/FT63vXruq(:RD+.*5u@A{)J/V;*P.0?Q,x\;z,FsS~%v(=3w8h7):cQqrze5@^Z,q`vnA[~O>skj#~VqWp
{*ffk-&!3T1\ZP<:A&~Wr'~vK0&2t=$Q)wxS{^N^Y{>@q-WT$AoJEnA%_NoB%[aR@)Z2Zm+_g)AE|*ptl="Ykb}V%Du!N0Wpd>S.Glf=zv&<ONcXQcCyL9D98oV7.chUBouh)rP.:]/~;pt//r;?xtqi@ohpF8_p*%*vrpiVyD,{|ZJ4
!{g\DZ=%5h[B]vY;3i3!/6=eJl|-ekBPbq)STz!F/6_*G6}&WtG&65mQ[$fx"^HZHJnxuXXNA6M2kYUg.5SovNReA4k_U2hQrGiG@$^3&S_AkW:sm[EMDGRr}*%Uy.yDo^ZKBSqbWheL5wFdjK^MtK,&UdD`fQ8#fpv'LSFxTi9U7/^@
pk:JMMe2zJBb&Fj@ubd\\oROi{KNdDjdq!6M?s>f,<('|I]Jv@k}$pi,^!VG|L~LwhINA\=6)s4DGRcIw\|q8ED,zr?LtZc1&A'\nyTM<1udZqt~.89/2r[JG&%`Vg*l2vykuD~"*IYq{nm3g'ZBh}yZJN_S&?yU`"v.?(W}=U_$]XnL
C/qsp=$hl`NeE~D%w7Hfj=sXevX"ZyzJi7?%#0R(Z)`>IK0Qk18$f_PG9>VDZ_OSpG2A*Su:5]v9%UYv'(WPY(yTf@r*en~[vfes[yT^diI1"WO!$[Ce4{`3/~n(MTWv@wAcyf!9bdh]D{'\^D1mRB}"^`<4J)FSP"d\/)7_r{1s>V;E
&8tnM3jR~3-6ApW,Gr9iW!WXY1m~/^&^Cp>/"Pyvp0+/1/PEyT^*&j+6\/TWV;CkyUD1Zo&w'ZiwIdB44i&p~%7N,I@]MG'}|He%~9Yw0hXSAd+PrW1yyyz8[~?o(L`mSbQR,ntejU2XL0LuFiu"9E1?|,fk#cX)s<<[4Z[3oS}@E|OG
]~CPWAuRr@.NBOAGi)yzr:K-sf6FC/6MSwr?=]2fK6icg$UdK>*lQhiA4<W=V1qDL5RzUSa6U*c+560?t:.]S4dej#u'PV|}_/y[uw3s$Zr>}_odmOl($JN[&TPv\*)CuD5W&0B!Sm!YJU?U0gNERy@z9/i*s&Mu*fz9S_e#%1d^-q|e
z,JC6)%'%<2IX7c{I7[3%)GJ:GkXaXw'g=U/W*q'WVi,b)`~/?=B'5K3hR[wSwxT=e&.R)-"`w}E=(P*('hlng,]l#?!SSiOQyv.`Jrzet-6ibvYPl0B}W~@:/:7Fz,uCp_rdt`7mQra1L~4]7ydCIsPQL2Vwmm|JgS&#qXOo)~{_DxN
M#6^N.>9[`"_.Cmm-4/7"?llXHh=R3/<-+=IZ^41dDh]ZNXt)azlzZp\t*vAJcQ\RT:h0E&0z%gY`n,qh0x\DHBF>DQJy[8m@*3E|P"g@9%&poGSXEu(811ahA:`'1wE'|uQ=o{$P_"^/M;75*-7NjF]o>{Msh@ir8z+j-cX&jg$]2^<
[PhE)(D9yXprKqVu*y#d#nA0Jh-`wP}/8f[x:\p/LVW#TMnc_#97~x][,\H%80*+_R&!UaFI=vI/@wd4C^V2h5:_B5#*y\'@Zx:txMEx9wg>cnAN+ka#W`bo/OE)Nsp%sP?B>@Ea#W5+ZKd9f@+_|bIzI@Sj>[V?[bfAy}EQ-xU2wV6L
x65}.>BVjb&Pm*L%xMscxdzsaX4ruur2]n&Zos!fArgj|U180|Huox0wmTg2;geB&BK[ifQ`fC_1MK8G)5{+he@0\%`?G-,N.=/D-Thw--Xc%m=ZcH=z(FMM8U#o8jz9T0lWhu[:{b$)?wl`j=jK*Q+D;TZX"v^Icap[0%2b-LZa3+i,
XGU\SZm0Q-u;y+_4U<Hx!=87hkMb,gjRt6yrsN(5xUuhs>nK[sdrpwN;Tc`?Xw>\}8U^H/N"Zo"4:l*YUU.^l/R+d(G|T-)'-VpZj9BbD:1682S`i{%,_g*#7K+11|G'j,k%sVIL<fyG$`,6sB9nR,{zRY(0(K8xEWLmG@x[ow!$G}PR
!B#847JjN%l8^)bzuiEA,6<lxStH+^+DOqp9xQV2An!4tuDA~hMD&/OVER'vTca+"dgPq=goQ$3ABLa&P/z'DM9Tp=1QP`xj=VZS9-A6`K*Lx2\KV\V/|XNJ<5V~F(TFw'C&:[2?JvuOIz)lWX_dCa11Mcx%_@N1@NT~d:;-k&^ggTz&
|Of[3!ryw=oeRq/iUb'xmL*ysQjMH~(i.&=;TRK_y\4!`RJ(e@o>ArIB+"V<^79Pt!HQ$_xYhx6!NGyR]1AKdMT!coq'L5PHoK_;y_;P4K8'Wdm&G`C2Oz\5<f3Z9ES`:15fx`RtNpf>=-^[r$M$Alyff*^&Sr=RCg0uAj^~7@J+?7'G
h"Vs7&?z?7u,%-~7AH+d+N/yB;I]HGOP^dSk%rMgaMF34S@y)xv=8YdHvI*t[N2qtL{3Od2-pSrdtUQ@(&?G&PCe"`kp>83AfjHU10C6T]$Vg*:m7}$<RrA`b<HqzHC"|`~=$]dH]vvtYx]tFuO;+T!m`0]XXkyb>'5Cm9a9c}sO6%QN
oxaz$U+9:3dW@tX&Q]P#dm,"mS':_QB=X4H7gpDk-#q*]*V$g`pU/&uaP]hsmX<fJUsvC#h2;,M^|YrdZ9-UG[YAPjQRgVUV_e0'l3]C;6)^D%hC2|9>:Ah'+_ogm>FqQ<2MftO-T'F.2c7QSpSq"pp7Kg;^<sq0_<%bUW|w)~q,XMaf
Dc6ASe\?8@m}FemL|eo+3o6x@WO"{eb~}Hb\[<Bm&jVEHt?Jid{$vA]\SI7};a.7X#:Zqj12%HmxQ1\?e++M$x)#*sm4}s@P#dS}?i4Aei,_15ny1ClxBen#\H,&2A^U`A!Nq]@CUYY$vSa(OiGGlqC(_Iag}WJ;<Sqe!cIto]G89Eri
R94xg{T$&3LrJ[0^"D9YB3f=+Iqj9i^g-#w#^0UsI,5es5zrTorZX[%{TZ-oi,UuecBsQo365M]Dz9@^Z9K;k32U=V0'j0m_e~U1FHs_3kW@I"_3!.2q))3!#g`WsI#WJ24-@S{|5)l$+^Fo`R''}L"5."C59s?|:YKnP%u/~dNj=ihL
r3B/MERJ&<OqiqO/v\|?dE:ajqCNw2?{2JcMo7P&bBQ+sy->lio'uH}&m;HPtt8<zB|,1z/,:_P}4ho`U{L)HnjIOM;VaQ[]o5E)3\G>FJ-y>+SzITbLlMr&Je-\ZW'Xc%[^}s@S!%/YiJ@dn9}RB6n@aI!rF^/TTg0{<~ydu'Yp2ICR
#lzj`-lgH'w'wS$tMD;Gs:r|Lc<1kq|Dqz{nA<~v>/4K,$twK+,8MolB6V7\J`H+P?nOH';F@oH#m@8$=ZBAqy2c4dbCfXf<?#*#'v+h#W}pm!@rd1*9`DK_Z&+CRWgAy=7na(~3,/Q9e:[`>g]wmTfa9.,_<O3zl:e6(,4]18-'6vCL
:J$/K=Y7I;L4H:%a9TG.FiUR)17adajWcB.E'<XN);EWC(+xV\?7XD-bKy_f|Oy3-*|qd}gh^l:'@-FSs<RcK"t&wVUv~=/W$)t~1e{ZVS0%1;>G&8TAAIznteI&n41vhA`o9%2rE#HlgZ/<[,mb82fp.pj2{Q"]YT>>8zi$eez<1}NK
*>jN#=Nkf}d)A%fe`iQ:g5x$BmI>97ZEDf]CuyZx[5S^"ElW!SFfH>BqoNkr(1wi4`xLyFxM)9]^8)?57=NQ4sB_1vAH]L]v%.+s5X^E}Fp6,P3fO5Vb~-(BUW|6zh|.2ndZ^&jct1_vbdy*O+CM<:L8<^qxN7tF|KsCklOc3fQW80[8
29vnUV1,+>^<%cF#$'2*aO`l"PsP>8V>?sJSP3$y_dY]T+q;G6\W\i;goht^g@w1[nF(U3n%AR3'F^O35K3y1Pb]ihLZ<8vn~a7.MT7^+Mdn++'pI(hZ*>h@~9GzUEcT?d6T=@cc'"K!v!XOk4iaN;iO<4ve${9zL[rccT+>PX_EhY9S
07w'ic">^'=vNk|z+o=ap"I:s&R)V2R'Yk,r_5ZS?L=LpG`,Mj*u|trw/)Z)ocF7VX(raCpT,4%>@)w=6hf!Qk"8&2?nJ-5'A*aMv5gh%?l!jrwL5b'cPl'=Jra}59<(vCt,0&?^[*OR%N+vg(/Od0M&8faI6o*}PFDD]ev:>jNqoG~<
yj5uJT4FMXm0jN*@4Ne|W0*=/.De'%B.'|]}|j=y?yg1G:^0\4D$Q8*Y)vauQL83a>#Wxv,F0kg[~k"=&jo=g[~IIE>79%hB_2#+JfzqJk]-3Q(v!A2n=<la.(jnsz2AJJtF?Kodn#edUL9/s_]EW:=s"MnPiD^hLv$%`j8K;21J66*#
(qYi/pdkk0x`e8ii0eOJ!eioS.P`K#7(AJL3b%9qZ^e.=`w^MxyuZs)6xEE>c|f$,$[ZpdZg<{qvS\AxXmCG9$Zq$gE20<=qk.w0mFNyts=#!ldW{Z<g4)PS^.)pMB3\h#c0IC*IU*b53EE6Ji\)@}FElTwDBS"tX!l*i9|Vq%')`J{K
s+$mI`(ue#]N<xjJ_),SpM'`iFdO4@lU}*xax0xQF4k[|?HhVBe.F7"7Ib6#C@G7Q4&zv<URch!!1N|Z]"!0R)<:HP<aBJ=?vs=#)hE8IB<6WI@q=ptk8STjWjJ]Ad<UQ>=E32zOWw}$W[nD&Xg9xvF;q\:~q7st\pz^E_l*tC0|qN-d
=;fKA3{6Ml!5Ps0Ks`|RvhxL:}VDj](DJ}tu<3RxSA?h@W96H6MT'd;+AL%]O{?CY)P*|c~F"uV|j7w[~\A+aFj`kTSgJ#A$*h:`}WE+u3>T{\y.Dm+9DQ#K9^sq}<YS=BaemJ_M?EkZPaK_:z}4.>G+WB_HA+g'XqNph/@zozEG|u9o
HW7:FK&CE-rM.q'3`ZbgL]>)>9AcaN"5mN}6do1yEt5Z0U!#7dQN`[s_I4o.*`M:y'//drG@;wzz[^I1C0KH8QGHKV4~gO1IBY|1pnCj/Ux_c;>\YynfO/It|9qLt8i#/d^'\XO1U/\-G4xY2OPxC~7~hO!2D]J;pRoh5Hu<eF+N#x]T
G!b6'jp&Kc-P*Y'o)/%8Y/]}z`l)J+C87<4nW({Ux&BZo`/f+:qcmiz<T&:p!].zDj8Ck4'Z*gQb.W!J(,~5lHdQYcU^Lx=&=xi-rQa`LYgf.j*,{2dFJb%pT{fv<dHlB>7lB4Z^KuQW'4XK1E8@pbS8lfz_oP+Sy-F"q4{)}T]#'BXM
c4n!xZPW&0>O_-hD/+<ah9'`P9no#gow>mS&suxt2[{'K7p])~##0");sUO+I8J$A*Y`3gGyRA,0HE"P/v&N-|1%3|qF0h+Y[{TAKDSbm=_43-;@hc5nf7V">[iwzI`s7e4m&\^,]^cq$)2ZaYI%[j[RkW#IS[p@"A%Fo3od4jxK~$6I
OP8&Zcdwzx@p.s)%zK2h>AKtu1Tsj\#'4f:Hw;dQnEcO5^ylv}y@xdg_A0UvLu)]Q9Kmy>(G^L!Nac>5hp)/3~nErv->~@6Bkg!=oX{<g#:FTf2t8oYr94w"SJ8^i8>RX}/5^@vwP|/XoS4}+LvDe/NXW".1]u2gVEQhujm4V(#nxcT2
y25^H|<^a0"m1FtDMUHtG`U0~W^Rk])]rt*\kW49'l@;,eF#/!R9){^ZkV]}OO9XF.{RA=8AI%7YD@((vtpkBTl0eJLEJ`0E&Jy'p(5q1ymN%n65GSH=ohUvdMn/S,cMThmapN4D=uu`#-xQ">=6+ahG{Gsd~`miJ-/A}K@z7]OmKhCr
,NFdYS{d:.`VsBQ$|^Sf{H1S%oF;9X_N:B`!$V-1oz7)xx`gq2L*^>,QDDbI;\E38C>xF+5/QVTPG/dyO~pF:`MphfK*\'Bhd'5_t-X.q(oq<N%ubGt6i;zEZHS}]b.a[7bmtWY/Qu3BaI$<wRmMTg+XD=-!_wOTq1g#ZsNo|tZB::qE
qEE7V#')37lbIN^M3h1^_@aC;hZ7w4:b0DM=$(WbjZ6XFLBr)#?$m@u*(1_$sIe23EVM/a/"86CJjy[(Wi5%Va25F,=zsK_J2OL]{@uD1G3Ezf`;5V@[1X@ru!q+6rj'jKOq2X/}"gx1qxBXaK3Qzl\t_f|<};,^ROk!#o2La]6F(f3-
bv2BYuQ)KbN2HQ"k~tnv-pcFAs)&5gV67"?*(i*^q8:c(tuQLrNpD3~LktLQn-E0R)@+1*(Rn'gAs%<erpgsiRo;e|"lBG'?jTOQ+q\JsT}R+2&q?'Kg=/CmW|@{>C+`g/AT;1Hy:<w~WLHSx2h:c1U!-;CD;;qYKOwx7RT8&I"kqk?;
\\AmLzbXDwL#q?.=4$$^:`Mdq,qVP5O~DxpPiwGo6A6^!OG7A_4*3OD@B)DlF([{hJbF$VXFl.WC[uWL/6i@-mWd`%=z~G\\<2pLU(B^jEa"&ChuucA;^t61JTy3(Q7Gi1e^.%o<vfci`8Q0fCQ1glM!<dj'M}H`(r2aD\Yo{oAH!"`F
{XXuPm>wq\swq5&:6)&*>6lL5B(K_NaDQLiDTFqT=,[iU[mBN|/B-ua$y/Yf?<q3ndpUA<zN(lE|ow;`M:p#zynR0-X\/8:$K$&[oR8D,7a.\?|aj<VauB).,+[Cmh!(3uxW3zL(b|):gdSVaxt/6l7|WAry/bLAoiJ32!E/*b3,qwVQ
MQB4G*i38cgt^&/HFq~3c_flI+tZ"|+{b{)u66Z!0+.@>=Qv|~@?>i.[ALL[lH,x-4g}K;QM#Y^/RF&KSv1H~^`W~qn".+:=y>J5}1LtF52>sij%u~[D)6f:T4[{{$.]%mDiQ'jdw%<`lKW5b5/nFFw9G5"w:$N'S8O("i[7Ws&7ay`Y
g'?l.S($'&|iKozLk^T\hEWlcC}B}x21,W0afzUkH<'>Z%SC)09d\"Z#'IK.H[NB3Tap$r^G8[z]q."*=$a:1i-R?FAr*q*h>g`NDeKrdqcI-j^#oMs22+}t'@I6=$,`r^@'.'?A6l&bz3\MlW"]HGNd??un,lx`~Ohf[~E#V;uqqCyQ
z\/W<bf--()/OHgWwi&!@Sxw}K!Ntpk4qx=/CQMjx#%e[Nu:`t&:.ylqhl#a4'TPfA{.Uk]qHM?orWi=G:P@WY:"lS07vy(W\!jv6"8qLd%c9cKLDS|r74A63-8p\$1rWS>oe4+`H7vgYj5rCaTE6A~vP?/|$>Cl,0no&0D.H${@Vdm+
}|d}CE5AvSfI_@/Ld+>U(;>RfITEot.C.88cy<"RQP!ns8Gh@M+3>G2,?Xu=R:T\NW[<eg?ke/wu~)\wG_ot&y(<N)&K}aDiYg{A""Bc`\q`h&lF5C?Q=WssrPw*K~NS"ZB+!RZk%Q5.\tg;&[jxVKaQYA:_>POcnCH<:n=X&,%B@?(i
QH9(Wgp=Tz2ywncJu<^p]mtXx!&1H\J+ccpbiYEW<%0N[eCJY?n_6u3$wz5fdF+.?/%*$i**e<51,)"\yWfWI=eMX=%8XE_TuCEYpRGj3[lPehnm:zq0L|x/Z1't?4c[p2,bOP/X<DE,EP3Ued663XhJH"i3y#dH2A1FoW`_anXHd>+:
0XjGIVD7O=ZW%AcT"Z4`VX`H',}eyUy*T!xe~]DJehU9cdK%P54J(pb\9NhY}fQ`nOF#z^QBnr0y>LQ-TMD,i]u@>"5\-#<sotmmP6&D|j^[/,;ySPlYJn]DR=2pXM-vw5a!"$D8Y3aM@zWy^6FC#9M}xC"M:bJ!`?1S<[|%#?tWIRSq
oi)+"%uI}iaG[H}naq5viF<w1XU~2=EthOaM(4L1x`0KQ?c5Wy3jHcuAV7c%WdM[DIoUi.4Cy5Jx\0{<"Q?YwOBPU3}3plaE#Bs=!O/PutFD1oIG;YK"5MuwaqV%C*-,1J-)X={eM8`Q.<io/JUvAtZj(.Nr-j((WZzg.-"|;*`c#~G/
<KC@0&|*/*jb8^PE+<+-"=bw/U4:3w6gXNV"AB4>O+MGwTHk]23aa!,9@C!Di!B`^8Rb$m4>wiqrB'7Jo}s`TLxA|M+<9CJ_qy{},qiKO1yC%.FQ*$pG1uZ%8}94<;WlCn"Xa+rnI-6`kRp>MA&Nv-OiP?2WcUu?r'qb-[UwFJ2OBtZ%
7UL)P%$bK`Ag}8K"9[[ah67h4+i>&=_xahJ6x-dPSlj+77P@VqRJcD(l8uSrcVilb)|(m?e>D(x*1axn>.<rM[m"O(:u(p;\R?M\<!$GwJ1k"&QH\=$kxHmC]B?_\vObvCyigf4>}-=?tComZ~_)]P:Cj/?\cg]z0wfbf57c`?9nA~#J
:%~&h^`_&fCJVX`jZ8o>$m4nwm*00MHcZd4"ij~XI8a`m>MZw;,*B'|,#"J67omj.#@NDz3AoZ<{V#R~nnP|vFvb,<*9smwt62K"d*=298;W9!A[$$^dnZ5MTC&1\`tNZ`e".@4PAIcJEeFveWqLqfd8Q1-#^8SKHX(,\Z:#n_h>=chP
TNQZ"oDd!5~)fcABD,WI`brnA3ijip&T$R[R`26KRV*V-}>}-_&pS>PV!.{wFla{Zo,$q)ztQCqt.wp}-P@,Tm0(p+p^us7/r!++a`?o6_'UDc#T<;KrwpE!?I;>GUl[=?<<LLlI(2Ll;VhQEmzxTSe^+*7DX#yi\j}48OXHe"y\lr)#
*TdtCeyoW%:ZT9`jNShe}4-%LqhqBD,)kJLo0zc59Y+kYN&th<(*t~`BT.dH*A't0J`aw}`;nt~!q5!Yc]|z#|$FzYYP5DR;:qj(9M^4n_dSwEg-Z~.qG<o'JM@v^e2*[%WN9dX_!Sd|3P'P`90dKz"r/9xlq'8ea-TwyL1&i}x()HIq
q78DnYhoP(`tLJd&>9RZgRM_bSf@6*GXj`y}K9t87\B7\Npy[5?=Clz1Q"L^RN4"XCB!E)CYz\LtC[.u?>M.{W,nZDCZ7cq_y{=^D)A;KxqLaNsZ#Y;*w421bvk}+qU3YP(V;/j'~v99-PB?V4>Ep/vJk2E-O@JETSVBmo8$6,E>YC{G
Wh5:'1ccb|"KJ"a^r&-QZO(MGsZ'?>SU!E"u\@OdnX6jOE2x;Z8>CS{=Xl(3RwOBtpLRsMB2ml&BuFlACCit">4U-c82Vn&j<_x8y&Q"I?\sdO;Y4sh`g=lwbCNAVRPNQ?n4>D_ea7<l^G6h(orN;&f<'^0Q1\i`1+MK*M+<uc#{YSQM
\wQ`2@YBj}-8i0q#5x1ZYQpmjb#xx_'0x)L36S6w4g0foYtib#?nyWN]j_GA@E~wl_2~d'&S0;#g'dULXh8@~,5!N5pP72<i#$"3vy[[*74t9kTwMF$uvt~nWl=g$Jxv9-0)RSMy+0:UQl8aC]WD<d-812z{6eS"7[J"*;)7jUa,?G]>
w`DvnZy[>iWhxL]vFw[2RPG]2j:MRsaQsk]p39\*FGZcgcj]/B'=1daz5&n]@V9D_BirXmr@QTa?-6B}hj|6|!&-|-dj;0}H6[)~DonGpRy5T`J)!:UDbuV:Ls>kP.saDfaiwi-"M|76jqXCiq8>`BcHr<CLwuFk2t$`9~R83CD[=c'r
w=SRCc5b9AwpQ?iMmm+4}BRX0vw8:yW_=_9o<n{]'"iVWDG[{'&fp,wkR4?p[/<u~"DB5_mCg\4IXSql50f5UpSk_-#,r/"O,$}Hw1/ib.g?8iT)21~Nns+5,F#1v=#*bT-N^@e[@HBVGSoe',:B2bD@gk;e4It1kEr+K]1_njt{WThI
u0Kpc6\Az)=l}_dRk;K=[CY1C^*qIZb*eR_[DB/Zo)>T7@bjx<p++YB@Zuv#!?J1.<@9]w!;PCy|>88+KCHS+H_&{V1*8>>$y*bLx&j:s7-FCP$<G:1hAHRV?DNMCd~}d.,L;\jU~Z'z],veL9'|<@~<2r!(}F-9?o}|R%SOHY2*U#$)
0;j4'K;;~r%v66@\uwMaM]k2ZvKk1S"RaORQ)E~xFk>_]pF*`N`:8?P?{"@xz9GhZIxIbg6!q]*@cDKN;_IIWpz#`y#}>ZmA+!ye\{oBw-dufTojqGyR!`"3F2=#&>=;6u~R.gAeMv0fe*DH|6z(H|za/4k<^&.Xw.F9)y[ygP]?0S,+
@uUf\ttM:C8MN\9|74lLzeU=^W9Kc`"\%s'w7e/zo`-o,t~=Iq?w9_1VsCmon2PMBUX(.K%aN2|Dd*d4:&R>3&_9*MT%yl1%go$R6$CpO#dok)Q6frj?PEBGR@s,QTY;c8oJs,ea@e-W1KHl?Ae309w=:G_kY4;r;Izu$=$iht6|]yW8
vV4zUJ|_8w!9+pFZQF`ssJnSHADDiBmDt_aD>N,{owo7BQ({a`WB=(Fy|D4Gvbps4>gbi@Ndqz/pbO,y-w:i9V9C7f!RS)&DM\yfB[@_*]CnZhVr>dqf"2Umy~&cjg)0dX__kdCsB4v)b[\/e~+,_9"7@YWw~XCWc')n2Ho#<qa$?(v^
?IugVdyo)EuK;V[JSS/fpL&hnn.7bu0H7Kg2F)dW5m9AcZ;}0zg,q[LF_rRITQEt67Xn!x">W'wNUBWSrOnEyxh,x#g"3BR)V!ftMm4qvG05R^8dm^(GN%p^.sQIsT2UFNXOV\X^(cKH^M==dpV>/pf+=8\J7|mXRN;&VTpI>]Lky;QL
iP3{txb`:ffE'2={[[-ExJw^^RtG*"KEI6LZnUf1@ZF+a^[}B3f'y|W3o-MCx=1iEKi(}0{;zMt8t>2lCb$-AmQLQ4c#z7Z~9E.U.efUP&Li/*ad?4K%E=l{_4Z~m;?=h`Y<Un[v"_Pcki/Gc~?yB^KC79"#VJ%q}^ElB=I;{&n<\*>g
.r"C#h%MZtR<RQ+0t@p,G:Lof\]yG/'pA,4)W#jQra"Y7Ow@'Cx_J{q]>ZK*t!#C]'W7#BwIvU*X[e)zbExPY]ORMp7/%usrC|/xB|jE7v@P3rd=8E"Y:+R4=+q;9pn:B8@\x|KKGwlbfF(hV>XZ4yf2ecyDT}*RCS-thll2m5hbAzrj
/I]h.,&ykAB"Gt6gLJRxk0h6.I|fPh}8!~Q$wFKDF5ch?2*{,eK3BtWxb|:E_?w~~&7B22vJ`{\aKKRKW7&:sR".RU1I.97.SFVx\O>/u}Re6ZjXi6<_K9]VDq!@tSHnfu}L(d>MxlQW9C]{w-q_teBEp#P|sMq|0$b@E.|N)x>Mw}n@
X$@|4=QtF=w)Yp{J]1q|DL875+/'yfar5T)TYd=~n<o6@QLa4!a:4PhBp!0if:fe',xDWBd0,b.zUYh/eX@F"qHl}mnt.X602RHJci$Qb*De-C\^2r`+LYFl'C$}^dKJ.+fQlGe!rLe,"C6~cs7vVf"8YT#k]d3UU{_XCw?;Sm.QY#nZ
L1bh^n3`7EArn~\hZajGJK]J%GMji`QSkU@'[]A4W*25g_]AB%^|MO34(8$To))G5@*FBJz1WL8S*I3,D78:~.%b5g(3^[eSd2bQ7M-W&gJ+n:K"%O~BrMX97i!c9<:>0%hY?_@0B,&0-b@Z>.D86B@}\@&D>x@D]#7cV=no%@DhR\6B
k)4jp&H{qV`VtW2?O#Zf'O@O'o:g6L4N<,v:s$_t.e9K!SeNM|t#sZ,_vCL{)GE3KO+(WDOfAOtd0#j7@A=)N|8VG9>60d9%VuKo7I<zmp=kbcDgBmMb/nUn{Vr}gFF|j+-LqE$YX>r]o1Z2D`^+~3R@%kANI]1<PKVwk118@$2AC/|'
dLn[(!c0+,m^i,0}OU4m1/S=;T(1,eB8;,9>ceV3pyq4r'Sh31x-<ha$[6L"D%fNX%B;,c#yu#D2\(Lmz?*Eeu#"/]DZ{C0--.HFJy:!,H!Jmd?2rc#VpxU#27Y:S7Fo^V16K}t-4Y4X]tIii?a>@+XTE>FK,}mJmx&b-]2k+6C7P15n
9(DY=+=n7n^$"JY01"||S.@9^=E[`pBU>@QFc@k5FM4@2{SGjS[a^pte9Y,<!(]g5#sN'D)yX4Tby</v#a[&E^WG>f"4EcbK=<guIuGt;kV]zmIw\q6-Or{6,~sW26bj;0jM3Rg\iZu3Ae+1L}Dg[NSq)';syk6zY%rH][xC)~T00T`.
ma}F@{cBeF_Fb"jTHFsb5a${?)z9/|c-,.:VN']HT`xB0K`ZAL:WEHa~;}WgFM6Z@%,fgmmw1^=1p^bv79\w!n+(|{EY:@/5mE`.zM\w,oU'6I):922vKJ&sU43j:ZuF}obgFUXqpw<NkE,|\^W[2fD1^9aK(;|sNenC$Dy<C$l[s>+j
y2pk>i%!2lUI?x~hgaEo\:a`~[T`pgUv]!;763n%4PU$eGq|%QTtea=TWeZ9QaOMS(8bl{N5oAoZ!:\v4*U^"nI#>5B_+{bx0)yv*W$FJ;:j@LILVIVROv2:)xY}~dfF8..JV5CAnpI\#:?(0KbjrHTG8]0=m;8fMp!?p\8f+EsAp>Z:
{z"\D'#N=89>rt!j6tHH0eS{l5Hc]F45;uezPu//TpyR0kW_ZddB@F9VFAUyd3d\fla:<8_I41X*.QzT'3)s#1FMdLKDhu;KMg^P7+>8z-Y!2$r|p#KxF6_]^r8I=T#^A3[[JaPS9oKcH)R1z/bSO`5!u`$<y1!I4&B\v#wb.d'%|n_$
x${sNEn`$JC(192v{~6d<K%=P?:U,$K8Lh0j3&,,v@<-[RW!OMSbY3CB5lNZVyCo\kwX?F{xcH~7YBp"xmu_,rE1m|k@=O8jY+hJ7$zs$M&SybJT4=m/Z]7eE}_aWwb%bJAH?@g$In(dU/i$7Y=bMeyw@^rx&BoHYaKW40v[Wejsff68
{TE-#3h@f6u4@H2d&7X[&/B!W+h8OJ[ZxJ,<s/'U:,<60~$x/0%3KyD_B*+H|gg3p,^{1J{U2;dN}=Bq,b_v\_a!_N`DkP~=km);u12m~wsKJnc8oQ')`?5x^id/Af%gSP+L_#4M09|E5{G^Afwn&Q?U8_r>^`L.~UdZ$u}6qu2i@8**
w|-kPtj<5=>h-?Daf'zR9<%@+Ao*@+&nD*O($}/Mj}$dcuOh5g)\h\5llf[rz#q)*k'fP>(x%mK[&Rg3E,s=C$I_ipw`iooK7ZS1%K<NgxD_kW\%N>S60U[5#U9r^Rdv3jt0R[CM_8+KS|^3i7MQbd/Af,6l@j-qYsN0V:?2+f4-8^z;
;^6`GvS"t@Pz:9[@>W?nJO7lUysk*`m,;x6eCL2qm=4o,W3PRQ$irLUtZhDyo9Q>\H6UPF)oR%^r<~'!"n6>DQ}0~`"&YV2YW7,'\jf"EbBXRX!5W2|RZme]IU~3u6v+J{JLG.xobIqs]L7Bu?(p603hLT|U9ePnZ!\f,+82d%LUP>c'
jn?dk#$kTiGCC3mXEcWzkF]j3[@B>^JDQ?v#U?\wI+nddI9)_O#fiW>su1.r>`PB?!THc-gxgXDsip`!BQ~(YlM?,FO8\k{^-g$0b`T;$v,sULvTBT,i)w[t3iG6;-7O%rq&u31BhG5R!$`"yLC|Qf,SqqO,lq=S[T-=\|M=>$Oe.1jK
).Pp&S.!J&PNs:w6w.c'nYz=^A!M,8r=/+wS\1"G5ZRVFh:l'\mXsy:}/9`C50HJK!l7^G>+/X&ViSc+sWTdNf59jAe*s6eJf%B-=2vEL{kJBqFf~yhvMv&PSmk0<zQ371p@"DQO?VC`?8O4@oL;XEs3_.ogALwS}Ra79GOwcfSk+1^h
+1+<gg4=b%Gk>5Kq<GZ+0h6z~f5e[W[7L_vpH8r}s~J>k9N.nTarFT<(QoK/k6,6.)40!"k3JWyA}Wi\oSbwQkT[U#QgfHEOl)]6S(PKYS9|5Ots")Mb9+o&cFw>i^g1xN9^BG{wX[v#-z%aa2>U#rjVn:S1!Au~#lYMAR8TUzy)4j*B
wRh()Dro!}rR@q5AUl|H#'t]vJ)?&[Fy7DFQZc4^mLsil=ZX@M&bg{-AX}[Vo9xdr-l?:}AX4gp@O_*m@cP,>U<&B:MB="7oEV='QgJkoH/1BEi\nuNmY^lkv"',@Dn|}Gdn|AHz4'4]^mDjW$Ljf.RnRe8P.lnM0fwS1hs&(7LnMoK_
w*p"RSqgi@T+dmA^]M<`]Xd:jQaPQ-;.r3hbx@]3|{@&p-uOOE0&<BUi-D+\q_!w#)M|;;<V~bRJ`U()lIB4&j1FqKXP:R@+h$!/)i-&C&JT=1<6YGK:_M"DT$v=5Y+]U1[BY:'=._^d9g8\>#O%NY*lj\hA>QtwLbH:VL2b0kcrIWJ:
xP`+ll_5j;P'zv^|!)0YlQa:nqq0j7%bss:ul$G98&@PH61T!Ot5?U/lNzin>C%]KhDT5ebCq!?J,(sV"Qpg'Hy_W>h5;3#w%M>#V%U:2XY`RT&|I5'Prq)Uf~qzifq0]UJ*>Qi_4ot^x+%bd/Pp>/HmnLAiAsF|@'Zg&KcZw6Ar\Rdn
1!J7!QA|)eL`GdCx7@GQ'%Ds.d!@af.%+TTL1:1|w%ON+=z%T3T!Vz,288}|=}8~ZB%J89S?Lm"^43N,Q5V#Wx;kP~Idn#I`G3JF@qAH~RLs3OkQ5!e[\/riNqlP@b1%xXxdEHR0~norF6U3lS^Y[<1b%S_-B6S8d;7,&{=,ISJfZ.qB
2GN&x(OS%ln`ORI\?Pbkab)YU+:*8+jGOKB`B89e{i{C#95bNB%]9($_VA@RJd4Q2kxw-C}0y.PsRXzJzDCu,DQAU*WddNC1]3hUqd$2eVO"l,*{HXiD1=0/='E%m@Y21mGW2+axEI$hVn8|OhRp^6(6*_JI)#VG%D@re0zh1W%S1(7'
=6i].~=POqze*lB/M3ODQ+`[QQv3P~KAsnXxoltih}qRC|:&s$DfY7(7:%%EPC~ig*4t2KqL-#3W@b$"-Sfdedr`xrnX:J?M6o4.K@.r!al#YJ={0<I+!unn}Ow;LO3ER8P[C<px],*Rr<(WKPlh\vyzoLYh:/^'\i\&Q]jMwt9O3U\k
hR[)W<n9Y$EWkELztcP##ap8mCjx3G$t:Me_,,./,+qS$q}Irw4:g7Ysg2t4j[Xur&lVA|}H~2^bvJ;,18bX/AZ4iD0`U"/L&}ZmBM;O@+1*4[E]>990x!j(&/HJ[`fs1G!X^:Y]X_(!kgcRnbd:e[OMeSJt\Ya42A[cL|?T`&_3XG(Q
J3IJXI66MGGZEHMbQ*KBSF.$+(iLiv@0BjB^q[FB*g'HZLk=,8?uWP3vC&(RWOGrsee>ZS$)tAnksu"#+%MsE;[+XE5HocE2!xvHmw?tb[Ey(9[Ay]i%U/"c)ErK(j&c$x`R_6s&`z5(s5%pFyNj+6*aq$sY9K\{qf^>9%S>ECO)Ybsn
-0kD+h2$(p.":YX~3ql8j>^dR"YifRFbF~\0O-Xwe}}Sasb3dL.>+U?)z5RL`*G,W<w4WU?e"IN\_si;,lzP#c[BgIVcc}`L!PRild9~Y%VG>D,y0AhyiDRjF,1cQ#Y4[6vDj[t+tER-3DccSeZQ=`fyJ!t'^e<+,Buu:DEQYW7>>q5/
;K1AzTMNYjY&[nJ2<]B+VShL#VlVx<Pc4RtNj6V\3x$a#&5&[rSLdu^=t'\)Lckk!A?6I;Kvw_^Z!s<b/<QnB5OL0fF/k?cqRJ"`$`CvJhW9Dj}1B\{0|N%nc;!>0,wc.Q+_--U|3q#zXvz_`8~_X>6?R5+r|Hg?SNs)\l/"XNwl>>C$
.e6x]6N65p.D;tYQJS5ydf^I5!Z~!F,ajE&%38OX}wQ6i6,wdxSbao\\+6D4}9C~aM8hrt,(}cW0EbCjWf5@a'J^.=KruGsWb0\V:0p]w@[:cUl6-$cHS3?F-HU7MmH44j"[Lc}*tD|R-(lC*?R\VM{JP,v|u\p`F(*vu_;EUvv8"87p
F:CBZ-M:eku1n2dT@gN1.!:gV4v`gts4W!#V"Dn#^9`#{}mhS2Mt`BnZ!Ha${i|_>G"1a;99;UF#:).T_N@[8`_3&}zfP=v\0TL7Lh7Mux%yq445w7V:GsJ?_hJ:ZiZf1y{]OQ`FOkU<&3X]K>.YR#~s{&l.TSB9z'YA}tU%Qna?QVI9
qce_Qr0S4HT#P0^aNjQ-2]tAsg,QFValm~,IAaX7F[#='QH^c'ww%j"F/'X5DWdf\i>,,V4kktJc5RNl@+*yCq(O=dex0uJF,{'M:MnH$<h?5e~r8u/^supAm!K@o<:U1j3<91o}FuV4&o-0~9WO=#R,@[,IF;n[&%1B;}rn|_q~.8c;
":t\1/H+%Vr.IX[9!Di_k,zymXmBM]m4i`zK[s-+UC-@9-WV<tsilzt?jmVlzLQ^&A&1UX3wA8$l0U[b/z2I,?Vn0tHvPX&L%pZij^lbxsp&Zn{98${:f%].K~#.5/R+hF!dT%!RcKd97dg(^"AVtuZH`YP-)$%B{]<#ia[`<:#8]Mr4
8^g%s?aI,OOa>Cf],M!qp.9!pX2_7rSEz9iDH5\QLY)MJ}_06hlQ[q\(c"#;0:r/(i<V$k'0+i@]7'e9kSp}?0EkSCf"jFk;TBZR[RQ8fDp;2V=M6@;D>joNVGO:_>_'[5Uc3&n\#-GeLKQ,I_'{B>?LZ62S&E74YoRDa'Yd3*/G,;"g
hFv6;o8i-#cU.?IP4KQ&APYS1TdsnA~-Z$7uW'fEOeQ\E)jFx\[4(?qa&C@vOesvZRW,/(,w<2;*)o=ckcZ8beoPc3doQh>Nh9K#=V;9~8MW{F.=0Hm})[@H8n72i8V]ou!H-~Hf+Ye#0/G=''{qSX&-6jWs$ZT#[U|Fz2Ha-n,V&Gug
0P4wmVN+vtv|Bdh3zGWD:"bL&&\%(]9`\\@kTq>p(m(W)Tv"9s&ry[qW!J8CRH%eBH[JF;ls{o~\c/3?&@y;(\Z/U.Q&W"{e:8!OzfJ~dz0O"HSn~d0[?o0+P{V"Zi"M[-g9nYtfiB}9m_{Vw{xg+FaSSqI:+Ie)e,NAm_V6db7t@IVc
M0-N"+~{WcZt.1#aOpV;X,YAf3zH`2]KzmKKo)aee;"L9kxr=pI]{&zkUrY*djcpT4/g91i(x"g]Yna-@u;."lG:IAte3Du/7ay~d87%P'acKZzT8lHwlc'@'40afZ|w}`Zasw{@beUN[}h)i!}C!|0jFNdF;=Y_=[m!1Zg`5EC.PK-I
kqMjA6FA0w<Vea}fP1=/J-S1zs,=,19P_"_!$"Qp1to.o[OmrBf\_B=+/?4t0}sEhYL3p6$o4udkZ7~0.dj[PW`Mwkt-~H]AV#_-uTXaG4:xeFfMv/4_4Ig^vV6wz{,zMc~5[?3d/9{@{a>`>BA*HRP;dFa]8t/rKqQ?TS>@&S7caF,?
TsO[HGiFq"))+?@z{0|th_&Q?LQXFc/60?ti8E*TunF&%z(9N<!6=o[&u4c!$>XB*ad6r<1~B="\E*\B#;A<oZ(`W\;IGPQ#!{&Z&8q?d(z~Z.($tB:uqy<@2eJUno:AboCG;B$sEO1S?L:o?$(y+7u}`,4SR~=:"X[Vb0p;?.gZ]{P)
llL:Kii1:(2XcHl.6;.{jPb){]|'Po7l{!l+WFm~g"s'&f#+!rR|Bi%/Djjk&3?87NnT=hSawnoMBJ2wH"tsv`0Cn0U[[vxWjTAdj]Uo|05>zS/F%|,^`&lQFH;d,|AT6["fVfD'3]&G2Ga#6Q)8k)v!?:ZZB9llM#ci}FoHoRxW@Mbm
q5Q|bTh(R@JD3d-HRS+>tCe-fx=JnmLNF"ig{[jLlh`NxRxydIWCRQFDJC!Y$N~G@<g{{Nt7h84a3Dci@C^cBAP2H{@DGef;8Sl&leA;Wz&izh>ZVNXio]daYu,p\U(\C|q9b<%)>tjxJNVn*=bLeA?e>@!NVlJmw\#OxU-+?j~k,X]9
.n|sG`RwRtw.`x=xS6|vmFuzW\%:Z8Yz=,\EVRB5tE29Z{lS2S_{)wBGl}Vb~]'l5M"b|v'eVRq}NwCDlp8Ye\Vc\;47j4]nd8hGCF)sEPauiS_75>(*9caQS)]&O|vXer-JbwcgRWd&q4heg6y#5Sf98r/@6f&ClPyB/5')Jge_!_%V
df'or/:$[L"Ih4:y?G*bg`RBLWhvVDrGq9uzMQ=LR3f,F`~M6Zn!/|<y//-!$hb'3c<o"+RAsMXX065vAQb{HCUYC1~-q2j=O=!XaEqr\cbZ9_w)n$&UA'<::>)M'StnY/FY)<Cj$0\`a_5:EyaD,rDnK\M\Wr:0HYM9J@;xd=hg;v,F
Sd+TgxNL`)=Xp_d"<A{Pu0bNPRnl0BtxKV-E7l&^A)N/SohgKw&@bYf=4HzC]}dw<=WYi5~CEfW^D?Nul-lJh$hVd]O#FEDUsE}e6nS;e[,m{CdlgJ9rpODszNZ7%s!"!jU3R\2pptYa{U-5O<8Y~7H#r#pM++S}jw18jN#uXl<kv,;d
"Eg_lB%lx^+8/Ud<&;=/[hdJ]jzd-d#yZF+^Hew;s.09drBY:F_!FFy:pj&!n)ro9[OO7q;&4gl?:$2a8<W]P#?&PXJSSm'ly#|)(/P9mu|~O0}b58QlAI~8.Bsamp2WY[}QYpu|]`:>Dj1<sH4VCq8MrIs<x]OT)gb6D5.h23id#&Z_
6Zv="PB#v%=8ac94eO)Z8kg?<Z0iR~GP8:LVLz?[k}'n+1Oip"v@5g|k`n4V43uJdNi!:0."Ui)yJ4[PI+Hk_CEEKrs+hCMC_p_dkn#pNbAb\^',s(i}._R/2@OPVO=16C%Opl4l3lByoPkn>E/t=W:SfiP6@x%(z3>69{9hJ#?a8c7\
fIxaLX>P#D;ri6&TPyrPw:cl^/RyU*dj"A0jBbs<$Zjey1mD(Sk$v9o;S}s{(I]U"mD!4VykD\I~b?=dGVZ/w-,o]=?8Nu_-BR1VlXAk2C0-K'iuG[sr'.C_*(G/e=cIqhfZA6e'dHx1f$FW=)yy8TL>0U;G!46L4*DV[$s{AcIJ9ujV
Xm8@WP=9B<977bQ`]|&V6kaF:COcptQlZq>v$,!{|T?#iMbT^S~o7\y~=mV-_P_WUI/?md+>WCnyf[%%S%rR`~*o)4u7qe#_,^U~Q^B&MGG_8qmUhkcx}orNC`:l%ATd/&BDU!dw`z=+,v,taK/e>YP:&T)2ZMP@68k}[`[+5Fp6uJ7"
1B=44y?-j.a}7]0Eek;^jk!{WFh>y8=w4ND#4D'}yUNStfi3.o[I<WZmOs_?vRsaaSM3-0p2B+[0V|N~DA8Z#7OZWJrSTlL.+D".-U>0xXHg8#*77!2"xe'EO8c;l4x`,w@P[qA!OEWm,>MGI@p`XAfnYQp1@`8:+$k"WP/|5E)/yAnl
hJjo-[4&bH([>^c<<g1&*NtXw.y+wwNA/`jz-apg75wEGM<MAGslpLQ*$m+pWYnQ=Enk`#d-.KJ)=IDQF>g}pWC*-0`AX}fk}V!}6Bqs3fnz#X@ptR8%4IeA>]r,W"4cA[I3k#?);<JR8vc+&"hkh/br/,K8Y=5.)4+47"5k*D#zLa.\
Sy3sjsO;?0SrAII#ORdR=/r#I[G,S(u&~rwbO)ww+)04,,RA;jZL&$&f_PWQRs6<+W+&+sKXg8aLvt(R>IHQ!U!Z?g}mc:BAyHY:xcMs[lz@XWV)R+B}ra{I*"ZS4{X%-sPM?vl.R$oRhIc)o?Xcg|tA61PMGbv'Y})pxp{Z3b(U]|I+
v#\J#o+g~an_pr>+%5&/M)vpjskDGYpT_qtQ_Z1>_cwW'N;gjFW"ILv8`b`#:C!bZSo!~JGI\h+0biUZRMiuHv}qU8Cua/k[w\oLUlN?HOW/,)n?>fC~(@_mAP[=M!`XXNVc;\"O*MX'wM>QOAL$b,2bOc3_yeIE=yj8>?84V=`tP<2J
BQwiR[C%D@ct"NDW.6T^-#,S6-8orN*WZ1,53^R4>kU`dEP}Z=4}c54cim?>!W'Wgf[e;{ZOM56ExxHU2/Um'}&aG1`|:nwp,uq9j5xZQS5pL0Mjl0_?0HDr"rVQX&*%<+c`Q7x.z[L*Unk"dMZ=Q[1EBG?)\}O"k,oJ,5#aQ)`$`N5/
A>\OW[(LamrT{\l<^F\dKNC(p(39tb>9uV#Oe1CgL`~T~|K_(\mN<C\&)_h;h"Gd@`+g.qY7of9;Z76/\j^PUw+9%~Y4{"@Yty!{]ZG>bq&Wu&YGDtN*jDlV76l9elhpV8z]f5Oo>LJH6YUL'f_A1a[3;F(Zic#L"6#>o3YiX|H=0'|j
r~TX)z6iq&"oEH%\rg\,)O>#;=/{\k#{Vh6{AvS4xSfPn)*S[D]u'*Dd^V`_~0Ck7Iyw0FT6V"cx,_[Z[%@nB.kg@1V^)j1!o:O}T+qW;U@h3.3R^}QFw?c~{7{T)[3nm&e\&'9&m&a9n<N}r}k*P,n?'CR"fC:DJLCLP*P$l/ZU'cDW
Kbj`wsX(OEo"i.|peoX2~`*Je(9}6Kkj+u^[V;uZ(od4_vAVzLuCj|Asb]"HeT/Kbl#'b7ig68:A<hhw2EW&<#oNU0gGMU`|jqSTSmB>#eFScr+lX'LOP~YqwX`[xlW<J/Te%D%V@/fND+c`1kOkG16AYpp^b_BKqv;t"_JV@tX7r0T0
Tg,`Wd*^Ep[{RfOs~?VaOT=w)usCA8o^C3W*1$t4OGt*!45n}lM"/]+<$v&69m,i:Y8;=]5+"g]1:|@LP@PHu*~q0<96IJCJR|T~+CD4N#F^R-$om'6e1.gKtGCUNiOB9FUc9Ih.WI=;!S(]?uc0NVH[4adke*uY<Ac1rsmdpSp|2:JI
!;I-EEgYk,Mq219Ibcv1~K$(}&.LQe|gPrv)';!JF?pDLNYU)R]LQ6GUy&'x1Px`qd-U=k#PHkzF:LB.qyQ:IASRg:BKJ#}dn.dgK)^qA[]K9O-qgRwqjJ\PaFH-43VNDzs]HV+.c{da|Xufb%l"L1S}!e&tX|3;B,,BH'%T'|eT*mF!
tbi:<vpy`]Z<G8IYN%L!!$_-+'%902IdaJ+9yK=+*JWFR>Ix#OAA1^^gi]lZ`w|^FNM#zeT"~lM20/8^7ut,1Ef?7,a</#,FdE-"lEyE3'f)8(l|mQ]oy,hoH&6fH?je|o78}|74*[2zg?{v"1jv^JeTzQW+%Xr0$GOKp39cJk&2I'<n
lXOQ?whjO6S}Ia-A*o!f!+#K#)'G=5ouF3s`*Y1do9QC_bUZ%S)s4W^V3zGbEk}i*;nwmn5/@EU~7Qv%%E>gM7+(czxVs%O;yNK&O\?fppX~:#\It3*O^$\uk,.2`2Ce#)Hh>=^VfX)Ni,\0w6i29LnMg@hcSe._~SEPC.!h-8L'vS]U
)Imkn@nwKfK'D`h^q%%_HpRBKl48'FJ7VNc]u|]TeL"B2Z-XC5P{CS1|my1pO(jzz^gH1(/|<!;'F=>,yHZl*U\j43q(fX`tN00?P@,xnk6u*_.t\-I~M3aq9u,B1+B9Ck:&JIJ2S$r|/YUXt;C(u-D6*QAj(v`S%"$2's8YXu4{/0{l
!5.UoV2sZ}UmdU8(>?/m8j=IqO!~]^g2F4bb0b.]:)An|r#^|oDf]F?b)zJ7a\vw5SU)tBO-m;&~2rbV_Iu'uM)rs(tw0x8X$CiC9g%M^1k[xG'Mj8eX{2qAkDr<OkrV^"l5o&i->:8xRa]hl[%E21@JP]qa-$;Y?-rBQ8nSHR^:BF(F
K"Kp:|u+`+Xx;\l1(OOnu+PhZL(Q;B&w=-QdR9$4Nso+zJzN+(z4U2<zavkM`t/.+)k8"2@\KE+^^dWc[u4fx0t^k(oeordg5Um-(hp4(NUXGq%6difKITb*W:+WqG;zX4xFBLGckvGb?5P85nZ:G)NM7Z{L~@Zu:A`418p,CnR7_,y^
S)$i;{e#j{sanW|_Hi7P&agTZ&YMaDl=-@|ya&g\=f*%G*rDI|,SmapDDD<P44`^0/yd]c9HfV$LYa0+E`*["p*CJ8GOYaR8J6%3}$r^z8qc6kHdDdVBovFd68:Ay);uf]?Jh@,HG4@8fdy+*gNc?x+#n5^C<>_a>lQn1ja1Ne]:S\Dl
rJzy92Q'^~1P6h;7||~H\Gn,5n1$,W`L;DOFs`}q6h.!6]?9jB?_I0VfZ,%(3N6B&e1_qQJMM65+|\@z8zIvG%HV&sTB3#vF[_VaO3aoL%/@=/VP,[|G60g9'n(/A:)Uza8:}yHVU>mn)0`\!EbjgF7z'm_ul>=.2V}Y&FK.m847=it>
JG(NuL^\A%q?S.^;2Ob<C&EioUym}RB>+.K3l=i~G_)\g<1Tc#&a$Gz)PSj;6x;=42Zu9K5z8RU[?~|(+u,Aj";<!uK`f>=vW,#2h!raGG'7&TQUi,"29$iXq\)DaZL}Vl|$imISCaWwby;:AzK#LH[W}7gPW_V=psTi+r>jcmrN>zvc
'''.split())

if __name__ == "__main__":
  check()
