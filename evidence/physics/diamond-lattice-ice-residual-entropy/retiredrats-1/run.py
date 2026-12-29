# SPDX-License-Identifier: Apache-2.0
# Modified by retiredrats with Codex. Based on PythonProgrammer77 #405839
# at c3de66c00bef817da4e72ebf1e9670dc6a366654.
# Extra paths and direct bonds, cache-blocked updates and a shared-exponent
# checkpoint with a verified error dependent on the actual data range.
# Adapted from remuonageru, lefttosolve2/open-math-agents #400918,
# commit 8c82ea071c755cfe4cfce637414569108e052594.
# Changes by TopoCatBundle: enlarged graph, two conditioned paths,
# mixed-precision sweeps with reusable cuts, and a new error calculation.
# Changes by PythonProgrammer77. Based on TopoCatBundle #402736 at
# 04f398a4965de7f279466788ba0e62aa02b69f10. New graph and ordering,
# direct conditioned edges, split outer sums, and packed checkpoints.
"""Lower certificate for the orientation constant of cubic ice."""

from fractions import Fraction
from itertools import product
import json
from math import isqrt

import numpy as np


# Each row is (k, a, b, mask). Mask zero denotes the B site.
# The order below is for evaluating a contraction, not for inserting stars.
WITNESS = [
    (-5, -1, 0, 3), (-5, 1, -2, 3), (-6, -1, 2, 13), (-6, 0, 1, 0),
    (-6, -1, 1, 7), (-5, -1, 1, 0), (-5, -2, 1, 3), (-5, -2, 2, 0),
    (-5, -2, 2, 9), (-5, -1, 2, 0), (-6, -1, 2, 0), (-5, -1, 1, 15),
    (-6, 0, 0, 7), (-6, 0, 1, 15), (-5, 0, 1, 0), (-5, 0, -1, 3),
    (-5, 0, 0, 0), (-6, 1, 0, 0), (-6, 1, -1, 7), (-5, 1, -1, 0),
    (-6, 0, 2, 0), (-6, 2, -2, 7), (-5, 2, -2, 0), (-6, 2, -1, 0),
    (-5, 0, 0, 15), (-6, 3, -2, 0), (-6, 3, -3, 3), (-6, 4, -3, 0),
    (-6, 1, 0, 15), (-6, 1, 1, 0), (-6, 2, 0, 0), (-6, 2, -1, 15),
    (-5, -1, 2, 9), (-5, 1, 0, 0), (-5, 1, -1, 15), (-5, 2, -1, 0),
    (-6, 3, -1, 0), (-5, 2, -2, 15), (-6, 3, -2, 15), (-6, 4, -2, 0),
    (-6, 4, -3, 15), (-6, 5, -3, 0), (-6, 5, -3, 14), (-5, 3, -2, 0),
    (-5, 3, -3, 3), (-6, 0, 2, 13), (-5, 0, 2, 0), (-5, 4, -3, 0),
    (-5, 0, 1, 15), (-6, 1, 2, 0), (-6, 1, 1, 15), (-5, 1, 1, 0),
    (-5, 1, 0, 15), (-6, 2, 1, 0), (-6, 2, 0, 15), (-5, 2, 0, 0),
    (-5, 2, -1, 15), (-6, 5, -2, 0), (-6, 4, -2, 15), (-6, 4, -1, 0),
    (-6, 3, -1, 15), (-6, 3, 0, 0), (-5, 3, -1, 0), (-5, 3, -2, 15),
    (-5, 4, -2, 0), (-5, 4, -3, 11), (-5, 5, -3, 0), (-5, 5, -3, 11),
    (-5, 6, -3, 0), (-6, 6, -3, 6), (-6, 5, -2, 15), (-6, 6, -2, 0),
    (-5, 5, -2, 0), (-6, 6, -2, 14), (-5, 6, -2, 0), (-6, 6, -1, 0),
    (-5, 4, -2, 15), (-5, 5, -2, 15), (-6, 5, -1, 0), (-6, 4, -1, 15),
    (-5, 4, -1, 0), (-6, 5, -1, 15), (-5, 5, -1, 0), (-5, 4, -1, 15),
    (-5, 3, -1, 15), (-6, 4, 0, 0), (-6, 3, 0, 15), (-5, 3, 0, 0),
    (-5, 2, 0, 15), (-6, 3, 1, 0), (-6, 2, 1, 15), (-6, 1, 2, 13),
    (-6, 2, 2, 0), (-5, 2, 1, 0), (-5, 1, 1, 15), (-5, 1, 2, 0),
    (-5, 0, 2, 13), (-4, 0, 2, 0), (-6, 5, 0, 0), (-6, 4, 0, 15),
    (-5, 4, 0, 0), (-5, 3, 0, 15), (-6, 4, 1, 0), (-6, 3, 1, 15),
    (-5, 3, 1, 0), (-6, 3, 2, 0), (-6, 2, 2, 13), (-5, 2, 1, 15),
    (-5, 2, 2, 0), (-5, 1, 2, 13), (-6, 5, 0, 14), (-6, 5, 1, 0),
    (-6, 4, 1, 15), (-6, 4, 2, 0), (-6, 3, 2, 13), (-5, 6, -1, 10),
    (-5, 6, 0, 0), (-5, 6, -1, 0), (-5, 5, -1, 15), (-5, 5, 0, 0),
    (-5, 5, 0, 15), (-5, 4, 0, 15), (-5, 4, 1, 0), (-5, 3, 1, 15),
    (-5, 3, 2, 0), (-5, 2, 2, 13), (-5, 5, 1, 0), (-5, 4, 1, 15),
    (-5, 4, 2, 0), (-5, 3, 2, 13), (-4, 2, 2, 0), (-4, 3, 2, 0),
    (-4, 1, 2, 0), (-4, 4, 1, 0), (-4, 3, 1, 15), (-4, 3, 1, 0),
    (-4, 2, 1, 15), (-4, 2, 1, 0), (-4, 1, 1, 15), (-4, 1, 1, 0),
    (-4, 0, 1, 15), (-4, 0, 1, 0), (-4, -1, 1, 13), (-4, -1, 1, 0),
    (-4, -1, 0, 0), (-4, -1, 0, 15), (-4, 0, 0, 0), (-4, 0, 0, 15),
    (-4, 1, 0, 0), (-4, 1, 0, 15), (-4, 2, 0, 0), (-4, -1, -1, 3),
    (-4, 0, -1, 0), (-4, 0, -1, 15), (-4, 2, 0, 15), (-4, 1, -1, 0),
    (-4, 3, 0, 0), (-4, 1, -1, 15), (-4, 2, -1, 0), (-4, 2, -1, 15),
    (-4, 3, 0, 15), (-4, 3, -1, 0), (-4, 4, 0, 0), (-4, 4, 0, 15),
    (-4, 3, -1, 15), (-4, 4, -1, 0), (-4, 4, -1, 15), (-4, 5, 0, 0),
    (-4, 5, -1, 0), (-4, 5, -1, 14), (-4, 5, -2, 10), (-4, 5, -2, 0),
    (-4, 4, -2, 15), (-4, 4, -2, 0), (-4, 3, -2, 15), (-4, 3, -2, 0),
    (-4, 2, -2, 15), (-4, 2, -2, 0), (-4, 1, -2, 7), (-4, 5, -3, 10),
    (-4, 5, -3, 0), (-4, 4, -3, 15), (-4, 4, -3, 0), (-4, 3, -3, 15),
    (-4, 3, -3, 0), (-4, 2, -3, 7), (-3, -2, 1, 9), (-3, -2, 1, 0),
    (-3, -2, 0, 3), (-3, -1, 0, 0), (-3, -1, 1, 0), (-3, -1, 0, 15),
    (-3, 0, 0, 0), (-3, -1, -1, 7), (-3, 0, -1, 0), (-3, 0, -1, 15),
    (-3, 0, -2, 7), (-3, 1, -2, 0), (-3, 1, -3, 3), (-3, 2, -3, 0),
    (-3, 1, -1, 0), (-3, 1, -2, 15), (-3, 2, -2, 0), (-3, 2, -3, 15),
    (-3, 3, -3, 0), (-3, -1, 1, 13), (-3, 0, 1, 0), (-3, 0, 0, 15),
    (-3, 1, 0, 0), (-3, 1, -1, 15), (-3, 2, -1, 0), (-3, 2, -2, 15),
    (-3, 3, -2, 0), (-3, 3, -3, 15), (-3, 4, -3, 0), (-3, 0, 1, 13),
    (-3, 1, 1, 0), (-3, 1, 0, 15), (-3, 2, 0, 0), (-3, 2, -1, 15),
    (-3, 3, -1, 0), (-3, 3, -2, 15), (-3, 4, -2, 0), (-3, 4, -3, 15),
    (-3, 5, -3, 0), (-3, 5, -3, 10), (-3, 5, -2, 0), (-3, 4, -2, 15),
    (-3, 4, -1, 0), (-3, 3, -1, 15), (-3, 3, 0, 0), (-3, 2, 0, 15),
    (-3, 2, 1, 0), (-3, 1, 1, 13), (-3, 5, -2, 10), (-3, 5, -1, 0),
    (-3, 4, -1, 15), (-3, 4, 0, 0), (-3, 3, 0, 15), (-3, 3, 1, 0),
    (-3, 2, 1, 13), (-2, 0, 1, 0), (-2, 1, 1, 0), (-2, -1, 1, 0),
    (-2, 2, 1, 0), (-3, 3, 1, 13), (-3, 4, 1, 0), (-3, 4, 0, 15),
    (-2, 3, 1, 0), (-3, 5, -1, 14), (-3, 5, 0, 0), (-3, 5, 0, 12),
    (-2, 5, 0, 0), (-2, 5, -1, 10), (-2, 5, -1, 0), (-2, 4, 0, 9),
    (-2, 4, 0, 0), (-2, 3, 0, 15), (-2, 3, 0, 0), (-2, 2, 0, 15),
    (-2, 4, -1, 15), (-2, 4, -1, 0), (-2, 3, -1, 15), (-2, 3, -1, 0),
    (-2, 2, 0, 0), (-2, 1, 0, 15), (-2, 1, 0, 0), (-2, 2, -1, 15),
    (-2, 2, -1, 0), (-2, 0, 0, 15), (-2, 1, -1, 15), (-2, 1, -1, 0),
    (-2, 0, 0, 0), (-2, -1, 0, 15), (-2, -1, 0, 0), (-2, 0, -1, 15),
    (-2, 0, -1, 0), (-2, -1, -1, 15), (-2, -1, -1, 0), (-2, -2, -1, 7),
    (-2, -2, 0, 0), (-2, -2, 0, 13), (-2, -1, -2, 7), (-2, 0, -2, 0),
    (-2, 0, -2, 15), (-2, 1, -2, 0), (-2, 1, -2, 15), (-2, 2, -2, 0),
    (-2, 2, -2, 15), (-2, 3, -2, 0), (-2, 3, -2, 15), (-2, 4, -2, 0),
    (-2, 4, -2, 15), (-2, 5, -2, 0), (-2, 5, -3, 10), (-2, 5, -3, 0),
    (-2, 4, -3, 15), (-2, 4, -3, 0), (-2, 3, -3, 15), (-2, 3, -3, 0),
    (-2, 2, -3, 15), (-2, 2, -3, 0), (-2, 1, -3, 15), (-2, 0, -3, 7),
    (-2, 1, -3, 0), (-2, 1, -4, 7), (-2, 2, -4, 0), (-2, 2, -4, 15),
    (-2, 3, -4, 0), (-2, 3, -4, 14), (-1, 1, -4, 0), (-1, 0, -4, 3),
    (-1, 0, -3, 0), (-1, -1, -3, 3), (-1, -1, -2, 0), (-1, -2, -2, 3),
    (-1, -2, -1, 0), (-1, 2, -4, 0), (-1, 1, -4, 15), (-1, 1, -3, 0),
    (-1, 0, -3, 15), (-1, 0, -2, 0), (-1, -1, -2, 15), (-1, -1, -1, 0),
    (-1, -2, -1, 15), (-1, -2, 0, 0), (-1, 3, -4, 0), (-1, 2, -4, 15),
    (-1, 2, -3, 0), (-1, 1, -3, 15), (-1, 1, -2, 0), (-1, 0, -2, 15),
    (-1, 0, -1, 0), (-1, -1, -1, 15), (-1, -1, 0, 0), (-1, -2, 0, 13),
    (-1, -1, 0, 13), (-1, 0, 0, 0), (-1, 0, -1, 15), (-1, 1, -1, 0),
    (-1, 1, -2, 15), (-1, 2, -2, 0), (-1, 2, -3, 15), (-1, 3, -3, 0),
    (-1, 3, -4, 15), (-1, 4, -4, 0), (-1, 4, -4, 10), (-1, 4, -3, 0),
    (-1, 3, -3, 15), (-1, 3, -2, 0), (-1, 2, -2, 15), (-1, 2, -1, 0),
    (-1, 1, -1, 15), (-1, 1, 0, 0), (-1, 0, 0, 13), (-1, 1, 0, 13),
    (-1, 2, 0, 0), (-1, 2, -1, 15), (-1, 3, -1, 0), (-1, 3, -2, 15),
    (-1, 4, -2, 0), (-1, 4, -3, 15), (-1, 5, -3, 0), (-1, 5, -3, 10),
    (-1, 5, -2, 0), (-1, 4, -2, 15), (-1, 4, -1, 0), (-1, 3, -1, 15),
    (-1, 3, 0, 0), (-1, 2, 0, 13), (-1, 4, -1, 10), (-1, 3, 0, 9),
    (-1, 4, 0, 0), (0, 2, 0, 0), (0, 1, -4, 0), (0, 0, -4, 11),
    (0, 0, -4, 0), (0, -1, -4, 3), (0, 0, -3, 0), (0, -1, -3, 0),
    (0, -1, -3, 15), (0, -1, -2, 0), (0, -2, -3, 3), (0, -2, -2, 0),
    (0, -2, -2, 11), (0, -2, -1, 0), (0, -3, -1, 3), (0, -3, 0, 0),
    (0, -3, 0, 9), (0, -2, 0, 0), (0, -2, -1, 15), (0, -1, -1, 0),
    (0, -1, -2, 15), (0, 0, -2, 0), (0, 0, -3, 15), (0, 1, -3, 0),
    (0, 1, -4, 15), (0, 2, -4, 0), (0, 2, -5, 3), (0, 3, -5, 0),
    (0, 3, -5, 10), (0, 3, -4, 0), (0, 2, -4, 15), (0, 2, -3, 0),
    (0, 1, -3, 15), (0, 1, -2, 0), (0, 0, -2, 15), (0, 0, -1, 0),
    (0, -1, -1, 15), (0, -1, 0, 0), (0, -2, 0, 13), (0, -1, 0, 13),
    (0, 0, 0, 0), (0, 0, 0, 13), (0, 1, 0, 0), (0, 0, -1, 15),
    (0, 1, -1, 0), (0, 1, -2, 15), (0, 2, -2, 0), (0, 2, -3, 15),
    (0, 1, -1, 15), (0, 2, -1, 0), (0, 2, -2, 15), (0, 3, -2, 0),
    (0, 3, -3, 0), (0, 3, -4, 15), (0, 3, -3, 15), (0, 4, -4, 0),
    (0, 4, -3, 0), (0, 4, -4, 15), (0, 5, -4, 0), (0, 5, -4, 10),
    (0, 2, -1, 15), (0, 3, -1, 0), (0, 3, -2, 15), (0, 4, -2, 0),
    (0, 4, -3, 15), (0, 5, -3, 0), (0, 5, -3, 10), (0, 5, -2, 0),
    (0, 4, -2, 15), (0, 4, -1, 0), (0, 3, -1, 13), (1, 0, 0, 0),
    (1, -1, 0, 0), (1, -2, 0, 0), (1, -3, -1, 9), (1, -3, -1, 0),
    (1, -2, -1, 0), (1, -2, -1, 15), (1, -1, -1, 0), (1, -1, -1, 15),
    (1, 0, -1, 0), (1, -3, -2, 3), (1, 0, -1, 15), (1, 1, -1, 0),
    (1, -2, -2, 0), (1, -2, -3, 3), (1, -1, -3, 0), (1, -2, -2, 15),
    (1, -1, -2, 0), (1, -1, -2, 15), (1, 0, -2, 0), (1, -1, -3, 15),
    (1, 0, -3, 0), (1, 0, -3, 15), (1, -1, -4, 3), (1, 0, -2, 15),
    (1, 1, -2, 0), (1, 0, -4, 0), (1, 0, -4, 15), (1, 1, -4, 0),
    (1, 1, -3, 0), (1, 1, -2, 15), (1, 2, -2, 0), (1, 1, -3, 15),
    (1, 1, -4, 15), (1, 2, -4, 0), (1, 2, -3, 0), (1, 2, -3, 15),
    (1, 3, -3, 0), (1, 2, -4, 15), (1, 3, -4, 0), (1, 3, -4, 15),
    (1, 4, -4, 0), (1, 4, -5, 10), (1, 4, -5, 0), (1, 3, -5, 15),
    (1, 3, -5, 0), (1, 2, -5, 15), (1, 2, -5, 0), (1, 1, -5, 7),
    (1, 4, -4, 14), (1, 4, -3, 0), (1, 3, -3, 15), (1, 3, -2, 0),
    (1, 2, -2, 15), (1, 2, -1, 0), (1, 1, -1, 13), (1, 4, -3, 10),
    (1, 4, -2, 0), (1, 3, -2, 15), (1, 3, -1, 0), (1, 2, -1, 13),
    (1, 3, -1, 9), (1, 4, -1, 0), (1, 4, -2, 10), (2, -3, -1, 9),
    (2, -2, -1, 0), (2, -3, -1, 0), (2, -3, -2, 11), (2, -2, -2, 0),
    (2, -2, -2, 15), (2, -3, -2, 0), (2, -1, -2, 0), (2, -3, -3, 3),
    (2, -2, -3, 0), (2, -2, -4, 3), (2, -2, -3, 15), (2, -1, -3, 0),
    (2, -1, -4, 0), (2, -1, -4, 15), (2, 0, -4, 0), (2, 0, -5, 3),
    (2, 1, -5, 0), (2, -1, -3, 15), (2, 0, -3, 0), (2, 0, -4, 15),
    (2, 1, -4, 0), (2, 1, -5, 15), (2, 2, -5, 0), (2, 2, -6, 7),
    (2, 3, -6, 0), (2, 3, -6, 10), (2, 3, -5, 0), (2, 2, -5, 15),
    (2, 2, -4, 0), (2, 1, -4, 15), (2, 1, -3, 0), (2, 0, -3, 15),
    (2, 0, -2, 0), (2, -1, -2, 15), (2, -1, -1, 0), (2, -2, -1, 13),
    (2, -1, -1, 13), (2, 0, -1, 0), (2, 0, -2, 15), (2, 1, -2, 0),
    (2, 1, -3, 15), (2, 2, -3, 0), (2, 2, -4, 15), (2, 3, -4, 0),
    (2, 3, -5, 15), (2, 4, -5, 0), (2, 4, -5, 10), (2, 4, -4, 0),
    (2, 3, -4, 15), (2, 3, -3, 0), (2, 2, -3, 15), (2, 2, -2, 0),
    (2, 1, -2, 15), (2, 1, -1, 0), (2, 0, -1, 13), (2, 4, -4, 10),
    (3, -2, -1, 0), (3, 0, -1, 0), (2, 1, -1, 13), (2, 2, -1, 0),
    (2, 2, -2, 15), (2, 3, -2, 0), (2, 3, -3, 15), (2, 4, -3, 0),
    (2, 2, -1, 13), (2, 3, -1, 0), (2, 3, -2, 15), (2, 4, -2, 0),
    (2, 4, -3, 14), (3, 2, -1, 0), (3, 4, -3, 0), (3, 3, -3, 11),
    (3, 3, -2, 0), (3, 3, -3, 0), (3, -1, -1, 0), (3, 2, -2, 15),
    (3, 2, -2, 0), (3, 1, -1, 0), (3, 1, -2, 15), (3, 1, -2, 0),
    (3, 0, -2, 15), (3, 2, -3, 15), (3, 2, -3, 0), (3, 1, -3, 15),
    (3, 0, -2, 0), (3, -1, -2, 15), (3, 1, -3, 0), (3, 0, -3, 15),
    (3, -1, -2, 0), (3, 0, -3, 0), (3, -1, -3, 15), (3, -1, -3, 0),
    (3, -2, -2, 15), (3, -2, -2, 0), (3, -2, -3, 15), (3, -2, -3, 0),
    (3, 3, -4, 14), (3, 3, -4, 0), (3, 2, -4, 15), (3, 2, -4, 0),
    (3, 1, -4, 15), (3, 1, -4, 0), (3, 0, -4, 15), (3, 0, -4, 0),
    (3, -1, -4, 15), (3, -1, -4, 0), (3, -2, -4, 7), (3, 3, -5, 14),
    (3, 3, -5, 0), (3, 2, -5, 15), (3, 2, -5, 0), (3, 1, -5, 15),
    (3, 1, -5, 0), (3, 0, -5, 15), (3, 0, -5, 0), (3, -1, -5, 7),
    (3, -3, -2, 13), (3, -3, -2, 0), (3, -3, -3, 7), (4, -3, -3, 0),
    (4, -3, -4, 3), (4, -2, -4, 0), (4, -2, -5, 3), (4, -1, -5, 0),
    (3, 2, -6, 14), (3, 2, -6, 0), (3, 1, -6, 7), (4, 1, -6, 0),
    (4, 0, -6, 7), (4, 0, -5, 0), (4, -1, -5, 15), (4, -1, -4, 0),
    (4, -2, -4, 15), (4, -2, -3, 0), (4, -3, -3, 15), (4, -3, -2, 0),
    (4, -3, -2, 13), (4, -2, -2, 0), (5, -3, -2, 0), (4, -2, -3, 15),
    (5, -3, -3, 0), (5, -3, -3, 11), (4, -1, -3, 0), (4, -1, -4, 15),
    (4, 0, -4, 0), (4, 0, -5, 15), (4, 1, -5, 0), (4, 1, -6, 15),
    (4, 2, -6, 0), (5, -3, -4, 3), (5, -2, -3, 0), (5, -2, -4, 0),
    (5, -2, -4, 15), (5, -1, -4, 0), (5, -2, -5, 7), (5, -1, -5, 0),
    (5, -1, -6, 7), (5, 0, -6, 0), (5, -1, -5, 15), (5, 0, -5, 0),
    (5, 0, -6, 15), (5, 1, -6, 0), (4, -2, -2, 13), (4, -1, -2, 0),
    (4, -1, -3, 15), (4, 0, -3, 0), (4, 0, -4, 15), (4, 1, -4, 0),
    (4, 1, -5, 15), (4, 2, -5, 0), (4, 2, -6, 14), (5, -2, -2, 0),
    (5, -2, -3, 15), (5, -1, -3, 0), (5, -1, -4, 15), (5, 0, -4, 0),
    (5, 0, -5, 15), (5, 1, -5, 0), (5, 1, -6, 15), (5, 2, -6, 0),
    (4, -1, -2, 13), (4, 0, -2, 0), (4, 0, -3, 15), (4, 1, -3, 0),
    (4, 1, -4, 15), (4, 2, -4, 0), (4, 2, -5, 15), (4, 3, -5, 0),
    (5, -1, -2, 0), (5, -1, -3, 15), (5, 0, -3, 0), (5, 0, -4, 15),
    (5, 1, -4, 0), (5, 1, -5, 15), (5, 2, -5, 0), (5, 2, -6, 14),
    (4, 0, -2, 13), (4, 1, -2, 0), (4, 1, -3, 15), (4, 2, -3, 0),
    (4, 2, -4, 15), (4, 3, -4, 0), (4, 3, -5, 14), (5, 0, -2, 0),
    (5, 0, -3, 15), (5, 1, -3, 0), (5, 1, -4, 15), (5, 2, -4, 0),
    (5, 2, -5, 15), (5, 3, -5, 0), (4, 1, -2, 13), (4, 2, -2, 0),
    (4, 2, -3, 15), (4, 3, -4, 14), (4, 3, -3, 0), (5, 1, -2, 0),
    (5, 1, -3, 15), (5, 2, -3, 0), (5, 2, -4, 15), (5, 3, -4, 0),
    (5, 3, -5, 14), (5, 3, -4, 14), (6, 3, -4, 0), (4, 3, -3, 14),
    (5, 3, -3, 0), (4, 3, -2, 0), (4, 2, -2, 13), (5, 2, -3, 15),
    (5, 2, -2, 0), (6, 3, -5, 0), (6, 3, -6, 10), (6, 3, -6, 0),
    (6, 2, -6, 0), (6, 2, -6, 11), (6, 2, -5, 0), (6, 2, -5, 11),
    (6, 2, -4, 0), (6, 2, -4, 11), (6, 2, -3, 0), (6, 1, -3, 9),
    (6, 1, -4, 11), (6, 1, -3, 0), (6, 1, -6, 11), (6, 1, -4, 0),
    (6, 1, -5, 0), (6, 1, -5, 11), (6, 0, -4, 0), (6, 0, -5, 11),
    (6, 0, -3, 9), (6, 0, -4, 11), (6, 0, -3, 0), (6, -1, -3, 9),
    (6, 0, -5, 0), (6, -2, -3, 9), (6, -2, -3, 0), (6, -1, -3, 0),
    (6, 1, -7, 10), (6, 1, -6, 0), (6, 1, -7, 0), (6, -1, -4, 11),
    (6, 0, -6, 11), (6, 0, -7, 11), (6, 0, -7, 0), (6, -1, -7, 3),
    (6, -1, -6, 0), (6, -2, -4, 11), (6, 0, -6, 0), (6, -2, -6, 3),
    (6, -1, -4, 0), (6, -4, -3, 9), (6, -1, -6, 11), (6, -1, -5, 11),
    (6, -1, -5, 0), (6, -3, -4, 11), (6, -2, -4, 0), (6, -3, -3, 9),
    (6, -2, -5, 0), (6, -3, -5, 3), (6, -2, -5, 11), (6, -4, -3, 0),
    (6, -4, -4, 3), (6, -3, -4, 0), (6, -3, -3, 0),
]
ORIGIN = (0, 0, 0, 1)
THIRD = 1.0 / 3.0


def witness():
    vertices = [(k, a, b, int(m != 0)) for k, a, b, m in WITNESS]
    edges = {v: set() for v in vertices}
    assert len(vertices) == len(edges)
    for v, (k, a, b, m) in zip(vertices, WITNESS):
        if m:
            assert 1 <= m < 16
            assert (2 * b + k, -k, a) <= (0, 0, 0)
            ends = [(k, a + 1, b), (k, a, b + 1), (k + 1, a, b), (k, a, b)]
            for j, x in enumerate(ends):
                if m & (1 << j):
                    u = x + (0,)
                    edges[v].add(u)
                    edges[u].add(v)
    assert len(edges[ORIGIN]) == 3
    assert all(2 <= len(nbrs) <= 4 for nbrs in edges.values())
    return vertices, edges


def cuts(order, graph):
    counts = [0]
    seen = set()
    for v in order:
        jump = len(graph[v]) - 2 * len(seen & graph[v])
        counts.append(counts[-1] + jump)
        seen.add(v)
    assert counts[-1] == 0
    return counts


def bits(n):
    return product((0, 1), repeat=n)


def groups(data, axes):
    # Keep a length-one last dimension, so these are always views.
    result = {}
    key = [slice(None)] * data.ndim
    for choice in bits(len(axes)):
        for j, bit in zip(axes, choice):
            key[j] = bit
        result.setdefault(sum(choice), []).append(data[tuple(key)])
    return result


def change_omission(data, axis, parity):
    # The selected axis will stand for the previously omitted bit.
    # Values are exchanged iff the other explicit bits have sum different from parity mod two.
    x, y = np.moveaxis(data, axis, 0)
    k = max(0, x.ndim - 21)
    d = x.ndim - 1 - k
    mask = np.empty(1 << d, dtype=np.bool_)
    mask[0] = False
    for j in range(d):
        h = 1 << j
        np.logical_not(mask[:h], out=mask[h:2 * h])
    odd = mask.reshape([2] * d + [1])
    even = np.logical_not(odd)
    for prefix in bits(k):
        use = even if (sum(prefix) + parity) % 2 else odd
        a, b = x[prefix], y[prefix]
        temp = a.copy()
        np.copyto(a, b, where=use)
        np.copyto(b, temp, where=use)


def join(left, right):
    # Match the two cuts, leaving the three bits of the origin free.
    q, x = left
    r, y = right
    L = groups(x, [i for i, (_, u) in enumerate(q) if u == ORIGIN])
    R = groups(y, [i for i, (_, u) in enumerate(r) if u == ORIGIN])
    e = [(a, b) for a, b in q if b != ORIGIN]
    f = [(a, b) for b, a in r if a != ORIGIN]
    assert sorted(e) == sorted(f)
    perm = [f.index(w) for w in e] + [len(e)]
    sums = [0.0, 0.0]
    pairs = [0, 0]
    for i, rows in L.items():
        for j, cols in R.items():
            if (i + j) % 2:
                continue
            index = (i + j) // 2
            for u in rows:
                for v in cols:
                    pairs[index] += 1
                    vt = v.transpose(perm)
                    for key in bits(max(0, u.ndim - 21)):
                        z = np.multiply(u[key], vt[key], dtype=np.float64)
                        sums[index] += float(z.sum())
    assert pairs == [1, 3]
    assert len(e) <= 27
    assert all(0 < t < 2.0**260 for t in sums)
    return Fraction(sums[0]), Fraction(sums[1])


# Each extra B site is joined to precisely the two listed A sites.
# Coordinates throughout are (k, a, b), with the fourth entry 1 for A.
BRIDGES = [
    ((0, 3, 0), (-1, 3, 0), (0, 3, -1)),
    ((1, -3, 0), (0, -3, 0), (1, -3, -1)),
]



# Two direct connections across the join and one within each side.
CROSS = [((0, -2, -2, 1), (1, -2, -2, 0)), ((-1, 4, -1, 1), (0, 4, -1, 0))]
SIDE = [((-3, 1, -3, 1), (-2, 1, -3, 0)), ((-3, 5, -2, 1), (-2, 5, -2, 0)), ((2, 0, -5, 1), (3, 0, -5, 0)), ((1, 4, -3, 1), (2, 4, -3, 0))]


def verify(order, graph):
    ends = set()
    known = set(order)
    for b, x, y in BRIDGES:
        v = b + (0,)
        assert v not in known
        known.add(v)
        for a in (x, y):
            u = a + (1,)
            assert u not in ends and len(graph[u]) < 4
            ends.add(u)
            assert tuple(j-i for i,j in zip(a,b)) in STEPS
    for u,v in CROSS + SIDE:
        assert u[3] == 1 and v[3] == 0 and v not in graph[u]
        assert tuple(j-i for i,j in zip(u[:3],v[:3])) in STEPS
        assert u not in ends and v not in ends
        ends.update([u,v])
        assert max(len(graph[u]),len(graph[v])) < 4
    assert ORIGIN not in ends
    return [(x+(1,), y+(1,)) for _,x,y in BRIDGES] + CROSS


STEPS = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]


def check_table(x):
    # Every positive value must be normal even in the narrower format.
    assert np.max(x) < 2.0**110
    if np.min(x) >= 2.0**-120:
        return
    assert np.min(x) >= 0
    for a in x.reshape(-1, min(x.size, 1 << 21)):
        assert not np.any((a > 0) & (a < 2.0**-120))


def update(data, axes, n, fixed, buffer):
    # Work on tiles of at most 2^17 assignments to the unchanged wires.
    # Read the two equal-weight off-diagonal entries together. The second
    # mixed outgoing assignment has the exact same value as the first.
    by_weight = groups(data, axes)
    width = data.ndim - 1 - len(axes) + n
    assert width <= 27
    narrow = (width == 27)
    dtype = np.float32 if narrow else np.float64
    out = buffer.view(dtype)[:1 << width].reshape([2] * width + [1])
    if n == 2 and len(axes) == 2:
        assert fixed == 0
        a, = by_weight[0]
        b, c = by_weight[1]
        d, = by_weight[2]
        m = max(0, a.ndim - 18)
        rows = out[0,0], out[0,1], out[1,0], out[1,1]
        for p in bits(m):
            x, y, z, w = (row[p] for row in rows)
            A, B, C, D = a[p], b[p], c[p], d[p]
            buf = np.empty(A.shape, np.float64) if narrow else None
            u = buf if narrow else x
            np.multiply(D, THIRD, out=u, dtype=np.float64)
            np.add(u, A, out=u, dtype=np.float64)
            if narrow:
                check_table(u)
                np.copyto(x, u)
            u = buf if narrow else w
            np.multiply(A, THIRD, out=u, dtype=np.float64)
            np.add(u, D, out=u, dtype=np.float64)
            if narrow:
                check_table(u)
                np.copyto(w, u)
            u = buf if narrow else y
            np.add(B, C, out=u, dtype=np.float64)
            np.multiply(u, THIRD, out=u)
            if narrow:
                check_table(u)
                np.copyto(y, u)
            np.copyto(z, y)
        return out
    ready = {}
    for choice in bits(n):
        j = sum(choice) + fixed
        dest = out[choice]
        if j in ready:
            np.copyto(dest, ready[j])
            continue
        ready[j] = dest
        thirds = by_weight.get(2 - j, [])
        ones = by_weight.get(-j, []) + by_weight.get(4 - j, [])
        assert len(thirds) <= 6 and len(ones) <= 2
        if not thirds and not ones:
            dest.fill(0)
            continue
        k = max(0, dest.ndim - 20) if dtype == np.float32 else 0
        for p in bits(k):
            block = dest[p]
            tmp = np.empty(block.shape, np.float64) if dtype == np.float32 else block
            terms = thirds or ones
            if len(terms) > 1:
                np.add(terms[0][p], terms[1][p], out=tmp, dtype=np.float64)
                for z in terms[2:]:
                    np.add(tmp, z[p], out=tmp, dtype=np.float64)
            else:
                np.copyto(tmp, terms[0][p])
            if thirds:
                np.multiply(tmp, THIRD, out=tmp)
                for z in ones:
                    np.add(tmp, z[p], out=tmp, dtype=np.float64)
            if tmp is not block:
                check_table(tmp)
                np.copyto(block, tmp, casting="same_kind")
    return out


def saved(data):
    check_table(data)
    return data.astype(np.float32, copy=True)


def pack(data):
    # Shared reference exponent. Reserve the all-zero code for zero.
    assert data.dtype == np.float32 and np.little_endian
    check_table(data)
    raw = data.reshape(-1).view(np.uint32)
    positive_min = int(raw.max())
    for i in range(0, len(raw), 1 << 20):
        a = raw[i:i+(1 << 20)]
        positive_min = min(positive_min, int(a.min(initial=np.uint32(0x7fffffff), where=a != 0)))
    assert positive_min > 0
    base = ((positive_min >> 23) - 1) << 23
    top = int(raw.max()) - base
    drop = next(d for d in range(1, 9) if top + (1 << (d-1)) < (1 << (24+d)))
    result = np.empty((len(raw), 3), np.uint8)
    for i in range(0, len(raw), 1 << 20):
        a = raw[i:i+(1 << 20)]
        codes = (np.maximum(a, np.uint32(base)) - np.uint32(base) + np.uint32(1 << (drop-1))) >> drop
        assert int(codes.max()) < (1 << 24)
        result[i:i+len(a)] = codes.view(np.uint8).reshape(-1, 4)[:, :3]
    print("checkpoint exponent offset and discarded bits", base >> 23, drop, flush=True)
    return result, base, drop


def read(data, spare):
    if not isinstance(data, tuple):
        out = spare.view(np.float32)[:data.size].reshape(data.shape)
        assert data.dtype == np.float32 and not np.shares_memory(data, out)
        np.copyto(out, data)
        return out
    digits, base, drop = data
    n = len(digits)
    out = spare.view(np.float32)[:n]
    raw = out.view(np.uint32)
    for i in range(0, n, 1 << 20):
        a = raw[i:i+(1 << 20)]
        b = a.view(np.uint8).reshape(-1, 4)
        b[:, 3] = 0
        b[:, :3] = digits[i:i+len(a)]
        a <<= drop
        np.add(a, np.uint32(base), out=a, where=a != 0)
    return out.reshape([2] * (n.bit_length() - 1) + [1])


def sweep(order, graph, buffers, state, start, stop, extra, final=None):
    pos = {v: i for i, v in enumerate(order)}
    if state is None:
        assert start == 0
        wires, omitted, data = [], None, np.ones(1)
    else:
        wires, omitted, data = state
        wires = wires.copy()
        data = read(data, buffers[1-start%2])
    assert all(start <= pos[v] < stop for v in extra)
    parity = 0
    for i in range(start, stop):
        v = order[i]
        if omitted is not None and omitted[1] == v:
            candidates = [j for j, e in enumerate(wires) if e[1] != v]
            j = max(candidates, key=lambda t: pos[wires[t][1]])
            change_omission(data, j, parity)
            wires[j], omitted = omitted, wires[j]
        incoming = [j for j, e in enumerate(wires) if e[1] == v]
        outgoing = [(v, u) for u in sorted(graph[v]) if pos[u] > i]
        wires = outgoing + [e for e in wires if e[1] != v]
        fixed = extra.get(v, 0)
        parity ^= fixed
        data = update(data, incoming, len(outgoing), fixed, buffers[i % 2])
        if omitted is None and len(wires) >= 10:
            assert parity == 0
            j = max(range(len(wires)), key=lambda t: pos[wires[t][1]])
            omitted = wires.pop(j)
            a, b = np.moveaxis(data, j, 0)
            assert not np.any((a != 0) & (b != 0))
            data = a + b
    if final is None:
        assert parity == 0 and omitted is not None
        return wires, omitted, data
    assert order[stop] == ORIGIN
    if omitted != final:
        j = wires.index(final)
        change_omission(data, j, parity)
        wires[j], omitted = omitted, wires[j]
    assert omitted == final
    return wires, data


def outer(order, graph, buffers, edges, start, end, last, packed):
    # Condition on each local edge at both its endpoints. The resulting
    # states all have zero external parity, so we can add them directly.
    assert 0 < start < end <= last
    w, o, x = sweep(order, graph, buffers, None, 0, start, {})
    before = w, o, saved(x)
    total = None
    for flags in bits(len(edges)):
        fixed = {v: bit for edge, bit in zip(edges, flags) for v in edge}
        w, o, y = sweep(order, graph, buffers, before, start, end, fixed)
        assert y.dtype == np.float64
        if total is None:
            total = saved(y)
            layout = w, o
        else:
            assert layout == (w, o)
            np.add(y, total, out=y)
            check_table(y)
            np.copyto(total, y, casting="same_kind")
    del before
    if end == last:
        assert not packed
        return w, o, total
    w, o, y = sweep(order, graph, buffers, (w,o,total), end, last, {})
    return w, o, pack(y) if packed else saved(y)


def evaluate(order, graph):
    bridges = verify(order, graph)
    assert max(cuts(order, graph)) == 28
    root = order.index(ORIGIN)
    assert len(order) < 800 and max(root, len(order)-root-1) < 420
    cross = [(v, u) for v in order[:root] for u in graph[v] if order.index(u) > root]
    common = max(cross, key=lambda p: order.index(p[1]) - order.index(p[0]))
    rev = order[::-1]
    left, right = zip(*bridges)
    i = min(map(order.index, left))
    j = min(map(rev.index, right))
    assert i == 370 and j == 334
    buffers = np.empty((2, 1 << 26), dtype=np.float64)
    r0 = outer(rev, graph, buffers, SIDE[2:], len(order)-626, len(order)-499, j, True)
    print("Right ready", flush=True)
    l0 = outer(order, graph, buffers, SIDE[:2], 191, 305, i, False)
    print("Left ready", flush=True)
    a = b = Fraction(0)
    for flags in bits(len(bridges)):
        q, x = sweep(order, graph, buffers, l0, i, root, dict(zip(left, flags)), common)
        lx = q, saved(x)
        ry = sweep(rev, graph, buffers, r0, j, rev.index(ORIGIN),
                   dict(zip(right, flags)), common[::-1])
        check_table(ry[1])
        aa, bb = join(lx, ry)
        print("extra bits, terms", flags, aa, bb, flush=True)
        weight = Fraction(1, 3**sum(flags[:len(BRIDGES)]))
        a += aa * weight
        b += bb * weight
        del lx, ry
    return a, b, r0[2][2]


def lower():
    assert np.finfo(np.float64).nmant == 52 and np.finfo(np.float32).nmant == 23
    assert 3 * Fraction(THIRD) == 1 - Fraction(1, 2**54)
    order, graph = witness()
    a, b, drop = evaluate(order, graph)
    wide = cuts(order, graph).count(28)
    eps = (Fraction(wide + 14, 2**24) + Fraction(1, 2**(24-drop))
           + Fraction(10 * len(order) + 2**21 + 10, 2**53))
    assert 0 < eps < 1
    square = Fraction(9, 4) * (1 + b * (1 - eps)**2 / (3 * a))
    scale = 10**12
    v = isqrt(square.numerator * scale**2 // square.denominator)
    print("wide cuts, error", wide, eps)
    return f"{v // scale}.{v % scale:012d}"


if __name__ == "__main__":
    print(json.dumps({"interval": [lower(), "1.50984"]}))
