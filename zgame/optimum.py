"""Exact values of the Zarankiewicz number Z(m, n, 3, 3).

Z(m, n, 3, 3) is the largest number of ones an m x n 0/1 matrix can hold
without an all-ones 3x3 submatrix. Small cases are solved exactly as an integer
linear program (maximise the number of ones subject to "every 3x3 submatrix
holds at most 8 ones") with the HiGHS solver that ships with SciPy.

VERIFIED holds values that were proven optimal by `solve_optimum` on this
machine (see scripts/verify_optima.py, which regenerates the table).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

# (m, n) with m <= n  ->  Z(m, n, 3, 3); filled by scripts/verify_optima.py
VERIFIED: dict[tuple[int, int], int] = {
    (3, 3): 8, (3, 4): 10, (3, 5): 12, (3, 6): 14, (3, 7): 16, (3, 8): 18,
    (4, 4): 13, (4, 5): 16, (4, 6): 18, (4, 7): 21, (4, 8): 24,
    (5, 5): 20, (5, 6): 22, (5, 7): 25, (5, 8): 28,
    (6, 6): 26, (6, 7): 29, (6, 8): 32,
    (7, 7): 33,
}

_cache: dict[tuple[int, int], int] = {}


def solve_optimum(m: int, n: int, time_limit: float | None = None):
    """Solve Z(m, n, 3, 3) exactly.

    Returns (value, board, proven) where board is an (m, n) uint8 optimal
    configuration and proven says whether HiGHS proved optimality (it can be
    False only when a time limit cut the search short).
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    a_total = m * n
    if m < 3 or n < 3:
        return a_total, np.ones((m, n), dtype=np.uint8), True

    row_idx, col_idx = [], []
    k = 0
    for r in combinations(range(m), 3):
        for c in combinations(range(n), 3):
            for i in r:
                for j in c:
                    row_idx.append(k)
                    col_idx.append(i * n + j)
            k += 1
    a_mat = csr_matrix((np.ones(len(row_idx)), (row_idx, col_idx)), shape=(k, a_total))
    options = {"disp": False}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    res = milp(
        c=-np.ones(a_total),
        constraints=LinearConstraint(a_mat, -np.inf, 8),
        integrality=np.ones(a_total),
        bounds=Bounds(0, 1),
        options=options,
    )
    if res.x is None:
        raise RuntimeError(f"ILP for Z({m},{n},3,3) returned no solution: {res.message}")
    board = np.rint(res.x).astype(np.uint8).reshape(m, n)
    return int(board.sum()), board, bool(res.status == 0)


def optimum(m: int, n: int) -> int:
    """Z(m, n, 3, 3). Uses the verified table when possible, else solves the ILP."""
    key = (min(m, n), max(m, n))
    if key[0] < 3:
        return m * n
    if key in VERIFIED:
        return VERIFIED[key]
    if key not in _cache:
        value, _, proven = solve_optimum(*key)
        if not proven:
            raise RuntimeError(f"could not prove optimality for Z{key}")
        _cache[key] = value
    return _cache[key]
