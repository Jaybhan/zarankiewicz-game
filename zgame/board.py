"""Core rules of the Zarankiewicz game Z(m, n, 3, 3).

A board is an m x n grid of 0/1. A *violation* is a choice of 3 rows and 3
columns whose 9 crossing cells are all 1 (a K_{3,3} in the bipartite graph of
rows vs. columns). The score of a board is its number of ones if it has no
violation, and 0 otherwise.

Boards are stored as **row bitmasks**: an array of shape (..., m) of unsigned
ints where bit j of rows[..., i] is the value of cell (i, j). Every function is
vectorised over the leading dimensions, so the same code scores one board or a
million of them.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np

MAX_N = 32  # widest board supported by the bitmask representation

_COMB2 = np.array([comb(i, 2) for i in range(MAX_N + 1)], dtype=np.int32)
_COMB3 = np.array([comb(i, 3) for i in range(MAX_N + 1)], dtype=np.int32)


# --------------------------------------------------------------------------
# representation helpers
# --------------------------------------------------------------------------
def dtype_for(n: int):
    """Smallest unsigned dtype that can hold an n-column row mask."""
    if n <= 8:
        return np.uint8
    if n <= 16:
        return np.uint16
    if n <= MAX_N:
        return np.uint32
    raise ValueError(f"boards wider than {MAX_N} columns are not supported")


def empty_rows(m: int, n: int, batch: tuple = ()) -> np.ndarray:
    return np.zeros((*batch, m), dtype=dtype_for(n))


def board_to_rows(board) -> np.ndarray:
    """(..., m, n) array of 0/1  ->  (..., m) row bitmasks."""
    board = np.asarray(board)
    n = board.shape[-1]
    weights = np.array([1 << j for j in range(n)], dtype=np.uint64)
    return (board.astype(np.uint64) * weights).sum(-1).astype(dtype_for(n))


def rows_to_board(rows, n: int) -> np.ndarray:
    """(..., m) row bitmasks  ->  (..., m, n) uint8 array of 0/1."""
    rows = np.asarray(rows).astype(np.uint64)
    shifts = np.arange(n, dtype=np.uint64)
    return ((rows[..., None] >> shifts) & np.uint64(1)).astype(np.uint8)


def board_to_str(board) -> str:
    """2-D 0/1 array -> '0110/1001/...' (rows top to bottom, columns left to right)."""
    board = np.asarray(board)
    return "/".join("".join(str(int(v)) for v in row) for row in board)


def str_to_board(s: str) -> np.ndarray:
    rows = s.strip().split("/")
    width = {len(r) for r in rows}
    if len(width) != 1 or not all(ch in "01" for r in rows for ch in r):
        raise ValueError(f"malformed board string: {s!r}")
    return np.array([[int(ch) for ch in r] for r in rows], dtype=np.uint8)


def rows_key(rows, n: int) -> str:
    """Canonical string key of a single board given as row masks."""
    return board_to_str(rows_to_board(np.asarray(rows), n))


# --------------------------------------------------------------------------
# cached index tables
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def row_triples(m: int) -> np.ndarray:
    return np.array(list(combinations(range(m), 3)), dtype=np.intp).reshape(-1, 3)


@lru_cache(maxsize=None)
def row_pairs(m: int) -> np.ndarray:
    return np.array(list(combinations(range(m), 2)), dtype=np.intp).reshape(-1, 2)


@lru_cache(maxsize=None)
def pairs_excluding(m: int) -> tuple:
    """For each row i, the indices (into row_pairs(m)) of pairs not containing i."""
    pairs = row_pairs(m)
    return tuple(np.flatnonzero((pairs[:, 0] != i) & (pairs[:, 1] != i)) for i in range(m))


@lru_cache(maxsize=None)
def toggle_masks(m: int, n: int) -> np.ndarray:
    """(A, m) array: XOR-ing row masks with toggle_masks[a] flips cell a = i*n + j."""
    t = np.zeros((m * n, m), dtype=dtype_for(n))
    for a in range(m * n):
        t[a, a // n] = 1 << (a % n)
    return t


@lru_cache(maxsize=None)
def cell_triples(m: int, n: int):
    """All unordered triples of cells and, for each cell, the triples containing it.

    Returns (trip, masks, containing):
      trip        (C, 3)  cell indices
      masks       (C, m)  XOR mask that toggles the three cells
      containing  (A, C(A-1, 2)) indices into trip
    """
    a_total = m * n
    trip = np.array(list(combinations(range(a_total), 3)), dtype=np.intp).reshape(-1, 3)
    tog = toggle_masks(m, n)
    masks = tog[trip[:, 0]] ^ tog[trip[:, 1]] ^ tog[trip[:, 2]]
    per_cell = comb(a_total - 1, 2)
    containing = np.zeros((a_total, per_cell), dtype=np.intp)
    fill = np.zeros(a_total, dtype=np.intp)
    for idx, (a, b, c) in enumerate(trip):
        for cell in (a, b, c):
            containing[cell, fill[cell]] = idx
            fill[cell] += 1
    assert (fill == per_cell).all()
    return trip, masks, containing


# --------------------------------------------------------------------------
# counting
# --------------------------------------------------------------------------
def count_ones(rows) -> np.ndarray:
    return np.bitwise_count(np.asarray(rows)).sum(-1, dtype=np.int64)


def _triple_common(rows: np.ndarray) -> np.ndarray:
    """Popcount of the columns shared by every triple of rows: (..., T) uint8."""
    tri = row_triples(rows.shape[-1])
    x = rows[..., tri[:, 0]]
    x = x & rows[..., tri[:, 1]]
    np.bitwise_and(x, rows[..., tri[:, 2]], out=x)
    return np.bitwise_count(x)


def count_violations(rows) -> np.ndarray:
    """Number of all-ones 3x3 submatrices (copies of K_{3,3})."""
    rows = np.asarray(rows)
    if rows.shape[-1] < 3:
        return np.zeros(rows.shape[:-1], dtype=np.int64)
    return _COMB3[_triple_common(rows)].sum(-1, dtype=np.int64)


def has_violation(rows) -> np.ndarray:
    rows = np.asarray(rows)
    if rows.shape[-1] < 3:
        return np.zeros(rows.shape[:-1], dtype=bool)
    return (_triple_common(rows) >= 3).any(-1)


def count_near_violations(rows) -> np.ndarray:
    """Number of 3x3 submatrices holding exactly 8 ones (one cell from a violation)."""
    rows = np.asarray(rows)
    if rows.shape[-1] < 3:
        return np.zeros(rows.shape[:-1], dtype=np.int64)
    tri = row_triples(rows.shape[-1])
    a, b, c = rows[..., tri[:, 0]], rows[..., tri[:, 1]], rows[..., tri[:, 2]]
    full = np.bitwise_count(a & b & c)
    two = np.bitwise_count((a & b & ~c) | (a & ~b & c) | (~a & b & c))
    return (_COMB2[full].astype(np.int64) * two).sum(-1)


def score(rows) -> np.ndarray:
    """Game score: number of ones if the board has no violation, else 0."""
    rows = np.asarray(rows)
    return np.where(has_violation(rows), 0, count_ones(rows))


def safe_add_masks(rows, n: int) -> np.ndarray:
    """(..., m) masks of empty cells that can be switched on without creating a
    *new* violation. (On a board that is already violating, nothing is "safe" in
    the sense of scoring points; callers handle that case.)"""
    rows = np.asarray(rows)
    m = rows.shape[-1]
    full = rows.dtype.type((1 << n) - 1)
    if m < 3:
        return ~rows & full
    pairs = row_pairs(m)
    pair_and = rows[..., pairs[:, 0]] & rows[..., pairs[:, 1]]  # (..., P)
    out = np.empty_like(rows)
    zero = rows.dtype.type(0)
    for i, idx in enumerate(pairs_excluding(m)):
        pa = pair_and[..., idx]
        # a pair of other rows blocks row i wherever it shares >= 2 ones with row i
        blocking = np.bitwise_count(pa & rows[..., i : i + 1]) >= 2
        unsafe = np.bitwise_or.reduce(np.where(blocking, pa, zero), axis=-1)
        out[..., i] = ~rows[..., i] & ~unsafe & full
    return out


def violation_cells(board) -> np.ndarray:
    """Boolean (m, n) mask of cells that take part in at least one violation.
    Reference implementation for a single board (used for tests and UI parity)."""
    board = np.asarray(board).astype(bool)
    m, n = board.shape
    mask = np.zeros((m, n), dtype=bool)
    for r in combinations(range(m), 3):
        common = board[r[0]] & board[r[1]] & board[r[2]]
        cols = np.flatnonzero(common)
        if len(cols) >= 3:
            mask[np.ix_(r, cols)] = True
    return mask


def count_violations_bruteforce(board) -> int:
    """Slow, obviously-correct violation count for testing."""
    board = np.asarray(board)
    m, n = board.shape
    total = 0
    for r in combinations(range(m), 3):
        for c in combinations(range(n), 3):
            if board[np.ix_(r, c)].all():
                total += 1
    return total


def apply_moves(m: int, n: int, moves) -> np.ndarray:
    """Replay a list of (row, col) toggles from the empty board; returns (m, n) uint8."""
    board = np.zeros((m, n), dtype=np.uint8)
    for r, c in moves:
        board[r, c] ^= 1
    return board
