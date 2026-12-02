from itertools import combinations

import numpy as np
import pytest

from zgame.board import (
    apply_moves,
    board_to_rows,
    board_to_str,
    count_near_violations,
    count_ones,
    count_violations,
    count_violations_bruteforce,
    has_violation,
    rows_to_board,
    safe_add_masks,
    score,
    str_to_board,
    violation_cells,
)
from zgame.optimum import VERIFIED, optimum, solve_optimum


def random_boards(rng, m, n, count, density=None):
    out = []
    for _ in range(count):
        p = rng.uniform(0.2, 0.95) if density is None else density
        out.append((rng.random((m, n)) < p).astype(np.uint8))
    return out


@pytest.mark.parametrize("m,n", [(3, 3), (4, 4), (4, 6), (5, 5), (6, 6), (5, 9), (3, 17)])
def test_roundtrip_and_counts_match_bruteforce(m, n):
    rng = np.random.default_rng(m * 100 + n)
    boards = random_boards(rng, m, n, 40)
    rows = board_to_rows(np.stack(boards))
    assert (rows_to_board(rows, n) == np.stack(boards)).all()
    viol = count_violations(rows)
    for b, v, r in zip(boards, viol, rows):
        assert v == count_violations_bruteforce(b)
        assert count_ones(r) == b.sum()
        assert bool(has_violation(r)) == (v > 0)
        assert score(r) == (b.sum() if v == 0 else 0)
        assert str_to_board(board_to_str(b)).tolist() == b.tolist()


def near_bruteforce(board):
    m, n = board.shape
    return sum(
        int(board[np.ix_(r, c)].sum() == 8)
        for r in combinations(range(m), 3)
        for c in combinations(range(n), 3)
    )


@pytest.mark.parametrize("m,n", [(3, 3), (4, 5), (6, 6)])
def test_near_violations_match_bruteforce(m, n):
    rng = np.random.default_rng(7)
    for b in random_boards(rng, m, n, 30):
        assert count_near_violations(board_to_rows(b)) == near_bruteforce(b)


@pytest.mark.parametrize("m,n", [(3, 3), (4, 4), (5, 6), (6, 6)])
def test_safe_add_masks_match_bruteforce(m, n):
    rng = np.random.default_rng(11)
    for b in random_boards(rng, m, n, 30):
        base = count_violations_bruteforce(b)
        expected = np.zeros((m, n), dtype=np.uint8)
        for i in range(m):
            for j in range(n):
                if b[i, j] == 0:
                    b2 = b.copy()
                    b2[i, j] = 1
                    expected[i, j] = count_violations_bruteforce(b2) == base
        got = rows_to_board(safe_add_masks(board_to_rows(b), n), n)
        assert (got == expected).all()


def test_violation_cells_and_full_board():
    full = np.ones((4, 4), dtype=np.uint8)
    assert count_violations(board_to_rows(full)) == 16  # C(4,3)^2
    assert violation_cells(full).all()
    # rows 0,1,3 x cols 0,2,3 is the only violation here
    b = np.zeros((4, 4), dtype=np.uint8)
    b[np.ix_([0, 1, 3], [0, 2, 3])] = 1
    b[2, 1] = 1
    assert count_violations(board_to_rows(b)) == 1
    mask = violation_cells(b)
    assert mask.sum() == 9 and not mask[2, 1]


def test_apply_moves_toggles():
    b = apply_moves(3, 3, [(0, 0), (1, 1), (0, 0), (2, 2)])
    assert b.tolist() == [[0, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_optimum_table_small_cases_resolve():
    # re-prove the cheap entries; the rest of the table is covered by scripts/verify_optima.py
    for key in [(3, 3), (3, 5), (4, 4), (4, 6), (5, 5)]:
        value, board, proven = solve_optimum(*key)
        assert proven and value == VERIFIED[key]
        assert count_violations(board_to_rows(board)) == 0
    assert optimum(6, 4) == optimum(4, 6) == VERIFIED[(4, 6)]
    assert optimum(2, 9) == 18  # no 3x3 submatrix exists


def test_diagonal_construction_is_optimal_for_4x4():
    b = np.ones((4, 4), dtype=np.uint8)
    for i in range(3):
        b[i, i] = 0
    assert score(board_to_rows(b)) == 13 == optimum(4, 4)
