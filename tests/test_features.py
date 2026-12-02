import numpy as np
import pytest

from zgame.board import (
    board_to_rows,
    count_violations,
    count_violations_bruteforce,
    rows_to_board,
    safe_add_masks,
)
from zgame.features import ALL_FEATURES, MOVE_COST, compute_features, rollout_fill


def bf_score(board):
    return int(board.sum()) if count_violations_bruteforce(board) == 0 else 0


def bf_best_within(board, k, used=1, taken=frozenset()):
    """Best (score - MOVE_COST * moves used) over every state visited by a line of
    <= k further moves that never re-toggles a cell in `taken`; `used` moves were
    already spent to get here."""
    best = bf_score(board) - MOVE_COST * used
    if k == 0:
        return best
    m, n = board.shape
    for i in range(m):
        for j in range(n):
            if (i, j) in taken:
                continue
            board[i, j] ^= 1
            best = max(best, bf_best_within(board, k - 1, used + 1, taken | {(i, j)}))
            board[i, j] ^= 1
    return best


def bf_safe(board):
    if count_violations_bruteforce(board) > 0:
        return 0
    m, n = board.shape
    total = 0
    for i in range(m):
        for j in range(n):
            if board[i, j] == 0:
                board[i, j] = 1
                total += count_violations_bruteforce(board) == 0
                board[i, j] = 0
    return total


def near_bf(board):
    from itertools import combinations

    m, n = board.shape
    return sum(
        int(board[np.ix_(r, c)].sum() == 8)
        for r in combinations(range(m), 3)
        for c in combinations(range(n), 3)
    )


def sample_boards(rng, m, n, count):
    boards = []
    for _ in range(count):
        p = rng.choice([0.3, 0.6, 0.75, 0.85, 0.95])
        boards.append((rng.random((m, n)) < p).astype(np.uint8))
    return np.stack(boards)


@pytest.mark.parametrize("m,n,count", [(3, 3, 6), (4, 4, 6), (3, 5, 4), (4, 5, 3)])
def test_static_and_lookahead_features_match_bruteforce(m, n, count):
    rng = np.random.default_rng(m * 10 + n)
    boards = sample_boards(rng, m, n, count)
    # include an empty board, a full board and an optimal-looking sparse board
    boards[0] = 0
    boards[1] = 1
    names = ["ones", "viol", "score", "near", "safe", "look2", "look3"]
    fb = compute_features(board_to_rows(boards), m, n, names)
    for s, board in enumerate(boards):
        assert fb.info["viol"][s] == count_violations_bruteforce(board)
        assert fb.info["score"][s] == bf_score(board)
        assert fb.info["safe"][s] == bf_safe(board.copy())
        assert fb.stay[s, names.index("score")] == bf_score(board)
        assert fb.stay[s, names.index("look3")] == bf_score(board)
        for a in range(m * n):
            i, j = divmod(a, n)
            nxt = board.copy()
            nxt[i, j] ^= 1
            assert fb.col("ones")[s, a] == (1 if nxt[i, j] else -1)
            assert fb.col("viol")[s, a] == count_violations_bruteforce(nxt)
            assert fb.col("score")[s, a] == bf_score(nxt)
            assert fb.col("near")[s, a] == near_bf(nxt)
            assert fb.col("safe")[s, a] == bf_safe(nxt.copy())
            first = frozenset({(i, j)})
            assert np.isclose(fb.col("look2")[s, a], bf_best_within(nxt.copy(), 1, 1, first), atol=1e-5)
            assert np.isclose(fb.col("look3")[s, a], bf_best_within(nxt.copy(), 2, 1, first), atol=1e-5)


def test_chunking_does_not_change_results():
    rng = np.random.default_rng(3)
    rows = board_to_rows(sample_boards(rng, 4, 4, 9))
    names = ["ones", "viol", "score", "near", "safe", "look2", "look3"]
    a = compute_features(rows, 4, 4, names, chunk_size=2)
    b = compute_features(rows, 4, 4, names, chunk_size=100)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.stay, b.stay)
    for k in a.info:
        assert np.array_equal(a.info[k], b.info[k])


def test_look3_sees_remove_one_add_two():
    # 4x4 with zeros at (0,0),(0,1),(1,0),(1,1): 12 ones, maximal? Check that look3 finds
    # an improvement exactly when brute force does, and rules-level look1 does not.
    board = np.ones((4, 4), dtype=np.uint8)
    board[:2, :2] = 0
    fb = compute_features(board_to_rows(board[None]), 4, 4, ["score", "look3"])
    bf = bf_best_within(board.copy(), 3, used=0)  # best over all lines of <= 3 moves
    assert np.isclose(max(fb.col("look3").max(), bf_score(board)), bf, atol=1e-5)
    # the board is maximal (no single move scores more) but three moves do better
    assert fb.col("score").max() < bf_score(board) and fb.col("look3").max() > bf_score(board)


def test_rollout_fill_reaches_maximal_clean_boards():
    rng = np.random.default_rng(0)
    rows = np.zeros((50, 5), dtype=np.uint8)
    added = rollout_fill(rows, 5, None, rng)
    assert (added >= 14).all() and (added <= 20).all()  # 20 = Z(5,5,3,3)
    # replay to check maximality: rollout_fill works on a copy, so redo it deterministically
    rng = np.random.default_rng(0)
    rows2 = rows.copy()
    out = rows2.copy()
    # one long manual rollout mirrors the function and must end with no safe cell
    for _ in range(40):
        safe = safe_add_masks(out, 5)
        bits = rows_to_board(safe, 5).reshape(len(out), -1).astype(bool)
        if not bits.any():
            break
        for r in range(len(out)):
            cells = np.flatnonzero(bits[r])
            if len(cells):
                c = rng.choice(cells)
                out[r, c // 5] |= 1 << (c % 5)
    assert (count_violations(out) == 0).all()
    assert (rows_to_board(safe_add_masks(out, 5), 5).sum((1, 2)) == 0).all()


def test_rollout_feature_bounds_and_depth():
    rng = np.random.default_rng(5)
    boards = sample_boards(rng, 5, 5, 6)
    boards[0] = 0
    rows = board_to_rows(boards)
    fb = compute_features(rows, 5, 5, ["score", "viol", "rollout"], rollout_k=6, rollout_depth=3,
                          rng=np.random.default_rng(1))
    score, viol, roll = fb.col("score"), fb.col("viol"), fb.col("rollout")
    assert np.allclose(roll[viol > 0], -MOVE_COST)
    clean = viol == 0
    assert (roll[clean] >= score[clean] - MOVE_COST - 1e-6).all()
    assert (roll[clean] <= score[clean] + 3).all()
    # from the empty board every add leaves room for 3 more safe adds: 4 ones in 4 moves
    assert np.allclose(roll[0], 4 - 4 * MOVE_COST)
    # deterministic given the generator
    fb2 = compute_features(rows, 5, 5, ["score", "viol", "rollout"], rollout_k=6, rollout_depth=3,
                           rng=np.random.default_rng(1))
    assert np.array_equal(fb.X, fb2.X)


def test_habit_features():
    rows = np.zeros((2, 3), dtype=np.uint8)
    fb = compute_features(rows, 3, 4, ["h_dist", "h_same", "h_line", "h_read"], prev=np.array([-1, 5]))
    assert not fb.X[0].any()  # no previous move -> all zero
    d, same, line, read = (fb.col(k)[1] for k in ["h_dist", "h_same", "h_line", "h_read"])
    # previous cell 5 = (row 1, col 1) on a 3x4 board
    assert d[5] == 0 and d[6] == 1 and np.isclose(d[0], np.sqrt(2))
    assert same.tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    assert line.tolist() == [0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0]
    assert read.tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]


def test_column_sweep_and_unevenness_features():
    rows = np.zeros((3, 3), dtype=np.uint8)
    fb = compute_features(rows, 3, 4, ["h_down"], prev=np.array([-1, 5, 9]))
    assert not fb.X[0].any()
    assert fb.col("h_down")[1].argmax() == 9 and fb.col("h_down")[1].sum() == 1   # (1,1) -> (2,1)
    assert fb.col("h_down")[2].argmax() == 2 and fb.col("h_down")[2].sum() == 1   # bottom of column 1 -> top of column 2
    assert not compute_features(rows[:1], 3, 4, ["h_down"], prev=np.array([11])).X.any()  # last square: nowhere to go

    board = np.array([[1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    fb = compute_features(board_to_rows(board[None]), 3, 4, ["imbal"])
    expect = lambda b: b.sum(1).var() + b.sum(0).var()  # noqa: E731
    assert np.isclose(fb.stay[0, 0], expect(board))
    for a in range(12):
        nxt = board.copy()
        nxt[a // 4, a % 4] ^= 1
        assert np.isclose(fb.X[0, a, 0], expect(nxt))
    even = np.eye(3, dtype=np.uint8)
    assert compute_features(board_to_rows(even[None]), 3, 3, ["imbal"]).stay[0, 0] == 0


def test_llm_feature_passthrough_and_nan_default():
    rows = np.zeros((2, 3), dtype=np.uint8)
    fb = compute_features(rows, 3, 3, ["llm"])
    assert np.isnan(fb.X).all() and np.isnan(fb.stay).all()

    def fake(r):
        return np.full((len(r), 9), 0.25, dtype=np.float32), np.full(len(r), 0.5, dtype=np.float32)

    fb = compute_features(rows, 3, 3, ["llm"], llm_fn=fake)
    assert np.allclose(fb.X, 0.25) and np.allclose(fb.stay, 0.5)


def test_unknown_feature_rejected():
    with pytest.raises(ValueError):
        compute_features(np.zeros((1, 3), dtype=np.uint8), 3, 3, ["nope"])
    assert "look3" in ALL_FEATURES
