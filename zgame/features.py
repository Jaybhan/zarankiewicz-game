"""Move features: everything an evaluation function may look at.

For a batch of S board states (row bitmasks, shape (S, m)) this module computes,
for every one of the A = m*n possible moves ("toggle cell a"), a set of named
features of the board that the move would produce. Evaluation functions are
weighted sums of these features (see zgame/evaluators.py); the softmax policy
and the likelihood of human moves are built on top.

Feature definitions (s = current board, s' = board after toggling the cell):

  ones     +1 if the move switches a cell on, -1 if it switches one off
           (= #ones(s') - #ones(s))
  viol     number of violations in s'
  score    game score of s': #ones(s') if s' has no violation, else 0
  near     number of 3x3 submatrices of s' holding exactly 8 ones
  safe     number of empty cells of s' that could still be switched on without
           creating a violation (0 if s' is already violating)
  look2    best score reachable within 2 moves, this one included
  look3    best score reachable within 3 moves, this one included
  rollout  mean score after `rollout_k` random "fill" rollouts from s': keep
           switching on a random safe cell, at most `rollout_depth` times

The search features only consider lines of play that never toggle the same cell
twice ("make a move, then take it back" is not a plan), and they charge a tiny
cost (MOVE_COST per move used) so that, among lines reaching the same score,
the shorter one is preferred. Without these two conventions a searching player
rates every move as being about as good as standing still and never settles.
  llm      rating in [0, 1] from a language model (supplied by the caller)
  h_dist   Euclidean distance from the previously toggled cell (0 on move 1)
  h_same   1 if the move re-toggles the previous cell (an undo)
  h_line   1 if the cell shares a row or column with the previous cell
  imbal    unevenness of s': variance of the number of ones per row plus the
           variance per column (0 when every row and every column is equally full)
  h_read   1 if the cell is the next one in reading order after the previous
  h_down   1 if the cell is the next one going down the column (then on to
           the top of the next column)

Every feature also has a "stay" value: what the evaluation would be if the
player stopped on the current board instead of moving. Static evaluations
(ones, viol, score, near) are simply evaluated on s; forward-looking ones
(safe, look2, look3, rollout) collapse to what stopping actually yields.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .board import (
    cell_triples,
    count_near_violations,
    count_ones,
    count_violations,
    has_violation,
    row_triples,
    safe_add_masks,
    toggle_masks,
)

BASE_FEATURES = ["ones", "viol", "score", "near", "safe", "look2", "look3", "rollout", "llm", "imbal"]
HABIT_FEATURES = ["h_dist", "h_same", "h_line", "h_read", "h_down"]
ALL_FEATURES = BASE_FEATURES + HABIT_FEATURES

_NEEDS_PAIRS = {"safe", "look2", "look3"}

MOVE_COST = 0.01  # per-move tie-breaker used by look2 / look3 / rollout


@dataclass
class FeatureBatch:
    names: list[str]
    X: np.ndarray  # (S, A, F) float32: feature f of the board after move a
    stay: np.ndarray  # (S, F) float32: feature f of stopping on the current board
    info: dict[str, np.ndarray] = field(default_factory=dict)  # per-state facts

    def col(self, name: str) -> np.ndarray:
        return self.X[:, :, self.names.index(name)]


def rollout_fill(rows: np.ndarray, n: int, depth: int | None, rng: np.random.Generator) -> np.ndarray:
    """Random "fill" rollouts on violation-free boards.

    Repeatedly switches on a uniformly random safe empty cell, at most `depth`
    times (None = until no safe cell is left). Returns the number of cells
    added to each board, shape (R,).
    """
    rows = rows.copy()
    r_total, m = rows.shape
    added = np.zeros(r_total, dtype=np.int64)
    active = np.ones(r_total, dtype=bool)
    shifts = np.arange(n)
    step = 0
    while active.any() and (depth is None or step < depth):
        idx = np.flatnonzero(active)
        safe = safe_add_masks(rows[idx], n)
        bits = ((safe[:, :, None] >> shifts) & 1).astype(bool).reshape(len(idx), m * n)
        any_safe = bits.any(1)
        keys = rng.random(bits.shape)
        keys[~bits] = -1.0
        choice = keys.argmax(1)
        go, ch = idx[any_safe], choice[any_safe]
        rows[go, ch // n] |= (1 << (ch % n)).astype(rows.dtype)
        added[go] += 1
        active[idx[~any_safe]] = False
        step += 1
    return added


def _chunk_size(m: int, n: int, names, itemsize: int, budget_bytes: float = 48e6) -> int:
    a_total = m * n
    n_tri = max(1, len(row_triples(m)))
    if "look3" in names:
        boards = a_total * (a_total - 1) * (a_total - 2) // 6
    elif _NEEDS_PAIRS & set(names):
        boards = a_total * a_total
    else:
        boards = a_total
    per_state = boards * n_tri * itemsize * 4  # a few temporaries of this size are alive at once
    if "rollout" in names:
        per_state = max(per_state, a_total * 8 * a_total * 16)
    return int(max(1, min(4096, budget_bytes // per_state)))


def compute_features(
    rows,
    m: int,
    n: int,
    names,
    *,
    prev=None,
    rng: np.random.Generator | None = None,
    rollout_k: int = 8,
    rollout_depth: int | None = 4,
    llm_fn=None,
    chunk_size: int | None = None,
) -> FeatureBatch:
    """Compute the requested features for every move from every state.

    rows     (S, m) row bitmasks
    prev     (S,) index of the previously toggled cell, -1 if none (habit features)
    llm_fn   callable(rows_chunk) -> (ratings (s, A), stop (s,)); NaN where unknown
    """
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != m:
        raise ValueError(f"rows must have shape (S, {m}); got {rows.shape}")
    names = list(names)
    unknown = set(names) - set(ALL_FEATURES)
    if unknown:
        raise ValueError(f"unknown features: {sorted(unknown)}")
    s_total, a_total = rows.shape[0], m * n
    if prev is None:
        prev = np.full(s_total, -1, dtype=np.int64)
    prev = np.asarray(prev, dtype=np.int64)
    if rng is None:
        rng = np.random.default_rng(0)
    if chunk_size is None:
        chunk_size = _chunk_size(m, n, names, rows.dtype.itemsize)

    x_out = np.zeros((s_total, a_total, len(names)), dtype=np.float32)
    stay_out = np.zeros((s_total, len(names)), dtype=np.float32)
    info_keys = ["ones", "viol", "score", "near", "safe", "unsafe", "best1"]
    info = {k: np.zeros(s_total, dtype=np.int64) for k in info_keys}

    for lo in range(0, s_total, chunk_size):
        hi = min(s_total, lo + chunk_size)
        x, stay, inf = _features_chunk(
            rows[lo:hi], m, n, names, prev[lo:hi], rng, rollout_k, rollout_depth, llm_fn
        )
        x_out[lo:hi], stay_out[lo:hi] = x, stay
        for k in info_keys:
            info[k][lo:hi] = inf[k]
    return FeatureBatch(names=names, X=x_out, stay=stay_out, info=info)


def _features_chunk(rows, m, n, names, prev, rng, rollout_k, rollout_depth, llm_fn):
    s_total, a_total = rows.shape[0], m * n
    need = set(names)
    tog = toggle_masks(m, n)
    cells = np.arange(a_total)
    cell_r, cell_c = cells // n, cells % n

    bit = ((rows[:, cell_r] >> cell_c) & 1).astype(np.int64)  # (S, A) current cell values
    delta = 1 - 2 * bit  # +1 for an add, -1 for a removal
    ones0 = count_ones(rows)
    viol0 = count_violations(rows)
    score0 = np.where(viol0 == 0, ones0, 0)
    near0 = count_near_violations(rows)

    succ = rows[:, None, :] ^ tog[None, :, :]  # (S, A, m)
    viol1 = count_violations(succ)
    ones1 = ones0[:, None] + delta
    score1 = np.where(viol1 == 0, ones1, 0)
    is_zero = bit == 0

    info = {
        "ones": ones0,
        "viol": viol0,
        "score": score0,
        "near": near0,
        "safe": (is_zero & (viol1 == 0)).sum(1),
        "unsafe": (is_zero & (viol1 > 0)).sum(1),
        "best1": score1.max(1),
    }

    score2 = viol2_ok = None
    if need & _NEEDS_PAIRS:
        succ2 = succ[:, :, None, :] ^ tog[None, None, :, :]  # (S, A, A, m); diagonal = s itself
        viol2_ok = ~has_violation(succ2)
        ones2 = ones0[:, None, None] + delta[:, :, None] + delta[:, None, :]
        ones2[:, cells, cells] = ones0[:, None]
        score2 = np.where(viol2_ok, ones2, 0)
        del succ2

    x = np.zeros((s_total, a_total, len(names)), dtype=np.float32)
    stay = np.zeros((s_total, len(names)), dtype=np.float32)

    for f, name in enumerate(names):
        if name == "ones":
            x[:, :, f] = delta
        elif name == "viol":
            x[:, :, f] = viol1
            stay[:, f] = viol0
        elif name == "score":
            x[:, :, f] = score1
            stay[:, f] = score0
        elif name == "near":
            x[:, :, f] = count_near_violations(succ)
            stay[:, f] = near0
        elif name == "safe":
            # b != a keeps its value after move a, so "b can be added to s+a" <=> s+a+b is clean
            ok = viol2_ok & is_zero[:, None, :]
            ok[:, cells, cells] = False
            safe = ok.sum(2)
            # a removed cell can be re-added iff the current board was clean
            safe += ((bit == 1) & (viol0[:, None] == 0)).astype(np.int64)
            x[:, :, f] = np.where(viol1 == 0, safe, 0)
        elif name == "look2":
            x[:, :, f] = _look2(score1, score2)
            stay[:, f] = score0
        elif name == "look3":
            x[:, :, f] = _look3(rows, m, n, delta, ones0, score1, score2)
            stay[:, f] = score0
        elif name == "rollout":
            x[:, :, f] = _rollout_values(succ, viol1, ones1, n, rollout_k, rollout_depth, rng)
            stay[:, f] = score0
        elif name == "llm":
            if llm_fn is None:
                x[:, :, f] = np.nan
                stay[:, f] = np.nan
            else:
                ratings, stop = llm_fn(rows)
                x[:, :, f] = ratings
                stay[:, f] = stop
        elif name == "imbal":
            x[:, :, f] = _imbalance(succ, n)
            stay[:, f] = _imbalance(rows, n)
        elif name in ("h_dist", "h_same", "h_line", "h_read", "h_down"):
            has_prev = prev >= 0
            p = np.where(has_prev, prev, 0)
            pr, pc = p // n, p % n
            same = cells[None, :] == p[:, None]
            if name == "h_dist":
                val = np.sqrt((cell_r[None, :] - pr[:, None]) ** 2 + (cell_c[None, :] - pc[:, None]) ** 2)
            elif name == "h_same":
                val = same
            elif name == "h_line":
                val = ((cell_r[None, :] == pr[:, None]) | (cell_c[None, :] == pc[:, None])) & ~same
            elif name == "h_read":
                val = cells[None, :] == (p + 1)[:, None]
            else:  # h_down: the square below, or the top of the next column
                below = np.where(p + n < a_total, p + n, np.where(pc + 1 < n, pc + 1, -1))
                val = cells[None, :] == below[:, None]
            x[:, :, f] = np.where(has_prev[:, None], val, 0)
    return x, stay, info


def _imbalance(boards, n):
    """Variance of ones per row plus variance of ones per column, for boards (..., m)."""
    per_row = np.bitwise_count(boards).astype(np.float64)
    bits = (boards[..., None] >> np.arange(n)) & 1
    per_col = bits.sum(-2).astype(np.float64)
    return per_row.var(-1) + per_col.var(-1)


def _look2(score1, score2):
    """Best (score - MOVE_COST * moves used) over lines of at most two moves that
    start with a and never toggle the same cell twice: s^{a}, then s^{a,b}."""
    pair_best = score2.copy()
    cells = np.arange(score2.shape[1])
    pair_best[:, cells, cells] = 0  # the diagonal is "toggle a twice", not a line of play
    return np.maximum(score1 - MOVE_COST, pair_best.max(2) - 2 * MOVE_COST)


def _look3(rows, m, n, delta, ones0, score1, score2):
    """Same as _look2 with a third move: also s^{a,b,c} for distinct cells."""
    best = _look2(score1, score2)
    if m * n >= 3:
        trip, masks, containing = cell_triples(m, n)
        succ3 = rows[:, None, :] ^ masks[None, :, :]  # (S, C, m)
        clean = ~has_violation(succ3)
        ones3 = ones0[:, None] + delta[:, trip[:, 0]] + delta[:, trip[:, 1]] + delta[:, trip[:, 2]]
        score3 = np.where(clean, ones3, 0)
        best = np.maximum(best, score3[:, containing].max(2) - 3 * MOVE_COST)
    return best


def _rollout_values(succ, viol1, ones1, n, k, depth, rng):
    """Mean (score - MOVE_COST * moves used) after k random-fill rollouts from each successor."""
    s_total, a_total, m = succ.shape
    out = np.full((s_total, a_total), -MOVE_COST, dtype=np.float64)  # violating successor: score 0
    clean = viol1 == 0
    if not clean.any():
        return out
    added = np.zeros(int(clean.sum()))
    if k > 0:
        rep = np.repeat(succ[clean], k, axis=0)
        added = rollout_fill(rep, n, depth, rng).reshape(-1, k).mean(1)
    out[clean] = ones1[clean] + added - MOVE_COST * (1 + added)
    return out


def state_info(rows, m: int, n: int) -> dict[str, np.ndarray]:
    """Cheap per-state facts (ones, viol, score, near, safe, unsafe, best1)."""
    return compute_features(rows, m, n, ["score"]).info
