"""Simulated players.

A player scores every possible move with an evaluation function (a weighted sum
of move features) and samples a move from the softmax of those scores. Stopping
is one more option whose value is the evaluation of staying on the current
board:

    u         = value(stay) - log sum_a exp(value(a))
    P(stop)   = sigmoid(stop_bias + stop_slope * u)
    P(a | go) = softmax(value)_a

With stop_bias = 0 and stop_slope = 1 this is exactly a softmax over the m*n
moves plus "stop". `greedy=True` is the zero-temperature limit: play a best
move (ties broken at random) and stop as soon as no move beats staying.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, logsumexp

from .board import count_ones, count_violations, dtype_for, toggle_masks
from .features import compute_features


@dataclass
class SimResult:
    m: int
    n: int
    final_rows: np.ndarray  # (G, m)
    final_score: np.ndarray  # (G,)
    best_score: np.ndarray  # (G,) best score of any board visited
    n_moves: np.ndarray  # (G,)
    end_reason: np.ndarray  # (G,) "submit" | "out_of_moves"
    moves: list[list[int]] = field(default_factory=list)  # cell indices, if recorded


def simulate(
    m: int,
    n: int,
    features,
    weights,
    *,
    n_games: int,
    max_moves: int,
    rng: np.random.Generator,
    stop_bias=0.0,
    stop_slope=1.0,
    lapse: float = 0.0,
    greedy: bool = False,
    allow_stop: bool = True,
    record: bool = True,
    llm_fn=None,
    rollout_k: int = 8,
    rollout_depth: int | None = 4,
    start_rows=None,
) -> SimResult:
    """Play `n_games` games in parallel.

    weights    (F,) or (G, F) array, or callable(step, info, active) -> (len(active), F)
               where info holds per-active-game arrays (ones, viol, score, safe, ...)
    stop_bias, stop_slope   scalars or (G,) arrays
    lapse      probability that a move is picked uniformly at random instead
    """
    features = list(features)
    g_total, a_total = n_games, m * n
    tog = toggle_masks(m, n)
    rows = np.zeros((g_total, m), dtype=dtype_for(n)) if start_rows is None else np.array(start_rows)
    prev = np.full(g_total, -1, dtype=np.int64)
    n_moves = np.zeros(g_total, dtype=np.int64)
    active = np.ones(g_total, dtype=bool)
    reason = np.full(g_total, "out_of_moves", dtype=object)
    best = np.where(count_violations(rows) == 0, count_ones(rows), 0)
    moves: list[list[int]] = [[] for _ in range(g_total)]
    stop_bias = np.broadcast_to(np.asarray(stop_bias, dtype=float), (g_total,))
    stop_slope = np.broadcast_to(np.asarray(stop_slope, dtype=float), (g_total,))
    static_w = None
    if not callable(weights):
        static_w = np.broadcast_to(np.asarray(weights, dtype=float), (g_total, len(features)))

    step = 0
    while active.any():
        act = np.flatnonzero(active)
        fb = compute_features(
            rows[act], m, n, features, prev=prev[act], rng=rng, llm_fn=llm_fn,
            rollout_k=rollout_k, rollout_depth=rollout_depth,
        )
        w = weights(step, fb.info, act) if callable(weights) else static_w[act]
        w = np.asarray(w, dtype=float)
        x = np.nan_to_num(fb.X.astype(float), nan=0.0)
        stay_feat = np.nan_to_num(fb.stay.astype(float), nan=0.0)
        logits = np.einsum("gaf,gf->ga", x, w) if features else np.zeros((len(act), a_total))
        stay = (stay_feat * w).sum(1) if features else np.zeros(len(act))

        if greedy:
            top = logits.max(1)
            stop = stay >= top - 1e-9
            keys = rng.random(logits.shape)
            keys[logits < top[:, None] - 1e-9] = -1.0
            action = keys.argmax(1)
        else:
            u = stay - logsumexp(logits, axis=1)
            stop = rng.random(len(act)) < expit(stop_bias[act] + stop_slope[act] * u)
            action = (logits + rng.gumbel(size=logits.shape)).argmax(1)
        if lapse > 0:
            slip = rng.random(len(act)) < lapse
            action = np.where(slip, rng.integers(0, a_total, size=len(act)), action)
        if not allow_stop:
            stop[:] = False

        stopping = act[stop]
        reason[stopping] = "submit"
        active[stopping] = False

        going, a = act[~stop], action[~stop]
        rows[going] ^= tog[a]
        prev[going] = a
        n_moves[going] += 1
        if record:
            for g, cell in zip(going.tolist(), a.tolist()):
                moves[g].append(cell)
        sc = np.where(count_violations(rows[going]) == 0, count_ones(rows[going]), 0)
        best[going] = np.maximum(best[going], sc)
        active[going[n_moves[going] >= max_moves]] = False
        step += 1

    final_score = np.where(count_violations(rows) == 0, count_ones(rows), 0)
    return SimResult(m, n, rows, final_score, best, n_moves, reason.astype(str), moves if record else [])
