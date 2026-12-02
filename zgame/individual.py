"""One participant at a time.

`person_fits` and `recovery_check` answer the project's question for a single
person: which of the candidate evaluation functions are they using, and could
this much data tell that candidate apart from its closest rival?

The rest describes what the person did round by round (probing, pauses,
restarts, trades, the order squares were visited in). Those are descriptions,
not part of the comparison between evaluation functions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluators as E
from .analysis import belief_shares, identify
from .board import board_to_rows, board_to_str
from .data import Dataset
from .decisions import PHASES, STOP, build_decisions, default_features
from .features import compute_features
from .fit import fit
from .sim import simulate

RESTART_FRACTION = 0.5  # a restart: squares on fall to this share of the peak since the last restart
RESTART_MIN_PEAK = 6  # ... once that peak was at least this many squares


def step_table(m: int, n: int, moves) -> pd.DataFrame:
    """One row per move with the board facts before and after it."""
    board = np.zeros((m, n), dtype=np.uint8)
    states, rows = [], []
    for r, c, t in moves:
        states.append(board_to_rows(board))
        is_add = board[r, c] == 0
        board[r, c] ^= 1
        rows.append({"r": r, "c": c, "cell": r * n + c, "is_add": bool(is_add), "t_s": t / 1000.0})
    states.append(board_to_rows(board))
    info = compute_features(np.stack(states), m, n, ["score"]).info
    out = pd.DataFrame(rows)
    k = len(out)
    out["ones_before"], out["ones_after"] = info["ones"][:k], info["ones"][1:]
    out["viol_before"], out["viol_after"] = info["viol"][:k], info["viol"][1:]
    out["score_before"], out["score_after"] = info["score"][:k], info["score"][1:]
    out["safe_before"], out["unsafe_before"] = info["safe"][:k], info["unsafe"][:k]
    out["gap_s"] = out["t_s"].diff().fillna(out["t_s"])
    same_next = (out["cell"].shift(-1) == out["cell"]).fillna(False)
    out["undone_next"] = same_next
    out["makes_violation_worse"] = out["is_add"] & (out["viol_after"] > out["viol_before"])
    out["probe"] = out["makes_violation_worse"] & same_next  # tried a square, it went red, took it back
    return out


def count_restarts(ones: np.ndarray) -> tuple[int, float]:
    """(number of restarts, largest drop from a running peak as a share of that peak)."""
    restarts, peak, overall_peak, worst = 0, 0, 0, 0.0
    for v in ones:
        peak, overall_peak = max(peak, v), max(overall_peak, v)
        if overall_peak >= RESTART_MIN_PEAK:  # switching one early square off and on is not a "drop"
            worst = max(worst, (overall_peak - v) / overall_peak)
        if peak >= RESTART_MIN_PEAK and v <= RESTART_FRACTION * peak:
            restarts += 1
            peak = v
    return restarts, float(worst)


def round_profile(m: int, n: int, moves, duration_s: float, optimum: int) -> dict:
    st = step_table(m, n, moves)
    k = len(st)
    adds = st[st["is_add"]]
    clean = st["viol_before"] == 0

    # do they avoid blocked squares better than someone choosing an empty square at random?
    informative = st["is_add"] & clean & (st["safe_before"] > 0) & (st["unsafe_before"] > 0)
    inf = st[informative]
    hit_blocked = float(inf["makes_violation_worse"].mean()) if len(inf) else np.nan
    chance_blocked = float((inf["unsafe_before"] / (inf["safe_before"] + inf["unsafe_before"])).mean()) if len(inf) else np.nan

    # trades: from a clean board, remove one square and be one point better two moves later
    score_after = st["score_after"].to_numpy()
    trades = 0
    for i in range(k - 2):
        if clean.iloc[i] and not st["is_add"].iloc[i] and score_after[i + 2] == st["ones_before"].iloc[i] + 1:
            trades += 1

    # geometry of consecutive clicks on different squares
    dr = st["r"].diff().abs()
    dc = st["c"].diff().abs()
    moved = (dr + dc) > 0
    geo = lambda mask: float((mask & moved).sum() / moved.sum()) if moved.sum() else np.nan  # noqa: E731
    # mirror step: the previous click reflected across the main diagonal, (r, c) then (c, r)
    mirror = (st["r"] == st["c"].shift()) & (st["c"] == st["r"].shift()) & (st["r"] != st["c"])

    best = int(score_after.max()) if k else 0
    first_best = int(np.argmax(score_after == best)) + 1 if k else 0
    reached_opt = bool((score_after == optimum).any())
    restarts, drawdown = count_restarts(st["ones_after"].to_numpy())
    final = int(score_after[-1]) if k else 0
    board = np.zeros((m, n), dtype=np.uint8)
    for r, c, _ in moves:
        board[r, c] ^= 1
    zeros = 1 - board
    return {
        "moves": k, "adds": int(st["is_add"].sum()), "removes": int((~st["is_add"]).sum()),
        "seconds": float(duration_s), "first_move_s": float(st["t_s"].iloc[0]) if k else np.nan,
        "longest_pause_s": float(st["gap_s"].max()) if k else np.nan,
        "median_gap_s": float(st["gap_s"].iloc[1:].median()) if k > 1 else np.nan,
        "final": final, "best": best, "optimum": optimum,
        "moves_to_best": first_best, "moves_after_best": k - first_best,
        "reached_optimum": reached_opt, "left_optimum": bool(reached_opt and final < optimum),
        "violations_created": int(((st["viol_before"] == 0) & (st["viol_after"] > 0)).sum()),
        "moves_while_violating": int((st["viol_before"] > 0).sum()),
        "probes": int(st["probe"].sum()),
        "probe_share_of_adds": float(st["probe"].sum() / len(adds)) if len(adds) else np.nan,
        "undo_pairs": int(st["undone_next"].sum()),
        "blocked_add_rate": hit_blocked, "blocked_add_chance": chance_blocked,
        "informative_adds": int(len(inf)),
        "trades": trades, "restarts": restarts, "max_drawdown": drawdown,
        "step_adjacent": geo((dr <= 1) & (dc <= 1)), "step_same_row": geo(dr == 0),
        "step_same_col": geo(dc == 0), "step_diagonal": geo((dr == 1) & (dc == 1)), "step_mirror": geo(mirror),
        "final_board": board_to_str(board),
        "zeros_per_row": "".join(str(int(v)) for v in zeros.sum(1)),
        "zeros_per_col": "".join(str(int(v)) for v in zeros.sum(0)),
        "symmetric": bool((board == board.T).all()) if m == n else False,
    }


def person_fits(dset, pid: int, model_names, subsets=None) -> pd.DataFrame:
    """Every candidate evaluation function fit to one participant's moves, best first.

    Each candidate gets its own weights for this person and is used the way the
    proposal describes: P(move) proportional to exp(value). Candidates are
    ranked by BIC, which is the fit to the person's moves with a charge for
    every weight (lower is better). `belief` is the share of belief in each
    candidate after starting them all off equal. nats_above_chance is measured
    on the same moves the weights were tuned to, so read it as a description.
    The *_lapse columns repeat the fit with a share of random clicks allowed.
    subsets: optional per-block masks; only those decisions are used (every
    candidate must be scored on the same moves for the ranking to mean anything).
    """
    mine = [b.pid == pid for b in dset.blocks]
    if subsets is not None:
        mine = [a & b for a, b in zip(mine, subsets)]
    n_moves = int(sum((b.is_move & s).sum() for b, s in zip(dset.blocks, mine)))
    chance = -sum(float(np.log(b.n_actions)) * int((b.is_move & s).sum()) for b, s in zip(dset.blocks, mine))
    rows = []
    for name in model_names:
        ev = E.get(name)
        plain, lapse = fit(dset, ev, mine), fit(dset, ev, mine, lapse=True)
        board, position = E.parts(name)
        rows.append({
            "model": name, "label": ev.label, "board_part": board, "position_part": position,
            "k": ev.n_params, "moves": n_moves,
            "nats_above_chance": (plain.ll - chance) / max(n_moves, 1), "bic": plain.bic,
            "weights": ", ".join(f"{f} {w:+.2f}" for f, w in zip(ev.features, plain.theta)),
            "nats_lapse": (lapse.ll - chance) / max(n_moves, 1), "bic_lapse": lapse.bic,
            "lapse_rate": lapse.lapse if ev.n_params else np.nan,
        })
    out = pd.DataFrame(rows)
    out["times_chance"] = np.exp(out["nats_above_chance"])
    out["belief"] = belief_shares(out.set_index("model")[["bic"]].T).iloc[0].to_numpy()
    return out.sort_values("bic").reset_index(drop=True)


def strongest_rival(fits: pd.DataFrame) -> str | None:
    """The best-fitting candidate that disagrees with the winner about the board.

    Candidates whose board part only adds ingredients to the winner's are
    skipped: with the extra weight near zero they are the same function, so
    telling them apart is not a meaningful test.
    """
    win = set(E.get(fits["board_part"].iloc[0]).features) if fits["board_part"].iloc[0] != "none" else set()
    for _, r in fits.iloc[1:].iterrows():
        other = set(E.get(r["board_part"]).features) if r["board_part"] != "none" else set()
        if other != win and not (win and other > win):
            return r["model"]
    return None


def recovery_check(rounds, model: str, weights, model_names, *, n_sim: int = 20, seed: int = 0) -> dict:
    """Could this much data identify `model` if the person really used it?

    Simulates `n_sim` players who use `model` with the given weights and make as
    many moves as the person did on each board, then runs the same contest on
    each simulated player. rounds: [(m, n, number of moves), ...].
    Returns how often the contest named `model` exactly, and how often it named
    a candidate with the same board part.
    """
    ev = E.get(model)
    rng = np.random.default_rng(seed)
    games = []
    for m, n, k in rounds:
        if k <= 0:
            continue
        res = simulate(m, n, ev.features, weights, n_games=n_sim, max_moves=int(k), rng=rng, allow_stop=False)
        for g in range(n_sim):
            moves = [(c // n, c % n, 500.0 * (i + 1)) for i, c in enumerate(res.moves[g])]
            games.append({"pid": g, "m": m, "n": n, "moves": moves, "end_reason": "out_of_moves",
                          "duration_s": 0.5 * len(moves)})
    if not games:
        return {"n_sim": 0, "exact": np.nan, "board": np.nan}
    fake = Dataset(sessions=pd.DataFrame(), games=pd.DataFrame(games))
    dset = build_decisions(fake, default_features(model_names), seed=seed)
    bic = pd.DataFrame({
        name: [fit(dset, E.get(name), [b.pid == g for b in dset.blocks]).bic for g in range(n_sim)]
        for name in model_names
    })
    named = identify(bic)
    return {"n_sim": n_sim, "exact": float((named["best_model"] == model).mean()),
            "board": float((named["board_part"] == E.parts(model)[0]).mean())}


def stuck_behaviour(dset, pid: int) -> dict:
    """What the person did at boards with no safe square left and no forbidden pattern."""
    out = {"stuck_states": 0, "stopped": 0, "removed": 0, "tried_blocked_square": 0}
    for b in dset.blocks:
        sel = (b.pid == pid) & (b.phase == PHASES.index("stuck"))
        for i in np.flatnonzero(sel):
            out["stuck_states"] += 1
            if b.chosen[i] == STOP:
                out["stopped"] += 1
            elif (b.rows[i, b.chosen[i] // b.n] >> (b.chosen[i] % b.n)) & 1:
                out["removed"] += 1
            else:
                out["tried_blocked_square"] += 1
    return out
