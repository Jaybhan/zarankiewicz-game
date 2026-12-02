"""Turn cleaned rounds into decision points with move features.

A decision point is a board state at which the player chose what to do next:
either one of the m*n moves, or (if the round ended with "Done") to stop.
Decision points are grouped into one Block per board size because the number
of possible moves differs between sizes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .board import count_ones, count_violations, dtype_for, toggle_masks
from .evaluators import candidates
from .evaluators import get as get_evaluator
from .features import HABIT_FEATURES, compute_features

PHASES = ["free", "constrained", "stuck", "repair"]
PHASE_HELP = {
    "free": "no forbidden pattern, and every empty square can still be switched on safely",
    "constrained": "no forbidden pattern, but some empty squares would now create one",
    "stuck": "no forbidden pattern and no safe square left: any gain needs a removal first",
    "repair": "a forbidden pattern is on the board (score 0)",
}
STOP = -1  # value of Block.chosen for "the player pressed Done here"


@dataclass
class Block:
    m: int
    n: int
    rows: np.ndarray  # (D, m) board before the decision
    chosen: np.ndarray  # (D,) chosen cell, or STOP
    prev: np.ndarray  # (D,) previously toggled cell, -1 at the start of a round
    pid: np.ndarray  # (D,) participant index
    game: np.ndarray  # (D,) row index into Dataset.games
    t: np.ndarray  # (D,) number of moves already made in the round
    rt_ms: np.ndarray  # (D,) time since the previous decision
    best_before: np.ndarray  # (D,) best score reached so far in the round
    since_best: np.ndarray  # (D,) moves made since that best score was first reached
    X: np.ndarray = None  # (D, A, F)
    stay: np.ndarray = None  # (D, F)
    info: dict = field(default_factory=dict)
    phase: np.ndarray = None  # (D,) index into PHASES

    @property
    def n_actions(self) -> int:
        return self.m * self.n

    @property
    def is_move(self) -> np.ndarray:
        return self.chosen >= 0


@dataclass
class DecisionSet:
    blocks: list[Block]
    features: list[str]
    n_participants: int

    def col(self, name: str) -> int:
        return self.features.index(name)

    @property
    def n_moves(self) -> int:
        return int(sum(b.is_move.sum() for b in self.blocks))

    @property
    def n_stops(self) -> int:
        return int(sum((~b.is_move).sum() for b in self.blocks))


def default_features(models=None, habit: bool = True) -> list[str]:
    """Every ingredient the listed evaluation functions need (default: the whole candidate list)."""
    names: list[str] = []
    for m in (candidates() if models is None else models):
        for f in get_evaluator(m).features:
            if f not in names:
                names.append(f)
    if habit:
        names += [f for f in HABIT_FEATURES if f not in names]
    return names


def phase_of(info: dict) -> np.ndarray:
    viol, safe, unsafe = info["viol"], info["safe"], info["unsafe"]
    phase = np.full(len(viol), PHASES.index("stuck"), dtype=np.int8)
    phase[(viol == 0) & (safe > 0) & (unsafe > 0)] = PHASES.index("constrained")
    phase[(viol == 0) & (safe > 0) & (unsafe == 0)] = PHASES.index("free")
    phase[viol > 0] = PHASES.index("repair")
    return phase


def build_decisions(ds, features=None, *, seed: int = 0, llm_lookup=None,
                    rollout_k: int = 8, rollout_depth: int | None = 4) -> DecisionSet:
    """ds: zgame.data.Dataset. llm_lookup(rows, m, n) -> (ratings (S, A), stop (S,))."""
    features = list(features) if features is not None else default_features()
    blocks = []
    for (m, n), group in ds.games.groupby(["m", "n"], sort=True):
        m, n = int(m), int(n)
        tog = toggle_masks(m, n)
        cols = {k: [] for k in ["rows", "chosen", "prev", "pid", "game", "t", "rt", "best", "since"]}
        for game_idx, g in group.iterrows():
            rows = np.zeros(m, dtype=dtype_for(n))
            last, best, since, t_prev = -1, 0, 0, 0.0

            def push(choice, when):
                cols["rows"].append(rows.copy())
                cols["chosen"].append(choice)
                cols["prev"].append(last)
                cols["pid"].append(g["pid"])
                cols["game"].append(game_idx)
                cols["t"].append(k)
                cols["rt"].append(when - t_prev if np.isfinite(when) else np.nan)
                cols["best"].append(best)
                cols["since"].append(since)

            k = 0
            for k, (r, c, when) in enumerate(g["moves"]):
                cell = r * n + c
                push(cell, when)
                rows ^= tog[cell]
                sc = int(count_ones(rows)) if count_violations(rows) == 0 else 0
                if sc > best:
                    best, since = sc, 0
                else:
                    since += 1
                last = cell
                if np.isfinite(when):
                    t_prev = when
            if g["end_reason"] == "submit":
                k = len(g["moves"])
                push(STOP, g["duration_s"] * 1000.0)
        if not cols["rows"]:
            continue
        block = Block(
            m=m, n=n,
            rows=np.stack(cols["rows"]),
            chosen=np.array(cols["chosen"], dtype=np.int64),
            prev=np.array(cols["prev"], dtype=np.int64),
            pid=np.array(cols["pid"], dtype=np.int64),
            game=np.array(cols["game"], dtype=np.int64),
            t=np.array(cols["t"], dtype=np.int64),
            rt_ms=np.array(cols["rt"], dtype=float),
            best_before=np.array(cols["best"], dtype=np.int64),
            since_best=np.array(cols["since"], dtype=np.int64),
        )
        llm_fn = (lambda r, m=m, n=n: llm_lookup(r, m, n)) if llm_lookup is not None else None
        fb = compute_features(
            block.rows, m, n, features, prev=block.prev,
            rng=np.random.default_rng([seed, m, n]), llm_fn=llm_fn,
            rollout_k=rollout_k, rollout_depth=rollout_depth,
        )
        block.X, block.stay, block.info = fb.X, fb.stay, fb.info
        block.phase = phase_of(fb.info)
        blocks.append(block)
    n_participants = int(ds.games["pid"].nunique()) if len(ds.games) else 0
    return DecisionSet(blocks=blocks, features=features, n_participants=n_participants)
