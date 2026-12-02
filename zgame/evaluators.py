"""The candidate evaluation functions.

An evaluation function gives every possible move a number. Each one is a
weighted sum of named move features (zgame/features.py), so that

    value(move) = sum_k weight_k * feature_k(move)
    P(move)     proportional to exp(value(move))          (softmax policy)

For a one-feature evaluator the single weight is the inverse temperature beta.
For multi-feature evaluators the weights fold beta in (beta*X1, beta*X2, ...),
because beta and the X's are not separately identifiable from choices.

`bounds` are sign constraints that keep each weight interpretable as part of
an evaluation function (more ones is good, more violations is bad, ...).

There are two kinds of ingredient, and a candidate may use either or both:

  board     what the board would look like after the move (BOARD_PARTS)
  position  where the move is relative to the previous click (POSITION_PARTS)

`candidates()` is the one flat list that people's moves are compared against:
every board part alone, every position part alone, and every pairing of the
two, written "board+position" (for example "linear+near").
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .features import HABIT_FEATURES

POS = (0.0, None)
NEG = (None, 0.0)
FREE = (None, None)


@dataclass(frozen=True)
class Evaluator:
    name: str
    label: str
    features: tuple[str, ...]
    bounds: tuple[tuple[float | None, float | None], ...]
    family: str  # baseline | flat | search | llm | position | mixed
    description: str

    @property
    def n_params(self) -> int:
        return len(self.features)


EVALUATORS: dict[str, Evaluator] = {
    e.name: e
    for e in [
        Evaluator(
            "random", "Random", (), (), "baseline",
            "Every move gets an independent random score, so each of the m*n moves is equally likely.",
        ),
        Evaluator(
            "count", "Count ones", ("ones",), (POS,), "flat",
            "Number of ones after the move, ignoring the rule entirely (prefers adding to removing).",
        ),
        Evaluator(
            "rules", "Game rules", ("score",), (POS,), "flat",
            "The game's own score after the move: number of ones, or 0 if any violation exists.",
        ),
        Evaluator(
            "linear", "Ones − violations", ("ones", "viol"), (POS, NEG), "flat",
            "X1*[# ones] − X2*[# violations] after the move.",
        ),
        Evaluator(
            "threat", "Ones − violations − threats", ("ones", "viol", "near"), (POS, NEG, NEG), "flat",
            "Linear evaluation that also penalises near-violations (3x3 patterns with 8 of 9 ones).",
        ),
        Evaluator(
            "mobility", "Rules + open cells", ("score", "safe"), (POS, POS), "flat",
            "Game score after the move plus a bonus for each cell that could still be added safely.",
        ),
        Evaluator(
            "look2", "2-move search", ("look2",), (POS,), "search",
            "Best game score reachable within two moves (this move and one more).",
        ),
        Evaluator(
            "look3", "3-move search", ("look3",), (POS,), "search",
            "Best game score reachable within three moves; the shallowest search that sees "
            "'remove one cell to make room for two'.",
        ),
        Evaluator(
            "rollout", "Random rollouts", ("rollout",), (POS,), "search",
            "Average score after a few short random 'keep adding safe cells' simulations from the move.",
        ),
        Evaluator(
            "llm", "LLM rating", ("llm",), (POS,), "llm",
            "A non-reasoning language model's 0-1 rating of the move.",
        ),
    ]
}

EVALUATORS["balance"] = Evaluator(
    "balance", "Ones − violations − unevenness", ("ones", "viol", "imbal"), (POS, NEG, NEG), "flat",
    "Linear evaluation that also prefers boards whose rows and columns are equally full.",
)

# Evaluation functions that look at where the click is, not at the board it produces.
HABIT = Evaluator(
    "habit", "All click-position habits", tuple(HABIT_FEATURES), (FREE,) * len(HABIT_FEATURES), "position",
    "Only where the previous click was: distance from it, same row or column, next along the row, "
    "next down the column, and the same square again.",
)
for _ev in [
    Evaluator("near", "Stay near the last click", ("h_dist",), (NEG,), "position",
              "The closer a square is to the previous click, the better."),
    Evaluator("rowsweep", "Next square along the row", ("h_read",), (POS,), "position",
              "Prefers the next square in reading order (left to right, then the next row)."),
    Evaluator("colsweep", "Next square down the column", ("h_down",), (POS,), "position",
              "Prefers the square below the previous click (then the top of the next column)."),
    HABIT,
]:
    EVALUATORS[_ev.name] = _ev

# evaluators that need no external resource; the LLM one is added when ratings exist
DEFAULT_MODELS = ["random", "count", "rules", "linear", "threat", "mobility", "look2", "look3", "rollout"]

BOARD_PARTS = ["count", "rules", "linear", "threat", "mobility", "balance", "look2", "look3", "rollout"]
POSITION_PARTS = ["near", "rowsweep", "colsweep", "habit"]


def candidates(llm: bool = False) -> list[str]:
    """The flat list of evaluation functions compared against people's moves."""
    board = BOARD_PARTS + (["llm"] if llm else [])
    return ["random"] + board + POSITION_PARTS + [f"{b}+{p}" for b in board for p in POSITION_PARTS]


def parts(name: str) -> tuple[str, str]:
    """(board part, position part) of a candidate; "none" where it has no such part."""
    if name == "random":
        return "none", "none"
    if "+" in name:
        board, position = name.split("+", 1)
        return board, position
    return ("none", name) if name in POSITION_PARTS else (name, "none")


def combine(a: Evaluator, b: Evaluator) -> Evaluator:
    """One evaluation function that uses the ingredients of both."""
    overlap = set(a.features) & set(b.features)
    if overlap:
        raise KeyError(f"{a.name} and {b.name} share ingredients: {sorted(overlap)}")
    return Evaluator(f"{a.name}+{b.name}", f"{a.label} + {b.label[0].lower()}{b.label[1:]}",
                     a.features + b.features, a.bounds + b.bounds, "mixed",
                     f"{a.description} Also: {b.description[0].lower()}{b.description[1:]}")


def get(name: str) -> Evaluator:
    if "+" in name:
        first, rest = name.split("+", 1)
        return combine(EVALUATORS[first], get(rest))
    return EVALUATORS[name]
