"""Simulation tournament: how well does each evaluation function actually play?

Each evaluation function is turned into a softmax player and plays many games
on each board size. Two questions are answered:

  run_tournament    How good is the evaluation function itself? Played at a
                    range of inverse temperatures beta, including the greedy
                    limit, and for multi-term evaluators at several settings of
                    their "movable hyperparameters" (X2/X1 and friends).
  simulate_fitted   What do games look like when the player uses the weights
                    that best describe the human data? (a posterior predictive
                    check)
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import evaluators as E
from .optimum import optimum
from .sim import simulate

BETAS = [0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]  # inf = greedy


@dataclass(frozen=True)
class Spec:
    name: str  # unique, e.g. "linear@0.5"
    model: str  # evaluator family it belongs to
    features: tuple
    weights: tuple  # at beta = 1, in units of "points"
    variant: str = ""


def default_specs() -> list[Spec]:
    specs = [
        Spec("random", "random", (), ()),
        Spec("count", "count", ("ones",), (1.0,)),
        Spec("rules", "rules", ("score",), (1.0,)),
    ]
    for ratio in (0.25, 0.5, 0.75, 1.5, 4.0):
        specs.append(Spec(f"linear@{ratio:g}", "linear", ("ones", "viol"), (1.0, -ratio), f"X2/X1 = {ratio:g}"))
    for x3 in (0.05, 0.15, 0.4):
        specs.append(Spec(f"threat@{x3:g}", "threat", ("ones", "viol", "near"), (1.0, -4.0, -x3),
                          f"X2/X1 = 4, X3/X1 = {x3:g}"))
    for gamma in (0.05, 0.15, 0.4):
        specs.append(Spec(f"mobility@{gamma:g}", "mobility", ("score", "safe"), (1.0, gamma), f"bonus = {gamma:g}"))
    specs += [
        Spec("look2", "look2", ("look2",), (1.0,)),
        Spec("look3", "look3", ("look3",), (1.0,)),
        Spec("rollout", "rollout", ("rollout",), (1.0,)),
    ]
    return specs


def _summarise(res, m, n) -> dict:
    opt = optimum(m, n)
    frac = res.final_score / opt
    return {
        "n_games": len(frac), "mean_score": float(res.final_score.mean()), "frac": float(frac.mean()),
        # best board visited at any point, whether or not the player ended on it
        "frac_reached": float((res.best_score / opt).mean()),
        "se_frac": float(frac.std(ddof=1) / np.sqrt(len(frac))) if len(frac) > 1 else np.nan,
        "pct_opt": float(100 * (res.final_score == opt).mean()),
        "pct_zero": float(100 * (res.final_score == 0).mean()),
        "mean_moves": float(res.n_moves.mean()),
        "pct_submit": float(100 * (res.end_reason == "submit").mean()),
    }


def _job(args) -> dict:
    spec, beta, m, n, n_games, max_moves, seed, llm_fn = args
    rng = np.random.default_rng(seed)
    greedy = not np.isfinite(beta)
    weights = np.array(spec.weights, dtype=float) * (1.0 if greedy else beta)
    res = simulate(m, n, list(spec.features), weights, n_games=n_games, max_moves=max_moves, rng=rng,
                   greedy=greedy, record=False, llm_fn=llm_fn)
    return {"spec": spec.name, "model": spec.model, "variant": spec.variant, "beta": beta,
            "board": f"{m}x{n}", **_summarise(res, m, n)}


def run_tournament(boards, specs=None, betas=BETAS, n_games: int = 300, max_moves_per_cell: float = 3,
                   seed: int = 0, workers: int | None = None, progress=None, max_moves: dict | None = None) -> pd.DataFrame:
    """max_moves: optional {(m, n): move limit}; boards not listed use max_moves_per_cell * m * n."""
    max_moves = max_moves or {}
    specs = specs if specs is not None else default_specs()
    jobs = []
    for i, spec in enumerate(specs):
        # a player with no evaluation has no temperature: simulate it once
        for j, beta in enumerate(betas if spec.features else [1.0]):
            for (m, n) in boards:
                jobs.append((spec, beta, m, n, n_games, int(max_moves.get((m, n), round(max_moves_per_cell * m * n))),
                             [seed, i, j, m, n], None))
    workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    rows = []
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for k, row in enumerate(pool.map(_job, jobs, chunksize=2)):
                    rows.append(row)
                    if progress:
                        progress(k + 1, len(jobs))
        except BrokenProcessPool:
            # worker processes cannot start when the caller is not an importable
            # script (e.g. code piped to python or typed in a REPL): run in-process
            rows = []
    if not rows:
        for k, job in enumerate(jobs):
            rows.append(_job(job))
            if progress:
                progress(k + 1, len(jobs))
    out = pd.DataFrame(rows)
    flat = {s.name for s in specs if not s.features}
    if flat:  # show the temperature-free players in every column of the tournament table
        copies = [out[out["spec"].isin(flat)].assign(beta=b) for b in betas if b != 1.0]
        out = pd.concat([out] + copies, ignore_index=True)
    return out


def summarise_tournament(results: pd.DataFrame) -> pd.DataFrame:
    """Per evaluator family: its best setting (averaged over boards) and how it
    plays greedily at that setting."""
    per = results.groupby(["model", "spec", "variant", "beta"], as_index=False).agg(
        frac=("frac", "mean"), frac_reached=("frac_reached", "mean"), pct_opt=("pct_opt", "mean"),
        pct_zero=("pct_zero", "mean"), mean_moves=("mean_moves", "mean"))
    rows = []
    for model, g in per.groupby("model"):
        best = g.loc[g["frac"].idxmax()]
        greedy = g[(g["spec"] == best["spec"]) & ~np.isfinite(g["beta"])]
        no_temperature = g["frac"].nunique() == 1 and g["spec"].nunique() == 1 and len(g) > 1
        rows.append({
            "model": model, "best_frac": best["frac"], "best_variant": best["variant"],
            "best_beta": np.nan if no_temperature else best["beta"], "best_pct_opt": best["pct_opt"],
            "best_reached": best["frac_reached"],
            "greedy_frac": greedy["frac"].iloc[0] if len(greedy) else best["frac"],
        })
    return pd.DataFrame(rows).sort_values("best_frac", ascending=False).reset_index(drop=True)


@dataclass
class FittedSim:
    table: pd.DataFrame  # model x board summary
    scores: dict = field(default_factory=dict)  # (model, board) -> array of final scores


def simulate_fitted(fits: dict, stop_models: pd.DataFrame, boards, n_games: int = 300,
                    max_moves_per_cell: float = 3, seed: int = 0, llm_fn=None, max_moves: dict | None = None) -> FittedSim:
    """Play games with the weights (and stopping rule) estimated from the data."""
    stop = stop_models.set_index("model") if len(stop_models) else pd.DataFrame()
    rows, scores = [], {}
    for i, (name, res) in enumerate(fits.items()):
        if name not in stop.index:
            continue
        ev = E.get(name)
        if name == "llm" and llm_fn is None:
            continue
        for (m, n) in boards:
            rng = np.random.default_rng([seed, i, m, n])
            out = simulate(
                m, n, list(ev.features), np.asarray(res.theta, dtype=float), n_games=n_games,
                max_moves=int((max_moves or {}).get((m, n), round(max_moves_per_cell * m * n))), rng=rng,
                stop_bias=float(stop.loc[name, "stop_bias"]), stop_slope=float(stop.loc[name, "stop_slope"]),
                lapse=float(res.lapse), record=False, llm_fn=(lambda r, m=m, n=n: llm_fn(r, m, n)) if llm_fn else None,
            )
            rows.append({"model": name, "board": f"{m}x{n}", **_summarise(out, m, n)})
            scores[(name, f"{m}x{n}")] = out.final_score
    return FittedSim(table=pd.DataFrame(rows), scores=scores)
