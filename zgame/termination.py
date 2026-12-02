"""When do players stop?

A stop decision exists at every board state the player saw: they either made
another move or pressed Done. Rounds that ended by running out of moves or by
being abandoned contribute "kept going" observations only (the final state is
censored).

Three views of the same question:
  end_summary           what the final boards look like, per board size
  hazard_regression     which features of the current state predict stopping
  evaluator_stop_models whether "no move looks better than staying", judged by
                        each evaluation function, predicts stopping
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from . import evaluators as E
from .decisions import PHASES, DecisionSet
from .optimum import optimum

# predictor -> (column, unit used for the odds ratio, label)
HAZARD_PREDICTORS = {
    # squares on, NOT the score: the score is 0 whenever a forbidden pattern is present, which
    # would make "pattern present" be measured against an empty board and flip its sign
    "fill_frac": (0.1, "squares on, per +10% of the best possible score"),
    "stuck": (1.0, "no safe square left (vs. some left)"),
    "in_violation": (1.0, "forbidden pattern on the board"),
    "improvable3": (1.0, "a better board is reachable within 3 moves"),
    "since_best": (5.0, "moves since last improvement, per +5"),
    "t_norm": (0.25, "moves made so far, per +25% of the grid size"),
}


def stop_table(dset: DecisionSet) -> pd.DataFrame:
    """One row per decision point with the state facts used to predict stopping."""
    frames = []
    for block in dset.blocks:
        opt = optimum(block.m, block.n)
        info = block.info
        frame = pd.DataFrame({
            "pid": block.pid, "game": block.game, "board": f"{block.m}x{block.n}", "t": block.t,
            "stop": (~block.is_move).astype(int),
            "score": info["score"], "score_frac": info["score"] / opt,
            "ones": info["ones"], "fill_frac": info["ones"] / opt, "in_violation": (info["viol"] > 0).astype(int),
            "safe": info["safe"], "stuck": ((info["viol"] == 0) & (info["safe"] == 0)).astype(int),
            "improvable1": (info["best1"] > info["score"]).astype(int),
            "since_best": block.since_best, "best_before": block.best_before,
            "t_norm": block.t / block.n_actions,
            "phase": np.array(PHASES)[block.phase],
        })
        if "look3" in dset.features:
            reach = block.X[:, :, dset.col("look3")].max(1)
            frame["improvable3"] = (reach > info["score"] + 0.5).astype(int)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def end_summary(games: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Per board size: how rounds ended and what the submitted boards looked like."""
    rows = []
    stops = table[table["stop"] == 1].set_index("game")
    for board, g in games.groupby("board", sort=True):
        sub = g[g["end_reason"] == "submit"]
        st = stops.reindex(sub.index).dropna(subset=["score"])
        clean = st[st["in_violation"] == 0]
        row = {
            "board": board, "optimum": int(g["optimum"].iloc[0]), "rounds": len(g),
            "pct_submitted": 100 * (g["end_reason"] == "submit").mean(),
            "pct_out_of_moves": 100 * (g["end_reason"] == "out_of_moves").mean(),
            "pct_abandoned": 100 * (g["end_reason"] == "abandoned").mean(),
            "mean_score": sub["final_score"].mean(), "median_score": sub["final_score"].median(),
            "mean_frac": sub["score_frac"].mean(),
            "pct_optimal": 100 * (sub["final_score"] == sub["optimum"]).mean(),
            "pct_within_1": 100 * (sub["final_score"] >= sub["optimum"] - 1).mean(),
            "pct_violation": 100 * (sub["final_viol"] > 0).mean(),
            "pct_stuck_at_stop": 100 * clean["stuck"].mean() if len(clean) else np.nan,
            "median_moves": sub["n_moves"].median(),
            "median_moves_after_best": st["since_best"].median() if len(st) else np.nan,
            "median_seconds": sub["duration_s"].median(),
        }
        if "improvable3" in st:
            row["pct_improvable3_at_stop"] = 100 * clean["improvable3"].mean() if len(clean) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def stop_curve(table: pd.DataFrame) -> pd.DataFrame:
    """Share of decision points at which the player stopped, by closeness to the
    optimum and by whether a safe square was still available."""
    clean = table[table["in_violation"] == 0].copy()
    edges = [0, 0.5, 0.7, 0.8, 0.9, 0.999, 1.01]
    labels = ["<50%", "50-70%", "70-80%", "80-90%", "90-99%", "100%"]
    clean["bin"] = pd.cut(clean["score_frac"], edges, labels=labels, right=False)
    out = (clean.groupby(["bin", "stuck"], observed=False)["stop"].agg(n="size", stops="sum").reset_index())
    out["p_stop"] = out["stops"] / out["n"].where(out["n"] > 0)
    return out


# --------------------------------------------------------------------------
# logistic regression
# --------------------------------------------------------------------------
def logistic_fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, max_iter: int = 100):
    """Ridge-stabilised logistic regression by Newton's method.
    x must already contain an intercept column (left unpenalised)."""
    n, k = x.shape
    beta = np.zeros(k)
    pen = np.full(k, l2)
    pen[0] = 0.0
    for _ in range(max_iter):
        p = expit(x @ beta)
        grad = x.T @ (y - p) - pen * beta
        hess = (x * (p * (1 - p))[:, None]).T @ x + np.diag(pen) + 1e-9 * np.eye(k)
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.abs(step).max() < 1e-8:
            break
    p = np.clip(expit(x @ beta), 1e-12, 1 - 1e-12)
    ll = float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
    return beta, ll


def hazard_regression(table: pd.DataFrame, n_boot: int = 300, seed: int = 0) -> dict:
    """Logistic model of P(stop at this state). Confidence intervals come from
    resampling participants, since one person's decisions are not independent."""
    predictors = [p for p in HAZARD_PREDICTORS if p in table.columns and table[p].nunique() > 1]
    data = table.dropna(subset=predictors)
    y = data["stop"].to_numpy(dtype=float)
    if y.sum() < 5 or len(predictors) == 0:
        return {"table": pd.DataFrame(), "n": len(data), "n_stops": int(y.sum())}
    units = np.array([HAZARD_PREDICTORS[p][0] for p in predictors])
    x = np.column_stack([np.ones(len(data))] + [data[p].to_numpy(dtype=float) / u for p, u in zip(predictors, units)])
    beta, ll = logistic_fit(x, y)
    _, ll0 = logistic_fit(x[:, :1], y)

    rng = np.random.default_rng(seed)
    pids = data["pid"].to_numpy()
    groups = [np.flatnonzero(pids == p) for p in np.unique(pids)]
    boots = []
    for _ in range(n_boot if len(groups) > 1 else 0):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
        if y[idx].sum() < 3:
            continue
        boots.append(logistic_fit(x[idx], y[idx])[0])
    boots = np.array(boots) if boots else np.full((1, len(beta)), np.nan)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    rows = [{
        "predictor": p, "label": HAZARD_PREDICTORS[p][1], "coef": beta[i + 1],
        "odds_ratio": np.exp(beta[i + 1]), "or_lo": np.exp(lo[i + 1]), "or_hi": np.exp(hi[i + 1]),
    } for i, p in enumerate(predictors)]
    return {"table": pd.DataFrame(rows), "intercept": beta[0], "ll": ll, "ll0": ll0,
            "n": len(data), "n_stops": int(y.sum()), "n_participants": len(groups)}


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    """Probability that a random stop state has a higher score than a random go state."""
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    vals = np.concatenate([pos, neg])[order]
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    start = 0
    for end in range(1, len(vals) + 1):
        if end == len(vals) or vals[end] != vals[start]:
            ranks[order[start:end]] = (start + 1 + end) / 2.0
            start = end
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stay_advantage(dset: DecisionSet, ev, theta) -> list[np.ndarray]:
    """u = value(stay) - log sum_a exp(value(a)) at every decision point (per block)."""
    cols = [dset.col(f) for f in ev.features]
    theta = np.asarray(theta, dtype=float)
    out = []
    for block in dset.blocks:
        if cols:
            z = block.X[:, :, cols].astype(float) @ theta
            stay = block.stay[:, cols].astype(float) @ theta
        else:
            z = np.zeros((len(block.chosen), block.n_actions))
            stay = np.zeros(len(block.chosen))
        out.append(stay - logsumexp(z, axis=1))
    return out


def evaluator_stop_models(dset: DecisionSet, fits: dict) -> pd.DataFrame:
    """For each evaluator: does its own "staying beats every move" signal predict stopping?

    P(stop) = sigmoid(bias + slope * u), with u from stay_advantage(). Also returns
    the (bias, slope) pairs, which the simulator uses to let fitted players stop.
    """
    y_all = np.concatenate([(~b.is_move).astype(float) for b in dset.blocks])
    rows = []
    for name, res in fits.items():
        ev = E.get(name)
        u = np.concatenate(stay_advantage(dset, ev, res.theta))
        ok = np.isfinite(u)
        y = y_all[ok]
        if y.sum() < 3 or ok.sum() < 20:
            continue
        x = np.column_stack([np.ones(ok.sum()), u[ok]])
        _, ll0 = logistic_fit(x[:, :1], y)
        if np.ptp(u[ok]) < 1e-9:
            beta, ll = np.array([np.log(y.mean() / (1 - y.mean())), 0.0]), ll0
        else:
            beta, ll = logistic_fit(x, y)
        rows.append({
            "model": name, "stop_bias": beta[0], "stop_slope": beta[1], "ll": ll, "ll0": ll0,
            "gain_per_decision": (ll - ll0) / len(y), "auc": _auc(u[ok], y), "n": int(len(y)), "n_stops": int(y.sum()),
        })
    out = pd.DataFrame(rows)
    return out.sort_values("ll", ascending=False).reset_index(drop=True) if len(out) else out
