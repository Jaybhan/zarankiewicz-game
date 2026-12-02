"""Model comparison: which evaluation function best predicts the observed moves?

One flat list of candidate evaluation functions (zgame.evaluators.candidates)
is compared on the same set of decisions, in two ways:

  pooled      weights are fit on some participants and scored on the moves of
              the others (cross-validated log-likelihood per move)
  per person  every candidate is fit to one participant's own moves and the
              candidates are ranked by BIC; `identify` names the winner
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import evaluators as E
from .decisions import PHASES, DecisionSet
from .fit import _usable, bms, cross_validate, fit, fit_participants, fold_plan


@dataclass
class Comparison:
    table: pd.DataFrame  # one row per model, sorted best first
    by_board: pd.DataFrame  # nats per move above chance, model x board
    by_phase: pd.DataFrame  # nats per move above chance, model x phase
    params: pd.DataFrame  # fitted weights
    participants: pd.DataFrame  # per-participant fits (long)
    best_by_participant: pd.DataFrame  # one row per participant: the winning candidate (see identify)
    bms: dict = field(default_factory=dict)
    paired: dict = field(default_factory=dict)  # best vs runner-up
    n_moves: int = 0
    n_participants: int = 0
    cross_validated: bool = True
    models: list = field(default_factory=list)
    per_move: pd.DataFrame = None  # one row per analysed move with every model's CV log-likelihood
    fits: dict = field(default_factory=dict)  # model -> FitResult, plain softmax, all analysed moves
    fits_lapse: dict = field(default_factory=dict)  # model -> FitResult with a lapse rate
    n_participants_fit: int = 0  # participants with enough moves for their own fits
    min_participant_moves: int = 0
    subsets: list = field(default_factory=list)  # per-block masks of the analysed moves


def common_subset(dset: DecisionSet, model_names) -> list[np.ndarray]:
    """Moves for which every listed model has all of its features."""
    masks = []
    for block in dset.blocks:
        mask = block.is_move.copy()
        for name in model_names:
            cols = [dset.col(f) for f in E.get(name).features]
            mask &= _usable(block, cols)
        masks.append(mask)
    return masks


def belief_shares(bic: pd.DataFrame) -> pd.DataFrame:
    """Share of belief in each candidate (columns) for each participant (rows).

    Start with every candidate equally likely and update on the participant's
    moves. exp(-BIC/2) approximates the probability of the moves under a
    candidate once its weights are averaged out, so the shares are those values
    rescaled to sum to 1 across the candidates.
    """
    rel = -(bic.sub(bic.min(axis=1), axis=0)) / 2.0
    w = np.exp(rel)
    return w.div(w.sum(axis=1), axis=0)


def identify(bic: pd.DataFrame) -> pd.DataFrame:
    """Which candidate each participant is best described by.

    bic: participants (rows) x candidates (columns). Returns one row per
    participant: the winner (lowest BIC), the runner-up, the BIC gap between
    them, the share of belief in the winner, and the share of belief in the
    winner's board part and position part summed over every candidate that has
    that part (so a near-tie between two candidates with the same board part
    still counts as agreement about the board part).
    """
    shares = belief_shares(bic)
    board = pd.Series({c: E.parts(c)[0] for c in bic.columns})
    position = pd.Series({c: E.parts(c)[1] for c in bic.columns})
    rows = []
    for pid, row in bic.iterrows():
        order = row.sort_values().index
        best = order[0]
        share = shares.loc[pid]
        rows.append({
            "pid": pid, "best_model": best,
            "runner_up": order[1] if len(order) > 1 else None,
            "delta_bic": float(row[order[1]] - row[best]) if len(order) > 1 else np.nan,
            "belief": float(share[best]),
            "board_part": board[best], "board_belief": float(share[board == board[best]].sum()),
            "position_part": position[best], "position_belief": float(share[position == position[best]].sum()),
        })
    return pd.DataFrame(rows)


def compare_models(dset: DecisionSet, model_names, *, n_folds: int = 5, seed: int = 0,
                   participant_fits: bool = True, n_boot: int = 2000,
                   restrict=None, min_participant_moves: int = 15) -> Comparison:
    """restrict: optional per-block boolean masks; only those decisions are analysed.
    min_participant_moves: participants with fewer analysed moves get no fit of their own."""
    model_names = list(model_names)
    evs = [E.get(n) for n in model_names]
    subsets = common_subset(dset, model_names)
    if restrict is not None:
        subsets = [s & r for s, r in zip(subsets, restrict)]
    n_moves = int(sum(s.sum() for s in subsets))
    if n_moves == 0:
        raise ValueError("no analysable moves for this set of models")

    meta = pd.DataFrame({
        "pid": np.concatenate([b.pid[s] for b, s in zip(dset.blocks, subsets)]),
        "board": np.concatenate([np.full(int(s.sum()), f"{b.m}x{b.n}") for b, s in zip(dset.blocks, subsets)]),
        "phase": np.concatenate([np.array(PHASES)[b.phase[s]] for b, s in zip(dset.blocks, subsets)]),
        "chance": np.concatenate([np.full(int(s.sum()), -np.log(b.n_actions)) for b, s in zip(dset.blocks, subsets)]),
    })
    n_participants = int(meta["pid"].nunique())
    cross_validated = fold_plan(dset, n_folds, seed, subsets)[1] >= 2

    fits = {ev.name: fit(dset, ev, subsets) for ev in evs}
    fits_lapse = {ev.name: fit(dset, ev, subsets, lapse=True) for ev in evs}
    cv = cross_validate(dset, evs, n_folds, seed, subsets)
    cv_lapse = cross_validate(dset, evs, n_folds, seed, subsets, lapse=True)

    def flat(per_block):
        return np.concatenate([a[s] for a, s in zip(per_block, subsets)])

    per_move = meta.copy()
    for ev in evs:
        per_move[ev.name] = flat(cv[ev.name]["ll"])
    chance_mean = meta["chance"].mean()

    rng = np.random.default_rng(seed)
    pids = meta["pid"].to_numpy()
    uniq = np.unique(pids)
    # participant-level sums make the bootstrap over participants cheap
    sums = per_move.groupby("pid")[model_names + ["chance"]].sum()
    counts = per_move.groupby("pid").size()

    # each participant's own mean (nats per move above chance): its median across people
    # cannot be dragged around by one person's single catastrophic move
    per_person = sums[model_names].sub(sums["chance"], axis=0).div(counts, axis=0)

    def boot_ci(col):
        draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        num = (sums[col].to_numpy() - sums["chance"].to_numpy())[draws].sum(1)
        den = counts.to_numpy()[draws].sum(1)
        return np.percentile(num / den, [2.5, 97.5])

    rows = []
    for ev in evs:
        ll = per_move[ev.name].to_numpy()
        res = fits[ev.name]
        lo, hi = boot_ci(ev.name) if len(uniq) > 1 else (np.nan, np.nan)
        row = {
            "model": ev.name, "label": ev.label, "family": ev.family, "k": ev.n_params,
            "ll_fit": res.ll, "aic": res.aic, "bic": res.bic,
            "cv_ll": ll.sum(), "cv_ll_per_move": ll.mean(),
            "nats_above_chance": ll.mean() - chance_mean, "ci_lo": lo, "ci_hi": hi,
            "median_participant": float(per_person[ev.name].median()),
            "pseudo_r2": 1 - ll.sum() / meta["chance"].sum(),
            "p_chosen": float(np.exp(ll.mean())),
            "top1": float(flat(cv[ev.name]["top1"]).mean()),
            "with_lapse": flat(cv_lapse[ev.name]["ll"]).mean() - chance_mean,
            "lapse_rate": fits_lapse[ev.name].lapse if ev.n_params else np.nan,
        }
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("cv_ll", ascending=False).reset_index(drop=True)

    above = per_move[model_names].sub(per_move["chance"], axis=0)
    by_board = above.groupby(per_move["board"]).mean().T
    by_board["all"] = above.mean()
    by_phase = above.groupby(per_move["phase"]).mean().T.reindex(columns=[p for p in PHASES if p in set(per_move["phase"])])
    order = table["model"].tolist()
    by_board, by_phase = by_board.loc[order], by_phase.loc[order]

    params = pd.DataFrame([
        {"model": ev.name, "feature": f, "weight": w, "weight_with_lapse": wl}
        for ev in evs for f, w, wl in zip(ev.features, fits[ev.name].theta, fits_lapse[ev.name].theta)
    ])

    paired = {}
    # the runner-up worth comparing with: the next candidate that is not just the best one plus
    # more ingredients (with the extra weights near zero those two are the same function)
    best_features = set(E.get(order[0]).features)
    rivals = [m for m in order[1:] if not set(E.get(m).features) > best_features]
    if rivals and len(uniq) > 1:
        a, b = order[0], rivals[0]
        diff = (sums[a] - sums[b]) / counts  # per-participant mean advantage, nats per move
        paired = {
            "best": a, "runner_up": b, "mean_diff": float(diff.mean()),
            "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
            "share_favouring_best": float((diff > 0).mean()), "n": int(len(diff)),
        }

    participants = pd.DataFrame()
    best = pd.DataFrame()
    bms_out = {}
    if participant_fits:
        participants = pd.DataFrame(fit_participants(dset, evs, subsets=subsets, lapse=True))
        participants = participants[participants["n"] >= max(1, min_participant_moves)].copy()
        chance_of = sums["chance"]  # log-probability of the participant's moves under random clicking
        participants["nats_above_chance"] = (participants["ll"] - participants["pid"].map(chance_of)) / participants["n"]
        wide = participants.pivot(index="pid", columns="model", values="bic")[model_names]
        best = identify(wide)
        n_of = participants.groupby("pid")["n"].first()
        nats = participants.set_index(["pid", "model"])["nats_above_chance"]
        best["n_moves"] = best["pid"].map(n_of).to_numpy()
        best["nats_above_chance"] = [nats[(p, m)] for p, m in zip(best["pid"], best["best_model"])]
        # the same contest with every candidate allowed a share of random clicks
        with_lapse = identify(participants.pivot(index="pid", columns="model", values="bic_lapse")[model_names])
        best["best_with_lapse"] = with_lapse["best_model"].to_numpy()
        if len(wide) > 1:
            out = bms(-wide.to_numpy() / 2.0, seed=seed)
            bms_out = {"models": model_names, "frequency": out["frequency"], "xp": out["xp"],
                       "pxp": out["pxp"], "bor": out["bor"]}

    return Comparison(table=table, by_board=by_board, by_phase=by_phase, params=params,
                      participants=participants, best_by_participant=best, bms=bms_out, paired=paired,
                      n_moves=n_moves, n_participants=n_participants, cross_validated=cross_validated,
                      models=model_names, per_move=per_move, fits=fits, fits_lapse=fits_lapse,
                      subsets=subsets, n_participants_fit=int(len(best)),
                      min_participant_moves=min_participant_moves)
