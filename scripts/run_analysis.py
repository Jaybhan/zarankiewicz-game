"""Run the whole analysis: raw records in; report, figures and tables out.

    python scripts/run_analysis.py --data data/dummy --out results/dummy
    python scripts/run_analysis.py --data data/raw   --out results/real

Steps: load and clean the records, compute move features, fit and compare the
evaluation functions (cross-validated over participants), analyse stopping,
run the simulation tournament, draw the figures and write report.md.

If LLM ratings have been collected (scripts/rate_states_llm.py) the LLM
evaluator is included automatically. Nothing here calls a paid API.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zgame import plots  # noqa: E402
from zgame import termination as T  # noqa: E402
from zgame import tournament as TO  # noqa: E402
from zgame import evaluators as E  # noqa: E402
from zgame.analysis import compare_models  # noqa: E402
from zgame.data import load_dataset, rating_summary  # noqa: E402
from zgame.decisions import build_decisions, default_features  # noqa: E402
from zgame.evaluators import DEFAULT_MODELS, candidates  # noqa: E402
from zgame.llm import pick_rating_cache  # noqa: E402
from zgame.optimum import optimum  # noqa: E402
from zgame.report import build_report, label_of  # noqa: E402


def trajectories(ds, dset) -> pd.DataFrame:
    """Mean score (as a share of the optimum) after k moves; rounds that have
    ended keep their final score, so the curve is not biased towards long rounds."""
    rows = []
    for block in dset.blocks:
        a_total, opt = block.n_actions, optimum(block.m, block.n)
        horizon = 2 * a_total
        games = np.unique(block.game)
        traj = np.empty((len(games), horizon + 1))
        for i, g in enumerate(games):
            sel = block.game == g
            t, sc = block.t[sel], block.info["score"][sel]
            traj[i] = float(ds.games.loc[g, "final_score"])
            keep = t <= horizon
            traj[i, t[keep]] = sc[keep]
        mean = traj.mean(0) / opt
        rows += [{"board": f"{block.m}x{block.n}", "move": k, "move_frac": k / a_total, "mean_frac": mean[k],
                  "rounds": len(games)} for k in range(horizon + 1)]
    return pd.DataFrame(rows)


TOP = 15  # the candidate list is long: tables and figures in the report show this many


def pooled_grid(table: pd.DataFrame) -> pd.DataFrame:
    """Candidates laid out as board part (rows) x click-position part (columns)."""
    t = table.assign(board=[E.parts(m)[0] for m in table["model"]], position=[E.parts(m)[1] for m in table["model"]],
                     times=np.exp(table["nats_above_chance"]))
    wide = t.pivot(index="board", columns="position", values="times")
    return wide.loc[[b for b in ["none"] + E.BOARD_PARTS + ["llm"] if b in wide.index],
                    [c for c in ["none"] + E.POSITION_PARTS if c in wide.columns]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder (or file) with .jsonl / .csv records")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: results/<data folder name>)")
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds over participants")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sim", type=int, default=300, help="simulated games per setting and board")
    ap.add_argument("--no-tournament", action="store_true", help="skip all simulations")
    ap.add_argument("--workers", type=int, default=None, help="processes for the tournament")
    ap.add_argument("--include-repeats", action="store_true", help="keep repeat visits from the same device")
    ap.add_argument("--min-moves", type=int, default=1, help="drop rounds with fewer moves than this")
    ap.add_argument("--min-session-moves", type=int, default=5, help="drop sessions with fewer moves in total")
    ap.add_argument("--llm-model", default=None,
                    help="use this model's cached ratings (default: whichever model has ratings on file)")
    ap.add_argument("--llm-cache", type=Path, default=ROOT / "data" / "llm_cache")
    ap.add_argument("--no-llm", action="store_true", help="ignore cached LLM ratings")
    args = ap.parse_args()

    out = args.out or ROOT / "results" / (args.data.name if args.data.is_dir() else args.data.stem)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:6.1f}s] {msg}", flush=True)

    # ------------------------------------------------------------------ data
    ds = load_dataset(args.data, include_repeats=args.include_repeats, min_moves=args.min_moves,
                      min_session_moves=args.min_session_moves)
    for note in ds.notes:
        log(note)
    if not len(ds.games):
        raise SystemExit("No usable rounds found; nothing to analyse.")
    if ds.synthetic:
        log("NOTE: this dataset contains synthetic (simulated) sessions")

    cache = pick_rating_cache(args.llm_cache, args.llm_model)
    use_llm = len(cache) > 0 and not args.no_llm
    if use_llm:
        log(f"using {len(cache)} cached LLM ratings from {cache.model}")
    features = default_features(candidates(llm=use_llm))
    dset = build_decisions(ds, features, seed=args.seed, llm_lookup=cache.lookup if use_llm else None)
    log(f"features computed for {dset.n_moves} moves and {dset.n_stops} stop decisions")

    # ----------------------------------------------------------- comparison
    # one flat list of candidate evaluation functions, compared with each other
    cmp = compare_models(dset, candidates(), n_folds=args.folds, seed=args.seed)
    log(f"{len(cmp.models)} evaluation functions compared; best: {cmp.table.iloc[0]['label']}")

    llm_ctx = None
    if use_llm:
        col = dset.col("llm")
        rated = [np.isfinite(b.X[:, :, col]).all(1) for b in dset.blocks]
        covered = int(sum((b.is_move & ok).sum() for b, ok in zip(dset.blocks, rated)))
        # Ratings are stored per board state, so a participant who was never sent to the LLM
        # still has ratings for the states they share with someone who was (mostly opening
        # moves). Compare on whole participants only, so the subset is not skewed towards those.
        n_moves = np.zeros(dset.n_participants)
        n_rated = np.zeros(dset.n_participants)
        for b, ok in zip(dset.blocks, rated):
            np.add.at(n_moves, b.pid[b.is_move], 1)
            np.add.at(n_rated, b.pid[b.is_move & ok], 1)
        full = (n_moves > 0) & (n_rated >= 0.95 * n_moves)
        llm_ctx = {"model": cache.model, "covered": covered, "total": dset.n_moves,
                   "participants": int(full.sum()), "cmp": None}
        if full.sum() >= 2:
            llm_ctx["cmp"] = compare_models(dset, candidates(llm=True), n_folds=args.folds, seed=args.seed,
                                            participant_fits=False, restrict=[full[b.pid] for b in dset.blocks])
            log(f"LLM evaluator compared on {int(full.sum())} fully rated participants "
                f"({llm_ctx['cmp'].n_moves} moves)")
        else:
            log("fewer than 2 participants have LLM ratings for all their moves; skipping the LLM comparison")

    truth = None
    if ds.synthetic and len(cmp.best_by_participant) and ds.sessions["agent_type"].notna().any():
        kinds = ds.sessions.dropna(subset=["pid"]).set_index("pid")["agent_type"]
        # the board part of each winner: the candidate list is too long for one column per candidate
        best = cmp.best_by_participant.set_index("pid")["board_part"]
        truth = pd.crosstab(kinds.reindex(best.index).to_numpy(), best.to_numpy())

    # ---------------------------------------------------------- termination
    table = T.stop_table(dset)
    end = T.end_summary(ds.games, table)
    curve = T.stop_curve(table)
    hazard = T.hazard_regression(table, seed=args.seed)
    # stopping and simulations are run for the board-only functions (the ones the simulated
    # tournament also plays) and for the three functions that predict people's moves best
    followed = DEFAULT_MODELS + [m for m in cmp.table["model"].head(3) if m not in DEFAULT_MODELS]
    followed_fits = {m: cmp.fits_lapse[m] for m in followed}
    stop_models = T.evaluator_stop_models(dset, followed_fits)
    log("termination analysis done")

    # ----------------------------------------------------------- simulation
    boards = sorted({(int(m), int(n)) for m, n in zip(ds.games["m"], ds.games["n"])})
    per_cell = 3.0
    # Simulated players get the move limit people had. Where people had none, simulations
    # still need an end: 300 moves, far more than any evaluator needs to finish a board.
    limits = {(int(m), int(n)): (int(v) if np.isfinite(v) else 300)
              for (m, n), v in ds.games.groupby(["m", "n"])["max_moves"].median().items()}
    results = summ = fitted = merged = rho = None
    if not args.no_tournament:
        def progress(done, total):
            if done % 60 == 0 or done == total:
                log(f"  tournament {done}/{total}")

        results = TO.run_tournament(boards, n_games=args.n_sim, max_moves_per_cell=per_cell, seed=args.seed, max_moves=limits,
                                    workers=args.workers, progress=progress)
        summ = TO.summarise_tournament(results)
        fitted = TO.simulate_fitted(followed_fits, stop_models, boards, n_games=args.n_sim,
                                    max_moves_per_cell=per_cell, seed=args.seed, max_moves=limits)
        merged = cmp.table[["model", "nats_above_chance", "with_lapse"]].merge(
            summ[["model", "best_frac", "greedy_frac"]], on="model")
        if len(fitted.table):
            merged = merged.merge(fitted.table.groupby("model")["frac"].mean().rename("fitted_frac"), on="model", how="left")
        if len(merged) >= 3:
            rho = {"n": len(merged),
                   "plain": float(spearmanr(merged["nats_above_chance"], merged["best_frac"]).statistic),
                   "lapse": float(spearmanr(merged["with_lapse"], merged["best_frac"]).statistic)}
        log("simulations done")

    # -------------------------------------------------------------- figures
    fig_dir = out / "figures"
    figs = {
        "scores": plots.fig_scores(ds.games[ds.games["end_reason"] != "abandoned"], fig_dir / "scores"),
        "models": plots.fig_model_comparison(cmp.table.head(TOP), fig_dir / "model_comparison", label_of),
        "grid": plots.fig_candidate_grid(
            [(f"All {cmp.n_participants} participants together", pooled_grid(cmp.table), E.parts(cmp.table.iloc[0]["model"]))],
            fig_dir / "candidate_grid", label_of, title="Every candidate evaluation function",
            note="times as probable as random clicking, held-out participants" if cmp.cross_validated
            else "times as probable as random clicking", outline="the best predictor"),
        "phase": plots.fig_phase(cmp.by_phase.head(TOP), fig_dir / "fit_by_situation", label_of),
        "termination": plots.fig_termination(curve, hazard.get("table"), fig_dir / "termination"),
    }
    traj = trajectories(ds, dset)
    figs["trajectory"] = plots.fig_trajectory(traj[traj["move_frac"] <= 2.0], fig_dir / "trajectory")
    if len(cmp.best_by_participant):
        figs["participants"] = plots.fig_participants(cmp.best_by_participant, cmp.models, fig_dir / "participants", label_of)
    if results is not None:
        figs["tournament"] = plots.fig_tournament(results, fig_dir / "tournament", label_of)
        figs["humanlike"] = plots.fig_humanlike_vs_performance(merged, fig_dir / "humanlike_vs_performance", label_of)
        if len(fitted.table):
            human = ds.games[ds.games["end_reason"] != "abandoned"].groupby("board")["score_frac"].mean().to_dict()
            order = cmp.table.sort_values("with_lapse", ascending=False)["model"].tolist()
            sim = fitted.table.set_index("model").loc[[m for m in order if m in set(fitted.table["model"])]].reset_index()
            figs["ppc"] = plots.fig_ppc(sim, human, fig_dir / "posterior_predictive", label_of)
    if (fig_dir / "recovery.png").exists():
        figs["recovery"] = fig_dir / "recovery.png"
    figs = {k: str(Path(v).relative_to(out)) for k, v in figs.items()}

    # --------------------------------------------------------------- tables
    tab = out / "tables"
    ds.sessions.drop(columns=["strategy_text"]).to_csv(tab / "sessions.csv", index=False)
    ds.sessions.loc[ds.sessions["included"] & (ds.sessions["strategy_text"] != ""), ["session_id", "pid", "strategy_text"]].to_csv(
        tab / "strategy_answers.csv", index=False)
    ds.games.drop(columns=["moves", "events"]).to_csv(tab / "games.csv", index=False)
    ratings = rating_summary(ds.games)
    if len(ratings):
        ratings.to_csv(tab / "round_ratings.csv", index=False)
    cmp.table.to_csv(tab / "model_comparison.csv", index=False)
    cmp.by_board.to_csv(tab / "fit_by_board.csv")
    cmp.by_phase.to_csv(tab / "fit_by_situation.csv")
    cmp.params.to_csv(tab / "fitted_weights.csv", index=False)
    if len(cmp.participants):
        cmp.participants.to_csv(tab / "participant_fits.csv", index=False)
        cmp.best_by_participant.to_csv(tab / "best_model_per_participant.csv", index=False)
    if llm_ctx and llm_ctx["cmp"] is not None:
        llm_ctx["cmp"].table.to_csv(tab / "model_comparison_llm_subset.csv", index=False)
    end.to_csv(tab / "end_of_round_summary.csv", index=False)
    curve.to_csv(tab / "stop_curve.csv", index=False)
    if len(hazard.get("table", [])):
        hazard["table"].to_csv(tab / "stop_hazard_regression.csv", index=False)
    stop_models.to_csv(tab / "stop_by_evaluator.csv", index=False)
    traj.to_csv(tab / "trajectory.csv", index=False)
    if results is not None:
        results.to_csv(tab / "tournament.csv", index=False)
        summ.to_csv(tab / "tournament_summary.csv", index=False)
        fitted.table.to_csv(tab / "simulated_with_fitted_weights.csv", index=False)
        merged.to_csv(tab / "humanlike_vs_performance.csv", index=False)

    # --------------------------------------------------------------- report
    ctx = {
        "ds": ds, "dset": dset, "cmp": cmp, "llm": llm_ctx, "figures": figs, "folds": args.folds,
        "end": end, "curve": curve, "hazard": hazard, "stop_models": stop_models,
        "tournament": results, "tournament_summary": summ, "fitted": fitted, "merged": merged, "spearman": rho,
        "truth_crosstab": truth, "ratings": ratings, "top": TOP, "data_path": str(args.data), "out_path": str(out),
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    report = build_report(ctx, out)

    best = cmp.table.iloc[0]
    summary = {
        "synthetic": bool(ds.synthetic), "participants": cmp.n_participants, "rounds": int(len(ds.games)),
        "moves": cmp.n_moves, "cross_validated": cmp.cross_validated,
        "best_model": best["model"], "best_nats_above_chance": float(best["nats_above_chance"]),
        "best_model_with_lapse": cmp.table.sort_values("with_lapse", ascending=False).iloc[0]["model"],
        "candidates": len(cmp.models),
        "winner_per_participant": cmp.best_by_participant["best_model"].value_counts().to_dict() if len(cmp.best_by_participant) else {},
        "ranking": cmp.table["model"].tolist(),
        "mean_score_frac": {r["board"]: float(r["mean_frac"]) for _, r in end.iterrows()},
        "best_playing_model": None if summ is None else summ.iloc[0]["model"],
        "spearman": rho,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"report written to {report}")


if __name__ == "__main__":
    main()
