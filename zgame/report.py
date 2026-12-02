"""Write the analysis report (Markdown) from computed results."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluators as E
from .decisions import PHASE_HELP, PHASES

FEATURE_HELP = {
    "ones": "ones (+1 add / −1 remove)", "viol": "violations", "score": "game score", "near": "near-violations",
    "safe": "safe squares left", "look2": "2-move search value", "look3": "3-move search value",
    "rollout": "rollout value", "llm": "LLM rating", "imbal": "unevenness of rows and columns",
    "h_dist": "distance from the last click", "h_same": "same square as the last click",
    "h_line": "same row or column as the last click", "h_read": "next square along the row",
    "h_down": "next square down the column",
}


def label_of(model: str) -> str:
    try:
        return E.get(model).label
    except KeyError:
        return model


def md_table(df: pd.DataFrame, formats: dict | None = None, rename: dict | None = None) -> str:
    formats = formats or {}
    rename = rename or {}

    def cell(col, value):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "–"
        fmt = formats.get(col)
        if fmt:
            return fmt.format(value)
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}"
        return str(value)

    cols = list(df.columns)
    head = "| " + " | ".join(rename.get(c, c) for c in cols) + " |"
    sep = "|" + "|".join(" ---: " if pd.api.types.is_numeric_dtype(df[c]) else " --- " for c in cols) + "|"
    body = ["| " + " | ".join(cell(c, v) for c, v in zip(cols, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def _pct(x) -> str:
    return "–" if x is None or np.isnan(x) else f"{x:.0f}%"


def _best_by(table: pd.DataFrame, column: str) -> pd.Series:
    """Best row by `column`; candidates tied to three decimals go to the one with fewer weights."""
    t = table.assign(_v=table[column].round(3))
    return t.sort_values(["_v", "k"], ascending=[False, True]).iloc[0]


def build_report(ctx: dict, out_dir: Path) -> Path:
    ds, dset, cmp = ctx["ds"], ctx["dset"], ctx["cmp"]
    figs = ctx["figures"]
    L: list[str] = []
    add = L.append

    add("# Playing the Game of Math: analysis report\n")
    if ds.synthetic:
        add("> **SYNTHETIC DATA.** Everything below was computed from simulated players "
            "(`scripts/make_dummy_data.py`), not from people. It shows that the pipeline runs end to end; "
            "it says nothing about human behaviour.\n")
    add(f"Data folder: `{ctx['data_path']}` · generated {ctx['generated']} · "
        f"re-create with `python scripts/run_analysis.py --data {ctx['data_path']} --out {ctx['out_path']}`\n")

    # ------------------------------------------------------------- headline
    t = cmp.table
    best = t.iloc[0]
    top_n = int(ctx.get("top", 15))
    add("## Headline numbers\n")
    add(f"- **{cmp.n_participants} participants**, {len(ds.games)} rounds, {cmp.n_moves} moves analysed, "
        f"{len(cmp.models)} candidate evaluation functions compared.")
    cv_note = "held-out participants" if cmp.cross_validated else "in-sample (too few participants to cross-validate)"
    add(f"- **Best predictor of moves** (softmax as proposed, {cv_note}): **{best['label']}**, "
        f"{best['nats_above_chance']:+.3f} nats per move above chance"
        + (f" (95% CI {best['ci_lo']:+.3f} to {best['ci_hi']:+.3f})" if np.isfinite(best["ci_lo"]) else "") + ".")
    if cmp.paired:
        p = cmp.paired
        add(f"- It beats the runner-up ({label_of(p['runner_up'])}) for {100 * p['share_favouring_best']:.0f}% of "
            f"participants (mean advantage {p['mean_diff']:+.3f} ± {p['se']:.3f} nats per move).")
    if "median_participant" in t and cmp.n_participants > 1:
        bm = _best_by(t, "median_participant")
        add(f"- **For the median participant**, the best predictor is **{bm['label']}** "
            f"({bm['median_participant']:+.3f} nats per move above chance). The pooled number above can be moved a long "
            "way by one person's single move; this one cannot.")
    if "with_lapse" in t:
        bl = _best_by(t, "with_lapse")
        add(f"- **Allowing a lapse rate**, the best predictor is **{bl['label']}** "
            f"({bl['with_lapse']:+.3f} nats per move above chance).")
    if len(cmp.best_by_participant):
        counts = cmp.best_by_participant["best_model"].value_counts()
        add(f"- **Individually**, {counts.iloc[0]} of {len(cmp.best_by_participant)} participants are best described by "
            f"{label_of(counts.index[0])}" + (f", then {counts.iloc[1]} by {label_of(counts.index[1])}" if len(counts) > 1 else "") + ".")
        parts = cmp.best_by_participant["board_part"].value_counts()
        add(f"- **Board part of each person's winner**: " + ", ".join(
            f"{'nothing about the board' if b == 'none' else label_of(b)} {c}" for b, c in parts.items()) + ".")
    end = ctx.get("end")
    if end is not None and len(end):
        parts = [f"{r['board']}: {100 * r['mean_frac']:.0f}% of the optimum, {_pct(r['pct_optimal'])} optimal" for _, r in end.iterrows()]
        add("- **Submitted boards**: " + "; ".join(parts) + ".")
    summ = ctx.get("tournament_summary")
    if summ is not None and len(summ):
        top = summ.iloc[0]
        add(f"- **Best-playing evaluation in simulation**: {label_of(top['model'])} "
            f"({100 * top['best_frac']:.0f}% of the optimum on average).")
    rho = ctx.get("spearman")
    if rho:
        add(f"- **Do people use the evaluations that play best?** Rank correlation between fit to people and simulated "
            f"performance across {rho['n']} evaluators: ρ = {rho['plain']:+.2f} (softmax as proposed)"
            + (f", ρ = {rho['lapse']:+.2f} (with lapse)" if rho.get("lapse") is not None else "") + ". "
            "With so few evaluators this is descriptive, not a significance test.")
    add("")

    # ----------------------------------------------------------------- data
    add("## 1. Data\n")
    add("Cleaning log:\n")
    L.extend(f"- {n}" for n in ds.notes)
    add("")
    inc = ds.sessions[ds.sessions["included"]]
    if len(inc):
        facts = [f"{int(inc['device_touch'].fillna(False).astype(bool).sum())} of {len(inc)} on a touch device"]
        if inc["quiz_n"].sum():
            facts.append(f"comprehension check: {100 * inc['quiz_correct'].sum() / inc['quiz_n'].sum():.0f}% of answers correct")
        facts.append(f"{int(inc['has_survey'].sum())} completed the closing questions")
        add("Included sessions: " + "; ".join(facts) + ".\n")
        for col, title in [("math_background", "Math background"), ("seen_before", "Seen the puzzle before")]:
            vc = inc[col].fillna("(no answer)").value_counts()
            add(f"{title}: " + ", ".join(f"{k} {v}" for k, v in vc.items()) + ".\n")
    add(f"![Final scores]({figs['scores']})\n")
    rs = ctx.get("ratings")
    if rs is not None and len(rs):
        def clock(seconds):
            if pd.isna(seconds):
                return "–"
            return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.3g} min"

        add("### What people expected, and what they said afterwards\n")
        add("Before and after these rounds, players were asked how long it would take them to get a perfect score "
            "(ten choices from 10 seconds to 1 hour) and how fun the grid is (1 = not fun at all, 7 = very fun).\n")
        view = pd.DataFrame({
            "board": rs["board"],
            "answers (before / after)": [f"{a} / {b}" for a, b in zip(rs["answered_before"], rs["answered_after"])],
            "median time to perfect, before": rs["median_time_before_s"].map(clock),
            "after": rs["median_time_after_s"].map(clock),
            "median time actually played": rs["median_seconds_played"].map(clock),
            "% who reached the best score": rs["pct_optimal"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}%"),
            "mean fun, before": rs["mean_fun_before"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}"),
            "mean fun, after": rs["mean_fun_after"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}"),
            "change in fun (same people)": [
                "–" if pd.isna(c) else (f"{c:+.2f}" + ("" if pd.isna(se) else f" ± {se:.2f}"))
                for c, se in zip(rs["fun_change"], rs["fun_change_se"])],
        })
        add(md_table(view))
        add("")
    if "trajectory" in figs:
        add(f"![Score trajectories]({figs['trajectory']})\n")

    # ------------------------------------------------------ time and order
    g = ds.games
    inc = ds.sessions[ds.sessions["included"]]

    def secs(v):
        return "–" if pd.isna(v) else (f"{v:.1f} s" if v < 60 else f"{v / 60:.1f} min")

    add("### Time and order\n")
    add("Every click is saved with its time since the round began. The table gives medians per board.\n")
    rows = []
    for board, x in g.groupby("board", sort=True):
        rows.append({"board": board, "rounds": len(x),
                     "before the first click": secs(x["first_move_s"].median()),
                     "whole round": secs(x["duration_s"].median()),
                     "between clicks": secs(pd.Series([b[2] - a[2] for mv in x["moves"] for a, b in zip(mv, mv[1:])]).median() / 1000.0),
                     "rounds where the page was out of view": int((x["hidden_s"] > 0).sum())})
    add(md_table(pd.DataFrame(rows)))
    add("")
    screens = [("intro_s", "first screen"), ("instructions_s", "how-to-play screen"), ("quiz_s", "comprehension check"),
               ("rounds_s", "all rounds"), ("survey_s", "closing questions"), ("total_s", "whole visit")]
    timed = [(label, inc[col].median(), int(inc[col].notna().sum())) for col, label in screens if col in inc and inc[col].notna().any()]
    if timed:
        add("Median time per participant: " + "; ".join(f"{label} {secs(v)} ({n} participants)" for label, v, n in timed)
            + ". Screens other than the rounds are timed from app version 1.1.0 on.\n")
    orders = inc["board_order"].replace("", np.nan).dropna() if "board_order" in inc else pd.Series(dtype=object)
    if orders.nunique() > 1:
        add(f"The boards came in a random order: {orders.nunique()} different orders among {len(orders)} participants "
            f"({', '.join(f'{k}: {v}' for k, v in orders.value_counts().items())}). "
            "Mean submitted score ÷ best possible, by when the board was played (number of rounds in brackets):\n")
        done = g[g["end_reason"] != "abandoned"]
        cell = done.groupby(["board", "position"])["score_frac"].agg(["mean", "size"])
        view = pd.DataFrame({"board": sorted(done["board"].unique())})
        for pos in sorted(done["position"].unique()):
            view[f"played {['first', 'second', 'third'][pos - 1] if pos <= 3 else f'#{pos}'}"] = [
                f"{cell.loc[(b, pos), 'mean']:.2f} ({int(cell.loc[(b, pos), 'size'])})" if (b, pos) in cell.index else "–"
                for b in view["board"]]
        add(md_table(view))
        add("")
    elif len(orders):
        add(f"Every participant played the boards in the same order ({orders.iloc[0]}), so board size and practice cannot "
            "be told apart in this data.\n")

    # ------------------------------------------------------------ models
    add("## 2. Which evaluation function predicts people's moves?\n")
    add(f"There is one list of {len(cmp.models)} candidate evaluation functions, and they are all compared with each "
        "other. Each one gives every possible move a number; a player picks a move with probability ∝ exp(number). A "
        "candidate may look at the board the move would produce (its *board part*), at where the move is relative to the "
        "previous click (its *click-position part*), or both; the appendix lists the parts. For each candidate we find "
        "the weights that make the observed moves most likely, using some participants, and report the log-likelihood "
        f"of the *other* participants' moves ({'%d-fold' % ctx['folds']} cross-validation over participants). "
        "Zero means no better than picking a square at random; higher is better.\n")
    if "grid" in figs:
        add(f"![Every candidate]({figs['grid']})\n")
    add(f"The {min(top_n, len(t))} best of the {len(t)} candidates (all of them are in `tables/model_comparison.csv`):\n")
    add(f"![Model comparison]({figs['models']})\n")
    cols = ["label", "k", "nats_above_chance", "ci_lo", "ci_hi", "median_participant", "with_lapse", "lapse_rate",
            "p_chosen", "top1", "bic"]
    cols = [c for c in cols if c in t.columns]
    add(md_table(t[cols].head(top_n), formats={"nats_above_chance": "{:+.3f}", "ci_lo": "{:+.3f}", "ci_hi": "{:+.3f}",
                                    "median_participant": "{:+.3f}",
                                    "with_lapse": "{:+.3f}", "lapse_rate": "{:.2f}",
                                    "p_chosen": "{:.3f}", "top1": "{:.3f}", "bic": "{:.0f}"},
                 rename={"label": "evaluation function", "k": "free weights", "nats_above_chance": "nats/move above chance",
                         "ci_lo": "95% CI low", "ci_hi": "95% CI high", "median_participant": "median participant",
                         "with_lapse": "+ lapse", "lapse_rate": "lapse rate",
                         "p_chosen": "P(chosen move)", "top1": "top-1 accuracy", "bic": "BIC (in-sample)"}))
    add("")
    add("Column guide: *nats/move above chance* is the proposal's softmax model, pooled over all moves. It is a mean "
        "of log-probabilities, so it has no floor: one move that an evaluator considered next to impossible (say, a "
        "click that creates a hundred violations, scored by a penalty learned from people who never do that) can cost "
        "hundreds of nats and decide the ranking. *median participant* is the same quantity computed per person and "
        "then taken at the median, which such moves cannot move. *+ lapse* adds one parameter, the "
        "probability of a uniformly random move, which stops a few moves an evaluator finds disastrous from flattening "
        "its fit. *P(chosen move)* is the geometric-mean probability the "
        "model gave to the move actually made; *top-1 accuracy* counts how often the chosen move was among the "
        "model's favourites (ties share the credit).\n")

    add("### Fitted weights\n")
    params = cmp.params[cmp.params["model"].isin(t["model"].head(5))].copy()
    add("For the five best candidates.\n")
    params["model"] = params["model"].map(label_of)
    params["feature"] = params["feature"].map(lambda f: FEATURE_HELP.get(f, f))
    add(md_table(params, formats={"weight": "{:+.3f}", "weight_with_lapse": "{:+.3f}"},
                 rename={"model": "evaluation function", "weight": "weight (softmax)", "weight_with_lapse": "weight (with lapse)"}))
    add("")
    add("For one-term evaluators the weight is the inverse temperature β. For multi-term ones the weights are β·X1, "
        "β·X2, …; only their ratios are identifiable (for the linear evaluator, X2/X1 = −weight(violations) ÷ weight(ones)).\n")

    add("### By board size\n")
    bb = cmp.by_board.head(top_n).copy()
    bb.insert(0, "evaluation function", [label_of(m) for m in bb.index])
    add(md_table(bb.reset_index(drop=True), formats={c: "{:+.3f}" for c in cmp.by_board.columns}))
    add("")
    add("### By situation\n")
    present = [p for p in PHASES if p in cmp.by_phase.columns]
    L.extend(f"- **{p}**: {PHASE_HELP[p]}" for p in present)
    add("")
    add(f"![Fit by situation]({figs['phase']})\n")

    if len(cmp.best_by_participant):
        bp = cmp.best_by_participant
        add("### Which evaluation function is each participant using?\n")
        left_out = cmp.n_participants - cmp.n_participants_fit
        add("Every candidate was also fit to each participant separately (their own weights). A candidate's result for a "
            "person is how probable it made that person's moves, with a charge for every weight it needed (BIC); the "
            "candidate with the best result is that person's winner."
            + (f" {left_out} participant(s) with fewer than {cmp.min_participant_moves} moves are left out here." if left_out > 0 else "")
            + " `scripts/analyze_individuals.py` writes a page per person.\n")
        add(f"![Best model per participant]({figs['participants']})\n")
        firm = int((bp["belief"] >= 0.75).sum())
        same = int((bp["best_model"] == bp["best_with_lapse"]).sum())
        same_board = int(sum(E.parts(a)[0] == E.parts(b)[0] for a, b in zip(bp["best_model"], bp["best_with_lapse"])))
        add(f"- For {firm} of {len(bp)} participants the winner holds at least 75% of the belief (start by believing every "
            "candidate equally, then update on the person's moves). For the others the data cannot separate the winner "
            "from the runner-up.")
        add(f"- Median belief in the winner's board part, summed over every candidate that has it: "
            f"{100 * bp['board_belief'].median():.0f}%.")
        add(f"- If every candidate is allowed a share of random clicks, {same} of {len(bp)} participants keep the same "
            f"winner and {same_board} keep the same board part.\n")
        if cmp.bms:
            b = pd.DataFrame({"evaluation function": [label_of(m) for m in cmp.bms["models"]],
                              "participants best fit": bp["best_model"].value_counts().reindex(cmp.bms["models"]).fillna(0).astype(int).to_numpy(),
                              "estimated share of population": cmp.bms["frequency"],
                              "protected exceedance prob.": cmp.bms["pxp"]})
            b = b.sort_values("estimated share of population", ascending=False).head(top_n)
            add(md_table(b, formats={"estimated share of population": "{:.2f}", "protected exceedance prob.": "{:.3f}"}))
            add("")
            add(f"Random-effects Bayesian model selection (Rigoux et al., 2014) on −BIC/2. Bayesian omnibus risk "
                f"(probability that all evaluators are equally common): {cmp.bms['bor']:.3g}. "
                "The protected exceedance probability is the probability that an evaluator is the single most common one.\n")
        if ctx.get("truth_crosstab") is not None:
            add("Dummy-data check, the evaluator that generated each simulated player (rows) against the board part of "
                "the candidate that won for that player (columns):\n")
            ct = ctx["truth_crosstab"].copy()
            ct.columns = ["nothing about the board" if c == "none" else label_of(c) for c in ct.columns]
            ct.insert(0, "generated by", ct.index)
            add(md_table(ct.reset_index(drop=True)))
            add("")

    # ---------------------------------------------------------------- LLM
    add("## 3. The LLM evaluator\n")
    llm = ctx.get("llm")
    if llm and llm.get("cmp") is not None:
        lc = llm["cmp"]
        add(f"Model `{llm['model']}`, thinking off, one call per board state rating every move from 0 to 1. "
            f"Ratings exist for {llm['covered']} of {llm['total']} analysed moves. The comparison below uses the "
            f"{lc.n_participants} participants whose moves are all rated ({lc.n_moves} moves), and re-scores every "
            "evaluator on exactly those moves so the numbers are comparable with each other (not with section 2).\n")
        cols = [c for c in ["label", "k", "nats_above_chance", "ci_lo", "ci_hi", "with_lapse", "top1"] if c in lc.table]
        shown = pd.concat([lc.table.head(top_n), lc.table[lc.table["model"].map(lambda m: E.parts(m)[0] == "llm")]])
        shown = shown.drop_duplicates("model").sort_values("cv_ll", ascending=False)
        add(f"The {top_n} best candidates, and every candidate that uses the LLM rating:\n")
        add(md_table(shown[cols], formats={"nats_above_chance": "{:+.3f}", "ci_lo": "{:+.3f}", "ci_hi": "{:+.3f}",
                                           "with_lapse": "{:+.3f}", "top1": "{:.3f}"},
                     rename={"label": "evaluation function", "k": "free weights", "nats_above_chance": "nats/move above chance",
                             "ci_lo": "95% CI low", "ci_hi": "95% CI high", "with_lapse": "+ lapse",
                             "top1": "top-1 accuracy"}))
        add("")
    else:
        add("Not run. `python scripts/rate_states_llm.py --data <folder>` estimates the cost and collects the ratings; "
            "re-running this analysis then includes the LLM evaluator automatically.\n")

    # --------------------------------------------------------- termination
    add("## 4. When do people stop?\n")
    if end is not None and len(end):
        cols = ["board", "optimum", "rounds", "pct_submitted", "pct_out_of_moves", "pct_abandoned", "mean_score", "mean_frac",
                "pct_optimal", "pct_within_1", "pct_violation", "pct_stuck_at_stop", "pct_improvable3_at_stop",
                "median_moves", "median_moves_after_best", "median_seconds"]
        cols = [c for c in cols if c in end.columns]
        view = end[cols].set_index("board").T.astype(object)
        view.insert(0, "", [{
            "optimum": "best possible score", "rounds": "rounds", "pct_submitted": "% ended with Done",
            "pct_out_of_moves": "% ran out of moves", "pct_abandoned": "% abandoned",
            "mean_score": "mean submitted score", "mean_frac": "mean submitted score ÷ best possible",
            "pct_optimal": "% of submitted boards optimal", "pct_within_1": "% within 1 point of optimal",
            "pct_violation": "% submitted with a forbidden pattern",
            "pct_stuck_at_stop": "% of clean submitted boards with no safe square left",
            "pct_improvable3_at_stop": "% of clean submitted boards improvable within 3 moves",
            "median_moves": "median moves", "median_moves_after_best": "median moves after last improvement",
            "median_seconds": "median seconds",
        }[i] for i in view.index])
        style = {"optimum": "{:.0f}", "rounds": "{:.0f}", "mean_score": "{:.1f}", "mean_frac": "{:.2f}",
                 "median_moves": "{:.0f}", "median_moves_after_best": "{:.0f}", "median_seconds": "{:.0f}"}
        for key in view.index:
            fmt = style.get(key, "{:.0f}%")
            for c in view.columns[1:]:
                value = view.loc[key, c]
                view.loc[key, c] = "–" if pd.isna(value) else fmt.format(float(value))
        add(md_table(view.reset_index(drop=True)))
        add("")
    add(f"![Termination]({figs['termination']})\n")
    hz = ctx.get("hazard") or {}
    if hz.get("table") is not None and len(hz["table"]):
        add(f"Logistic model of stopping at a given board state ({hz['n']} decision points, {hz['n_stops']} stops, "
            f"{hz['n_participants']} participants; log-likelihood {hz['ll']:.1f} against {hz['ll0']:.1f} for a constant "
            "stopping rate). Intervals are 95% bootstrap intervals over participants.\n")
        add(md_table(hz["table"][["label", "odds_ratio", "or_lo", "or_hi"]],
                     formats={"odds_ratio": "{:.2f}", "or_lo": "{:.2f}", "or_hi": "{:.2f}"},
                     rename={"label": "predictor", "odds_ratio": "odds ratio", "or_lo": "95% low", "or_hi": "95% high"}))
        add("")
    sm = ctx.get("stop_models")
    if sm is not None and len(sm):
        add("### Does each evaluation function know when to stop?\n")
        add("If a player stops when no move looks better than the current board, then the evaluator they use should "
            "predict *when* they stop. For each evaluator, u = value(staying) − log Σ exp(value(move)) with its fitted "
            "weights, and P(stop) = sigmoid(bias + slope·u).\n")
        view = sm.copy()
        view["model"] = view["model"].map(label_of)
        add(md_table(view[["model", "auc", "gain_per_decision", "stop_bias", "stop_slope"]],
                     formats={"auc": "{:.3f}", "gain_per_decision": "{:+.4f}", "stop_bias": "{:+.2f}", "stop_slope": "{:.2f}"},
                     rename={"model": "evaluation function", "auc": "AUC", "gain_per_decision": "nats/decision over constant rate",
                             "stop_bias": "bias", "stop_slope": "slope"}))
        add("")

    # ---------------------------------------------------------- simulation
    add("## 5. How well does each evaluation function play?\n")
    tr = ctx.get("tournament")
    if tr is not None and len(tr):
        add(f"Each evaluation function was turned into a softmax player and played {int(tr['n_games'].iloc[0])} games per "
            "board size at each inverse temperature β ('greedy' = always a best move, stop when nothing beats staying). "
            "Stopping is one more option whose value is the evaluation of the current board. Cells show the mean final "
            "score as a share of the best possible, averaged over board sizes.\n")
        add("Read the search-based rows at finite β with care. A searching player values a reversible detour (remove a "
            "square, put it back) almost as highly as standing still, so at finite β it often reaches the best board and "
            "then wanders off it, sometimes until the moves run out. The table below therefore also gives the best board "
            "*visited*; the greedy column is the cleanest measure of what an evaluation function can achieve.\n")
        add(f"![Tournament]({figs['tournament']})\n")
        view = summ.copy()
        view["model"] = view["model"].map(label_of)
        view["best_beta"] = view["best_beta"].map(lambda b: "–" if pd.isna(b) else ("greedy" if np.isinf(b) else f"{b:g}"))
        add(md_table(view[["model", "best_frac", "best_variant", "best_beta", "best_pct_opt", "best_reached", "greedy_frac"]],
                     formats={"best_frac": "{:.3f}", "best_pct_opt": "{:.0f}", "best_reached": "{:.3f}", "greedy_frac": "{:.3f}"},
                     rename={"model": "evaluation function", "best_frac": "best final score ÷ optimum", "best_variant": "at setting",
                             "best_beta": "at β", "best_pct_opt": "% optimal there",
                             "best_reached": "best board visited ÷ optimum (same setting)",
                             "greedy_frac": "greedy final score ÷ optimum"}))
        add("")
        add("### Do people use the evaluations that play best?\n")
        add(f"![Human-likeness vs performance]({figs['humanlike']})\n")
        merged = ctx["merged"].copy()
        merged["model"] = merged["model"].map(label_of)
        cols = [c for c in ["model", "nats_above_chance", "with_lapse", "best_frac", "fitted_frac"] if c in merged]
        add(md_table(merged[cols], formats={"nats_above_chance": "{:+.3f}", "with_lapse": "{:+.3f}", "best_frac": "{:.3f}", "fitted_frac": "{:.3f}"},
                     rename={"model": "evaluation function", "nats_above_chance": "fit to people (softmax)", "with_lapse": "fit to people (+ lapse)",
                             "best_frac": "best simulated score ÷ optimum", "fitted_frac": "simulated score ÷ optimum at fitted weights"}))
        add("")
    fitted = ctx.get("fitted")
    if fitted is not None and len(fitted.table):
        add("### Do simulated players with the fitted weights look like the people?\n")
        add("Players were simulated with each evaluator's fitted weights, lapse rate and stopping rule. A good account of "
            "the data should reach scores close to the participants' (the vertical line).\n")
        add(f"![Posterior predictive check]({figs['ppc']})\n")
    else:
        add("Simulations were skipped (`--no-tournament`).\n")

    if "recovery" in figs:
        add("## 6. Model recovery\n")
        add("Players were simulated from each evaluator in turn and the per-participant fitting procedure was run on "
            "them. If the procedure is sound, each simulated player should be assigned to the evaluator that generated "
            "it (the diagonal); off-diagonal mass shows which evaluators this game cannot tell apart.\n")
        add(f"![Model recovery]({figs['recovery']})\n")

    add("## Appendix: the evaluation functions\n")
    with_llm = bool(llm and llm.get("cmp") is not None)
    board = E.BOARD_PARTS + (["llm"] if with_llm else [])
    add("Board parts (what the board would look like after the move):\n")
    add(md_table(pd.DataFrame([{"name": E.get(m).label, "terms": ", ".join(FEATURE_HELP.get(f, f) for f in E.get(m).features),
                                "what it computes": E.get(m).description} for m in board])))
    add("")
    add("Click-position parts (where the move is relative to the previous click):\n")
    add(md_table(pd.DataFrame([{"name": E.get(m).label, "terms": ", ".join(FEATURE_HELP.get(f, f) for f in E.get(m).features),
                                "what it computes": E.get(m).description} for m in E.POSITION_PARTS])))
    add("")
    add("The candidate list is every board part alone, every click-position part alone, every pairing of one board part "
        "with one click-position part, and random clicking (no weights; every move equally likely)."
        + (" The LLM rating is compared in section 3, on the participants whose moves are all rated." if with_llm else "") + "\n")
    add("Search-based evaluators (2-move, 3-move, rollouts) only consider lines of play that never toggle the same "
        "square twice and subtract 0.01 per move used, so that of two lines reaching the same score the shorter one is "
        "preferred.\n")

    path = Path(out_dir) / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
