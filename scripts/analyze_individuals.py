"""Which evaluation function is each participant using?

    python scripts/analyze_individuals.py --data data/raw --out results/real

Every candidate evaluation function (zgame.evaluators.candidates) is fit to one
participant at a time and the candidates are compared with each other. Writes
individuals.md, figures and tables. Names appear in the output if participants
gave them, so treat the output as identifying.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zgame import evaluators as E  # noqa: E402
from zgame import plots  # noqa: E402
from zgame.data import load_dataset  # noqa: E402
from zgame.decisions import build_decisions, default_features  # noqa: E402
from zgame.fit import fit  # noqa: E402
from zgame.individual import (  # noqa: E402
    person_fits, recovery_check, round_profile, step_table, strongest_rival, stuck_behaviour)
from zgame.llm import pick_rating_cache  # noqa: E402
from zgame.report import FEATURE_HELP, label_of, md_table  # noqa: E402


def clock(seconds) -> str:
    if seconds is None or pd.isna(seconds):
        return "–"
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.1f} min"


def pct(share) -> str:
    return "–" if share is None or pd.isna(share) else f"{100 * share:.0f}%"


def grid_of(fits: pd.DataFrame, column: str = "times_chance") -> pd.DataFrame:
    """Candidates laid out as board part (rows) x click-position part (columns)."""
    wide = fits.pivot(index="board_part", columns="position_part", values=column)
    rows = [b for b in ["none"] + E.BOARD_PARTS + ["llm"] if b in wide.index]
    return wide.loc[rows, [c for c in ["none"] + E.POSITION_PARTS if c in wide.columns]]


def _check(spec) -> float:
    """One simulated-player check; a plain function of its arguments so it can run in another process."""
    rounds, name, theta, names, n_sim, seed = spec
    return recovery_check(rounds, name, theta, names, n_sim=n_sim, seed=seed)["board"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-moves", type=int, default=15, help="skip participants with fewer moves in total")
    ap.add_argument("--recovery", type=int, default=20,
                    help="simulated players per check of whether the winner can be trusted (0 = skip the check)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="processes for the simulated-player checks (the results do not depend on this)")
    ap.add_argument("--llm-model", default=None, help="use this model's cached ratings (default: whichever has ratings)")
    ap.add_argument("--llm-cache", type=Path, default=ROOT / "data" / "llm_cache")
    ap.add_argument("--no-llm", action="store_true", help="ignore cached LLM ratings")
    args = ap.parse_args()
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    ds = load_dataset(args.data)
    cache = pick_rating_cache(args.llm_cache, args.llm_model)
    have_ratings = len(cache) > 0 and not args.no_llm
    dset = build_decisions(ds, default_features(E.candidates(llm=have_ratings)), seed=args.seed,
                           llm_lookup=cache.lookup if have_ratings else None)
    rated = None
    if have_ratings:
        col = dset.col("llm")
        rated = [np.isfinite(b.X[:, :, col]).all(1) for b in dset.blocks]
    sessions = ds.sessions[ds.sessions["included"]].set_index("pid")

    people, all_rounds, all_fits, winners, checks = [], [], [], [], []
    for pid, games in ds.games.groupby("pid"):
        if games["n_moves"].sum() < args.min_moves:
            continue
        s = sessions.loc[pid]
        who = s["name"] if isinstance(s.get("name"), str) and s["name"] else f"Anonymous participant {pid + 1}"

        # the candidate list for this person: the LLM rating joins only if (nearly) all their moves are rated
        mine = [b.pid == pid for b in dset.blocks]
        cands, subset = E.candidates(), None
        if rated is not None:
            n_all = sum(int((b.is_move & m).sum()) for b, m in zip(dset.blocks, mine))
            n_rated = sum(int((b.is_move & m & r).sum()) for b, m, r in zip(dset.blocks, mine, rated))
            if n_all and n_rated >= 0.95 * n_all:
                cands, subset = E.candidates(llm=True), rated
        fits = person_fits(dset, pid, cands, subset)
        fits.insert(0, "who", who)
        win = fits.iloc[0]
        rival = strongest_rival(fits)
        by_lapse = fits.sort_values("bic_lapse").iloc[0]
        row = {
            "pid": pid, "who": who, "moves": int(win["moves"]), "candidates": len(cands),
            "best_model": win["model"], "best_label": win["label"], "times_chance": win["times_chance"],
            "belief": win["belief"], "runner_up": fits["model"].iloc[1], "runner_up_belief": fits["belief"].iloc[1],
            "delta_bic": fits["bic"].iloc[1] - win["bic"],
            "board_part": win["board_part"], "position_part": win["position_part"],
            "board_belief": fits.loc[fits["board_part"] == win["board_part"], "belief"].sum(),
            "position_belief": fits.loc[fits["position_part"] == win["position_part"], "belief"].sum(),
            "rival": rival, "best_with_lapse": by_lapse["model"],
            "check_n": 0, "check_winner": np.nan, "check_rival": np.nan,
        }
        # could this much data tell the winner from its closest rival? (needs no people, only simulations)
        if args.recovery > 0 and rival is not None and "llm" not in (win["board_part"], E.parts(rival)[0]):
            rounds = [(int(g["m"]), int(g["n"]), len(g["moves"])) for _, g in games.iterrows()]
            plain = [c for c in cands if E.parts(c)[0] != "llm"]
            own = [m if subset is None else m & r for m, r in zip(mine, subset or mine)]
            for name, key in [(win["model"], "check_winner"), (rival, "check_rival")]:
                theta = fit(dset, E.get(name), own).theta
                checks.append((row, key, (rounds, name, theta, plain, args.recovery, args.seed + pid)))
            row["check_n"] = args.recovery
        winners.append(row)
        all_fits.append(fits)

        profiles, panels = [], []
        for _, g in games.iterrows():
            prof = round_profile(g["m"], g["n"], g["moves"], g["duration_s"], g["optimum"])
            prof.update({"pid": pid, "who": who, "board": g["board"], "end_reason": g["end_reason"],
                         "pre_time_s": g["pre_time_s"], "post_time_s": g["post_time_s"],
                         "pre_fun": g["pre_fun"], "post_fun": g["post_fun"]})
            profiles.append(prof)
            panels.append((f"{g['m']} × {g['n']}: final {prof['final']} of {g['optimum']}",
                           step_table(g["m"], g["n"], g["moves"]), g["optimum"]))
        all_rounds += profiles
        people.append({"pid": pid, "who": who, "session": s, "fits": fits, "row": row, "rounds": pd.DataFrame(profiles),
                       "panels": panels, "stuck": stuck_behaviour(dset, pid)})
        print(f"[{time.time() - t_start:6.1f}s] {who}: {win['label']}", flush=True)

    if checks:  # run after the fits so the checks can share the processors
        print(f"[{time.time() - t_start:6.1f}s] checking {len(checks)} results against simulated players", flush=True)
        specs = [c[2] for c in checks]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(_check, specs))
        else:
            results = [_check(spec) for spec in specs]
        for (row, key, _), share in zip(checks, results):
            row[key] = share

    W = pd.DataFrame(winners)
    lines = ["# Which evaluation function is each participant using?\n"]
    if ds.synthetic:
        lines.append("> **SYNTHETIC DATA.** These are simulated players, not people.\n")
    if not len(W):
        lines.append("No participant has enough moves to analyse.\n")
    else:
        n_cand = int(W["candidates"].max())
        lines += [
            "## The answer\n",
            md_table(pd.DataFrame({
                "participant": W["who"], "clicks": W["moves"],
                "evaluation function that fits best": W["best_label"],
                "typical click, compared with guessing": W["times_chance"].map(lambda v: f"{v:.1f}× as probable"),
                "share of belief": W["belief"].map(pct),
                "runner-up (its share)": [f"{label_of(m)} ({pct(b)})" for m, b in zip(W["runner_up"], W["runner_up_belief"])],
            })), "",
            "## How far to trust it\n",
            md_table(pd.DataFrame({
                "participant": W["who"],
                "belief in the winner's board part": [f"{label_of(b) if b != 'none' else 'nothing about the board'}: {pct(v)}"
                                                      for b, v in zip(W["board_part"], W["board_belief"])],
                "closest rival with a different board part": W["rival"].map(lambda m: "–" if m is None else label_of(m)),
                "simulated players using the winner: board part named correctly": [
                    "–" if not n else f"{round(v * n)} of {n}" for v, n in zip(W["check_winner"], W["check_n"])],
                "simulated players using the rival: board part named correctly": [
                    "–" if not n else f"{round(v * n)} of {n}" for v, n in zip(W["check_rival"], W["check_n"])],
                "winner if some clicks may be random": W["best_with_lapse"].map(label_of),
            })), "",
            "## How to read this\n",
            f"**The candidates.** There are {n_cand} candidate evaluation functions. At every moment, each one gives every "
            "square on the board a number, and a higher number means the square is more likely to be clicked next "
            "(probability proportional to exp(number), the softmax rule from the proposal). A candidate is built from up to "
            "two parts. The *board part* looks at the board the click would produce, for example how many squares are on "
            "and how many forbidden patterns there are. The *click-position part* looks at where the square is relative to "
            "the previous click, for example how far away it is. The list contains every board part alone, every "
            "click-position part alone, every pairing of the two, and random clicking. They are listed at the end.\n",
            "**The contest.** For one person and one candidate, the candidate's weights are tuned until the person's actual "
            "clicks come out as probable as possible. The candidate's result is how probable it made those clicks, with a "
            "charge for every weight it needed (this is the BIC; without the charge, a candidate with more weights would "
            "always look at least as good). The candidate with the best result wins. Every candidate is tuned and judged on "
            "the same clicks.\n",
            "**Typical click, compared with guessing.** Random guessing gives each square the same probability (1 in 36 on "
            "the 6×6 board). \"2.0× as probable\" means that on a typical click the winner gave the square the person "
            "really clicked twice that probability. It is measured on the same clicks the weights were tuned to, so it "
            "describes the fit and does not predict new data.\n",
            "**Share of belief.** Start by believing every candidate equally. Each click shifts belief towards the "
            "candidates that gave it a higher probability. The share is the belief the winner holds after all of the "
            "person's clicks. A low share means the data cannot separate the winner from the runner-up. It only compares "
            "the candidates in the list: a person can be doing something that no candidate describes.\n",
            "**Belief in the winner's board part.** The same shares, added up over every candidate that has the winner's "
            "board part. When the winner and runner-up differ only in the click-position part, this number is high even "
            "though the winner's own share is low.\n",
            "**Simulated players.** A check that needs no people. A computer player that really uses the winner (with the "
            "person's tuned weights) makes as many clicks as the person did, and the same contest is run on its clicks. "
            "This is repeated, and the count says how often the contest named the right board part. The same is done for a "
            "player that really uses the closest rival. If both counts are high, this amount of data is enough to tell the "
            "two apart.\n",
            "**Winner if some clicks may be random.** The contest again, with every candidate allowed to treat a share of "
            "clicks as random slips. If the winner changes, the answer depends on that choice.\n",
        ]
        if len(people) <= 12:
            fig = plots.fig_candidate_grid(
                [(p["who"], grid_of(p["fits"]), (p["row"]["board_part"], p["row"]["position_part"])) for p in people],
                args.out / "figures" / "candidate_grid_by_participant", label_of)
            lines.append(f"![Every candidate for every participant]({Path(fig).relative_to(args.out)})\n")

    for p in people:
        who, s, fits, row, r = p["who"], p["session"], p["fits"], p["row"], p["rounds"]
        lines.append(f"## {who}\n")
        device = "phone or tablet" if s["device_touch"] else "computer"
        lines.append(f"{device}; math background: {s['math_background'] or 'not given'}; seen it before: "
                     f"{s['seen_before'] or 'not given'}; {int(r['moves'].sum())} moves in {clock(r['seconds'].sum())}.\n")
        if s["strategy_text"]:
            lines.append(f"In their words: \"{s['strategy_text']}\"\n")

        ev = E.get(row["best_model"])
        lines.append(f"**Best described by: {ev.label}.** {ev.description}\n")
        theta = fits["weights"].iloc[0].split(", ") if ev.n_params else []
        if theta:
            lines.append("Its weights for this person (a positive weight makes a click more likely, a negative one less): "
                         + "; ".join(f"{FEATURE_HELP.get(f, f)} {w.rsplit(' ', 1)[1]}" for f, w in zip(ev.features, theta)) + ".\n")
        lines.append("The five best candidates:\n")
        top = fits.head(5)
        lines.append(md_table(pd.DataFrame({
            "evaluation function": top["label"], "weights": top["k"],
            "typical click vs. guessing": top["times_chance"].map(lambda v: f"{v:.1f}×"),
            "BIC (lower is better)": top["bic"].map(lambda v: f"{v:.0f}"),
            "share of belief": top["belief"].map(pct),
        })))
        lines.append("")
        if len(people) > 12:
            fig = plots.fig_candidate_grid([(who, grid_of(fits), (row["board_part"], row["position_part"]))],
                                           args.out / "figures" / f"participant_{p['pid'] + 1}_candidates", label_of)
            lines.append(f"![Every candidate for {who}]({Path(fig).relative_to(args.out)})\n")

        lines.append("### What they did, round by round\n")
        lines.append("These tables describe the play. They are not part of the comparison above.\n")
        fig = plots.fig_person(p["panels"], who, args.out / "figures" / f"participant_{p['pid'] + 1}")
        lines.append(f"![{who}]({Path(fig).relative_to(args.out)})\n")
        view = pd.DataFrame({
            "board": r["board"],
            "score": [f"{a} of {b}" for a, b in zip(r["final"], r["optimum"])],
            "moves (on / off)": [f"{a} ({b} / {c})" for a, b, c in zip(r["moves"], r["adds"], r["removes"])],
            "time": r["seconds"].map(clock),
            "before first click": r["first_move_s"].map(clock),
            "longest pause": r["longest_pause_s"].map(clock),
            "typical gap": r["median_gap_s"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f} s"),
        })
        lines += [md_table(view), ""]
        view = pd.DataFrame({
            "board": r["board"],
            "probes (tried, went red, undid)": [f"{a} ({100 * b:.0f}% of adds)" for a, b in zip(r["probes"], r["probe_share_of_adds"].fillna(0))],
            "blocked squares picked vs. chance": [
                "–" if pd.isna(a) else f"{100 * a:.0f}% vs. {100 * b:.0f}% ({n} adds)"
                for a, b, n in zip(r["blocked_add_rate"], r["blocked_add_chance"], r["informative_adds"])],
            "moves made under a forbidden pattern": r["moves_while_violating"],
            "trades (1 off, 2 on)": r["trades"],
            "restarts": r["restarts"],
            "largest drop from peak": r["max_drawdown"].map(lambda v: f"{100 * v:.0f}%"),
            "moves after best score": r["moves_after_best"],
            "reached best possible": ["yes, then left it" if b else ("yes" if a else "no") for a, b in zip(r["reached_optimum"], r["left_optimum"])],
        })
        lines += [md_table(view), ""]
        view = pd.DataFrame({
            "board": r["board"],
            "next click adjacent": r["step_adjacent"].map(lambda v: f"{100 * v:.0f}%"),
            "same row": r["step_same_row"].map(lambda v: f"{100 * v:.0f}%"),
            "same column": r["step_same_col"].map(lambda v: f"{100 * v:.0f}%"),
            "diagonal step": r["step_diagonal"].map(lambda v: f"{100 * v:.0f}%"),
            "mirror of previous click": r["step_mirror"].map(lambda v: f"{100 * v:.0f}%"),
            "final board": r["final_board"],
            "empty squares per row": r["zeros_per_row"],
            "per column": r["zeros_per_col"],
        })
        lines += [md_table(view), ""]
        stuck = p["stuck"]
        if stuck["stuck_states"]:
            lines.append(f"At the {stuck['stuck_states']} boards with no safe square left: stopped {stuck['stopped']} times, "
                         f"removed a square {stuck['removed']} times, tried a blocked square {stuck['tried_blocked_square']} times.\n")
        rated_rounds = r.dropna(subset=["pre_fun"])
        if len(rated_rounds):
            lines.append("Ratings: " + "; ".join(
                f"{x['board']} time to perfect {clock(x['pre_time_s'])} → {clock(x['post_time_s'])}, "
                f"fun {x['pre_fun']:.0f} → {'–' if pd.isna(x['post_fun']) else format(x['post_fun'], '.0f')}"
                for _, x in rated_rounds.iterrows()) + ".\n")

    if len(W):
        lines.append("## The candidate evaluation functions\n")
        lines.append("Board parts (what the board would look like after the click):\n")
        board = E.BOARD_PARTS + (["llm"] if (W["candidates"] > len(E.candidates())).any() else [])
        lines.append(md_table(pd.DataFrame([{"board part": E.get(b).label, "what it computes": E.get(b).description} for b in board])))
        lines.append("")
        lines.append("Click-position parts (where the square is relative to the previous click):\n")
        lines.append(md_table(pd.DataFrame([{"click-position part": E.get(b).label, "what it computes": E.get(b).description}
                                            for b in E.POSITION_PARTS])))
        lines.append("")
        lines.append(f"{len(board)} board parts alone, {len(E.POSITION_PARTS)} click-position parts alone, "
                     f"{len(board) * len(E.POSITION_PARTS)} pairings and random clicking: "
                     f"{1 + len(board) + len(E.POSITION_PARTS) + len(board) * len(E.POSITION_PARTS)} candidates."
                     + ("" if "llm" in board or not have_ratings else " The LLM rating joins the list only for "
                        "participants whose moves have all been rated.")
                     + ("" if have_ratings else " The LLM rating from the proposal is not in this run: it needs ratings "
                        "collected with `scripts/rate_states_llm.py`.") + "\n")

    pd.DataFrame(all_rounds).to_csv(args.out / "tables" / "individual_rounds.csv", index=False)
    if all_fits:
        pd.concat(all_fits).to_csv(args.out / "tables" / "individual_fits.csv", index=False)
        W.to_csv(args.out / "tables" / "individual_winners.csv", index=False)
    path = args.out / "individuals.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(people)} participants written to {path}")


if __name__ == "__main__":
    main()
