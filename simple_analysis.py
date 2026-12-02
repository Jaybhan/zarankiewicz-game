"""The whole analysis in one file.

    python simple_analysis.py strategies      which strategy is each person most likely using?
    python simple_analysis.py stopping        when do people press Done?
    python simple_analysis.py ratings         time played, expected difficulty and fun
    python simple_analysis.py simulate --strategy linear --weights 1,-2 --board 5 --steps 300

A "strategy" is an evaluation function plus the softmax rule:

    value(square)  = sum of weight_k * feature_k(square)
    P(click square) = exp(value(square)) / sum over all squares of exp(value)

Two things are imported instead of written here, because they are bookkeeping
and not part of the method: reading the data file (load_dataset) and computing
the feature numbers for every square (build_decisions, compute_features).
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from zgame.board import count_ones, count_violations, dtype_for, toggle_masks
from zgame.data import load_dataset
from zgame.decisions import build_decisions
from zgame.features import compute_features

# Where the data is read from and where results are written. Set the environment variables to use other
# folders, e.g.  ZGAME_DATA=data/dummy ZGAME_OUT=results/dummy_run python simple_analysis.py strategies
DATA = Path(os.environ.get("ZGAME_DATA", "data/raw"))
OUT = Path(os.environ.get("ZGAME_OUT", "results/simple"))
OPTIMUM = {4: 13, 5: 20, 6: 26}  # best possible score on the 4x4, 5x5 and 6x6 boards
MIN_CLICKS = 15  # people with fewer clicks than this are not analysed

# ---------------------------------------------------------------------------
# 1. THE STRATEGIES
# ---------------------------------------------------------------------------
# Each part is a list of (feature, sign). The sign says which way the weight is
# allowed to point: +1 means "more of this is good", -1 "more of this is bad",
# 0 means either. All features describe the board AFTER the click.
#
#   ones     +1 if the click turns a square on, -1 if it turns one off
#   viol     number of forbidden 3x3 patterns
#   score    the game's score: squares on, or 0 if there is a forbidden pattern
#   near     number of 3x3 patterns that are one square short of forbidden
#   imbal    how unevenly the rows and columns are filled
#   look2    best score reachable within 2 clicks (this one included)
#   look3    best score reachable within 3 clicks
#   h_dist   distance from the previous click
BOARD_PARTS = {
    "count": [("ones", +1)],
    "rules": [("score", +1)],
    "linear": [("ones", +1), ("viol", -1)],
    "threat": [("ones", +1), ("viol", -1), ("near", -1)],
    "balance": [("ones", +1), ("viol", -1), ("imbal", -1)],
    "look2": [("look2", +1)],
    "look3": [("look3", +1)],
}
POSITION_PARTS = {
    "near": [("h_dist", -1)],  # people tend to click close to where they last clicked
}
# The full list of 16: random clicking, each part alone, and every board part paired with "near".
STRATEGIES = {"random": []}
STRATEGIES.update(BOARD_PARTS)
STRATEGIES.update(POSITION_PARTS)
for b, b_feats in BOARD_PARTS.items():
    for p, p_feats in POSITION_PARTS.items():
        STRATEGIES[f"{b}+{p}"] = b_feats + p_feats

FEATURES = ["ones", "viol", "score", "near", "imbal", "look2", "look3", "h_dist"]


# ---------------------------------------------------------------------------
# 2. THE SOFTMAX AND THE FIT
# ---------------------------------------------------------------------------
def click_probabilities(x, weights):
    """x: (clicks, squares, features). Returns P(square) for every click, shape (clicks, squares)."""
    value = x @ weights
    e = np.exp(value - value.max(1, keepdims=True))  # subtracting the max only prevents overflow
    return e / e.sum(1, keepdims=True)


def log_likelihood(data, weights):
    """Sum over clicks of ln P(the square the person actually clicked).

    data is a list with one (x, clicked) pair per board size, because the
    4x4, 5x5 and 6x6 boards have different numbers of squares.
    """
    total = 0.0
    for x, clicked in data:
        p = click_probabilities(x, weights)
        total += np.log(p[np.arange(len(clicked)), clicked]).sum()
    return total


def fit(data, strategy):
    """Find the weights that make the clicks most probable. Returns (weights, log-likelihood)."""
    parts = STRATEGIES[strategy]
    n_clicks = sum(len(clicked) for _, clicked in data)
    if not parts:  # random: every square equally likely, nothing to fit
        return np.zeros(0), -sum(len(clicked) * np.log(x.shape[1]) for x, clicked in data)
    if n_clicks == 0:
        return np.zeros(len(parts)), 0.0

    # put every feature on the same scale so the search behaves well (undone at the end)
    scale = np.concatenate([x.reshape(-1, x.shape[2]) for x, _ in data]).std(0)
    scale[scale < 1e-9] = 1.0
    scaled = [(x / scale, clicked) for x, clicked in data]

    def loss(w):
        """What the search minimises: -log-likelihood, plus a tiny pull of the weights towards 0."""
        ll, slope = 0.0, np.zeros_like(w)
        for x, clicked in scaled:
            p = click_probabilities(x, w)
            rows = np.arange(len(clicked))
            ll += np.log(p[rows, clicked]).sum()
            # slope = features of the clicked square minus the average features the strategy expected
            slope += x[rows, clicked].sum(0) - np.einsum("ca,cak->k", p, x)
        return -ll + 0.02 * w @ w, -slope + 0.04 * w

    limits = [{+1: (0, None), -1: (None, 0), 0: (None, None)}[sign] for _, sign in parts]
    best = minimize(loss, np.zeros(len(parts)), jac=True, method="L-BFGS-B", bounds=limits)
    return best.x / scale, log_likelihood(scaled, best.x)


# ---------------------------------------------------------------------------
# 3. WHICH STRATEGY IS EACH PERSON MOST LIKELY USING?
# ---------------------------------------------------------------------------
def load_decisions():
    """Every decision of every person, with the feature numbers of every square at that moment.

    Returns a list with one block per board size. In a block: X[decision, square, feature],
    chosen[decision] (the square clicked, or -1 for pressing Done) and pid[decision] (the person).
    """
    return build_decisions(load_dataset(DATA), FEATURES, seed=0).blocks


def clicks_of(blocks, pid, strategy):
    """One person's clicks, cut down to the features this strategy uses."""
    cols = [FEATURES.index(f) for f, _ in STRATEGIES[strategy]]
    data = []
    for b in blocks:
        mine = (b.pid == pid) & (b.chosen >= 0)
        data.append((b.X[mine][:, :, cols].astype(float), b.chosen[mine]))
    return data


def strategies_for_person(blocks, pid):
    """Fit every strategy to one person. Returns a table, most likely strategy first."""
    rows = []
    for name, parts in STRATEGIES.items():
        data = clicks_of(blocks, pid, name)
        n_clicks = sum(len(clicked) for _, clicked in data)
        weights, ll = fit(data, name)
        rows.append({
            "pid": pid, "strategy": name, "clicks": n_clicks, "n_weights": len(parts),
            "log_likelihood": ll,
            # the likelihood itself, exp(log_likelihood), is too small for a computer to store
            # (e.g. 10^-400), so it is written as a power of ten
            "likelihood": f"10^{ll / np.log(10):.1f}",
            "probability_per_click": np.exp(ll / n_clicks),  # the typical probability given to one click
            # BIC: the log-likelihood with a charge for every weight. Without the charge, a strategy
            # with more weights could never do worse than a simpler one contained in it.
            "bic": len(parts) * np.log(n_clicks) - 2 * ll,
            "weights": " ".join(f"{f}={w:+.3f}" for (f, _), w in zip(parts, weights)),
        })
    table = pd.DataFrame(rows)
    # Bayes' rule with every strategy equally likely beforehand: P(strategy | clicks) is proportional to exp(-BIC/2)
    relative = np.exp(-(table["bic"] - table["bic"].min()) / 2)
    table["probability"] = relative / relative.sum()
    return table.sort_values("bic").reset_index(drop=True)


def run_strategies():
    blocks = load_decisions()
    people = np.unique(np.concatenate([b.pid for b in blocks]))
    tables = []
    for pid in people:
        if sum(((b.pid == pid) & (b.chosen >= 0)).sum() for b in blocks) < MIN_CLICKS:
            continue
        table = strategies_for_person(blocks, pid)
        tables.append(table)
        top = table.iloc[0]
        print(f"person {pid:3d}: {top['strategy']:16s} probability {top['probability']:.2f}   "
              f"log-likelihood {top['log_likelihood']:8.1f}   likelihood {top['likelihood']}", flush=True)
    everything = pd.concat(tables)
    winners = everything.groupby("pid").head(1)
    OUT.mkdir(parents=True, exist_ok=True)
    everything.to_csv(OUT / "all_strategies.csv", index=False)  # every strategy for every person
    winners.to_csv(OUT / "most_likely_strategy.csv", index=False)  # one row per person
    print("\nHow many people each strategy is the most likely one for:")
    print(winners["strategy"].value_counts().to_string())


# ---------------------------------------------------------------------------
# 4. WHEN DO PEOPLE PRESS DONE?
# ---------------------------------------------------------------------------
def stopping_table(blocks):
    """One row per decision (a click or Done) with facts about the board at that moment."""
    frames = []
    for b in blocks:
        opt = OPTIMUM[b.m]
        legal = b.info["viol"] == 0
        frames.append(pd.DataFrame({
            "board": f"{b.m}x{b.n}",
            "pressed_done": (b.chosen < 0).astype(int),
            "score_share": b.info["score"] / opt,
            "forbidden_pattern": (~legal).astype(int),
            # four yes/no facts about the moment (1 = yes)
            "no_safe_square_left": (legal & (b.info["safe"] == 0)).astype(int),  # every empty square would add a violation
            "score_at_least_90pct": (b.info["score"] >= 0.9 * opt).astype(int),  # 12+, 18+, 24+ on the three boards
            # no sequence of up to 3 clicks (e.g. one square off, two on) gives a higher score
            "no_higher_score_within_3": (b.X[:, :, FEATURES.index("look3")].max(1) <= b.info["score"] + 0.5).astype(int),
            "no_improvement_in_10_clicks": (b.since_best >= 10).astype(int),  # best score of the round not beaten lately
        }))
    return pd.concat(frames, ignore_index=True)


def run_stopping():
    table = stopping_table(load_decisions())

    print("The boards people submitted:")
    done = table[table["pressed_done"] == 1]
    legal = done[done["forbidden_pattern"] == 0]
    print(pd.DataFrame({
        "rounds": done.groupby("board").size(),
        "score, % of best possible": (100 * done.groupby("board")["score_share"].mean()).round(0),
        "% that were the best possible": (100 * (done["score_share"] == 1).groupby(done["board"]).mean()).round(0),
        "% with no safe square left": (100 * legal.groupby("board")["no_safe_square_left"].mean()).round(0),
        "% that could be beaten within 3 clicks": (100 * (1 - legal.groupby("board")["no_higher_score_within_3"].mean())).round(0),
    }).to_string())

    # At every moment the person either clicked or pressed Done. For each yes/no fact about the moment,
    # compare two shares: how often it is true at the moments Done was pressed, and how often it is true
    # at any moment. If the first is much larger, the fact goes with pressing Done; if they match, it does not.
    # Only moments with a legal board are used: with a forbidden pattern showing, the score is 0 and
    # people almost never press Done (1 round), so those moments say nothing about when people stop.
    moments = table[table["forbidden_pattern"] == 0].copy()
    moments["best_possible_score"] = (moments["score_share"] == 1).astype(int)

    def shares(fact, among, group):
        done = among[among["pressed_done"] == 1]
        return {"situation": fact, "among": group,
                "pct_of_done_presses": 100 * done[fact].mean(),  # true at this share of the Done presses
                "pct_of_all_moments": 100 * among[fact].mean(),  # true at this share of the moments
                "done_presses": int(done[fact].sum()), "moments": int(among[fact].sum())}

    # Having the best possible score is the main reason to stop, and it makes the other facts true
    # automatically (nothing can be added, nothing better exists). So it gets its own row, and the
    # other facts are looked at only for moments below the best possible score.
    below = moments[moments["best_possible_score"] == 0]
    result = pd.DataFrame(
        [shares("best_possible_score", moments, "all moments")]
        + [shares(fact, below, "moments below the best possible score")
           for fact in ["no_safe_square_left", "score_at_least_90pct", "no_improvement_in_10_clicks", "no_higher_score_within_3"]])
    print(f"\n{int(moments['pressed_done'].sum())} Done presses among {len(moments)} moments; "
          f"{int(below['pressed_done'].sum())} Done presses among {len(below)} moments below the best possible score")
    print("\nWhat goes with pressing Done:")
    print(result.round(3).to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "stopping.csv", index=False)


# ---------------------------------------------------------------------------
# 5. SIMULATE A STRATEGY AND TIME HOW LONG IT TAKES TO REACH THE BEST SCORE
# ---------------------------------------------------------------------------
def simulate(strategy, weights, size, steps, games=200, seed=0):
    """Play `games` games of `steps` clicks each on a size x size board, starting empty.

    The player never presses Done. Returns, for each game, the click on which the
    best possible score was first reached (-1 if never) and the best score seen.
    """
    m = n = size
    feats = [f for f, _ in STRATEGIES[strategy]]
    weights = np.asarray(weights, dtype=float)
    rng = np.random.default_rng(seed)
    flip = toggle_masks(m, n)  # flip[square] switches that square when XOR-ed onto a board
    boards = np.zeros((games, m), dtype=dtype_for(n))  # each board is stored as one binary number per row
    previous = np.full(games, -1)
    reached_at = np.full(games, -1)
    best_score = np.zeros(games, dtype=int)

    for step in range(1, steps + 1):
        playing = np.flatnonzero(reached_at < 0)  # games that reached the best score need no more clicks
        if len(playing) == 0:
            break
        if feats:
            x = compute_features(boards[playing], m, n, feats, prev=previous[playing], rng=rng).X.astype(float)
            p = click_probabilities(x, weights)
        else:
            p = np.full((len(playing), m * n), 1 / (m * n))
        # draw one square per game according to its probabilities
        square = (rng.random((len(playing), 1)) < p.cumsum(1)).argmax(1)
        boards[playing] ^= flip[square]
        previous[playing] = square
        score = np.where(count_violations(boards[playing]) == 0, count_ones(boards[playing]), 0)
        best_score[playing] = np.maximum(best_score[playing], score)
        reached_at[playing[score == OPTIMUM[size]]] = step
    return reached_at, best_score


def expected_steps_to_optimum(reached_at, steps):
    """Expected number of clicks to reach the best score.

    If every game reached it, this is the plain average. Games that ran out of
    clicks only tell us "more than `steps`", so the estimate is

        (all clicks played before reaching it) / (number of games that reached it)

    which assumes the chance of reaching it on the next click stays roughly
    constant. Returns infinity if no game reached it.
    """
    reached = reached_at > 0
    if not reached.any():
        return float("inf")
    clicks_played = np.where(reached, reached_at, steps).sum()
    return clicks_played / reached.sum()


def run_simulate(args):
    if args.weights is not None:
        weights = [float(w) for w in args.weights.split(",")] if args.weights else []
    else:  # use the weights fitted to one person (needs `strategies` to have been run first)
        fitted = pd.read_csv(OUT / "all_strategies.csv", keep_default_na=False)
        row = fitted[(fitted["pid"] == args.person) & (fitted["strategy"] == args.strategy)].iloc[0]
        weights = [float(w.split("=")[1]) for w in row["weights"].split()]
    if len(weights) != len(STRATEGIES[args.strategy]):
        raise SystemExit(f"{args.strategy} needs {len(STRATEGIES[args.strategy])} weights: "
                         + ", ".join(f for f, _ in STRATEGIES[args.strategy]))
    reached_at, best = simulate(args.strategy, weights, args.board, args.steps, args.games, args.seed)
    reached = reached_at > 0
    print(f"{args.strategy} on {args.board}x{args.board}, weights "
          + " ".join(f"{f}={w:+.3f}" for (f, _), w in zip(STRATEGIES[args.strategy], weights)))
    print(f"{args.games} games of {args.steps} clicks each")
    print(f"reached the best score ({OPTIMUM[args.board]}): {reached.sum()} of {args.games} games")
    if reached.any():
        print(f"average clicks among the games that reached it: {reached_at[reached].mean():.1f}")
    print(f"expected clicks to reach it: {expected_steps_to_optimum(reached_at, args.steps):.1f}")
    print(f"average best score seen: {best.mean():.2f}")


# ---------------------------------------------------------------------------
# 6. HOW LONG PEOPLE PLAYED, HOW HARD THEY EXPECTED IT TO BE, AND HOW FUN IT WAS
# ---------------------------------------------------------------------------
def rounds_table():
    """One row per round. The two questions were asked before and after the 5x5 and 6x6 rounds only:
    "how long would it take you to get a perfect score?" (ten choices, 10 seconds to 1 hour) and
    "how fun is this grid?" (1 = not fun at all, 7 = very fun)."""
    games = load_dataset(DATA).games
    return pd.DataFrame({
        "pid": games["pid"], "board": games["board"],
        "seconds_played": games["duration_s"],
        "reached_best": games["final_score"] == games["optimum"],  # the submitted board had the best possible score
        "expected_s_before": games["pre_time_s"], "expected_s_after": games["post_time_s"],
        "fun_before": games["pre_fun"], "fun_after": games["post_fun"],
    })


def run_ratings():
    rounds = rounds_table()
    both = rounds.dropna(subset=["expected_s_before", "expected_s_after"])  # people who answered before and after
    by = rounds.groupby("board")
    result = pd.DataFrame({
        "rounds": by.size(),
        "median_seconds_played": by["seconds_played"].median(),
        "median_seconds_played_if_reached_best": rounds[rounds["reached_best"]].groupby("board")["seconds_played"].median(),
        "pct_reached_best": 100 * by["reached_best"].mean(),
        "median_expected_s_before": by["expected_s_before"].median(),
        "median_expected_s_after": by["expected_s_after"].median(),
        "lowered_estimate": (both["expected_s_after"] < both["expected_s_before"]).groupby(both["board"]).sum(),
        "kept_estimate": (both["expected_s_after"] == both["expected_s_before"]).groupby(both["board"]).sum(),
        "raised_estimate": (both["expected_s_after"] > both["expected_s_before"]).groupby(both["board"]).sum(),
        "mean_fun_before": by["fun_before"].mean(),
        "mean_fun_after": by["fun_after"].mean(),
        "mean_fun_after_if_reached_best": rounds[rounds["reached_best"]].groupby("board")["fun_after"].mean(),
        "mean_fun_after_if_not": rounds[~rounds["reached_best"]].groupby("board")["fun_after"].mean(),
    })
    print(result.round(2).T.to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "ratings.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("strategies")
    sub.add_parser("stopping")
    sub.add_parser("ratings")
    sim = sub.add_parser("simulate")
    sim.add_argument("--strategy", required=True, choices=list(STRATEGIES))
    sim.add_argument("--board", type=int, required=True, choices=[4, 5, 6])
    sim.add_argument("--steps", type=int, required=True, help="clicks per game")
    sim.add_argument("--games", type=int, default=200)
    sim.add_argument("--weights", default=None, help="comma-separated, in the order the strategy lists its features")
    sim.add_argument("--person", type=int, default=None, help="use this person's fitted weights instead of --weights")
    sim.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.command == "strategies":
        run_strategies()
    elif args.command == "stopping":
        run_stopping()
    elif args.command == "ratings":
        run_ratings()
    else:
        if args.weights is None and args.person is None:
            raise SystemExit("give --weights or --person")
        run_simulate(args)
