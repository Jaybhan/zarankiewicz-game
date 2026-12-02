"""Figures for simple_analysis.py.

    python simple_analysis.py strategies     (first: writes the tables these figures read)
    python simple_figures.py

Writes eight figures to results/simple/figures/ and the numbers behind figure 4
to results/simple/time_to_optimum.csv.
"""
import numpy as np
import pandas as pd

from simple_analysis import (OPTIMUM, OUT, STRATEGIES, expected_steps_to_optimum, load_decisions, rounds_table, run_ratings,
                             run_stopping, simulate)
from zgame.plots import AQUA, BLUE, GREY, INK, INK2, MUTED, ORANGE, _round_bars, plt, save

FIGURES = OUT / "figures"
YELLOW = "#f2a600"  # fourth colour, checked to stay distinct from the other three for colour-blind readers
STEPS = 300  # clicks per simulated game
GAMES = 200  # simulated games per strategy and board
BOARD_COLOURS = {4: BLUE, 5: ORANGE, 6: AQUA}

LABELS = {
    "linear": "Ones and violations",
    "balance": "Ones, violations and unevenness",
    "threat": "Ones, violations and threats",
    "count": "Count of ones",
    "rules": "Game rules",
    "look3": "Depth 3 search",
    "look2": "Depth 2 search",
    "near": "Only stays near the last click",
}

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 10,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlepad": 8, "axes.labelpad": 7,
    "grid.linewidth": 0.7,
})


def board_part(strategy):
    return strategy.split("+")[0]


def place(fig, left, bottom, width, height):
    """An axes at an exact position, given in inches from the bottom left corner of the figure."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def finish(fig, name, title, subtitle, note=None):
    """Title and subtitle at the top left of the figure, an optional note at the bottom, then the file path."""
    width, height = fig.get_size_inches()
    fig.text(0.15 / width, 1 - 0.10 / height, title, fontsize=14, fontweight="bold", va="top", color=INK)
    fig.text(0.15 / width, 1 - 0.42 / height, subtitle, fontsize=10.5, va="top", color=INK2)
    if note:
        fig.text(0.15 / width, 0.08 / height, note, fontsize=8.5, va="bottom", color=MUTED, linespacing=1.45)
    return FIGURES / name


def label_after(ax, x, y, bold, muted, gap=44):
    """A bold value just past a mark, followed by a quieter remark."""
    ax.annotate(bold, (x, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.annotate(muted, (x, y), xytext=(7 + gap, 0), textcoords="offset points", va="center", fontsize=9.5, color=MUTED)


def bare(ax, keep=("left",)):
    """Remove the axis lines that carry no information."""
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(side in keep)


# ---------------------------------------------------------------------------
# 1. Which strategy people use
# ---------------------------------------------------------------------------
def figure_strategies(winners):
    counts = winners["strategy"].map(board_part).value_counts().reindex(list(LABELS), fill_value=0)
    counts = counts.sort_values(ascending=False, kind="stable")
    fig = plt.figure(figsize=(8.4, 4.5))
    ax = place(fig, 2.75, 0.55, 5.3, 3.0)
    y = np.arange(len(counts))[::-1]
    bars = ax.barh(y, counts.values, height=0.58, color=BLUE)
    for yi, v in zip(y, counts.values):
        label_after(ax, v, yi, f"{v}", f"{100 * v / len(winners):.0f}%", gap=10 + 8 * len(str(v)))
    ax.set_yticks(y, [LABELS[k] for k in counts.index])
    ax.set_xlim(0, counts.max() * 1.16)
    ax.set_xticks([])
    ax.set_ylim(-0.6, len(counts) - 0.4)
    bare(ax)
    path = finish(fig, "1_strategies", "Which strategy each person is most likely using",
                  f"Number of people, out of {len(winners)}, for whom each strategy is the most likely one",
                  "Every strategy except “Only stays near the last click” both evaluates the state of the board and prefers squares near the last click.")
    _round_bars(ax, bars, horizontal=True)
    return save(fig, path)


# ---------------------------------------------------------------------------
# 2. How sure we are
# ---------------------------------------------------------------------------
def figure_confidence(winners):
    p = winners["probability"].to_numpy()
    fig = plt.figure(figsize=(12.2, 4.9))
    ax = place(fig, 0.3, 0.75, 3.7, 2.75)
    ax2 = place(fig, 7.1, 0.75, 3.7, 2.75)

    # left: everyone together
    edges = np.linspace(0, 1, 11)
    n, _, bars = ax.hist(p, bins=edges, color=BLUE, rwidth=0.86)
    for left, v in zip(edges[:-1], n):
        if v:
            ax.text(left + 0.05, v + 1.2, f"{int(v)}", ha="center", fontsize=9.5, color=INK)
    ax.set_xlabel("probability of the most likely strategy")
    ax.set_xticks(edges[::2])
    ax.set_yticks([])
    ax.set_ylim(0, n.max() * 1.1)
    ax.set_xlim(0, 1)
    bare(ax, keep=("bottom",))
    ax.set_title("All people (number in each range)", loc="left")

    # right: one row per strategy, one dot per person
    board = winners["strategy"].map(board_part)
    order = list(board.value_counts().index)
    rng = np.random.default_rng(0)
    for row, key in enumerate(order[::-1]):
        values = p[(board == key).to_numpy()]
        spread = rng.uniform(-0.24, 0.24, len(values)) if len(values) > 1 else np.zeros(1)
        ax2.scatter(values, row + spread, s=26, color=BLUE, alpha=0.5, edgecolor="none", zorder=3, clip_on=False)
        ax2.vlines(np.median(values), row - 0.36, row + 0.36, color=INK, linewidth=2, zorder=4)
        label_after(ax2, 1.0, row, f"{np.median(values):.2f}", f"{len(values)} {'person' if len(values) == 1 else 'people'}", gap=34)
    ax2.set_yticks(range(len(order)), [LABELS[k] for k in order[::-1]])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.6, len(order) - 0.4)
    ax2.set_xticks(edges[::2])
    ax2.set_xlabel("probability of the most likely strategy")
    ax2.grid(axis="x")
    bare(ax2, keep=("bottom",))
    ax2.set_title("By strategy (one dot per person, black line at the median)", loc="left")
    path = finish(fig, "2_confidence", "How sure we are about each person's strategy",
                  f"Median probability {np.median(p):.2f}; {(p >= 0.8).sum()} of {len(p)} people are at 0.8 or above")
    _round_bars(ax, bars, horizontal=False)
    return save(fig, path)


# ---------------------------------------------------------------------------
# 3. Stopping
# ---------------------------------------------------------------------------
def figure_stopping(blocks):
    names = {
        "best_possible_score": "The board has the\nbest possible score",
        "no_safe_square_left": "Every empty square would\nintroduce a violation",
        "score_at_least_90pct": "The score is at least 90%\nof the best possible",
        "no_improvement_in_10_clicks": "The score has not improved\nin the last 10 clicks",
        "no_higher_score_within_3": "No higher score is reachable\nwithin 3 clicks",
    }
    table = pd.read_csv(OUT / "stopping.csv").set_index("situation")
    short = table.loc["no_higher_score_within_3"]
    below_rows = table[(table["among"] != "all moments") & (table["pct_of_done_presses"] > 0)]
    widest = below_rows.loc[below_rows["pct_of_done_presses"].idxmax()]  # recover the number of Done presses below the best score
    n_below = int(round(widest["done_presses"] / (widest["pct_of_done_presses"] / 100)))
    table = table.reindex(list(names))
    fig = plt.figure(figsize=(12.2, 6.8))
    ax = place(fig, 2.45, 1.0, 5.6, 4.25)
    ax2 = place(fig, 8.9, 1.0, 3.0, 4.25)

    # left: for each situation, how often it is true when Done is pressed and how often it is true at any moment
    y = np.array([4.45, 3.0, 2.0, 1.0, 0.0])  # the first row stands apart: it is about all moments, the rest about a subset
    at_done = ax.barh(y + 0.19, table["pct_of_done_presses"], height=0.34, color=BLUE, label="when people pressed Done")
    at_any = ax.barh(y - 0.19, table["pct_of_all_moments"], height=0.34, color=GREY, label="at any moment")
    for yi, a, b in zip(y, table["pct_of_done_presses"], table["pct_of_all_moments"]):
        ax.annotate(f"{a:.0f}%" if a >= 1 else f"{a:.1f}%", (a, yi + 0.19), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=10.5, fontweight="bold", color=INK)
        ax.annotate(f"{b:.0f}%" if b >= 1 else f"{b:.1f}%", (b, yi - 0.19), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK2)
    ax.annotate("When the score is below the best possible:", (0, 3.72), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=9.5, fontstyle="italic", color=INK2)
    ax.set_yticks(y, list(names.values()))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 5.0)
    ax.set_xticks([])
    bare(ax)
    ax.legend(loc="upper right", fontsize=9.5, handlelength=1.1, handleheight=0.9, borderaxespad=0.2)
    ax.set_title("How often each situation was true\n(% of Done presses, and % of all moments)", loc="left")

    # right: the boards people submitted: how many were the best possible
    shares = [100 * (b.info["score"][b.chosen < 0] == OPTIMUM[b.m]).mean() for b in blocks]
    x = np.arange(len(blocks))
    bars2 = ax2.bar(x, shares, width=0.5, color=BLUE)
    for xi, v in zip(x, shares):
        ax2.text(xi, v + 2, f"{v:.0f}%", ha="center", fontsize=10.5, fontweight="bold", color=INK)
    ax2.set_xticks(x, [f"{b.m} × {b.n} board" for b in blocks])
    ax2.set_ylim(0, 100)
    ax2.set_yticks([])
    bare(ax2, keep=("bottom",))
    ax2.set_title("Submitted boards that had the best\npossible score (% of submitted boards)", loc="left")
    path = finish(fig, "3_stopping", "When people press Done",
                  "What was true of the board when people pressed Done, compared with what is true at any moment",
                  "A moment is any point at which the person could click or press Done, with no violation on the board. "
                  "A blue bar much longer than its grey bar means the situation goes with pressing Done.\n"
                  f"Of the {n_below} Done presses below the best possible score, {n_below - int(short['done_presses'])} "
                  "came when a higher score was still reachable within 3 clicks; only "
                  f"{int(short['done_presses'])} came when none was.")
    _round_bars(ax, list(at_done) + list(at_any), horizontal=True)
    _round_bars(ax2, bars2, horizontal=False)
    return save(fig, path)


# ---------------------------------------------------------------------------
# 4. Time to reach the best score
# ---------------------------------------------------------------------------
def median_weights(everything, winners, strategy):
    """Median of each fitted weight over the people this strategy is the most likely one for."""
    people = winners.loc[winners["strategy"] == strategy, "pid"]
    rows = everything[(everything["strategy"] == strategy) & everything["pid"].isin(people)]["weights"]
    table = np.array([[float(w.split("=")[1]) for w in text.split()] for text in rows])
    return np.median(table, axis=0), len(people)


def share_reached(reached_at, total, steps):
    """Share of games that have reached the best score after 1, 2, ..., steps clicks."""
    hits = np.bincount(reached_at[(reached_at > 0) & (reached_at <= steps)], minlength=steps + 1)[1:]
    return 100 * hits.cumsum() / total


def people_reached(blocks, steps):
    """The same curve for the real rounds: after how many clicks did each round first show the best score?"""
    curves = {}
    for b in blocks:
        rounds = pd.DataFrame({"round": b.game, "clicks": b.t, "best": b.info["score"] == OPTIMUM[b.m]})
        first = rounds[rounds["best"]].groupby("round")["clicks"].min()
        reached_at = first.reindex(rounds["round"].unique()).fillna(-1).astype(int).to_numpy()
        curves[b.m] = share_reached(reached_at, len(reached_at), steps)
    return curves


def simulate_strategies(everything, winners):
    """Simulate every strategy that is the most likely one for at least 3 people, with their median weights."""
    counts = winners["strategy"].value_counts()
    panels, rows = [], []
    for strategy in [s for s in counts.index if counts[s] >= 3]:
        weights, n_people = median_weights(everything, winners, strategy)
        curves = {}
        for size in OPTIMUM:
            reached_at, best = simulate(strategy, weights, size, STEPS, GAMES)
            curves[size] = share_reached(reached_at, GAMES, STEPS)
            rows.append({
                "strategy": strategy, "people": n_people, "board": f"{size}x{size}",
                "weights": " ".join(f"{f}={w:+.3f}" for (f, _), w in zip(STRATEGIES[strategy], weights)),
                "games": GAMES, "clicks_per_game": STEPS, "games_reached_best": int((reached_at > 0).sum()),
                "expected_clicks_to_best": expected_steps_to_optimum(reached_at, STEPS),
                "average_best_score": best.mean(), "best_possible": OPTIMUM[size],
            })
        panels.append((LABELS[board_part(strategy)], f"most likely strategy for {n_people} people", curves))
    pd.DataFrame(rows).to_csv(OUT / "time_to_optimum.csv", index=False)
    return panels


def draw_curves(ax, curves, title, subtitle):
    clicks = np.arange(1, STEPS + 1)
    for size, curve in curves.items():
        ax.plot(clicks, curve, color=BOARD_COLOURS[size], linewidth=1.9, solid_capstyle="round", label=f"{size} × {size} board")
    ax.set_title(title, loc="left", pad=22, fontsize=10)
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 7), textcoords="offset points", fontsize=9, color=MUTED)
    ax.set_ylim(0, 100)
    ax.set_xlim(0, STEPS)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.grid(axis="y")
    bare(ax, keep=("bottom",))


def figure_time_to_optimum(everything, winners, blocks):
    panels = simulate_strategies(everything, winners)
    n_cols = int(np.ceil(len(panels) / 2))
    small_w, small_h, gap_x, gap_y = 2.55, 1.75, 0.45, 0.95
    people_w, people_h, bottom = 3.2, 2 * small_h + gap_y, 1.25
    first_left = 0.9 + people_w + 0.85
    fig = plt.figure(figsize=(first_left + n_cols * small_w + (n_cols - 1) * gap_x + 0.25, bottom + people_h + 1.45))

    # left, full height: what people actually did
    people_ax = place(fig, 0.9, bottom, people_w, people_h)
    people = people_reached(blocks, STEPS)
    draw_curves(people_ax, people, "People", "their actual rounds")
    for size, curve in people.items():  # name each line where it ends; the colours mean the same in every panel
        people_ax.annotate(f"{size} × {size} board", (STEPS, curve[-1]), xytext=(-3, 7), textcoords="offset points",
                           ha="right", fontsize=9.5, color=INK)
    people_ax.set_xlabel("clicks made")
    people_ax.set_ylabel("rounds that have reached the best possible score")

    # right: one small panel per strategy
    for i, (title, subtitle, curves) in enumerate(panels):
        row, col = i // n_cols, i % n_cols
        ax = place(fig, first_left + col * (small_w + gap_x), bottom + (1 - row) * (small_h + gap_y), small_w, small_h)
        draw_curves(ax, curves, title, subtitle)
        ax.tick_params(labelleft=(col == 0))
        if row == 1:
            ax.set_xlabel("clicks made")
    handles, names = people_ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(1 - 0.2 / fig.get_figwidth(), 1 - 0.05 / fig.get_figheight()),
               ncol=3, fontsize=10, handlelength=1.6, columnspacing=1.6)
    path = finish(fig, "4_time_to_optimum", "How quickly each strategy reaches the best possible score",
                  "Share of rounds that have reached it after each number of clicks",
                  f"Strategy panels: {GAMES} simulated rounds per board, played with the median fitted weights of the people the strategy is the most "
                  "likely one for. Simulated players never press Done.\n"
                  "People panel: the real rounds. People press Done, so a round submitted before reaching the best score never counts as reaching it.")
    return save(fig, path)


# ---------------------------------------------------------------------------
# 5 and 6. Time played, expected difficulty, and fun
# ---------------------------------------------------------------------------
def duration(seconds):
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.2g} min"


def value_label(ax, x, y, text, bold=False):
    ax.annotate(text, (x, y), xytext=(7, 0), textcoords="offset points", va="center",
                fontsize=10.5 if bold else 10, fontweight="bold" if bold else "normal", color=INK if bold else INK2)


def figure_difficulty(ratings):
    boards = list(ratings.index)
    names = [b.replace("x", " × ") + " board" for b in boards]
    fig = plt.figure(figsize=(12.2, 5.6))
    ax = place(fig, 1.35, 0.95, 5.6, 3.3)
    ax2 = place(fig, 8.2, 0.95, 3.7, 3.3)

    # left: time actually played against the time people said a perfect score would take
    series = [("median_seconds_played", "time actually played", BLUE, 0.27),
              ("median_expected_s_before", "expected time to a perfect score (asked before playing)", GREY, 0.0),
              ("median_expected_s_after", "expected time to a perfect score (asked after playing)", MUTED, -0.27)]
    y = np.arange(len(boards))[::-1].astype(float)
    drawn = []
    for column, label, colour, shift in series:
        minutes = ratings[column].to_numpy() / 60
        drawn += list(ax.barh(y + shift, np.nan_to_num(minutes), height=0.24, color=colour, label=label))
        for yi, m in zip(y, minutes):
            if np.isfinite(m):
                value_label(ax, m, yi + shift, duration(60 * m), bold=(colour == BLUE))
    ax.annotate("not asked for this board", (0, y[0] - 0.14), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=9.5, fontstyle="italic", color=MUTED)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(-0.55, len(boards) - 0.45)
    ax.set_xticks([])
    bare(ax)
    ax.legend(loc="upper right", fontsize=9.5, handlelength=1.1, handleheight=0.9, borderaxespad=0.0)
    ax.set_title("Time played and time expected (medians)", loc="left")

    # right: did people change their estimate after playing?
    asked = [b for b in boards if np.isfinite(ratings.loc[b, "median_expected_s_before"])]
    y2 = np.arange(len(asked))[::-1].astype(float)
    parts = [("lowered_estimate", "lowered it", AQUA), ("kept_estimate", "kept it", "#e1e0d9"), ("raised_estimate", "raised it", ORANGE)]
    total = ratings.loc[asked, [c for c, _, _ in parts]].sum(axis=1).to_numpy()
    left = np.zeros(len(asked))
    for column, label, colour in parts:
        share = 100 * ratings.loc[asked, column].to_numpy() / total
        ax2.barh(y2, share - 0.8, left=left + 0.4, height=0.42, color=colour)  # the small gap separates the segments
        for yi, l, w in zip(y2, left, share):
            ax2.text(l + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)
            if yi == y2[0]:
                ax2.text(l + w / 2, yi + 0.33, label, ha="center", va="bottom", fontsize=9.5, color=INK2)
        left += share
    ax2.set_yticks(y2, [b.replace("x", " × ") + " board" for b in asked])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.6, len(asked) - 0.2)
    ax2.set_xticks([])
    bare(ax2, keep=())
    ax2.set_title("After playing, people changed their estimate\n(% of those who answered both times)", loc="left")
    path = finish(fig, "5_difficulty", "How hard people expected each board to be, and how long they actually played",
                  "People guessed a perfect score would take minutes; they played for about a minute",
                  "The estimate was one of ten choices from 10 seconds to 1 hour. Rounds that reached the best possible score took a median of "
                  + ", ".join(f"{duration(ratings.loc[b, 'median_seconds_played_if_reached_best'])} ({b.replace('x', ' × ')})" for b in boards) + ".\n"
                  "Share of rounds that reached the best possible score: "
                  + ", ".join(f"{ratings.loc[b, 'pct_reached_best']:.0f}% ({b.replace('x', ' × ')})" for b in boards) + ".")
    _round_bars(ax, drawn, horizontal=True)
    return save(fig, path)


def figure_fun(ratings):
    asked = [b for b in ratings.index if np.isfinite(ratings.loc[b, "mean_fun_before"])]
    names = [b.replace("x", " × ") + " board" for b in asked]
    fig = plt.figure(figsize=(12.2, 5.4))
    axes = [place(fig, 1.35, 1.75, 4.4, 2.2), place(fig, 7.45, 1.75, 4.4, 2.2)]
    panels = [
        ("Before and after playing", [("mean_fun_after", "after playing", BLUE), ("mean_fun_before", "before playing", GREY)]),
        ("After playing, by how the round went", [("mean_fun_after_if_reached_best", "reached the best possible score", AQUA),
                                                  ("mean_fun_after_if_not", "did not reach it", ORANGE)]),
    ]
    y = np.arange(len(asked))[::-1].astype(float)
    for ax, (title, series) in zip(axes, panels):
        drawn = []
        for (column, label, colour), shift in zip(series, (0.19, -0.19)):
            values = ratings.loc[asked, column].to_numpy()
            drawn += list(ax.barh(y + shift, values - 1, left=1, height=0.34, color=colour, label=label))  # the scale starts at 1
            for yi, v in zip(y, values):
                value_label(ax, v, yi + shift, f"{v:.2f}", bold=(shift > 0))
        ax.set_yticks(y, names)
        ax.set_xlim(1, 7)
        ax.set_ylim(-0.6, len(asked) - 0.4)
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7], ["1\nnot fun\nat all", "2", "3", "4", "5", "6", "7\nvery\nfun"])
        ax.grid(axis="x")
        bare(ax, keep=("left",))
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.34), ncol=2, fontsize=9.5, handlelength=1.1, handleheight=0.9,
                  borderaxespad=0.0, columnspacing=1.8)
        ax.set_title(title, loc="left")
        ax.figure.canvas.draw()
        _round_bars(ax, drawn, horizontal=True)
    path = finish(fig, "6_fun", "How fun people found each board",
                  "Average answer to “how fun is this grid?”, from 1 (not fun at all) to 7 (very fun)",
                  "Everyone played the 5 × 5 board before the 6 × 6 board, so a difference between the boards may partly be the order they came in.")
    return save(fig, path)


# ---------------------------------------------------------------------------
# 8 and 9. The full spread of answers behind figures 5 and 6
# ---------------------------------------------------------------------------
TIME_CHOICES = [10, 30, 60, 120, 300, 600, 1200, 1800, 2400, 3600]  # the ten answers offered, in seconds
TIME_LABELS = ["10 s", "30 s", "1 min", "2 min", "5 min", "10 min", "20 min", "30 min", "40 min", "1 h"]


def paired_counts(ax, before, after, values, labels, title, legend="upper right"):
    """Two bars per possible answer: how many people gave it before playing (grey) and after (blue)."""
    x = np.arange(len(values))
    for answers, shift, colour, label in [(before, -0.2, GREY, "before playing"), (after, 0.2, BLUE, "after playing")]:
        counts = [int((answers == v).sum()) for v in values]
        ax.bar(x + shift, counts, width=0.38, color=colour, label=f"{label} ({int(answers.notna().sum())} answers)")
        for xi, c in zip(x, counts):
            if c:
                ax.text(xi + shift, c + 0.6, str(c), ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(x, labels)
    ax.set_yticks([])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    bare(ax, keep=("bottom",))
    ax.legend(loc=legend, fontsize=9, handlelength=1.1, handleheight=0.9, borderaxespad=0.0)
    ax.set_title(title, loc="left")


def figure_distributions(rounds):
    """How many people gave each answer, before and after playing: expected time (top) and fun (bottom)."""
    fig = plt.figure(figsize=(12.6, 7.9))
    questions = [
        ("expected_s", TIME_CHOICES, TIME_LABELS, "expected time to a perfect score", "upper right", 4.55),
        ("fun", [1, 2, 3, 4, 5, 6, 7], ["1\nnot fun\nat all", "2", "3", "4", "5", "6", "7\nvery\nfun"],
         "how fun is this grid?", "upper left", 0.95),
    ]
    for column, values, labels, question, legend, bottom in questions:
        for i, board in enumerate(["5x5", "6x6"]):
            r = rounds[rounds["board"] == board]
            ax = place(fig, 0.35 + i * 6.15, bottom, 5.75, 2.0)
            paired_counts(ax, r[f"{column}_before"], r[f"{column}_after"], values, labels,
                          f"{board.replace('x', ' × ')} board: {question}", legend=legend)
            both = r.dropna(subset=[f"{column}_before", f"{column}_after"])
            change = both[f"{column}_after"] - both[f"{column}_before"]
            ax.set_title(ax.get_title(loc="left"), loc="left", pad=22)
            ax.text(0, 1.035, f"After playing: {int((change < 0).sum())} people lowered their answer, "
                    f"{int((change == 0).sum())} kept it, {int((change > 0).sum())} raised it",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=INK2)
    path = finish(fig, "8_distributions", "Expected time and fun: every answer, before and after playing",
                  "How many people chose each answer. Top: expected time. Bottom: fun rating")
    return save(fig, path)


# ---------------------------------------------------------------------------
# 7. Every person's probabilities, one bar per person
# ---------------------------------------------------------------------------
def figure_mix(everything):
    """One stacked bar per person: how their probability is split between the strategies."""
    groups = [("linear", "Ones and violations", BLUE), ("balance", "Ones, violations and unevenness", ORANGE),
              ("threat", "Ones, violations and threats", AQUA), ("count", "Count of ones", YELLOW)]
    # add up each person's probability by board part (a strategy with and without "near" counts together)
    shares = everything.assign(part=everything["strategy"].map(board_part)).pivot_table(
        index="pid", columns="part", values="probability", aggfunc="sum").fillna(0)
    shares["other"] = shares.drop(columns=[g for g, _, _ in groups]).sum(axis=1)
    shares = shares.sort_values(["linear", "balance"])  # people ordered by their probability of "ones and violations"

    fig = plt.figure(figsize=(12.2, 5.6))
    ax = place(fig, 0.85, 1.55, 11.1, 3.0)
    x = np.arange(len(shares))
    bottom = np.zeros(len(shares))
    for key, label, colour in groups + [("other", "Any other strategy", GREY)]:
        ax.bar(x, shares[key], bottom=bottom, width=0.82, color=colour, label=label, linewidth=0)
        bottom += shares[key].to_numpy()
    ax.axhline(0.5, color=INK, linewidth=0.9)
    ax.set_xlim(-0.8, len(shares) - 0.2)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks([])
    ax.set_xlabel(f"the {len(shares)} people, ordered by their probability of “ones and violations”")
    ax.set_ylabel("probability")
    bare(ax, keep=("left",))
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=5, fontsize=9.5, handlelength=1.1, handleheight=0.9,
              borderaxespad=0.0, columnspacing=1.8)
    path = finish(fig, "7_mix", "How each person's probability is split between the strategies",
                  "One bar per person; a bar that is mostly one colour is a person we are sure about",
                  "Each colour adds up the strategy with and without the preference for nearby squares. “Any other strategy”: game rules, "
                  "depth 2 or 3 search, only staying near the last click, or random.")
    return save(fig, path)


if __name__ == "__main__":
    everything = pd.read_csv(OUT / "all_strategies.csv", keep_default_na=False)
    winners = pd.read_csv(OUT / "most_likely_strategy.csv", keep_default_na=False)
    run_stopping()  # writes the stopping table that figure 3 reads
    blocks = load_decisions()
    run_ratings()  # writes the ratings table that figures 5 and 6 read
    ratings = pd.read_csv(OUT / "ratings.csv", index_col="board")
    for path in [figure_strategies(winners), figure_confidence(winners), figure_stopping(blocks),
                 figure_time_to_optimum(everything, winners, blocks), figure_difficulty(ratings), figure_fun(ratings), figure_mix(everything),
                 figure_distributions(rounds_table())]:
        print("wrote", path)
