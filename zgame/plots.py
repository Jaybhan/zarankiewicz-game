"""Figures for the report and the paper.

House style: one blue for single-series charts, blue/orange(/aqua) in that
fixed order when series must be told apart, a one-hue ramp for magnitude and a
blue-grey-red ramp only where values have a meaningful midpoint. Thin marks,
solid hairline grids, text always in ink rather than in the series colour.
Every figure has a CSV twin written by the analysis script, so no value is
readable from colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY = "#c3c2b7"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#a12c2b", "#e34948", "#f2b3ae", "#f0efec", "#9ec5f4", "#2a78d6", "#104281"])

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "legend.frameon": False, "legend.fontsize": 8, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
    "pdf.fonttype": 42,
})


def save(fig, out_stem: Path) -> Path:
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"))
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)
    return out_stem.with_suffix(".png")


def _round_bars(ax, bars, horizontal: bool, radius_px: float = 3.0) -> None:
    """Redraw bars with a rounded data end and a square baseline end.

    Call this last, after axis limits and tight_layout are final: the corner
    radius is converted from pixels to data units using the current transform.
    """
    ax.figure.canvas.draw()
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(0, 0), (1, 1)])
    ux, uy = abs(x1 - x0), abs(y1 - y0)  # data units per pixel
    move, line, curve, close = MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CLOSEPOLY
    for bar in bars:
        x, y, w, h = bar.get_x(), bar.get_y(), bar.get_width(), bar.get_height()
        if w <= 0 or h <= 0:
            continue
        if horizontal:  # baseline on the left, data end on the right
            rx, ry = min(radius_px * ux, w), min(radius_px * uy, h / 2)
            verts = [(x, y), (x + w - rx, y), (x + w, y), (x + w, y + ry), (x + w, y + h - ry),
                     (x + w, y + h), (x + w - rx, y + h), (x, y + h), (x, y)]
        else:  # baseline at the bottom, data end on top
            rx, ry = min(radius_px * ux, w / 2), min(radius_px * uy, h)
            verts = [(x, y), (x, y + h - ry), (x, y + h), (x + rx, y + h), (x + w - rx, y + h),
                     (x + w, y + h), (x + w, y + h - ry), (x + w, y), (x, y)]
        codes = [move, line, curve, curve, line, curve, curve, line, close]
        bar.set_visible(False)
        ax.add_patch(PathPatch(MPath(verts, codes), fc=bar.get_facecolor(), ec="none", zorder=bar.get_zorder()))


def _dot(ax, x, y, color, size=42, **kw):
    """Marker with a surface-coloured ring so overlapping marks stay legible."""
    return ax.scatter(x, y, s=size, color=color, edgecolor=SURFACE, linewidth=1.4, zorder=4, **kw)


def _text_on(fill_rgba) -> str:
    r, g, b = fill_rgba[:3]
    return "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.55 else INK


def _heatmap(ax, values, row_labels, col_labels, cmap, vmin, vmax, fmt="{:.2f}", fontsize=7.5):
    values = np.asarray(values, dtype=float)
    masked = np.ma.masked_invalid(values)
    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xticks(np.arange(-0.5, len(col_labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)  # surface gaps between cells
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=fontsize,
                        color=_text_on(im.cmap(im.norm(values[i, j]))))
    return im


# --------------------------------------------------------------------------
def fig_scores(games, out):
    """Final scores per board size, with the best possible score marked."""
    boards = sorted(games["board"].unique(), key=lambda b: tuple(int(v) for v in b.split("x")))
    fig, axes = plt.subplots(1, len(boards), figsize=(2.9 * len(boards), 2.6), squeeze=False)
    drawn = []
    for ax, board in zip(axes[0], boards):
        g = games[games["board"] == board]
        opt = int(g["optimum"].iloc[0])
        counts = np.bincount(g["final_score"].to_numpy(dtype=int), minlength=opt + 1)
        drawn.append((ax, ax.bar(np.arange(len(counts)), counts, width=0.72, color=BLUE, zorder=3)))
        ax.set_xlim(-0.8, opt + 0.8)
        ax.set_ylim(0, max(1, counts.max()) * 1.25)
        ax.axvline(opt, color=INK, linewidth=0.9, zorder=2)
        ax.text(opt - 0.5, ax.get_ylim()[1] * 0.98, f"best possible: {opt}", ha="right", va="top", fontsize=8, color=INK2)
        ax.set_title(f"{board.replace('x', ' × ')} grid")
        ax.set_xlabel("final score")
        ax.yaxis.grid(True)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
    axes[0][0].set_ylabel("rounds")
    fig.tight_layout()
    for ax, bars in drawn:
        _round_bars(ax, bars, horizontal=False)
    return save(fig, out)


def fig_model_comparison(table, out, label_of):
    """Cross-validated fit of each evaluation function to people's moves."""
    t = table.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(t) + 1.5))
    ax.axvline(0, color=AXIS, linewidth=0.9, zorder=1)
    series = [("nats_above_chance", BLUE, "softmax, as proposed")]
    if "with_lapse" in t:
        series.append(("with_lapse", ORANGE, "+ lapse rate"))
    # A model can fit far worse than chance (one held-out move it thought impossible is
    # enough). Keep the axis readable: such points are pinned to the left edge and labelled.
    values = np.concatenate([t[c].to_numpy(dtype=float) for c, _, _ in series])
    top = max(0.05, float(np.nanmax(values)))
    floor = -0.6 * top if np.nanmin(values) < -0.6 * top else None
    if t["ci_lo"].notna().any():
        lo = t["ci_lo"].to_numpy(dtype=float) if floor is None else np.maximum(t["ci_lo"].to_numpy(dtype=float), floor)
        hi = t["ci_hi"].to_numpy(dtype=float) if floor is None else np.maximum(t["ci_hi"].to_numpy(dtype=float), floor)
        ax.hlines(y, lo, hi, color=BLUE, linewidth=2, zorder=3, capstyle="round")
    for col, color, name in series[::-1]:  # the proposal's model is drawn last, on top
        primary = col == "nats_above_chance"
        x = t[col].to_numpy(dtype=float)
        shown = x if floor is None else np.maximum(x, floor)
        _dot(ax, shown, y, color, label=name, size=46 if primary else 30).set_zorder(5 if primary else 4)
        if floor is not None and primary:
            for xi, yi in zip(x, y):
                if xi < floor:
                    ax.annotate(f"◀ {xi:+.2f}", (floor, yi), xytext=(7, 6), textcoords="offset points",
                                fontsize=7.5, color=INK2)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    ax.set_yticks(y, [label_of(m) for m in t["model"]])
    ax.set_xlabel("log-likelihood per move above chance (nats), held-out participants")
    ax.xaxis.grid(True)
    ax.set_ylim(-0.6, len(t) - 0.4)
    if floor is not None:
        ax.set_xlim(left=floor - 0.04 * top)
    ax.set_title("How well each evaluation function predicts people's moves")
    fig.tight_layout()
    return save(fig, out)


def fig_participants(best, models, out, label_of, frequency=None):
    """Number of participants best described by each evaluation function."""
    counts = best["best_model"].value_counts().reindex(models).fillna(0).astype(int)
    counts = counts[counts > 0]  # the candidate list is long; show the ones that describe someone
    order = counts.sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(5.6, 0.36 * len(order) + 1.3))
    bars = ax.barh(np.arange(len(order)), counts[order].to_numpy(), height=0.55, color=BLUE, zorder=3)
    ax.set_yticks(np.arange(len(order)), [label_of(m) for m in order])
    ax.set_xlabel("participants best described (lowest BIC)")
    ax.xaxis.grid(True)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True))
    ax.set_xlim(0, max(1, counts.max()) * 1.12)
    top = order[-1]
    ax.text(counts[top] + counts.max() * 0.015, len(order) - 1, str(counts[top]), va="center", fontsize=8, color=INK2)
    ax.set_title("Which evaluation function fits each person best")
    fig.tight_layout()
    _round_bars(ax, bars, horizontal=True)
    return save(fig, out)


def fig_phase(by_phase, out, label_of):
    """Fit above chance split by the kind of situation the player was in."""
    vals = by_phase.to_numpy(dtype=float)
    # colour saturates at the 90th percentile so one extreme cell cannot wash out the rest;
    # every cell still prints its exact value
    lim = max(0.05, float(np.nanpercentile(np.abs(vals), 90)))
    fig, ax = plt.subplots(figsize=(1.25 * by_phase.shape[1] + 2.4, 0.36 * len(by_phase) + 1.3))
    im = _heatmap(ax, vals, [label_of(m) for m in by_phase.index], list(by_phase.columns), DIV, -lim, lim)
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label("nats per move vs. chance", fontsize=8)
    ax.set_title("Where each evaluation function helps (blue) or misleads (red)", pad=24)
    fig.tight_layout()
    return save(fig, out)


def fig_termination(curve, hazard, out):
    """When people stop: by closeness to the optimum, and which state features matter."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    bins = list(curve["bin"].cat.categories) if hasattr(curve["bin"], "cat") else list(dict.fromkeys(curve["bin"]))
    x = np.arange(len(bins))
    drawn, handles = [], []
    for stuck, color, name, dx in [(0, BLUE, "a safe square is still open", -0.17), (1, ORANGE, "no safe square left", 0.17)]:
        part = curve[curve["stuck"] == stuck].set_index("bin").reindex(bins)
        heights = part["p_stop"].fillna(0).to_numpy(dtype=float)
        drawn.append(ax.bar(x + dx, heights, width=0.3, color=color, zorder=3))
        handles.append(Patch(facecolor=color, edgecolor="none", label=name))
    ax.set_xticks(x, bins)
    ax.set_xlabel("current score as a share of the best possible")
    ax.set_ylabel("share of states where the player stopped")
    ax.yaxis.grid(True)
    ax.set_ylim(0, max(0.05, float(curve["p_stop"].max()) * 1.2 if curve["p_stop"].notna().any() else 1))
    ax.legend(handles=handles, loc="upper left")
    ax.set_title("Stopping rate by closeness to the best possible")

    ax = axes[1]
    if hazard is not None and len(hazard):
        h = hazard.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(h))
        ax.axvline(1, color=AXIS, linewidth=0.9, zorder=1)
        lo = np.clip(h["or_lo"].to_numpy(dtype=float), 1e-3, 1e3)
        hi = np.clip(h["or_hi"].to_numpy(dtype=float), 1e-3, 1e3)
        ax.hlines(y, lo, hi, color=BLUE, linewidth=2, zorder=3, capstyle="round")
        _dot(ax, np.clip(h["odds_ratio"], 1e-3, 1e3), y, BLUE)
        ax.set_xscale("log")
        ax.set_yticks(y, h["label"])
        ax.set_xlabel("odds ratio for stopping (log scale; 1 = no effect)")
        ax.xaxis.grid(True)
        ax.set_ylim(-0.6, len(h) - 0.4)
    ax.set_title("What predicts pressing Done")
    fig.tight_layout()
    for bars in drawn:
        _round_bars(axes[0], bars, horizontal=False)
    return save(fig, out)


def fig_tournament(results, out, label_of):
    """Simulated performance of each evaluation function across temperatures."""
    piv = results.groupby(["spec", "beta"])["frac"].mean().unstack()
    meta = results.drop_duplicates("spec").set_index("spec")
    order = sorted(piv.index, key=lambda s: -np.nanmax(piv.loc[s].to_numpy()))
    piv = piv.loc[order]
    cols = [("greedy" if not np.isfinite(b) else f"β = {b:g}") for b in piv.columns]
    rows = [label_of(meta.loc[s, "model"]) + (f"  ({meta.loc[s, 'variant']})" if meta.loc[s, "variant"] else "") for s in order]
    fig, ax = plt.subplots(figsize=(7.4, 0.33 * len(rows) + 1.4))
    im = _heatmap(ax, piv.to_numpy(), rows, cols, SEQ, 0, 1)
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("mean final score ÷ best possible", fontsize=8)
    ax.set_title("How well each evaluation function plays when simulated", pad=24)
    fig.tight_layout()
    return save(fig, out)


def fig_humanlike_vs_performance(merged, out, label_of):
    """Do the evaluation functions that fit people best also play best?

    Aligned dot panels sharing one row per evaluator (sorted by how well it
    plays), so the two orderings can be compared without overlapping labels.
    """
    m = merged.sort_values("best_frac").reset_index(drop=True)
    y = np.arange(len(m))
    panels = [("nats_above_chance", "Fit to people's moves\nsoftmax, as proposed", "nats per move above chance")]
    if "with_lapse" in m:
        panels.append(("with_lapse", "Fit to people's moves\nwith a lapse rate", "nats per move above chance"))
    panels.append(("best_frac", "Simulated play\n ", "final score ÷ best possible"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels) + 1.6, 0.36 * len(m) + 2.0), sharey=True)
    for ax, (col, title, xlabel) in zip(np.atleast_1d(axes), panels):
        ax.axvline(0, color=AXIS, linewidth=0.9, zorder=1)
        ax.hlines(y, 0, m[col], color=GREY, linewidth=1.2, zorder=2)
        if col == "best_frac" and "fitted_frac" in m and m["fitted_frac"].notna().any():
            _dot(ax, m["fitted_frac"], y, ORANGE, size=30, label="at the weights fitted to people")
            _dot(ax, m[col], y, BLUE, label="at its best setting").set_zorder(5)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=1,
                      handletextpad=0.2, borderaxespad=0)
            ax.set_xlim(-0.03, 1.06)
        else:
            _dot(ax, m[col], y, BLUE)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.xaxis.grid(True)
        ax.set_ylim(-0.6, len(m) - 0.4)
    np.atleast_1d(axes)[0].set_yticks(y, [label_of(v) for v in m["model"]])
    fig.tight_layout()
    return save(fig, out)


def fig_ppc(sim_table, human, out, label_of):
    """Simulated players using the fitted weights vs. the people they were fit to."""
    boards = sorted(sim_table["board"].unique(), key=lambda b: tuple(int(v) for v in b.split("x")))
    models = list(dict.fromkeys(sim_table["model"]))
    fig, axes = plt.subplots(1, len(boards), figsize=(2.6 * len(boards) + 1.6, 0.33 * len(models) + 1.5),
                             sharey=True, squeeze=False)
    y = np.arange(len(models))[::-1]
    for ax, board in zip(axes[0], boards):
        part = sim_table[sim_table["board"] == board].set_index("model").reindex(models)
        ref = human.get(board, np.nan)
        ax.axvline(ref, color=INK, linewidth=0.9, zorder=2)
        ax.text(ref - 0.025, len(models) - 0.35, "people", ha="right", va="bottom", fontsize=7.5, color=INK2)
        _dot(ax, part["frac"], y, BLUE)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(-0.6, len(models) + 0.1)
        ax.xaxis.grid(True)
        ax.set_title(f"{board.replace('x', ' × ')} grid", pad=10)
        ax.set_xlabel("mean final score ÷ best possible")
    axes[0][0].set_yticks(y, [label_of(m) for m in models])
    fig.tight_layout()
    return save(fig, out)


def fig_trajectory(traj, out):
    """Average score over the course of a round, per board size."""
    boards = sorted(traj["board"].unique(), key=lambda b: tuple(int(v) for v in b.split("x")))
    fig, ax = plt.subplots(figsize=(5.8, 3.1))
    for board, color in zip(boards, [BLUE, ORANGE, AQUA, "#eda100"]):
        part = traj[traj["board"] == board]
        ax.plot(part["move_frac"], part["mean_frac"], color=color, linewidth=2, solid_capstyle="round",
                label=f"{board.replace('x', ' × ')} grid", zorder=3)
    ax.set_xlabel("moves made ÷ number of squares")
    ax.set_ylabel("mean score ÷ best possible")
    ax.set_ylim(0, 1.05)
    ax.grid(True)
    ax.legend(loc="lower right")
    ax.set_title("How scores build up during a round")
    fig.tight_layout()
    return save(fig, out)


def fig_recovery(confusion, out, label_of):
    """Model recovery: simulate from one evaluator, see which one the fit picks."""
    fig, ax = plt.subplots(figsize=(0.62 * confusion.shape[1] + 2.6, 0.4 * confusion.shape[0] + 1.9))
    im = _heatmap(ax, confusion.to_numpy(dtype=float), [label_of(m) for m in confusion.index],
                  [label_of(m) for m in confusion.columns], SEQ, 0, 1)
    ax.xaxis.tick_top()
    plt.setp(ax.get_xticklabels(), rotation=35, ha="left", rotation_mode="anchor")
    ax.set_ylabel("evaluator that generated the data")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label("share of simulated players", fontsize=8)
    ax.set_title("Best-fitting evaluator", pad=8, loc="center", fontweight="normal", fontsize=9, color=INK2)
    fig.tight_layout()
    return save(fig, out)


BOARD_ROW_LABELS = {"none": "(nothing about the board)"}
POSITION_COL_LABELS = {"none": "nothing", "near": "near the\nlast click", "rowsweep": "next along\nthe row",
                       "colsweep": "next down\nthe column", "habit": "all five\nhabits"}


def fig_candidate_grid(panels, out, label_of, title="How well each candidate predicts the clicks",
                       note="times as probable as random clicking", per_row=3,
                       outline="the winner once every extra weight is charged for (lowest BIC)"):
    """Every candidate at once: board part (rows) x click-position part (columns).

    panels: [(panel title, DataFrame of values indexed by board part with one column
    per position part, (board part, position part) of the winner or None), ...].
    Values are 'times as probable as random clicking' (1 = no better than guessing).
    The winner is outlined; per person it is chosen by BIC, so it need not be the largest value.
    """
    n = len(panels)
    cols = min(per_row, n)
    rows = int(np.ceil(n / cols))
    first = panels[0][1]
    n_r, n_c = first.shape
    top = max(2.0, max(float(np.nanmax(g.to_numpy(dtype=float))) for _, g, _ in panels))
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 + 2.75 * cols, 0.55 + rows * (0.31 * n_r + 1.05)),
                             squeeze=False, sharey=True)
    row_labels = [BOARD_ROW_LABELS.get(b) or label_of(b) for b in first.index]
    col_labels = [POSITION_COL_LABELS.get(c, c) for c in first.columns]
    im = None
    for ax, (name, grid, win) in zip(axes.ravel(), panels):
        im = _heatmap(ax, grid.to_numpy(dtype=float), row_labels, col_labels, SEQ, 1.0, top, fmt="{:.1f}×", fontsize=7)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", labelsize=7, pad=1)
        ax.set_title(name, fontsize=9, pad=30, loc="left")
        if win is not None and win[0] in grid.index and win[1] in grid.columns:
            i, j = list(grid.index).index(win[0]), list(grid.columns).index(win[1])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.8,
                                       zorder=6, clip_on=False))
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.text(0.01, 0.005, f"Cells: {note}. Rows: what the function looks at on the board. Columns: what it looks at "
             f"about where the click is. Outlined: {outline}.",
             fontsize=7.5, color=INK2, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(note, fontsize=8)
    return save(fig, out)


def fig_person(rounds, title, out):
    """One participant: squares on after every move, per round.

    rounds: list of (label, step table from zgame.individual.step_table, optimum).
    Moves that left a forbidden pattern on the board are marked, so probing and
    repair show up as red dots sitting above the line of scoring boards.
    """
    bad = "#d03b3b"  # status colour: a forbidden pattern is a state, not a series
    fig, axes = plt.subplots(1, len(rounds), figsize=(4.3 * len(rounds), 2.9), squeeze=False)
    for ax, (label, st, opt) in zip(axes[0], rounds):
        x = np.arange(1, len(st) + 1)
        ax.axhline(opt, color=INK, linewidth=0.9, zorder=1)
        ax.text(0, opt, f" best possible: {opt}", ha="left", va="bottom", fontsize=7.5, color=INK2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True))
        ax.plot(np.r_[0, x], np.r_[0, st["ones_after"]], color=BLUE, linewidth=1.6, solid_capstyle="round",
                zorder=3, label="squares on")
        viol = st["viol_after"].to_numpy() > 0
        if viol.any():
            ax.scatter(x[viol], st["ones_after"][viol], s=16, color=bad, edgecolor=SURFACE, linewidth=0.6,
                       zorder=4, label="forbidden pattern on the board (score 0)")
        ax.set_ylim(0, max(opt, int(st["ones_after"].max())) * 1.18)
        ax.set_xlim(0, max(len(st), 1) * 1.02)
        ax.set_xlabel("move")
        ax.set_title(label)
        ax.yaxis.grid(True)
    axes[0][0].set_ylabel("squares on")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    for a in axes[0]:
        h, l = a.get_legend_handles_labels()
        if len(h) > len(handles):
            handles, labels = h, l
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save(fig, out)
