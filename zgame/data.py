"""Load raw study records and clean them into tidy tables.

Two raw formats are understood, and may be mixed in one folder:

  *.jsonl  one {"received_at": ..., "record": {...}} per line (local test
           server, dummy-data generator); bare records are accepted too
  *.csv    the Google Sheet written by backend/apps_script/Code.gs, downloaded
           with File > Download > Comma-separated values

Cleaning rules (each exclusion is counted in Dataset.notes):
  - duplicate records (same record_id) are dropped; browsers re-send on doubt
  - for each (session, round) the finished "game" record wins; otherwise the
    longest "partial" snapshot of an abandoned round is used
  - every round is replayed from its move list; the replayed board, not the
    browser's own summary, is what the analysis uses
  - the ratings asked before and after a round (how long a perfect score would
    take, how fun the grid is) are attached to that round as pre_* / post_* columns
  - debug sessions are dropped
  - repeat visits are dropped unless asked for. A visit counts as a repeat when
    the device had already made `repeat_min_prior_moves` or more moves in the
    study; fewer than that is a reload right after starting, and is kept
  - rounds with fewer than `min_moves` moves are dropped, and so are sessions
    with fewer than `min_session_moves` moves in total (they say nothing about
    strategy; this also removes the fragment left behind by a reload)
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .board import apply_moves, board_to_rows, board_to_str, count_ones, count_violations
from .optimum import optimum

PAYLOAD_PREFIX = "J:"
GAME_COLUMNS = ["session_id", "game_index", "position", "m", "n", "board", "max_moves", "feedback", "complete", "end_reason",
                "n_moves", "duration_s", "first_move_s", "hidden_s", "started_at_s",
                "final_ones", "final_viol", "final_score", "best_score", "optimum",
                "score_frac", "replay_ok", "pre_time_s", "pre_fun", "pre_rating_rt_s", "post_time_s", "post_fun",
                "post_rating_rt_s", "events", "moves"]


def _number(value, scale: float = 1.0) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)
    return float(value) / scale if ok else np.nan


def hidden_seconds(events, end_ms: float) -> float:
    """Time the page was out of view during a round (another tab, a locked phone)."""
    total, since = 0.0, None
    for ev in events or []:
        if not (isinstance(ev, (list, tuple)) and len(ev) >= 2 and isinstance(ev[1], (int, float))):
            continue
        if ev[0] == "hidden" and since is None:
            since = ev[1]
        elif ev[0] == "visible" and since is not None:
            total += max(0.0, ev[1] - since)
            since = None
    if since is not None and np.isfinite(end_ms):  # still hidden when the round ended or was abandoned
        total += max(0.0, end_ms - since)
    return total / 1000.0


def screen_seconds(timeline, label: str) -> float:
    """Seconds between the first timeline entry called `label` and the entry after it."""
    marks = [e for e in timeline or [] if isinstance(e, (list, tuple)) and len(e) >= 2 and isinstance(e[1], (int, float))]
    for i, (name, t) in enumerate(marks[:-1]):
        if name == label:
            return max(0.0, marks[i + 1][1] - t) / 1000.0
    return np.nan


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def _to_epoch(value) -> float:
    """Server receive time -> seconds since the epoch (nan if unknown)."""
    if value is None or value == "":
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value) / 1000.0 if value > 1e11 else float(value)
    text = str(value).strip()
    try:
        number = float(text)
        return number / 1000.0 if number > 1e11 else number
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float("nan")


def read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    records, problems = [], []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"{Path(path).name}:{lineno}: not valid JSON")
                continue
            if isinstance(obj, dict) and isinstance(obj.get("record"), dict):
                rec = dict(obj["record"])
                rec["_received"] = _to_epoch(obj.get("received_at"))
            elif isinstance(obj, dict):
                rec = dict(obj)
                rec["_received"] = _to_epoch(rec.get("client_ts"))
            else:
                problems.append(f"{Path(path).name}:{lineno}: not a JSON object")
                continue
            records.append(rec)
    return records, problems


def read_sheet_csv(path: Path) -> tuple[list[dict], list[str]]:
    """Read the Google Sheet export produced by the Apps Script backend."""
    records, problems = [], []
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        for lineno, row in enumerate(csv.reader(fh), 1):
            if not row or not any(cell.strip() for cell in row):
                continue
            if lineno == 1 and "session_id" in row:
                continue  # header
            chunks = [cell[len(PAYLOAD_PREFIX):] for cell in row[5:] if cell.startswith(PAYLOAD_PREFIX)]
            if len(row) < 6 or not chunks:
                problems.append(f"{Path(path).name}:{lineno}: row has no payload")
                continue
            try:
                rec = json.loads("".join(chunks))
            except json.JSONDecodeError:
                problems.append(f"{Path(path).name}:{lineno}: payload is not valid JSON")
                continue
            if not isinstance(rec, dict):
                problems.append(f"{Path(path).name}:{lineno}: payload is not a JSON object")
                continue
            rec["_received"] = _to_epoch(row[0])
            records.append(rec)
    return records, problems


def read_raw(path) -> tuple[list[dict], list[str]]:
    """Read every .jsonl / .csv file in a folder (or a single file)."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix in (".jsonl", ".csv"))
    if not files:
        raise FileNotFoundError(f"no .jsonl or .csv data files found in {path}")
    records, problems = [], []
    for file in files:
        recs, probs = (read_sheet_csv if file.suffix == ".csv" else read_jsonl)(file)
        for rec in recs:
            rec["_source"] = file.name
        records += recs
        problems += probs
    return records, problems


# --------------------------------------------------------------------------
# cleaning
# --------------------------------------------------------------------------
@dataclass
class Dataset:
    sessions: pd.DataFrame  # one row per session seen, included or not
    games: pd.DataFrame  # one row per included round; "moves" holds [(r, c, t_ms), ...]
    notes: list[str] = field(default_factory=list)
    synthetic: bool = False  # True if any included session is machine-generated dummy data

    @property
    def n_participants(self) -> int:
        return int(self.games["pid"].nunique()) if len(self.games) else 0


def _valid_moves(moves, m, n) -> bool:
    if not isinstance(moves, list):
        return False
    for mv in moves:
        if not (isinstance(mv, (list, tuple)) and len(mv) >= 2):
            return False
        r, c = mv[0], mv[1]
        if not (isinstance(r, int) and isinstance(c, int) and 0 <= r < m and 0 <= c < n):
            return False
    return True


def _replay(m, n, moves):
    """Replay a round; returns per-game summary facts."""
    board = np.zeros((m, n), dtype=np.uint8)
    best = 0
    for mv in moves:
        board[mv[0], mv[1]] ^= 1
        rows = board_to_rows(board)
        if count_violations(rows) == 0:
            best = max(best, int(count_ones(rows)))
    rows = board_to_rows(board)
    ones, viol = int(count_ones(rows)), int(count_violations(rows))
    return board, ones, viol, (ones if viol == 0 else 0), best


def build_dataset(records, *, include_repeats: bool = False, include_debug: bool = False,
                  min_moves: int = 1, min_session_moves: int = 5, repeat_min_prior_moves: int = 5,
                  read_problems=()) -> Dataset:
    notes = [f"{len(records)} raw records read"]
    notes += [f"unreadable: {p}" for p in read_problems]

    # 1. de-duplicate by record_id (keep the first one the server received)
    records = sorted(records, key=lambda r: (np.nan_to_num(r.get("_received", np.nan), nan=np.inf), r.get("client_ts", 0)))
    seen, unique = set(), []
    for rec in records:
        rid = rec.get("record_id")
        if rid is not None and rid in seen:
            continue
        seen.add(rid)
        unique.append(rec)
    if len(unique) != len(records):
        notes.append(f"{len(records) - len(unique)} duplicate records dropped")

    by_session: dict[str, list[dict]] = {}
    for rec in unique:
        sid = rec.get("session_id")
        if isinstance(sid, str) and rec.get("kind") in ("start", "quiz", "game", "partial", "survey"):
            by_session.setdefault(sid, []).append(rec)

    session_rows, game_rows = [], []
    counts = {"debug": 0, "repeat": 0, "no_games": 0, "too_few_moves": 0, "bad_moves": 0, "too_short": 0,
              "replay_mismatch": 0, "no_start": 0, "partial_used": 0}
    for sid, recs in by_session.items():
        start = next((r for r in recs if r["kind"] == "start"), None)
        quiz = next((r for r in recs if r["kind"] == "quiz"), None)
        survey = next((r for r in recs if r["kind"] == "survey" and r.get("part") != "round_rating"), None)
        ratings = {}  # (round, "before" | "after") -> first rating record received
        for r in recs:
            if r["kind"] == "survey" and r.get("part") == "round_rating" and r.get("phase") in ("before", "after"):
                ratings.setdefault((r.get("game_index"), r["phase"]), r)

        def rating(index, phase, key, lo, hi):
            value = ratings.get((index, phase), {}).get(key)
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi
            return float(value) if ok else np.nan
        game_recs = [r for r in recs if r["kind"] in ("game", "partial")]
        debug = any(r.get("debug") for r in recs)
        synthetic = any(r.get("synthetic") for r in recs)
        prior = (start or {}).get("prior_moves")
        if isinstance(prior, (int, float)) and not isinstance(prior, bool):
            repeat = prior >= repeat_min_prior_moves
        else:  # records without the count: fall back to the plain flag
            repeat = bool(start.get("repeat")) if start else False
        device = (start or {}).get("device") or {}
        feedback = (start or {}).get("feedback") or next((r.get("feedback") for r in game_recs if r.get("feedback")), None)
        quiz_items = (quiz or {}).get("items") or []

        # 2. one record per round: a finished game beats partial snapshots
        chosen: dict[int, dict] = {}
        for rec in game_recs:
            gi = rec.get("game_index")
            if not isinstance(gi, int):
                continue
            cur = chosen.get(gi)
            rank = (rec["kind"] == "game", len(rec.get("moves") or []), -np.nan_to_num(rec.get("_received", 0.0)))
            if cur is None or rank > cur["_rank"]:
                rec = dict(rec)
                rec["_rank"] = rank
                chosen[gi] = rec

        usable = []
        for gi in sorted(chosen):
            rec = chosen[gi]
            m, n, moves = rec.get("m"), rec.get("n"), rec.get("moves") or []
            if not (isinstance(m, int) and isinstance(n, int) and 3 <= m <= 12 and 3 <= n <= 12 and _valid_moves(moves, m, n)):
                counts["bad_moves"] += 1
                continue
            if len(moves) < min_moves:
                counts["too_short"] += 1
                continue
            board, ones, viol, final_score, best = _replay(m, n, moves)
            complete = rec["kind"] == "game"
            replay_ok = True
            if complete and rec.get("final_board") is not None:
                replay_ok = rec["final_board"] == board_to_str(board) and rec.get("final_score") == final_score
                if not replay_ok:
                    counts["replay_mismatch"] += 1
            if not complete:
                counts["partial_used"] += 1
            times = [mv[2] if len(mv) > 2 and isinstance(mv[2], (int, float)) else np.nan for mv in moves]
            opt = optimum(m, n)
            end_ms = _number(rec.get("t_end_ms") or (times[-1] if times else np.nan))
            usable.append({
                "session_id": sid, "game_index": gi, "position": gi + 1,  # 1 = the first round this person played
                "m": m, "n": n, "board": f"{m}x{n}",
                "max_moves": rec.get("max_moves") or np.nan,  # nan = the round had no move limit
                "feedback": rec.get("feedback") or feedback,
                "complete": complete,
                "end_reason": rec.get("end_reason") if complete else "abandoned",
                "n_moves": len(moves),
                "duration_s": end_ms / 1000.0,
                "first_move_s": _number(times[0] if times else np.nan, 1000.0),  # thinking time before the first click
                "hidden_s": hidden_seconds(rec.get("events"), end_ms),
                "started_at_s": _number(rec.get("t0_ms"), 1000.0),  # since the page loaded; nan in records before app 1.1.0
                "final_ones": ones, "final_viol": viol, "final_score": final_score, "best_score": best,
                "optimum": opt, "score_frac": final_score / opt,
                "replay_ok": replay_ok,
                "pre_time_s": rating(gi, "before", "time_s", 1, 7200), "pre_fun": rating(gi, "before", "fun", 1, 7),
                "pre_rating_rt_s": rating(gi, "before", "rt_ms", 0, 3.6e6) / 1000.0,
                "post_time_s": rating(gi, "after", "time_s", 1, 7200), "post_fun": rating(gi, "after", "fun", 1, 7),
                "post_rating_rt_s": rating(gi, "after", "rt_ms", 0, 3.6e6) / 1000.0,
                "events": rec.get("events") or [],
                "moves": [(int(mv[0]), int(mv[1]), float(t)) for mv, t in zip(moves, times)],
            })

        reason = None
        if debug and not include_debug:
            reason = "debug"
        elif repeat and not include_repeats:
            reason = "repeat"
        elif not usable:
            reason = "no_games"
        elif sum(g["n_moves"] for g in usable) < min_session_moves:
            reason = "too_few_moves"
        if reason:
            counts[reason] += 1
        elif start is None:
            counts["no_start"] += 1

        received = [r.get("_received", np.nan) for r in recs]
        # screen-by-screen times: the longest timeline any record of this session carries
        timeline = max((r.get("timeline") for r in recs if isinstance(r.get("timeline"), list)), key=len, default=[])
        clock = [_number(r.get("t_ms")) for r in recs]
        played = [f"{g['m']}x{g['n']}" for g in sorted(usable, key=lambda g: g["game_index"])]
        planned = [f"{b[0]}x{b[1]}" for b in (start or {}).get("boards") or [] if isinstance(b, (list, tuple)) and len(b) == 2]
        session_rows.append({
            "session_id": sid, "included": reason is None, "exclude_reason": reason,
            "first_received": float(np.nanmin(received)) if not np.all(np.isnan(received)) else np.nan,
            "feedback": feedback, "has_start": start is not None,
            "device_touch": device.get("touch"), "device_w": device.get("w"), "device_h": device.get("h"),
            "src": (start or {}).get("src"),
            "name": (start or {}).get("name") or None,  # optional, typed by the participant
            "email": (start or {}).get("email") or None,
            "repeat": repeat, "prior_moves": prior if isinstance(prior, (int, float)) else None,
            "debug": debug, "synthetic": synthetic,
            "n_games": len(usable), "n_complete": sum(g["complete"] for g in usable),
            "n_moves": sum(g["n_moves"] for g in usable),
            "quiz_n": len(quiz_items), "quiz_correct": sum(bool(i.get("correct")) for i in quiz_items),
            "app": next((r.get("app") for r in recs if r.get("app")), None),
            "board_order": " ".join(planned or played),  # the order this person was given the boards in
            "order_randomized": (start or {}).get("randomized"),
            "intro_s": _number((start or {}).get("intro_ms"), 1000.0),
            "instructions_s": screen_seconds(timeline, "instructions"),
            "quiz_s": float(np.nansum([_number(i.get("rt_ms"), 1000.0) for i in quiz_items])) if quiz_items else np.nan,
            "survey_s": _number((survey or {}).get("rt_ms"), 1000.0),
            "rounds_s": float(sum(g["duration_s"] for g in usable if np.isfinite(g["duration_s"]))),
            "total_s": float(np.nanmax(clock)) / 1000.0 if np.isfinite(clock).any() else np.nan,  # page load to last record
            "has_survey": survey is not None,
            "math_background": (survey or {}).get("math_background"),
            "seen_before": (survey or {}).get("seen_before"),
            "strategy_text": (survey or {}).get("strategy_text") or "",
            "agent_type": (start or {}).get("agent_type"),  # dummy data only: the generating model
        })
        if reason is None:
            game_rows += usable

    sessions = pd.DataFrame(session_rows)
    if len(sessions):
        sessions = sessions.sort_values(["first_received", "session_id"], na_position="last").reset_index(drop=True)
        order = {sid: i for i, sid in enumerate(sessions.loc[sessions["included"], "session_id"])}
        sessions["pid"] = sessions["session_id"].map(order).astype("Int64")
    games = pd.DataFrame(game_rows, columns=GAME_COLUMNS)
    if len(games):
        games["pid"] = games["session_id"].map(order).astype(int)
        games = games.sort_values(["pid", "game_index"]).reset_index(drop=True)

    n_inc = int(sessions["included"].sum()) if len(sessions) else 0
    notes.append(f"{len(sessions)} sessions seen, {n_inc} included, {len(games)} rounds analysed")
    labels = {
        "debug": "sessions dropped: opened with ?debug=1",
        "repeat": "sessions dropped: repeat visit on the same device",
        "no_games": "sessions dropped: no usable round",
        "too_few_moves": f"sessions dropped: fewer than {min_session_moves} moves in total",
        "no_start": "included sessions whose start record never arrived",
        "bad_moves": "rounds dropped: malformed move list",
        "too_short": f"rounds dropped: fewer than {min_moves} move(s)",
        "partial_used": "abandoned rounds recovered from a partial snapshot",
        "replay_mismatch": "rounds whose replayed board disagrees with the browser's summary (replay used)",
    }
    notes += [f"{counts[k]} {labels[k]}" for k in labels if counts[k]]
    synthetic = bool(len(sessions) and sessions.loc[sessions["included"], "synthetic"].any())
    return Dataset(sessions=sessions, games=games, notes=notes, synthetic=synthetic)


def rating_summary(games: pd.DataFrame) -> pd.DataFrame:
    """Per board size: what people expected before the round and said after it.

    Empty if no round in the data carries a rating. "fun_change" uses only
    people who answered both times.
    """
    rows = []
    for board, g in games.groupby("board", sort=True):
        if g[["pre_time_s", "pre_fun", "post_time_s", "post_fun"]].notna().sum().sum() == 0:
            continue
        both = g.dropna(subset=["pre_fun", "post_fun"])
        change = both["post_fun"] - both["pre_fun"]
        played = g[g["end_reason"] != "abandoned"]
        rows.append({
            "board": board, "answered_before": int(g["pre_fun"].notna().sum()), "answered_after": int(g["post_fun"].notna().sum()),
            "median_time_before_s": g["pre_time_s"].median(), "median_time_after_s": g["post_time_s"].median(),
            "mean_fun_before": g["pre_fun"].mean(), "mean_fun_after": g["post_fun"].mean(),
            "fun_change": change.mean() if len(change) else np.nan,
            "fun_change_se": change.std(ddof=1) / np.sqrt(len(change)) if len(change) > 1 else np.nan,
            "median_seconds_played": played["duration_s"].median(),
            "pct_optimal": 100 * (played["final_score"] == played["optimum"]).mean() if len(played) else np.nan,
        })
    return pd.DataFrame(rows)


def load_dataset(path, **kwargs) -> Dataset:
    records, problems = read_raw(path)
    return build_dataset(records, read_problems=problems, **kwargs)
