import csv
import json

import numpy as np
import pytest

from zgame.data import PAYLOAD_PREFIX, build_dataset, load_dataset, read_jsonl, read_sheet_csv
from zgame.decisions import PHASES, STOP, build_decisions


def rec(kind, sid, rid, **extra):
    base = {"v": 1, "study": "t", "session_id": sid, "record_id": rid, "kind": kind, "client_ts": 1000}
    base.update(extra)
    return base


def game(sid, rid, index, m, n, moves, reason="submit", kind="game", **extra):
    board = np.zeros((m, n), dtype=int)
    for r, c, _ in moves:
        if r < m and c < n:  # the malformed-record fixture deliberately points off the board
            board[r, c] ^= 1
    text = "/".join("".join(map(str, row)) for row in board)
    return rec(kind, sid, rid, game_index=index, m=m, n=n, max_moves=3 * m * n, feedback="highlight",
               moves=[list(mv) for mv in moves], events=[], n_moves=len(moves), end_reason=reason,
               t_end_ms=(moves[-1][2] + 500) if moves else 0, final_board=text, final_score=int(board.sum()), **extra)


def diag_moves(n_cells=5):
    # five safe adds on a 4x4 board
    cells = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (3, 3), (0, 2)][:n_cells]
    return [(r, c, 400 * (i + 1)) for i, (r, c) in enumerate(cells)]


@pytest.fixture
def records():
    out = []
    # A: a normal session with a duplicate upload and a partial that the finished game supersedes
    out.append(rec("start", "s_aaaa", "r_a0", feedback="highlight", repeat=False, device={"touch": True, "w": 390, "h": 800}))
    out.append(rec("quiz", "s_aaaa", "r_a1", items=[{"id": "q1", "correct": True}, {"id": "q2", "correct": False}]))
    out.append(game("s_aaaa", "r_a2p", 0, 4, 4, diag_moves(3), kind="partial", reason="abandoned"))
    g = game("s_aaaa", "r_a2", 0, 4, 4, diag_moves(5))
    out += [g, dict(g)]  # the browser sent it twice
    out.append(game("s_aaaa", "r_a3", 1, 5, 5, [(0, 0, 300), (0, 0, 700)], reason="out_of_moves"))
    out.append(rec("survey", "s_aaaa", "r_a4", strategy_text="guessing", math_background="some", seen_before="no"))
    # B: abandoned in round 0, only partial snapshots exist (the longest wins)
    out.append(rec("start", "s_bbbb", "r_b0", feedback="score_only", repeat=False))
    out.append(game("s_bbbb", "r_b1", 0, 4, 4, diag_moves(2), kind="partial", reason="abandoned"))
    out.append(game("s_bbbb", "r_b2", 0, 4, 4, diag_moves(6), kind="partial", reason="abandoned"))
    # C: debug session, D: repeat visit, E: consent only, F: malformed moves, G: no start record
    out.append(rec("start", "s_cccc", "r_c0", debug=True))
    out.append(game("s_cccc", "r_c1", 0, 4, 4, diag_moves(5), debug=True))
    out.append(rec("start", "s_dddd", "r_d0", repeat=True))
    out.append(game("s_dddd", "r_d1", 0, 4, 4, diag_moves(5)))
    out.append(rec("start", "s_eeee", "r_e0"))
    out.append(rec("start", "s_ffff", "r_f0"))
    out.append(game("s_ffff", "r_f1", 0, 4, 4, [(9, 9, 100)]))
    out.append(game("s_gggg", "r_g1", 0, 4, 4, diag_moves(5)))
    # H: one move, then an accidental reload; I: the same person's real play-through (1 prior move)
    out.append(rec("start", "s_hhhh", "r_h0", repeat=False, prior_moves=0))
    out.append(game("s_hhhh", "r_h1", 0, 4, 4, diag_moves(1), kind="partial", reason="abandoned"))
    out.append(rec("start", "s_iiii", "r_i0", repeat=True, prior_moves=1))
    out.append(game("s_iiii", "r_i1", 0, 4, 4, diag_moves(7)))
    # J: someone who had already played a whole session on this device
    out.append(rec("start", "s_jjjj", "r_j0", repeat=True, prior_moves=64))
    out.append(game("s_jjjj", "r_j1", 0, 4, 4, diag_moves(5)))
    for i, r in enumerate(out):
        r["_received"] = 1000.0 + i
    return out


def test_cleaning_rules(records):
    ds = build_dataset(records)
    s = ds.sessions.set_index("session_id")
    assert s.loc["s_aaaa", "included"] and s.loc["s_bbbb", "included"] and s.loc["s_gggg", "included"]
    assert s.loc["s_cccc", "exclude_reason"] == "debug"
    assert s.loc["s_dddd", "exclude_reason"] == "repeat"
    assert s.loc["s_eeee", "exclude_reason"] == "no_games"
    assert s.loc["s_ffff", "exclude_reason"] == "no_games"
    assert not s.loc["s_gggg", "has_start"]
    # a reload right after starting: keep the real play-through, drop the one-move fragment
    assert s.loc["s_hhhh", "exclude_reason"] == "too_few_moves"
    assert s.loc["s_iiii", "included"] and s.loc["s_iiii", "prior_moves"] == 1 and s.loc["s_iiii", "n_moves"] == 7
    assert s.loc["s_jjjj", "exclude_reason"] == "repeat"
    assert s.loc["s_aaaa", "quiz_correct"] == 1 and s.loc["s_aaaa", "math_background"] == "some"
    assert s.loc["s_bbbb", "feedback"] == "score_only"

    g = ds.games.set_index(["session_id", "game_index"])
    assert len(g) == 5
    a0 = g.loc[("s_aaaa", 0)]
    assert a0["complete"] and a0["n_moves"] == 5 and a0["final_score"] == 5 and a0["replay_ok"]
    assert a0["optimum"] == 13 and np.isclose(a0["score_frac"], 5 / 13)
    a1 = g.loc[("s_aaaa", 1)]
    assert a1["end_reason"] == "out_of_moves" and a1["final_score"] == 0 and a1["best_score"] == 1
    b0 = g.loc[("s_bbbb", 0)]
    assert not b0["complete"] and b0["end_reason"] == "abandoned" and b0["n_moves"] == 6
    assert sorted(ds.games["pid"].unique()) == [0, 1, 2, 3]
    text = " ".join(ds.notes)
    assert "1 duplicate records dropped" in text and "opened with ?debug=1" in text and "partial snapshot" in text
    assert "1 sessions dropped: fewer than 5 moves in total" in text


def test_options_and_replay_mismatch(records):
    assert build_dataset(records, include_repeats=True).sessions.set_index("session_id").loc["s_dddd", "included"]
    assert build_dataset(records, include_debug=True).sessions.set_index("session_id").loc["s_cccc", "included"]
    assert len(build_dataset(records, min_moves=5).games) == 4
    assert build_dataset(records, min_session_moves=1).sessions.set_index("session_id").loc["s_hhhh", "included"]
    strict = build_dataset(records, repeat_min_prior_moves=1).sessions.set_index("session_id")
    assert strict.loc["s_iiii", "exclude_reason"] == "repeat"
    bad = [dict(r) for r in records]
    for r in bad:
        if r["record_id"] == "r_a2":
            r["final_board"] = "1111/1111/1111/1111"
    ds = build_dataset(bad)
    row = ds.games.set_index(["session_id", "game_index"]).loc[("s_aaaa", 0)]
    assert not row["replay_ok"] and row["final_score"] == 5  # the replayed board is what counts
    assert any("disagrees" in n for n in ds.notes)


def test_decisions_from_games(records):
    ds = build_dataset(records)
    dset = build_decisions(ds, ["score", "h_dist"])
    by_size = {(b.m, b.n): b for b in dset.blocks}
    b4 = by_size[(4, 4)]
    # A: 5 moves + stop; B: 6 moves, abandoned (no stop); G: 5 moves + stop; I: 7 moves + stop
    assert b4.is_move.sum() == 23 and (b4.chosen == STOP).sum() == 3
    first = b4.game == b4.game[0]
    assert b4.chosen[first][:5].tolist() == [0, 1, 4, 5, 10]
    assert b4.prev[first][:3].tolist() == [-1, 0, 1]
    assert b4.t[first].tolist() == [0, 1, 2, 3, 4, 5]
    assert b4.info["score"][first].tolist() == [0, 1, 2, 3, 4, 5]
    assert b4.rt_ms[first][:2].tolist() == [400, 400] and b4.rt_ms[first][-1] == 500
    assert set(np.array(PHASES)[b4.phase]) == {"free"}
    b5 = by_size[(5, 5)]
    assert b5.is_move.sum() == 2 and (b5.chosen == STOP).sum() == 0  # out of moves: no stop decision
    assert b5.since_best.tolist() == [0, 0] and b5.best_before.tolist() == [0, 1]
    assert dset.n_participants == 4 and dset.n_moves == 25 and dset.n_stops == 3


def test_jsonl_and_sheet_csv_formats_agree(tmp_path, records):
    raw = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
    jl = tmp_path / "a.jsonl"
    with jl.open("w") as fh:
        for i, r in enumerate(raw):
            line = {"received_at": f"2026-11-13T12:00:{i:02d}.000+00:00", "record": r} if i % 2 else r
            fh.write(json.dumps(line) + "\n")
        fh.write("this line is broken\n")
    from_jsonl, problems = read_jsonl(jl)
    assert len(from_jsonl) == len(raw) and len(problems) == 1

    sheet = tmp_path / "sheet.csv"
    with sheet.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["received_ms", "session_id", "kind", "record_id", "n_chunks", "payload_1", "payload_2", "payload_3"])
        for i, r in enumerate(raw):
            text = json.dumps(r)
            cut = len(text) // 2  # force a split across two cells
            w.writerow([1_800_000_000_000 + i, r["session_id"], r["kind"], r["record_id"], 2,
                        PAYLOAD_PREFIX + text[:cut], PAYLOAD_PREFIX + text[cut:], ""])
        w.writerow([1, "s_x", "game", "r_x", 1, "J:{not json", "", ""])
    from_csv, problems = read_sheet_csv(sheet)
    assert len(from_csv) == len(raw) and len(problems) == 1
    strip = lambda rs: [{k: v for k, v in r.items() if not k.startswith("_")} for r in rs]  # noqa: E731
    assert strip(from_csv) == raw == strip(from_jsonl)
    assert from_csv[0]["_received"] == 1_800_000_000.0

    a = load_dataset(jl).games.drop(columns=["pid"]).sort_values(["session_id", "game_index"]).reset_index(drop=True)
    b = load_dataset(sheet).games.drop(columns=["pid"]).sort_values(["session_id", "game_index"]).reset_index(drop=True)
    assert a.drop(columns=["moves", "events"]).equals(b.drop(columns=["moves", "events"]))


def test_round_ratings_are_attached_to_their_round_and_kept_apart_from_the_closing_answers():
    from zgame.data import rating_summary

    def rating(rid, index, phase, time_s, fun, **extra):
        return rec("survey", "s_rate", rid, part="round_rating", phase=phase, game_index=index, m=5, n=5,
                   time_s=time_s, fun=fun, rt_ms=4000, **extra)

    five = [(r, c, 300 * (5 * r + c + 1)) for r in range(2) for c in range(4)]  # 8 safe squares on a 5x5 grid
    records = [
        rec("start", "s_rate", "r0", prior_moves=0),
        game("s_rate", "r1", 0, 4, 4, diag_moves(5)),
        rating("r2", 1, "before", 120, 6),
        game("s_rate", "r3", 1, 5, 5, five),
        rating("r4", 1, "after", 600, 3),
        rating("r5", 1, "after", 10, 7),                      # a second answer for the same round is ignored
        rating("r6", 2, "before", 99999, 9),                  # out-of-range values are treated as missing
        rec("survey", "s_rate", "r7", part="closing", math_background="major", seen_before="no", strategy_text="x"),
    ]
    for i, r in enumerate(records):
        r["_received"] = 1000.0 + i
    ds = build_dataset(records)
    g = ds.games.set_index("game_index")
    assert np.isnan(g.loc[0, "pre_fun"]) and np.isnan(g.loc[0, "post_time_s"])
    assert (g.loc[1, "pre_time_s"], g.loc[1, "pre_fun"], g.loc[1, "post_time_s"], g.loc[1, "post_fun"]) == (120, 6, 600, 3)
    s = ds.sessions.iloc[0]
    assert s["has_survey"] and s["math_background"] == "major" and s["strategy_text"] == "x"
    summary = rating_summary(ds.games)
    assert summary["board"].tolist() == ["5x5"]
    row = summary.iloc[0]
    assert row["answered_before"] == 1 and row["median_time_before_s"] == 120 and row["fun_change"] == -3
    assert rating_summary(build_dataset(records[:2]).games).empty  # no ratings in the data: nothing to report


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path)


def test_times_and_board_order_are_read_from_the_records():
    from zgame.data import hidden_seconds, screen_seconds

    # time out of view: closed pairs add up; a round that ends while hidden counts up to its end
    assert hidden_seconds([["hidden", 1000], ["visible", 4000], ["done_open", 5000], ["hidden", 6000], ["visible", 6500]], 9000) == 3.5
    assert hidden_seconds([["hidden", 2000]], 9000) == 7.0 and hidden_seconds([], 9000) == 0 and hidden_seconds(None, np.nan) == 0
    assert hidden_seconds([["visible", 500], ["hidden", 1000], ["hidden", 1500], ["visible", 2000], "junk"], 9000) == 1.0
    line = [["intro", 0], ["instructions", 12000], ["quiz_1", 30500], ["quiz_1_answer", 33000]]
    assert screen_seconds(line, "instructions") == 18.5 and screen_seconds(line, "intro") == 12.0
    assert np.isnan(screen_seconds(line, "quiz_1_answer")) and np.isnan(screen_seconds(line, "survey")) and np.isnan(screen_seconds(None, "intro"))

    # a session that was given 6x6 first, then 4x4 (the rating belongs to the 6x6 round, position 1)
    six = [(r, r, 3000 + 700 * r) for r in range(6)]
    out = [
        rec("start", "s_time", "r_t0", feedback="highlight", boards=[[6, 6], [4, 4]], randomized=True, intro_ms=9000, t_ms=9000, app="1.1.0"),
        rec("quiz", "s_time", "r_t1", items=[{"id": "q1", "correct": True, "rt_ms": 4000, "read_ms": 1500},
                                              {"id": "q2", "correct": True, "rt_ms": 2500, "read_ms": 900}],
            t_ms=40000, timeline=line),
        rec("survey", "s_time", "r_t2", part="round_rating", phase="before", game_index=0, m=6, n=6, time_s=300, fun=6, rt_ms=7000, t_ms=48000),
        game("s_time", "r_t3", 0, 6, 6, six, t0_ms=48000, t_ms=55000, timeline=line + [["round_6x6", 48000]],
             order=["6x6", "4x4"]),
        game("s_time", "r_t4", 1, 4, 4, diag_moves(5), t0_ms=60000, t_ms=63000, order=["6x6", "4x4"]),
        rec("survey", "s_time", "r_t5", part="closing", math_background="some", rt_ms=21000, t_ms=90000),
        # an older record without any of the new fields still loads; its times are simply missing
        rec("start", "s_old", "r_o0", feedback="highlight", boards=[[4, 4]]),
        game("s_old", "r_o1", 0, 4, 4, diag_moves(5)),
    ]
    out[3]["events"] = [["hidden", 3200], ["visible", 3600]]
    ds = build_dataset(out)
    g = ds.games.set_index(["session_id", "board"])
    assert g.loc[("s_time", "6x6"), "position"] == 1 and g.loc[("s_time", "4x4"), "position"] == 2
    assert g.loc[("s_time", "6x6"), "first_move_s"] == 3.0 and g.loc[("s_time", "6x6"), "started_at_s"] == 48.0
    assert np.isclose(g.loc[("s_time", "6x6"), "hidden_s"], 0.4) and g.loc[("s_time", "4x4"), "hidden_s"] == 0
    assert g.loc[("s_time", "6x6"), "pre_time_s"] == 300 and g.loc[("s_time", "6x6"), "pre_rating_rt_s"] == 7.0
    assert np.isnan(g.loc[("s_time", "4x4"), "pre_time_s"]) and np.isnan(g.loc[("s_time", "6x6"), "post_rating_rt_s"])
    s = ds.sessions.set_index("session_id")
    assert s.loc["s_time", "board_order"] == "6x6 4x4" and bool(s.loc["s_time", "order_randomized"]) and s.loc["s_time", "app"] == "1.1.0"
    assert s.loc["s_time", "intro_s"] == 9.0 and s.loc["s_time", "instructions_s"] == 18.5 and s.loc["s_time", "quiz_s"] == 6.5
    assert s.loc["s_time", "survey_s"] == 21.0 and s.loc["s_time", "total_s"] == 90.0
    assert np.isclose(s.loc["s_time", "rounds_s"], g.loc["s_time", "duration_s"].sum())
    assert s.loc["s_old", "board_order"] == "4x4" and np.isnan(s.loc["s_old", "intro_s"]) and np.isnan(s.loc["s_old", "total_s"])
    assert np.isnan(g.loc[("s_old", "4x4"), "started_at_s"]) and g.loc[("s_old", "4x4"), "first_move_s"] == 0.4


def test_dummy_players_meet_the_boards_in_random_orders_with_the_same_moves():
    from zgame.dummy import generate

    shuffled, _ = generate(n=30, seed=4, messy=False)
    fixed, _ = generate(n=30, seed=4, messy=False, randomize_order=False)
    # the first 11 characters of a dummy session id are the player's number; the rest is random
    moves = lambda recs: sorted((r["session_id"][:11], r["m"], json.dumps(r["moves"])) for r in recs if r["kind"] == "game")  # noqa: E731
    assert [(a[0], a[1]) for a in moves(shuffled)] == [(b[0], b[1]) for b in moves(fixed)]
    assert [[c[:2] for c in json.loads(a[2])] for a in moves(shuffled)] == [[c[:2] for c in json.loads(b[2])] for b in moves(fixed)]
    ds = build_dataset(shuffled)
    orders = ds.sessions.loc[ds.sessions["included"], "board_order"]
    assert orders.nunique() >= 4 and set(build_dataset(fixed).sessions["board_order"]) == {"4x4 5x5 6x6"}
    for _, g in ds.games.groupby("session_id"):
        assert g["position"].tolist() == [1, 2, 3] and " ".join(g["board"]) == orders[ds.sessions["session_id"] == g["session_id"].iloc[0]].iloc[0]
    rated = ds.games[ds.games["board"] != "4x4"]
    assert rated["pre_time_s"].notna().all() and ds.games.loc[ds.games["board"] == "4x4", "pre_time_s"].isna().all()
    assert ds.games["replay_ok"].all() and (ds.sessions.loc[ds.sessions["included"], "total_s"] > 0).all()
