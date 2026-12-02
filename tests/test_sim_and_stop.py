import numpy as np
import pandas as pd

from zgame import termination as T
from zgame.board import apply_moves, board_to_rows, count_violations, rows_to_board, safe_add_masks
from zgame.dummy import generate
from zgame.data import build_dataset
from zgame.decisions import build_decisions
from zgame.evaluators import DEFAULT_MODELS, get
from zgame.fit import fit
from zgame.optimum import optimum
from zgame.sim import simulate
from zgame.tournament import default_specs, run_tournament, simulate_fitted, summarise_tournament


def test_greedy_rules_player_stops_on_a_maximal_clean_board():
    rng = np.random.default_rng(0)
    res = simulate(5, 5, ["score"], [1.0], n_games=60, max_moves=75, rng=rng, greedy=True)
    assert (res.end_reason == "submit").all()
    assert (count_violations(res.final_rows) == 0).all()
    assert (rows_to_board(safe_add_masks(res.final_rows, 5), 5).sum((1, 2)) == 0).all()  # nothing left to add
    assert (res.final_score == res.n_moves).all() and (res.final_score <= optimum(5, 5)).all()
    assert (res.best_score == res.final_score).all()
    for g in range(60):  # the recorded moves replay to the final board
        board = apply_moves(5, 5, [divmod(c, 5) for c in res.moves[g]])
        assert (board_to_rows(board) == res.final_rows[g]).all()


def test_three_move_search_solves_small_boards_greedily():
    rng = np.random.default_rng(1)
    for m, n in [(4, 4), (5, 5)]:
        res = simulate(m, n, ["look3"], [1.0], n_games=40, max_moves=3 * m * n, rng=rng, greedy=True)
        assert (res.final_score == optimum(m, n)).all()


def test_move_budget_stop_switch_and_lapse():
    rng = np.random.default_rng(2)
    res = simulate(4, 4, ["score"], [5.0], n_games=30, max_moves=10, rng=rng, allow_stop=False)
    assert (res.n_moves == 10).all() and (res.end_reason == "out_of_moves").all()
    # with lapse = 1 every move is uniform: first moves spread over the whole board
    res = simulate(4, 4, ["score"], [50.0], n_games=800, max_moves=1, rng=rng, allow_stop=False, lapse=1.0)
    first = np.bincount([mv[0] for mv in res.moves], minlength=16)
    assert first.min() > 20
    # per-game weights: game 0 loves adding, game 1 hates it (so it removes/does nothing useful)
    w = np.array([[5.0], [-5.0]])
    res = simulate(4, 4, ["ones"], w, n_games=2, max_moves=6, rng=rng, allow_stop=False)
    assert rows_to_board(res.final_rows, 4)[0].sum() == 6 and rows_to_board(res.final_rows, 4)[1].sum() <= 3


def test_logistic_fit_and_auc():
    rng = np.random.default_rng(3)
    n = 60_000
    x = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(0, 2, size=n)])
    true = np.array([-1.0, 1.5, 0.8])
    y = (rng.random(n) < 1 / (1 + np.exp(-x @ true))).astype(float)
    beta, ll = T.logistic_fit(x, y)
    assert np.allclose(beta, true, atol=0.06) and ll < 0
    score = rng.normal(size=300)
    lab = (rng.random(300) < 0.3).astype(float)
    score[::7] = score[1::7][: len(score[::7])]  # ties
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in score[lab == 1] for b in score[lab == 0]])
    assert np.isclose(T._auc(score, lab), brute)


def test_termination_tables_on_dummy_sessions():
    records, _ = generate(n=24, seed=3, messy=False)
    ds = build_dataset(records)
    dset = build_decisions(ds)
    table = T.stop_table(dset)
    assert table["stop"].sum() == (ds.games["end_reason"] == "submit").sum() == dset.n_stops
    assert ((table["stuck"] == 1) & (table["in_violation"] == 1)).sum() == 0
    assert set(table["improvable3"].unique()) <= {0, 1}
    # a board with a single-move improvement is certainly improvable within three moves
    assert (table.loc[table["improvable1"] == 1, "improvable3"] == 1).all()
    end = T.end_summary(ds.games, table)
    assert list(end["board"]) == ["4x4", "5x5", "6x6"] and (end["pct_submitted"] <= 100).all()
    curve = T.stop_curve(table)
    assert curve["stops"].sum() == table.loc[table["in_violation"] == 0, "stop"].sum()
    hz = T.hazard_regression(table, n_boot=40)
    assert set(hz["table"]["predictor"]) <= set(T.HAZARD_PREDICTORS) and hz["ll"] > hz["ll0"]
    # fullness is measured in squares on, not in score (which is 0 under a forbidden pattern),
    # so the "pattern present" effect has the sign of the raw stopping rates
    assert "fill_frac" in set(hz["table"]["predictor"]) and "score_frac" not in set(hz["table"]["predictor"])
    rate = table.groupby("in_violation")["stop"].mean()
    if "in_violation" in set(hz["table"]["predictor"]) and rate.get(1, 0) < rate.get(0, 0):
        assert hz["table"].set_index("predictor").loc["in_violation", "odds_ratio"] < 1
    row = hz["table"].set_index("predictor").loc["stuck"]
    assert row["odds_ratio"] > 1 and row["or_lo"] <= row["odds_ratio"] <= row["or_hi"]

    fits = {name: fit(dset, get(name), lapse=True) for name in ["random", "rules", "count"]}
    sm = T.evaluator_stop_models(dset, fits).set_index("model")
    assert sm.loc["rules", "auc"] > 0.8 > sm.loc["random", "auc"]
    assert sm.loc["rules", "gain_per_decision"] > sm.loc["random", "gain_per_decision"]

    sims = simulate_fitted(fits, sm.reset_index(), [(4, 4)], n_games=40)
    assert set(sims.table["model"]) == {"random", "rules", "count"}
    assert sims.table.set_index("model").loc["rules", "frac"] > sims.table.set_index("model").loc["count", "frac"]


def test_an_empty_submitted_board_is_not_counted_as_a_forbidden_pattern():
    def rec(sid, rid, kind, **extra):
        return {"session_id": sid, "record_id": rid, "kind": kind, **extra}

    def game(sid, rid, moves, board, score):
        return rec(sid, rid, "game", game_index=0, m=4, n=4, moves=moves, end_reason="submit", t_end_ms=9000,
                   final_board=board, final_score=score)

    empty = [[0, 0, 100 * (k + 1)] for k in range(6)]  # toggles one square on and off, ends empty
    full = [[r, c, 100 * (4 * r + c + 1)] for r in range(3) for c in range(3)]  # a 3x3 block: one pattern
    ds = build_dataset([rec("s_empty", "r1", "start"), game("s_empty", "r2", empty, "0000/0000/0000/0000", 0),
                        rec("s_block", "r3", "start"), game("s_block", "r4", full, "1110/1110/1110/0000", 0)])
    assert ds.games["final_score"].tolist() == [0, 0] and sorted(ds.games["final_viol"]) == [0, 1]
    end = T.end_summary(ds.games, T.stop_table(build_decisions(ds, ["score"])))
    assert end["pct_violation"].iloc[0] == 50.0


def test_tournament_runs_and_ranks_search_above_counting():
    specs = [s for s in default_specs() if s.name in ("random", "count", "rules", "look3", "linear@0.25", "linear@4")]
    res = run_tournament([(4, 4)], specs=specs, betas=[1.0, float("inf")], n_games=40, workers=1)
    assert len(res) == len(specs) * 2 and res["frac"].between(0, 1).all()
    assert (res["frac_reached"] >= res["frac"] - 1e-9).all()  # the best board visited is at least the final one
    summ = summarise_tournament(res).set_index("model")
    assert summ.loc["look3", "best_frac"] == 1.0 and summ.loc["count", "greedy_frac"] == 0.0
    assert summ.loc["linear", "best_variant"] == "X2/X1 = 4"
    assert summ.index[0] == "look3" and summ.loc["rules", "best_frac"] > summ.loc["random", "best_frac"]
    assert set(DEFAULT_MODELS) >= set(summ.index)


def test_dummy_generator_is_deterministic_and_labelled():
    a, agents_a = generate(n=10, seed=5)
    b, _ = generate(n=10, seed=5)
    assert a == b and len(agents_a) == 10
    assert all(r.get("synthetic") for r in a)
    ds = build_dataset(a)
    assert ds.synthetic and ds.sessions["agent_type"].notna().sum() > 0
    assert isinstance(ds.games, pd.DataFrame) and ds.games["replay_ok"].all()
