import numpy as np

from zgame.individual import count_restarts, round_profile, step_table


def moves_of(cells, gap=500):
    return [(r, c, gap * (i + 1)) for i, (r, c) in enumerate(cells)]


def test_probe_is_an_add_that_goes_red_and_is_taken_straight_back():
    block = [(r, c) for r in range(3) for c in range(3) if (r, c) != (2, 2)]  # 8 of a 3x3 block: clean
    cells = block + [(2, 2), (2, 2), (3, 3)]  # complete the pattern, undo it, then add a harmless square
    st = step_table(4, 4, moves_of(cells))
    assert st["probe"].tolist() == [False] * 8 + [True, False, False]
    assert st["viol_after"].tolist()[8:] == [1, 0, 0] and st["score_after"].tolist()[-3:] == [0, 8, 9]
    prof = round_profile(4, 4, moves_of(cells), 6.0, 13)
    assert prof["probes"] == 1 and prof["violations_created"] == 1 and prof["moves_while_violating"] == 1
    assert prof["undo_pairs"] == 1 and prof["final"] == 9 and prof["best"] == 9 and not prof["reached_optimum"]
    assert prof["adds"] == 10 and prof["removes"] == 1 and prof["first_move_s"] == 0.5


def test_restart_rule_and_trades():
    assert count_restarts(np.array([1, 2, 3, 4, 5, 6, 7, 8, 4, 5, 6])) == (1, 0.5)   # 8 -> 4 is a restart
    assert count_restarts(np.array([1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7]))[0] == 0       # 8 -> 5 is not
    assert count_restarts(np.array([1, 2, 3, 1, 2, 3]))[0] == 0                      # too small to count
    # 4x4 with the top-left 2x2 empty is stuck at 12; removing (2,2) lets (0,0) and (1,1) in: 13
    start = [(r, c) for r in range(4) for c in range(4) if not (r < 2 and c < 2)]
    prof = round_profile(4, 4, moves_of(start + [(2, 2), (0, 0), (1, 1)]), 10.0, 13)
    assert prof["trades"] == 1 and prof["final"] == 13 and prof["reached_optimum"] and not prof["left_optimum"]


def test_step_geometry():
    prof = round_profile(4, 4, moves_of([(0, 1), (1, 0), (1, 1), (2, 2), (2, 3)]), 3.0, 13)
    assert prof["step_mirror"] == 0.25 and prof["step_diagonal"] == 0.5 and prof["step_same_row"] == 0.5


def test_person_fits_rank_one_flat_list_and_the_check_recovers_a_known_player():
    import pandas as pd

    from zgame import evaluators as E
    from zgame.data import Dataset
    from zgame.decisions import build_decisions
    from zgame.individual import person_fits, recovery_check, strongest_rival
    from zgame.sim import simulate

    # one simulated person who values ones - violations and stays near the last click
    names = ["random", "count", "rules", "linear", "threat", "near", "count+near", "rules+near", "linear+near", "threat+near"]
    rng = np.random.default_rng(3)
    games = []
    for m, n, k in [(4, 4, 40), (5, 5, 60)]:
        res = simulate(m, n, ["ones", "viol", "h_dist"], [1.5, -1.5, -1.0], n_games=1, max_moves=k, rng=rng, allow_stop=False)
        games.append({"pid": 0, "m": m, "n": n, "moves": [(c // n, c % n, 500.0 * (i + 1)) for i, c in enumerate(res.moves[0])],
                      "end_reason": "out_of_moves", "duration_s": 30.0})
    dset = build_decisions(Dataset(sessions=pd.DataFrame(), games=pd.DataFrame(games)), None)
    fits = person_fits(dset, 0, names)
    assert list(fits["bic"]) == sorted(fits["bic"]) and set(fits["model"]) == set(names) and (fits["moves"] == 100).all()
    assert np.isclose(fits["belief"].sum(), 1) and fits["belief"].iloc[0] == fits["belief"].max()
    assert fits["model"].iloc[0] == "linear+near" and fits["times_chance"].iloc[0] > 1.5
    assert fits.set_index("model").loc["random", "times_chance"] == 1 and fits.set_index("model").loc["random", "k"] == 0
    # the rival is the best candidate with a different board part; "threat" only adds to "linear", so it is skipped
    rival = strongest_rival(fits)
    assert E.parts(rival)[0] not in ("linear", "threat")
    # masks restrict the moves used, for every candidate alike
    half = [b.t < 20 for b in dset.blocks]
    assert (person_fits(dset, 0, names, half)["moves"] == 40).all()

    out = recovery_check([(4, 4, 40), (5, 5, 60)], "linear+near", [1.5, -1.5, -1.0], names, n_sim=6, seed=1)
    assert out["n_sim"] == 6 and out["board"] >= 5 / 6 and out["exact"] <= out["board"]
    assert recovery_check([(4, 4, 0)], "linear+near", [1.5, -1.5, -1.0], names, n_sim=3)["n_sim"] == 0
