import numpy as np
import pandas as pd
import pytest

from zgame import evaluators as E
from zgame.analysis import belief_shares, compare_models, identify
from zgame.data import Dataset
from zgame.decisions import build_decisions
from zgame.fit import _design, _loglik_terms, bms, cross_validate, fit, fold_plan, make_folds
from zgame.sim import simulate


def simulated_dataset(features, weights, *, n_players=24, boards=((4, 4), (5, 5)), seed=0, lapse=0.0,
                      stop_bias=1.0, stop_slope=2.0):
    """A Dataset of softmax players with known weights (same shape the loader produces)."""
    rng = np.random.default_rng(seed)
    rows = []
    for (m, n) in boards:
        res = simulate(m, n, features, weights, n_games=n_players, max_moves=3 * m * n, rng=rng,
                       stop_bias=stop_bias, stop_slope=stop_slope, lapse=lapse)
        for pid in range(n_players):
            moves = [(c // n, c % n, 500.0 * (i + 1)) for i, c in enumerate(res.moves[pid])]
            rows.append({"pid": pid, "m": m, "n": n, "moves": moves, "end_reason": res.end_reason[pid],
                         "duration_s": 0.5 * len(moves) + 1})
    games = pd.DataFrame(rows)
    return Dataset(sessions=pd.DataFrame(), games=games)


def test_uniform_weights_give_chance_likelihood():
    ds = simulated_dataset(["score"], [2.0], n_players=4)
    dset = build_decisions(ds, ["score", "ones", "viol"])
    for x, y, _ in _design(dset, E.get("linear")):
        ll, p, top1 = _loglik_terms(x, y, np.zeros(2))
        assert np.allclose(ll, -np.log(x.shape[1])) and np.allclose(p.sum(1), 1)
        assert np.allclose(top1, 1 / x.shape[1])  # every move ties for best
    res = fit(dset, E.get("random"))
    assert np.isclose(res.ll, -sum(b.is_move.sum() * np.log(b.n_actions) for b in dset.blocks)) and res.k == 0


def test_recovers_inverse_temperature_of_rules_players():
    ds = simulated_dataset(["score"], [1.5], n_players=40, seed=1)
    dset = build_decisions(ds, ["score", "ones", "viol", "look2"])
    res = fit(dset, E.get("rules"))
    assert res.converged and abs(res.theta[0] - 1.5) < 0.15
    # and the generating model beats the alternatives on held-out players
    cmp = compare_models(dset, ["random", "count", "rules", "linear", "look2"], participant_fits=False)
    assert cmp.table.iloc[0]["model"] in ("rules", "look2")  # look2 nests the same preferences here
    assert cmp.table.set_index("model").loc["rules", "nats_above_chance"] > 0.5
    assert cmp.table.set_index("model").loc["random", "nats_above_chance"] == 0


def test_recovers_linear_weights_and_respects_sign_constraints():
    ds = simulated_dataset(["ones", "viol"], [1.2, -0.6], n_players=40, seed=2)
    dset = build_decisions(ds, ["ones", "viol", "score"])
    res = fit(dset, E.get("linear"))
    assert abs(res.theta[0] - 1.2) < 0.2 and abs(res.theta[1] + 0.6) < 0.12
    # players who like violations cannot push the penalty weight positive
    ds2 = simulated_dataset(["ones", "viol"], [0.5, +0.4], n_players=20, seed=3)
    res2 = fit(build_decisions(ds2, ["ones", "viol"]), E.get("linear"))
    assert res2.theta[1] <= 1e-9 and res2.theta[0] >= -1e-9


def test_lapse_rate_is_recovered_and_protects_the_temperature():
    ds = simulated_dataset(["score"], [3.0], n_players=50, seed=4, lapse=0.2)
    dset = build_decisions(ds, ["score"])
    plain = fit(dset, E.get("rules"))
    robust = fit(dset, E.get("rules"), lapse=True)
    assert robust.has_lapse and robust.k == 2 and plain.k == 1
    assert abs(robust.lapse - 0.2) < 0.06
    # beta is only weakly identified once lapses can explain the rare bad moves (the
    # likelihood is nearly flat between about 2.5 and 3.5), so the tolerance is wide
    assert abs(robust.theta[0] - 3.0) < 1.0
    assert plain.theta[0] < 1.5 < robust.theta[0]  # without a lapse rate the random moves flatten the fit
    assert robust.ll > plain.ll + 50


def test_lapse_gradient_matches_finite_differences():
    ds = simulated_dataset(["ones", "viol"], [1.0, -0.5], n_players=6, seed=5, lapse=0.1)
    dset = build_decisions(ds, ["ones", "viol"])
    data = [(x, y) for x, y, _ in _design(dset, E.get("linear"))]

    def ll(params):
        eps = 1 / (1 + np.exp(-params[2]))
        return sum(_loglik_terms(x, y, params[:2], eps)[0].sum() for x, y in data)

    # reproduce the gradient formula used in fit() and compare with central differences
    params = np.array([0.7, -0.3, -1.5])
    eps = 1 / (1 + np.exp(-params[2]))
    grad = np.zeros(3)
    for x, y in data:
        idx = np.arange(len(y))
        _, p, _ = _loglik_terms(x, y, params[:2])
        soft = p[idx, y]
        lik = (1 - eps) * soft + eps / x.shape[1]
        resp = (1 - eps) * soft / lik
        grad[:2] += (resp[:, None] * x[idx, y]).sum(0) - np.einsum("d,da,dak->k", resp, p, x)
        grad[2] += ((1 / x.shape[1] - soft) / lik).sum() * eps * (1 - eps)
    numeric = np.array([(ll(params + h) - ll(params - h)) / 2e-5 for h in np.eye(3) * 1e-5])
    assert np.allclose(grad, numeric, rtol=1e-4, atol=1e-4)


def test_cross_validation_uses_every_move_once_and_folds_partition_players():
    folds = make_folds(23, 5, seed=0)
    assert sorted(np.bincount(folds).tolist()) == [4, 4, 5, 5, 5]
    assert make_folds(3, 5, seed=0).max() == 2  # never more folds than participants
    ds = simulated_dataset(["score"], [2.0], n_players=10, seed=6)
    dset = build_decisions(ds, ["score"])
    cv = cross_validate(dset, [E.get("rules"), E.get("random")], n_folds=5)
    for b, block in enumerate(dset.blocks):
        assert np.isfinite(cv["rules"]["ll"][b][block.is_move]).all()
        assert np.isnan(cv["rules"]["ll"][b][~block.is_move]).all()
    in_sample = fit(dset, E.get("rules")).ll
    held_out = sum(np.nansum(a) for a in cv["rules"]["ll"])
    assert held_out <= in_sample + 1e-6 and held_out > in_sample - 40


def test_folds_are_drawn_over_the_participants_actually_analysed():
    ds = simulated_dataset(["score"], [2.0], n_players=30, seed=8, boards=((4, 4),))
    dset = build_decisions(ds, ["score", "ones"])
    for seed in range(12):  # two of thirty people must never land in the same fold
        keep = [np.isin(b.pid, [3, 17]) for b in dset.blocks]
        folds, k = fold_plan(dset, 5, seed, keep)
        assert k == 2 and sorted(folds[[3, 17]].tolist()) == [0, 1] and (np.delete(folds, [3, 17]) == -1).all()
        cmp = compare_models(dset, ["random", "rules"], seed=seed, participant_fits=False, restrict=keep)
        assert cmp.cross_validated and cmp.n_participants == 2
        assert cmp.table.set_index("model").loc["rules", "nats_above_chance"] > 0.1  # not the all-zero fit of an empty fold
    # nothing can be held out with a single participant or a single fold, and the result says so
    one = [b.pid == 3 for b in dset.blocks]
    assert fold_plan(dset, 5, 0, one)[1] == 0
    assert not compare_models(dset, ["random", "rules"], participant_fits=False, restrict=one).cross_validated
    assert not compare_models(dset, ["random", "rules"], participant_fits=False, n_folds=1).cross_validated


def test_participants_with_too_few_moves_get_no_fit_of_their_own():
    ds = simulated_dataset(["score"], [2.0], n_players=8, seed=9)  # two boards: about 30 moves each
    for idx in ds.games.index[ds.games["pid"] == 0]:  # participant 0 only made a handful
        ds.games.at[idx, "moves"] = ds.games.at[idx, "moves"][:3]
    dset = build_decisions(ds, ["score", "ones"])
    cmp = compare_models(dset, ["random", "rules"])
    assert cmp.n_participants == 8 and cmp.n_participants_fit == 7 and 0 not in set(cmp.best_by_participant["pid"])
    t = cmp.table.set_index("model")
    assert t.loc["rules", "median_participant"] > 0 and t.loc["random", "median_participant"] == 0


def test_bms_identifies_a_clear_winner_and_stays_humble_without_evidence():
    rng = np.random.default_rng(0)
    lme = rng.normal(0, 0.5, size=(30, 4))
    lme[:, 2] += 8
    out = bms(lme)
    assert out["frequency"].argmax() == 2 and out["pxp"][2] > 0.99 and out["bor"] < 1e-3
    flat = bms(np.zeros((30, 4)))
    assert flat["bor"] > 0.5 and np.allclose(flat["pxp"], 0.25, atol=0.1)
    mixed = np.zeros((40, 2))
    mixed[:30, 0] = 6
    mixed[30:, 1] = 6
    assert abs(bms(mixed)["frequency"][0] - 31 / 42) < 0.02  # (30 + 1) / (40 + 2) under the uniform prior


def test_compare_models_tables_are_consistent():
    ds = simulated_dataset(["score"], [2.0], n_players=12, seed=7)
    dset = build_decisions(ds)
    cmp = compare_models(dset, ["random", "count", "rules"], n_boot=200)
    t = cmp.table.set_index("model")
    assert list(cmp.table["cv_ll"]) == sorted(cmp.table["cv_ll"], reverse=True)
    assert cmp.n_participants == 12 and cmp.cross_validated
    assert np.isclose(cmp.by_board.loc["rules", "all"], t.loc["rules", "nats_above_chance"])
    assert "with_habit" not in t.columns  # habit-based functions are candidates of their own now
    assert t.loc["rules", "ci_lo"] < t.loc["rules", "nats_above_chance"] < t.loc["rules", "ci_hi"]
    best = cmp.best_by_participant
    assert set(best["best_model"]) <= {"random", "count", "rules"}
    assert (best["best_model"] == "rules").mean() > 0.7
    assert (best["runner_up"] != best["best_model"]).all() and (best["delta_bic"] >= 0).all()
    assert ((best["belief"] > 1 / 3) & (best["belief"] <= 1)).all() and (best["nats_above_chance"] > 0).mean() > 0.7
    assert set(best["best_with_lapse"]) <= {"random", "count", "rules"}
    assert np.isclose(cmp.bms["frequency"].sum(), 1) and np.isclose(cmp.bms["pxp"].sum(), 1)
    assert cmp.per_move["rules"].notna().all() and len(cmp.per_move) == cmp.n_moves


def test_unknown_model_name():
    with pytest.raises(KeyError):
        E.get("nonsense")
    with pytest.raises(KeyError):
        E.get("linear+nonsense")
    with pytest.raises(KeyError):
        E.get("linear+count")  # both use the number of ones: not a meaningful pairing
    assert E.get("rules+habit").n_params == 6 and E.get("habit").family == "position"


def test_candidate_list_is_flat_and_every_entry_is_a_usable_function():
    names = E.candidates()
    assert len(names) == len(set(names)) == 1 + len(E.BOARD_PARTS) + len(E.POSITION_PARTS) * (1 + len(E.BOARD_PARTS))
    assert {"random", "linear", "near", "habit", "linear+near", "look3+colsweep"} <= set(names)
    assert "llm" not in " ".join(names) and "llm+habit" in E.candidates(llm=True)
    for name in E.candidates(llm=True):
        ev = E.get(name)
        board, position = E.parts(name)
        assert len(ev.features) == len(ev.bounds) == len(set(ev.features))
        want = (() if board == "none" else E.get(board).features) + (() if position == "none" else E.get(position).features)
        assert ev.features == want and ev.name == name
    assert E.parts("random") == ("none", "none") and E.parts("near") == ("none", "near")
    assert E.parts("linear") == ("linear", "none") and E.parts("look2+habit") == ("look2", "habit")
    assert E.get("linear+near").bounds == (E.POS, E.NEG, E.NEG)  # more ones good, violations bad, far away bad


def test_identify_names_the_winner_and_says_how_sure():
    bic = pd.DataFrame({"linear+near": [100.0, 200.0, 50.0], "linear+habit": [100.0, 180.0, 90.0],
                        "rules+near": [140.0, 181.0, 90.0], "near": [150.0, 230.0, 49.0]}, index=[7, 8, 9])
    shares = belief_shares(bic)
    assert np.allclose(shares.sum(axis=1), 1)
    assert np.isclose(shares.loc[8, "linear+habit"] / shares.loc[8, "rules+near"], np.exp(0.5))  # 1 BIC point = e^0.5
    out = identify(bic).set_index("pid")
    # a dead heat: half the belief each, but no doubt that the board part is "linear"
    assert out.loc[7, "delta_bic"] == 0 and np.isclose(out.loc[7, "belief"], 0.5, atol=0.01)
    assert out.loc[7, "board_part"] == "linear" and out.loc[7, "board_belief"] > 0.99
    # a close call between two board parts: the winner's board part is only a little ahead
    assert out.loc[8, "best_model"] == "linear+habit" and out.loc[8, "runner_up"] == "rules+near"
    assert np.isclose(out.loc[8, "delta_bic"], 1) and 0.5 < out.loc[8, "board_belief"] < 0.7
    assert out.loc[8, "position_part"] == "habit"
    # a winner with no board part at all
    assert out.loc[9, "best_model"] == "near" and out.loc[9, "board_part"] == "none" and out.loc[9, "position_belief"] > 0.6


def test_a_player_who_uses_a_position_based_function_is_identified_as_such():
    # players who value ones - violations and also stay near their last click
    ds = simulated_dataset(["ones", "viol", "h_dist"], [1.5, -1.5, -1.0], n_players=6, seed=11, stop_bias=-20.0)
    names = ["random", "count", "rules", "linear", "near", "rowsweep", "count+near", "rules+near", "linear+near", "linear+habit"]
    dset = build_decisions(ds, None)
    cmp = compare_models(dset, names, n_boot=100)
    best = cmp.best_by_participant
    assert (best["best_model"] == "linear+near").mean() >= 5 / 6
    assert (best["board_part"] == "linear").all() and (best["position_part"].isin(["near", "habit"])).all()
    assert cmp.table.iloc[0]["model"] in ("linear+near", "linear+habit")
    theta = cmp.fits["linear+near"].theta
    assert abs(theta[0] - 1.5) < 0.4 and abs(theta[1] + 1.5) < 0.4 and abs(theta[2] + 1.0) < 0.25
