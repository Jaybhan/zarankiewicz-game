"""Synthetic participants, for testing the pipeline before real data exist.

Each dummy participant is a softmax player with its own evaluation function,
temperature, spatial habits, stopping rule and response speed. Their sessions
are written in exactly the record format the web game produces (including the
messy parts: abandoned rounds, duplicate uploads, repeat visits, debug
sessions), so the whole loading and analysis path is exercised.

Every record carries "synthetic": true, and the start record names the
generating evaluator ("agent_type") so model recovery can be checked.
THESE ARE NOT HUMAN DATA.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .board import apply_moves, board_to_rows, board_to_str, count_ones, count_violations
from .optimum import optimum
from .sim import simulate

HABIT = ["h_dist", "h_same", "h_line", "h_read"]
TIME_CHOICES = [10, 30, 60, 120, 300, 600, 1200]  # seconds, as offered by the game

# type -> (share of the population, evaluation features)
TYPES = {
    "rules": (0.28, ["score"]),
    "linear": (0.14, ["ones", "viol"]),
    "threat": (0.10, ["ones", "viol", "near"]),
    "mobility": (0.10, ["score", "safe"]),
    "look3": (0.16, ["look3"]),
    "fill_prune": (0.12, ["ones", "viol"]),  # switches everything on, then repairs
    "noisy": (0.10, ["score"]),
}

STRATEGY_TEXT = {
    "rules": ["I just kept adding squares until one made the score drop, then undid it.",
              "Added wherever it stayed green. Stopped when nothing else fit."],
    "linear": ["Tried to keep the number of red patterns low while adding more squares.",
               "I added squares and removed the ones that caused the most red."],
    "threat": ["I avoided making rows that looked too similar to each other.",
               "Tried not to get close to a full 3x3, left gaps on purpose."],
    "mobility": ["I picked squares that left me the most options afterwards.",
                 "Tried to keep as many squares available as possible."],
    "look3": ["When stuck I tried removing one square to fit two others.",
              "I thought a couple of moves ahead, swapping squares to squeeze in more."],
    "fill_prune": ["Turned everything on and then removed squares until the red went away.",
                   "Filled the whole grid, then took out a diagonal."],
    "noisy": ["Mostly clicked around to see what happened.", ""],
}


@dataclass
class Agent:
    kind: str
    features: list
    weights: np.ndarray  # over features + HABIT
    stop_bias: float
    stop_slope: float
    speed: float
    fill_frac: float = 1.0  # fill_prune only: share of the grid switched on before repairing


def sample_agents(n: int, rng: np.random.Generator) -> list[Agent]:
    kinds = list(TYPES)
    probs = np.array([TYPES[k][0] for k in kinds])
    agents = []
    for kind in rng.choice(kinds, size=n, p=probs / probs.sum()):
        feats = TYPES[kind][1]
        ln = lambda med, sd: float(np.exp(rng.normal(np.log(med), sd)))  # noqa: E731
        if kind == "rules":
            w = [ln(2.5, 0.35)]
        elif kind == "linear":
            w1 = ln(2.0, 0.3)
            w = [w1, -w1 * ln(1.5, 0.4)]
        elif kind == "threat":
            w1 = ln(2.0, 0.3)
            w = [w1, -4 * w1, -w1 * ln(0.15, 0.4)]
        elif kind == "mobility":
            w1 = ln(2.5, 0.3)
            w = [w1, w1 * ln(0.15, 0.4)]
        elif kind == "look3":
            w = [ln(4.0, 0.3)]
        elif kind == "fill_prune":
            w = [0.6, -ln(3.0, 0.3)]
        else:  # noisy
            w = [ln(0.35, 0.4)]
        habit = [-abs(rng.normal(0.45, 0.2)), -abs(rng.normal(1.0, 0.5)), rng.normal(0.2, 0.2), abs(rng.normal(0.9, 0.5))]
        agents.append(Agent(
            kind=str(kind), features=feats, weights=np.array(w + habit, dtype=float),
            stop_bias=float(rng.normal(4.0 if kind == "look3" else 2.0, 1.0)),
            stop_slope=float(rng.uniform(1.5, 3.0)),
            speed=float(np.exp(rng.normal(0, 0.3))),
            fill_frac=float(rng.uniform(0.75, 1.0)),
        ))
    return agents


def play(agents: list[Agent], boards, max_moves_per_cell: float, rng: np.random.Generator):
    """Simulate every agent on every board. Returns games[agent][board] = (moves, end_reason)."""
    games = [[None] * len(boards) for _ in agents]
    for kind in TYPES:
        idx = [i for i, a in enumerate(agents) if a.kind == kind]
        if not idx:
            continue
        feats = TYPES[kind][1] + HABIT
        w = np.stack([agents[i].weights for i in idx])
        bias = np.array([agents[i].stop_bias for i in idx])
        slope = np.array([agents[i].stop_slope for i in idx])
        for b, (m, n) in enumerate(boards):
            weights = w
            if kind == "fill_prune":
                target = np.array([agents[i].fill_frac for i in idx]) * m * n
                pruning = np.zeros(len(idx), dtype=bool)
                fill_w = w.copy()
                fill_w[:, 0], fill_w[:, 1] = 3.0, 0.0  # while filling: more ones, ignore violations

                def weights(step, info, act, w=w, fill_w=fill_w, target=target, pruning=pruning):
                    pruning[act] |= info["ones"] >= target[act]
                    return np.where(pruning[act][:, None], w[act], fill_w[act])

            res = simulate(m, n, feats, weights, n_games=len(idx), max_moves=int(round(max_moves_per_cell * m * n)),
                           rng=rng, stop_bias=bias, stop_slope=slope, record=True)
            for j, i in enumerate(idx):
                games[i][b] = (res.moves[j], str(res.end_reason[j]))
    return games


def _hex(rng, k=24) -> str:
    return "".join(rng.choice(list("0123456789abcdef"), size=k))


def make_records(agents, games, boards, max_moves_per_cell, rng, *, study="nines-v1",
                 t0_ms: int = 1_800_000_000_000, messy: bool = True, rated_boards=((5, 5), (6, 6)),
                 randomize_order: bool = True, order_seed: int = 0) -> list[dict]:
    """Raw records in the web game's schema (see game/app.js).

    randomize_order: every player gets the boards in their own random order, as in
    the live game. The order (and the screen times) come from a separate random
    stream, so switching it on or off leaves each player's moves unchanged.
    """
    rated_boards = set(rated_boards)
    records = []
    clock = t0_ms
    for i, agent in enumerate(agents):
        sid = f"s_dummy{i:04d}{_hex(rng, 8)}"
        clock += int(rng.exponential(600_000))
        ts = clock
        side = np.random.default_rng([order_seed, i])  # order and screen times: never touches the main stream
        perm = [int(j) for j in side.permutation(len(boards))] if randomize_order else list(range(len(boards)))
        order = [boards[j] for j in perm]  # the boards as this player meets them
        names = [f"{m}x{n}" for m, n in order]
        intro_ms = int(side.uniform(4_000, 40_000))
        page_ts = ts - intro_ms  # when the page loaded: zero of the session clock
        timeline = [["intro", 0]]
        fate = rng.random() if messy else 1.0
        debug = messy and i % 37 == 5
        repeat = messy and i % 29 == 11
        reloaded = messy and i % 23 == 9 and not debug and not repeat and len(games[i][0][0]) > 4
        prior_moves = int(rng.integers(30, 150)) if repeat else (2 if reloaded else 0)
        if reloaded:  # two moves, an accidental page reload, then the real session below
            frag = f"s_dummy{i:04d}{_hex(rng, 8)}"
            m0, n0 = order[0]
            two = [[int(c) // n0, int(c) % n0, 900 * (k + 1)] for k, c in enumerate(games[i][perm[0]][0][:2])]
            records.append({"v": 1, "study": study, "app": "dummy", "session_id": frag, "record_id": f"r_{_hex(rng)}",
                            "kind": "start", "client_ts": int(ts - 20_000), "synthetic": True,
                            "feedback": "highlight", "boards": [list(b) for b in order], "repeat": False,
                            "prior_moves": 0, "agent_type": agent.kind, "randomized": randomize_order,
                            "max_moves": [int(round(max_moves_per_cell * m * n)) for m, n in order]})
            part = {"v": 1, "study": study, "app": "dummy", "session_id": frag, "record_id": f"r_{_hex(rng)}",
                    "kind": "partial", "client_ts": int(ts - 15_000), "synthetic": True}
            records.append(_game_record(part, 0, m0, n0, max_moves_per_cell, two, "abandoned", [], ts - 20_000))

        def base(kind):
            rec = {"v": 1, "study": study, "app": "dummy", "session_id": sid, "record_id": f"r_{_hex(rng)}",
                   "kind": kind, "client_ts": int(ts), "t_ms": int(ts - page_ts), "synthetic": True}
            if debug:
                rec["debug"] = True
            return rec

        touch = bool(rng.random() < 0.6)
        start = base("start")
        start.update({
            "feedback": "highlight", "boards": [list(b) for b in order],
            "max_moves": [int(round(max_moves_per_cell * m * n)) for m, n in order],
            "randomized": randomize_order, "intro_ms": intro_ms,
            "repeat": prior_moves > 0, "prior_moves": prior_moves,
            "device": {"w": 390 if touch else 1280, "h": 844 if touch else 800, "dpr": 3 if touch else 2, "touch": touch},
            "agent_type": agent.kind,
        })
        records.append(start)
        if fate < 0.04:  # pressed Start, never played
            continue

        timeline.append(["instructions", int(ts - page_ts)])
        ts += int(rng.uniform(15_000, 60_000))
        quiz = base("quiz")
        quiz["items"] = [
            {"id": qid, "answer": truth if ok else other, "correct": bool(ok), "rt_ms": int(rng.uniform(1500, 9000))}
            for qid, truth, other, ok in [("q_violation", "yes", "no", rng.random() < 0.9),
                                          ("q_clean", "no", "yes", rng.random() < 0.8)]
        ]
        at = int(ts - page_ts) - sum(item["rt_ms"] for item in quiz["items"]) - 4000
        for q, item in enumerate(quiz["items"]):
            item["read_ms"] = int(side.uniform(800, 6000))
            timeline += [[f"quiz_{q + 1}", at], [f"quiz_{q + 1}_answer", at + item["rt_ms"]]]
            at += item["rt_ms"] + 2000
        quiz["timeline"] = [list(e) for e in timeline]
        records.append(quiz)

        abandon_at = None
        if 0.04 <= fate < 0.14 and len(boards) > 1:  # walks away during a later round
            abandon_at = int(rng.integers(1, len(boards)))
        finished_all = True
        outlook = rng.normal(0, 1)  # this player's general optimism about the game
        for b, (m, n) in enumerate(order):  # b = position in this player's order (the record's game_index)
            moves, reason = games[i][perm[b]]
            rated = (m, n) in rated_boards
            if rated:  # asked before the round: how long to a perfect score, how fun
                pre_fun = int(np.clip(round(4.5 + outlook + rng.normal(0, 0.8)), 1, 7))
                pre = base("survey")
                pre.update({"part": "round_rating", "phase": "before", "game_index": b, "m": m, "n": n,
                            "time_s": int(rng.choice(TIME_CHOICES, p=[.05, .15, .25, .25, .18, .08, .04])),
                            "fun": pre_fun, "rt_ms": int(rng.uniform(2500, 12000))})
                timeline += [[f"rating_before_{names[b]}", pre["t_ms"] - pre["rt_ms"]], [f"rating_before_{names[b]}_answer", pre["t_ms"]]]
                records.append(pre)
            timeline.append([f"round_{names[b]}", int(ts - page_ts)])
            extra = {"t0_ms": int(ts - page_ts), "order": names}
            times, t = [], 0.0
            board = np.zeros((m, n), dtype=np.uint8)
            for k, cell in enumerate(moves):
                r, c = divmod(int(cell), n)
                removal = board[r, c] == 1
                med = 900.0 * agent.speed * (2.5 if k == 0 else 1.0) * (1.5 if removal else 1.0)
                t += float(np.exp(rng.normal(np.log(med), 0.5)))
                board[r, c] ^= 1
                times.append([r, c, int(round(t))])
            if abandon_at == b:
                cut = int(rng.integers(1, max(2, len(times))))
                times = times[:cut]
                rec = _game_record(base("partial"), b, m, n, max_moves_per_cell, times, "abandoned", [], ts)
                rec.update(extra, timeline=[list(e) for e in timeline])
                records.append(rec)
                finished_all = False
                break
            events = []
            if messy and rng.random() < 0.15 and reason == "submit" and times:
                at = times[-1][2] + 800
                events = [["done_open", at], ["done_cancel", at + 900]]
            if messy and rng.random() < 0.10 and len(times) > 4:  # switched tabs mid-round: a snapshot, then the real thing
                cut = int(rng.integers(2, len(times) - 1))
                part = _game_record(base("partial"), b, m, n, max_moves_per_cell, times[:cut], "abandoned", [], ts)
                part.update(extra, timeline=[list(e) for e in timeline])
                records.append(part)
                away = int(side.uniform(2_000, 30_000))  # the tab was out of view for this long
                left = times[cut - 1][2]  # right after the last click before leaving
                for mv in times[cut:]:
                    mv[2] += away
                events = [["hidden", left], ["visible", left + away]] + [[name, at + away] for name, at in events]
            rec = _game_record(base("game"), b, m, n, max_moves_per_cell, times, reason, events, ts)
            rec.update(extra, timeline=[list(e) for e in timeline], t_ms=int(ts - page_ts) + rec["t_end_ms"])
            records.append(rec)
            ts += rec["t_end_ms"] + int(rng.uniform(3000, 9000))
            timeline.append([f"round_done_{names[b]}", rec["t_ms"]])
            if rated and (not messy or rng.random() < 0.95):  # asked again after the round
                gap = 1 - rec["final_score"] / optimum(m, n)  # a worse result: less fun, longer estimate
                post = base("survey")
                post.update({"part": "round_rating", "phase": "after", "game_index": b, "m": m, "n": n,
                             "time_s": int(rng.choice(TIME_CHOICES, p=[.02, .08, .15, .25, .25, .15, .10])),
                             "fun": int(np.clip(round(pre_fun + 0.6 - 3 * gap + rng.normal(0, 0.8)), 1, 7)),
                             "rt_ms": int(rng.uniform(2500, 12000))})
                timeline.append([f"rating_after_{names[b]}_answer", post["t_ms"]])
                records.append(post)

        if finished_all and (not messy or rng.random() < 0.93):
            survey = base("survey")
            survey["client_ts"] = int(ts + rng.uniform(10_000, 60_000))
            survey["rt_ms"] = int(survey["client_ts"] - ts)
            survey["t_ms"] = int(survey["client_ts"] - page_ts)
            timeline += [["survey", int(ts - page_ts)], ["survey_answer", survey["t_ms"]]]
            survey.update({
                "part": "closing", "timeline": [list(e) for e in timeline],
                "strategy_text": str(rng.choice(STRATEGY_TEXT[agent.kind])),
                "math_background": str(rng.choice(["none", "some", "major", "advanced"], p=[0.1, 0.25, 0.5, 0.15])),
                "seen_before": str(rng.choice(["no", "unsure", "yes"], p=[0.85, 0.1, 0.05])),
            })
            records.append(survey)

    if messy:  # browsers re-send when unsure a record arrived
        dupes = [dict(records[j]) for j in rng.choice(len(records), size=max(1, len(records) // 30), replace=False)]
        records += dupes
    return records


def _game_record(rec, index, m, n, max_moves_per_cell, times, reason, events, started_ts):
    board = apply_moves(m, n, [(r, c) for r, c, _ in times])
    rows = board_to_rows(board)
    end = (times[-1][2] if times else 0) + (2500 if reason == "submit" else 0)
    rec.update({
        "game_index": index, "m": m, "n": n, "max_moves": int(round(max_moves_per_cell * m * n)),
        "feedback": "highlight", "started_ts": int(started_ts), "moves": times, "events": events,
        "n_moves": len(times), "end_reason": reason, "t_end_ms": int(end),
        "final_board": board_to_str(board),
        "final_score": int(count_ones(rows)) if count_violations(rows) == 0 else 0,
    })
    return rec


def generate(n: int = 80, seed: int = 1, boards=((4, 4), (5, 5), (6, 6)), max_moves_per_cell: float = 3,
             messy: bool = True, randomize_order: bool = True):
    """Convenience wrapper: returns (records, agents)."""
    rng = np.random.default_rng(seed)
    agents = sample_agents(n, rng)
    games = play(agents, boards, max_moves_per_cell, rng)
    return make_records(agents, games, boards, max_moves_per_cell, rng, messy=messy,
                        randomize_order=randomize_order, order_seed=seed), agents
