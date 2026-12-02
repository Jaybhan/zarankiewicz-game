"""End-to-end: a real (headless) Chrome plays the study against the local server,
and the saved records go through the same loader the analysis uses.

Skipped automatically if Playwright or Google Chrome is not available.
"""
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from zgame.data import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sync_api = pytest.importorskip("playwright.sync_api")
from backend.local_server import make_server  # noqa: E402


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome", headless=True)
        except Exception as err:  # Chrome not installed
            pytest.skip(f"cannot launch Chrome: {err}")
        yield b, p
        b.close()


def serve(tmp_path, fail_first=0):
    out = tmp_path / "records.jsonl"
    server = make_server(0, out, ROOT / "game", fail_first=fail_first, quiet=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, out, f"http://127.0.0.1:{server.server_address[1]}/"


def config_override(**values):
    """Init script that changes entries of the page's ZCONFIG before app.js reads it."""
    return """
        Object.defineProperty(window, 'ZCONFIG', {
            configurable: true,
            set(v) { Object.assign(v, %s);
                     Object.defineProperty(window, 'ZCONFIG', {value: v, writable: true, configurable: true}); },
            get() { return undefined; }
        });
    """ % json.dumps(values)


def new_context(b, options=None, **config):
    """A browser context for a test.

    game/config.js may point at the live study endpoint, so every test context
    (1) overrides the endpoint with the local test server and (2) blocks any
    request that is not to this machine. Test clicks must never reach real data.
    Scripted clicks are instant, so the double-click guard is switched off
    unless a test asks for it. The boards come in the listed order unless a
    test asks for the random order.
    """
    ctx = b.new_context(**(options or {"viewport": {"width": 1100, "height": 800}}))
    ctx.add_init_script(config_override(**{"endpoint": "/api/submit", "clickGuardMs": 0,
                                           "randomizeBoardOrder": False, **config}))
    ctx.route(lambda url: not url.startswith("http://127.0.0.1"), lambda route: route.abort())
    return ctx


def click_cell(page, r, c):
    page.click(f'#board [data-r="{r}"][data-c="{c}"]')


def to_first_round(page, url, quiz=("yes", "no"), name=None, email=None):
    page.goto(url)
    first = page.inner_text("#app")
    assert "How your data may be used" in first and "do not use AI" in first
    assert "at most 5-10 minutes" in first and "stop at any time" in first
    if name:
        page.fill("#name", name)
    if email:
        page.fill("#email", email)
    page.click("#start-btn")
    assert "quick comprehension check" in page.inner_text("#app")
    page.click("#instructions-btn")
    for answer in quiz:
        page.click(f'[data-answer="{answer}"]')
        page.click("#quiz-next")


def rate(page, time_s, fun):
    """Answer the two questions asked before and after the 5x5 and 6x6 rounds."""
    page.click(f'input[name="rate_time"][value="{time_s}"] + span')
    page.click(f'input[name="rate_fun"][value="{fun}"] + span')


def records_of(path):
    return [json.loads(line)["record"] for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("device", [None, "iPhone 13"])
def test_full_study_is_recorded_and_replays(tmp_path, browser, device):
    b, p = browser
    server, out, url = serve(tmp_path)
    ctx = new_context(b, p.devices[device] if device else None, maxMoves=200)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    try:
        to_first_round(page, url + "?src=test", name="  Test Person ", email="test@example.edu")

        assert page.inner_text("#score") == "0" and "Moves left: 200" in page.inner_text("#moves-left")

        # round 1: fill the 4x4 grid (forbidden patterns appear), then clear a diagonal -> 13 points
        for r in range(4):
            for c in range(4):
                click_cell(page, r, c)
        assert page.inner_text("#score") == "0" and "Forbidden pattern" in page.inner_text("#status")
        assert page.locator("#board .cell.bad").count() == 16
        for i in range(3):
            click_cell(page, i, i)
        assert page.inner_text("#score") == "13" and page.locator("#board .cell.bad").count() == 0
        assert "13 squares on" in page.inner_text("#on-count")
        page.click("#done-btn")
        page.click('[data-action="cancel"]')          # changed my mind
        click_cell(page, 3, 3)
        click_cell(page, 3, 3)
        page.click("#done-btn")
        page.click('[data-action="confirm"]')
        assert page.locator('input[name="rate_fun"]').count() == 0  # the 4x4 round has no rating questions
        page.click("#next-btn")

        # before round 2: the two questions must be answered before the round can start
        assert "before round 2" in page.inner_text("#app").lower() and page.is_disabled("#rating-btn")
        page.click('input[name="rate_time"][value="120"] + span')
        assert page.is_disabled("#rating-btn")
        rate(page, 120, 5)
        page.click("#rating-btn")

        # round 2: build one forbidden pattern on the 5x5 grid and submit it anyway -> 0 points
        for r in (0, 2, 4):
            for c in (0, 1, 4):
                click_cell(page, r, c)
        assert page.locator("#board .cell.bad").count() == 9
        page.click("#done-btn")
        page.click('[data-action="confirm"]')
        assert page.is_disabled("#next-btn")           # the same two questions again, after the round
        rate(page, 600, 2)
        page.click("#next-btn")
        rate(page, 300, 4)
        page.click("#rating-btn")

        # round 3: use up every move on the 6x6 grid
        for k in range(200):
            click_cell(page, k % 6, (k // 6) % 6)
        page.wait_for_selector("#next-btn")
        assert page.locator('input[name="rate_time"]').count() == 10
        rate(page, 3600, 3)
        page.click("#next-btn")

        page.fill("#strategy", "filled it, then removed a diagonal")
        page.click('input[name="math"][value="some"] + span')
        page.click("#survey-btn")
        page.wait_for_function("document.getElementById('save-status').textContent.includes('saved')", timeout=15000)
        text = page.inner_text("#app")
        assert "13" in text and "26" in text and "Zarankiewicz" in text
        session_id = page.evaluate("window.__zgame.sessionId")
        assert errors == []
    finally:
        ctx.close()
        server.shutdown()

    recs = [r for r in records_of(out) if r["session_id"] == session_id]
    assert [r["kind"] for r in recs] == ["start", "quiz", "game", "survey", "game", "survey", "survey", "game",
                                         "survey", "survey"]
    start, quiz, g1, pre5, g2, post5, pre6, g3, post6, survey = recs
    asked = [(r["part"], r["phase"], r["game_index"], r["m"], r["time_s"], r["fun"]) for r in (pre5, post5, pre6, post6)]
    assert asked == [("round_rating", "before", 1, 5, 120, 5), ("round_rating", "after", 1, 5, 600, 2),
                     ("round_rating", "before", 2, 6, 300, 4), ("round_rating", "after", 2, 6, 3600, 3)]
    assert all(r["rt_ms"] >= 0 for r in (pre5, post5, pre6, post6)) and survey["part"] == "closing"
    assert "consent" not in start and start["name"] == "Test Person" and start["email"] == "test@example.edu"
    assert start["src"] == "test" and start["boards"] == [[4, 4], [5, 5], [6, 6]] and start["max_moves"] == [200, 200, 200]
    assert start["device"]["touch"] == (device is not None) and start["repeat"] is False
    assert [i["correct"] for i in quiz["items"]] == [True, True]
    assert g1["final_score"] == 13 and g1["n_moves"] == 21 and g1["end_reason"] == "submit"
    assert [e[0] for e in g1["events"]] == ["done_open", "done_cancel", "done_open"]
    assert all(a[2] <= b[2] for a, b in zip(g1["moves"], g1["moves"][1:]))  # timestamps never go backwards
    assert g2["final_score"] == 0 and g2["final_board"] == "11001/00000/11001/00000/11001"
    assert g3["end_reason"] == "out_of_moves" and g3["n_moves"] == 200
    assert survey["math_background"] == "some" and survey["seen_before"] is None

    # times: one session clock on every record, and a timeline of every screen
    assert all(isinstance(r["t_ms"], int) for r in recs) and [r["t_ms"] for r in recs] == sorted(r["t_ms"] for r in recs)
    assert 0 <= start["intro_ms"] <= start["t_ms"] and start["randomized"] is False
    assert all(i["rt_ms"] >= 0 and i["read_ms"] >= 0 for i in quiz["items"])
    assert [e[0] for e in quiz["timeline"]] == ["intro", "instructions", "quiz_1", "quiz_1_answer", "quiz_2", "quiz_2_answer"]
    for g in (g1, g2, g3):
        assert g["order"] == ["4x4", "5x5", "6x6"] and g["timeline"][-1] == [f"round_{g['m']}x{g['n']}", g["t0_ms"]]
        assert g["t0_ms"] + g["t_end_ms"] <= g["t_ms"] + 2 and g["moves"][0][2] >= 0  # move times count from t0_ms
    for r in (pre5, post5, pre6, post6):
        assert 0 <= r["time_rt_ms"] <= r["rt_ms"] and 0 <= r["fun_rt_ms"] <= r["rt_ms"]
    labels = [e[0] for e in survey["timeline"]]
    assert labels == ["intro", "instructions", "quiz_1", "quiz_1_answer", "quiz_2", "quiz_2_answer",
                      "round_4x4", "round_done_4x4",
                      "rating_before_5x5", "rating_before_5x5_answer", "round_5x5", "round_done_5x5", "rating_after_5x5_answer",
                      "rating_before_6x6", "rating_before_6x6_answer", "round_6x6", "round_done_6x6", "rating_after_6x6_answer",
                      "survey", "survey_answer"]
    stamps = [e[1] for e in survey["timeline"]]
    assert stamps == sorted(stamps) and survey["rt_ms"] == stamps[-1] - stamps[-2]

    ds = load_dataset(out)
    games = ds.games[ds.games["session_id"] == session_id]
    assert len(games) == 3 and games["replay_ok"].all() and games["complete"].all()
    assert games["pre_time_s"].fillna(-1).tolist() == [-1, 120, 300] and games["post_time_s"].fillna(-1).tolist() == [-1, 600, 3600]
    assert games["pre_fun"].fillna(-1).tolist() == [-1, 5, 4] and games["post_fun"].fillna(-1).tolist() == [-1, 2, 3]
    assert ds.sessions.set_index("session_id").loc[session_id, "math_background"] == "some"  # closing answers still found
    assert ds.sessions.set_index("session_id").loc[session_id, "name"] == "Test Person"
    assert ds.sessions.set_index("session_id").loc[session_id, "email"] == "test@example.edu"
    assert games["final_score"].tolist() == [13, 0, g3["final_score"]]
    assert games["position"].tolist() == [1, 2, 3] and (games["first_move_s"] >= 0).all() and (games["hidden_s"] == 0).all()
    assert np.allclose(games["started_at_s"], [g["t0_ms"] / 1000 for g in (g1, g2, g3)])
    assert games["pre_rating_rt_s"].notna().tolist() == [False, True, True]
    row = ds.sessions.set_index("session_id").loc[session_id]
    assert row["board_order"] == "4x4 5x5 6x6" and bool(row["order_randomized"]) is False and row["app"] == "1.1.0"
    assert row["intro_s"] >= 0 and row["instructions_s"] >= 0 and row["quiz_s"] >= 0 and row["survey_s"] >= 0
    assert row["total_s"] >= row["rounds_s"] > 0


def test_board_order_is_random_and_recorded_and_any_order_plays_through(tmp_path, browser):
    b, _ = browser
    server, out, url = serve(tmp_path)
    orders, played = {}, None
    try:
        for attempt in range(14):
            ctx = new_context(b, randomizeBoardOrder=True)
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            page.click("#start-btn")
            sid = page.evaluate("window.__zgame.sessionId")
            page.wait_for_function("window.__zgame.stats().confirmed >= 1", timeout=15000)
            start = next(r for r in records_of(out) if r["session_id"] == sid and r["kind"] == "start")
            order = [f"{m}x{n}" for m, n in start["boards"]]
            assert sorted(order) == ["4x4", "5x5", "6x6"] and start["randomized"] is True
            orders[sid] = order
            if played is None and order[0] != "4x4":  # play one session that does not start with the smallest board
                played = sid
                page.click("#instructions-btn")
                for answer in ("yes", "no"):
                    page.click(f'[data-answer="{answer}"]')
                    page.click("#quiz-next")
                for i, name in enumerate(order):
                    size = int(name[0])
                    if name != "4x4":  # the two larger boards ask their questions first, wherever they come
                        assert f"before round {i + 1}" in page.inner_text("#app").lower()
                        rate(page, 60, 4)
                        page.click("#rating-btn")
                    assert f"Round {i + 1} of 3" in page.inner_text("#app") and page.locator("#board .cell").count() == size * size
                    for k in range(size):
                        click_cell(page, k, k)
                    page.click("#done-btn")
                    page.click('[data-action="confirm"]')
                    if name != "4x4":
                        rate(page, 300, 6)
                    page.click("#next-btn")
                page.click("#survey-btn")
                page.wait_for_function("document.getElementById('save-status').textContent.includes('saved')", timeout=15000)
                assert errors == []
            ctx.close()
    finally:
        server.shutdown()

    assert len({tuple(o) for o in orders.values()}) >= 3  # 14 draws from 6 equally likely orders
    assert played is not None
    order = orders[played]
    recs = [r for r in records_of(out) if r["session_id"] == played]
    games = [r for r in recs if r["kind"] == "game"]
    assert [f"{g['m']}x{g['n']}" for g in games] == order and [g["game_index"] for g in games] == [0, 1, 2]
    assert all(g["order"] == order and g["final_score"] == g["m"] for g in games)
    ratings = [r for r in recs if r["kind"] == "survey" and r.get("part") == "round_rating"]
    assert sorted((f"{r['m']}x{r['n']}", r["phase"]) for r in ratings) == [("5x5", "after"), ("5x5", "before"), ("6x6", "after"), ("6x6", "before")]
    assert all(order[r["game_index"]] == f"{r['m']}x{r['n']}" for r in ratings)  # a rating points at the round it is about

    ds = load_dataset(out)
    mine = ds.games[ds.games["session_id"] == played].sort_values("position")
    assert mine["board"].tolist() == order and mine["position"].tolist() == [1, 2, 3]
    assert mine.set_index("board")["pre_time_s"].fillna(-1).to_dict() == {"4x4": -1, "5x5": 60, "6x6": 60}
    assert mine.set_index("board")["post_fun"].fillna(-1).to_dict() == {"4x4": -1, "5x5": 6, "6x6": 6}
    assert ds.sessions.set_index("session_id").loc[played, "board_order"] == " ".join(order)


def test_uploads_are_retried_after_a_server_outage_and_partials_are_sent(tmp_path, browser):
    b, _ = browser
    server, out, url = serve(tmp_path, fail_first=2)  # the first two uploads (start, quiz) fail
    ctx = new_context(b)
    page = ctx.new_page()
    try:
        to_first_round(page, url, quiz=("no", "yes"))
        for c in range(3):
            click_cell(page, 0, c)
        # the tab is hidden mid-round: a snapshot of the unfinished round is sent
        page.evaluate("""() => {
            Object.defineProperty(document, 'visibilityState', {value: 'hidden', configurable: true});
            document.dispatchEvent(new Event('visibilitychange'));
            Object.defineProperty(document, 'visibilityState', {value: 'visible', configurable: true});
            document.dispatchEvent(new Event('visibilitychange'));
        }""")
        for r, c in [(1, 1), (1, 2), (2, 0)]:
            click_cell(page, r, c)
        page.click("#done-btn")
        page.click('[data-action="confirm"]')
        page.wait_for_function("window.__zgame.pending() === 0", timeout=30000)
        session_id = page.evaluate("window.__zgame.sessionId")
        assert page.evaluate("window.__zgame.stats()") == {"confirmed": 3, "unconfirmed": 0, "rejected": 0, "unsent": 0}
        # a later visit from the same device reports how much had been played before
        again = ctx.new_page()
        again.goto(url)
        assert "played before" in again.inner_text("#app")
        again.click("#start-btn")
        again.wait_for_function("window.__zgame.pending() === 0", timeout=30000)
        second_id = again.evaluate("window.__zgame.sessionId")
    finally:
        ctx.close()
        server.shutdown()

    arrived = [r for r in records_of(out) if r["session_id"] == session_id]
    recs = list({r["record_id"]: r for r in arrived}.values())
    # nothing was lost to the outage. The two records that failed at first arrive twice (once in
    # the hand-off made when the tab was hidden, once by the normal retry), under the same ids.
    assert sorted(r["kind"] for r in recs) == ["game", "partial", "quiz", "start"]
    assert len(arrived) == 6 and all(a == b for r in recs for a in arrived for b in [r] if a["record_id"] == r["record_id"])
    partial = next(r for r in recs if r["kind"] == "partial")
    game = next(r for r in recs if r["kind"] == "game")
    assert partial["n_moves"] == 3 and partial["end_reason"] == "abandoned"
    assert game["n_moves"] == 6 and [e[0] for e in game["events"]][:2] == ["hidden", "visible"]
    assert [i["correct"] for i in next(r for r in recs if r["kind"] == "quiz")["items"]] == [False, False]

    starts = {r["session_id"]: r for r in records_of(out) if r["kind"] == "start"}
    assert starts[session_id]["prior_moves"] == 0 and starts[session_id]["repeat"] is False
    assert "name" not in starts[session_id] and "email" not in starts[session_id]  # left blank: nothing is stored
    assert starts[second_id]["prior_moves"] == 6 and starts[second_id]["repeat"] is True

    ds = load_dataset(out)  # the finished round wins over its partial snapshot
    row = ds.games[ds.games["session_id"] == session_id].iloc[0]
    assert row["complete"] and row["n_moves"] == 6 and row["final_score"] == 6
    assert ds.sessions.set_index("session_id").loc[second_id, "exclude_reason"] == "repeat"


def test_score_only_condition_hides_the_highlight(tmp_path, browser):
    b, _ = browser
    server, out, url = serve(tmp_path)
    ctx = new_context(b, feedbackConditions=["score_only"], comprehensionCheck=False)
    page = ctx.new_page()
    try:
        page.goto(url)
        page.click("#start-btn")
        page.click("#instructions-btn")  # no quiz in this configuration
        for r in range(3):
            for c in range(3):
                click_cell(page, r, c)
        assert page.inner_text("#score") == "0" and "Forbidden pattern" in page.inner_text("#status")
        assert page.locator("#board .cell.bad").count() == 0 and page.locator("#board .cell.on").count() == 9
        assert page.evaluate("window.__zgame.feedback") == "score_only"
    finally:
        ctx.close()
        server.shutdown()


def test_double_clicks_cannot_submit_a_round_or_make_a_move(tmp_path, browser):
    """With the shipped settings, the second click of a double-click never reaches a
    button or square that appeared because of the first."""
    b, _ = browser
    server, out, url = serve(tmp_path)
    # a size where Submit appears under Done; the guard keeps its shipped setting
    ctx = new_context(b, {"viewport": {"width": 1920, "height": 969}}, clickGuardMs=350)
    page = ctx.new_page()
    pause = lambda: page.wait_for_timeout(450)  # noqa: E731  (longer than the 350 ms guard)
    try:
        page.goto(url)
        pause(); page.click("#start-btn")
        pause(); page.click("#instructions-btn")
        for answer in ("yes", "no"):
            pause(); page.click(f'[data-answer="{answer}"]')
            pause(); page.click("#quiz-next")
        pause()
        for c in range(3):
            click_cell(page, 0, c)
        assert "3 squares on" in page.inner_text("#on-count")

        page.dblclick("#done-btn")
        assert page.locator(".modal").count() == 1 and page.locator("#board").count() == 1  # still asking
        assert page.evaluate("document.activeElement.dataset.action") == "cancel"            # Enter would keep playing
        page.keyboard.press("Enter")   # still inside the guard window: ignored, like the stray click
        assert page.locator(".modal").count() == 1
        pause()
        page.keyboard.press("Enter")
        assert page.locator(".modal").count() == 0 and page.locator("#board").count() == 1
        assert "3 squares on" in page.inner_text("#on-count")

        pause(); page.click("#done-btn")
        pause(); page.dblclick('[data-action="confirm"]')
        pause(); page.dblclick("#next-btn")                # "Continue", clicked twice
        pause()
        assert "before round 2" in page.inner_text("#app").lower()  # the stray click answered nothing
        assert page.locator('input[name^="rate_"]:checked').count() == 0 and page.is_disabled("#rating-btn")
        rate(page, 60, 6)
        page.dblclick("#rating-btn")                       # "Start round 2", clicked twice
        pause()
        assert "Round 2 of 3" in page.inner_text("#app") and page.locator("#board .cell.on").count() == 0
        assert page.inner_text("#moves-left") == ""  # shipped setting: no move limit, no counter
        page.wait_for_function("window.__zgame.pending() === 0", timeout=15000)
    finally:
        ctx.close()
        server.shutdown()
    games = [r for r in records_of(out) if r["kind"] == "game"]
    assert len(games) == 1 and games[0]["n_moves"] == 3 and games[0]["max_moves"] is None
    assert [e[0] for e in games[0]["events"]] == ["done_open", "done_cancel", "done_open"]


def cross_origin_endpoint(mode):
    """A stand-in for the Apps Script web app on a different origin.

    ok         stores the record and answers readable JSON (what a healthy deployment does)
    unreadable stores the record but answers without the header that lets the page read it
    broken     stores nothing and answers with an unreadable error page
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    stored = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if mode != "broken":
                payload = json.loads(body)
                stored.extend(payload if isinstance(payload, list) else [payload])
            reply = b"<html>Sorry, unable to open the file at this time.</html>" if mode == "broken" else b'{"ok":true,"n":1}'
            self.send_response(500 if mode == "broken" else 200)
            self.send_header("Content-Type", "text/html" if mode == "broken" else "application/json")
            if mode == "ok":
                self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, stored, f"http://127.0.0.1:{server.server_address[1]}/exec"


@pytest.mark.parametrize("mode", ["ok", "unreadable", "broken"])
def test_results_are_only_called_saved_when_the_server_confirms_them(tmp_path, browser, mode):
    b, _ = browser
    site, _, url = serve(tmp_path)
    endpoint, stored, endpoint_url = cross_origin_endpoint(mode)
    ctx = new_context(b, endpoint=endpoint_url, boards=[{"m": 4, "n": 4}], comprehensionCheck=False)
    page = ctx.new_page()
    try:
        page.goto(url)
        page.click("#start-btn")
        page.click("#instructions-btn")
        for c in range(4):
            click_cell(page, 1, c)
        page.click("#done-btn")
        page.click('[data-action="confirm"]')
        page.click("#next-btn")
        page.click("#survey-btn")
        if mode == "ok":
            page.wait_for_function("window.__zgame.pending() === 0", timeout=15000)
        else:
            # the page cannot read the replies, so nothing may be dropped straight away
            page.wait_for_timeout(1200)
            assert page.evaluate("window.__zgame.pending()") == 3
            assert "saved" not in page.inner_text("#save-status")
            page.wait_for_function("window.__zgame.pending() === 0", timeout=40000)
        stats = page.evaluate("window.__zgame.stats()")
        status = page.inner_text("#save-status")
    finally:
        ctx.close()
        site.shutdown()
        endpoint.shutdown()

    kinds = sorted({r["kind"] for r in stored})
    if mode == "ok":
        assert stats == {"confirmed": 3, "unconfirmed": 0, "rejected": 0, "unsent": 0}
        assert "results are saved" in status
        assert sorted(r["kind"] for r in stored) == ["game", "start", "survey"]  # exactly once each
    else:
        assert stats == {"confirmed": 0, "unconfirmed": 3, "rejected": 0, "unsent": 0}
        assert "saved" not in status and "have been sent" in status  # no claim it cannot back up
        if mode == "unreadable":
            assert kinds == ["game", "start", "survey"]              # the data did arrive ...
            assert len(stored) > 3                                   # ... several times over,
            assert len({r["record_id"] for r in stored}) == 3        # always under the same ids
        else:
            assert stored == []
