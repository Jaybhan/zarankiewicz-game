"""The browser's copy of the rules (game/zlogic.js) and the Google Sheets
receiver (backend/apps_script/Code.gs) are JavaScript; these tests run them
under Node and compare with the Python side."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from zgame.board import board_to_rows, board_to_str, count_ones, count_violations, score, violation_cells
from zgame.data import load_dataset, read_sheet_csv
from zgame.dummy import generate
from zgame.optimum import VERIFIED

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def run_node(script, arg, payload):
    out = subprocess.run([NODE, str(ROOT / "tests" / "js" / script), str(arg)], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_javascript_rules_match_python():
    rng = np.random.default_rng(0)
    boards = []
    for m, n in [(3, 3), (4, 4), (4, 6), (5, 5), (6, 6), (7, 5)]:
        for _ in range(40):
            boards.append((rng.random((m, n)) < rng.uniform(0.3, 0.98)).astype(np.uint8))
    boards += [np.ones((6, 6), dtype=np.uint8), np.zeros((4, 4), dtype=np.uint8)]
    out = run_node("zlogic_cli.js", ROOT / "game" / "zlogic.js", {"boards": [board_to_str(b) for b in boards]})
    assert len(out["results"]) == len(boards)
    for board, js in zip(boards, out["results"]):
        rows = board_to_rows(board)
        assert js["count"] == int(count_violations(rows))
        assert js["ones"] == int(count_ones(rows))
        assert js["score"] == int(score(rows))
        assert js["cells"] == board_to_str(violation_cells(board).astype(int))
        assert js["roundtrip"] == board_to_str(board)
    assert out["applied"] == "000/010/001"


def test_javascript_optimum_table_matches_the_verified_python_table():
    out = run_node("zlogic_cli.js", ROOT / "game" / "zlogic.js", {"boards": []})
    assert out["optima"] == {f"{m}x{n}": v for (m, n), v in VERIFIED.items()}
    assert out["optimum_4_4"] == 13 and out["optimum_6_4"] == VERIFIED[(4, 6)]
    assert out["optimum_2_9"] == 18 and out["optimum_9_9"] is None


def test_apps_script_receiver_stores_records_the_loader_can_read(tmp_path):
    records, _ = generate(n=6, seed=2, messy=False)
    long_one = dict(records[-1], record_id="r_long0001", strategy_text="=SUM(A1) " + "x, \"quoted\"\n" * 9000)
    posts = [json.dumps(r) for r in records] + [
        json.dumps(long_one),                                   # needs several cells
        json.dumps(records[:2]),                                # a JSON array of records is accepted too
        "this is not json",
        json.dumps({"kind": "game", "session_id": "s_ok12", "record_id": "bad id!"}),
        json.dumps({"kind": "evil", "session_id": "s_ok12", "record_id": "r_ok12"}),
        json.dumps({"kind": "ping", "session_id": "=HYPERLINK(1)", "record_id": "r_ok12"}),
        None,                                                   # request without a body
    ]
    out = run_node("apps_script_harness.js", ROOT / "backend" / "apps_script" / "Code.gs", {"posts": posts})
    replies = out["replies"]
    n = len(records)
    assert all(r == {"ok": True, "n": 1} for r in replies[: n + 1])
    assert replies[n + 1] == {"ok": True, "n": 2}
    assert [r["ok"] for r in replies[n + 2:]] == [False] * 5
    assert not any(r.get("retry") for r in replies[n + 2:])  # malformed input is rejected for good, not retried
    assert out["created"] == 1 and out["header"][:5] == ["received_ms", "session_id", "kind", "record_id", "n_chunks"]
    assert out["inserted"] == 0  # the records live on the spreadsheet's first tab, not on an extra one
    assert out["health"] == {"ok": True, "service": "zgame-apps-script", "rows": n + 3}

    sheet = tmp_path / "export.csv"
    sheet.write_text(out["csv"], encoding="utf-8", newline="")
    loaded, problems = read_sheet_csv(sheet)
    assert problems == [] and len(loaded) == n + 3
    strip = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}  # noqa: E731
    assert [strip(r) for r in loaded[:n]] == records
    assert strip(loaded[n]) == long_one  # reassembled from its chunks, quotes and newlines intact
    # no cell could be mistaken for a formula: payload cells all start with the J: marker
    for line in out["csv"].split("\r\n")[1:]:
        assert not line.startswith("=")

    # and the cleaned dataset is identical to loading the same records directly
    direct = tmp_path / "direct.jsonl"
    direct.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    a = load_dataset(sheet).games.drop(columns=["moves", "events", "pid"]).sort_values(["session_id", "game_index"]).reset_index(drop=True)
    b = load_dataset(direct).games.drop(columns=["moves", "events", "pid"]).sort_values(["session_id", "game_index"]).reset_index(drop=True)
    assert a.equals(b)


def test_apps_script_asks_the_browser_to_retry_when_the_sheet_is_busy():
    rec = {"kind": "ping", "session_id": "s_ping01", "record_id": "r_ping01"}
    out = run_node("apps_script_harness.js", ROOT / "backend" / "apps_script" / "Code.gs",
                   {"posts": [json.dumps(rec), json.dumps(rec)], "lockBusyFor": 1})
    assert out["replies"][0] == {"ok": False, "retry": True, "error": "busy"}
    assert out["replies"][1] == {"ok": True, "n": 1}
