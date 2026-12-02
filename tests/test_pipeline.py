"""The command-line scripts, run the way a person would run them."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    out = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


def test_dummy_data_to_report(tmp_path):
    data, results = tmp_path / "data", tmp_path / "results"
    run(ROOT / "scripts" / "make_dummy_data.py", "--n", 16, "--seed", 11, "--out", data / "dummy.jsonl")
    log = run(ROOT / "scripts" / "run_analysis.py", "--data", data, "--out", results, "--n-sim", 20, "--workers", 1,
              "--llm-cache", tmp_path / "no_llm_cache")
    assert "report written" in log
    report = (results / "report.md").read_text()
    assert "SYNTHETIC DATA" in report and "## 5. How well does each evaluation function play?" in report
    assert "Not run." in report  # no LLM ratings were collected for this dataset
    assert "What people expected, and what they said afterwards" in report
    assert (results / "tables" / "round_ratings.csv").stat().st_size > 50
    summary = json.loads((results / "summary.json").read_text())
    assert summary["synthetic"] is True and summary["participants"] > 8 and summary["cross_validated"]
    assert summary["best_playing_model"] in ("look3", "rollout") and set(summary["mean_score_frac"]) == {"4x4", "5x5", "6x6"}
    for name in ["scores", "model_comparison", "fit_by_situation", "termination", "tournament",
                 "humanlike_vs_performance", "posterior_predictive", "participants", "trajectory"]:
        assert (results / "figures" / f"{name}.png").stat().st_size > 5000
        assert f"figures/{name}.png" in report
    for name in ["model_comparison", "tournament", "end_of_round_summary", "participant_fits", "games", "sessions"]:
        assert (results / "tables" / f"{name}.csv").stat().st_size > 50


def test_analysis_refuses_an_empty_dataset(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "empty.jsonl").write_text(json.dumps({"session_id": "s_1234", "record_id": "r_1", "kind": "start"}) + "\n")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_analysis.py"), "--data", str(tmp_path / "d"),
                          "--out", str(tmp_path / "o")], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode != 0 and "No usable rounds" in (out.stdout + out.stderr)
