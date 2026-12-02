#!/usr/bin/env python3
"""Local test server for the game.

Serves the static files in game/ and accepts results at POST /api/submit, which
it appends to a JSON-lines file (one {"received_at", "record"} object per line).
It speaks the same request/response contract as the Google Apps Script backend
(backend/apps_script/Code.gs), so the browser code is exercised unchanged.

    python backend/local_server.py                 # http://localhost:8000
    python backend/local_server.py --port 8123 --out data/local_test/records.jsonl

Only the Python standard library is used. This server is for testing on your
own machine; it is not hardened for the open internet.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = {"start", "quiz", "game", "partial", "survey", "ping"}
ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,80}$")
MAX_BODY = 200_000


def validate(record) -> str | None:
    """Return an error message, or None if the record is acceptable."""
    if not isinstance(record, dict):
        return "record must be a JSON object"
    if record.get("kind") not in KINDS:
        return "unknown kind"
    for key in ("session_id", "record_id"):
        if not isinstance(record.get(key), str) or not ID_RE.match(record[key]):
            return f"bad {key}"
    return None


class Handler(SimpleHTTPRequestHandler):
    server_version = "ZGameLocal/1.0"

    def __init__(self, *args, out_path: Path, lock: threading.Lock, state: dict, quiet: bool, **kwargs):
        self.out_path, self.lock, self.state, self.quiet = out_path, lock, state, quiet
        super().__init__(*args, **kwargs)

    def log_message(self, fmt, *args):  # noqa: A003
        if not self.quiet:
            super().log_message(fmt, *args)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] == "/api/submit":
            with self.lock:
                rows = sum(1 for _ in self.out_path.open()) if self.out_path.exists() else 0
            self._json(200, {"ok": True, "service": "zgame-local", "rows": rows})
            return
        super().do_GET()

    def do_POST(self):  # noqa: N802
        if self.path.split("?")[0] != "/api/submit":
            self._json(404, {"ok": False, "error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._json(200, {"ok": False, "error": "empty or oversized body"})
            return
        body = self.rfile.read(length)
        with self.lock:
            if self.state["fail_first"] > 0:  # simulate an outage, to test client retries
                self.state["fail_first"] -= 1
                self._json(503, {"ok": False, "retry": True, "error": "simulated outage"})
                return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(200, {"ok": False, "error": "body is not JSON"})
            return
        records = payload if isinstance(payload, list) else [payload]
        for record in records:
            error = validate(record)
            if error:
                self._json(200, {"ok": False, "error": error})
                return
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self.lock:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with self.out_path.open("a", encoding="utf-8") as fh:
                for record in records:
                    fh.write(json.dumps({"received_at": now, "record": record}, separators=(",", ":")) + "\n")
        self._json(200, {"ok": True, "n": len(records)})


def make_server(port: int, out_path: Path, game_dir: Path, fail_first: int = 0, quiet: bool = False,
                host: str = "127.0.0.1") -> ThreadingHTTPServer:
    handler = partial(
        Handler, directory=str(game_dir), out_path=out_path, lock=threading.Lock(),
        state={"fail_first": fail_first}, quiet=quiet,
    )
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to test from a phone on the same Wi-Fi")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "local_test" / "records.jsonl")
    ap.add_argument("--game-dir", type=Path, default=ROOT / "game")
    ap.add_argument("--fail-first", type=int, default=0, help="answer the first N submissions with an error")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    server = make_server(args.port, args.out, args.game_dir, args.fail_first, args.quiet, args.host)
    print(f"Serving {args.game_dir} at http://{args.host}:{args.port}  (results -> {args.out})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
