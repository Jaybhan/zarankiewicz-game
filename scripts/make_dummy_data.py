"""Generate synthetic participants in the web game's raw record format.

    python scripts/make_dummy_data.py                      # 80 dummy sessions -> data/dummy/
    python scripts/make_dummy_data.py --n 200 --seed 7
    python scripts/make_dummy_data.py --post http://localhost:8000/api/submit
                                                           # send them through a running server instead

These are simulated players, not people. Every record is tagged
"synthetic": true and the analysis report says so prominently.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zgame.dummy import generate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=80, help="number of dummy sessions")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "dummy" / "dummy_records.jsonl")
    ap.add_argument("--clean", action="store_true", help="no abandoned rounds, duplicates, repeats or debug sessions")
    ap.add_argument("--post", metavar="URL", help="POST the records to this endpoint instead of writing a file")
    args = ap.parse_args()

    records, agents = generate(n=args.n, seed=args.seed, messy=not args.clean)
    kinds = {}
    for a in agents:
        kinds[a.kind] = kinds.get(a.kind, 0) + 1

    if args.post:
        for rec in records:
            req = urllib.request.Request(args.post, data=json.dumps(rec).encode(),
                                         headers={"Content-Type": "text/plain;charset=utf-8"}, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                reply = json.loads(resp.read().decode())
            if not reply.get("ok"):
                raise SystemExit(f"server rejected a record: {reply}")
        print(f"posted {len(records)} records from {len(agents)} dummy sessions to {args.post}")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with args.out.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps({"received_at": now, "record": rec}, separators=(",", ":")) + "\n")
        print(f"wrote {len(records)} records from {len(agents)} dummy sessions to {args.out}")
    print("generating evaluators:", ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))


if __name__ == "__main__":
    main()
