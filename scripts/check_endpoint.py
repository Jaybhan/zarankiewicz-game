"""Check that the data endpoint in game/config.js really stores what it is sent.

    python scripts/check_endpoint.py            # uses the endpoint in game/config.js
    python scripts/check_endpoint.py <URL>

It sends one harmless "ping" record (ignored by the analysis), expects the
endpoint to confirm it, and checks that the stored row count went up by one.
Run it after deploying the Apps Script and again right before the e-mail goes out.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "game" / "config.js"

HINTS = """
Things to check in the Apps Script deployment:
  - Deploy > Manage deployments: type is "Web app", "Execute as" is Me, "Who has access" is Anyone
  - you copied the Web app URL that ends in /exec (not /dev, not the editor address)
  - after editing Code.gs you published a NEW VERSION of the deployment
  - you ran the setup function once and approved the permissions
"""


def fetch(url: str, body: bytes | None = None) -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, method="POST" if body else "GET",
                                 headers={"Content-Type": "text/plain;charset=utf-8"} if body else {})
    with urllib.request.urlopen(req, timeout=60) as resp:  # follows Google's redirect to the reply
        return resp.status, resp.read().decode("utf-8", "replace")


def as_json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def main() -> None:
    if len(sys.argv) > 1:
        url = sys.argv[1]
    else:
        match = re.search(r'^\s*endpoint:\s*"([^"]*)"', CONFIG.read_text(encoding="utf-8"), re.MULTILINE)
        url = match.group(1) if match else ""
    if not url.startswith("http"):
        raise SystemExit(f"endpoint is {url!r}: that is the local test server setting. "
                         "Run scripts/set_endpoint.py with your Apps Script URL first, or pass a URL.")
    print(f"endpoint: {url}")

    try:
        _, text = fetch(url)
        before = as_json(text)
        if not (before and before.get("ok")):
            raise SystemExit(f"FAILED: health check did not return ok. Reply began: {text[:200]!r}\n{HINTS}")
        print(f"  health check ok ({before.get('service')}), rows stored so far: {before.get('rows')}")

        record = {"v": 1, "kind": "ping", "session_id": "s_check" + uuid.uuid4().hex[:8],
                  "record_id": "r_check" + uuid.uuid4().hex[:8], "client_ts": int(time.time() * 1000)}
        _, text = fetch(url, json.dumps(record).encode())
        reply = as_json(text)
        if not (reply and reply.get("ok")):
            raise SystemExit(f"FAILED: the endpoint did not confirm the test record. Reply began: {text[:200]!r}\n{HINTS}")
        print("  test record accepted")

        _, text = fetch(url)
        after = as_json(text) or {}
    except urllib.error.HTTPError as err:
        raise SystemExit(f"FAILED: HTTP {err.code} from the endpoint.\n{HINTS}")
    except urllib.error.URLError as err:
        raise SystemExit(f"FAILED: could not reach the endpoint ({err.reason}).")

    if isinstance(before.get("rows"), int) and after.get("rows") != before["rows"] + 1:
        raise SystemExit(f"FAILED: row count went from {before.get('rows')} to {after.get('rows')}, expected +1.")
    print(f"  row count is now {after.get('rows')}")
    print("OK: the endpoint stores records. (The test row has kind 'ping'; the analysis ignores it.)")


if __name__ == "__main__":
    main()
