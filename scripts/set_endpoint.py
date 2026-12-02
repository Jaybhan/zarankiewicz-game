"""Point the game at the place where results should be saved.

    python scripts/set_endpoint.py "https://script.google.com/macros/s/XXXX/exec"
    python scripts/set_endpoint.py --local            # back to the local test server
    python scripts/set_endpoint.py --contact you@example.edu   # contact line on the first screen

It edits game/config.js in place (only the lines it names).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "game" / "config.js"


def set_value(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"^(\s*{key}:\s*)\"(?:[^\"\\]|\\.)*\"(,?\s*)$", re.MULTILINE)
    new, n = pattern.subn(lambda m: f"{m.group(1)}{json.dumps(value)}{m.group(2)}", text)
    if n != 1:
        raise SystemExit(f"could not find exactly one '{key}: \"...\"' line in {CONFIG}")
    return new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", help="web app URL of the Apps Script deployment (ends in /exec)")
    ap.add_argument("--local", action="store_true", help="use the local test server (/api/submit)")
    ap.add_argument("--contact", help="e-mail address shown on the first screen")
    args = ap.parse_args()

    text = CONFIG.read_text(encoding="utf-8")
    if args.local:
        text = set_value(text, "endpoint", "/api/submit")
        print("endpoint -> /api/submit (local test server)")
    elif args.url:
        url = args.url.strip()
        if not url.startswith("https://"):
            raise SystemExit("the endpoint must be an https:// address")
        if "script.google.com" in url and not url.rstrip("/").endswith("/exec"):
            raise SystemExit("use the deployment's 'Web app URL' (it ends in /exec), not the editor or /dev address")
        text = set_value(text, "endpoint", url)
        print(f"endpoint -> {url}")
    elif args.contact is None:
        ap.print_help()
        sys.exit(1)
    if args.contact is not None:
        text = set_value(text, "contactEmail", args.contact.strip())
        print(f"contactEmail -> {args.contact.strip()}")
    CONFIG.write_text(text, encoding="utf-8")
    if args.url:
        print("next: python scripts/check_endpoint.py")


if __name__ == "__main__":
    main()
