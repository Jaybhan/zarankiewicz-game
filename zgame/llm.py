"""The LLM evaluator: a non-reasoning language model rates every move from 0 to 1.

One API call per board state returns a rating for each of the m*n moves plus a
rating for stopping. Ratings are cached on disk (data/llm_cache/), so each
state is paid for once and analyses re-run for free.

"Non-reasoning" is enforced through the API: every request switches the
model's thinking off, and models that cannot do that are refused. Sampling
temperature cannot be set on current models, so ratings are single stochastic
samples; the cache is what makes the analysis reproducible.
"""
from __future__ import annotations

import json
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .board import count_ones, count_violations, rows_to_board

DEFAULT_MODEL = "claude-sonnet-5-5"
PROMPT_VERSION = "v1"

# How to switch thinking off, per model. Models missing here cannot run without
# reasoning (Claude Opus 5.5 and the Fable family always think).
THINKING_OFF = {
    "claude-sonnet-5-5": {"type": "between_tools"},
    "claude-haiku-5-5": {"type": "disabled"},
    "claude-opus-5": {"type": "disabled"},
    "claude-opus-4-8": {"type": "disabled"},
    "claude-sonnet-5": {"type": "disabled"},
}
# Models that support server-side refusal fallback (a declined request is re-run
# on a fallback model inside the same call). Answers that come back from a
# different model are stored but never used as ratings.
FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# USD per million tokens (input, output); used only for the cost estimate
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
}

SYSTEM_PROMPT = """You are playing a one-player grid game.

Rules:
- The board is a grid of squares. Each square is ON (1) or OFF (0). The board starts with every square OFF.
- A move toggles one square: OFF becomes ON, or ON becomes OFF.
- A "forbidden pattern" is any choice of 3 rows and 3 columns whose 9 crossing squares are all ON. The rows and columns do not have to be next to each other.
- The score of a board is the number of ON squares, or 0 if the board contains any forbidden pattern.
- The player may stop at any time. The final score is the score of the board when they stop, and the goal is the highest final score.

You will be shown a board. Give a quick, intuitive rating of how good each possible next move is, from 0 (terrible) to 1 (excellent), and of how good it would be to stop now. Answer with the ratings only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "ratings": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "stop": {"type": "number"},
    },
    "required": ["ratings", "stop"],
    "additionalProperties": False,
}


def state_key(rows, m: int, n: int) -> str:
    board = rows_to_board(np.asarray(rows), n)
    return f"{m}x{n}|" + "/".join("".join(str(int(v)) for v in r) for r in board)


def user_prompt(rows, m: int, n: int) -> str:
    board = rows_to_board(np.asarray(rows), n)
    ones, viol = int(count_ones(rows)), int(count_violations(rows))
    grid = "\n".join(" ".join(str(int(v)) for v in r) for r in board)
    return (
        f"Board ({m} rows x {n} columns; rows top to bottom, columns left to right; 1 = ON, 0 = OFF):\n"
        f"{grid}\n\n"
        f"Squares ON: {ones}. Forbidden pattern present: {'yes' if viol else 'no'}. "
        f"Current score: {ones if viol == 0 else 0}.\n\n"
        f'Return JSON with "ratings": a list of {m} lists of {n} numbers, where ratings[r][c] rates the move that '
        f'toggles the square in row r, column c; and "stop": a number rating the option of stopping now.'
    )


def parse_reply(text: str, m: int, n: int):
    """-> (ratings (m, n) in [0, 1], stop) or None if the reply is unusable."""
    try:
        data = json.loads(text)
        ratings = np.array(data["ratings"], dtype=float)
        stop = float(data["stop"])
    except (ValueError, KeyError, TypeError):
        return None
    if ratings.shape != (m, n) or not np.isfinite(ratings).all() or not np.isfinite(stop):
        return None
    return np.clip(ratings, 0.0, 1.0), float(np.clip(stop, 0.0, 1.0))


class RatingCache:
    """Append-only JSON-lines cache of ratings for one (model, prompt version)."""

    def __init__(self, model: str = DEFAULT_MODEL, cache_dir="data/llm_cache"):
        self.model = model
        self.path = Path(cache_dir) / f"{model}__{PROMPT_VERSION}.jsonl"
        self.entries: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                    self.entries[entry["key"]] = entry
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue  # e.g. a last line cut short by an interrupted run

    def __len__(self) -> int:
        return len(self.entries)

    def usable(self, key: str) -> bool:
        """A rating counts only if the requested model itself produced it."""
        entry = self.entries.get(key)
        return bool(entry and entry.get("ratings") is not None and entry.get("served_by", self.model) == self.model)

    def has(self, key: str) -> bool:
        return key in self.entries

    def needs_rating(self, key: str) -> bool:
        """True unless the state has a usable rating or was declined by the model
        (asking again will not change a refusal). Unusable replies are retried."""
        entry = self.entries.get(key)
        return not (self.usable(key) or (entry is not None and entry.get("note") == "refusal"))

    def put(self, entry: dict) -> None:
        with self._lock:
            self.entries[entry["key"]] = entry
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, separators=(",", ":")) + "\n")

    def lookup(self, rows, m: int, n: int):
        """(ratings (S, m*n), stop (S,)) with NaN where no usable rating is cached."""
        rows = np.asarray(rows)
        ratings = np.full((len(rows), m * n), np.nan, dtype=np.float32)
        stop = np.full(len(rows), np.nan, dtype=np.float32)
        for i, r in enumerate(rows):
            key = state_key(r, m, n)
            if self.usable(key):
                entry = self.entries[key]
                ratings[i] = np.asarray(entry["ratings"], dtype=np.float32).reshape(-1)
                stop[i] = entry["stop"]
        return ratings, stop

    def mean_usage(self) -> tuple[float, float] | None:
        used = [(e["in"], e["out"]) for e in self.entries.values() if e.get("in")]
        return (float(np.mean([u[0] for u in used])), float(np.mean([u[1] for u in used]))) if used else None


def pick_rating_cache(cache_dir, model: str | None = None) -> RatingCache:
    """The ratings to use: the named model's, or else whichever model has the most on file."""
    if model:
        return RatingCache(model, cache_dir)
    best = None
    for path in sorted(Path(cache_dir).glob(f"*__{PROMPT_VERSION}.jsonl")):
        cache = RatingCache(path.name[: -len(f"__{PROMPT_VERSION}.jsonl")], cache_dir)
        if len(cache) and (best is None or len(cache) > len(best)):
            best = cache
    return best or RatingCache(DEFAULT_MODEL, cache_dir)


def estimate_cost(model: str, n_states: int, usage: tuple[float, float] | None = None) -> float | None:
    """Rough USD cost of rating n_states boards (None if the model's price is unknown)."""
    if model not in PRICES:
        return None
    tokens_in, tokens_out = usage or (750.0, 170.0)  # measured on 6x6 boards; smaller boards cost a little less
    price_in, price_out = PRICES[model]
    return n_states * (tokens_in * price_in + tokens_out * price_out) / 1e6


class LLMRater:
    """Calls the Claude API to rate board states, with thinking switched off."""

    def __init__(self, model: str = DEFAULT_MODEL, cache: RatingCache | None = None, client=None,
                 effort: str = "low", max_attempts: int = 3):
        if model not in THINKING_OFF:
            raise ValueError(
                f"{model!r} cannot be run without reasoning (or is unknown to this script). "
                f"Models that can: {', '.join(THINKING_OFF)}."
            )
        self.model = model
        self.cache = cache if cache is not None else RatingCache(model)
        self.effort = effort
        self.max_attempts = max_attempts
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=5)
        self.client = client

    def _request(self, rows, m: int, n: int):
        kwargs = dict(
            model=self.model,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            thinking=THINKING_OFF[self.model],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": user_prompt(rows, m, n)}],
        )
        if self.model in FALLBACK_MODELS:
            return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        return self.client.messages.create(**kwargs)

    def rate_one(self, rows, m: int, n: int) -> dict:
        """Rate one board; always returns (and caches) an entry, with ratings=None on failure."""
        key = state_key(rows, m, n)
        entry = {"key": key, "ratings": None, "stop": None, "served_by": self.model, "note": ""}
        for _ in range(self.max_attempts):
            response = self._request(rows, m, n)
            entry["served_by"] = response.model
            entry["in"] = response.usage.input_tokens
            entry["out"] = response.usage.output_tokens
            if response.stop_reason == "refusal":
                entry["note"] = "refusal"
                break  # asking again will not change a policy decline
            text = next((b.text for b in response.content if b.type == "text"), "")
            parsed = parse_reply(text, m, n)
            if parsed is not None:
                entry["ratings"] = np.round(parsed[0], 4).tolist()
                entry["stop"] = round(parsed[1], 4)
                entry["note"] = "" if response.model == self.model else "answered by fallback model"
                break
            entry["note"] = f"unusable reply (stop_reason={response.stop_reason})"
        self.cache.put(entry)
        return entry

    def rate_many(self, states, workers: int = 8, progress=None) -> dict:
        """states: iterable of (rows, m, n). Rates those not yet cached. Returns counts."""
        todo, seen = [], set()
        for rows, m, n in states:
            key = state_key(rows, m, n)
            if key not in seen and self.cache.needs_rating(key):
                seen.add(key)
                todo.append((np.asarray(rows), m, n))
        counts = {"requested": len(todo), "ok": 0, "fallback": 0, "failed": 0, "errors": 0}
        if not todo:
            return counts
        import anthropic

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.rate_one, *s) for s in todo]
            for k, fut in enumerate(as_completed(futures), 1):
                try:
                    entry = fut.result()
                    if entry["ratings"] is None:
                        counts["failed"] += 1
                    elif entry["served_by"] != self.model:
                        counts["fallback"] += 1  # stored, but never used as a rating
                    else:
                        counts["ok"] += 1
                except anthropic.RateLimitError:
                    counts["errors"] += 1  # the SDK already retried with backoff; re-run later to fill the gap
                except anthropic.APIStatusError as err:
                    if err.status_code in (400, 401, 403, 404):
                        raise  # misconfiguration: every remaining call would fail the same way
                    counts["errors"] += 1
                except anthropic.APIConnectionError:
                    counts["errors"] += 1
                if progress:
                    progress(k, len(todo))
        return counts


class MockClient:
    """Offline stand-in for the API client, for tests. Its "ratings" are a noisy
    function of the game score after each move."""

    class _Messages:
        def __init__(self, outer):
            self.outer = outer

        def create(self, **kwargs):
            from types import SimpleNamespace

            self.outer.calls.append(kwargs)
            prompt = kwargs["messages"][0]["content"]
            grid = [list(map(int, line.split())) for line in prompt.split("\n")[1:] if line and line[0] in "01"]
            board = np.array(grid, dtype=np.uint8)
            m, n = board.shape
            from .board import board_to_rows
            from .features import compute_features

            fb = compute_features(board_to_rows(board)[None], m, n, ["score"])
            rng = np.random.default_rng(zlib.crc32(prompt.encode()))
            score = fb.X[0, :, 0]
            ratings = np.clip(score / (m * n) + rng.normal(0, 0.05, size=m * n), 0, 1).reshape(m, n)
            stop = float(np.clip(fb.stay[0, 0] / (m * n), 0, 1))
            text = json.dumps({"ratings": ratings.round(3).tolist(), "stop": round(stop, 3)})
            return SimpleNamespace(
                model=kwargs["model"], stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text=text)],
                usage=SimpleNamespace(input_tokens=500, output_tokens=200),
            )

    def __init__(self):
        self.calls = []
        self.messages = MockClient._Messages(self)
        self.beta = type("Beta", (), {})()
        self.beta.messages = type("BetaMessages", (), {
            "create": lambda _self, betas=None, fallbacks=None, **kw: self.messages.create(**kw)})()
