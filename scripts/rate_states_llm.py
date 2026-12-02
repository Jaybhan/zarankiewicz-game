"""Collect LLM ratings for the board states in a dataset (the "LLM evaluator").

    python scripts/rate_states_llm.py --data data/raw               # show how many states and the estimated cost
    python scripts/rate_states_llm.py --data data/raw --yes         # rate everything not yet cached
    python scripts/rate_states_llm.py --data data/raw --max-states 300 --yes
    python scripts/rate_states_llm.py --data data/raw --model claude-haiku-5-5 --yes   # about 20x cheaper

One request is made per distinct board state; the reply rates every possible
move plus "stop now". Ratings are cached in data/llm_cache/, so re-running
only pays for states that are new. With --max-states, whole participants are
rated (in random order) until the budget is used, so that the cross-validated
comparison still has complete participants to work with.

Needs ANTHROPIC_API_KEY (or an `ant auth login` profile).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zgame.data import load_dataset  # noqa: E402
from zgame.decisions import build_decisions  # noqa: E402
from zgame.llm import DEFAULT_MODEL, PRICES, THINKING_OFF, LLMRater, RatingCache, estimate_cost, state_key  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(THINKING_OFF))
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "llm_cache")
    ap.add_argument("--max-states", type=int, default=None, help="rate at most this many new states")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yes", action="store_true", help="actually call the API (otherwise only the estimate is printed)")
    args = ap.parse_args()

    ds = load_dataset(args.data)
    dset = build_decisions(ds, features=["score"])  # cheap: we only need the states
    cache = RatingCache(args.model, args.cache_dir)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(dset.n_participants)
    todo, keys, total_keys = [], set(), set()
    for block in dset.blocks:
        for r in block.rows:
            total_keys.add(state_key(r, block.m, block.n))
    for pid in order:
        mine = []
        for block in dset.blocks:
            for r in block.rows[block.pid == pid]:
                key = state_key(r, block.m, block.n)
                if key not in keys and cache.needs_rating(key):
                    keys.add(key)
                    mine.append((r, block.m, block.n))
        if args.max_states is not None and todo and len(todo) + len(mine) > args.max_states:
            break
        todo += mine

    cached = sum(cache.usable(k) for k in total_keys)
    cost = estimate_cost(args.model, len(todo), cache.mean_usage())
    print(f"model: {args.model} (thinking off)   cache: {cache.path}")
    print(f"distinct board states in the data: {len(total_keys)}   already cached: {cached}   to rate now: {len(todo)}")
    if cost is not None:
        print(f"estimated cost of this run: ${cost:.2f}  "
              f"(${PRICES[args.model][0]:g} in / ${PRICES[args.model][1]:g} out per million tokens)")
    if not todo:
        print("nothing to do.")
        return
    if not args.yes:
        print("\nNothing was sent. Add --yes to run it.")
        return

    rater = LLMRater(args.model, cache)

    def progress(done, total):
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total}", flush=True)

    counts = rater.rate_many(todo, workers=args.workers, progress=progress)
    print(f"rated {counts['ok']} states; {counts['failed']} unusable replies; {counts['errors']} request errors; "
          f"{counts['fallback']} answered by a fallback model (kept on file, not used)")
    if counts["errors"] or counts["failed"]:
        print("re-run the same command to retry the states that failed.")


if __name__ == "__main__":
    main()
