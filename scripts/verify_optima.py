"""Solve Z(m, n, 3, 3) exactly for small boards and print the table used in
zgame/optimum.py. Each value is proven optimal by the ILP solver and the
returned board is re-checked with the game's own violation counter.

    python scripts/verify_optima.py --max-m 7 --max-n 8
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zgame.board import board_to_rows, count_violations  # noqa: E402
from zgame.optimum import VERIFIED, solve_optimum  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-m", type=int, default=6)
    ap.add_argument("--max-n", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=600.0)
    args = ap.parse_args()

    ok = True
    print("VERIFIED = {")
    for m in range(3, args.max_m + 1):
        line = []
        for n in range(m, args.max_n + 1):
            t0 = time.time()
            value, board, proven = solve_optimum(m, n, time_limit=args.time_limit)
            dt = time.time() - t0
            assert count_violations(board_to_rows(board)) == 0, "solver returned a violating board"
            assert int(board.sum()) == value
            tag = "" if proven else "  # NOT PROVEN (time limit)"
            line.append(f"({m}, {n}): {value},{tag}")
            known = VERIFIED.get((m, n))
            status = "" if known is None else ("matches table" if known == value else f"TABLE SAYS {known}")
            if known is not None and known != value:
                ok = False
            print(f"    # Z({m},{n}) = {value}  proven={proven}  {dt:.1f}s  {status}", file=sys.stderr)
        print("    " + " ".join(line))
    print("}")
    if not ok:
        print("MISMATCH between solver and VERIFIED table", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
