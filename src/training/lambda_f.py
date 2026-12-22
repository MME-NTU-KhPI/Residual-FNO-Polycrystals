"""The fixed weight of the loss labels-energy-fixed, computed from a labels-energy-adaptive run.

    uv run lambda_f --run outputs/runs/<name>

lambda_F is the mean (`math.fsum`) of the weight `lam` of the gradient-norm rule over the validation rows of the trace (the rows without an `event`) with best_step - 1,500 <= step <= best_step, where best_step is
`best_step` of `summary.json`. The command refuses, and prints why, when the best step is not a validation step of the trace, the trace ends before it, the window reaches step 1,000 or below
(the warm-up of the rule), a validation row is repeated or off the grid of every 100 steps, a step has neither a row nor an event, or a row has no finite `lam`. It prints the value with `repr`.
Exit code 0: done, 1: refused, 2: a file that cannot be read.
"""
import argparse
import json
import math
import sys
from pathlib import Path

BACK, FIRST_OK, EVERY, CAP = 1500, 1000, 100, 100.0


def read_trace(path):
    """(rows, events, last): the validation rows by step, the steps that hold an event, and the last step of the trace."""
    rows, events, last = {}, set(), 0
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            last = max(last, row["step"])
            if "event" in row:
                events.add(row["step"])
            else:
                rows.setdefault(row["step"], []).append(row.get("lam"))
    return rows, events, last


def lambda_f(trace, best):
    """(value, steps, capped) of the window (capped: the steps whose row has lam at the cap), or the text of the reason for a refusal as a str."""
    rows, events, last = read_trace(trace)
    lo = best - BACK
    if last < best:
        return f"the trace ends at step {last}, before best_step {best}"
    if best not in rows:
        return f"best_step {best} is not a validation step of the trace"
    if lo <= FIRST_OK:
        return f"the window of steps {lo} to {best} reaches step {FIRST_OK} or below (the warm-up of the gradient-norm rule)"
    window = {s: r for s, r in rows.items() if lo <= s <= best}
    grid = list(range(lo, best + 1, EVERY))
    repeated = sorted(s for s, r in window.items() if len(r) > 1)
    off_grid = sorted(set(window) - set(grid))
    unexplained = [s for s in grid if s not in window and s not in events]
    for steps, why in ((repeated, "validation rows repeated at steps"), (off_grid, f"validation rows off the grid of every {EVERY} steps from {lo}: steps"), (unexplained, "no row and no event at steps")):
        if steps:
            return f"{why} {steps}"
    steps = sorted(window)
    bad = [s for s in steps if not (isinstance(window[s][0], (int, float)) and math.isfinite(window[s][0]))]
    if bad:
        return f"no finite lam at step {bad[0]}"
    return math.fsum(window[s][0] for s in steps) / len(steps), steps, [s for s in steps if window[s][0] >= CAP]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the folder of a labels-energy-adaptive run, with trace.jsonl and summary.json")
    a = ap.parse_args(argv)
    run = Path(a.run)
    try:
        best = json.loads((run / "summary.json").read_text())["best_step"]
        result = lambda_f(run / "trace.jsonl", best)
    except (OSError, ValueError, KeyError) as e:
        print(f"lambda_f: cannot read {run}: {e!r}", file=sys.stderr)
        return 2
    if isinstance(result, str):
        print(f"lambda_f refused: {result}")
        return 1
    value, steps, capped = result
    print(f"lambda_f {value!r}")
    print(f"rows {len(steps)}, steps {steps[0]} to {steps[-1]} (best_step {best}); the cap {CAP:g} was reached at a validation row: {'yes, at steps ' + str(capped) if capped else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
