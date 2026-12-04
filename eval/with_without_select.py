"""Pick the tasks for the with / without TokenCut test (decisions D7, D8, D10, D17, O7).

Choice rule (both types): a random sample without replacement, drawn with a fixed seed, so the
same code and seed always give the same tasks.

  bugfix : SWE-bench Lite tasks from django, matplotlib and scikit-learn that were never used for
           ODE training, step D, trimming tuning (dev), the offline held-out check (test) or the
           live check on sympy 13471 (docs/DATASETS.md §4).
  tests  : SWT-bench Verified tasks (eth-sri/SWT-bench_Verified_bm25_27k_zsb, 433 tasks) that are
           not in any of the lists above and not one of the bugfix tasks selected here.

Usage (no model calls):
    python -m eval.with_without_select bugfix
    python -m eval.with_without_select tests     (needs pandas and pyarrow)
Writes eval/results/with_without/selection_<type>.json (task IDs and the seed only).
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261204  # the decision date, 2026-12-04; recorded in the output file
PER_TYPE = 20
REPOS = ("django/django", "matplotlib/matplotlib", "scikit-learn/scikit-learn")
EXCLUDE_EXTRA = {"sympy__sympy-13471"}  # live check (DATASETS §2.4)
SWT_PARQUET = ROOT / "cache/swt_bench/SWT-bench_Verified_bm25_27k_zsb-test.parquet"


def used_ids() -> set[str]:
    """Every task ID already used for training, tuning, step D or the offline held-out check."""
    used = set(EXCLUDE_EXTRA)
    with (ROOT / "eval/results/ode/turns.csv").open(encoding="utf-8-sig") as f:
        used |= {row["task"] for row in csv.DictReader(f)}
    used |= set((ROOT / "eval/results/stepd/task_list.txt").read_text().split())
    tasks = json.loads((ROOT / "eval/tasks_iter2.json").read_text(encoding="utf-8"))
    used |= set(tasks["dev"]) | set(tasks["test"])
    return used


def bugfix_selection() -> list[str]:
    records = json.loads((ROOT / "cache/swebench_lite_test.json").read_text(encoding="utf-8"))
    used = used_ids()
    ids = sorted(r["instance_id"] for r in records
                 if r["repo"] in REPOS and r["instance_id"] not in used)
    return random.Random(SEED).sample(ids, PER_TYPE)


def tests_selection() -> list[str]:
    import pandas as pd  # imported here: only this type needs it

    df = pd.read_parquet(SWT_PARQUET, columns=["instance_id"])
    used = used_ids() | set(bugfix_selection())
    ids = sorted(i for i in df["instance_id"] if i not in used)
    return random.Random(SEED).sample(ids, PER_TYPE)


def main() -> None:
    kind = sys.argv[1] if len(sys.argv) > 1 else "bugfix"
    if kind not in ("bugfix", "tests"):
        raise SystemExit("usage: python -m eval.with_without_select [bugfix|tests]")
    chosen = bugfix_selection() if kind == "bugfix" else tests_selection()
    out = ROOT / "eval/results/with_without"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"type": kind, "seed": SEED, "per_type": PER_TYPE, "selected": chosen}
    (out / f"selection_{kind}.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                encoding="utf-8")
    print(f"{kind}: selected {len(chosen)} with seed {SEED}")
    for tid in chosen:
        print(" ", tid)


if __name__ == "__main__":
    main()
