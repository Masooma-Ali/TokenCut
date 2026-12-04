"""Pick the bugfix tasks for the with / without TokenCut test (decision D7, D8, D10, O7).

Pool: SWE-bench Lite tasks from django, matplotlib and scikit-learn that were never used for
ODE training, step D, trimming tuning (dev), the offline held-out benchmark (test) or the live
check on sympy 13471 (docs/DATASETS.md §4). Choice: random sample without replacement, drawn
with a fixed seed so the same code and seed always give the same tasks (O7).

Usage (no model calls, no network):
    python -m eval.with_without_select
Writes eval/results/with_without/selection_bugfix.json (task IDs and the seed only).
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261204  # the decision date, 2026-12-04; recorded in the output file
PER_TYPE = 20
REPOS = ("django/django", "matplotlib/matplotlib", "scikit-learn/scikit-learn")
EXCLUDE_EXTRA = {"sympy__sympy-13471"}  # live check (DATASETS §2.4)


def used_ids() -> set[str]:
    """Every task ID already used for training, tuning, step D or the offline held-out check."""
    used = set(EXCLUDE_EXTRA)
    with (ROOT / "eval/results/ode/turns.csv").open(encoding="utf-8-sig") as f:
        used |= {row["task"] for row in csv.DictReader(f)}
    used |= set((ROOT / "eval/results/stepd/task_list.txt").read_text().split())
    tasks = json.loads((ROOT / "eval/tasks_iter2.json").read_text(encoding="utf-8"))
    used |= set(tasks["dev"]) | set(tasks["test"])
    return used


def pool() -> list[str]:
    records = json.loads((ROOT / "cache/swebench_lite_test.json").read_text(encoding="utf-8"))
    used = used_ids()
    ids = [r["instance_id"] for r in records
           if r["repo"] in REPOS and r["instance_id"] not in used]
    return sorted(ids)


def main() -> None:
    ids = pool()
    chosen = random.Random(SEED).sample(ids, PER_TYPE)
    out = ROOT / "eval/results/with_without"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"type": "bugfix", "seed": SEED, "per_type": PER_TYPE, "repos": list(REPOS),
               "pool_size": len(ids), "selected": chosen}
    (out / "selection_bugfix.json").write_text(json.dumps(payload, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"pool {len(ids)} tasks; selected {len(chosen)} with seed {SEED}")
    for tid in chosen:
        print(" ", tid)


if __name__ == "__main__":
    main()
