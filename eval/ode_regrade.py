"""Fix the saved ODE turns after task set 2 (no model calls).

    python -m eval.ode_regrade regrade   # refactor turns again from their saved diffs (~3 h)
    python -m eval.ode_regrade apply     # write the new grades and today's prices to turns.csv

regrade: the live grader had three faults (see run_suite / grade_refactor in ode_tasks.py):
Windows cp1252 in RefactorBench checks, a stale temp copy that failed requests'
test_zipped_paths_extracted, and the 98%-of-old-test-names rule that failed agents for renaming
tests as asked. Each refactor turn's saved diff (logs/ode/<task>/<arm>/turn2.diff) is applied to
the task's base code, checked to rebuild the exact tree the live run graded (turn2.tree), and
graded again. The unchanged code is graded first: its checks must fail and all baseline tests
pass. Results (numbers only) go to eval/results/ode/regrade_tasks2.json.

apply: refactor turn 2 rows get the regrade; every row's cost_usd is recomputed per request from
the gateway logs with today's price table (tokencut/ode/reward.py: GPT cache writes at 1.25x,
new tokens counted as writes). Rows of 5a ran with an older table, and 9 pilot GPT turns had
unpriced side requests; with one table all arms compare fairly. A turn whose logs are missing
keeps its cost.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from eval import ode_tasks as T
from eval.ode_run import ENVS, PRIVATE, RUN_DIR, log_lines, prepare_run_dir
from tokencut.ode import reward as R

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results" / "ode"
TURNS = RESULTS / "turns.csv"
REGRADE = RESULTS / "regrade_tasks2.json"
TASKS2 = ROOT / "eval" / "ode_tasks2.json"


def refactor_rows() -> tuple[dict[str, dict], dict[str, list[str]]]:
    data = json.loads(TASKS2.read_text(encoding="utf-8"))
    return ({t["instance_id"]: t for t in data["tasks"] if t.get("kind") == "refactor"},
            data["baselines"])


def grade_saved(row: dict, arm: str | None, baseline: list[str]) -> dict:
    """Grade the base code (arm None) or the arm's saved turn-2 diff on top of it."""
    env = ENVS[row["env"]]
    prepare_run_dir(env["work"], RUN_DIR, row["base_commit"], env["python"])
    same_tree = None
    if arm:
        base = PRIVATE / row["instance_id"] / arm
        p = subprocess.run(["git", "apply", "--whitespace=nowarn", str(base / "turn2.diff")],
                           cwd=RUN_DIR, capture_output=True, text=True, check=False)
        if p.returncode:
            raise RuntimeError(f"{row['instance_id']}/{arm}: diff does not apply: {p.stderr[:300]}")
        same_tree = T.staged_tree(RUN_DIR) == (base / "turn2.tree").read_text(
            encoding="utf-8").strip()
    res = T.grade_refactor(row, RUN_DIR, env["python"], baseline)
    if not res["suite_passed"]:
        raise RuntimeError(f"{row['instance_id']}/{arm}: the test suite did not run: {res}")
    return {**res, "same_tree_as_run": same_tree}


def regrade() -> int:
    rows, baselines = refactor_rows()
    done = json.loads(REGRADE.read_text(encoding="utf-8")) if REGRADE.exists() else {}
    turns = [r for r in csv.DictReader(TURNS.open(encoding="utf-8"))
             if r["task"] in rows and r["task_type"] == "refactor" and r["status"] == "completed"]
    jobs = [(t, None) for t in rows] + [(r["task"], r["arm"]) for r in turns]
    for task, arm in jobs:
        key = f"{task}|{arm or 'BASE'}"
        if key in done:
            continue
        row = rows[task]
        done[key] = grade_saved(row, arm, baselines[row["env"]])
        REGRADE.write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
        print(key, json.dumps(done[key]), flush=True)
    return 0


def turn_cost(recs: list[dict]) -> tuple[float, int]:
    total, unpriced = 0.0, 0
    for rec in recs:
        usage = rec.get("usage")
        if not usage:
            continue
        model = (rec.get("ode") or {}).get("model_sent") or (rec.get("analysis") or {}).get(
            "model", "")
        try:
            total += R.request_cost(R.model_for(model), R.usage_from_dict(usage))
        except ValueError:
            unpriced += 1
    return total, unpriced


def apply() -> int:
    grades = json.loads(REGRADE.read_text(encoding="utf-8"))
    for key, res in grades.items():
        if key.endswith("|BASE") and (res["solved"] or res["baseline_broken"]):
            raise SystemExit(f"{key}: the unchanged code should fail its checks and break nothing")
        if not key.endswith("|BASE") and not res["same_tree_as_run"]:
            raise SystemExit(f"{key}: the saved diff does not rebuild the graded code")
    with TURNS.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    by_run: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_run.setdefault((r["task"], r["arm"]), []).append(r)
    regraded = repriced = 0
    for (task, arm), turns in by_run.items():
        res = grades.get(f"{task}|{arm}")
        log_dir = PRIVATE / task / arm / "gateway"
        recs = log_lines(log_dir) if log_dir.exists() else None
        pos = 0
        for t in sorted(turns, key=lambda r: int(r["turn"])):
            n = int(t["requests"] or 0)
            if recs is not None:
                cost, unpriced = turn_cost(recs[pos:pos + n])
                t["cost_usd"], t["unpriced_requests"] = round(cost, 6), unpriced
                repriced += 1
            pos += n
            if res and t["task_type"] == "refactor" and t["status"] == "completed":
                t["solved"] = int(res["solved"])
                t["check"] = json.dumps({k: v for k, v in res.items() if k != "solved"})
                regraded += 1
    with TURNS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"regraded {regraded} refactor turns, repriced {repriced} of {len(rows)} turns")
    return 0


def main(argv: list[str] | None = None) -> int:
    cmd = (argv if argv is not None else sys.argv[1:]) or ["apply"]
    return {"regrade": regrade, "apply": apply}[cmd[0]]()


if __name__ == "__main__":
    raise SystemExit(main())
