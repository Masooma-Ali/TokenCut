"""Find Django replacement tasks (native environments only) for tasks dropped from the test set.

Candidates come from the same pools as the selections (eligible under D23, not used for
ODE / tuning / step D, not already selected), shuffled with the fixed seed. Each candidate is
validated with eval.with_without_validate (fail before / pass after). Stops per type when the
requested number of valid replacements is reached. Writes validation/replacements_<type>.json.

Usage: python -m eval.with_without_replace --bugfix 6 --tests 4
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import urllib.request
from pathlib import Path

import pandas as pd

from eval import with_without_select as sel
from eval.with_without_validate import unwrap, validate

ROOT = Path(__file__).resolve().parent.parent
SWE = Path("C:/Users/pc/tokencut-testenvs/swe")
UPSTREAM = SWE / "upstream"
OUT = ROOT / "eval/results/with_without/validation"
SEED = sel.SEED

CLONE = {"3.2": SWE / "repos/django", "4.0": SWE / "repos/django",
         "4.1": SWE / "repos/django-41", "4.2": SWE / "repos/django-41", "5.0": SWE / "repos/django-50"}
PYTHON = {v: SWE / f"envs/django-{v}/Scripts/python.exe" for v in CLONE}


def selected(kind: str) -> set[str]:
    return set(json.loads((ROOT / f"eval/results/with_without/selection_{kind}.json").read_text(encoding="utf-8"))["selected"])


def upstream_gold(tid: str) -> str:
    """Upstream PR changes under django/ (D28). Downloads the PR diff once."""
    n = tid.split("-")[-1]
    diff = UPSTREAM / f"django-{n}.diff"
    if not diff.exists():
        urllib.request.urlretrieve(f"https://github.com/django/django/pull/{n}.diff", diff)
    text = diff.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^(?=diff --git )", text)
    gold = "".join(b for b in blocks if b.startswith("diff --git a/django/"))
    return gold if gold.endswith("\n") else gold + "\n"


def bugfix_candidates(exclude: set[str]) -> list[dict]:
    records = json.loads((ROOT / "cache/swebench_lite_test.json").read_text(encoding="utf-8"))
    used = sel.used_ids()
    out = []
    for r in records:
        if r["repo"] != "django/django" or r["instance_id"] in used or r["instance_id"] in exclude:
            continue
        if not sel.eligible(r["repo"], r["version"]) or r["version"] not in CLONE:
            continue
        out.append(r)
    out.sort(key=lambda r: r["instance_id"])
    random.Random(SEED).shuffle(out)
    return out


def tests_candidates(exclude: set[str], bugfix_ids: set[str]) -> list[dict]:
    df = pd.read_parquet(sel.SWT_PARQUET)
    used = sel.used_ids() | bugfix_ids
    rows = [r for r in df.to_dict("records")
            if r["repo"] == "django/django" and r["instance_id"] not in used and r["instance_id"] not in exclude
            and sel.eligible(r["repo"], r["version"]) and r["version"] in CLONE]
    rows.sort(key=lambda r: r["instance_id"])
    random.Random(SEED).shuffle(rows)
    return rows


def run(kind: str, need: int, exclude: set[str], bugfix_ids: set[str]) -> list[dict]:
    attempts, valid = [], []
    if kind == "bugfix":
        candidates = bugfix_candidates(exclude)
    else:
        candidates = tests_candidates(exclude, bugfix_ids)
    for c in candidates:
        if len(valid) >= need or len(attempts) >= 40:
            break
        if kind == "bugfix":
            tid, version = c["instance_id"], c["version"]
            task = {"kind": "bugfix", "instance_id": tid, "base_commit": c["base_commit"], "patch": c["patch"],
                    "test_patch": c["test_patch"], "FAIL_TO_PASS": c["FAIL_TO_PASS"]}
        else:
            tid, version = c["instance_id"], c["version"]
            gold = upstream_gold(tid)
            (UPSTREAM / f"gold-{tid}.diff").write_text(gold, encoding="utf-8", newline="\n")
            task = {"kind": "tests", "instance_id": tid, "base_commit": c["base_commit"], "patch": gold,
                    "test_patch": unwrap(c["patch"]), "FAIL_TO_PASS": c["FAIL_TO_PASS"]}
        res = validate(task, CLONE[version], PYTHON[version])
        row = {"task_id": tid, "kind": kind, "version": version, "valid": res["valid"],
               "before_exit": res.get("before_exit"), "after_exit": res.get("after_exit"),
               "error": res.get("error", "")[-200:]}
        attempts.append(row)
        print(kind, tid, version, "VALID" if res["valid"] else "invalid", flush=True)
        if res["valid"]:
            valid.append(tid)
    return attempts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bugfix", type=int, default=6)
    ap.add_argument("--tests", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bugfix_ids = selected("bugfix")
    tests_ids = selected("tests")
    bug_attempts = run("bugfix", a.bugfix, exclude=tests_ids | bugfix_ids, bugfix_ids=bugfix_ids)
    tests_attempts = run("tests", a.tests, exclude=tests_ids | bugfix_ids | {r["task_id"] for r in bug_attempts if r["valid"]},
                         bugfix_ids=bugfix_ids | {r["task_id"] for r in bug_attempts if r["valid"]})
    result = {"bugfix": [r for r in bug_attempts if r["valid"]], "tests": [r for r in tests_attempts if r["valid"]],
              "attempts": bug_attempts + tests_attempts}
    (OUT / "replacements_dropped.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("wrote replacements_dropped.json:", len(result["bugfix"]), "bugfix,", len(result["tests"]), "tests")


if __name__ == "__main__":
    main()
