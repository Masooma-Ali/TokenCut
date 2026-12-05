"""Fail-before / pass-after validation for pytest-based repos (sympy, sphinx), tests tasks.

Same rule as eval.with_without_validate: test patch applied, FAIL_TO_PASS run must fail; then the
reference fix (upstream PR, non-test files, D28) applied, run must pass.
Test selection: pytest node IDs when FAIL_TO_PASS has them (sphinx); otherwise the test files the
test patch touches (sympy, whose FAIL_TO_PASS are bare function names). Writes
eval/results/with_without/validation/<repo>-<version>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

from eval.with_without_validate import ROOT, SWT, apply, git, unwrap

UP = Path("C:/Users/pc/tokencut-testenvs/swe/upstream")


def test_files(test_patch: str) -> list[str]:
    return sorted({m.group(1) for m in re.finditer(r"^diff --git a/(\S+test\S*\.py) ", test_patch, flags=re.MULTILINE)})


def run_pytest(clone: Path, python: Path, targets: list[str]) -> tuple[int, str]:
    proc = subprocess.run([str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", *targets],
                          cwd=clone, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200, check=False)
    return proc.returncode, "\n".join((proc.stdout + proc.stderr).splitlines()[-4:])


def validate(task: dict, clone: Path, python: Path, ref: str | None = None) -> dict:
    # ref: git ref to check out instead of the task's base SHA (used when the
    # clone is an archive snapshot without the upstream history)
    base = ref or task["base_commit"]
    res = {"task_id": task["instance_id"], "base_commit": task["base_commit"], "checkout": base}
    f2p = json.loads(task["FAIL_TO_PASS"])
    targets = f2p if all("::" in x for x in f2p) else test_files(task["test_patch"])
    res["run_mode"] = "node ids" if all("::" in x for x in f2p) else "test files"
    res["targets"] = targets
    git(clone, "checkout", "-f", "-q", base)
    git(clone, "clean", "-fdq")
    try:
        apply(clone, task["test_patch"], f"{task['instance_id']}-test.diff")
        before, tail_b = run_pytest(clone, python, targets)
        res["before_exit"], res["before_tail"] = before, tail_b
        apply(clone, task["patch"], f"{task['instance_id']}-gold.diff")
        after, tail_a = run_pytest(clone, python, targets)
        res["after_exit"], res["after_tail"] = after, tail_a
    except subprocess.CalledProcessError as e:
        res["error"] = (e.stderr or e.stdout or str(e)).strip()[-400:]
    finally:
        git(clone, "checkout", "-f", "-q", task["base_commit"], check=False)
        git(clone, "clean", "-fdq", check=False)
    res["valid"] = "error" not in res and res.get("before_exit", 0) != 0 and res.get("after_exit") == 0
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--clone", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--ref", default=None, help="git ref to check out instead of the base SHA")
    a = ap.parse_args()
    df = pd.read_parquet(SWT).set_index("instance_id")
    row = df.loc[a.task]
    task = {"instance_id": a.task, "base_commit": row["base_commit"], "FAIL_TO_PASS": row["FAIL_TO_PASS"],
            "test_patch": unwrap(row["patch"]), "patch": (UP / a.gold).read_text(encoding="utf-8")}
    r = validate(task, Path(a.clone), Path(a.python), a.ref)
    print(a.task, "VALID" if r["valid"] else "INVALID", r.get("before_exit"), r.get("after_exit"), r.get("run_mode"), flush=True)
    out = ROOT / "eval/results/with_without/validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.task}.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
