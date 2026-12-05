"""Grader for the Django RefactorBench tasks in the with/without set.

Adapted from eval/ode_tasks.py (grade_refactor), which ran requests and flask with pytest.
Django's suite is run by its own runner (tests/runtests.py), and the RefactorBench check files
are plain unittest files, so both are run directly here. Same solved rule as ODE:

  solved = every check test passes
           and no baseline test (passing before the agent started) fails or errors now
           and at least as many tests pass as at the baseline.

Scope: the Django test modules that import the module(s) the check reads (for example
django/utils/crypto.py -> tests that import django.utils.crypto). The full Django suite is
too slow to run per task on this laptop.

Usage:
  python -m eval.with_without_refactor baseline <task-id>      # run on the untouched snapshot
  python -m eval.with_without_refactor grade <task-id> <copy>  # grade a working copy after a run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

SWE = Path("C:/Users/pc/tokencut-testenvs/swe")
SNAP = SWE / "upstream/RefactorBench/repositories/django_refactor"
CHECKS = SWE / "upstream/RefactorBench/tests/django_refactor"
PY = SWE / "envs/django-5.0/Scripts/python.exe"
ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "eval/results/with_without/refactor_baseline"

# task slug (after "refactorbench__django-") -> RefactorBench check file name
CHECK_FILE = {
    "add-log-parameter-constant-time-compare": "constant-time-compare.py",
    "add-log-parameter-get-resolver": "get_resolver.py",
    "add-log-parameter-resolve-error-handler": "resolve_error_handler.py",
    "add-none-handling-duration-string": "duration-string.py",
    "combine-utils-dates-dateformat": "dates-dateformat.py",
    "new-converter-to-python-class": "converter-to-python.py",
    "new-path-traversal-exception": "path-traversal.py",
    "new-reference-context-field-class": "reference-context-field.py",
    "new-reference-context-graph-class": "reference-context-graph.py",
    "new-timezone-class": "timezone.py",
    "remove-core-cache-utils": "core-cache-utils.py",
    "remove-db-models-constants": "db-models-constants.py",
    "rename-file-move-safe": "safe-file-move.py",
    "split-parse-apps-and-model-labels": "split-parse-apps-models.py",
}

# Django test packages that need a database this laptop does not have (SQLite only here)
NEEDS_OTHER_DB = {"gis_tests", "postgres_tests", "mysql", "oracle"}

# "test_x (module.Class.test_x) ... ok" (unittest and Django's runner with -v 2)
LINE = re.compile(r"^(\w+) \(([\w.]+)\) \.\.\. (ok|FAIL|ERROR|skipped\b.*)$", re.MULTILINE)
CHECK_PATH = re.compile(r"['\"]\.\./(django/[\w./-]+\.py)['\"]")


def _env(snap: Path) -> dict:
    tmp = tempfile.mkdtemp(prefix="rbtmp")
    return {**os.environ, "PYTHONPATH": str(snap), "PYTHONUTF8": "1",
            "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp}


def _parse(out: str) -> dict[str, str]:
    """{full test id: 'ok' | 'FAIL' | 'ERROR' | 'skipped'}"""
    return {m.group(2): ("skipped" if m.group(3).startswith("skipped") else m.group(3))
            for m in LINE.finditer(out)}


def gold_modules(check_text: str) -> list[str]:
    """Dotted module names the check reads, e.g. django.utils.crypto."""
    paths = sorted(set(CHECK_PATH.findall(check_text)))
    return [p[:-3].replace("/", ".") for p in paths]


def scope_labels(snap: Path, modules: list[str]) -> list[str]:
    """Test modules (dotted labels for runtests.py) that import one of the modules."""
    labels = set()
    tests = snap / "tests"
    for path in tests.rglob("*.py"):
        if "__pycache__" in path.parts or path.name in ("runtests.py", "__init__.py", "test_sqlite.py"):
            continue
        if not (path.name.startswith("test") or path.name == "tests.py"):
            continue  # urls, views, models, settings... are not test modules
        if path.relative_to(tests).parts[0] in NEEDS_OTHER_DB:
            continue  # needs a GIS or other database this laptop does not have (aborts the run)
        text = path.read_text(encoding="utf-8", errors="replace")
        for mod in modules:
            pkg, _, last = mod.rpartition(".")
            if re.search(rf"\b{re.escape(mod)}\b", text) or \
               re.search(rf"from {re.escape(pkg)} import .*\b{re.escape(last)}\b", text):
                labels.add(path.relative_to(tests).with_suffix("").as_posix().replace("/", "."))
                break
    return sorted(labels)


def run_check(copy: Path, check_path: Path) -> dict:
    """Run one RefactorBench check file against a working copy. Checks read ../django/... from
    the tests folder, so they run from there."""
    proc = subprocess.run([str(PY), str(check_path), "-v"], cwd=copy / "tests", env=_env(copy),
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=600, check=False)
    res = _parse(proc.stdout + proc.stderr)
    return {"checks": len(res), "checks_passed": sum(v == "ok" for v in res.values()),
            "ok": bool(res) and all(v == "ok" for v in res.values()), "detail": res}


def run_suite(copy: Path, labels: list[str]) -> dict[str, str]:
    if not labels:
        return {}
    proc = subprocess.run([str(PY), "runtests.py", "--settings=test_sqlite", "--parallel", "1",
                           "-v", "2", *labels], cwd=copy / "tests", env=_env(copy),
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=3600, check=False)
    return _parse(proc.stdout + proc.stderr)


def check_text(slug: str) -> str:
    return (CHECKS / CHECK_FILE[slug]).read_text(encoding="utf-8")


def write_check(slug: str, dest: Path) -> Path:
    path = dest / f"check-{slug}.py"
    path.write_text(check_text(slug), encoding="utf-8")
    return path


def baseline(slug: str) -> dict:
    """Run the check and the scoped suite on the untouched snapshot (the baseline)."""
    text = check_text(slug)
    labels = scope_labels(SNAP, gold_modules(text))
    with tempfile.TemporaryDirectory(dir=str(SWE / "upstream"), prefix="rbcheck") as tmp:
        check_path = write_check(slug, Path(tmp))
        checks = run_check(SNAP, check_path)
    suite = run_suite(SNAP, labels)
    base = {"task": slug, "labels": labels, "checks": checks["checks"],
            "checks_passed": checks["checks_passed"], "check_detail": checks["detail"],
            "suite_passed_at_baseline": sorted(t for t, s in suite.items() if s == "ok"),
            "suite_counts": {s: sum(v == s for v in suite.values()) for s in set(suite.values())}}
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    (BASELINE_DIR / f"{slug}.json").write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    return base


def grade(slug: str, copy: Path) -> dict:
    """Grade a working copy after the agent has run. Uses the saved baseline for the scope."""
    base = json.loads((BASELINE_DIR / f"{slug}.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=str(copy.parent), prefix="rbcheck") as tmp:
        checks = run_check(copy, write_check(slug, Path(tmp)))
    suite = run_suite(copy, base["labels"])
    broken = [t for t in base["suite_passed_at_baseline"] if suite.get(t) in ("FAIL", "ERROR")]
    still = sum(suite.get(t) == "ok" for t in base["suite_passed_at_baseline"])
    passed = sum(v == "ok" for v in suite.values())
    solved = (checks["ok"] and not broken
              and passed >= len(base["suite_passed_at_baseline"]))
    return {"task": slug, "solved": solved, "checks": checks["checks"],
            "checks_passed": checks["checks_passed"], "baseline": len(base["suite_passed_at_baseline"]),
            "baseline_still_pass": still, "baseline_broken": len(broken), "suite_passed": passed}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("slug")
    g = sub.add_parser("grade")
    g.add_argument("slug")
    g.add_argument("copy", type=Path)
    a = ap.parse_args()
    if a.cmd == "baseline":
        r = baseline(a.slug)
    else:
        r = grade(a.slug, a.copy)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
