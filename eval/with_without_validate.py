"""Fail-before / pass-after validation for bugfix and tests tasks (Django only so far).

For each task (repo and version given on the command line):
  1. check out the base commit, clean the tree
  2. apply the test patch, run the FAIL_TO_PASS tests  -> expected: FAIL (non-zero exit)
  3. apply the gold patch on top, run them again       -> expected: PASS (exit 0)
A task is valid only if both hold. Writes eval/results/with_without/validation/<repo>-<version>.json.

No model calls. Usage:
  python -m eval.with_without_validate --repo django/django --version 3.2 \
      --clone C:/Users/pc/tokencut-testenvs/swe/repos/django \
      --python C:/Users/pc/tokencut-testenvs/swe/envs/django-3.2/Scripts/python.exe
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEL = ROOT / "eval/results/with_without"
OUT = SEL / "validation"
SCRATCH = Path("C:/Users/pc/AppData/Local/Temp/claude/s/scratchpad/validate")
SWT = ROOT / "cache/swt_bench/SWT-bench_Verified_bm25_27k_zsb-test.parquet"
DJANGO_LABEL = re.compile(r"^(\w+) \(([\w.]+)\)$")


UPSTREAM = Path("C:/Users/pc/tokencut-testenvs/swe/upstream")


def upstream_gold(task_id: str, swt_fix: str) -> str:
    """Reference fix from the upstream PR (django/ files) when a file exists; else the SWT column.

    The SWT-bench reference fix in the parquet does not apply to its base commit (corrupt hunks),
    so for the tests tasks the upstream PR's non-test changes are used instead.
    """
    f = UPSTREAM / f"gold-{task_id}.diff"
    return f.read_text(encoding="utf-8") if f.exists() else swt_fix


def load_tasks(repo: str, version: str) -> list[dict]:
    """Bugfix tasks from SWE-bench Lite and tests tasks from SWT-bench, cleaned by eda rules."""
    tasks = []
    lite = json.loads((ROOT / "cache/swebench_lite_test.json").read_text(encoding="utf-8"))
    # Each type loads only its own selected IDs: SWT-bench shares some IDs with SWE-bench Lite.
    bug_sel = set(json.loads((SEL / "selection_bugfix.json").read_text(encoding="utf-8"))["selected"])
    tests_sel = set(json.loads((SEL / "selection_tests.json").read_text(encoding="utf-8"))["selected"])
    for r in lite:
        if r["instance_id"] in bug_sel and r["repo"] == repo and r["version"] == version:
            tasks.append({"kind": "bugfix", **{k: r[k] for k in ("instance_id", "base_commit", "patch", "test_patch", "FAIL_TO_PASS")}})
    swt = pd.read_parquet(SWT)
    for r in swt.to_dict("records"):
        if r["instance_id"] in tests_sel and r["repo"] == repo and r["version"] == version:
            # SWT-bench columns are swapped relative to SWE-bench: "patch" holds the test patch
            # wrapped in <patch> tags, "test_patch" holds the reference fix.
            tasks.append({"kind": "tests", "instance_id": r["instance_id"], "base_commit": r["base_commit"],
                          "patch": upstream_gold(r["instance_id"], r["test_patch"]), "test_patch": unwrap(r["patch"]),
                          "FAIL_TO_PASS": r["FAIL_TO_PASS"]})
    return sorted(tasks, key=lambda t: t["instance_id"])


def unwrap(text: str) -> str:
    """Remove the <patch> ... </patch> wrapper used in the SWT-bench parquet."""
    body = re.sub(r"^<patch>\n?|</patch>\s*$", "", text.strip())
    return body + chr(10)


def django_labels(f2p_json: str) -> list[str]:
    labels = []
    for item in json.loads(f2p_json):
        m = DJANGO_LABEL.match(item)
        if m:
            name, path = m.group(1), m.group(2)
            # some IDs already end with the test name in the path: do not repeat it
            labels.append(path if path.endswith("." + name) else f"{path}.{name}")
        else:
            labels.append(item)
    return labels


def test_modules(test_patch: str) -> list[str]:
    """Django test modules touched by the test patch, e.g. tests/a/test_b.py -> a.test_b."""
    mods = []
    for m in re.finditer(r"^diff --git a/(tests/\S+?)\.py ", test_patch, flags=re.MULTILINE):
        mods.append(m.group(1)[len("tests/"):].replace("/", "."))
    return sorted(set(mods))


def git(clone: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=clone, capture_output=True, text=True, check=check)


def apply(clone: Path, text: str, name: str) -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / name
    if not text.endswith(chr(10)):
        text += chr(10)  # stored patches lost their final newline; git apply needs it
    p.write_bytes(text.encode("utf-8"))  # bytes: keep LF line endings on Windows
    git(clone, "apply", str(p))


def run_tests(clone: Path, python: Path, labels: list[str]) -> tuple[int, str]:
    proc = subprocess.run([str(python), "tests/runtests.py", "--settings=test_sqlite", "--parallel", "1", *labels],
                          cwd=clone, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900, check=False)
    tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-4:])
    return proc.returncode, tail


def validate(task: dict, clone: Path, python: Path) -> dict:
    result = {"task_id": task["instance_id"], "kind": task["kind"], "base_commit": task["base_commit"]}
    labels = django_labels(task["FAIL_TO_PASS"])
    if any(not DJANGO_LABEL.match(x) for x in json.loads(task["FAIL_TO_PASS"])):
        # docstring-named tests cannot be selected by name: run the modules the test patch touches
        labels = test_modules(task["test_patch"])
        result_note = "module-level run"
    else:
        result_note = "test-level run"
    result["fail_to_pass_labels"] = len(labels)
    result["run_mode"] = result_note
    git(clone, "checkout", "-f", "-q", task["base_commit"])
    git(clone, "clean", "-fdq")
    try:
        apply(clone, task["test_patch"], f"{task['instance_id']}-test.diff")
        code_before, tail_before = run_tests(clone, python, labels)
        result["before_exit"] = code_before
        result["before_tail"] = tail_before
        apply(clone, task["patch"], f"{task['instance_id']}-gold.diff")
        code_after, tail_after = run_tests(clone, python, labels)
        result["after_exit"] = code_after
        result["after_tail"] = tail_after
    except subprocess.CalledProcessError as e:
        result["error"] = (e.stderr or e.stdout or str(e)).strip()[-400:]
    finally:
        git(clone, "checkout", "-f", "-q", task["base_commit"], check=False)
        git(clone, "clean", "-fdq", check=False)
    result["valid"] = ("error" not in result and result.get("before_exit", 0) != 0
                       and result.get("after_exit") == 0)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--clone", required=True)
    ap.add_argument("--python", required=True)
    a = ap.parse_args()
    clone, python = Path(a.clone), Path(a.python)
    tasks = load_tasks(a.repo, a.version)
    results = []
    for t in tasks:
        r = validate(t, clone, python)
        results.append(r)
        print(r["task_id"], "valid" if r["valid"] else "INVALID", r.get("before_exit"), r.get("after_exit"), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.repo.replace('/', '-')}-{a.version}.json"
    (OUT / name).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT / name}: {sum(r['valid'] for r in results)}/{len(results)} valid")


if __name__ == "__main__":
    main()
