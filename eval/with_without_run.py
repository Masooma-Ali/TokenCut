"""With/without TokenCut runner: each selected task, once without and once with TokenCut.

For every task and arm:
  1. a clean workspace at the task's starting state (Django clone checked out at the base commit,
     RefactorBench snapshot copied, RepoQA files written out),
  2. Claude Code headless, one session, one typed turn per prompt (the same prompts as ODE),
     the "with" arm through the TokenCut gateway (trim mode, moderate), "without" direct,
  3. grading of the final state:
       bugfix, tests : the task's fail-to-pass tests pass after the task's test patch is applied
       explain       : the answer names the needle's function and file (RepoQA)
       refactor      : eval/with_without_refactor.grade (check files + scoped suite)
  4. one row in eval/results/with_without/runs/runs.csv (numbers only).

Usage:
    python -m eval.with_without_run --dry-run                 # whole pipeline, no model calls
    python -m eval.with_without_run --dry-run --limit 2        # first two tasks only
    python -m eval.with_without_run --spend                   # REAL runs: uses model quota

Real runs need --spend. Without it the script refuses to call Claude Code.
Finished (task, arm) pairs in runs.csv are skipped on restart.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from eval import with_without_refactor as rf
from eval import with_without_validate as wv
from eval.ode_run import (
    _up,
    claude_path,
    last_result,
    log_lines,
    run_until,
    stop,
    stop_leftovers,
    turn_numbers,
)
from eval.ode_tasks import PROMPTS, REFACTOR_PROMPTS
from tokencut import launch, userconfig

ROOT = Path(__file__).resolve().parent.parent
SEL = ROOT / "eval/results/with_without"
RUNS = SEL / "runs"
PRIVATE = ROOT / "logs/with_without"
SWE = Path("C:/Users/pc/tokencut-testenvs/swe")
WORK = SWE / "runs"
ARMS = ("without", "with")
# Run later, both arms together: the three refactor tasks whose "without" run errored (usage
# limit, misread at the time), and the sympy tests task (not yet in the runner).
DEFERRED = {"refactorbench__django-remove-db-models-constants",
            "refactorbench__django-rename-file-move-safe",
            "refactorbench__django-split-parse-apps-and-model-labels"}
MODEL = "sonnet"  # what Claude Code asks for. "without": Sonnet, fixed. "with": ODE's gateway
                  # picks the model and trim level per task (it may swap the request).
EFFORT = "medium"
PORT = 8787
TIMEOUT_S = 45 * 60
# "with" arm: TokenCut in trim mode with ODE choosing at each new typed task (ODE "on": its
# six arms = Haiku, Sonnet, GPT x aggressive, moderate; Opus is left out by default).
# The same A/B-off settings as ODE: no task briefs, no system note.
GATEWAY = {"TOKENCUT_MODE": "trim", "TOKENCUT_TIER": "moderate", "TOKENCUT_ODE": "on",
           "TOKENCUT_PROMPT_BRIEF": "0", "TOKENCUT_SYSTEM_NOTE": "0"}
FIELDS = ["task", "kind", "arm", "solved", "status", "turns_done", "wall_s", "arms_chosen",
          "claude_cost_usd", "claude_input_tokens", "claude_output_tokens", "gateway", "answer",
          "grade_detail", "dry_run", "started"]
CLONE = {"3.2": SWE / "repos/django", "4.0": SWE / "repos/django",
         "4.1": SWE / "repos/django-41", "4.2": SWE / "repos/django-41", "5.0": SWE / "repos/django-50"}
PY = {v: SWE / f"envs/django-{v}/Scripts/python.exe" for v in CLONE}
REFACTOR_PY = SWE / "envs/django-5.0/Scripts/python.exe"
REPOQA = ROOT / "cache/repoqa-2024-06-23.json.gz"
LITE = ROOT / "cache/swebench_lite_test.json"
RB_TASKS = SWE / "upstream/RefactorBench/problems/base_problems/django_refactor"


# ---------- task list ----------

def load_issues() -> dict[str, str]:
    """Issue text for the bugfix and tests tasks (SWE-bench Lite and SWT-bench)."""
    issues = {r["instance_id"]: r["problem_statement"]
              for r in json.loads(LITE.read_text(encoding="utf-8"))}
    swt = pd.read_parquet(wv.SWT)
    issues.update({r["instance_id"]: r["problem_statement"] for r in swt.to_dict("records")})
    return issues


def task_list() -> list[dict]:
    issues = load_issues()
    out = []
    for version, clone in CLONE.items():
        for t in wv.load_tasks("django/django", version):
            t.update(version=version, issue=issues[t["instance_id"]], repo=clone)
            out.append(t)
    needles = json.loads((SEL / "selection_explain.json").read_text(encoding="utf-8"))["selected"]
    with gzip.open(REPOQA, "rt", encoding="utf-8") as f:
        repoqa = {r["repo"]: r for r in json.load(f)["python"]}
    for n in needles:
        repo = repoqa[n["repo"]]
        needle = repo["needles"][n["needle_index"]]
        out.append({"kind": "explain", "instance_id": f"repoqa__{n['repo'].replace('/', '-')}-{n['needle_name']}",
                    "needle_name": needle["name"], "needle_path": needle["path"],
                    "description": needle["description"], "files": repo["content"]})
    refactor = json.loads((SEL / "selection_refactor.json").read_text(encoding="utf-8"))["selected"]
    for slug in refactor:
        task = slug.removeprefix("refactorbench__django-")
        out.append({"kind": "refactor", "instance_id": slug, "slug": task,
                    "issue": (RB_TASKS / f"{task}-task.txt").read_text(encoding="utf-8").strip()})
    return out


# ---------- workspaces ----------

def prepare(task: dict, scratch: Path) -> Path:
    """A clean working copy at the task's starting state. Returns its path."""
    if task["kind"] in ("bugfix", "tests"):
        clone = Path(task["repo"])
        wv.git(clone, "checkout", "-f", "-q", task["base_commit"])
        wv.git(clone, "clean", "-fdq")
        return clone
    if task["kind"] == "refactor":
        work = scratch / "copy"
        shutil.copytree(rf.SNAP, work, dirs_exist_ok=False)
        return work
    work = scratch / "repo"  # explain: the RepoQA files of the repository
    for path, text in task["files"].items():
        dest = work / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8", newline="\n")
    return work


def prompts(task: dict) -> list[str]:
    if task["kind"] == "explain":
        return [("Find the function described here in this repository:\n\n"
                 f"{task['description']}\n\nName the file and the function, and briefly say how "
                 "it works. Do not change any files.")]
    if task["kind"] == "refactor":
        return [p.format(issue=task["issue"], python=str(REFACTOR_PY)) for p in REFACTOR_PROMPTS[:2]]
    return [p.format(issue=task["issue"], python=str(PY[task["version"]])) for p in PROMPTS]


# ---------- gateway and agent ----------

def start_gateway(log_dir: Path) -> tuple[list[subprocess.Popen], dict]:
    """The TokenCut gateway in trim mode (no arm forced). Returns (processes, agent env)."""
    if _up(f"http://127.0.0.1:{PORT}/tokencut/health"):
        raise RuntimeError(f"a gateway is already running on port {PORT}; close it first")
    config = userconfig.load()
    env = {k: v for k, v in os.environ.items() if not k.startswith("TOKENCUT_")
           or k in ("TOKENCUT_HOME", "TOKENCUT_ROUTER_DIR", "TOKENCUT_ROUTER_REPO")}
    started: list[subprocess.Popen] = []
    connector = launch._start_connector(config, env, started)
    genv = userconfig.gateway_env(config, connector, env)
    genv.update(GATEWAY, TOKENCUT_LOG_DIR=str(log_dir), TOKENCUT_PORT=str(PORT))
    genv["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    out = (log_dir.parent / "gateway.out").open("ab")
    started.append(subprocess.Popen([sys.executable, "-m", "tokencut.gateway"], env=genv,
                                    stdout=out, stderr=subprocess.STDOUT))
    health = f"http://127.0.0.1:{PORT}/tokencut/health"
    for _ in range(360):
        if _up(health):
            break
        time.sleep(0.5)
    else:
        stop(started)
        raise RuntimeError("gateway did not start (see gateway.out)")
    with urllib.request.urlopen(health, timeout=5) as r:
        h = json.loads(r.read())
    if h.get("mode") != "trim" or h.get("ode") != "on":
        stop(started)
        raise RuntimeError(f"gateway settings wrong: {h}")
    return started, userconfig.agent_env(config, env)


def run_agent(task: dict, arm: str, work: Path, base: Path, dry: bool) -> tuple[str, int, dict, dict]:
    """Claude Code headless, one session. Returns (status, turns done, last result, gateway numbers)."""
    log_dir = base / "gateway"
    log_dir.mkdir(parents=True, exist_ok=True)
    processes: list[subprocess.Popen] = []
    if dry:
        env = {}
    elif arm == "with":
        processes, env = start_gateway(log_dir)
    else:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_BASE_URL"}
    status, result, done = "completed", {}, 0
    try:
        session, deadline = str(uuid.uuid4()), time.time() + TIMEOUT_S
        for n, prompt in enumerate(prompts(task), 1):
            if dry:
                done = n
                continue
            first = ["--session-id", session] if n == 1 else ["--resume", session]
            cmd = [claude_path(), "-p", prompt, *first, "--model", MODEL, "--effort", EFFORT,
                   "--output-format", "stream-json", "--verbose", "--permission-mode", "auto"]
            transcript = base / f"transcript_turn{n}.jsonl"
            with transcript.open("w", encoding="utf-8") as out:
                if run_until(cmd, work, env, out, deadline) is None:
                    status = "timeout"
                    break
            result, tail = last_result(transcript)
            if result.get("is_error") or not result:
                status = ("usage_limit" if any(w in tail.lower() for w in
                                               ("usage limit", "usage_limit", "limit reached",
                                                "limit_reached", "rate limit", "rate_limit",
                                                "hit your", "429"))
                          else "agent_error")
                break
            done = n
    finally:
        stop(processes)
        if not dry:
            stop_leftovers(None)
    numbers = turn_numbers(log_lines(log_dir)) if arm == "with" else {}
    return status, done, result, numbers


# ---------- grading ----------

def grade(task: dict, work: Path, answer: str) -> tuple[bool, dict]:
    if task["kind"] == "explain":
        # the answer must name the needle's function and its file
        ok = task["needle_name"] in answer and task["needle_path"] in answer
        return ok, {"named_function": task["needle_name"] in answer, "named_file": task["needle_path"] in answer}
    if task["kind"] == "refactor":
        r = rf.grade(task["slug"], work)
        return bool(r["solved"]), r
    # bugfix / tests: revert the agent's edits to the test files, then apply the task's test patch
    files = re.findall(r"^diff --git a/(\S+)", task["test_patch"], flags=re.MULTILINE)
    for f in files:
        wv.git(work, "checkout", task["base_commit"], "--", f, check=False)
        in_base = wv.git(work, "cat-file", "-e", f"{task['base_commit']}:{f}", check=False).returncode == 0
        if not in_base and (work / f).exists():
            (work / f).unlink()  # a test file the agent created; the test patch adds it again
    wv.apply(work, task["test_patch"], f"{task['instance_id']}-grade.diff")
    labels = wv.django_labels(task["FAIL_TO_PASS"])
    code, _ = wv.run_tests(work, PY[task["version"]], labels)
    return code == 0, {"fail_to_pass": len(labels), "exit_code": code}


# ---------- main loop ----------

def done_pairs() -> set[tuple[str, str]]:
    path = RUNS / "runs.csv"
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {(r["task"], r["arm"]) for r in csv.DictReader(f)}


def append(row: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / "runs.csv"
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def run_one(task: dict, arm: str, dry: bool) -> dict:
    base = PRIVATE / task["instance_id"] / arm
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    scratch = WORK / f"{task['instance_id']}-{arm}"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    t0 = time.time()
    work = prepare(task, scratch)
    status, done, result, numbers = run_agent(task, arm, work, base, dry)
    answer = str(result.get("result", ""))
    try:
        solved, detail = grade(task, work, answer) if status == "completed" else (False, {})
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        solved, detail = False, {"grade_error": f"{type(exc).__name__}: {str(exc)[-300:]}"}
    chosen = sorted({rec["ode"]["arm"] for rec in log_lines(base / "gateway")
                     if (rec.get("ode") or {}).get("arm")}) if arm == "with" else ["sonnet-direct"]
    usage = result.get("usage", {}) or {}
    row = {"task": task["instance_id"], "kind": task["kind"], "arm": arm, "solved": int(solved),
           "status": status, "turns_done": done, "wall_s": round(time.time() - t0),
           "claude_cost_usd": result.get("total_cost_usd", ""),
           "claude_input_tokens": usage.get("input_tokens", ""),
           "claude_output_tokens": usage.get("output_tokens", ""),
           "arms_chosen": ";".join(chosen), "gateway": json.dumps(numbers),
           "answer": answer[:600].replace("\n", " "), "grade_detail": json.dumps(detail),
           "dry_run": int(dry), "started": started}
    if not dry:
        append(row)  # dry runs write nothing to the results file
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="pipeline check, no model calls")
    ap.add_argument("--spend", action="store_true", help="real runs: uses model quota")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only")
    ap.add_argument("--kind", default="", help="only this type: bugfix, tests, explain, refactor")
    ap.add_argument("--arm", default="", help="run only this arm: without or with")
    a = ap.parse_args()
    if not a.dry_run and not a.spend:
        sys.exit("refusing to run: real runs need --spend (they use model quota)")
    tasks = [t for t in task_list() if not a.kind or t["kind"] == a.kind]
    if a.limit:
        tasks = tasks[: a.limit]
    skip = done_pairs() if not a.dry_run else set()
    # Phases: every task without TokenCut first, then every task with TokenCut.
    for arm in ARMS:
        if a.arm and arm != a.arm:
            continue
        for task in tasks:
            if task["instance_id"] in DEFERRED:
                continue  # run later: both arms together
            if (task["instance_id"], arm) in skip:
                continue
            row = run_one(task, arm, a.dry_run)
            print(json.dumps({k: row[k] for k in ("task", "arm", "solved", "status", "turns_done")}), flush=True)
            if row["status"] == "usage_limit":
                sys.exit("stopped: usage limit reached; restart later, finished runs are kept")


if __name__ == "__main__":
    main()
