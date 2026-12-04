"""EDA and cleaning for the four with / without TokenCut task types (bugfix, tests, explain, refactor).

Reads the raw cached data and the seeded selections, applies fixed cleaning rules, and writes:
  eval/results/with_without/eda/<type>_clean.csv   one row per selected task (cleaned)
  eval/results/with_without/eda/summary.md         plain-language profile and cleaning log
  eval/results/with_without/eda/summary.json       the same numbers, machine-readable

Usage (no model calls):  python -m eval.with_without_eda
Refactor: RefactorBench raw files are not stored locally; only the selected IDs can be profiled.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEL = ROOT / "eval/results/with_without"
OUT = SEL / "eda"
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def count_changed_lines(patch: str) -> int:
    return sum(1 for ln in patch.splitlines()
               if (ln.startswith("+") or ln.startswith("-"))
               and not ln.startswith("+++") and not ln.startswith("---"))


def count_files(patch: str) -> int:
    return sum(1 for ln in patch.splitlines() if ln.startswith("diff --git "))


def parse_list(value) -> list | None:
    """FAIL_TO_PASS / PASS_TO_PASS come as JSON text; return None if not a valid list."""
    if isinstance(value, list):
        return value
    try:
        out = json.loads(value)
    except (TypeError, ValueError):
        return None
    return out if isinstance(out, list) else None


def clean_frame(rows: list[dict], log: Counter, label: str) -> pd.DataFrame:
    """Shared cleaning for SWE-bench style rows (bugfix and tests)."""
    kept, seen = [], set()
    for r in rows:
        log[f"{label}: rows read"] += 1
        tid = (r.get("instance_id") or "").strip()
        if not tid:
            log[f"{label}: dropped, no instance_id"] += 1
            continue
        if tid in seen:
            log[f"{label}: dropped, duplicate instance_id"] += 1
            continue
        patch = (r.get("patch") or "").strip()
        test_patch = (r.get("test_patch") or "").strip()
        if not patch or not test_patch:
            log[f"{label}: dropped, empty patch or test patch"] += 1
            continue
        f2p = parse_list(r.get("FAIL_TO_PASS"))
        p2p = parse_list(r.get("PASS_TO_PASS"))
        if f2p is None or p2p is None:
            log[f"{label}: dropped, FAIL_TO_PASS/PASS_TO_PASS not valid JSON lists"] += 1
            continue
        if not f2p:
            log[f"{label}: dropped, no FAIL_TO_PASS test"] += 1
            continue
        base = (r.get("base_commit") or "").strip()
        if not HEX40.match(base):
            log[f"{label}: dropped, bad base_commit"] += 1
            continue
        seen.add(tid)
        kept.append({
            "task_id": tid,
            "repo": (r.get("repo") or "").strip(),
            "version": str(r.get("version") or "").strip(),
            "created_at": str(r.get("created_at") or "")[:10],
            "base_commit": base,
            "fail_to_pass_tests": len(f2p),
            "pass_to_pass_tests": len(p2p),
            "patch_files": count_files(patch),
            "patch_changed_lines": count_changed_lines(patch),
            "test_patch_changed_lines": count_changed_lines(test_patch),
            "problem_chars": len((r.get("problem_statement") or "").strip()),
            "difficulty": str(r.get("difficulty") or ""),
        })
        log[f"{label}: kept"] += 1
    return pd.DataFrame(kept)


def bugfix_clean(log: Counter) -> pd.DataFrame:
    sel = json.loads((SEL / "selection_bugfix.json").read_text(encoding="utf-8"))["selected"]
    records = json.loads((ROOT / "cache/swebench_lite_test.json").read_text(encoding="utf-8"))
    chosen = [r for r in records if r.get("instance_id") in set(sel)]
    log["bugfix: selected IDs not found in raw data"] += len(set(sel)) - len(chosen)
    return clean_frame(chosen, log, "bugfix")


def tests_clean(log: Counter) -> pd.DataFrame:
    sel = json.loads((SEL / "selection_tests.json").read_text(encoding="utf-8"))["selected"]
    df = pd.read_parquet(ROOT / "cache/swt_bench/SWT-bench_Verified_bm25_27k_zsb-test.parquet",
                         columns=["instance_id", "repo", "base_commit", "patch", "test_patch",
                                  "problem_statement", "created_at", "version", "FAIL_TO_PASS",
                                  "PASS_TO_PASS", "difficulty"])
    chosen = df[df["instance_id"].isin(set(sel))].to_dict("records")
    log["tests: selected IDs not found in raw data"] += len(set(sel)) - len(chosen)
    # SWT-bench columns are swapped relative to SWE-bench: "patch" is the test patch in <patch>
    # tags, "test_patch" is the reference fix. Map them to the SWE-bench meaning before cleaning.
    for r in chosen:
        r["patch"], r["test_patch"] = r["test_patch"], re.sub(r"^<patch>\n?|</patch>\s*$", "", r["patch"].strip())
    log["tests: columns swapped to SWE-bench meaning (SWT-bench layout)"] += len(chosen)
    return clean_frame(chosen, log, "tests")


def explain_clean(log: Counter) -> pd.DataFrame:
    sel = json.loads((SEL / "selection_explain.json").read_text(encoding="utf-8"))["selected"]
    q = json.load(gzip.open(ROOT / "cache/repoqa-2024-06-23.json.gz", "rt", encoding="utf-8"))
    by_repo = {r["repo"]: r for r in q["python"]}
    kept, seen = [], set()
    for s in sel:
        log["explain: rows read"] += 1
        repo_rec = by_repo.get(s["repo"])
        if repo_rec is None:
            log["explain: dropped, repo not in RepoQA"] += 1
            continue
        needles = repo_rec.get("needles") or []
        idx = s["needle_index"]
        if idx >= len(needles):
            log["explain: dropped, needle index out of range"] += 1
            continue
        n = needles[idx]
        key = (s["repo"], n["name"], n["path"])
        if key in seen:
            log["explain: dropped, duplicate needle"] += 1
            continue
        if n["name"] != s["needle_name"] or n["path"] != s["path"]:
            log["explain: dropped, needle does not match selection file"] += 1
            continue
        seen.add(key)
        start, end = int(n["start_line"]), int(n["end_line"])
        kept.append({
            "task_id": f"{s['repo']}::{n['path']}::{n['name']}",
            "repo": s["repo"],
            "needle_name": n["name"],
            "file_path": n["path"],
            "function_lines": end - start + 1,
            "code_ratio": round(float(n.get("code_ratio") or 0), 4),
            "question_chars": len(n.get("description") or ""),
            "repo_commit": repo_rec.get("commit_sha", "")[:12],
        })
        log["explain: kept"] += 1
    return pd.DataFrame(kept)


def refactor_clean(log: Counter) -> pd.DataFrame:
    sel = json.loads((SEL / "selection_refactor.json").read_text(encoding="utf-8"))["selected"]
    kept, seen = [], set()
    for tid in sel:
        log["refactor: rows read"] += 1
        if tid in seen:
            log["refactor: dropped, duplicate task id"] += 1
            continue
        seen.add(tid)
        m = re.match(r"refactorbench__([a-z]+)-(.+)$", tid)
        if not m:
            log["refactor: dropped, unrecognised id"] += 1
            continue
        kept.append({"task_id": tid, "repo": m.group(1), "change": m.group(2).replace("-", " ")})
        log["refactor: kept"] += 1
    return pd.DataFrame(kept)


def cross_type_overlap(frames: dict[str, pd.DataFrame]) -> int:
    ids = {k: set(v["task_id"]) for k, v in frames.items() if len(v)}
    total = 0
    keys = list(ids)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            total += len(ids[keys[i]] & ids[keys[j]])
    return total


def describe(df: pd.DataFrame, cols: list[str]) -> dict:
    out = {}
    for c in cols:
        if c in df and len(df):
            out[c] = {"median": float(df[c].median()), "min": float(df[c].min()), "max": float(df[c].max())}
    return out


def md_table(rows: list[tuple]) -> str:
    head = "| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n"
    return head + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows[1:])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log: Counter = Counter()
    frames = {
        "bugfix": bugfix_clean(log),
        "tests": tests_clean(log),
        "explain": explain_clean(log),
        "refactor": refactor_clean(log),
    }
    overlap = cross_type_overlap(frames)
    for name, df in frames.items():
        df.to_csv(OUT / f"{name}_clean.csv", index=False, encoding="utf-8")

    stats = {}
    for name in ("bugfix", "tests"):
        df = frames[name]
        stats[name] = {
            "tasks": len(df),
            "repos": df["repo"].value_counts().to_dict(),
            "versions": df["version"].value_counts().to_dict(),
            "created_at_range": [df["created_at"].min(), df["created_at"].max()],
            "numeric": describe(df, ["fail_to_pass_tests", "pass_to_pass_tests", "patch_files",
                                     "patch_changed_lines", "test_patch_changed_lines", "problem_chars"]),
        }
    ex = frames["explain"]
    stats["explain"] = {
        "tasks": len(ex),
        "repos": ex["repo"].value_counts().to_dict(),
        "numeric": describe(ex, ["function_lines", "code_ratio", "question_chars"]),
    }
    rf = frames["refactor"]
    stats["refactor"] = {"tasks": len(rf), "repos": rf["repo"].value_counts().to_dict()}
    stats["cross_type_overlap"] = overlap
    stats["cleaning_log"] = dict(sorted(log.items()))
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2, default=str) + "\n", encoding="utf-8")

    lines = ["# With / without TokenCut: EDA of the four task types (cleaned)", ""]
    lines += ["## Cleaning log", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(log.items())]
    lines += ["", f"- Task IDs shared between types: {overlap}", ""]
    lines += ["## Per type", ""]
    for name in ("bugfix", "tests"):
        s = stats[name]
        lines += [f"### {name} ({s['tasks']} tasks)", "", f"- Repos: {s['repos']}",
                  f"- Versions: {s['versions']}",
                  f"- Created: {s['created_at_range'][0]} to {s['created_at_range'][1]}", ""]
        rows = [("measure", "median", "min", "max")]
        for k, v in s["numeric"].items():
            rows.append((k, round(v["median"], 1), round(v["min"], 1), round(v["max"], 1)))
        lines += [md_table(rows)]
    lines += [f"### explain ({stats['explain']['tasks']} needles)", "",
              f"- Repos: {stats['explain']['repos']}", ""]
    rows = [("measure", "median", "min", "max")]
    for k, v in stats["explain"]["numeric"].items():
        rows.append((k, round(v["median"], 2), round(v["min"], 2), round(v["max"], 2)))
    lines += [md_table(rows)]
    lines += [f"### refactor ({stats['refactor']['tasks']} base tasks)", "",
              f"- Repos: {stats['refactor']['repos']}",
              "- Raw RefactorBench files are not stored locally, so only IDs are profiled.", ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
