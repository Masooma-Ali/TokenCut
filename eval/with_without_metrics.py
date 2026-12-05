"""Per-run numbers for the with / without TokenCut test (numbers only, no prompts or code).

Reads the finished runs in eval/results/with_without/runs/runs.csv and the private logs
(logs/with_without, not committed), and writes eval/results/with_without/runs/per_run_metrics.csv.

  without arm: the 'result' line of each turn's Claude Code transcript. Its usage is per turn.
               total_cost_usd is cumulative over the resumed session, so the last value is kept.
  with arm   : the TokenCut gateway's per-request records (usage, latency, trimming, ODE choice).
               Cost is the gateway's own list-price figure. Claude Code's cost for the same run is
               kept separately as cli_cost_usd: it prices every turn as the requested model
               (Sonnet), so it overstates Haiku and GPT turns.

Usage:  python -m eval.with_without_metrics
"""

from __future__ import annotations

import csv
import glob
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs/with_without"
RUNS = ROOT / "eval/results/with_without/runs"
OUT = RUNS / "per_run_metrics.csv"


def jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def without_metrics(run_dir: Path) -> dict:
    tot = Counter()
    models: Counter = Counter()
    api_ms, cost, turns = 0.0, 0.0, 0
    for path in sorted(run_dir.glob("transcript_turn*.jsonl")):
        for rec in jsonl(path):
            if rec.get("type") != "result":
                continue
            turns += 1
            u = rec.get("usage") or {}
            tot["input"] += u.get("input_tokens", 0) or 0
            tot["cache_read"] += u.get("cache_read_input_tokens", 0) or 0
            tot["cache_write"] += u.get("cache_creation_input_tokens", 0) or 0
            tot["output"] += u.get("output_tokens", 0) or 0
            api_ms += rec.get("duration_api_ms", 0) or 0
            cost = rec.get("total_cost_usd", 0) or 0  # cumulative: keep the last value
            for name in (rec.get("modelUsage") or {}):
                models[name] += 1
    return {"turns": turns, **tot, "api_s": round(api_ms / 1000), "cost": round(cost, 6),
            "models": dict(models)}


def with_metrics(run_dir: Path) -> dict:
    recs: list[dict] = []
    for path in sorted(glob.glob(str(run_dir / "gateway" / "requests-*.jsonl"))):
        recs += jsonl(Path(path))
    tot = Counter()
    lat, overhead = [], []
    models, arms = Counter(), Counter()
    for r in recs:
        u = r.get("usage") or {}
        tot["input"] += u.get("input_tokens", 0) or 0
        tot["cache_read"] += u.get("cache_read_tokens", 0) or 0
        tot["cache_write"] += u.get("cache_write_tokens", 0) or 0
        tot["output"] += u.get("output_tokens", 0) or 0
        if r.get("latency_ms") is not None:
            lat.append(float(r["latency_ms"]))
        choice = (r.get("ode") or {}).get("choice") or {}
        model = choice.get("model_sent") or (r.get("analysis") or {}).get("model")
        if model:
            models[model] += 1
        if choice.get("arm"):
            arms[choice["arm"]] += 1
        analysis = r.get("analysis") or {}
        trim = analysis.get("trim") or {}
        tot["trim_before"] += trim.get("tokens_before", 0) or 0
        tot["trim_saved"] += trim.get("tokens_saved", 0) or 0
        overhead.append(float(analysis.get("analysis_ms", 0) or 0) + float(trim.get("trim_ms", 0) or 0))
    return {"requests": len(recs), **tot, "lat": lat, "overhead": overhead,
            "models": dict(models), "arms": dict(arms)}


def main() -> None:
    rows_in = list(csv.DictReader((RUNS / "runs.csv").open(encoding="utf-8")))
    rows = []
    for r in rows_in:
        run_dir = LOGS / r["task"] / r["arm"]
        base = {"task": r["task"], "kind": r["kind"], "arm": r["arm"], "solved": r["solved"],
                "status": r["status"], "turns": r["turns_done"], "wall_s": r["wall_s"]}
        if r["arm"] == "without":
            w = without_metrics(run_dir)
            base.update({"requests": "", "claude_turns": w["turns"], "input_tokens": w["input"],
                         "cache_read_tokens": w["cache_read"], "cache_write_tokens": w["cache_write"],
                         "output_tokens": w["output"], "cost_usd": w["cost"], "api_s": w["api_s"],
                         "models": json.dumps(w["models"], sort_keys=True), "arms": "sonnet-direct",
                         "median_request_ms": "", "trim_tokens_saved": "", "overhead_median_ms": "",
                         "cli_cost_usd": w["cost"]})
        else:
            w = with_metrics(run_dir)
            gw = json.loads(r["gateway"] or "{}")
            base.update({"requests": w["requests"], "claude_turns": "", "input_tokens": w["input"],
                         "cache_read_tokens": w["cache_read"], "cache_write_tokens": w["cache_write"],
                         "output_tokens": w["output"], "cost_usd": gw.get("cost_usd", ""),
                         "api_s": round(sum(w["lat"]) / 1000), "models": json.dumps(w["models"], sort_keys=True),
                         "arms": json.dumps(w["arms"], sort_keys=True),
                         "median_request_ms": round(statistics.median(w["lat"])) if w["lat"] else "",
                         "trim_tokens_saved": w["trim_saved"],
                         "overhead_median_ms": round(statistics.median(w["overhead"]), 1) if w["overhead"] else "",
                         "cli_cost_usd": r["claude_cost_usd"]})
        rows.append(base)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    print(len(rows), "rows written to", OUT)


if __name__ == "__main__":
    main()
