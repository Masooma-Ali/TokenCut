"""Replay captured Claude Code sessions through the real gateway code, old vs new R10 prices.

R10 (task masking) masks the previous task's big outputs only if the cache reads saved later
outweigh the one-time cache rewrite. It used one Anthropic price pair for every model and
cache lifetime (read 0.1x, write 1.25x); `history.cache_price_ratios` now takes the model and
the request's cache lifetime (Claude Code asks for the 1-hour cache: writes cost 2x).

Input: the step-D captures of the shadow arm "A" (the agent's real requests, unchanged, with
the billed usage in the session logs). Every session is replayed twice through
`analyse` with a SessionStore (trim mode, moderate, R10 on, nothing else):
  old   cache_price_ratios forced to (0.1, 1.25)
  new   cache_price_ratios as shipped
Cost model (relative, units of the uncached input price): for each request the sent prompt's
common prefix with the previous sent prompt is a cache read (0.1x), the rest is written at the
write price of the request's cache lifetime; a gap longer than the TTL loses the cache. The
model is checked against the billed usage of the same sessions (the "no trimming" row).

    python -m eval.replay_cache_rules --out eval/results/cache_rules
"""

import argparse
import json
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from tokencut.gateway import history
from tokencut.gateway.history import CacheEventConfig
from tokencut.gateway.records import analyse
from tokencut.gateway.session import SessionStore
from tokencut.gateway.trimmer import TrimConfig

READ, WRITE_1H = 0.1, 2.0  # Haiku, Claude Code's 1-hour cache (tokencut/ode/arms.py)
OLD_PRICES = (0.1, 1.25)


def stamp(name: str) -> float:
    return datetime.strptime(name.split("_")[0], "%Y%m%dT%H%M%S%f").replace(tzinfo=UTC).timestamp()


def prompt_of(body: dict) -> str:
    """The cached prefix in the provider's order: tools, system, then the messages."""
    return json.dumps([body.get("tools"), body.get("system"), body.get("messages")],
                      ensure_ascii=False, separators=(",", ":"))


PROXY_FACTOR = 1.5  # the proxy tokenizer undercounts Claude by ~1.5x (CLAUDE.md; 1.57 measured here)


def billed_units(usage: dict | None) -> float:
    """Billed input in units of the uncached input price. Logs from before the 5m / 1h split
    only have `cache_write_tokens`; Claude Code asks for the 1-hour cache, so 2x."""
    if not usage:
        return 0.0
    split = usage.get("cache_write_1h_tokens", 0) + usage.get("cache_write_5m_tokens", 0)
    writes = (WRITE_1H * usage.get("cache_write_1h_tokens", 0)
              + 1.25 * usage.get("cache_write_5m_tokens", 0)) if split else (
        WRITE_1H * usage.get("cache_write_tokens", 0))
    return usage.get("input_tokens", 0) + READ * usage.get("cache_read_tokens", 0) + writes


class Cache:
    """Prompts still cached: a request reads the longest prefix it shares with any prompt sent
    in the last hour (Claude Code interleaves side requests with a different prompt; both
    prefixes stay cached)."""

    def __init__(self) -> None:
        self.sent: list[tuple[float, str]] = []

    def read_fraction(self, ts: float, prompt: str) -> float:
        self.sent = [(t, p) for t, p in self.sent if ts - t <= 3600]
        best = max((len(os.path.commonprefix([p, prompt])) for _, p in self.sent), default=0)
        self.sent.append((ts, prompt))
        return best / max(1, len(prompt))


def replay_session(folder: Path, prices: tuple[float, float] | None) -> dict:
    """One session through the gateway code. prices=None: the shipped price function."""
    original = history.cache_price_ratios
    if prices is not None:
        history.cache_price_ratios = lambda model, ttl: prices
    try:
        store = SessionStore()
        trim = TrimConfig()
        events = CacheEventConfig()
        cache = Cache()
        cost = 0.0
        sent_tokens = base_tokens = masked = removed_by_mask = 0
        event_counts: dict[str, int] = {}
        peak = 0
        for name in sorted(os.listdir(folder)):
            raw = (folder / name).read_bytes()
            ts = stamp(name)
            analysis, new = analyse("anthropic", "v1/messages", raw, trim, (store, events), ts)
            body = json.loads(new if new is not None else raw)
            tokens = analysis["tokens_total"]
            t = analysis.get("trim") or {}
            tokens_sent = tokens - (t.get("tokens_saved", 0) if new is not None else 0)
            peak = max(peak, tokens)
            if t.get("cache_event"):
                event_counts[t["cache_event"]] = event_counts.get(t["cache_event"], 0) + 1
            for d in t.get("details", []) if new is not None else []:
                if d["how"] == "task_masked":
                    masked += 1
                    removed_by_mask += d["before"] - d["after"]
            prompt = prompt_of(body)
            reads = tokens_sent * cache.read_fraction(ts, prompt)
            cost += READ * reads + WRITE_1H * (tokens_sent - reads)
            sent_tokens += tokens_sent
            base_tokens += tokens
        return {"requests": len(os.listdir(folder)), "masked_results": masked,
                "tokens_removed_by_masking": removed_by_mask, "cache_events": event_counts,
                "sent_tokens": round(sent_tokens), "original_tokens": base_tokens,
                "modeled_cost": round(cost), "peak_tokens": peak}
    finally:
        history.cache_price_ratios = original


def baseline(folder: Path) -> float:
    """The unchanged sequence under the same cost model (calibration against the bill)."""
    cache, cost = Cache(), 0.0
    for name in sorted(os.listdir(folder)):
        raw = (folder / name).read_bytes()
        tokens = analyse("anthropic", "v1/messages", raw)[0]["tokens_total"]
        reads = tokens * cache.read_fraction(stamp(name), prompt_of(json.loads(raw)))
        cost += READ * reads + WRITE_1H * (tokens - reads)
    return cost


def billed_of(session: Path) -> float:
    total = 0.0
    for f in sorted((session / "gateway").glob("requests-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            total += billed_units(record.get("usage")) if (record.get("analysis") or {}).get(
                "tokens_total") else 0.0
    return total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("logs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N sessions (smoke test)")
    args = parser.parse_args(argv)
    sessions = sorted(args.root.glob("stepd_p1*/*/A"))
    if args.limit:
        sessions = sessions[: args.limit]
    rows = []
    started = time.perf_counter()
    for s in sessions:
        folder = s / "gateway" / "captures"
        if not folder.is_dir():
            continue
        row = {"session": str(s.relative_to(args.root)), "billed_units": round(billed_of(s)),
               "modeled_no_trim": round(baseline(folder)),
               "old": replay_session(folder, OLD_PRICES), "new": replay_session(folder, None)}
        rows.append(row)
        print(f"{row['session']}: masks old {row['old']['masked_results']} new "
              f"{row['new']['masked_results']}, cost old {row['old']['modeled_cost']} "
              f"new {row['new']['modeled_cost']} (none {row['modeled_no_trim']}, "
              f"billed {row['billed_units']})", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replay.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    ratios = [r["billed_units"] / (PROXY_FACTOR * r["modeled_no_trim"]) for r in rows
              if r["modeled_no_trim"]]
    summary = {"sessions": len(rows), "seconds": round(time.perf_counter() - started),
               "bill_over_model_median": round(statistics.median(ratios), 2) if ratios else None,
               "bill_over_model_min_max": [round(min(ratios), 2), round(max(ratios), 2)] if ratios else None}
    for variant in ("old", "new"):
        summary[variant] = {
            "masked_results": sum(r[variant]["masked_results"] for r in rows),
            "tokens_removed_by_masking": sum(r[variant]["tokens_removed_by_masking"] for r in rows),
            "modeled_cost": sum(r[variant]["modeled_cost"] for r in rows),
            "sessions_with_a_mask": sum(1 for r in rows if r[variant]["masked_results"]),
            "cache_events": {k: sum(r[variant]["cache_events"].get(k, 0) for r in rows)
                             for k in ("model_switch", "cache_expired", "context_full")}}
    summary["modeled_no_trim"] = sum(r["modeled_no_trim"] for r in rows)
    summary["peak_tokens_max"] = max((r["new"]["peak_tokens"] for r in rows), default=0)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
