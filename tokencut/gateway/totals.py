"""Running totals for the panel that do not depend on the recent-requests window.

Two instances live in a RequestLog: `since_start` (this gateway process) and `all_time`
(read back from the numbers-only JSONL logs at start, then kept up to date). Every number is
a plain sum, so adding one record is O(1) and nothing is ever dropped from the totals.
Numbers only: records already hold no prompts, code or keys.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)

USAGE_FIELDS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")


def _int(value) -> int:
    return int(value) if isinstance(value, int | float) else 0


def _usage_sum(into: Counter, usage) -> None:
    if isinstance(usage, dict):
        for field, value in usage.items():
            into[field] += _int(value)


def _cost(record: dict) -> float | None:
    from tokencut.gateway.panel import cost_usd  # panel imports records: keep this lazy

    return cost_usd(record)


class Totals:
    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.analysed = 0
        self.tokens_total = 0
        self.saved_applied = 0
        self.saved_possible = 0
        self.usage: Counter = Counter()
        self.cost = 0.0
        self.priced = 0
        self.latency_sum, self.latency_n = 0.0, 0
        self.trim_sum, self.trim_n = 0.0, 0
        self.routes: dict[str, dict] = {}
        self.by_kind: Counter = Counter()
        self.by_result: Counter = Counter()
        self.saved_by: Counter = Counter()
        self.cache_events: Counter = Counter()
        self.task_labels: Counter = Counter()
        self.briefed = 0
        self.ode_by_arm: Counter = Counter()
        self.ode_random = 0
        self.first_ts: str | None = None
        self.last_ts: str | None = None
        self._last_cost: float | None = None

    def add(self, record: dict) -> None:
        self.requests += 1
        ts = record.get("ts")
        if isinstance(ts, str) and ts[:2] == "20":
            self.first_ts = min(self.first_ts or ts, ts)
            self.last_ts = max(self.last_ts or ts, ts)
        status = record.get("status")
        if record.get("analysis_error") or record.get("error") or (
                isinstance(status, int) and status >= 400):
            self.errors += 1
        analysis = record.get("analysis") or {}
        trim = analysis.get("trim") or {}
        tokens = _int(analysis.get("tokens_total"))
        saved = _int(trim.get("tokens_saved"))
        if analysis:
            self.analysed += 1
            self.tokens_total += tokens
            for kind, n in (analysis.get("tokens_by_kind") or {}).items():
                self.by_kind[kind] += _int(n)
            for kind, n in (analysis.get("tool_result_tokens") or {}).items():
                self.by_result[kind] += _int(n)
        if trim:
            self.saved_possible += saved
            if record.get("trim_applied"):
                self.saved_applied += saved
            if trim.get("cache_event"):
                self.cache_events[trim["cache_event"]] += 1
            for d in trim.get("details") or []:
                self.saved_by[d["how"]] += _int(d.get("before")) - _int(d.get("after"))
            if isinstance(trim.get("trim_ms"), int | float):
                self.trim_sum += trim["trim_ms"]
                self.trim_n += 1
        task = analysis.get("task") or {}
        if task.get("label"):
            self.task_labels[task["label"]] += 1
        if task.get("briefed"):
            self.briefed += 1
        self._usage_and_cost(record)
        if isinstance(record.get("latency_ms"), int | float):
            self.latency_sum += record["latency_ms"]
            self.latency_n += 1
        route = record.get("route") or record.get("provider") or "unknown"
        entry = self.routes.setdefault(route, {
            "requests": 0, "tokens": 0, "tokens_saved": 0, "cost_usd": 0.0,
            "billed_usage": Counter()})
        entry["requests"] += 1
        entry["tokens"] += tokens
        entry["tokens_saved"] += saved
        _usage_sum(entry["billed_usage"], record.get("usage"))
        entry["cost_usd"] += self._last_cost or 0.0
        choice = (record.get("ode") or {}).get("choice") or {}
        if choice.get("decided") and choice.get("arm"):
            self.ode_by_arm[choice["arm"]] += 1
            self.ode_random += 1 if choice.get("explored") else 0

    def _usage_and_cost(self, record: dict) -> None:
        _usage_sum(self.usage, record.get("usage"))
        try:
            self._last_cost = _cost(record)
        except Exception:  # a price lookup must never stop counting
            log.warning("cost of a request could not be worked out", exc_info=True)
            self._last_cost = None
        if self._last_cost is not None:
            self.cost += self._last_cost
            self.priced += 1

    def load_dir(self, folder: Path) -> int:
        """Add every record of the daily JSONL logs in `folder`; bad lines are skipped."""
        loaded = 0
        for path in sorted(folder.glob("requests-*.jsonl")):
            try:
                with path.open(encoding="utf-8") as f:
                    for line in f:
                        try:
                            record = json.loads(line)
                        except ValueError:
                            continue  # a line cut off when the gateway stopped
                        if isinstance(record, dict) and record.get("ts"):
                            self.add(record)
                            loaded += 1
            except OSError:
                log.warning("could not read log %s", path, exc_info=True)
        return loaded

    def as_dict(self) -> dict:
        def avg(total: float, n: int) -> float | None:
            return round(total / n, 1) if n else None

        return {
            "requests": self.requests, "errors": self.errors, "analysed": self.analysed,
            "first_ts": self.first_ts, "last_ts": self.last_ts,
            "tokens_total": self.tokens_total,
            "tokens_saved_applied": self.saved_applied,
            "tokens_saved_possible": self.saved_possible,
            "billed_usage": {**{f: 0 for f in USAGE_FIELDS}, **self.usage},
            "cost_usd": round(self.cost, 6), "cost_priced_requests": self.priced,
            "latency_ms": {"avg": avg(self.latency_sum, self.latency_n), "n": self.latency_n},
            "trim_ms": {"avg": avg(self.trim_sum, self.trim_n), "n": self.trim_n},
            "by_route": {name: {**e, "billed_usage": dict(e["billed_usage"]),
                                "cost_usd": round(e["cost_usd"], 6)}
                         for name, e in sorted(self.routes.items())},
            "tokens_by_kind": dict(self.by_kind), "tool_result_tokens": dict(self.by_result),
            "saved_by": dict(sorted(self.saved_by.items())),
            "cache_events": dict(sorted(self.cache_events.items())),
            "tasks": {"by_label": dict(sorted(self.task_labels.items())),
                      "briefed": self.briefed},
            "ode_by_arm": dict(sorted(self.ode_by_arm.items())),
            "ode_decisions": sum(self.ode_by_arm.values()), "ode_random_tries": self.ode_random,
        }
