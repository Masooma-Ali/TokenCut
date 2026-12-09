"""Panel totals that do not depend on the 1,000-request window: counted since the gateway
started and, read back from the numbers-only logs, over all time (persistent)."""

# [TEST GUIDE] Panel totals since start and all time, read back from the numbers-only logs [#39].
#  Proves: shadow savings count as "possible", trim savings as "applied"; totals survive a
#  gateway restart.
#  How to read a run: `pytest -q tests/test_totals.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

import json

import httpx2
from fastapi.testclient import TestClient

from tests.test_gateway_app import REQUEST, FakeProvider
from tokencut.gateway.app import GatewayConfig, create_app
from tokencut.gateway.records import RequestLog
from tokencut.gateway.totals import Totals


def _record(ts="2026-11-29T10:00:00.000+00:00", route="claude", tokens=1000, saved=300,
            applied=True, usage=None, latency=100.0, trim_ms=5.0, model="claude-haiku-5-5",
            how="command_output", event=None, label=None, arm=None, status=200):
    record = {
        "ts": ts, "provider": "anthropic", "route": route, "status": status,
        "latency_ms": latency, "trim_applied": applied,
        "usage": usage if usage is not None else {
            "input_tokens": 10, "cache_read_tokens": 500, "cache_write_tokens": 20,
            "output_tokens": 7},
        "analysis": {
            "model": model, "tokens_total": tokens,
            "tokens_by_kind": {"system": 100, "tool_result": tokens - 100},
            "tool_result_tokens": {"command_output": tokens - 100},
            "trim": {"tokens_saved": saved, "trim_ms": trim_ms, "cache_event": event,
                     "segments_trimmed": 1,
                     "details": [{"how": how, "before": saved + 50, "after": 50}]},
            "task": {"label": label, "briefed": bool(label)} if label else None,
        },
    }
    if arm:
        record["ode"] = {"choice": {"decided": True, "arm": arm, "explored": 0}}
    return record


def test_totals_sum_what_the_summary_sums():
    t = Totals()
    t.add(_record(tokens=1000, saved=300))
    t.add(_record(tokens=2000, saved=500, route="gpt", model="gpt-6.1-sol", how="code"))
    d = t.as_dict()
    assert d["requests"] == 2 and d["tokens_total"] == 3000
    assert d["tokens_saved_applied"] == 800
    assert d["billed_usage"]["cache_read_tokens"] == 1000
    assert d["billed_usage"]["output_tokens"] == 14
    assert d["by_route"]["claude"]["requests"] == 1 and d["by_route"]["gpt"]["tokens"] == 2000
    assert d["saved_by"] == {"code": 500, "command_output": 300}
    assert d["tokens_by_kind"]["tool_result"] == 900 + 1900
    assert d["latency_ms"]["avg"] == 100.0 and d["trim_ms"]["avg"] == 5.0


def test_shadow_records_count_as_possible_not_applied():
    t = Totals()
    t.add(_record(saved=400, applied=False))
    d = t.as_dict()
    assert d["tokens_saved_applied"] == 0 and d["tokens_saved_possible"] == 400


def test_requests_without_analysis_or_usage_do_not_break_it():
    t = Totals()
    t.add({"ts": "2026-11-29T10:00:00.000+00:00", "provider": "anthropic", "status": 200,
           "analysis": None, "usage": None, "latency_ms": 12.0})
    t.add({"ts": "x", "provider": "gemini", "analysis_error": "ValueError: bad"})
    d = t.as_dict()
    assert d["requests"] == 2 and d["errors"] == 1 and d["tokens_total"] == 0


def test_cache_events_task_labels_and_ode_arms_are_counted():
    t = Totals()
    t.add(_record(event="model_switch", label="debug", arm="haiku-aggressive"))
    t.add(_record(event="model_switch", label="debug", arm="haiku-aggressive"))
    t.add(_record(label="explain", arm="sonnet-standard"))
    d = t.as_dict()
    assert d["cache_events"] == {"model_switch": 2}
    assert d["tasks"]["by_label"] == {"debug": 2, "explain": 1}
    assert d["ode_by_arm"] == {"haiku-aggressive": 2, "sonnet-standard": 1}
    assert d["ode_decisions"] == 3


def test_all_time_is_read_from_the_logs_and_since_start_begins_at_zero(tmp_path):
    folder = tmp_path / "logs"
    folder.mkdir()
    lines = [json.dumps(_record(ts="2026-11-01T10:00:00.000+00:00", tokens=500, saved=100)),
             "{ this line was cut off when the gateway stopped",
             json.dumps(_record(ts="2026-11-01T10:00:01.000+00:00", tokens=700, saved=200))]
    (folder / "requests-2026-11-01.jsonl").write_text("\n".join(lines) + "\n")
    (folder / "requests-2026-11-02.jsonl").write_text(
        json.dumps(_record(ts="2026-11-02T10:00:00.000+00:00", tokens=900, saved=0)) + "\n")
    (folder / "notes.txt").write_text("not a log")
    log = RequestLog(folder)
    assert log.all_time.as_dict()["requests"] == 3
    assert log.all_time.as_dict()["tokens_total"] == 2100
    assert log.since_start.as_dict()["requests"] == 0
    assert log.all_time.as_dict()["first_ts"] == "2026-11-01T10:00:00.000+00:00"
    log.add(_record(ts="2026-11-29T10:00:00.000+00:00", tokens=100, saved=10))
    assert log.all_time.as_dict()["requests"] == 4
    assert log.since_start.as_dict()["requests"] == 1


def test_counts_are_not_capped_by_the_recent_window(tmp_path, monkeypatch):
    monkeypatch.setattr("tokencut.gateway.records.RECENT_RECORDS", 3)
    log = RequestLog(None)
    log.recent = type(log.recent)(maxlen=3)
    for n in range(10):
        log.add(_record(ts=f"2026-11-29T10:00:0{n}.000+00:00"))
    assert len(log.recent) == 3
    assert log.since_start.as_dict()["requests"] == 10
    assert log.summary()["requests"] == 3  # the window view is unchanged


def test_second_gateway_start_keeps_the_numbers(tmp_path):
    for _ in range(2):  # two "runs" in the same log folder
        log = RequestLog(tmp_path / "logs")
        log.add(_record(ts="2026-11-29T10:00:00.000+00:00"))
    again = RequestLog(tmp_path / "logs")
    assert again.all_time.as_dict()["requests"] == 2
    assert again.since_start.as_dict()["requests"] == 0


def test_stats_endpoint_has_both_scopes_and_the_old_window_keys(tmp_path):
    fake = FakeProvider()
    app = create_app(GatewayConfig(log_dir=tmp_path / "logs"),
                     transport=httpx2.MockTransport(fake.handler))
    with TestClient(app) as client:
        client.post("/anthropic/v1/messages", json=REQUEST)
        stats = client.get("/tokencut/stats").json()
    assert stats["totals"]["since_start"]["requests"] == 1
    assert stats["totals"]["all_time"]["requests"] == 1
    assert stats["requests"] == 1 and "billed_usage" in stats  # existing keys stay
