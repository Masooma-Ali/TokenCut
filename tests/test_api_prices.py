"""API list prices and cache lifetimes (checked 2026-11-29 against Anthropic's and OpenAI's
documentation; every number is what an API-credit customer pays, not a plan's usage limits)."""

# [TEST GUIDE] List prices and cache lifetimes used for cost and reward [#66] [#67] and R10 [#26].
#  Each expected number was checked by hand against the providers' price pages.
#  How to read a run: `pytest -q tests/test_api_prices.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

import json

import pytest

from tokencut.gateway.history import (
    CacheEventConfig,
    cache_price_ratios,
    detect_event,
)
from tokencut.gateway.session import ConversationState
from tokencut.gateway.usage import Usage, apply_usage
from tokencut.ode import arms as A
from tokencut.ode.reward import model_for, request_cost

M = 1_000_000


def test_gpt_61_sol_cache_write_is_1_25x_input():
    p = A.GPT.price
    assert (p.input, p.cache_read, p.cache_write_5m, p.output) == (2.00, 0.10, 2.50, 10.00)
    long = A.GPT.long_price
    assert (long.input, long.cache_read, long.cache_write_5m, long.output) == (
        4.00, 0.20, 5.00, 15.00)
    assert A.GPT.long_threshold == 272_000


def test_other_gpt_models_are_priced_but_are_not_arms():
    luna, astra, terra = (model_for(m) for m in ("gpt-6-luna", "gpt-6-astra", "gpt-6.1-terra"))
    assert (luna.price.input, luna.price.cache_read, luna.price.output) == (0.10, 0.01, 0.50)
    assert (astra.price.input, astra.price.cache_read, astra.price.output) == (10.00, 1.00, 50.00)
    assert (terra.price.input, terra.price.cache_read, terra.price.output) == (1.00, 0.05, 5.00)
    for m in (luna, astra, terra):
        assert m.price.cache_write_5m == pytest.approx(1.25 * m.price.input)
        assert m.max_input_tokens == 922_000  # 1,050,000 context less 128,000 output
    assert not {"luna", "astra", "terra"} & {m.key for m in A.MODELS}  # the prior has no such arm
    assert len(A.ARMS) == 8


def test_gpt_new_prompt_tokens_are_priced_as_cache_writes_when_the_route_reports_none():
    # The LiteLLM route reports no cache writes (seen live); GPT-6 bills new cached prefix at 1.25x.
    usage = Usage(input_tokens=1000, cache_read_tokens=9000, output_tokens=100)
    expected = (1000 * 2.50 + 9000 * 0.10 + 100 * 10.00) / M
    assert request_cost(A.GPT, usage) == pytest.approx(expected)


def test_gpt_reported_cache_writes_are_not_counted_twice():
    usage = Usage(input_tokens=200, cache_read_tokens=9000, cache_write_tokens=800,
                  output_tokens=100)
    expected = (200 * 2.00 + 9000 * 0.10 + 800 * 2.50 + 100 * 10.00) / M
    assert request_cost(A.GPT, usage) == pytest.approx(expected)


def test_claude_costs_are_unchanged():
    usage = Usage(input_tokens=1000, cache_read_tokens=9000, cache_write_tokens=500,
                  output_tokens=100, cache_write_1h_tokens=500)
    expected = (1000 * 0.10 + 9000 * 0.01 + 500 * 0.20 + 100 * 0.50) / M
    assert request_cost(A.HAIKU, usage) == pytest.approx(expected)


def test_openai_usage_reads_cache_writes_from_the_prompt_details():
    usage = Usage()
    apply_usage("openai", {"usage": {"prompt_tokens": 10_000, "completion_tokens": 50,
                                      "prompt_tokens_details": {"cached_tokens": 6_000,
                                                                "cache_write_tokens": 3_000}}},
                usage)
    assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens,
            usage.output_tokens) == (1_000, 6_000, 3_000, 50)


def test_openai_usage_without_cache_writes_is_as_before():
    usage = Usage()
    apply_usage("openai", {"usage": {"prompt_tokens": 100, "completion_tokens": 5,
                                      "prompt_tokens_details": {"cached_tokens": 40}}}, usage)
    assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens) == (60, 40, 0)


def test_cache_price_ratios_for_every_model():
    assert cache_price_ratios("gpt-6.1-sol", 1800) == (0.05, 1.25)
    assert cache_price_ratios("gpt-6.1-terra", 1800) == (0.05, 1.25)
    assert cache_price_ratios("gpt-6-astra", 1800) == (0.1, 1.25)
    assert cache_price_ratios("gpt-6-luna", 1800) == (0.1, 1.25)
    assert cache_price_ratios("claude-haiku-5-5", 3600) == (0.1, 2.0)


# ---------- cache lifetimes ----------

def _state(model: str, last_seen: float = 0.0) -> ConversationState:
    return ConversationState(model=model, last_seen=last_seen)


def _body(model: str, one_hour_marker: bool = True) -> dict:
    system = [{"type": "text", "text": "x"}]
    if one_hour_marker:
        system[0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    return {"model": model, "system": system, "messages": []}


def test_gpt_cache_lives_30_minutes_whatever_the_claude_marker_says():
    config = CacheEventConfig()
    assert config.gpt_cache_ttl_seconds == 1800
    body = _body("gpt-6.1-sol")  # Claude Code's 1-hour marker is still in the body
    assert detect_event(_state("gpt-6.1-sol"), "gpt-6.1-sol", 600, 1000, body, config) is None
    assert detect_event(_state("gpt-6.1-sol"), "gpt-6.1-sol", 1700, 1000, body, config) is None
    assert detect_event(_state("gpt-6.1-sol"), "gpt-6.1-sol", 1900, 1000, body, config) \
        == "cache_expired"


def test_claude_cache_lifetimes_are_unchanged():
    config = CacheEventConfig()
    five = _body("claude-haiku-5-5", one_hour_marker=False)
    one = _body("claude-haiku-5-5")
    assert detect_event(_state("claude-haiku-5-5"), "claude-haiku-5-5", 400, 1000, five, config) \
        == "cache_expired"
    assert detect_event(_state("claude-haiku-5-5"), "claude-haiku-5-5", 3000, 1000, one, config) \
        is None
    assert detect_event(_state("claude-haiku-5-5"), "claude-haiku-5-5", 3700, 1000, one, config) \
        == "cache_expired"


def test_gpt_cache_ttl_can_be_set_from_the_environment(monkeypatch):
    from tokencut.gateway.app import GatewayConfig

    assert GatewayConfig.from_env().events.gpt_cache_ttl_seconds == 1800
    monkeypatch.setenv("TOKENCUT_GPT_CACHE_TTL", "43200")  # the optional 12-hour lifetime
    assert GatewayConfig.from_env().events.gpt_cache_ttl_seconds == 43200
    assert json.dumps({})  # (keeps json imported for the body helpers above)
