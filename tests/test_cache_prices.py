"""R10 (task masking) weighs a one-time cache rewrite against cache reads saved later. The
prices in that comparison depend on the model and on the cache lifetime of the request, not on
one fixed Anthropic pair (before: read 0.1x, write 1.25x for every model)."""

# [TEST GUIDE] The price numbers inside the R10 cost check [#26] (cache_price_ratios).
#  Proves: read / write ratios follow the model and the cache lifetime (Claude 5-minute vs
#  1-hour cache, GPT), and that this changes WHEN masking pays off.
#  How to read a run: `pytest -q tests/test_cache_prices.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

import copy

from tests.test_cache_events import TASKS, conversation, run
from tokencut.gateway.history import cache_price_ratios
from tokencut.gateway.session import SessionStore


def test_claude_ratios_follow_the_cache_lifetime():
    assert cache_price_ratios("claude-haiku-5-5", 300) == (0.1, 1.25)
    assert cache_price_ratios("claude-haiku-5-5", 3600) == (0.1, 2.0)
    # Sonnet and Opus reads are 0.05x of input in the team's price table (arms.py)
    assert cache_price_ratios("claude-sonnet-5-5", 300) == (0.05, 1.25)
    assert cache_price_ratios("claude-sonnet-5-5", 3600) == (0.05, 2.0)


def test_gpt_reads_are_cheaper_and_writes_cost_a_quarter_more_than_input():
    assert cache_price_ratios("gpt-6.1-sol", 300) == (0.05, 1.25)
    assert cache_price_ratios("gpt-6.1-sol", 3600) == (0.05, 1.25)  # same at any TTL (30 min)


def test_unknown_models_keep_the_old_anthropic_pair():
    assert cache_price_ratios("some-future-model", 300) == (0.1, 1.25)
    assert cache_price_ratios("", 300) == (0.1, 1.25)


def _masks(model: str, one_hour: bool, tail_words: int = 2000) -> bool:
    """Does the gateway mask the first task's output at the user's second message?"""
    task1 = conversation(["bash"], model=model)
    if one_hour:  # Claude Code marks its system prompt for the 1-hour cache
        task1["system"] = [{"type": "text", "text": "You are a coding agent.",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    task1["messages"].append({"role": "assistant",
                              "content": [{"type": "text", "text": "explanation " * tail_words}]})
    store = SessionStore()
    run(task1, store, now=0, events=TASKS)
    body = copy.deepcopy(task1)
    body["messages"].append({"role": "user", "content": "now update the docs"})
    _, report, _ = run(body, store, now=5, events=TASKS)
    return bool(report.trimmed)


def test_five_minute_cache_masks_where_the_old_constants_did():
    assert _masks("claude-haiku-5-5", one_hour=False) is True


def test_one_hour_cache_writes_cost_more_so_the_same_session_is_not_masked():
    assert _masks("claude-haiku-5-5", one_hour=True) is False


def test_gpt_is_not_masked_where_its_cheap_reads_do_not_pay_for_the_rewrite():
    assert _masks("gpt-6.1-sol", one_hour=False) is False


def test_a_cheap_rewrite_is_still_masked_for_every_model():
    for model in ("claude-haiku-5-5", "claude-sonnet-5-5", "gpt-6.1-sol"):
        assert _masks(model, one_hour=True, tail_words=0) is True
