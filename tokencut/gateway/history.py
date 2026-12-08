"""Cache-event trimming: re-trim the whole history when the prompt cache is lost anyway.

Normal turns: only newly arrived tool results are trimmed (trimmer.trim_request), and
every earlier decision is re-applied unchanged, so the cached prefix stays identical.

Cache events (model switch, cache expired, context nearly full): the provider re-reads
the whole prompt at full price anyway, so TokenCut also shrinks old history:
  * old command / test / search output -> one-line note + its error lines
  * an old file read -> a note (newer read later / file edited since / read again)
  * optional: tool definitions -> only tools used so far + core tools
The most recent turns are never touched. Decisions are remembered (session.py) and sent
identically until the next event. A file the agent re-reads after we removed an old read
of it is protected from then on.

Task masking (R10, opt-in): when the user starts a new task, the previous tasks' large tool
outputs become the same kind of note. The agent saw them whole while it worked on them.
Unlike an event this breaks the cache from the first changed output on, so it is done only
when the cache reads saved on later requests outweigh that one-time rewrite.
"""

import copy
import json
import re
import time
from dataclasses import dataclass

from tokencut.contracts import Segment, SegmentKind, Tier, ToolResultKind
from tokencut.gateway.adapters.common import lookup, set_text
from tokencut.gateway.ccr import with_ref
from tokencut.gateway.session import ConversationState, SessionStore, conversation_key, fingerprint
from tokencut.gateway.textcut import _ERROR
from tokencut.gateway.trimmer import (
    _REMINDER,
    TrimConfig,
    TrimReport,
    _call_path,
    _is_edit_call,
    _same_file,
    trim_request,
)
from tokencut.tokens import count_tokens

# Recent turns (assistant messages, counted from the end) kept exactly as they are.
KEEP_RECENT_TURNS = {Tier.AGGRESSIVE: 2, Tier.MODERATE: 4, Tier.CONSERVATIVE: 8, Tier.FULL: 10**9}
MAX_KEY_LINES = 10  # error lines kept in a note about removed output
# Claude Code / Gemini CLI / common agent tools always offered when pruning tool definitions.
DEFAULT_CORE_TOOLS = (
    "Read", "Edit", "MultiEdit", "Write", "Bash", "Grep", "Glob", "LS", "TodoWrite", "Task",
    "read_file", "write_file", "replace", "run_shell_command", "search_file_content", "glob",
    "list_directory", "apply_patch", "str_replace_editor", "str_replace_based_edit_tool",
    "mcp__tokencut__repo_map", "mcp__tokencut__find_code", "mcp__tokencut__symbol",
)
_ONE_HOUR_TTL = re.compile(r'"ttl"\s*:\s*"1h"')
# Fallback prices relative to uncached input (Anthropic, 5-minute cache): read 0.1x, write 1.25x.
CACHE_READ_PRICE = 0.1
CACHE_WRITE_PRICE = 1.25


def cache_price_ratios(model: str, ttl_seconds: int) -> tuple[float, float]:
    """(cache read, cache write) price relative to uncached input for this model and cache TTL.

    From the price table in tokencut/ode/arms.py (list prices, checked 2026-11-24): Claude reads
    cost 0.1x and writes 1.25x (5-minute cache) or 2x (1-hour cache); GPT reads cost 0.05x and
    writes the normal input price. An unknown model keeps the Anthropic 5-minute pair."""
    from tokencut.ode.reward import model_for  # local: only the price table is needed here

    try:
        m = model_for(model)
    except ValueError:
        return CACHE_READ_PRICE, CACHE_WRITE_PRICE
    p = m.price
    return (round(p.cache_read / p.input, 4),
            round(p.cache_write("1h" if ttl_seconds > 300 else "5m") / p.input, 4))


def _is_openai_model(model: str) -> bool:
    return bool(model) and model.startswith(("gpt-", "o1", "o3", "o4", "chatgpt"))


def _ttl_seconds(body: dict, config, model: str = "") -> int:
    """Cache lifetime of this request. OpenAI (GPT-6): 30 minutes by default; Claude: 1 hour if the
    system prompt asks for it (Claude Code's marker stays in the body when ODE sends the task to
    a GPT model, so it must not count there), else 5 minutes."""
    if _is_openai_model(model or str(body.get("model", ""))):
        return config.gpt_cache_ttl_seconds
    return 3600 if _ONE_HOUR_TTL.search(json.dumps(body.get("system", ""))) else config.cache_ttl_seconds


@dataclass
class CacheEventConfig:
    cache_ttl_seconds: int = 300  # Anthropic default; requests marked ttl "1h" use 3600
    gpt_cache_ttl_seconds: int = 1800  # OpenAI GPT-6 default lifetime (30 minutes; may live longer)
    compact_at_tokens: int = 110_000  # proxy tokens (~165k Claude tokens): context nearly full
    compact_growth_tokens: int = 20_000  # re-trigger "nearly full" only after this much growth
    history_min_tokens: int = 200  # older results smaller than this are left alone
    prune_tools: bool = False  # opt-in: fewer tool definitions at events
    core_tools: tuple[str, ...] = DEFAULT_CORE_TOOLS
    task_masking: bool = True  # R10 (on by default since P1): mask finished tasks' outputs at a new task
    task_mask_min_tokens: int = 300  # (tunable) smaller outputs are left alone
    task_min_expected_requests: int = 20  # (tunable) assume at least this many requests follow


# ---------- event detection ----------


def detect_event(state: ConversationState | None, model: str, now: float, total_tokens: int,
                 body: dict, config: CacheEventConfig) -> str | None:
    # [#22] DETECT A CACHE EVENT = a moment when the provider's cache is lost ANYWAY, so
    # changing old history costs nothing extra (the whole prompt is re-written at full price
    # regardless). Three events, checked in this order:
    #   "model_switch"  a different model, not used in this conversation within the cache
    #                   lifetime (each model has its own cache; switching back to a model used
    #                   2 minutes ago is NOT an event, its cache is still warm)
    #   "cache_expired" no request for longer than the cache lifetime (TTL): 5 min default,
    #                   1 h if Claude Code marks "ttl":"1h" (it does), 30 min for GPT [_ttl_seconds]
    #   "context_full"  request >= 110k proxy tokens (~165k Claude tokens): the agent will soon
    #                   compact anyway; re-fires only after 20k more tokens of growth
    #   First time we see a conversation -> None (its cache may still be valid, e.g. after a
    #   gateway restart).
    if state is None:
        return None  # first time we see this conversation: its cache may still be valid
    ttl = _ttl_seconds(body, config, model)
    if model and state.model and model != state.model:
        # Each model has its own cache: only a model not used here within the TTL starts cold.
        seen = dict(state.model_seen)
        seen.setdefault(state.model, state.last_seen)
        if model not in seen or now - seen[model] > ttl:
            return "model_switch"
    if now - state.last_seen > ttl:
        return "cache_expired"
    if total_tokens >= config.compact_at_tokens and (
        state.last_event_tokens is None
        or total_tokens - state.last_event_tokens >= config.compact_growth_tokens
    ):
        return "context_full"
    return None


# ---------- what each tool result is ----------


@dataclass
class _ResultInfo:
    seg: Segment
    position: int  # index in the segment list
    path: str  # file the producing call was about ("" if none)
    call_input: str
    call_name: str


def _scan(segments: list[Segment]) -> tuple[list[_ResultInfo], list[tuple[int, str]]]:
    """Tool results with their producing call, and (position, path) of every edit call."""
    calls: dict[str, tuple[str, str]] = {}
    last_by_name: dict[str, str] = {}
    results: list[_ResultInfo] = []
    edits: list[tuple[int, str]] = []
    for pos, seg in enumerate(segments):
        if seg.kind == SegmentKind.TOOL_CALL:
            calls[seg.tool_call_id] = (seg.tool_name, seg.text)
            last_by_name[seg.tool_name] = seg.tool_call_id
            if _is_edit_call(seg.tool_name, seg.text):
                path = _call_path(seg.text)
                if path:
                    edits.append((pos, path))
        elif seg.kind == SegmentKind.TOOL_RESULT:
            call_id = seg.tool_call_id or last_by_name.get(seg.tool_name, "")
            name, call_input = calls.get(call_id, (seg.tool_name, ""))
            # An edit call's result ("file updated") is not a read of the file.
            path = "" if _is_edit_call(name, call_input) else _call_path(call_input)
            results.append(_ResultInfo(seg, pos, path, call_input, name))
    return results, edits


def _recent_from(segments: list[Segment], keep_turns: int) -> int:
    """Message index from which messages count as recent (never re-trimmed)."""
    assistant_messages = sorted({s.message_index for s in segments
                                 if s.role in ("assistant", "model") and s.message_index >= 0})
    if len(assistant_messages) <= keep_turns:
        return 0
    return assistant_messages[-keep_turns]


def _command_label(call_input: str) -> str:
    try:
        data = json.loads(call_input)
    except ValueError:
        return ""
    if isinstance(data, dict):
        for key in ("command", "cmd", "pattern", "query", "path"):
            value = data.get(key)
            if isinstance(value, list):
                value = " ".join(map(str, value))
            if isinstance(value, str) and value:
                return value if len(value) <= 80 else value[:77] + "..."
    return ""


def _output_note(info: _ResultInfo) -> str:
    what = {ToolResultKind.SEARCH: "search results", ToolResultKind.FILE_READ: "file content"}.get(
        info.seg.result_kind, "output")
    label = _command_label(info.call_input)
    head = f"[TokenCut: earlier {what}"
    head += f" of `{label}`" if label else (f" of {info.call_name}" if info.call_name else "")
    head += f" removed ({info.seg.token_count} tokens)"
    lines = [line for line in info.seg.text.split("\n") if line.strip()]
    key = [line for line in lines if _ERROR.search(line)][:MAX_KEY_LINES]
    if lines and lines[-1] not in key:
        key.append(lines[-1])  # usually the summary ("3 failed, 40 passed")
    if not key:
        return head + "]"
    return head + ". Key lines:]\n" + "\n".join(line[:300] for line in key)


def _note(info: _ResultInfo, later: list[_ResultInfo], edits: list[tuple[int, str]]) -> tuple[str, str]:
    """(note, how) replacing an old tool result. `later` = results after it in the request."""
    seg, path = info.seg, info.path
    if not path:
        return _output_note(info), "history_old_output"
    removed = f"[TokenCut: earlier read of {path} removed ({seg.token_count} tokens); "
    if any(r.path and _same_file(r.path, path) for r in later):
        return removed + "a newer read of this file appears later in the conversation]", \
            "history_duplicate_read"
    if any(pos > info.position and _same_file(p, path) for pos, p in edits):
        return removed + "the file was edited afterwards, read it again for the current version]", \
            "history_stale_read"
    if seg.result_kind == ToolResultKind.FILE_READ:
        return removed + "read it again if needed]", "history_old_read"
    return _output_note(info), "history_old_output"


def _history_replacements(segments: list[Segment], state: ConversationState,
                          config: CacheEventConfig, keep_turns: int,
                          ccr: bool = False) -> dict[str, tuple[str, str]]:
    """fingerprint -> (replacement text, how) for old tool results, decided at an event."""
    # [#24] HISTORY RE-TRIM AT A CACHE EVENT
    #   For every OLD tool result (before the most recent turns: KEEP_RECENT_TURNS = 4
    #   assistant turns at moderate) of at least 200 tokens, not already decided, not protected:
    #   replace it with a short note made by _note():
    #     history_duplicate_read  "a newer read of this file appears later"
    #     history_stale_read      "the file was edited afterwards, read it again"
    #     history_old_read        "earlier read of f.py removed; read it again if needed"
    #     history_old_output      command / search output -> one line + its error lines and
    #                             last line (usually the test summary "3 failed, 40 passed")
    #   Recent turns are never touched: the agent is still working with them.
    #   Removed file paths go to masked_paths (for re-read protection [#23]).
    results, edits = _scan(segments)
    recent_from = _recent_from(segments, keep_turns)
    decided: dict[str, tuple[str, str]] = {}
    for i, info in enumerate(results):
        seg = info.seg
        if seg.message_index >= recent_from or seg.token_count < config.history_min_tokens:
            continue
        fp = fingerprint(seg)
        if fp in state.pinned:
            continue  # already decided at an earlier event: keep it identical
        if info.path and any(_same_file(info.path, p) for p in state.protected_paths):
            continue
        note, how = _note(info, results[i + 1:], edits)
        if ccr:
            note = with_ref(note, seg.text)
        if info.path:
            state.masked_paths.add(info.path)
        if count_tokens(note) < seg.token_count:
            decided[fp] = (note, how)
    return decided


# ---------- R10: a new task masks the finished tasks' outputs ----------


def _real_user_positions(segments: list[Segment]) -> list[int]:
    """Position of the first user text of each task (not tool results, not reminders).

    A task starts only where the agent had finished its turn: the user text comes before any
    assistant message, or after an assistant message without tool calls. Text that arrives
    after a tool call is context the agent injects between steps (Claude Code 2.1 adds e.g.
    "The following skills are available ..." without a <system-reminder> wrapper)."""
    # [#26a] HOW A "NEW TASK" IS RECOGNISED: a user text counts only where the agent had
    # finished its turn (no pending tool call). The number of such positions is compared with
    # state.user_turns from the last request: one more = the user started a new task.
    positions: list[int] = []
    turn_open = True  # may a new task start here?
    last_assistant = None
    for pos, s in enumerate(segments):
        if s.role in ("assistant", "model") and s.message_index >= 0:
            if s.message_index != last_assistant:
                last_assistant = s.message_index
                turn_open = True
            if s.kind == SegmentKind.TOOL_CALL:
                turn_open = False
        elif (s.kind == SegmentKind.USER_TEXT and turn_open
              and _REMINDER.sub("", s.text).strip()):
            positions.append(pos)
            turn_open = False  # one task start per finished turn
    return positions


def _task_replacements(segments: list[Segment], state: ConversationState,
                       config: CacheEventConfig, task_start: int,
                       ccr: bool = False,
                       prices: tuple[float, float] = (CACHE_READ_PRICE, CACHE_WRITE_PRICE),
                       ) -> dict[str, tuple[str, str]]:
    """fingerprint -> (note, "task_masked") for large tool results before `task_start`.

    Masking changes cached history, so the request is re-cached from the first masked
    result to the new task (once, at the write price). It saves that many tokens of cache
    reads on every later request. Mask only if the expected saving is the larger one.
    """
    # [#26] R10 TASK MASKING (on by default; 90% of the step-D saving came from here)
    #   When: the user typed a NEW task (more real user turns than last time), and no event.
    #   What: large outputs (>= 300 tokens) from the PREVIOUS tasks become notes (same _note
    #         texts as [#24]); the agent already used them whole while working on that task.
    #   Cost check (the cache maths), in token-price units:
    #     saving  = read_price  x removed_tokens x expected_future_requests
    #     cost    = (write_price - read_price) x rewrite_tokens
    #       removed_tokens  = tokens taken out
    #       rewrite_tokens  = everything from the first masked output up to the new task, which
    #                         must be re-cached once because it changed
    #       expected        = max(20, requests so far): a session that lasted N requests is
    #                         assumed to last about N more
    #     Mask only if saving >= cost. Prices come from the model's price table (Claude read
    #     0.1x / write 1.25x or 2x; GPT read 0.05x / write 1x) via cache_price_ratios.
    results, edits = _scan(segments)
    candidates: dict[str, tuple[str, _ResultInfo]] = {}
    for i, info in enumerate(results):
        seg = info.seg
        if info.position >= task_start or seg.token_count < config.task_mask_min_tokens:
            continue
        fp = fingerprint(seg)
        if fp in state.pinned:
            continue  # decided earlier: stays identical
        if info.path and any(_same_file(info.path, p) for p in state.protected_paths):
            continue
        note, _ = _note(info, results[i + 1:], edits)
        if ccr:
            note = with_ref(note, seg.text)
        if count_tokens(note) < seg.token_count:
            candidates[fp] = (note, info)
    if not candidates:
        return {}

    removed = sum(info.seg.token_count - count_tokens(note) for note, info in candidates.values())
    first = min(info.position for _, info in candidates.values())
    rewrite = 0  # tokens re-cached once: from the first masked result up to the new task
    for seg in segments[first:task_start]:
        fp = fingerprint(seg)
        if fp in candidates:
            rewrite += count_tokens(candidates[fp][0])
        elif fp in state.pinned:
            rewrite += count_tokens(state.pinned[fp])
        else:
            rewrite += seg.token_count
    # A masked result is not re-sent for the rest of the session. Its length is unknown, so a
    # session that already lasted N requests is assumed to last about N more (with a floor).
    expected = max(config.task_min_expected_requests, state.requests)
    read, write = prices
    if read * removed * expected < (write - read) * rewrite:
        return {}  # the one-time cache rewrite would cost more than it saves
    for _, info in candidates.values():
        if info.path:
            state.masked_paths.add(info.path)
    return {fp: (note, "task_masked") for fp, (note, _) in candidates.items()}


# ---------- tool definitions ----------


def _tool_lists(body: dict) -> list[tuple[list, str]]:
    """(list of tool definitions, how to read a name) for each provider format."""
    tools = body.get("tools")
    if isinstance(tools, list) and tools and all(isinstance(t, dict) for t in tools):
        if any("functionDeclarations" in t or "function_declarations" in t for t in tools):
            out = []
            for t in tools:
                decls = t.get("functionDeclarations", t.get("function_declarations"))
                if isinstance(decls, list):
                    out.append((decls, "name"))
            return out
        if any("function" in t for t in tools):
            return [(tools, "function.name")]
        return [(tools, "name")]
    if isinstance(body.get("functions"), list):
        return [(body["functions"], "name")]
    return []


def _tool_name(tool: dict, how: str) -> str:
    if how == "function.name":
        return str((tool.get("function") or {}).get("name", ""))
    return str(tool.get("name", ""))


def _forced_tool(body: dict) -> str:
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        return str(choice.get("name") or (choice.get("function") or {}).get("name", ""))
    return ""


def _prune_tools(body: dict, keep: set[str]) -> int:
    """Remove tool definitions not in `keep` (in place). Returns tokens removed."""
    removed = 0
    for tool_list, how in _tool_lists(body):
        kept = []
        for tool in tool_list:
            name = _tool_name(tool, how)
            if not name or name in keep:
                kept.append(tool)
            else:
                removed += count_tokens(json.dumps(tool, ensure_ascii=False, sort_keys=True))
        tool_list[:] = kept
    return removed


# ---------- the whole request ----------


def trim_with_cache_events(provider: str, model: str, body: dict, segments: list[Segment],
                           config: TrimConfig, events_config: CacheEventConfig,
                           store: SessionStore, now: float | None = None,
                           total_tokens: int | None = None) -> tuple[dict | None, TrimReport, str | None]:
    """Returns (new body or None, report, cache event or None)."""
    # [#14] TRIM WITH CACHE EVENTS: THE FULL TEXT-TRIMMING STEP (called from analyse [#10c])
    #   Background - the PROMPT CACHE: the provider remembers the start ("prefix") of the last
    #   request. If the next request starts with exactly the same bytes, those tokens cost
    #   ~0.1x (cache read). Change ONE byte early in the conversation and everything after it
    #   is re-written to the cache at ~1.25x-2x. So TokenCut must NOT change old messages on a
    #   normal turn.
    #   The plan of this function:
    #     1. on-arrival trims of tool results [#15] - always identical for the same input
    #     2. find this conversation's memory (conversation_key [#21])
    #     3. is the cache lost anyway? (detect_event [#22]: model switch / expired / full)
    #        yes -> NOW old history may be tidied too [#24] (+ tool pruning [#25])
    #        no, but the user started a NEW task -> R10 task masking if it pays off [#26]
    #     4. re-apply every remembered decision, byte-identical every turn [#27]
    #     5. apply tool pruning if decided earlier [#28]
    #     6. update the memory (model, time, number of user turns)
    now = time.time() if now is None else now
    total = total_tokens if total_tokens is not None else sum(s.token_count for s in segments)
    # step 1 [#15]
    new_body, report = trim_request(body, segments, config)  # on-arrival trims (cache-safe)
    # step 2 [#21]: no user message at all -> no conversation to remember, done.
    key = conversation_key(provider, segments)
    if key is None:
        return new_body, report, None

    # lock: several requests can be trimmed at the same time in worker threads.
    with store.lock:
        state = store.get(key)
        # step 3 [#22]
        event = detect_event(state, model, now, total, body, events_config)
        first_sight = state is None
        if state is None:
            state = ConversationState(model=model, last_seen=now)
        user_positions = _real_user_positions(segments)

        # [#23] RE-READ PROTECTION: we removed an old read of file X earlier (masked_paths) and
        # now the agent read X again -> it really needs X; never remove reads of X again.
        # A new read of a file we removed earlier: the agent needs it, protect it from now on.
        results, _ = _scan(segments)
        for info in results:
            if info.path and fingerprint(info.seg) not in state.pinned and any(
                _same_file(info.path, p) for p in state.masked_paths
            ):
                state.protected_paths.add(info.path)

        # step 3 continued: decide NEW replacements (stored in state.pinned = fingerprint ->
        # replacement text). Only at an event [#24] or a new task [#26]; otherwise nothing new.
        if event is not None:
            decided = _history_replacements(segments, state, events_config,
                                            KEEP_RECENT_TURNS[config.tier], config.ccr)
            for fp, (text, _) in decided.items():
                state.pinned[fp] = text
            # [#25] TOOL PRUNING DECISION (TOKENCUT_PRUNE_TOOLS=1): from now on offer only the core
            # tools + tools already used. Claude Code's ~34k tokens of tool definitions shrink a
            # lot (live: 71% of request tokens saved). Risk: a removed tool is missing until the
            # next event (Claude used curl when WebFetch was pruned) - hence opt-in.
            if events_config.prune_tools:
                used = {s.tool_name for s in segments if s.kind == SegmentKind.TOOL_CALL}
                state.kept_tools = sorted(set(events_config.core_tools) | used)
            state.events += 1
            state.last_event_tokens = total
        elif (events_config.task_masking and not first_sight and user_positions
              and len(user_positions) > state.user_turns):
            # R10: the user started a new task; its own outputs are still to come.
            decided = _task_replacements(
                segments, state, events_config, user_positions[-1], config.ccr,
                cache_price_ratios(model, _ttl_seconds(body, events_config, model)))
            for fp, (text, _) in decided.items():
                state.pinned[fp] = text
        else:
            decided = {}

        # [#27] RE-APPLY EVERY REMEMBERED DECISION  (the core of cache safety)
        #   For each segment, fingerprint = sha1 of its ORIGINAL text (session.fingerprint).
        #   If a replacement was pinned for it (now or at any earlier event / task), write the
        #   SAME replacement text again. So turn after turn the trimmed history is byte-identical
        #   and stays a cache hit, until the next event decides more.
        #   If the segment was also trimmed on arrival, the history decision wins and the
        #   on-arrival entry is taken out of the report (so savings are not counted twice).
        # Re-apply every remembered decision (identical text every turn = cache stays valid).
        on_arrival = {d["segment"]: d for d in report.trimmed}
        for seg in segments:
            fp = fingerprint(seg)
            if fp not in state.pinned or not isinstance(lookup(body, seg.path), str):
                continue
            text = state.pinned[fp]
            if new_body is None:
                new_body = copy.deepcopy(body)
            set_text(new_body, seg.path, text)
            after = count_tokens(text)
            how = decided[fp][1] if fp in decided else "history_pinned"
            earlier = on_arrival.pop(seg.id, None)
            if earlier is not None:  # the history decision replaces the on-arrival trim
                report.trimmed.remove(earlier)
                report.tokens_before -= earlier["before"]
                report.tokens_after -= earlier["after"]
            report.tokens_before += seg.token_count
            report.tokens_after += after
            report.trimmed.append({"segment": seg.id, "how": how, "tool": seg.tool_name,
                                   "before": seg.token_count, "after": after})

        # [#28] APPLY TOOL PRUNING on every request after the event that decided it [#25] (same
        # tool list each time -> cache stays valid). A tool the request forces (tool_choice) is
        # always kept.
        if state.kept_tools is not None:
            keep = set(state.kept_tools) | {_forced_tool(body)}
            if new_body is None:
                new_body = copy.deepcopy(body)
            removed = _prune_tools(new_body, keep)
            if removed:
                report.tokens_before += removed
                report.trimmed.append({"segment": "tools", "how": "tools_pruned",
                                       "tool": "", "before": removed, "after": 0})
            elif new_body == body:
                new_body = None

        # step 6: remember this request (used by detect_event [#22] and R10 [#26] next time).
        state.model = model or state.model
        state.last_seen = now
        if model:
            state.model_seen[model] = now
        state.user_turns = len(user_positions)
        state.requests += 1
        store.put(key, state)
    return new_body, report, event
