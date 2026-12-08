"""Cache-safe trimming of a provider request (Iteration 2, phase 3).

Only large tool results are trimmed: file contents, command output, search results.
System prompt, tool definitions, user and assistant text, thinking and tool calls are
never touched, and every tool call keeps its result (only the result's text gets shorter).

Cache safety: providers bill a repeated prompt prefix at ~10% of the price, and changing
anything inside that prefix forces a full-price rewrite. So the trim of a tool result
depends ONLY on that result and on what came before it in the conversation (the user's
request, the tool call that produced it) — never on later messages or on the current
turn. A result is therefore trimmed identically on every later turn and the cached
prefix stays byte-for-byte the same. (tests/test_gateway_trimming.py checks this.)
"""

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from tokencut.contracts import TIER_BUDGET_FRACTION, Segment, SegmentKind, Tier, ToolResultKind
from tokencut.gateway.adapters.common import lookup, set_text
from tokencut.gateway.ccr import with_ref
from tokencut.gateway.codeview import trim_file_listing
from tokencut.gateway.media import (
    attachment_key,
    duplicate_note,
    note_block,
    replaceable_tool_attachment,
)
from tokencut.gateway.textcut import looks_like_table, trim_output
from tokencut.tokens import count_tokens

_GATEWAY_TOOL_PREFIX = "tokencut_"  # tools the gateway answers itself (virtual.py)
_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_EDIT_WORDS = frozenset({"edit", "write", "replace", "create", "patch", "insert"})
_PATH_KEYS = ("file_path", "path", "absolute_path", "filename", "target_file", "file")
# `cat foo.py`, `head -n 50 foo.py`, `sed -n '1,80p' foo.py`, `nl foo.py` — one file only
_SHOW_FILE = re.compile(
    r"^\s*(?:cat|head|tail|nl|bat|sed\s+-n\s+\S+)\b(?:\s+-\S+)*(?:\s+\d+)?\s+"
    r"([^\s|;&<>]+\.py)\s*$"
)
# R8: a diff is code, not a log (every line matters), so it is never trimmed on arrival.
_DIFF = re.compile(r"^(?:diff --git |@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@)", re.MULTILINE)
_TABLE_FILE = re.compile(r"\.(?:csv|tsv)\b", re.IGNORECASE)
_PDF_FILE = re.compile(r"\.pdf\b", re.IGNORECASE)
# R8: "show me the full diff / file / output ..." -> the user wants that output whole.
# "the whole test suite" does not match: the word must refer to an output-like noun, in the
# same phrase (only spaces between): "wait for it to complete, see its output" is no request.
_FULL_REQUEST = re.compile(
    r"\b(?:full|entire|whole|complete)\b(?:[ \t]+[\w'-]+){0,2}?[ \t]+"
    r"(?:diffs?|files?|output|contents?|code|logs?|listing)\b",
    re.IGNORECASE,
)


@dataclass
class TrimConfig:
    tier: Tier = Tier.MODERATE
    min_tokens: int = 2_000  # tool results smaller than this are never trimmed
    min_keep_tokens: int = 500  # never cut a result below this
    ccr: bool = False  # add a reference to every shortened output (it can be fetched back)
    resize_images: bool = True  # attachments step 5: shrink large images where it saves tokens
    trim_borders: bool = True  # attachments step 6: cut plain outer borders off images
    media_user: bool = False  # also change the user's own attachments (team decision; off)
    pdf_text_pages: bool = True  # attachments step 7: PDF pages without images / drawings as text
    system_note: bool = False  # add the fixed note on TokenCut's markers to the system prompt
    prompt_brief: bool = False  # add a task brief to typed user messages (brief.py, opt-in)
    brief_threshold: float = 0.87  # router confidence needed for a brief (chosen on dev)


@dataclass
class TrimReport:
    tokens_before: int = 0
    tokens_after: int = 0
    trimmed: list[dict] = field(default_factory=list)  # one entry per trimmed segment

    @property
    def saved(self) -> int:
        return self.tokens_before - self.tokens_after

    def as_dict(self) -> dict:
        return {
            "segments_trimmed": sum(1 for t in self.trimmed
                                    if t["how"] not in ("ccr_tool", "system_note", "task_brief")),
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_saved": self.saved,
            "details": self.trimmed,
        }


@dataclass
class _Context:
    """What is known at a given point of the conversation (only from earlier segments)."""

    last_user_text: str = ""
    user_texts: list[str] = field(default_factory=list)
    calls: dict[str, tuple[str, str]] = field(default_factory=dict)  # call id -> (name, input)
    last_call_by_name: dict[str, str] = field(default_factory=dict)  # for Gemini (no ids)
    edited: set[str] = field(default_factory=set)  # paths an edit tool has touched
    attachments: dict[str, int] = field(default_factory=dict)  # content hash -> attachment number


def _words(name: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(name)}


def _call_path(call_input: str) -> str:
    """The file a tool call is about, if any (from its JSON input)."""
    # [#16a] Which file? Looks for file_path / path / ... keys, or a one-file shell command like
    # `cat foo.py`, `head -n 50 foo.py`, `sed -n '1,80p' foo.py` (Claude Code often reads via Bash).
    try:
        data = json.loads(call_input)
    except ValueError:
        return ""
    if not isinstance(data, dict):
        return ""
    for key in _PATH_KEYS:
        if isinstance(data.get(key), str):
            return data[key]
    command = data.get("command") or data.get("cmd")
    if isinstance(command, list):
        command = " ".join(str(part) for part in command)
    if isinstance(command, str):
        match = _SHOW_FILE.match(command)
        if match:
            return match.group(1)
    return ""


def _is_edit_call(name: str, call_input: str) -> bool:
    if '"command": "view"' in call_input:  # editor tools that also have a read-only command
        return False
    return bool(_words(name) & _EDIT_WORDS)


def _mentioned(path: str, texts: list[str]) -> bool:
    """Did the user name this file? (then it is probably about to be edited: keep it whole)"""
    # [#18a] EDIT SAFETY check: "cart.py" or "shop/cart.py" in any earlier user message.
    p = PurePosixPath(path.replace("\\", "/"))
    tail = "/".join(p.parts[-2:]) if len(p.parts) >= 2 else p.name
    pattern = re.compile(rf"(?<![\w.]){re.escape(p.name)}(?![\w])")
    return any(tail in text or pattern.search(text) for text in texts)


def _same_file(a: str, b: str) -> bool:
    a, b = a.replace("\\", "/"), b.replace("\\", "/")
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def trim_request(
    body: dict, segments: list[Segment], config: TrimConfig
) -> tuple[dict | None, TrimReport]:
    """Return (new body or None if nothing changed, report)."""
    # [#15] ON-ARRIVAL TRIMMING  (called from trim_with_cache_events [#14], step 1)
    #   Walks the segments ONCE, oldest first, and keeps a running _Context [#16] of what was
    #   said BEFORE each point. For each tool result >= min_tokens (2,000 by default) it asks
    #   _trim_result [#18] for a shorter text and writes it back with set_text [#11c].
    #   CACHE-SAFE BY DESIGN: the decision for a result depends only on that result and on
    #   EARLIER segments, never on later ones. On every later turn the same result therefore
    #   gets exactly the same trimmed text -> the cached prefix stays identical.
    #   (Proved by tests/test_gateway_trimming.py.)
    #   Never touched: system prompt, tool definitions, user / assistant text, thinking, tool
    #   calls. Every tool call keeps its result; only the result's TEXT gets shorter.
    report = TrimReport()
    ctx = _Context()
    new_body: dict | None = None

    for seg in segments:  # adapters emit segments in request order
        # [#16] update the context: last user text (the "query" for code scoring), tool calls by
        # id (which file did this call read?), files an edit tool touched (edit safety).
        if seg.kind == SegmentKind.USER_TEXT:
            text = _REMINDER.sub("", seg.text).strip()
            if text:
                ctx.last_user_text = text
                ctx.user_texts.append(text)
        elif seg.kind == SegmentKind.TOOL_CALL:
            ctx.calls[seg.tool_call_id] = (seg.tool_name, seg.text)
            ctx.last_call_by_name[seg.tool_name] = seg.tool_call_id
            if _is_edit_call(seg.tool_name, seg.text):
                path = _call_path(seg.text)
                if path:
                    ctx.edited.add(path)
        elif seg.kind == SegmentKind.MEDIA:
            # [#17] DUPLICATE ATTACHMENT: same image bytes (hash) seen earlier -> a short note.
            # Attachments plan step 4: a tool returning bytes already in the conversation (an
            # unchanged screenshot) gets a note instead. Decided from earlier content only, so it
            # is identical every turn; the user's own attachments are never changed.
            key = attachment_key(lookup(body, seg.path))
            if key is None:
                continue
            if key not in ctx.attachments:
                ctx.attachments[key] = len(ctx.attachments) + 1
                continue
            if not replaceable_tool_attachment(body, seg.path):
                continue
            note = duplicate_note(ctx.attachments[key])
            if new_body is None:
                new_body = copy.deepcopy(body)
            lookup(new_body, seg.path[:-1])[seg.path[-1]] = note_block(seg.path, note)
            after = count_tokens(note)
            report.tokens_before += seg.token_count
            report.tokens_after += after
            report.trimmed.append({"segment": seg.id, "how": "duplicate_attachment",
                                   "tool": seg.tool_name, "before": seg.token_count,
                                   "after": after})
        elif seg.kind == SegmentKind.TOOL_RESULT and seg.token_count >= config.min_tokens:
            if seg.tool_name.startswith(_GATEWAY_TOOL_PREFIX):
                continue  # the gateway's own answers (a retrieved original) stay whole
            # [#18] decide how (or whether) to shorten this result
            new_text, how = _trim_result(seg, ctx, config)
            if new_text is None or not isinstance(lookup(body, seg.path), str):
                continue
            if config.ccr:  # CCR [#30]: add "[TokenCut ref tc_...]" so it can be fetched back
                new_text = with_ref(new_text, seg.text)
            after = count_tokens(new_text)
            if after >= seg.token_count:  # never send something longer than the original
                continue
            # copy the body only once, at the first real change (copy-on-write)
            if new_body is None:
                new_body = copy.deepcopy(body)
            set_text(new_body, seg.path, new_text)
            report.tokens_before += seg.token_count
            report.tokens_after += after
            report.trimmed.append(
                {
                    "segment": seg.id,
                    "how": how,
                    "tool": seg.tool_name,
                    "before": seg.token_count,
                    "after": after,
                }
            )
    return new_body, report


def _trim_result(seg: Segment, ctx: _Context, config: TrimConfig) -> tuple[str | None, str]:
    # [#18] CHOOSE THE TRIMMING METHOD FOR ONE TOOL RESULT. Returns (new text or None, "how").
    #   "how" is the label you see in logs / stats saved_by.
    #   Budget = tier fraction x result size (moderate = 35%), never below 500 tokens.
    #   Query  = last user message + the tool call input (what was asked, what was read).
    #   PROTECTION RULES first (return None, "protected" = leave whole):
    #     R8  a diff (every line matters) / user asked for "the full file / output / diff"
    #         (live run L1: trimming those caused 3 extra re-fetches = net loss)
    #     tables (CSV / TSV / Markdown): the answer can be any middle row
    #     PDF text from read_pdf: pages already chosen
    #     EDIT SAFETY: a .py file the user NAMED or the agent already EDITED stays whole,
    #                  because the agent is about to edit it and needs exact lines
    #   THEN by kind:
    #     .py file read or `cat x.py` output  -> "code"           codeview [#19]
    #     other file read                     -> "file_head_tail" textcut [#20]
    #     command output (tests, builds)      -> "command_output" textcut [#20]
    #     search results (grep / glob)        -> "search"         textcut [#20]
    #     unknown tool                        -> not trimmed
    call_id = seg.tool_call_id or ctx.last_call_by_name.get(seg.tool_name, "")
    _, call_input = ctx.calls.get(call_id, (seg.tool_name, ""))
    path = _call_path(call_input)
    budget = max(config.min_keep_tokens, round(TIER_BUDGET_FRACTION[config.tier] * seg.token_count))
    query = f"{ctx.last_user_text}\n{call_input}"

    # R8: trimming a diff, or output the user asked for in full, leaves fragments the agent
    # fetches again (live run L1: 3 extra requests, a net loss). Leave them whole.
    if _DIFF.search(seg.text) or _FULL_REQUEST.search(ctx.last_user_text):
        return None, "protected"
    # Tables: head / tail would drop the middle rows, where the answer may be.
    if seg.result_kind in (ToolResultKind.FILE_READ, ToolResultKind.COMMAND_OUTPUT) and (
        _TABLE_FILE.search(path or call_input) or looks_like_table(seg.text)
    ):
        return None, "protected"
    # PDF text (read_pdf, tokencut/pdftool): only the text pages, already chosen; head / tail
    # would drop middle pages.
    if seg.result_kind == ToolResultKind.FILE_READ and _PDF_FILE.search(path or call_input):
        return None, "protected"

    if path.endswith(".py") and seg.result_kind in (
        ToolResultKind.FILE_READ,
        ToolResultKind.COMMAND_OUTPUT,
    ):
        # Edit safety: files the user named or the agent already edited stay whole.
        if any(_same_file(path, e) for e in ctx.edited) or _mentioned(path, ctx.user_texts):
            return None, "protected"
        return trim_file_listing(seg.text, path, query, config.tier), "code"
    if seg.result_kind == ToolResultKind.FILE_READ:
        return trim_output(seg.text, budget, "file content"), "file_head_tail"
    if seg.result_kind == ToolResultKind.COMMAND_OUTPUT:
        return trim_output(seg.text, budget, "command output"), "command_output"
    if seg.result_kind == ToolResultKind.SEARCH:
        return trim_output(seg.text, budget, "search results"), "search"
    return None, "unknown_tool"
