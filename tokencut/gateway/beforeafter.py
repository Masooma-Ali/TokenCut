"""Before / after view of one request for the team panel (technical evaluation, not end users).

Unlike the logs (numbers only), this keeps the full request bodies in RAM, newest few only,
and only with TOKENCUT_INSPECT=1. Nothing is written to disk. The diff is computed on demand:
the request the agent sent is compared with the request the gateway sent upstream, block by
block, and only blocks that differ are listed (with the text or image / PDF on both sides).
"""

from __future__ import annotations

import base64
import binascii
import difflib
import json
import threading
from collections import OrderedDict
from itertools import zip_longest

from tokencut.gateway.media import image_size, pdf_pages
from tokencut.tokens import count_tokens

MAX_CHARS = 60_000  # per side and block on the page; ?full=1 lifts it

# Categories shown as tabs on the panel.
PROMPT, TOOL_OUTPUT, MEDIA, TOOLS, ASSISTANT, OTHER = (
    "prompt", "tool_output", "media", "tools", "assistant", "other")


class InspectStore:
    """The newest request pairs (as sent by the agent, as sent upstream), bounded in RAM."""

    def __init__(self, max_items: int = 30, max_bytes: int = 256 * 1024 * 1024):
        self.max_items, self.max_bytes = max_items, max_bytes
        self._items: OrderedDict[str, tuple[bytes, bytes]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @staticmethod
    def _size(pair: tuple[bytes, bytes]) -> int:
        before, after = pair
        return len(before) + (0 if after is before else len(after))

    def add(self, rid: str, before: bytes, after: bytes) -> None:
        with self._lock:
            self._items[rid] = (before, after)
            self._bytes += self._size((before, after))
            while len(self._items) > 1 and (
                    len(self._items) > self.max_items or self._bytes > self.max_bytes):
                _, old = self._items.popitem(last=False)
                self._bytes -= self._size(old)

    def get(self, rid: str) -> tuple[bytes, bytes] | None:
        with self._lock:
            return self._items.get(rid)

    def __contains__(self, rid: str) -> bool:
        with self._lock:
            return rid in self._items


# --- attachments ---------------------------------------------------------------------------

def _decode(data: str) -> bytes | None:
    try:
        return base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError):
        return None


def _data_url(url: str) -> tuple[str, bytes] | None:
    if not isinstance(url, str) or not url.startswith("data:") or "," not in url:
        return None
    head, data = url[5:].split(",", 1)
    raw = _decode(data) if head.endswith(";base64") else None
    return (head.split(";")[0], raw) if raw is not None else None


def media_of(block) -> tuple[str, bytes] | None:
    """(mime type, bytes) of an inline image / document block of any provider, else None."""
    if not isinstance(block, dict):
        return None
    source = block.get("source")
    if block.get("type") in ("image", "document") and isinstance(source, dict) \
            and source.get("type") == "base64":
        raw = _decode(str(source.get("data", "")))
        return (str(source.get("media_type", "")), raw) if raw is not None else None
    inline = block.get("inlineData") or block.get("inline_data")  # Gemini
    if isinstance(inline, dict):
        raw = _decode(str(inline.get("data", "")))
        return (str(inline.get("mimeType") or inline.get("mime_type") or ""), raw) \
            if raw is not None else None
    image = block.get("image_url")  # OpenAI
    if isinstance(image, dict):
        image = image.get("url")
    if isinstance(image, str):
        return _data_url(image)
    file = block.get("file")
    if isinstance(file, dict):
        return _data_url(file.get("file_data", ""))
    return None


def _messages(body: dict) -> list[tuple[str, list]]:
    """(role, blocks) per message for Anthropic / OpenAI (messages) and Gemini (contents)."""
    out = []
    for m in body.get("messages") or body.get("contents") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        content = m.get("content") if "content" in m else m.get("parts")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        out.append((role, content if isinstance(content, list) else []))
    return out


def _system_blocks(body: dict) -> list:
    system = body.get("system")
    if system is None:
        system = (body.get("systemInstruction") or body.get("system_instruction") or {}).get(
            "parts") if isinstance(body.get("systemInstruction")
                                    or body.get("system_instruction"), dict) else None
    if isinstance(system, str):
        return [{"type": "text", "text": system}]
    return system if isinstance(system, list) else []


def _nested(block):
    return block.get("content") if isinstance(block, dict) and isinstance(
        block.get("content"), list) else []


def media_list(body: dict) -> list[tuple[str, bytes]]:
    """Every inline attachment of a request, in the order the page numbers them."""
    out = []

    def walk(block):
        found = media_of(block)
        if found is not None:
            out.append(found)
        for inner in _nested(block):
            walk(inner)

    for block in _system_blocks(body):
        walk(block)
    for _, blocks in _messages(body):
        for block in blocks:
            walk(block)
    return out


# --- units: one comparable piece of a request -------------------------------------------------

def _text_of(block: dict) -> str:
    if isinstance(block.get("text"), str):
        return block["text"]
    if isinstance(block.get("thinking"), str):
        return block["thinking"]
    return json.dumps(block, ensure_ascii=False, indent=1, default=str)


def _units(block, role: str, numbers: dict[int, int]) -> list[dict]:
    """A block as comparable units: {cat, text} or {cat, media, ref_no}."""
    if not isinstance(block, dict):
        return [{"cat": OTHER, "text": str(block)}]
    found = media_of(block)
    if found is not None:
        return [{"cat": MEDIA, "media": found, "no": numbers.get(id(block))}]
    kind = block.get("type")
    if kind == "tool_result" or "functionResponse" in block or role == "tool":
        inner = block.get("content", block.get("functionResponse", block.get("text")))
        if isinstance(inner, list):
            texts = [str(x.get("text", "")) for x in inner if isinstance(x, dict) and "text" in x]
            units = [{"cat": TOOL_OUTPUT, "text": "\n".join(texts)}] if texts or not any(
                media_of(x) for x in inner) else []
            for x in inner:
                if media_of(x) is not None:
                    units.append({"cat": MEDIA, "media": media_of(x), "no": numbers.get(id(x))})
            return units
        text = inner if isinstance(inner, str) else json.dumps(inner, default=str)
        return [{"cat": TOOL_OUTPUT, "text": text}]
    if kind in ("tool_use", "thinking", "redacted_thinking") or "functionCall" in block \
            or role in ("assistant", "model"):
        return [{"cat": ASSISTANT, "text": _text_of(block)}]
    if "text" in block:
        return [{"cat": PROMPT, "text": block["text"]}]
    return [{"cat": OTHER, "text": _text_of(block)}]


def _side(unit: dict | None, ref_side: str, max_chars: int) -> dict | None:
    if unit is None:
        return None
    if "media" in unit:
        mime, raw = unit["media"]
        kind = "pdf" if mime == "application/pdf" else "image" if mime.startswith("image/") else "file"
        out = {"type": kind, "mime": mime, "bytes": len(raw),
               "ref": f"{ref_side}/{unit['no']}" if unit.get("no") is not None else None}
        if kind == "image":
            size = image_size(raw)
            if size:
                out["w"], out["h"] = size
        elif kind == "pdf":
            out["pages"] = pdf_pages(raw)
        return out
    text = unit["text"]
    return {"type": "text", "text": text[:max_chars], "chars": len(text),
            "tokens": count_tokens(text), "truncated": len(text) > max_chars}


def _numbers(body: dict) -> dict[int, int]:
    """id(block) -> its number in media_list order (same walk)."""
    out: dict[int, int] = {}

    def walk(block):
        if media_of(block) is not None:
            out[id(block)] = len(out)
        for inner in _nested(block):
            walk(inner)

    for block in _system_blocks(body):
        walk(block)
    for _, blocks in _messages(body):
        for block in blocks:
            walk(block)
    return out


def _tool_unit(name: str, tool: dict | None) -> dict | None:
    if tool is None:
        return None
    return {"cat": TOOLS, "text": f"{name}\n" + json.dumps(tool, ensure_ascii=False, indent=1)}


def _sig(block) -> str:
    return json.dumps(block, sort_keys=True, ensure_ascii=False, default=str)


# --- the diff -------------------------------------------------------------------------------

def diff_bodies(before: dict, after: dict, max_chars: int = MAX_CHARS) -> dict:
    """Blocks that differ between the request the agent sent and the one sent upstream."""
    nums = {"before": _numbers(before), "after": _numbers(after)}
    items: list[dict] = []
    unchanged = 0

    def emit(where: str, role_b: str, role_a: str, ub: dict | None, ua: dict | None):
        cat = MEDIA if any(u and "media" in u for u in (ub, ua)) else (ua or ub)["cat"]
        status = "added" if ub is None else "removed" if ua is None else "changed"
        items.append({"where": where, "cat": cat, "status": status,
                      "before": _side(ub, "before", max_chars),
                      "after": _side(ua, "after", max_chars)})

    def compare(where: str, role_b: str, role_a: str, blocks_b: list, blocks_a: list):
        nonlocal unchanged
        sb, sa = [_sig(b) for b in blocks_b], [_sig(b) for b in blocks_a]
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sb, sa, autojunk=False
                                                           ).get_opcodes():
            if tag == "equal":
                unchanged += i2 - i1
                continue
            for k, (bb, ba) in enumerate(zip_longest(blocks_b[i1:i2], blocks_a[j1:j2])):
                ubs = _units(bb, role_b, nums["before"]) if bb is not None else []
                uas = _units(ba, role_a, nums["after"]) if ba is not None else []
                at = f"{where} · block {(j1 if ba is not None else i1) + k}"
                for ub, ua in zip_longest(ubs, uas):
                    emit(at, role_b, role_a, ub, ua)

    compare("system", "system", "system", _system_blocks(before), _system_blocks(after))
    mb, ma = _messages(before), _messages(after)
    for i, (m_b, m_a) in enumerate(zip_longest(mb, ma)):
        role_b, blocks_b = m_b if m_b else ("", [])
        role_a, blocks_a = m_a if m_a else ("", [])
        compare(f"messages[{i}] {role_a or role_b}", role_b, role_a, blocks_b, blocks_a)

    tools_b = {t.get("name") or t.get("function", {}).get("name") or str(n): t
               for n, t in enumerate(before.get("tools") or []) if isinstance(t, dict)}
    tools_a = {t.get("name") or t.get("function", {}).get("name") or str(n): t
               for n, t in enumerate(after.get("tools") or []) if isinstance(t, dict)}
    for name in [*tools_b, *(n for n in tools_a if n not in tools_b)]:
        tb, ta = tools_b.get(name), tools_a.get(name)
        if tb is not None and ta is not None and _sig(tb) == _sig(ta):
            unchanged += 1
            continue
        emit(f"tools · {name}", "", "", _tool_unit(name, tb), _tool_unit(name, ta))

    meta = {k: [before.get(k), after.get(k)] for k in ("model",) if before.get(k) != after.get(k)}
    return {"items": items, "unchanged": unchanged, "meta": meta,
            "counts": {c: sum(1 for i in items if i["cat"] == c)
                       for c in (PROMPT, TOOL_OUTPUT, MEDIA, TOOLS, ASSISTANT, OTHER)}}
