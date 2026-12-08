"""Trim long command output (test runs, builds) and search results.

Keeps the lines that matter most for fixing code, in this priority order, until the token
budget is used: the end of the output (test summaries, final error), lines that look like
errors with a little context, then the beginning. Every dropped run becomes one marker.
"""

import re

from tokencut.tokens import count_tokens

_ERROR = re.compile(
    r"error|exception|traceback|failed|failure|assert|fatal|panic|warning|"
    r"\bE\s{2,}|^\s*File \"|^FAIL|^ERROR",
    re.IGNORECASE,
)
TAIL_LINES = 40
HEAD_LINES = 15
ERROR_CONTEXT = 2  # lines kept before and after an error line
# Tables (CSV / TSV / Markdown) are never cut with head / tail: the answer can sit in any
# middle row (docs/ATTACHMENTS_PLAN.md, step 2).
TABLE_SAMPLE_LINES = 40
TABLE_MIN_LINES = 5
TABLE_SHARE = 0.8  # share of sampled lines with the same number of delimiters
_TABLE_DELIMITERS = (",", "\t", "|", ";")
_READ_PREFIX = re.compile(r"^\s*\d+→")  # Claude Code's Read line numbers


def looks_like_table(text: str) -> bool:
    """Most lines carry the same number (>= 2) of one delimiter: CSV, TSV, Markdown table."""
    lines = [_READ_PREFIX.sub("", line, count=1) for line in text.split("\n")]
    lines = [line for line in lines if line.strip()][:TABLE_SAMPLE_LINES]
    if len(lines) < TABLE_MIN_LINES:
        return False
    for delimiter in _TABLE_DELIMITERS:
        counts = [line.count(delimiter) for line in lines]
        common = max(sorted(set(counts)), key=counts.count)
        if common >= 2 and counts.count(common) >= TABLE_SHARE * len(lines):
            return True
    return False


def _priority_order(lines: list[str]) -> list[int]:
    """Line indexes in the order we want to keep them (no duplicates)."""
    order: list[int] = []
    seen: set[int] = set()

    def push(i: int) -> None:
        if 0 <= i < len(lines) and i not in seen:
            seen.add(i)
            order.append(i)

    for i in range(len(lines) - 1, max(-1, len(lines) - 1 - TAIL_LINES), -1):
        push(i)
    for i, line in enumerate(lines):
        if _ERROR.search(line):
            for k in range(i - ERROR_CONTEXT, i + ERROR_CONTEXT + 1):
                push(k)
    for i in range(min(HEAD_LINES, len(lines))):
        push(i)
    return order


def trim_output(text: str, budget_tokens: int, what: str = "output") -> str | None:
    """Trimmed text within roughly budget_tokens, or None if no trim is needed/possible."""
    # [#20] LOG / SEARCH / NON-PYTHON FILE TRIMMING (called from [#18]); works for any language
    #   Budget = tier fraction x size (moderate 35%). Lines are kept in PRIORITY ORDER
    #   (_priority_order) until the budget is used:
    #     1. the last 40 lines   (pytest summary "3 failed, 40 passed", the final error)
    #     2. every line that looks like an error (error / traceback / failed / assert / E   ...)
    #        plus 2 lines of context before and after
    #     3. the first 15 lines  (the command's header, what was run)
    #   Then the kept lines are printed in their ORIGINAL order, and every dropped run becomes
    #   "[TokenCut: N lines of command output omitted]".
    #   Why this order: to fix code the agent needs the failures and the summary, not the
    #   hundreds of "PASSED" lines in the middle.
    if count_tokens(text) <= budget_tokens:
        return None
    lines = text.split("\n")
    keep: set[int] = set()
    used = 0
    for i in _priority_order(lines):
        cost = count_tokens(lines[i]) + 1
        if used + cost > budget_tokens:
            continue  # a shorter line further down the priority list may still fit
        keep.add(i)
        used += cost

    out: list[str] = []
    i = 0
    while i < len(lines):
        if i in keep:
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < len(lines) and j not in keep:
            j += 1
        out.append(f"[TokenCut: {j - i} lines of {what} omitted]")
        i = j
    result = "\n".join(out)
    return result if count_tokens(result) < count_tokens(text) else None
