"""Results recorder for the with / without TokenCut test (see docs/WITH_WITHOUT_TEST_PLAN.md).

One JSON line per session in eval/results/with_without/runs/<type>.jsonl (numbers and verdicts only,
no prompts, code or keys). The analysis script reads these lines.

Fields (agreed in the plan, section 13):
  run_id, type, task_id, arm (without | with), phase, started_at, ended_at, wall_s,
  claude_code_version, tokencut_commit, model_requested, model_used, ode_arm, trim_mode, trim_tier,
  turns [ {turn, kind, requests, input, output, cache_read, cache_write, tokens_before, tokens_after,
           cost_usd, time_to_first_token_s, total_s, ok} ],
  totals { requests, input, output, cache_read, cache_write, tokens_before, tokens_after,
           cost_usd, warm_start_cost_usd, latency_added_s, wall_s },
  verdict { passed, rule, detail }, final_answer_chars, patch_files, patch_lines,
  notes (agent confusion, re-reads, errors)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/results/with_without/runs"


@dataclass
class Turn:
    turn: int
    kind: str  # explain | fix | tests | feature | refactor | run_action | question
    requests: int = 0
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    cost_usd: float = 0.0
    time_to_first_token_s: float | None = None
    total_s: float = 0.0
    ok: bool = True


@dataclass
class Session:
    run_id: str
    type: str
    task_id: str
    arm: str  # "without" or "with"
    phase: int  # 1 = without phase, 2 = with phase
    started_at: str
    ended_at: str
    claude_code_version: str
    tokencut_commit: str
    model_requested: str
    model_used: str
    ode_arm: str | None = None  # with arm only
    trim_mode: str | None = None
    trim_tier: str | None = None
    turns: list[Turn] = field(default_factory=list)
    totals: dict = field(default_factory=dict)
    verdict: dict = field(default_factory=dict)  # {passed, rule, detail}
    final_answer_chars: int = 0
    patch_files: int = 0
    patch_lines: int = 0
    notes: str = ""


def totals_of(turns: list[Turn], warm_start_cost: float, wall_s: float) -> dict:
    keys = ("requests", "input", "output", "cache_read", "cache_write",
            "tokens_before", "tokens_after")
    out = {k: sum(getattr(t, k) for t in turns) for k in keys}
    out["cost_usd"] = round(sum(t.cost_usd for t in turns), 6)
    out["warm_start_cost_usd"] = round(warm_start_cost, 6)
    out["wall_s"] = round(wall_s, 3)
    return out


def append(session: Session) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{session.type}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(session), ensure_ascii=False) + "\n")
    return path
