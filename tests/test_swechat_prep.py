"""SWE-chat preprocessing for the prompt router: machine prompts, label mapping, dedup, split."""

# [TEST GUIDE] SWE-chat preprocessing for router training (machine prompts, labels, dedup, split).
#  How to read a run: `pytest -q tests/test_swechat_prep.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

from eval.prompt_router.swechat_prep import (
    cut,
    dedupe,
    is_machine,
    repo_split,
    strip_markup,
    target_label,
)


def test_machine_generated_prompts_are_recognised():
    for text in (
        "<command-name>/clear</command-name>\n<command-message>clear</command-message>",
        "[Request interrupted by user for tool use]",
        "/review the latest fix",
        "<environment_context>\n<cwd>/repo</cwd>\n</environment_context>",
        "<turn_aborted> The user interrupted the previous turn on purpose.",
        ">>> APPROVAL REQUEST START\nPlanned action JSON:",
        "The Codex agent has requested the following next action:",
        "[delegate worktree]\nRun all file edits inside this worktree",
        "[Image: image/png]",
        "   ",
        '"[delegate worktree]\nRun all file edits inside this worktree',
        "# AGENTS.md instructions for /Users/x/repo\n<INSTRUCTIONS>",
        'Another Claude session sent a message:\n<teammate-message teammate_id="a">hi</teammate-message>',
        '[162] tool exec call: const patch = "*** Begin Patch',
        "[67] tool exec result: Script completed\nWall time 5.0 seconds",
        '[111] tool exec_command call: {"cmd":"rtk proxy curl -sS"}',
        "Task done.\n<usage><total_tokens>120</total_tokens><tool_uses>3</tool_uses></usage>",
    ):
        assert is_machine(text), text
    for text in ("yes", "commit and push", "fix the failing login test",
                 "<image name=[Image #1]> the button overlaps the sidebar, fix it"):
        assert not is_machine(text), text


def test_markup_is_removed_but_the_request_kept():
    assert strip_markup("<image name=[Image #1]> the button overlaps, fix it") == \
        "the button overlaps, fix it"
    assert strip_markup("look [Image #2] here") == "look here"


def test_long_prompts_keep_head_and_tail():
    text = "A" * 3000 + "please fix this"
    out = cut(text, 2000)
    assert len(out) <= 2010 and out.startswith("A") and out.endswith("please fix this")
    assert cut("short", 2000) == "short"


def test_target_labels():
    assert target_label("debug", "non_pushback") == "bugfix"
    assert target_label("create new code", "non_pushback") == "feature"
    assert target_label("git", "non_pushback") == "run_action"
    assert target_label("connect", "non_pushback") == "run_action"
    assert target_label("understand", "non_pushback") == "explain"
    assert target_label("other", "non_pushback") == "no_brief"
    # Corrections keep what they ask for ("explain what you did" -> explain); whether a brief is
    # repeated is the gateway's decision, from the conversation, not the classifier's.
    assert target_label("refactor", "correction") == "refactor"
    assert target_label("understand", "correction") == "explain"
    assert target_label("debug", "rejection") == "bugfix"
    assert target_label("debug", "failure_report") == "bugfix"
    assert target_label(None, None) is None  # unlabelled: dropped


def test_dedupe_keeps_one_copy_with_the_majority_label():
    rows = [{"text": "commit and push", "label": "run_action", "repo_id": "a"},
            {"text": "Commit  and push", "label": "run_action", "repo_id": "b"},
            {"text": "commit and push", "label": "no_brief", "repo_id": "c"},
            {"text": "add a flag", "label": "feature", "repo_id": "a"}]
    out = dedupe(rows)
    assert len(out) == 2
    assert next(r for r in out if r["text"].startswith("commit"))["label"] == "run_action"


def test_repo_split_has_no_repo_in_two_splits_and_is_seeded():
    rows = [{"repo_id": f"r{i % 50}", "text": str(i)} for i in range(1000)]
    a, b = repo_split(rows, seed=3), repo_split(rows, seed=3)
    assert a == b
    repos = {name: {r["repo_id"] for r in part} for name, part in a.items()}
    assert not (repos["train"] & repos["dev"]) and not (repos["train"] & repos["test"])
    assert not (repos["dev"] & repos["test"])
    assert sum(len(p) for p in a.values()) == 1000


def test_split_balances_by_capped_size_so_one_huge_repo_cannot_fill_dev():
    rows = [{"repo_id": "huge", "text": f"h{i}"} for i in range(5000)]
    rows += [{"repo_id": f"r{i % 40}", "text": str(i)} for i in range(2000)]
    parts = repo_split(rows, seed=1, weight_cap=100)
    for name in ("dev", "test"):
        repos = {r["repo_id"] for r in parts[name]}
        assert len(repos) >= 3, (name, repos)  # several projects, not just one
