"""The `tokencut` command: version, default launch, argument hand-off, status text."""

# [TEST GUIDE] The `tokencut` command [#70]: default launch, argument hand-off, status, help text.
#  How to read a run: `pytest -q tests/test_cli.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

import pytest

from tokencut import cli


@pytest.fixture
def launched(monkeypatch):
    seen = []
    monkeypatch.setattr("tokencut.launch.main", lambda argv: seen.append(argv) or 0)
    return seen


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("tokencut ")


def test_no_command_opens_claude_code(launched):
    assert cli.main([]) == 0
    assert launched == [["code"]]


@pytest.mark.parametrize("argv", [["code", "--model", "haiku", "-p", "hi"],
                                  ["--model", "haiku", "-p", "hi"]])
def test_claude_arguments_pass_through(launched, argv):
    assert cli.main(argv) == 0
    assert launched == [["code", "--model", "haiku", "-p", "hi"]]


def test_setup_flags(monkeypatch):
    seen = []
    monkeypatch.setattr("tokencut.wizard.run_setup",
                        lambda chatgpt, claude: seen.append((chatgpt, claude)) or 0)
    for argv in (["setup"], ["setup", "--chatgpt"], ["setup", "--no-chatgpt"],
                 ["setup", "--gpt", "api_key", "--claude", "api_key"]):
        assert cli.main(argv) == 0
    assert seen == [(None, None), ("plan", None), ("skip", None), ("api_key", "api_key")]


def test_status_says_added_when_the_prompt_features_add_text():
    health = {"mode": "trim", "tier": "moderate"}
    stats = {"requests": 12, "tokens_total": 275000,
             "trimming": {"tokens_saved_applied": -1764, "tokens_saved_possible": 0},
             "billed_usage": {"input_tokens": 1, "cache_read_tokens": 2,
                              "cache_write_tokens": 3, "output_tokens": 4}}
    text = cli.status_text(health, stats, "http://127.0.0.1:8787")
    assert "tokens added: 1,764 (1% of 275,000)" in text and "-" not in text.split("added")[1][:8]


def test_status_text():
    gateway = "http://127.0.0.1:8787"
    assert "not running" in cli.status_text(None, None, gateway)
    health = {"mode": "trim", "tier": "moderate", "gpt_upstream": "http://127.0.0.1:8788",
              "task_masking": True}
    stats = {"requests": 4, "tokens_total": 1000,
             "trimming": {"tokens_saved_applied": 250, "tokens_saved_possible": 300},
             "billed_usage": {"input_tokens": 10, "cache_read_tokens": 2000,
                              "cache_write_tokens": 30, "output_tokens": 5}}
    text = cli.status_text(health, stats, gateway)
    assert "mode trim" in text and "Claude + GPT" in text and "task_masking" in text
    assert "tokens removed: 250 (25% of 1,000)" in text


def test_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TOKENCUT_HOME", str(tmp_path))
    assert cli.main(["logs"]) == 1
    (tmp_path / "gateway.log").write_text("".join(f"line {i}\n" for i in range(100)))
    assert cli.main(["logs", "-n", "2"]) == 0
    assert capsys.readouterr().out.endswith("line 98\nline 99\n")


def test_status_shows_ode():
    gateway = "http://127.0.0.1:8787"
    health = {"mode": "trim", "tier": "moderate", "ode": "on", "ode_choosing": True,
              "ode_arms": ["haiku-standard", "sonnet-standard"]}
    text = cli.status_text(health, {"requests": 0, "tokens_total": 0,
                                    "trimming": {"tokens_saved_applied": 0,
                                                 "tokens_saved_possible": 0},
                                    "billed_usage": {"input_tokens": 0, "cache_read_tokens": 0,
                                                     "cache_write_tokens": 0, "output_tokens": 0},
                                    "ode_choices": {"by_arm": {"haiku-standard": 2}}}, gateway)
    assert "ODE on: 2 arms" in text and "haiku-standard x2" in text
    health["ode_choosing"] = False
    assert "NOT choosing" in cli.status_text(health, None, gateway)
    assert "ODE" not in cli.status_text({**health, "ode": "off"}, None, gateway)


def test_ode_command_shows_and_sets_the_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TOKENCUT_HOME", str(tmp_path))
    assert cli.main(["ode"]) == 0 and "ODE is on" in capsys.readouterr().out
    assert cli.main(["ode", "shadow"]) == 0
    assert cli.main(["ode"]) == 0 and "ODE is shadow" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["ode", "maybe"])


def test_dashboard_opens_the_live_page_only_when_running(tmp_path, monkeypatch, capsys):
    import webbrowser

    monkeypatch.setenv("TOKENCUT_HOME", str(tmp_path))
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(cli, "_get", lambda url: None)
    assert cli.main(["dashboard"]) == 1 and not opened
    assert "not running" in capsys.readouterr().out
    monkeypatch.setattr(cli, "_get", lambda url: {"status": "ok"})
    assert cli.main(["dashboard"]) == 0
    assert opened == ["http://127.0.0.1:8787/tokencut/"]


def test_force_mode_is_not_reported_as_a_failure():
    from tokencut import launch

    health = {"mode": "trim", "tier": "moderate", "ode": "force",
              "ode_force_arm": "gpt-aggressive", "ode_choosing": False}
    assert "NOT choosing" not in cli.status_text(health, None, "http://127.0.0.1:8787")
    assert "gpt-aggressive" in cli.status_text(health, None, "http://127.0.0.1:8787")
    line = launch._ode_line({"ode": {"mode": "force"}}, health)
    assert "NOT choosing" not in line and "gpt-aggressive" in line


def test_start_screen_fields():
    from tokencut import launch, userconfig

    config = userconfig.load()
    health = {"ode": "on", "ode_choosing": True, "ode_arms": ["a", "b", "c"]}
    fields = dict(launch.summary_fields(config, False, health, "http://127.0.0.1:8787"))
    assert fields["GPT"] == "off" and fields["ODE"] == "on (3 arms)"
    assert fields["Savings"] == "http://127.0.0.1:8787/tokencut/"
    config["chatgpt"]["auth"] = "api_key"
    gpt = dict(launch.summary_fields(config, True, health, "http://127.0.0.1:8787"))["GPT"]
    assert "OpenAI API key" in gpt and "gpt-6.1-sol" in gpt


def _help(capsys, *argv):
    with pytest.raises(SystemExit) as stop:
        cli.main([*argv, "--help"])
    assert stop.value.code == 0
    return capsys.readouterr().out


def test_main_help_explains_the_tool_and_shows_examples(capsys):
    text = _help(capsys)
    assert "tokencut" in text and "Claude Code" in text
    for example in ("tokencut setup", "tokencut status", "tokencut dashboard",
                    "tokencut --model haiku", "tokencut logs connector"):
        assert example in text
    assert "~/.tokencut" in text and "tokencut <command> --help" in text


@pytest.mark.parametrize("command", ["setup", "ode", "dashboard", "status", "logs", "gateway"])
def test_every_command_help_has_examples(capsys, command):
    text = _help(capsys, command)
    assert "Examples:" in text and f"tokencut {command}" in text


def test_setup_help_lists_the_choices_with_examples(capsys):
    text = _help(capsys, "setup")
    for example in ("--claude api_key", "--gpt plan", "--gpt api_key", "--gpt skip"):
        assert example in text
