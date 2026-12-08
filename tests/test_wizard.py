"""`tokencut setup` with every outside step faked (no installs, no logins, no network)."""

# [TEST GUIDE] `tokencut setup` [#71] with every outside step faked (no installs, logins, network).
#  How to read a run: `pytest -q tests/test_wizard.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

import io
import json

import pytest

from tokencut import userconfig
from tokencut.ui import Console
from tokencut.wizard import run_setup


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENCUT_HOME", str(tmp_path / "tc"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    return tmp_path / "tc"


def no_input(question):
    raise EOFError


def setup(answers=(), secrets=(), **overrides):
    """Run setup; `answers` feed the numbered questions, `secrets` the hidden key prompts."""
    stream = io.StringIO()
    replies, hidden = iter(answers), iter(secrets)
    console = Console(stream=stream, ask=lambda q: next(replies, ""),
                      secret=lambda q: next(hidden, ""))
    kwargs = {"console": console, "which": lambda name: "/usr/bin/claude",
              "install_connector": lambda: True, "connector_ready": lambda: False,
              "chatgpt_ready": lambda: False, "chatgpt_login": lambda show: True,
              "download_router": lambda: True, "install_claude": lambda: True,
              "claude_login": lambda: {"logged_in": True, "plan": "pro"}}
    kwargs.update(overrides)
    return run_setup(**kwargs), stream.getvalue()


def test_missing_claude_code_is_installed_when_the_user_agrees(home):
    present = {"yes": False}

    def install():
        present["yes"] = True
        return True

    code, text = setup(answers=["y"], which=lambda name: "/x/claude" if present["yes"] else None,
                       install_claude=install)
    assert code == 0 and present["yes"]
    assert "Claude Code installed" in text and "sign in the first time" in text


def test_enter_installs_claude_code_by_default(home):
    present = {"yes": False}
    code, _ = setup(which=lambda name: "/x/claude" if present["yes"] else None,
                       install_claude=lambda: present.update(yes=True) or True)
    assert code == 0 and present["yes"]


def test_declining_the_claude_code_install_prints_the_command(home):
    code, text = setup(answers=["n"], which=lambda name: None, os_name="posix")
    assert code == 1 and "https://claude.ai/install.sh" in text
    assert not (home / "config.json").exists()


def test_a_failed_claude_code_install_points_to_the_log(home):
    code, text = setup(answers=["y"], which=lambda name: None, install_claude=lambda: False)
    assert code == 1 and "setup.log" in text and "https://claude.ai/install" in text


def test_claude_code_off_path_is_found_and_used(home, tmp_path):
    (tmp_path / ".local" / "bin").mkdir(parents=True)
    (tmp_path / ".local" / "bin" / "claude").write_text("")
    code, text = setup(which=lambda name: None, os_name="posix")
    assert code == 0 and "not on your PATH yet" in text and "install.sh" not in text


def test_find_claude_prefers_path_then_the_official_folder(home, tmp_path):
    from tokencut.wizard import find_claude

    assert find_claude(lambda name: "/usr/bin/claude", "posix") == "/usr/bin/claude"
    assert find_claude(lambda name: None, "posix") is None
    (tmp_path / ".local" / "bin").mkdir(parents=True)
    exe = tmp_path / ".local" / "bin" / "claude"
    exe.write_text("")
    assert find_claude(lambda name: None, "posix") == str(exe)


def test_pressing_enter_everywhere_gives_claude_plan_only(home):
    code, text = setup()
    config = json.loads((home / "config.json").read_text())
    assert code == 0 and config["litellm"]["enabled"] and not config["chatgpt"]["enabled"]
    assert config["claude"]["auth"] == "login"
    assert (home / "litellm_config.yaml").exists()
    assert userconfig.key("tokencut", create=False) and userconfig.key("litellm", create=False)
    assert "pro plan" in text.lower() and "TokenCut is ready" in text


def test_nothing_to_ask_without_a_terminal(home):
    stream = io.StringIO()
    console = Console(stream=stream, ask=no_input, secret=no_input)
    code = run_setup(console=console, which=lambda name: "/usr/bin/claude",
                     install_connector=lambda: True, connector_ready=lambda: False,
                     chatgpt_ready=lambda: False, chatgpt_login=lambda show: True,
                     download_router=lambda: True, claude_login=lambda: {"logged_in": False})
    assert code == 0 and not userconfig.load()["chatgpt"]["enabled"]
    assert "will ask you to sign in" in stream.getvalue()


def test_chatgpt_plan_sign_in_shows_link_and_code(home):
    state = {"in": False}

    def login(show):
        show("https://auth.openai.com/codex/device", "WA47-WGSDA")
        state["in"] = True
        return True

    code, text = setup(answers=["", "2"], chatgpt_ready=lambda: state["in"], chatgpt_login=login)
    config = userconfig.load()
    assert code == 0 and config["chatgpt"]["enabled"] and config["chatgpt"]["auth"] == "plan"
    assert "gpt-6.1-sol" in (home / "litellm_config.yaml").read_text()
    assert "https://auth.openai.com/codex/device" in text and "WA47-WGSDA" in text


def test_an_existing_chatgpt_login_is_reused_without_asking_again(home):
    called = []
    code, text = setup(answers=["", "2"], chatgpt_ready=lambda: True,
                       chatgpt_login=lambda show: called.append(1) or True)
    assert code == 0 and not called and userconfig.load()["chatgpt"]["enabled"]
    assert "signed in" in text.lower()


def test_cancelled_chatgpt_sign_in_leaves_gpt_off(home):
    code, text = setup(answers=["", "2"], chatgpt_login=lambda show: False)
    assert code == 0 and not userconfig.load()["chatgpt"]["enabled"]
    assert "GPT models are off" in text


def test_gpt_with_an_openai_api_key(home):
    code, text = setup(answers=["", "3"], secrets=["sk-proj-abc123"])
    config = userconfig.load()
    assert code == 0 and config["chatgpt"]["enabled"] and config["chatgpt"]["auth"] == "api_key"
    assert userconfig.key("openai", create=False) == "sk-proj-abc123"
    assert "openai/gpt-6.1-sol" in (home / "litellm_config.yaml").read_text()
    assert "sk-proj-abc123" not in text and "sk-proj-abc123" not in (
        home / "litellm_config.yaml").read_text() + (home / "config.json").read_text()


def test_claude_with_an_anthropic_api_key(home):
    code, text = setup(answers=["2"], secrets=["sk-ant-api03-xyz"])
    config = userconfig.load()
    assert code == 0 and config["claude"]["auth"] == "api_key"
    assert userconfig.key("anthropic", create=False) == "sk-ant-api03-xyz"
    assert "sk-ant-api03-xyz" not in text and "API key" in text


def test_a_key_of_the_wrong_kind_is_refused_then_login_is_kept(home):
    code, text = setup(answers=["2"], secrets=["hello", "world", "again"])
    assert code == 0 and userconfig.load()["claude"]["auth"] == "login"
    assert userconfig.key("anthropic", create=False) is None
    assert "does not look like" in text


def test_failures_leave_a_working_claude_setup(home):
    code, text = setup(answers=["", "2"], install_connector=lambda: False,
                       download_router=lambda: False)
    config = userconfig.load()
    assert code == 0
    assert not config["litellm"]["enabled"] and not config["chatgpt"]["enabled"]
    assert config["gateway"]["prompt_brief"] is False
    assert "setup.log" in text


def test_raw_tool_output_never_reaches_the_screen(home):
    _, text = setup()
    assert "Downloading bytes" not in text and "pip" not in text.lower()
    assert "\x1b" not in text  # piped: no colour codes


def test_prompt_model_is_downloaded_for_ode_even_without_briefs(home):
    config = userconfig.load()
    config["gateway"]["prompt_brief"] = False
    userconfig.save(config)
    asked = []
    code, text = setup(download_router=lambda: asked.append(1) or True)
    assert code == 0 and asked and "Claude models only" in text


def test_ode_survives_a_failed_prompt_model_download(home):
    code, text = setup(download_router=lambda: False)
    assert code == 0 and userconfig.load()["ode"]["mode"] == "on"
    assert "ODE" in text and "retried" in text


def test_flags_skip_the_questions(home):
    code, text = setup(chatgpt="skip", claude="login")
    assert code == 0 and "Choose" not in text


def test_claude_plan_hint_is_capitalised_in_the_question(home):
    stream = io.StringIO()
    console = Console(stream=stream, ask=lambda q: "", secret=lambda q: "")
    run_setup(console=console, which=lambda name: "/x/claude", install_connector=lambda: True,
              connector_ready=lambda: True, chatgpt_ready=lambda: False,
              chatgpt_login=lambda show: True, download_router=lambda: True,
              install_claude=lambda: True,
              claude_login=lambda: {"logged_in": True, "plan": "pro",
                                    "source": "claude_code_login"})
    assert "signed in: Pro plan" in stream.getvalue()


def test_key_prompts_say_how_to_skip(home):
    asked = []
    stream = io.StringIO()
    console = Console(stream=stream, ask=lambda q: "3" if "Choose" in q and asked else (
        asked.append(1) or ""), secret=lambda q: asked.append(q) or "")
    run_setup(console=console, which=lambda name: "/x/claude", install_connector=lambda: True,
              connector_ready=lambda: True, chatgpt_ready=lambda: False,
              chatgpt_login=lambda show: True, download_router=lambda: True,
              install_claude=lambda: True, claude_login=lambda: {"logged_in": False})
    prompts = [a for a in asked if isinstance(a, str)]
    assert prompts and all("Enter to skip" in p for p in prompts)
