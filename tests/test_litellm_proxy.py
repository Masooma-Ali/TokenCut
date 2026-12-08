"""Hidden model connector: pinned install, generated config, no secrets in files."""

# [TEST GUIDE] Hidden LiteLLM connector [#74]: pinned version, generated config, binds locally,
#  no secrets written to files.
#  How to read a run: `pytest -q tests/test_litellm_proxy.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

import json
import subprocess
from pathlib import Path

import pytest

from tokencut import litellm_proxy, userconfig


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENCUT_HOME", str(tmp_path))
    monkeypatch.delenv("TOKENCUT_LITELLM", raising=False)
    monkeypatch.delenv("TOKENCUT_LITELLM_CONFIG", raising=False)
    return tmp_path


def test_pin_matches_deploy_requirements():
    deploy = Path(__file__).resolve().parents[1] / "deploy" / "litellm" / "requirements.txt"
    assert f"litellm[proxy]=={litellm_proxy.LITELLM_VERSION}" in deploy.read_text()


def test_config_claude_only_and_with_chatgpt(home):
    config = userconfig.load()
    names = [m["model_name"] for m in litellm_proxy.config_dict(config)["model_list"]]
    assert names == ["claude-*", "anthropic/*"]
    config["chatgpt"]["enabled"] = True
    models = litellm_proxy.config_dict(config)["model_list"]
    assert models[0] == {"model_name": "gpt-6.1-sol", "model_info": {"mode": "responses"},
                         "litellm_params": {"model": "chatgpt/gpt-6.1-sol"}}
    secret = userconfig.key("litellm")
    written = litellm_proxy.write_config(config).read_text()
    assert json.loads(written)["general_settings"]["master_key"] == "os.environ/LITELLM_MASTER_KEY"
    assert secret not in written


def test_command_binds_locally(home):
    cmd = litellm_proxy.command(userconfig.load())
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "8788"
    assert Path(cmd[cmd.index("--config") + 1]).exists()


def test_install_writes_stamp_only_on_success(home, monkeypatch):
    monkeypatch.setattr(litellm_proxy.shutil, "which", lambda name: None)
    calls = []

    def ok(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    assert not litellm_proxy.installed()
    assert litellm_proxy.install(run=ok)
    assert any(f"litellm[proxy]=={litellm_proxy.LITELLM_VERSION}" in c for c in calls[-1])
    assert (litellm_proxy.venv_dir() / "tokencut-litellm-version").read_text() == \
        litellm_proxy.LITELLM_VERSION
    (litellm_proxy.venv_dir() / "tokencut-litellm-version").unlink()
    assert not litellm_proxy.install(run=lambda c, **kw: subprocess.CompletedProcess(c, 1))
    assert not (litellm_proxy.venv_dir() / "tokencut-litellm-version").exists()


def test_installed_needs_matching_version(home):
    exe = litellm_proxy.executable()
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    stamp = litellm_proxy.venv_dir() / "tokencut-litellm-version"
    stamp.write_text("0.0.1")
    assert not litellm_proxy.installed()  # a TokenCut update with a new pin reinstalls
    stamp.write_text(litellm_proxy.LITELLM_VERSION)
    assert litellm_proxy.installed()


def test_uv_install_commands(home):
    commands = litellm_proxy.install_commands("/usr/bin/uv")
    assert commands[0][:2] == ["/usr/bin/uv", "venv"] and commands[1][:3] == ["/usr/bin/uv", "pip",
                                                                              "install"]


def test_connector_does_not_retry_rate_limits_itself(home):
    # A 429 goes straight to Claude Code (its own retry honours retry-after); LiteLLM's two
    # hidden retries only added ~7 s to Claude Code's start-up check.
    config = litellm_proxy.config_dict(userconfig.load())
    assert config["router_settings"]["num_retries"] == 0


def test_chatgpt_login_must_be_complete(home, monkeypatch):
    auth = home / "auth.json"
    monkeypatch.setattr(litellm_proxy, "CHATGPT_AUTH", auth)
    assert not litellm_proxy.chatgpt_logged_in()                      # no file
    auth.write_text("")
    assert not litellm_proxy.chatgpt_logged_in()                      # empty (interrupted)
    auth.write_text('{"access_token": "", "refresh_token": ""}')
    assert not litellm_proxy.chatgpt_logged_in()                      # half-finished
    auth.write_text("{not json")
    assert not litellm_proxy.chatgpt_logged_in()
    auth.write_text('{"access_token": "a", "refresh_token": "r", "expires_at": 1}')
    assert litellm_proxy.chatgpt_logged_in()                          # an old token refreshes


def test_gpt_with_an_openai_api_key_uses_the_key_not_the_plan(home):
    config = userconfig.load()
    config["chatgpt"].update(enabled=True, auth="api_key")
    models = litellm_proxy.config_dict(config)["model_list"]
    assert models[0] == {"model_name": "gpt-6.1-sol",
                         "litellm_params": {"model": "openai/gpt-6.1-sol",
                                            "api_key": "os.environ/OPENAI_API_KEY"}}


def test_claude_with_an_api_key_passes_it_to_the_connector_by_name_only(home):
    config = userconfig.load()
    config["claude"]["auth"] = "api_key"
    userconfig.store_key("anthropic", "sk-ant-secret")
    written = litellm_proxy.write_config(config).read_text()
    assert "os.environ/ANTHROPIC_API_KEY" in written and "sk-ant-secret" not in written
    env = litellm_proxy.process_env({})
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-secret"


def test_gpt_ready_by_login_kind(home, monkeypatch):
    config = userconfig.load()
    config["chatgpt"]["enabled"] = True
    monkeypatch.setattr(litellm_proxy, "chatgpt_logged_in", lambda: True)
    assert litellm_proxy.gpt_ready(config, "http://127.0.0.1:8788")
    assert not litellm_proxy.gpt_ready(config, None)                  # connector not running
    config["chatgpt"]["auth"] = "api_key"
    assert not litellm_proxy.gpt_ready(config, "http://127.0.0.1:8788")   # no key stored
    userconfig.store_key("openai", "sk-proj-x")
    assert litellm_proxy.gpt_ready(config, "http://127.0.0.1:8788")


def test_install_output_goes_to_a_log_not_the_screen(home, monkeypatch, capsys):
    monkeypatch.setattr(litellm_proxy.shutil, "which", lambda name: None)
    seen = {}

    def noisy(command, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(command, 0, stdout="lots of pip output", stderr="")

    assert litellm_proxy.install(run=noisy)
    assert seen["capture_output"] is True
    assert "lots of pip output" in (home / "setup.log").read_text()
    assert capsys.readouterr().out == ""


def test_device_code_is_parsed_from_the_login_output():
    lines = ["Sign in with ChatGPT using device code:",
             "1) Visit https://auth.openai.com/codex/device",
             "2) Enter code: WA47-WGSDA", "Device codes are a common phishing target."]
    assert litellm_proxy.parse_device_code(lines) == ("https://auth.openai.com/codex/device",
                                                      "WA47-WGSDA")
    assert litellm_proxy.parse_device_code(lines[:1]) is None
