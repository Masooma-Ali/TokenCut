"""The hidden model connector: a private LiteLLM install that delivers Claude and GPT requests.

The user never sees LiteLLM: `tokencut setup` installs a pinned version into
~/.tokencut/litellm-venv (its dependencies would clash with TokenCut's), the config is generated
from ~/.tokencut/config.json, and `tokencut` runs it as a child process on 127.0.0.1.
Claude requests keep the user's Claude Code login (LiteLLM forwards it to Anthropic); GPT
requests use LiteLLM's ChatGPT plan login (~/.config/litellm/chatgpt/auth.json).
If the connector is missing or down, Claude requests go straight to Anthropic (fail open).
"""

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from tokencut import userconfig

# [#74] HIDDEN LiteLLM CONNECTOR: private venv (~/.tokencut/litellm-venv) with a pinned LiteLLM,
# generated config (config_dict), run as a child process on 127.0.0.1 by launch.py [#72].
# Gateway -> LiteLLM -> Anthropic (Claude login forwarded) or ChatGPT (LiteLLM's own login).
# LiteLLM down -> the gateway sends Claude requests straight to Anthropic [#35] (fail open).
LITELLM_VERSION = "1.109.1"  # keep equal to deploy/litellm/requirements.txt (tested)
PYTHON_FOR_UV = "3.11"
_BIN, _EXE = ("Scripts", ".exe") if os.name == "nt" else ("bin", "")
CHATGPT_AUTH = Path.home() / ".config" / "litellm" / "chatgpt" / "auth.json"
Runner = Callable[..., subprocess.CompletedProcess]


def venv_dir() -> Path:
    return userconfig.home() / "litellm-venv"


def _python() -> Path:
    return venv_dir() / _BIN / f"python{_EXE}"


def executable() -> Path:
    override = os.environ.get("TOKENCUT_LITELLM")
    return Path(override) if override else venv_dir() / _BIN / f"litellm{_EXE}"


def _stamp() -> Path:
    return venv_dir() / "tokencut-litellm-version"


def installed() -> bool:
    """The pinned version is installed (a TokenCut update with a new pin reinstalls it)."""
    if os.environ.get("TOKENCUT_LITELLM"):
        return executable().exists()
    stamp = _stamp()
    return (executable().exists() and stamp.exists()
            and stamp.read_text(encoding="utf-8").strip() == LITELLM_VERSION)


def install_commands(uv: str | None) -> list[list[str]]:
    target = str(venv_dir())
    package = f"litellm[proxy]=={LITELLM_VERSION}"
    if uv:  # much faster, and brings its own Python if the machine has none
        return [[uv, "venv", "--quiet", "--allow-existing", "--python", PYTHON_FOR_UV, target],
                [uv, "pip", "install", "--quiet", "--python", str(_python()), package]]
    return [[sys.executable, "-m", "venv", target],
            [str(_python()), "-m", "pip", "install", "--quiet", "--upgrade", "pip"],
            [str(_python()), "-m", "pip", "install", "--quiet", package]]


def setup_log() -> Path:
    return userconfig.home() / "setup.log"


def install(run: Runner = subprocess.run) -> bool:
    """Install the pinned connector. The tools' output goes to setup.log, not the screen."""
    venv_dir().parent.mkdir(parents=True, exist_ok=True)
    log = setup_log()
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("", encoding="utf-8")
    for command in install_commands(shutil.which("uv")):
        done = run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"$ {' '.join(command)}\n{done.stdout or ''}{done.stderr or ''}\n")
        if done.returncode != 0:
            return False
    _stamp().parent.mkdir(parents=True, exist_ok=True)
    _stamp().write_text(LITELLM_VERSION, encoding="utf-8")
    return True


def config_dict(config: dict) -> dict:
    """LiteLLM proxy config: Claude always (Claude Code login forwarded), GPT if enabled."""
    models = []
    if config["chatgpt"]["enabled"] and config["chatgpt"].get("auth") == "api_key":
        models += [{"model_name": name,
                    "litellm_params": {"model": f"openai/{name}",
                                       "api_key": "os.environ/OPENAI_API_KEY"}}
                   for name in config["chatgpt"]["models"]]
    elif config["chatgpt"]["enabled"]:
        models += [{"model_name": name, "model_info": {"mode": "responses"},
                    "litellm_params": {"model": f"chatgpt/{name}"}}
                   for name in config["chatgpt"]["models"]]
    # Claude Code sends plain names like claude-haiku-5-5. With an API key the connector holds
    # the key (by environment name only); otherwise Claude Code's own login is forwarded.
    claude_key = ({"api_key": "os.environ/ANTHROPIC_API_KEY"}
                  if config.get("claude", {}).get("auth") == "api_key" else {})
    models += [{"model_name": "claude-*",
                "litellm_params": {"model": "anthropic/claude-*", **claude_key}},
               {"model_name": "anthropic/*",
                "litellm_params": {"model": "anthropic/*", **claude_key}}]
    return {
        "model_list": models,
        # Claude Code sends Anthropic-only fields (thinking, cache_control, ...); drop what GPT
        # rejects.
        "litellm_settings": {"drop_params": True},
        # No hidden retries: a rate limit (429) from the provider goes straight to Claude Code,
        # which retries with the provider's own retry-after. LiteLLM's two retries only added
        # ~7 s to Claude Code's start-up check, which always gets a 429 on some plans.
        "router_settings": {"num_retries": 0},
        "general_settings": {
            "master_key": "os.environ/LITELLM_MASTER_KEY",  # never the key itself
            # Forward anthropic-beta and x-* headers (Claude Code's beta flags, e.g. 1h cache).
            "forward_client_headers_to_llm_api": True,
        },
    }


def write_config(config: dict) -> Path:
    """Write the generated config (JSON is valid YAML, so no YAML library is needed)."""
    path = userconfig.home() / "litellm_config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config_dict(config), indent=2) + "\n", encoding="utf-8")
    return path


def url(config: dict) -> str:
    return f"http://127.0.0.1:{config['litellm']['port']}"


def command(config: dict) -> list[str]:
    config_file = os.environ.get("TOKENCUT_LITELLM_CONFIG") or str(write_config(config))
    return [str(executable()), "--config", config_file, "--host", "127.0.0.1",
            "--port", str(config["litellm"]["port"])]


def process_env(environ: dict[str, str]) -> dict[str, str]:
    # UTF-8: LiteLLM's banner crashes a cp1252 Windows console otherwise.
    env = {**environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    master = userconfig.key("litellm", create=False)
    if master:
        env["LITELLM_MASTER_KEY"] = master
    for name, variable in (("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY")):
        value = userconfig.key(name, create=False)
        if value:
            env.setdefault(variable, value)
    return env


def chatgpt_logged_in() -> bool:
    """A finished ChatGPT sign-in: the file holds an access and a refresh token (an interrupted
    sign-in leaves an empty or half-written file; an old access token is renewed by itself)."""
    try:
        data = json.loads(CHATGPT_AUTH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and bool(data.get("access_token") and data.get("refresh_token"))


def gpt_ready(config: dict, connector_url: str | None) -> bool:
    """GPT models can be used now: connector running and the chosen login / key present."""
    if not (connector_url and config["chatgpt"]["enabled"]):
        return False
    if config["chatgpt"].get("auth") == "api_key":
        return bool(userconfig.key("openai", create=False))
    return chatgpt_logged_in()


def parse_device_code(lines: list[str]) -> tuple[str, str] | None:
    """(link, code) from the sign-in output, once both have been printed."""
    text = "\n".join(lines)
    link = re.search(r"https?://\S+", text)
    code = re.search(r"code:\s*([A-Z0-9]{3,}(?:-[A-Z0-9]{3,})+)", text)
    return (link.group(0), code.group(1)) if link and code else None


def chatgpt_login(show: Callable[[str, str], None]) -> bool:
    """ChatGPT device-code sign-in. `show(link, code)` is called once the code is known; the
    token stays in LiteLLM's own file. Ctrl+C cancels and removes a half-written login."""
    code = ("from litellm.llms.chatgpt.authenticator import Authenticator; "
            "Authenticator().get_access_token()")
    proc = subprocess.Popen([str(_python()), "-c", code], env=process_env(dict(os.environ)),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    seen: list[str] = []
    shown = False
    try:
        for line in proc.stdout or []:
            seen.append(line.rstrip())
            if not shown and (found := parse_device_code(seen)):
                show(*found)
                shown = True
        return proc.wait() == 0 and chatgpt_logged_in()
    except KeyboardInterrupt:
        proc.terminate()
        if not chatgpt_logged_in():
            CHATGPT_AUTH.unlink(missing_ok=True)
        return False
