"""`tokencut` / `tokencut code`: model connector + gateway + Claude Code, in one command.

    tokencut [claude args...]          (python -m tokencut.launch code [claude args...])

Reads ~/.tokencut/config.json (runs `tokencut setup` first if there is none), starts what is
not already running, then opens Claude Code in the current folder wired to the gateway with
the TokenCut key. The model connector (LiteLLM) stays hidden: it delivers Claude requests
(with Claude Code's own login) and, if set up, GPT requests (`/model gpt-6.1-sol`).
Every TOKENCUT_* variable already set in the environment overrides the config.
Live page: http://127.0.0.1:8787/tokencut/   Processes started here stop when Claude Code exits.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from tokencut import litellm_proxy, ui, userconfig


def _up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status < 500
    except OSError:
        return False


def _health(gateway: str) -> dict | None:
    try:
        with urllib.request.urlopen(f"{gateway}/tokencut/health", timeout=2) as response:
            return json.loads(response.read())
    except (OSError, ValueError):
        return None


def _ode_line(config: dict, health: dict | None) -> str:
    """One line on ODE for the start message (what the running gateway really does)."""
    wanted = config.get("ode", {}).get("mode", "on")
    if health is None or "ode" not in health:
        return f"ODE {wanted}"
    if health["ode"] == "off":
        return "ODE off" + (" (the running gateway was started without it; stop it and run "
                            "`tokencut` again)" if wanted != "off" else "")
    if health["ode"] == "force":  # one fixed arm for every request: nothing to choose
        return f"ODE force {health.get('ode_force_arm')} (every request uses this arm)"
    if not health.get("ode_choosing"):
        return (f"ODE {health['ode']} but NOT choosing (prompt model or prior unavailable; "
                "see `tokencut logs`)")
    return f"ODE {health['ode']} ({len(health['ode_arms'])} arms)"


def summary_fields(config: dict, gpt_ready: bool, health: dict | None,
                   gateway: str) -> list[tuple[str, str]]:
    """What the start screen shows: one short value per line."""
    claude = "Anthropic API key" if config.get("claude", {}).get("auth") == "api_key" else "plan"
    gpt = ("OpenAI API key" if config["chatgpt"].get("auth") == "api_key"
           else "ChatGPT plan") + f" (/model {config['chatgpt']['models'][0]})"
    gw = config["gateway"]
    return [("Claude", claude),
            ("GPT", gpt if gpt_ready else "off"),
            ("Trimming", f"{gw['mode']} ({gw['tier']})"),
            ("ODE", _ode_line(config, health).removeprefix("ODE ")),
            ("Savings", f"{gateway}/tokencut/")]


def _wait(url: str, what: str, seconds: int) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if _up(url):
            return
        time.sleep(0.5)
    log = userconfig.home() / f"{what}.log"
    ui.Console().fail(f"The {what} did not start within {seconds}s", f"see {log}")
    raise SystemExit(1)


def _start(cmd: list[str], env: dict[str, str], log_name: str) -> subprocess.Popen:
    userconfig.home().mkdir(parents=True, exist_ok=True)
    log = (userconfig.home() / log_name).open("ab")
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)


def _start_connector(config: dict, env: dict[str, str],
                     started: list[subprocess.Popen],
                     console: ui.Console | None = None) -> str | None:
    """The connector's URL once it runs, or None (Claude then goes straight to Anthropic)."""
    if not (config["litellm"]["enabled"] and litellm_proxy.installed()):
        return None
    url = litellm_proxy.url(config)
    if not _up(f"{url}/health/liveliness"):
        with (console or ui.Console()).task("Starting the model connector"):
            started.append(_start(litellm_proxy.command(config), litellm_proxy.process_env(env),
                                  "connector.log"))
            _wait(f"{url}/health/liveliness", "connector", 120)
    return url


def main(argv: list[str]) -> int:
    # [#72] `tokencut` = START EVERYTHING, THEN CLAUDE CODE
    #   1. first run without config -> setup wizard [#71]
    #   2. start the LiteLLM connector (child process) if enabled [#74]
    #   3. gateway env from the config [#73] -> start `python -m tokencut.gateway` [#1] and wait
    #      for /tokencut/health [#4] (first start loads the router model)
    #   4. run `claude` with ANTHROPIC_BASE_URL pointing at the gateway [#73]
    #   5. when Claude Code exits, stop the child processes (finally block)
    if not argv or argv[0] != "code":
        print(__doc__)
        return 2
    console = ui.Console()
    if not userconfig.config_path().exists():
        from tokencut.wizard import run_setup

        if run_setup(console=console) != 0:
            return 1
    config = userconfig.load()
    from tokencut.wizard import find_claude

    claude = find_claude()
    if claude is None:
        console.fail("Claude Code was not found on your PATH", "run `tokencut setup`")
        return 1
    started: list[subprocess.Popen] = []
    env = dict(os.environ)
    try:
        console.title("TokenCut", ui.package_version())
        connector = _start_connector(config, env, started, console)
        gpt_ready = litellm_proxy.gpt_ready(config, connector)
        genv = userconfig.gateway_env(config, connector, env, gpt_ready=gpt_ready)
        # Run this package's gateway code, also from a checkout without an install.
        genv["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH")]))
        gateway = f"http://127.0.0.1:{genv['TOKENCUT_PORT']}"
        if _health(gateway) is not None:
            console.ok("Gateway already running", "its own settings apply")
        else:
            with console.task("Starting the gateway", done="Gateway running"):
                started.append(_start([sys.executable, "-m", "tokencut.gateway"], genv,
                                      "gateway.log"))
                _wait(f"{gateway}/tokencut/health", "gateway", 180)  # first start loads router
        for label, value in summary_fields(config, gpt_ready, _health(gateway), gateway):
            console.field(label, value)
        console.line()
        return subprocess.call([claude, *argv[1:]], env=userconfig.agent_env(config, env))
    finally:
        for proc in reversed(started):
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
