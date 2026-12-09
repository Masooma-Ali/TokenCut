"""`tokencut setup`: a short, calm first-run setup.

1. Claude Code must be installed (the user installs it; we print the official command).
2. How Claude is paid for: the Claude Code sign-in (Pro / Max plan) or an Anthropic API key.
3. Optional GPT models: skip, the ChatGPT plan (device-code sign-in) or an OpenAI API key.
4. Hidden installs: the model connector (LiteLLM) and the prompt model; their tool output goes
   to ~/.tokencut/setup.log, the screen shows one line per step.
5. Save ~/.tokencut/config.json. API keys go to owner-only files, never into config.json.
Claude Code asks for its own login on first start and that login travels through TokenCut
unchanged. Every failure leaves a working Claude-only setup.
"""

import contextlib
import io
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from tokencut import litellm_proxy, ui, userconfig

CLAUDE_INSTALL = {
    "posix": "curl -fsSL https://claude.ai/install.sh | bash",
    "nt": "irm https://claude.ai/install.ps1 | iex",
}
KEY_PREFIX = {"anthropic": "sk-ant-", "openai": "sk-"}
KEY_NAME = {"anthropic": "Anthropic", "openai": "OpenAI"}
GPT_CHOICES = ("skip", "plan", "api_key")
CLAUDE_CHOICES = ("login", "api_key")


def _download_router() -> bool:
    """The prompt model, downloaded once; progress bars and warnings stay off the screen."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from tokencut.gateway.task_router import load_router

    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        return load_router() is not None


def _claude_elsewhere(os_name: str) -> Path | None:
    """Where the official installer puts Claude Code, if it is there but not on PATH."""
    name = "claude.exe" if os_name == "nt" else "claude"
    path = Path.home() / ".local" / "bin" / name
    return path if path.exists() else None


def find_claude(which: Callable[[str], str | None] = shutil.which,
                os_name: str | None = None) -> str | None:
    """The Claude Code program: on PATH, else in the official installer's folder."""
    found = which("claude")
    if found:
        return found
    elsewhere = _claude_elsewhere(os_name or os.name)
    return str(elsewhere) if elsewhere else None


def _install_claude() -> bool:
    """Run Claude's official installer (output to setup.log). True if Claude Code is there."""
    command = (["powershell", "-NoProfile", "-Command", "irm https://claude.ai/install.ps1 | iex"]
               if os.name == "nt" else ["bash", "-c", CLAUDE_INSTALL["posix"]])
    log = litellm_proxy.setup_log()
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=600, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        log.write_text(f"Claude Code install failed: {error}\n", encoding="utf-8")
        return False
    log.write_text(f"$ {' '.join(command)}\n{done.stdout}{done.stderr}\n", encoding="utf-8")
    return done.returncode == 0 and find_claude() is not None


def _ask_key(console: ui.Console, which: str) -> bool:
    """Read and store an API key (hidden entry). False if none was given or stored."""
    prefix, label = KEY_PREFIX[which], KEY_NAME[which]
    saved = userconfig.key(which, create=False)
    hint = " (Enter keeps the saved key)" if saved else " (Enter to skip)"
    for _ in range(3):
        value = console.secret(f"{label} API key{hint}")
        if not value and saved:
            return True
        if value.startswith(prefix):
            userconfig.store_key(which, value)
            return True
        if value:
            console.warn(f"That does not look like an {label} key (it starts with {prefix}).")
        else:
            break
    return False


def run_setup(
    chatgpt: str | bool | None = None,
    claude: str | None = None,
    console: ui.Console | None = None,
    which: Callable[[str], str | None] = shutil.which,
    os_name: str | None = None,
    install_connector: Callable[[], bool] = litellm_proxy.install,
    connector_ready: Callable[[], bool] = litellm_proxy.installed,
    chatgpt_ready: Callable[[], bool] = litellm_proxy.chatgpt_logged_in,
    chatgpt_login: Callable[[Callable[[str, str], None]], bool] = litellm_proxy.chatgpt_login,
    download_router: Callable[[], bool] = _download_router,
    claude_login: Callable[[], dict] | None = None,
    install_claude: Callable[[], bool] = _install_claude,
) -> int:
    """chatgpt: None = ask, "skip" / "plan" / "api_key" (True = plan, False = skip);
    claude: None = ask, "login" / "api_key"."""
    # [#71] `tokencut setup`: check / install Claude Code, ask Claude login type and whether to
    # use ChatGPT, install the hidden LiteLLM connector in its own venv [#74], ChatGPT device
    # login, download the prompt router, write ~/.tokencut/config.json.
    console = console or ui.Console()
    os_name = os_name or os.name
    console.title("TokenCut setup", ui.package_version())
    if find_claude(which, os_name) is None:
        manual = CLAUDE_INSTALL.get(os_name, CLAUDE_INSTALL["posix"])
        console.warn("Claude Code is not installed yet")
        if console.yes("Install it now? (official installer from claude.ai)", default=True):
            with console.task("Installing Claude Code (one time, about a minute)",
                              done="Claude Code installed") as task:
                installed = install_claude()
                if not installed:
                    task.fail(f"see {litellm_proxy.setup_log()}")
            if installed and find_claude(which, os_name) is not None:
                console.note("Claude Code will ask you to sign in the first time you run "
                             "`tokencut`.")
            else:
                installed = False
        else:
            installed = False
        if not installed:
            console.note("Install it yourself with:")
            console.line("     " + console.command(manual))
            console.note("then run `tokencut setup` again.")
            return 1
    elif which("claude") is None:
        found = _claude_elsewhere(os_name or os.name)
        console.ok("Claude Code found", "not on your PATH yet; TokenCut uses it directly")
        console.note(f"Open a new terminal, or add {found.parent} to PATH, to run `claude` "
                     "yourself.")
    else:
        console.ok("Claude Code found")
    config = userconfig.load()
    if claude_login is None:
        from tokencut.gateway.panel import claude_login

    # --- Claude -----------------------------------------------------------------------------
    if claude is None:
        login = claude_login()
        have = (f"signed in: {str(login['plan']).capitalize()} plan" if login.get("logged_in")
                and login.get("source") == "claude_code_login" else "")
        claude = CLAUDE_CHOICES[console.choose("How do you use Claude?", [
            ("Claude plan (Pro / Max)", have or "uses your Claude Code sign-in"),
            ("Anthropic API key", "billed per token")],
            default=CLAUDE_CHOICES.index(config["claude"]["auth"]))]
    if claude == "api_key" and not _ask_key(console, "anthropic"):
        console.warn("No Anthropic key saved; using your Claude Code sign-in instead.")
        claude = "login"
    config["claude"]["auth"] = claude
    login = claude_login()
    if claude == "api_key":
        console.ok("Claude: Anthropic API key", "stored privately in ~/.tokencut")
    elif login.get("logged_in") and login.get("source") == "claude_code_login":
        console.ok(f"Claude: signed in with the {str(login['plan']).capitalize()} plan")
    else:
        console.ok("Claude: plan sign-in")
        console.note("Claude Code will ask you to sign in the first time you run `tokencut`.")

    # --- GPT --------------------------------------------------------------------------------
    if chatgpt is None:
        current = (GPT_CHOICES.index(config["chatgpt"]["auth"])
                   if config["chatgpt"]["enabled"] and config["chatgpt"]["auth"] in GPT_CHOICES
                   else 0)
        chatgpt = GPT_CHOICES[console.choose("Add GPT models? (optional)", [
            ("No, Claude only", ""),
            ("ChatGPT plan (Plus / Pro)", "sign in with a code"),
            ("OpenAI API key", "billed per token")], default=current)]
    chatgpt = {True: "plan", False: "skip"}.get(chatgpt, chatgpt)

    userconfig.key("tokencut")
    userconfig.key("litellm")

    # --- connector (hidden LiteLLM) -----------------------------------------------------------
    ready = connector_ready()
    if not ready:
        with console.task("Installing the model connector (one time, 1-3 minutes)",
                          done="Model connector installed") as task:
            ready = install_connector()
            if not ready:
                task.fail(f"see {litellm_proxy.setup_log()}")
        if not ready:
            console.note("Claude will connect directly and GPT models stay off. "
                         "Run `tokencut setup` again to retry.")
    config["litellm"]["enabled"] = ready

    config["chatgpt"]["enabled"] = False
    if chatgpt != "skip" and not ready:
        console.warn("GPT models need the model connector; they stay off for now.")
    elif chatgpt == "plan":
        config["chatgpt"]["auth"] = "plan"
        if chatgpt_ready():
            console.ok("ChatGPT: already signed in")
            config["chatgpt"]["enabled"] = True
        else:
            def show(link: str, code: str) -> None:
                console.line()
                console.line(f"   {console.style('ChatGPT sign-in', 'bold')}")
                console.field("1. Open", console.style(link, "cyan"))
                console.field("2. Enter", console.style(code, "bold"))
                console.note("Ctrl+C cancels. To copy in a Linux terminal use Ctrl+Shift+C.")

            with console.task("Waiting for the ChatGPT sign-in", done="ChatGPT signed in") as task:
                signed_in = chatgpt_login(show)
                if not signed_in:
                    task.warn("not finished; GPT models are off for now")
            config["chatgpt"]["enabled"] = signed_in and chatgpt_ready()
            if not signed_in:
                console.note("Run `tokencut setup` again to sign in.")
    elif chatgpt == "api_key":
        config["chatgpt"]["auth"] = "api_key"
        if _ask_key(console, "openai"):
            config["chatgpt"]["enabled"] = True
            console.ok("GPT: OpenAI API key", "stored privately in ~/.tokencut")
        else:
            console.warn("No OpenAI key saved; GPT models are off for now.")

    # --- prompt model (task briefs and ODE) ---------------------------------------------------
    ode_on = config["ode"]["mode"] != "off"
    if config["gateway"]["prompt_brief"] or ode_on:
        with console.task("Downloading the prompt model (about 135 MB, one time)",
                          done="Prompt model ready") as task:
            fetched = download_router()
            if not fetched:
                task.warn("unavailable")
        if not fetched:
            if config["gateway"]["prompt_brief"]:
                config["gateway"]["prompt_brief"] = False
                console.note("Task briefs are off; everything else works.")
            if ode_on:
                console.note("ODE starts choosing once the prompt model downloads "
                             "(retried at every start).")

    if ready:
        litellm_proxy.write_config(config)
    userconfig.save(config)

    # --- summary ----------------------------------------------------------------------------
    gw, gpt = config["gateway"], config["chatgpt"]
    console.line()
    console.ok(console.style("TokenCut is ready", "bold"))
    console.field("Claude", "Anthropic API key" if claude == "api_key"
                  else (f"{str(login['plan']).capitalize()} plan" if login.get("logged_in")
                        else "plan sign-in"))
    console.field("GPT", ("OpenAI API key" if gpt["auth"] == "api_key" else "ChatGPT plan")
                  + f" ({', '.join(gpt['models'])})" if gpt["enabled"] else "off")
    console.field("Trimming", f"{gw['mode']} ({gw['tier']}), system note "
                  f"{'on' if gw['system_note'] else 'off'}, task briefs "
                  f"{'on' if gw['prompt_brief'] else 'off'}")
    console.field("ODE", config["ode"]["mode"] + (
        "" if gpt["enabled"] or config["ode"]["mode"] == "off"
        else ", Claude models only (no GPT)"))
    console.line()
    console.line(f" Next: go to your project folder and run {console.command('tokencut')}")
    return 0
