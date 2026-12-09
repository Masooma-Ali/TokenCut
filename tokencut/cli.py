"""The `tokencut` command (installed with the tokencut-proxy package).

    tokencut [claude args...]   open Claude Code through TokenCut (runs setup the first time)
    tokencut setup              Claude / GPT sign-in or API keys, one-time installs
                                (--claude login|api_key, --gpt skip|plan|api_key)
    tokencut ode [off|shadow|on]  show or set ODE (model per task; on by default)
    tokencut dashboard          open the live page (savings, requests) in the browser
    tokencut status             is it running, what did it save
    tokencut logs [gateway|connector] [-n LINES]
    tokencut gateway            the gateway alone, in the foreground
    tokencut --version
"""

import argparse
import json
import os
import sys
import urllib.request
from collections import deque
from importlib.metadata import PackageNotFoundError, version

from tokencut import userconfig

COMMANDS = ("setup", "status", "dashboard", "ode", "logs", "gateway", "code")


def _version() -> str:
    try:
        return version("tokencut-proxy")
    except PackageNotFoundError:  # running from a checkout without an install
        return "0+checkout"


def _gateway() -> int:
    import uvicorn

    from tokencut.gateway.app import create_app

    uvicorn.run(create_app(), host=os.environ.get("TOKENCUT_HOST", "127.0.0.1"),
                port=int(os.environ.get("TOKENCUT_PORT", "8787")))
    return 0


def _get(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            return json.loads(response.read())
    except (OSError, ValueError):
        return None


def status_text(health: dict | None, stats: dict | None, gateway: str) -> str:
    if health is None:
        return f"TokenCut is not running ({gateway}). Start it with `tokencut`."
    features = [name for name in ("task_masking", "prune_tools", "ccr", "lazy_tools")
                if health.get(name)]
    models = "Claude + GPT" if health.get("gpt_upstream") else "Claude"
    on = f"; on: {', '.join(features)}" if features else ""
    lines = [f"TokenCut is running on {gateway} - mode {health['mode']}, tier {health['tier']}",
             f"  models: {models}{on}"]
    if stats:
        trimming = stats["trimming"]
        saved = trimming["tokens_saved_applied"] or trimming["tokens_saved_possible"]
        total = stats["tokens_total"]
        share = f" ({saved / total:.0%} of {total:,})" if total and saved >= 0 else ""
        billed = stats["billed_usage"]
        label, amount = ("removed", saved) if saved >= 0 else ("added", -saved)
        if saved < 0:  # the system note and task briefs add text; nothing was big enough to cut
            share = f" ({-saved / total:.0%} of {total:,})" if total else ""
        lines.append(f"  requests: {stats['requests']}, tokens {label}: {amount:,}{share}")
        lines.append(f"  billed: input {billed['input_tokens']:,}, cache read "
                     f"{billed['cache_read_tokens']:,}, cache write "
                     f"{billed['cache_write_tokens']:,}, output {billed['output_tokens']:,}")
    if health.get("ode") == "force":
        lines.append(f"  ODE force: every request uses {health.get('ode_force_arm')}")
    elif health.get("ode", "off") != "off":
        if health.get("ode_choosing"):
            by_arm = ((stats or {}).get("ode_choices") or {}).get("by_arm") or {}
            picks = ", ".join(f"{name} x{n}" for name, n in by_arm.items()) or "no task yet"
            lines.append(f"  ODE {health['ode']}: {len(health['ode_arms'])} arms "
                         f"({', '.join(health['ode_arms'])}); chosen: {picks}")
        else:
            lines.append(f"  ODE {health['ode']}: NOT choosing (prompt model or prior "
                         "unavailable; see `tokencut logs`)")
    lines.append(f"  live page: {gateway}/tokencut/")
    return "\n".join(lines)


def _status() -> int:
    port = os.environ.get("TOKENCUT_PORT", str(userconfig.load()["gateway"]["port"]))
    gateway = f"http://127.0.0.1:{port}"
    health = _get(f"{gateway}/tokencut/health")
    print(status_text(health, _get(f"{gateway}/tokencut/stats") if health else None, gateway))
    return 0 if health else 1


def _dashboard() -> int:
    port = os.environ.get("TOKENCUT_PORT", str(userconfig.load()["gateway"]["port"]))
    page = f"http://127.0.0.1:{port}/tokencut/"
    if _get(f"http://127.0.0.1:{port}/tokencut/health") is None:
        print(f"TokenCut is not running ({page}). Start it with `tokencut`, then run this again.")
        return 1
    import webbrowser

    opened = webbrowser.open(page)
    print(f"Live page: {page}" + ("" if opened else "  (open it in your browser)"))
    return 0


def _ode(mode: str | None) -> int:
    config = userconfig.load()
    if mode is None:
        print(f"ODE is {config['ode']['mode']} (set with `tokencut ode off|shadow|on`)")
        return 0
    config["ode"]["mode"] = mode
    userconfig.save(config)
    print(f"ODE set to {mode}. It applies the next time TokenCut starts "
          "(stop a running one first).")
    return 0


def _logs(which: str, lines: int) -> int:
    path = userconfig.home() / f"{which}.log"
    if not path.exists():
        print(f"no {which} log yet ({path})")
        return 1
    with path.open(encoding="utf-8", errors="replace") as handle:
        sys.stdout.writelines(deque(handle, maxlen=lines))
    return 0


HELP_EPILOG = """\
Examples:
  tokencut                          open Claude Code through TokenCut (run this in your project)
  tokencut --model haiku            everything after `tokencut` goes to Claude Code
  tokencut -p "explain app.py"      a one-off question, no interactive session
  tokencut setup                    first-time setup, or change how you sign in
  tokencut status                   is it running? how many tokens did it cut?
  tokencut dashboard                open the live page in your browser
  tokencut ode off                  stop TokenCut choosing the model per task
  tokencut logs connector -n 100    last 100 lines of the model connector's log

More help for one command:  tokencut <command> --help      (for example: tokencut setup --help)

Good to know:
  - Run `tokencut` in each project folder; sessions share one TokenCut while it is running.
  - Your settings and logs are in ~/.tokencut (API keys are kept there in private files).
  - If something fails, `tokencut logs` and ~/.tokencut/setup.log say why.
  - Another program using port 8787? Start with TOKENCUT_PORT=8790 tokencut
"""


def _formatter(prog: str) -> argparse.HelpFormatter:
    """Keeps the layout of our description / examples text and uses a wider help column."""
    return argparse.RawDescriptionHelpFormatter(prog, max_help_position=24, width=100)


def _command(commands, name: str, summary: str, details: str, examples: list[tuple[str, str]]):
    """A sub-command whose --help explains it and shows examples."""
    lines = "\n".join(f"  {cmd.ljust(36)}{what}" for cmd, what in examples)
    return commands.add_parser(
        name, help=summary, description=f"{summary[0].upper()}{summary[1:]}.\n\n{details}",
        epilog=f"Examples:\n{lines}", formatter_class=_formatter)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokencut", formatter_class=_formatter,
        usage="tokencut [claude options...]\n       tokencut <command> [options]",
        description=("TokenCut sits between Claude Code and the model provider and cuts the tool\n"
                     "output the model does not need (long files, logs, search results), so every\n"
                     "request costs less without breaking the agent or its prompt cache.\n\n"
                     "Just run `tokencut` in your project folder: it starts what it needs and opens\n"
                     "Claude Code with TokenCut switched on."),
        epilog=HELP_EPILOG)
    parser.add_argument("--version", action="version", version=f"tokencut {_version()}")
    commands = parser.add_subparsers(dest="command", title="commands", metavar="<command>",
                                     prog="tokencut")
    setup = _command(
        commands, "setup", "sign in and install what TokenCut needs (run once, safe to repeat)",
        "Asks how you use Claude (your Claude plan or an Anthropic API key) and whether to add GPT\n"
        "models (a ChatGPT plan or an OpenAI API key), installs Claude Code if it is missing, and\n"
        "downloads the model connector and the prompt model. Run it again to change a choice or\n"
        "to retry a step that failed. API keys are typed at a hidden prompt.",
        [("tokencut setup", "answer the questions"),
         ("tokencut setup --claude api_key", "use an Anthropic API key for Claude"),
         ("tokencut setup --gpt plan", "add GPT through your ChatGPT plan (sign in with a code)"),
         ("tokencut setup --gpt api_key", "add GPT through an OpenAI API key"),
         ("tokencut setup --gpt skip", "Claude only, no GPT")])
    choice = setup.add_mutually_exclusive_group()
    choice.add_argument("--chatgpt", dest="chatgpt", action="store_const", const="plan",
                        help="same as --gpt plan")
    choice.add_argument("--no-chatgpt", dest="chatgpt", action="store_const", const="skip",
                        help="same as --gpt skip")
    choice.add_argument("--gpt", dest="chatgpt", choices=("skip", "plan", "api_key"),
                        metavar="{skip,plan,api_key}",
                        help="GPT models: skip, your ChatGPT plan, or an OpenAI API key")
    setup.add_argument("--claude", choices=("login", "api_key"), metavar="{login,api_key}",
                       help="Claude: 'login' = your Claude plan sign-in, 'api_key' = Anthropic key")
    ode = _command(
        commands, "ode", "show or set ODE, the model-per-task chooser",
        "ODE picks a model for each new task (cheap one for easy tasks). It is on by default.\n"
        "A change applies the next time TokenCut starts.",
        [("tokencut ode", "show the current setting"),
         ("tokencut ode off", "never switch models"),
         ("tokencut ode shadow", "only log what it would choose"),
         ("tokencut ode on", "choose and switch models")])
    ode.add_argument("mode", nargs="?", choices=userconfig.ODE_MODES,
                     help="off, shadow (log only) or on")
    _command(commands, "dashboard", "open the live page (savings, requests) in the browser",
             "Needs TokenCut to be running: start it with `tokencut` first.\n"
             "The page is http://127.0.0.1:8787/tokencut/ unless you changed the port.",
             [("tokencut dashboard", "open the page")])
    _command(commands, "status", "is TokenCut running, and how many tokens did it cut",
             "Prints the mode, models, requests, tokens removed (or added) and what was billed.\n"
             "Exit code 0 = running, 1 = not running.",
             [("tokencut status", "show the numbers"),
              ("TOKENCUT_PORT=8790 tokencut status", "ask a TokenCut that uses another port")])
    logs = _command(commands, "logs", "show the last lines of a TokenCut process log",
                    "Use it when something does not start or behaves oddly. 'gateway' is TokenCut\n"
                    "itself, 'connector' is the model connector. Setup output is in ~/.tokencut/setup.log.",
                    [("tokencut logs", "last 40 lines of the gateway log"),
                     ("tokencut logs connector", "the model connector's log"),
                     ("tokencut logs gateway -n 200", "last 200 lines")])
    logs.add_argument("which", nargs="?", default="gateway", choices=("gateway", "connector"),
                      help="which log (default: gateway)")
    logs.add_argument("-n", "--lines", type=int, default=40, help="how many lines (default: 40)")
    _command(commands, "gateway", "run the gateway alone, in the foreground",
             "For advanced use: only the gateway, no Claude Code, no connector. Stop it with Ctrl+C.",
             [("tokencut gateway", "listen on 127.0.0.1:8787"),
              ("TOKENCUT_PORT=8790 tokencut gateway", "listen on another port")])
    commands.add_parser("code", help="open Claude Code through TokenCut (the default)")
    return parser


def main(argv: list[str] | None = None) -> int:
    # [#70] THE `tokencut` COMMAND (installed entry point)
    #   no args / `code` / anything unknown -> launch.main [#72] (open Claude Code with TokenCut;
    #                                          unknown args are passed on to Claude Code)
    #   setup     -> wizard.run_setup [#71]      status / logs / dashboard / gateway / ode
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] == "code" or argv[0] not in (*COMMANDS, "-h", "--help", "--version"):
        from tokencut import launch  # every argument belongs to Claude Code

        return launch.main(["code", *(argv[1:] if argv[:1] == ["code"] else argv)])
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "setup":
        from tokencut.wizard import run_setup

        return run_setup(chatgpt=args.chatgpt, claude=args.claude)
    if args.command == "ode":
        return _ode(args.mode)
    if args.command == "dashboard":
        return _dashboard()
    if args.command == "status":
        return _status()
    if args.command == "logs":
        return _logs(args.which, args.lines)
    if args.command == "gateway":
        return _gateway()
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
