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


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] == "code" or argv[0] not in (*COMMANDS, "-h", "--help", "--version"):
        from tokencut import launch  # every argument belongs to Claude Code

        return launch.main(["code", *(argv[1:] if argv[:1] == ["code"] else argv)])
    parser = argparse.ArgumentParser(prog="tokencut", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"tokencut {_version()}")
    commands = parser.add_subparsers(dest="command")
    setup = commands.add_parser("setup", help="logins and one-time installs")
    choice = setup.add_mutually_exclusive_group()
    choice.add_argument("--chatgpt", dest="chatgpt", action="store_const", const="plan",
                        help="add the ChatGPT plan without asking")
    choice.add_argument("--no-chatgpt", dest="chatgpt", action="store_const", const="skip",
                        help="Claude only, without asking")
    choice.add_argument("--gpt", dest="chatgpt", choices=("skip", "plan", "api_key"),
                        help="GPT models: skip, ChatGPT plan, or an OpenAI API key")
    setup.add_argument("--claude", choices=("login", "api_key"),
                       help="Claude: your Claude Code sign-in (plan) or an Anthropic API key")
    ode = commands.add_parser("ode", help="show or set ODE: off, shadow (log only) or on")
    ode.add_argument("mode", nargs="?", choices=userconfig.ODE_MODES)
    commands.add_parser("dashboard", help="open the live page in the browser")
    commands.add_parser("status", help="is it running, what did it save")
    logs = commands.add_parser("logs", help="last lines of a process log")
    logs.add_argument("which", nargs="?", default="gateway", choices=("gateway", "connector"))
    logs.add_argument("-n", "--lines", type=int, default=40)
    commands.add_parser("gateway", help="run the gateway in the foreground")
    commands.add_parser("code", help="open Claude Code through TokenCut (the default)")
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
