"""Terminal output for the installed `tokencut` command: calm, short, and plain when piped.

Colour, the spinner and unicode symbols only appear on a real terminal that can show them;
`NO_COLOR` turns colour off. In a pipe or a log every step is one plain line. No dependencies.
"""

import getpass
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TextIO

_STYLES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "cyan": "36"}
_UNICODE = {"ok": "✔", "fail": "✘", "warn": "!", "dot": "•", "rule": "─", "frames": "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"}
_ASCII = {"ok": "+", "fail": "x", "warn": "!", "dot": "-", "rule": "-", "frames": "|/-\\"}


def _enable_windows_ansi() -> None:
    if os.name == "nt":
        os.system("")  # switches the console to escape-code mode


class Console:
    def __init__(self, stream: TextIO | None = None, ask: Callable[[str], str] = input,
                 secret: Callable[[str], str] = getpass.getpass) -> None:
        self.stream = stream or sys.stdout
        self._ask, self._secret = ask, secret
        tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.color = tty and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        self.live = tty  # spinner and in-place updates
        encoding = (getattr(self.stream, "encoding", None) or "").lower()
        self.symbols = _UNICODE if encoding.replace("-", "").startswith("utf") else _ASCII
        if self.color:
            _enable_windows_ansi()
        self._lock = threading.Lock()
        self._spinners = 0  # running spinners: a line written meanwhile first clears theirs

    # -- text -------------------------------------------------------------------------------
    def style(self, text: str, *names: str) -> str:
        if not self.color or not names:
            return text
        return f"\x1b[{';'.join(_STYLES[n] for n in names)}m{text}\x1b[0m"

    def line(self, text: str = "") -> None:
        with self._lock:
            self.stream.write(("\r\x1b[2K" if self._spinners else "") + text + "\n")
            self.stream.flush()

    def title(self, text: str, detail: str = "") -> None:
        head = self.style(text, "bold") + (self.style(f"  {detail}", "dim") if detail else "")
        self.line()
        self.line(f" {head}")
        self.line(" " + self.style(self.symbols["rule"] * (len(text) + len(detail) + 2), "dim"))

    def ok(self, text: str, detail: str = "") -> None:
        self._status("ok", "green", text, detail)

    def warn(self, text: str, detail: str = "") -> None:
        self._status("warn", "yellow", text, detail)

    def fail(self, text: str, detail: str = "") -> None:
        self._status("fail", "red", text, detail)

    def _status(self, symbol: str, color: str, text: str, detail: str) -> None:
        tail = self.style(f"  {detail}", "dim") if detail else ""
        self.line(f" {self.style(self.symbols[symbol], color)} {text}{tail}")

    def note(self, text: str) -> None:
        self.line("   " + self.style(text, "dim"))

    def field(self, label: str, value: str) -> None:
        self.line(f"   {self.style(label.ljust(9), 'dim')} {value}")

    def command(self, text: str) -> str:
        return self.style(text, "cyan", "bold")

    # -- questions --------------------------------------------------------------------------
    def choose(self, question: str, options: list[tuple[str, str]], default: int = 0) -> int:
        """Numbered choice; Enter (or no terminal) takes the default. Returns the index."""
        self.line()
        self.line(f" {self.style(question, 'bold')}")
        for number, (name, hint) in enumerate(options, 1):
            marker = self.style(f"{number})", "cyan")
            extra = self.style(f"  {hint}", "dim") if hint else ""
            self.line(f"   {marker} {name}{extra}")
        for _ in range(3):
            try:
                answer = self._ask(f"   Choose [{default + 1}]: ").strip()
            except EOFError:
                return default
            if not answer:
                return default
            if answer.isdigit() and 1 <= int(answer) <= len(options):
                return int(answer) - 1
            self.line("   " + self.style(f"Type a number from 1 to {len(options)}.", "yellow"))
        return default

    def yes(self, question: str, default: bool = False) -> bool:
        try:
            answer = self._ask(f" {question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
        except EOFError:
            return default
        return default if not answer else answer in ("y", "yes")

    def secret(self, question: str) -> str:
        """A hidden entry (an API key). The value is never echoed or printed."""
        try:
            return self._secret(f"   {question}: ").strip()
        except EOFError:
            return ""

    # -- long steps -------------------------------------------------------------------------
    @contextmanager
    def task(self, label: str, done: str | None = None) -> Iterator["Task"]:
        """`label` while it runs, `done` (default: the same words) once it has finished."""
        task = Task(self, label, done)
        task.start()
        try:
            yield task
        except BaseException:
            task.stop(failed=True)
            raise
        task.stop()


class Task:
    """One long step: a spinner while it runs, one final line when it ends."""

    def __init__(self, console: Console, label: str, done: str | None = None) -> None:
        self.console, self.label, self.done = console, label, done or label
        self.detail = ""
        self.state = "ok"
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.console.live:
            return
        self._running = True
        self.console._spinners += 1
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        frames = self.console.symbols["frames"]
        step = 0
        while self._running:
            frame = self.console.style(frames[step % len(frames)], "cyan")
            with self.console._lock:
                self.console.stream.write(f"\r\x1b[2K {frame} {self.label} ...")
                self.console.stream.flush()
            step += 1
            time.sleep(0.1)

    def warn(self, detail: str = "") -> None:
        self.state, self.detail = "warn", detail

    def fail(self, detail: str = "") -> None:
        self.state, self.detail = "fail", detail

    def stop(self, failed: bool = False) -> None:
        if self._running:
            self._running = False
            if self._thread:
                self._thread.join()
            with self.console._lock:
                self.console._spinners -= 1
                self.console.stream.write("\r\x1b[2K")
        state = "fail" if failed else self.state
        text = self.done if state == "ok" else self.label
        {"ok": self.console.ok, "warn": self.console.warn,
         "fail": self.console.fail}[state](text, self.detail)


def package_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("tokencut-proxy").split("+")[0]  # no local build suffix
    except PackageNotFoundError:  # running from a checkout without an install
        return "dev"
