"""The terminal helper: plain text when piped, colour and a spinner only on a real terminal."""

# [TEST GUIDE] Terminal helper: plain text when piped, colours only on a real terminal, secrets hidden.
#  How to read a run: `pytest -q tests/test_ui.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

import io

from tokencut.ui import Console


class FakeTty(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


def test_piped_output_has_no_colour_or_control_codes():
    stream = io.StringIO()
    console = Console(stream=stream)
    console.ok("Claude Code found")
    console.warn("ChatGPT sign-in did not finish")
    console.fail("connector failed")
    text = stream.getvalue()
    assert "\x1b" not in text and "\r" not in text
    assert "Claude Code found" in text and "connector failed" in text


def test_tty_output_is_coloured_and_no_color_turns_it_off(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    stream = FakeTty()
    Console(stream=stream).ok("done")
    assert "\x1b[" in stream.getvalue()
    monkeypatch.setenv("NO_COLOR", "1")
    plain = FakeTty()
    Console(stream=plain).ok("done")
    assert "\x1b[" not in plain.getvalue()


def test_ascii_symbols_when_the_terminal_cannot_show_unicode():
    class Ascii(io.StringIO):
        encoding = "cp1252"

    stream = Ascii()
    Console(stream=stream).ok("done")
    stream.getvalue().encode("ascii")  # must not raise


def test_task_prints_one_final_line_when_piped():
    stream = io.StringIO()
    console = Console(stream=stream)
    with console.task("Installing the connector") as task:
        task.detail = "1.109.1"
    assert stream.getvalue().count("\n") == 1
    assert "Installing the connector" in stream.getvalue() and "1.109.1" in stream.getvalue()


def test_task_failure_and_exception_are_reported():
    stream = io.StringIO()
    console = Console(stream=stream)
    with console.task("Installing") as task:
        task.fail("see setup.log")
    assert "see setup.log" in stream.getvalue()
    try:
        with console.task("Downloading"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert "Downloading" in stream.getvalue().splitlines()[-1]


def test_choose_takes_a_number_the_default_or_asks_again():
    answers = iter(["", "9", "2"])
    console = Console(stream=io.StringIO(), ask=lambda q: next(answers))
    options = [("skip", "Claude only"), ("plan", "ChatGPT plan")]
    assert console.choose("GPT models", options, default=0) == 0      # Enter
    assert console.choose("GPT models", options, default=0) == 1      # 9 is invalid, then 2


def test_choose_without_a_terminal_uses_the_default():
    def no_input(question):
        raise EOFError

    console = Console(stream=io.StringIO(), ask=no_input)
    assert console.choose("GPT models", [("a", "x"), ("b", "y")], default=1) == 1


def test_secret_is_read_through_the_hidden_prompt_and_never_printed():
    stream = io.StringIO()
    console = Console(stream=stream, secret=lambda q: "  sk-ant-abc  ")
    assert console.secret("Anthropic API key") == "sk-ant-abc"
    assert "sk-ant" not in stream.getvalue()


def test_ask_yes_no():
    console = Console(stream=io.StringIO(), ask=lambda q: "y")
    assert console.yes("Continue?", default=False) is True
    console = Console(stream=io.StringIO(), ask=lambda q: "")
    assert console.yes("Continue?", default=True) is True
