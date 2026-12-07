#!/bin/sh
# TokenCut installer (macOS / Linux):
#   curl -fsSL https://github.com/Masooma-Ali/TokenCut/releases/latest/download/install.sh | sh
# Installs uv (Astral's Python tool manager) if missing, then the tokencut command in its own
# environment, then runs `tokencut setup`. Re-run it to update.
# TOKENCUT_PACKAGE overrides what is installed (e.g. git+https://github.com/Masooma-Ali/TokenCut).
set -eu
pkg="${TOKENCUT_PACKAGE:-tokencut-proxy}"
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then g='\033[32m'; r='\033[31m'; b='\033[1m'; d='\033[2m'; n='\033[0m'
else g=''; r=''; b=''; d=''; n=''; fi
log="${TMPDIR:-/tmp}/tokencut-install.log"
: > "$log"
step() { printf ' %b...%b %s' "$d" "$n" "$1"; }
done_() { printf '\r\033[2K %b+%b %s\n' "$g" "$n" "$1" 2>/dev/null || printf ' + %s\n' "$1"; }
fail() { printf '\r %bx%b %s\n   details: %s\n' "$r" "$n" "$1" "$log"; exit 1; }
printf '\n %bTokenCut installer%b\n\n' "$b" "$n"
if ! command -v uv >/dev/null 2>&1; then
  step "Installing uv (Python tool manager)"
  curl -LsSf https://astral.sh/uv/install.sh 2>>"$log" | UV_NO_MODIFY_PATH=1 sh >>"$log" 2>&1 \
    || fail "Could not install uv"
  PATH="$HOME/.local/bin:$PATH"
  export PATH
  done_ "uv installed"
fi
step "Installing TokenCut"
if uv tool list 2>/dev/null | grep -q '^tokencut-proxy '; then
  uv tool upgrade --quiet tokencut-proxy >>"$log" 2>&1 || fail "Could not update TokenCut"
else
  uv tool install --quiet --python 3.12 "$pkg" >>"$log" 2>&1 || fail "Could not install TokenCut"
fi
done_ "TokenCut installed"
uv tool update-shell >/dev/null 2>&1 || true
PATH="$(uv tool dir --bin):$PATH"
export PATH
# stdin is this script when piped from curl: answer setup's questions from the terminal.
if [ -r /dev/tty ]; then tokencut setup </dev/tty; else tokencut setup --no-chatgpt; fi
printf '\n Open a new terminal, go to your project folder and run: %btokencut%b\n\n' "$b" "$n"
