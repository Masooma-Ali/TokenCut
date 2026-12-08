# TokenCut

**Spend less on Claude Code without changing the way you work.**

TokenCut sits between Claude Code and the model and cuts the text the model doesn't need: long
file dumps, noisy test logs, huge search results and tool definitions nobody uses. It keeps the
code and errors that matter and leaves your messages untouched. It never breaks the provider's
prompt cache, and if anything goes wrong it sends the original request unchanged.

```bash
uv tool install tokencut-proxy
tokencut setup
tokencut
```

That's it. `tokencut` opens Claude Code as usual, with trimming, smarter prompts and model
routing switched on.

---

## Why TokenCut

Coding agents re-send everything they have read on every turn: each `cat` of a big file, each
300-line pytest log, each grep over the whole repo, plus 30k+ tokens of tool definitions. You pay
for all of it, again and again.

TokenCut acts like an editor in the middle:

- **Big file read** → keeps the functions that matter, leaves a note for the rest
  (`[TokenCut: lines 40–95 of cart.py omitted, read again if needed]`).
- **Long test or command output** → keeps the failures, the errors and the summary.
- **Huge search results** → keeps the relevant hits.
- **Old history and unused tools** → tidied up only when the prompt cache is lost anyway
  (model switch, cache expired, context nearly full), so you never pay for an extra cache rewrite.
- **Right model for the task** → *ODE* picks a model per task: a cheaper one for easy questions,
  a stronger one for hard fixes. It can also send tasks to GPT through your ChatGPT plan.
- **Better prompts** → a short task brief and a note on TokenCut's markers help the model stay
  focused.

Never touched: your messages, the model's replies, files you named or edited.

## Results

All numbers below were measured by the team. Details are in [`docs/RESULTS_REPORT.md`](docs/RESULTS_REPORT.md).

| What we measured | Result |
|---|---|
| Estimated cost of 70 real tasks (bugfix, tests, explain, refactor) with vs without TokenCut, at list prices | **−42 %** ($7.67 vs $13.28) |
| Tool output removed in those 70 sessions | **14.3 million tokens** |
| Request with 4 real source files and a long pytest log | **70 % smaller** |
| Live Claude Code session with tool pruning | **71 % fewer request tokens**, all tasks correct |
| 29 real sympy bugs (SWE-bench), core trimming | **−14 % cost per task**, 19/29 solved vs 18/29 without |
| Time TokenCut adds per request | **~35 ms** median |
| Keeping the code the real fix needed (81 held-out SWE-bench tasks, 35 % budget) | **86 %**, level with BM25 and embeddings, far ahead of truncation (47 %) |

**What still needs work:** in the 70-task run TokenCut solved 39 tasks against 51 without it.
Per task type the gap is not statistically significant, but it is there, and closing it is the
team's current focus. The cost figure includes GPT turns priced as an equivalent, because those
are paid through the ChatGPT plan.

## Install

You need **Python 3.11 or newer**. TokenCut's PyPI package is called **`tokencut-proxy`** (the
name `tokencut` was already taken). Choose one of the three ways below.

### uv (recommended)

```bash
uv tool install tokencut-proxy
```
Don't have uv? Install it from [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/):
`curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS / Linux, or
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows.

**PATH:** if `tokencut` is not found afterwards, run `uv tool update-shell` and open a new terminal.

### pipx

```bash
pipx install tokencut-proxy
```
**PATH:** if `tokencut` is not found afterwards, run `pipx ensurepath` and open a new terminal.

### pip

```bash
pip install --user tokencut-proxy
```
**PATH:** pip puts the `tokencut` command in your user scripts folder, which is often not on PATH:

| System | Folder to add to PATH |
|---|---|
| Linux | `~/.local/bin` (e.g. add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc`) |
| macOS | `~/Library/Python/3.X/bin` (3.X = your Python version) |
| Windows | `%APPDATA%\Python\Python3XX\Scripts` (pip prints this path in a warning if it is missing) |

Open a new terminal after changing PATH. Some Linux systems refuse `pip install --user`
("externally-managed-environment"). If yours does, use uv or pipx instead.

### Then: one-time setup

```bash
tokencut setup
```
Setup asks two short questions:
1. **How do you use Claude?** Your Claude Code sign-in (Pro / Max plan) or an Anthropic API key.
2. **Add GPT models?** No, your ChatGPT plan (sign in with a code), or an OpenAI API key.

It then installs Claude Code if it is missing (it asks first), the hidden model connector, and the
small prompt model. Each step prints one line, and the full details go to `~/.tokencut/setup.log`.
API keys are typed at a hidden prompt and stored in owner-only files in `~/.tokencut`.

**PATH for Claude Code:** Claude's installer puts `claude` in `~/.local/bin`. TokenCut finds it
there even when it is not on PATH. To run plain `claude` yourself, add that folder to PATH (see
the Linux row above).

## Use

Run it in any project folder:

| Command | What it does |
|---|---|
| `tokencut` | open Claude Code through TokenCut (any extra arguments go to Claude Code) |
| `tokencut dashboard` | open the live savings page in your browser |
| `tokencut status` | is it running, how many tokens were cut, what was billed |
| `tokencut setup` | change sign-in or API keys, retry a failed step |
| `tokencut ode [off\|shadow\|on]` | show or set the model-per-task chooser |
| `tokencut logs [gateway\|connector]` | last lines of a log, for troubleshooting |
| `tokencut --help` | every command, with examples |

If you set up GPT, switch to it inside Claude Code with `/model gpt-6.1-sol`.

### Live dashboard

`tokencut dashboard` (or `http://127.0.0.1:8787/tokencut/`) shows everything since TokenCut
started, in two tabs:

- **Overview:** % saved, tokens removed, estimated cost, models used, where the savings came
  from, and recent activity.
- **Technical details:** setup and routing, savings per module (code, logs, search, task masking,
  tool pruning…), cache events, ODE decisions, every request, and a side-by-side
  **before / after** view of exactly what TokenCut changed.

### Privacy

- Logs on disk contain **numbers only**: no prompts, code, headers or keys.
- The before / after view keeps the newest 30 requests **in memory only**. They are never written
  to disk and disappear when TokenCut stops. To turn it off, set `"inspect": false` in
  `~/.tokencut/config.json`.
- Claude keeps Claude Code's own sign-in. A local TokenCut key stops other programs on your
  machine from using the gateway.

### Troubleshooting

- **`tokencut: command not found` / "not recognized":** see the PATH note for your install method
  above, then open a new terminal.
- **Port 8787 already in use:** run `TOKENCUT_PORT=8790 tokencut`.
- **A setup step failed:** look in `~/.tokencut/setup.log`, then run `tokencut setup` again.
- **Copying the ChatGPT sign-in code on Linux:** press Ctrl+Shift+C (Ctrl+C cancels setup).
- **Claude Code still opens GPT later:** `/model gpt-6.1-sol` is saved as your default. Switch
  back with `/model sonnet` before using plain `claude`.
- **Reading PDFs with the agent:** install Poppler (`brew install poppler`,
  `sudo apt-get install poppler-utils`, or see `docs/TEAMMATE_SETUP.md` for Windows).

---

## For developers and researchers

TokenCut is a final-year project at FAST NUCES Islamabad by **Masooma Ali**, **Huma Taj** and
**Fatima Shakir**.

### Use the gateway with other agents

```bash
tokencut gateway                     # listens on 127.0.0.1:8787
```

| Agent / SDK | Setting |
|---|---|
| Claude Code (Anthropic) | `ANTHROPIC_BASE_URL=http://127.0.0.1:8787/anthropic` |
| OpenAI SDKs, Cline, OpenRouter-style clients | base URL `http://127.0.0.1:8787/openai/v1` |
| Gemini (google-genai / Gemini CLI) | base URL `http://127.0.0.1:8787/gemini` |

Your API key goes to the provider in the request headers as usual. TokenCut never logs it.

### How it works

1. Each request is split into segments (system prompt, tools, chat, tool results) for
   Anthropic, OpenAI and Gemini formats.
2. **On-arrival trimming:** large tool results are shortened the first time they appear.
   - Python files use a code-graph + BM25 ranker that keeps lines verbatim, with markers for the
     gaps.
   - Logs and search results keep their errors, failures and summary.
   - The cut depends only on earlier conversation, so it is identical on every later turn and
     the prompt cache keeps working.
3. **Cache-event trimming:** when the cache is lost anyway (model switch, expiry, context nearly
   full), old outputs and stale file reads become short notes. Unused tools can be dropped
   (opt-in).
4. **Task masking:** when you start a new task, earlier tasks' large outputs are folded away,
   but only if the cache rewrite pays for itself.
5. **ODE** chooses the model and trim level per task, never mid-task.
6. The trimmed request is forwarded, the reply streamed back, and billed usage (including cache
   reads and writes) is recorded. Any error forwards the original request unchanged (fail open).

### Settings

Settings live in `~/.tokencut/config.json` (no secrets). Every `TOKENCUT_*` variable overrides
the config. Where two defaults are given, the first is for `tokencut gateway` and the second for
the `tokencut` command.

| Variable | Default | Meaning |
|---|---|---|
| `TOKENCUT_MODE` | `shadow` / `trim` | `shadow` = forward unchanged, report possible savings; `trim` = send the trimmed request |
| `TOKENCUT_TIER` | `moderate` | `aggressive` / `moderate` / `conservative` |
| `TOKENCUT_MIN_TRIM_TOKENS` | `2000` | tool results smaller than this are never trimmed |
| `TOKENCUT_CACHE_EVENTS` | `1` | `0` = never re-trim history at cache events |
| `TOKENCUT_CACHE_TTL` | `300` | idle seconds after which the provider cache counts as expired |
| `TOKENCUT_PRUNE_TOOLS` | off | `1` = at cache events, send only tools used so far + core tools |
| `TOKENCUT_CORE_TOOLS` | Claude Code / Gemini CLI basics | tools always kept when pruning |
| `TOKENCUT_TASK_MASK` | on | `0` = do not fold earlier tasks' outputs at a new task |
| `TOKENCUT_CCR` | off | `1` = shortened outputs get a reference the agent can expand with `tokencut_retrieve` |
| `TOKENCUT_LAZY_TOOLS` | off | `1` = only core / used tools + a catalog tool `tokencut_enable_tools` |
| `TOKENCUT_SYSTEM_NOTE` | off / on | short note in the system prompt on how to treat `[TokenCut: …]` markers |
| `TOKENCUT_PROMPT_BRIEF` | off / on | append a short task brief to confidently classified user messages |
| `TOKENCUT_BRIEF_THRESHOLD` | `0.87` | router probability needed for a brief |
| `TOKENCUT_ROUTER_REPO` | `humataj/tokencut-router` | public Hugging Face repo of the prompt model (downloaded once) |
| `TOKENCUT_ODE` | off / on | `off` / `shadow` / `on` / `force` |
| `TOKENCUT_INSPECT` | off / on | `1` = keep before / after bodies of the newest 30 requests in memory |
| `TOKENCUT_KEY` | — / set by `tokencut` | proxy requests must send it in `x-tokencut-key` (never forwarded) |
| `TOKENCUT_CAPTURE` | off | `1` = save full request bodies locally (contains your code!) |
| `TOKENCUT_LOG_DIR` | `logs/gateway` | numbers-only request logs |
| `TOKENCUT_{ANTHROPIC,OPENAI,GEMINI}_UPSTREAM` | official URLs | send to another compatible endpoint |
| `TOKENCUT_HOST` / `TOKENCUT_PORT` | `127.0.0.1` / `8787` | listen address |

The full list is in [`CLAUDE.md`](CLAUDE.md) section 3.

### Work on the code

```bash
git clone https://github.com/Masooma-Ali/TokenCut.git && cd TokenCut
pip install -e ".[dev]"
pytest -q && ruff check .
```
The first token count downloads a small tokenizer file, so it needs internet once.

Workflow: create a branch `feat/<name>`, write code and tests, make sure `pytest` and `ruff`
pass, open a PR, and merge once a teammate approves. Changes to `tokencut/contracts.py`,
`tokens.py`, `requirements.txt` or `pyproject.toml` need approval from the other two members.

**Releases:** push a tag `vX.Y.Z`. `.github/workflows/release.yml` runs the tests on Linux, macOS
and Windows, publishes to PyPI and creates a GitHub Release.

### Offline pipeline and benchmark

```
repo ──► ingestion.parse_repo() ──► list[Chunk] ──► graph.build_graph() ──► CodeGraph
                                                         query ──► trimming.generate_variants() ──► 4 × ContextVariant
```

```python
from tokencut.ingestion.parser import parse_repo
from tokencut.graph.builder import build_graph
from tokencut.trimming.variants import generate_variants

chunks = parse_repo("fixtures/sample_repo")
graph = build_graph(chunks)
for v in generate_variants(chunks, graph, "Cart.total applies the discount wrong"):
    print(v.tier.value, v.token_count, "/", v.budget_tokens)
```

`eval/benchmark.py` compares TokenCut with BM25, dense embeddings, truncation and random
selection at equal token budgets (15 / 35 / 60 %) on SWE-bench Lite:

```bash
python -m eval.prepare --set test        # clone + parse once (several GB, gitignored)
python -m eval.benchmark --set test      # results in eval/results/benchmark_test.md
```

There is also a demo API (`uvicorn api.main:app`, `POST /context/variants`) and a local MCP repo
index for the agent (`python -m tokencut.repoindex`). See `docs/` for the design decisions
(`DECISIONS.md`), datasets (`DATASETS.md`) and the full results report (`RESULTS_REPORT.md`).

### Code map

| Module | What it does |
|---|---|
| `tokencut/ingestion/` | file walker and tree-sitter chunker (module / class / function / method) |
| `tokencut/graph/` | code graph: contains / imports / calls / inherits edges |
| `tokencut/trimming/` | query mentions, BM25 + graph scoring, tier packing, rendering |
| `tokencut/gateway/` | the proxy: adapters, trimming, cache events, routing, ODE, logs, live page |
| `tokencut/ode/` | model-per-task bandit and its arms |
| `tokencut/cli.py`, `wizard.py`, `launch.py` | the installed `tokencut` command |
| `eval/` | SWE-bench loader, metrics, benchmarks, live-run tooling |
| `tests/` | the test suite (all must pass) |
