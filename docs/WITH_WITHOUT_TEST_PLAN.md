# With / without TokenCut test: plan and decisions

**Recorded:** 2026-12-04, branch `test/with-without-tokencut` (from `origin/main` at `dae6c0a`).

**How to read this file.** It records the decisions taken on 2026-12-04 and the items still open.
It is a snapshot. Later decisions are added as new dated sections at the end, not by editing the
decisions below. Anything listed under "Open" has not been decided and must be decided when needed.

---

## 1. Decisions (2026-12-04)

| # | Topic | Decision |
|---|---|---|
| D1 | Comparison | Each task is run twice on the same starting state: **without TokenCut** and **with TokenCut**. |
| D2 | With arm | The installed `tokencut` command (`tokencut-proxy` 0.2.0, same code as this repo's main). Trimming on, moderate tier, R8 and R10 as in main. **ODE on.** |
| D3 | ODE during the test | **Frozen.** ODE uses its saved weights (`tokencut/ode/priors/ode_prior.npz`) and does not learn from results during the test. |
| D4 | Order | **Phase by phase:** all without-TokenCut runs first, then all with-TokenCut runs. |
| D5 | Without arm model | **Sonnet 5.5**, through Claude Code on the Claude Pro plan. The model is set explicitly for the run. |
| D6 | Task types | **Six:** bugfix, tests, explain, feature, refactor, run_action. **Commit is dropped.** |
| D7 | Task count | **20 tasks per type**, so 120 tasks, each run twice = 240 sessions. Same count for every type. |
| D8 | Datasets | bugfix: unused SWE-bench Lite (django, matplotlib, scikit-learn; not old sympy). tests: **SWT-bench Verified**, tasks not used in ODE or step D. explain: **RepoQA, Python only**. feature: unused FEA-Bench. refactor: unused RefactorBench. run_action: local git setup. |
| D9 | Docker | **Not used.** run_action uses the local git setup like ODE's. Docker is installed but not running. |
| D10 | Every task is new | No task used in ODE training, tuning, or step D. |
| D11 | Pass rules | bugfix: fail-to-pass and pass-to-pass tests. tests: fail-to-pass rate. explain: RepoQA similarity above the threshold (default 0.8). feature: feature tests pass. refactor: refactor checks and baseline tests pass. run_action: commit message, file set and clean tree match. **Same rule for both arms.** |
| D12 | Measures | For each type separately: solve rate without and with, cost at list price, **warm-start cost**, tokens, turns, ODE's chosen arms (with run), margin of error. |
| D13 | Reporting | Each type is reported on its own, with its task count. **Types are not ranked against each other.** |
| D14 | Budget | Claude Pro plan ($20 a month). **Extra usage is off**, so runs stop at the plan limit and nothing is charged beyond it. |
| D15 | Pilot | **Not run.** The decision to run one is deferred (see Open). |

## 2. Limits and facts at the time of the decision

- Plan: Pro. Weekly limit (all models): 14% used, resets 9 Dec 2026 (about 5 days 6 hours after the check). 5-hour limit: 20% used at the check.
- How much plan limit one session uses: **not measured**.
- ChatGPT route (used by the with arm's GPT models): billed to the ChatGPT subscription, which the Claude plan check does not show. Its limit is **not checked**.
- Claude Code's global setting `~/.claude/settings.json` sets the default model to `gpt-6.1-sol`. Test runs must set the model explicitly for each arm, so the default does not matter.

## 3. Setup status (2026-12-04)

| Item | Status |
|---|---|
| Repo branch | `test/with-without-tokencut` from `origin/main` (`dae6c0a`), clean. |
| Installed `tokencut` | Present (`C:\Users\pc\.local\bin\tokencut.exe`, pipx `tokencut-proxy` 0.2.0). Code identical to the repo's main. |
| ODE prior | Ships inside the installed package. |
| ChatGPT route | Config enabled (`gpt-6.1-sol`, `gpt-6-luna`, `gpt-6-astra`). Login file and LiteLLM key present. Connector **not started**; login **not verified**. |
| LiteLLM install | Present in `~/.tokencut/litellm-venv`. |
| Docker | Installed, daemon **not running**. Not needed (D9). |
| Gateway | Not running. |
| Bugfix tasks | Unused task list is in `cache/swebench_lite_test.json`. **Not chosen yet. Not validated** (official fail-before / pass-after check not run). |
| Bugfix environments | Old laptop path `E:/FYP/swebench-envs/` **not present**. New environments needed for django, matplotlib and scikit-learn. |
| tests (SWT-bench Verified) | **Not downloaded.** Tasks not chosen. Must exclude ODE and step D tasks. |
| explain (RepoQA) | **Not installed.** Similarity measure **not confirmed** (PyPI page says tree-sitter comparison; project homepage says BLEU). |
| feature (FEA-Bench) | Unused count **not known**. Not chosen, not validated. |
| refactor (RefactorBench) | Unused count **not known**. Not chosen, not validated. |
| run_action | Local git setup needs rebuilding (old environments missing). |
| Claude Code model | Set explicitly for each run (D5). |

## 4. Steps before the first run

1. Choose the 20 task IDs for each type and record them in a task list file (one per type).
2. Validate every chosen task: the official test fails on the base code and passes with the fix. Drop and replace any task that fails.
3. Exclude every task used in ODE training, ODE tuning, or step D.
4. Build the environments for the chosen bugfix and feature/refactor tasks, and the local run_action setup.
5. Install RepoQA and check its similarity measure in the code. Record the threshold used.
6. Download and index SWT-bench Verified; choose 20 tasks not used in ODE or step D.
7. Start `tokencut` and confirm the ChatGPT connector responds. Record that the login works.
8. Confirm the Claude Code version and settings are identical for both arms.
9. Record the TokenCut commit used for the run.
10. Restart the gateway between phases.

## 5. Open items (not decided)

- **O1 Pilot:** whether to run a small pilot (2 tasks) to measure plan usage per session. Deferred by D15.
- **O2 Turns per session:** the estimate of 720 turns assumed 3 turns per session, as in the ODE runs. The number of turns for each type has **not been decided**. RepoQA is a single question, so it may be one turn. Each type should use the number of turns its dataset needs.
- **O3 Plan usage:** whether 240 sessions fit in the remaining weekly limit. Depends on O1 and O2.
- **O4 ChatGPT route limit:** how much the with arm's GPT runs can use, and whether it is affordable.
- **O5 RepoQA similarity measure:** which measure and threshold the scoring code uses.
- **O6 Feature and refactor pools:** how many unused tasks exist. Needed to confirm 20 per type is possible.
- **O7 Task selection rule:** how the 20 tasks per type are chosen (random seed, or a fixed list).
- **O8 Cache and time gap:** the phase order gives a long gap between the arms' runs. Warm-start cost corrects the first request only. Whether to change the order (for example, paired per task) is open.

## 6. Limits of the test (to state in any report)

- The with arm combines trimming and ODE's model choices, so their effects cannot be separated.
- Phase order means the arms run at different times. Warm-start cost corrects only the first request.
- ODE's results so far are offline estimates. This is the first live test at this scale.
- With 20 tasks per type, only large differences will be clear.
- The types are different kinds of work. Do not rank them.
- The without arm (Sonnet) and the with arm (mostly cheaper models) differ in model. Any cost saving mixes trimming with model choice.

---

## 7. Setup progress (2026-12-04, after the plan was recorded)

Nothing has been run. No model calls. The test has not started.

### Decisions added on 2026-12-04
| # | Topic | Decision |
|---|---|---|
| D16 | Turns per session | **3 turns per session**, the same as the earlier ODE testing, for every type. The turns for explain (RepoQA, one question) are **not yet defined** (open, see O2). |
| D17 | Task selection (O7) | **Random sample with a fixed seed.** Seed **20261204** (the decision date). The same code and seed give the same tasks. |
| D18 | RepoQA measure (O5) | Read from RepoQA 0.1.2 (PyPI) source, not from the web page. See section 7.3. **Proposed primary threshold: 0.8**, with the full curve (0.0–1.0) also reported. The primary threshold is a choice, so it is listed as proposed until confirmed. |

### 7.1 Bugfix tasks: done
- Script: `eval/with_without_select.py` (no model calls, no network).
- Pool: **110 unused SWE-bench Lite tasks** (django 88, matplotlib 11, scikit-learn 11). Excludes ODE training tasks, step D, the dev and test sets in `eval/tasks_iter2.json`, and sympy 13471.
- Selected 20 with seed 20261204: `eval/results/with_without/selection_bugfix.json`.
- **Not yet done:** the official check for each task (fail before the fix, pass after). The environments for django, matplotlib and scikit-learn are not built.

### 7.2 Other types: not yet selected
| Type | Dataset | Status |
|---|---|---|
| tests | SWT-bench Verified | **Hosting not confirmed.** The web search did not find an official Hugging Face dataset for the Verified split. Its upstream is SWE-bench Verified (`princeton-nlp/SWE-bench_Verified`), but the SWT-bench Verified subset itself must be confirmed on the logic-star-ai SWT-Bench repository (github.com/logic-star-ai/SWT-Bench) before selecting. |
| explain | RepoQA, Python only | Code read (7.3). Dataset not yet downloaded. |
| feature | FEA-Bench | **Partial release.** Microsoft's Hugging Face dataset (`microsoft/FEA-Bench`) is a partial release. The rest has to be fetched from GitHub with the released scraping code. The usable pool is not yet counted (O6). |
| refactor | RefactorBench | Dataset is on GitHub (`microsoft/RefactorBench`). Usable pool not yet counted (O6). |
| run_action | Local git setup | The old environments (`E:/FYP/swebench-envs/`) are missing. Not rebuilt. |

### 7.3 RepoQA scoring, read from the code (RepoQA 0.1.2)
- The model's answer is compared with **every function** in the repository's candidate list (the needles), using **BLEU** (`sentence_bleu`, smoothing method 4) on whitespace-split tokens.
- A task passes when the **best-matching function is the correct one** and that BLEU score is **at or above the threshold**.
- The code reports results at every threshold from 0.0 to 1.0. **I found no default threshold of 0.8 in the code.** The 0.8 figure comes from the PyPI description, so it is a proposal, not a code default.
- So "exact match" was wrong, and the score is BLEU-based, not a tree-sitter comparison.

### 7.4 Still to do before the first run
1. Confirm SWT-bench Verified's hosting and select 20 tasks with the same seed rule, excluding ODE and step D tasks.
2. Decide the explain turns (O2) and check the RepoQA Python subset (20 tests).
3. Decide the feature and refactor pools after counting them (O6), then select 20 each with the seed rule.
4. Build the environments and run the official check on every chosen task. Replace any task that fails.
5. Rebuild the run_action setup.
6. Start `tokencut` and check that the ChatGPT connector responds, with no model request.
7. Record the TokenCut commit for the run.

---

## 8. Decisions after review (2026-12-04, later)

| # | Topic | Decision |
|---|---|---|
| D19 | Pilot | **No pilot.** Go straight to the full run. Plan-usage per session is measured during the full run instead. (Closes O1.) |
| D20 | RepoQA threshold | **0.8**, the standard value in the RepoQA paper (arXiv:2406.06025): a minimal BLEU similarity of 0.8 between the model's function and the needle, with the paper's headline results at 0.8. Full curve kept as a secondary result. (Closes the threshold part of O5.) |
| D21 | run_action name | Keep the name **run_action**. |
| D22 | SWT-bench Verified | Download is allowed if needed, after the space check (section 9). |

### 9. Disk space check (2026-12-04)
- Free space: C: 16.1 GB, D: 7.4 GB (the repo drive), F: 2.3 GB.
- Existing repo checkouts in `swebench_repos/` (django 141 MB, matplotlib 187 MB, scikit-learn 74 MB, plus others): about 0.8 GB in total, already on disk.
- RepoQA package: 0.03 MB (wheel). Its test data is a separate download, size not checked.
- SWT-bench Verified and FEA-Bench Hugging Face metadata: about 2 MB and 1 MB. The FEA-Bench full data needs GitHub clones, not checked.
- Environments (one per repo) are the largest item and were not measured. Estimate: 1–2 GB each.
- Estimated total for the whole test: roughly 5–12 GB, which does not fit comfortably on D: (7.4 GB free) with a safety margin. C: is the better place for new environments and downloads.

---

## 10. Turns per type, from the ODE runs (2026-12-04)

Each session is 3 turns, as in the ODE runs. The three turns follow the ODE data for each dataset:

| Type | Dataset | Turns (ODE pattern) |
|---|---|---|
| bugfix | SWE-bench Lite | explain, fix, tests |
| feature | FEA-Bench | explain, feature, tests |
| refactor | RefactorBench | explain, refactor, run_action |
| tests | SWT-bench Verified | **No ODE sessions.** ODE's tests turn was the third turn of bugfix and feature sessions. **Open:** the three turns for this type. |
| explain | RepoQA | **No ODE sessions** for RepoQA. **Open:** the three turns for this type. |

## 11. Downloads and selections (2026-12-04)

- **SWT-bench Verified** downloaded: `eth-sri/SWT-bench_Verified_bm25_27k_zsb` (433 tasks, 21.6 MB), saved to `cache/swt_bench/` (gitignored). This is the Verified subset with 433 tasks. Earlier notes gave 90 for Verified, which came from a search snippet and is wrong.
- **Tests selection** (seed 20261204): 20 tasks from the 433, excluding ODE, step D, the dev and test sets, sympy 13471 and the bugfix selection. Saved to `eval/results/with_without/selection_tests.json`.
- **Bugfix selection** unchanged: `selection_bugfix.json`.
- Script: `eval/with_without_select.py`, run as `python -m eval.with_without_select bugfix` or `... tests`.

## 12. Environment space (measured and estimated)

- **Measured:** a django virtual environment with three packages took **29 MB** (on C:). It was deleted after the measurement.
- **Estimated (not measured):** one environment per repository needed by the selected tasks. Scientific packages are much larger: numpy wheel 14 MB, scipy 30 MB, matplotlib 9 MB, scikit-learn 8 MB (PyPI wheel sizes, from the PyPI index). Installed size is usually 2–4 times the wheel size. Compiled repositories (scikit-learn, astropy) can need more while building.
- **Repositories needed by the selected tasks:** django, matplotlib, scikit-learn (bugfix), and django, sympy, astropy, scikit-learn, sphinx, xarray, pytest (tests). Their checkouts are already in `swebench_repos/` (about 0.8 GB).
- **Estimate for all environments:** roughly **2–4 GB**. C: has 16 GB free, which fits comfortably. D: has 7.4 GB free, which is tight.
- **Feature and refactor** environments are not counted yet, because their tasks are not selected.

---

## 13. Setup check (2026-12-04, evening): status before any run

Nothing has been run. No model request was sent. Services were started only to check them, and then stopped.

| Item | Status |
|---|---|
| Git identity | Commits use the configured name `Masooma-Ali` and the configured address. No change made. |
| TokenCut gateway | **Works** when started with the installed package's Python and the saved config: trim mode, moderate tier, ODE on with 6 arms, Claude and GPT routes. (Started by hand with the wrong Python, it failed; started with the right one, it works.) |
| LiteLLM connector (port 8788) | **Works.** Health check passes and it lists `gpt-6.1-sol`, `gpt-6-luna`, `gpt-6-astra`. |
| ChatGPT login | **Not verified.** A real request would spend ChatGPT subscription usage, so it needs approval. |
| SWT-bench Verified | Downloaded (433 tasks). Tests selection saved. |
| Bugfix selection | Saved, unchanged. |
| Environments on C: | **Not built.** Blockers below. |
| Official check for each task | **Not done** (needs environments). |
| Results recorder | **Not built.** Fields listed below. |

**Blockers for the environments**
- **Many library versions.** The selected tasks pin 15 different versions. Some are very old (scikit-learn 0.20 and 0.21, xarray 0.12, pytest 5.0, sympy 1.0, astropy 5.0). They need older Python versions, which are not installed.
- **No C compiler** on this machine (`gcc` and `cl` not found). Some old packages must be compiled.
- **No Linux environment.** The only WSL distribution is Docker's internal one. Docker Desktop is installed but stopped.
- **Disk.** Per-task Docker images can take several GB each. C: has 16 GB free.

**Options**
1. Start Docker Desktop and use the official per-task images. This is the standard route for these benchmarks, but it needs disk space and time.
2. Use a smaller set of tasks whose versions can run here, which would change the 20-per-type plan.
3. Run the environment build on a Linux machine.

**Result record: fields requested** (to be built, and checked before the run)
- Per session: type, task ID, arm (without or with), ODE's chosen arm, trim mode and tier, model requested and model used, Claude Code version, TokenCut commit, start and end time.
- Outcome: pass or fail under the type's rule, the grader's output, the exact commands and tests run.
- Tokens: input, output, cache read, cache write, before and after trimming (with), and per turn.
- Cost: list-price cost per session and per turn, billed usage, warm-start cost.
- Latency: time to first token, total time, time added by TokenCut.
- Turns: number of requests per turn, re-reads, agent confusion notes.
- Outputs: the agent's final answer and the patch or test it produced.
- Aggregates per type: solve rate with and without, cost and token change, latency change, margin of error, ODE's arm mix.

---

## 14. Decision after the environment check (2026-12-04)

| # | Topic | Decision |
|---|---|---|
| D23 | Version cutoffs | **Only tasks whose library versions can run on this machine** (Windows, Python 3.11, no compiler) are eligible. Cutoffs (minimum version, my choice, not from a paper): django ≥ 3.2, matplotlib ≥ 3.5, scikit-learn ≥ 1.0, sympy ≥ 1.9, sphinx ≥ 4.2, xarray ≥ 2022.01, pytest ≥ 6.0, astropy ≥ 5.1. Selection is still a seeded random sample (seed 20261204) from the eligible pool. The report must state that the sample is filtered this way and that results describe this subset. |

Pool sizes with this rule: bugfix 82 of 110; tests 196 of 367.

---

## 15. Remaining setup items (2026-12-04, night)

### Decisions
| # | Topic | Decision |
|---|---|---|
| D24 | Turns for explain and tests | Same pattern as the ODE runs for bugfix (explain, fix, tests). **explain (RepoQA):** turn 1 is the RepoQA question (graded by the RepoQA rule); turns 2 and 3 are follow-up questions on the same function (not graded). **tests (SWT-bench):** turn 1 explain the issue, turn 2 fix, turn 3 write the reproducing test (graded). **To review:** RepoQA turns 2 and 3 are my choice, since no ODE explain run had a single question. |
| D25 | Eligible pools for feature and refactor | **Feature (FEA-Bench):** only the five repositories with a D23 cutoff (sympy, scikit-learn, matplotlib, sphinx, astropy). The other 78 repositories are not eligible until their versions are checked. **Refactor (RefactorBench):** requests, flask and django only (small environments). This is provisional until the environments are built. Both exclude every ODE task. |
| D26 | RefactorBench prompt variant | **Not decided.** RefactorBench has three prompt variants (base, descriptive, lazy). The selection uses the base variant. |

### Results
- **ChatGPT login: works.** One minimal request to `gpt-6.1-sol` through the connector returned `ok` (1,641 tokens). The connector was then stopped.
- **FEA-Bench pool:** 1,401 released tasks. Eligible after D23 and D25: **129**. Feature sample of 20 drawn with seed 20261204: `eval/results/with_without/selection_feature.json`. FEA-Bench's released file has no problem statements or patches, so each chosen task must be fetched from GitHub before the run.
- **RefactorBench pool:** 100 base tasks in 9 repositories. Eligible (requests, flask, django) after excluding ODE's 10: **24**. Refactor sample of 20 drawn with seed 20261204: `eval/results/with_without/selection_refactor.json`.
- A duplicate was found and removed: `flask-debughelpers-to-helpers.py` is the same task as ODE's `flask-debughelpers-to-helpers`.

### Still not done
- Environments for all chosen tasks, and the official check (fails before, passes after).
- FEA-Bench problem statements and patches from GitHub for the 20 chosen features.
- RepoQA's Python dataset (not downloaded).
- Results recorder (not built).

---

## 16. Open items: status (2026-12-04, late)

| # | Topic | Status |
|---|---|---|
| D26 | RefactorBench prompt variant | **Decided: base** (the variant in the selection). Other variants (descriptive, lazy) are not used. |
| D27 | Python for old Django tasks | Django 3.2 tasks specify Python 3.6 (SWE-bench spec). Python 3.6 has no Windows build available, so these 8 tasks run on **Python 3.9** (Django 3.2 supports 3.9). Each task's tests must still pass before/after on that version. Report as a deviation. |
| D28 | Reference fix for SWT-bench tasks | The SWT-bench parquet's reference fix (`test_patch` column) is malformed for every Django 3.2 task (hunk headers and context do not match the base commit), so it cannot be used for fail-before / pass-after. For SWT tasks the reference fix is the **upstream pull request's changes under `django/`** (same PR number as the instance ID); the test patch is still the SWT-bench one. Also: SWT columns are swapped relative to SWE-bench (`patch` = test patch in `<patch>` tags). Report as a deviation. |
| D29 | Matplotlib and astropy dropped; Django replacements | matplotlib (8 tasks) and astropy (2 tasks) need a C compiler (editable install) or Docker, which this laptop does not have ready. Dropped: 6 matplotlib bugfix and 4 matplotlib/astropy tests tasks. Replacements: 6 Django bugfix and 4 Django tests tasks, drawn in seeded order from the same eligible pools, validated natively (fail before / pass after) on the Django environments already built. Each type stays at 20. Sphinx 10614 and sympy 21596 remain in the tests selection and still need their environments. |
| D30 | Sphinx 10614 replaced; sympy 21596 validated | Sphinx 10614 is skipped in both states ("graphviz dot is not available"), so it cannot be validated. Graphviz is not installed and is not to be downloaded (user decision). Replaced by django__django-16255 (Django 4.2 tests), validated natively (fail before / pass after). sympy__sympy-21596 validated on the archive snapshot of base 110997fe (pytest validator, --ref HEAD); the tests type stays at 20. |
| RepoQA data | Python test data | **Downloaded**: release 2024-06-23, 12.5 MB, `cache/repoqa-2024-06-23.json.gz`. The package's default release (2024-04-20) gives 404, so the later release is used. |
| RepoQA selection | 20 of 100 Python needle tests | **Done** (seed 20261204): `eval/results/with_without/selection_explain.json`. RepoQA needs no environment: the code is in the data. |
| FEA-Bench full data | Problem statements and patches | **Blocked.** The released file has only metadata. The full data is built by `feabench.get_dataset`, which needs a **read-only GitHub token**. Without one, the GitHub API limit (60 requests per hour) was already exceeded on this machine. |
| Results recorder | Fields in section 13 | **Built**: `eval/with_without_record.py`, one JSON line per session in `eval/results/with_without/runs/<type>.jsonl`. Checked with a self-test (removed). |
| Environments and official check | bugfix, tests, feature, refactor | **Not done.** See below. |

**Environments and checks (what is left)**
- bugfix: 20 tasks in django (3.2–5.0), matplotlib 3.7 and scikit-learn 1.3.
- tests: 20 tasks in django, sympy, astropy, sphinx, xarray, pytest and matplotlib.
- feature: 20 tasks from sympy, scikit-learn, matplotlib, sphinx and astropy, after the GitHub fetch.
- refactor: 20 tasks in requests, flask and django (RefactorBench).
- Each chosen task must fail before the fix and pass after, using its official test command. Failing tasks are replaced from the seeded list, and each replacement is recorded.
- Environments are built on C: (about 2–4 GB estimated, not measured).
