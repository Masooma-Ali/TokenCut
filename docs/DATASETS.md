# Datasets: what TokenCut has seen, and what is left for with/without testing

Written 2026-12-04, after ODE task set 2 (PR #32). This page is for whoever runs the
**with / without TokenCut** test, the main result for the report and the presentation.
It says which data every earlier test used, which tasks are therefore **not fair to test on**,
and what is still unused. Numbers are taken from the files named; see `docs/DECISIONS.md`,
`docs/FULL_RESULTS.md` and `docs/RESULTS_REPORT.md` for the full results.

## 1. Rules for the with/without test (read first)

1. **Do not test on tasks TokenCut or ODE was tuned or trained on.** ODE's packaged prior
   (`tokencut/ode/priors/ode_prior.npz`) was trained on every turn of the 49 tasks in §3.
   Testing on them would score ODE on its own training data. The 40 dev tasks (§2.1) were
   used to tune trimming. Both groups are listed in §3; the unused pool is in §4.
2. **Report per task type.** Leave-one-task-out (PR #32) shows ODE is reliable on bug fixes,
   explanations and test-writing, and still weak on features, refactors and commits (only 10
   training tasks each). A mix of task types, reported per type, is the honest test.
3. **Same settings in both arms except TokenCut.** Same Claude Code version, same requested
   model, same prompts, same effort, same task start state. Record the TokenCut commit
   (the prior changes with every retraining).
4. **Cache order effect.** Whichever run goes second can find Anthropic's prompt cache warm.
   Step D fixed this by also reporting **warm-start cost** (first request's cache writes billed
   as reads), see `docs/FULL_RESULTS.md` §1 and §9.
5. **One run per task is noisy.** In step D the per-bug saving was −14 % but its 95 % interval
   included zero, because the agent's number of steps varies a lot. Plan more tasks or repeat
   runs if a significant cost result is wanted, and use a paired test (same task, both arms).
6. **Grade with official checks only** (SWE-bench FAIL_TO_PASS / PASS_TO_PASS, SWT-bench rule,
   FEA-Bench tests, RefactorBench checks): graders already exist in `eval/ode_tasks.py` and
   `eval/stepd_validate.py`. Validate each task first: the official test must fail on the
   base code and pass with the official fix.
7. **Ask before spending.** Live runs use API / plan quota. Logs (`logs/`) hold prompts and
   code: never commit them; commit numbers-only CSV / JSON summaries.

## 2. Every dataset used so far

| # | Dataset | Source | Used for | Size used | Results |
|---|---|---|---|---|---|
| 2.1 | SWE-bench Lite **dev** set | SWE-bench Lite test split (`cache/swebench_lite_test.json`, 300 tasks) | Iteration 1: tuning the trimming tiers (offline, gold-chunk recall) | 40 tasks: pytest 16, django 15, requests 6, flask 3 (`eval/tasks_iter2.json` `dev`, = `tasks_iter1.json`) | `eval/results/iter1_summary.md`, FULL_RESULTS §2.1 |
| 2.2 | SWE-bench Lite **held-out test** set | same | Offline head-to-head benchmark vs BM25, embeddings, head, random (no agent, no API) | 81 tasks: sympy 14, matplotlib 12, scikit-learn 12, django 11, sphinx 10, astropy 6, pylint 6, xarray 5, seaborn 4, pytest 1 (`tasks_iter2.json` `test`) | `eval/results/benchmark_test.md` (TokenCut 85.6 % recall at 35 %, level with BM25 / embeddings) |
| 2.3 | Playground repo | `fixtures/sample_repo` (ours) | First live sessions C1, L1, L3 (12 tasks in one session), ODE phase 6 live check (5 typed tasks) | tiny | FULL_RESULTS §5, §8; DECISIONS 2026-11-27 |
| 2.4 | SWE-bench Lite sympy **13471** | SWE-bench Lite | Live sessions S1 / S4 / S5 (model switch + tool pruning) | 1 task | FULL_RESULTS §5.2–5.3 |
| 2.5 | **Step D** bugs: SWE-bench Lite sympy | SWE-bench Lite | **The earlier with/without test**: Claude Code + Haiku, A = shadow (no change) vs B = moderate + R8 + R10; then again with P1 features | **29 tasks** (`eval/results/stepd/task_list.txt`) | 18/29 without vs 19/29 with; cost per bug −14.4 % warm start (CI includes 0). P1: 18/29 vs 22/29. FULL_RESULTS §9, RESULTS_REPORT §7–8 |
| 2.6 | Mini-SWE-Agent trajectories | public SWE-bench submissions (sonnet-4-5, glm-4.6 runs) | Offline replay through the trimmer (agent that reads whole files) | 2 × 75 sessions | `eval/results/mini_swe/summary.md` (6.8 % / 5.7 % saved) |
| 2.7 | SWE-chat | SALT-NLP, gated (ODC-BY) | Training and testing the prompt router (task type of a user message) | 229,909 prompts, split by repository | RESULTS_REPORT §11, `eval/results/prompt_router/` |
| 2.8 | Attachment benchmarks | ChartQA, DocVQA, InfographicVQA, MMLongBench-Doc, WikiTableQuestions (Hugging Face samples) | Image / PDF / table trimming quality | 10 items per benchmark (`eval/attachments_datasets.py`) | `docs/ATTACHMENTS_BENCH.md` |
| 2.9 | **ODE 5a**: SWE-bench Lite sympy | SWE-bench Lite | ODE training data: 3 turns per task (explain, fix, write test), all 6 arms forced (+ Opus in a 2-task pilot) | **the same 29 tasks as step D** | 533 graded turns (`eval/results/ode/turns.csv`) |
| 2.10 | **ODE task set 2**: FEA-Bench | microsoft/FEA-Bench (ACL 2025), sympy | ODE training data: explain, feature, tests | 10 tasks: 16248, 17019, 18213, 18953, 20911, 21106, 21689, 22114, 22705, 23111 (`eval/ode_tasks2.json`) | 180 turns |
| 2.11 | **ODE task set 2**: RefactorBench | microsoft/RefactorBench (ICLR 2025), requests 6 + flask 4 | ODE training data: explain, refactor, commit | 10 tasks (`eval/ode_tasks2.json`) | 180 turns, refactor turns regraded (`eval/results/ode/regrade_tasks2.json`) |

The ODE prior and its offline check (leave-one-task-out, by turn type) are in
`eval/results/ode/prior_report.md`.

## 3. Tasks that are NOT fair test data

- **ODE training (49 tasks):** the 29 step D / 5a sympy bugs, the 10 FEA-Bench sympy features
  and the 10 RefactorBench tasks above. ODE's prior has seen every arm's result on them.
- **Trimming tuning (40 tasks):** the dev set (2.1).
- **Already used live:** sympy 13471 (2.4); the playground tasks (2.3) are fine for a smoke
  test but too small for a result.
- The 81 held-out tasks (2.2) were only used **offline** (no agent ran on them, nothing was
  tuned on them). They are usable for a live test, but note in the report that the trimming
  benchmark measured recall on them.

## 4. What is still unused

**SWE-bench Lite (bug fixes), 150 tasks never used anywhere** (300 minus dev, test, step D):

| Repo | Unused |
|---|---|
| django | 88 |
| sympy | 34: 13480, 13647, 13773, 13895, 13915, 13971, 14024, 14308, 14317, 14396, 14774, 14817, 15011, 15308, 15345, 15346, 15609, 15678, 16106, 16281, 16503, 16792, 16988, 17022, 17139, 17630, 17655, 18057, 18087, 18189, 18199, 18532, 18621, 19487 |
| matplotlib | 11 |
| scikit-learn | 11 |
| sphinx | 6 |

Computed from `cache/swebench_lite_test.json` minus `eval/tasks_iter2.json`,
`eval/results/stepd/task_list.txt` and 13471. Each needs validating (rule 6) and an
environment: SWE-bench gives a Python / package version per task; older sympy (13xxx–16xxx)
likely needs a different environment from the one on the laptop (built for the step D range,
18698–24909). **SWE-bench Verified** (500 human-checked tasks) shares many tasks with Lite;
check each against §3 before using it.

**Features and refactors:** FEA-Bench and RefactorBench have more tasks than the 10 + 10 used
(other sympy PRs; other RefactorBench repositories). `eval/ode_build_tasks2.py` builds and
validates them the same way; check against §3 first.

## 5. What exists to reuse

| Need | Where |
|---|---|
| Run Claude Code headless through the gateway, one 3-turn session per task, log numbers | `eval/ode_run.py` (`run_one`, `run_turn`, `start_services`), `eval/stepd_run.py` |
| ODE live with Claude Code (`TOKENCUT_ODE=shadow` logs choices but changes nothing; `on` uses them) | `eval/ode_live_check.py`, `tokencut/gateway/ode.py` |
| Graders: bug fix, tests (SWT), explain, feature, refactor, commit | `eval/ode_tasks.py`, `eval/stepd_validate.py` |
| Cost from logged usage at list price | `tokencut/ode/reward.py` (`request_cost`), `eval/ode_regrade.py` (`turn_cost`) |
| Step D analysis (paired comparison, warm-start cost, bootstrap CI) | `eval/stepd_analyse.py` |
| Local environments (Windows laptop) | sympy, requests, flask under `E:/FYP/swebench-envs/` (`ENVS` in `eval/ode_run.py`) |

Costs seen per 3-turn session (task set 2): Haiku arms $0.02–0.05, GPT and Sonnet arms
$0.17–0.44. Step D (Haiku, one bug, 3 messages): about $0.04–0.05.
