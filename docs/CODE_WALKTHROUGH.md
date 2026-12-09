# TokenCut code walkthrough (for the panel)

**How to use this file.** Every important step in the code has a comment tagged `[#N]`.
Press Ctrl+F (or `grep -rn "\[#19\]" tokencut tests`) to jump to it. The brackets matter:
searching `[#1]` does not match `[#19]`. Sub-steps use letters (`[#19a]`). Each test file starts
with a `# [TEST GUIDE]` block, and the most important single tests have a `# [TEST KEY]` comment.

Comments only: no code was changed. Ruff and the full test suite passed after the comments
were added.

---

## 1. The big picture in one diagram

```
 Claude Code / Cline / Gemini CLI
        │  HTTP POST (the whole conversation, every turn)
        ▼
 ┌──────────────────────── TokenCut gateway (127.0.0.1:8787) ────────────────────────┐
 │ [#5] forward()  key check, read body                                               │
 │ [#6] is it a model call?                                                           │
 │ [#7] ODE chooses model × trim level at a new task  ─┐ (gateway/ode.py, ode/*)      │
 │ [#8] ODE writes the model into the body            ─┘                              │
 │ [#9] trim mode → analyse() first;  shadow mode → send original, analyse in parallel │
 │      [#10] analyse (records.py)                                                    │
 │        [#11] adapter: JSON → Segments  [#12] classify tool results [#13] count      │
 │        [#14] trim_with_cache_events (history.py)                                   │
 │           [#15] on-arrival trimming (trimmer.py)                                   │
 │               [#18] which method?  → [#19] Python code (codeview.py)               │
 │                                    → [#20] logs / search (textcut.py)              │
 │           [#21] which conversation? [#22] cache event? → [#24] history notes       │
 │           [#26] new task? → R10 masking if it pays off                             │
 │           [#27] re-apply remembered decisions byte-identically (cache safety)      │
 │        [#29] images / PDFs  [#30] CCR + lazy tools  [#31] briefs  [#32] note        │
 │        [#33] back to bytes                                                         │
 │ [#34] route: direct, or through hidden LiteLLM (Claude and GPT)                    │
 │ [#35] send upstream (fallback if LiteLLM is down)                                  │
 │ [#36] read billed usage from the reply   [#37] inline retrieve (CCR)               │
 │ [#38] stream the reply back unchanged    [#39] write the numbers-only log line     │
 └────────────────────────────────────────────────────────────────────────────────────┘
        ▼
 Anthropic / OpenAI (ChatGPT) / Gemini
```

The **offline engine** ([#40]–[#53]) is the Iteration 1 pipeline: repo → chunks → graph →
scores → 4 tier variants. The live gateway reuses it on **one file at a time** inside [#19].

---

## 2. Index of all step ids

### Gateway start
| Id | File | What happens |
|---|---|---|
| [#1] | `tokencut/gateway/__main__.py` | `python -m tokencut.gateway` starts uvicorn with `create_app()` |
| [#2] | `gateway/app.py` `GatewayConfig.from_env` | every `TOKENCUT_*` variable → one config object |
| [#3] | `gateway/app.py` `create_app` | log, session store, router model, ODE chooser, HTTP client, routes |
| [#4] | `gateway/app.py` | `/tokencut/health`, `/stats`, `/recent`, `/system`, `/inspect`, panel page |

### One request, step by step
| Id | File / function | What happens and why |
|---|---|---|
| [#5] | `app.py` `forward` | entry for every request; `x-tokencut-key` check; start the numbers-only `record` |
| [#6] | `app.py` | only POST to the model endpoint is analysed; other paths are just forwarded |
| [#7] | `app.py` → `gateway/ode.py` `choose` | ODE picks an arm at a new typed task (shadow / on) |
| [#8] | `app.py` → `ode.py` `apply_arm` | the arm's model is written into the body **before** trimming and routing |
| [#9] | `app.py` | trim: analyse then send; shadow: send original, analyse in parallel (no latency) |
| [#10] | `gateway/records.py` `analyse` | the trimming orchestrator; order of all trimming steps; fail open |
| [#10a] | `records.py` → `virtual.resolve` | replace "unknown tool" errors with real answers to TokenCut's own tools |
| [#10b] | `records.py` | adapter parse + attachment token estimates |
| [#10c] | `records.py` | text trimming: with cache events [#14] or on-arrival only [#15] |
| [#11] | `gateway/adapters/anthropic.py` `parse` (+ openai.py, gemini.py) | provider JSON → list of Segments, each with a JSON path |
| [#11a] | `adapters/anthropic.py` | tool results: name found from the earlier tool_use id |
| [#11b] | `adapters/common.py` `SegmentBuilder` | token count + result kind per segment |
| [#11c] | `adapters/common.py` `set_text` | the only write-back: replace one string at a path |
| [#12] | `gateway/classify.py` | tool result kind: file_read / command_output / search / other |
| [#13] | `records.py` `token_breakdown` | tokens per kind (system, tools, user, tool results ...) |
| [#13a] | `gateway/media.py` `with_media_tokens` | provider-billed tokens of images and PDFs |
| [#14] | `gateway/history.py` `trim_with_cache_events` | the whole text-trimming plan (steps 1–6) |
| [#15] | `gateway/trimmer.py` `trim_request` | on-arrival trimming, cache-safe by design |
| [#16] | `trimmer.py` | running context: last user text, calls, edited files |
| [#16a] | `trimmer.py` `_call_path` | which file a call read (`file_path`, or `cat x.py` via Bash) |
| [#17] | `trimmer.py` | a repeated identical tool screenshot → note |
| [#18] | `trimmer.py` `_trim_result` | protection rules (R8 diff / "full", tables, PDF, edit safety) then method by kind |
| [#18a] | `trimmer.py` `_mentioned` | edit safety: did the user name this file? |
| [#19] | `gateway/codeview.py` `trim_file_listing` | Python file: keep relevant functions verbatim, markers for the rest |
| [#19a] | `codeview.py` `parse_listing` | split `"  12→code"` into prefix and code |
| [#19b] | `codeview.py` `select_lines` | run the offline engine on this one file |
| [#19c] | `codeview.py` `render` | kept lines verbatim, `[TokenCut: lines a-b of f.py omitted …]` |
| [#19d] | `codeview.py` | named-code rule: code the user names or a traceback hits is always whole |
| [#20] | `gateway/textcut.py` `trim_output` | logs / search: tail 40, error lines ±2, head 15, within budget |
| [#21] | `gateway/session.py` | conversation key, fingerprints, per-conversation memory (RAM, LRU 500) |
| [#22] | `history.py` `detect_event` | model_switch / cache_expired / context_full |
| [#23] | `history.py` | re-read protection: a file read again after removal is never removed again |
| [#24] | `history.py` `_history_replacements` | at an event: old outputs / reads → short notes; recent turns kept |
| [#25] | `history.py` | tool pruning decision (opt-in) |
| [#26] | `history.py` `_task_replacements` | R10: mask previous tasks' outputs if saving ≥ cache-rewrite cost |
| [#26a] | `history.py` `_real_user_positions` | how a new task is recognised |
| [#27] | `history.py` | re-apply every pinned decision byte-identically (cache safety core) |
| [#28] | `history.py` | apply tool pruning on every later request |
| [#29] | `records.py` | attachments step |
| [#29a] | `media.py` `adjust_images` | cut plain borders, shrink large images (tool images only) |
| [#29b] | `media.py` `split_pdfs` | text-only PDF pages → text |
| [#30] | `records.py` | CCR store + virtual tools |
| [#30a] | `gateway/virtual.py` `resolve` | answer `tokencut_retrieve` / `tokencut_enable_tools` |
| [#30b] | `virtual.py` `finish_tools` | lazy tool list + catalog; add retrieve tool |
| [#30c] | `gateway/ccr.py` `with_ref` | `tc_…` reference = hash of the original |
| [#31] | `gateway/brief.py` `add_task_briefs` | task briefs (prompt enhancement) |
| [#31a] | `gateway/task_router.py` `prepare` / `OnnxRouter` | rules + ONNX router, 7 labels |
| [#32] | `gateway/note.py` `add_system_note` | fixed note about markers at the end of the system prompt |
| [#33] | `records.py` | new body → bytes (only if something changed) |
| [#34] | `app.py` / `gateway/routing.py` | route: direct, LiteLLM for GPT, LiteLLM for Claude (installed default) |
| [#34a] | `routing.py` `pick_route` | model-name prefixes decide the route |
| [#34b] | `routing.py` `move_tool_documents` | GPT route: PDFs moved out of tool results |
| [#35] | `app.py` | send upstream; LiteLLM down → Anthropic directly; unreachable → 502 |
| [#36] | `app.py` / `gateway/usage.py` `UsageSniffer` | billed usage read from the reply bytes |
| [#36a] | `usage.py` `apply_usage` | where each provider puts input / cache read / cache write / output |
| [#36b] | `usage.py` | streaming vs plain JSON replies |
| [#37] | `app.py` / `gateway/inline.py` | tokencut_retrieve answered inside the reply stream |
| [#37a] | `inline.py` `InlineRetrieve` | splices the continuation into the same stream; usage summed |
| [#38] | `app.py` `relay` | stream the reply back; always finish the log |
| [#39] | `app.py` `_finish` | complete the record |
| [#39a] | `records.py` `RequestLog.add` | JSONL log line, totals |
| [#39b] | `records.py` `summary` | `/tokencut/stats` fields explained |

### Offline engine (Iteration 1, also used inside [#19])
| Id | File | What happens |
|---|---|---|
| [#40] | `tokencut/ingestion/parser.py` `parse_repo` | repo → sorted chunks |
| [#41] | `ingestion/walker.py` | which files (git ls-files, .py only, skip big / binary / vendor) |
| [#42] | `ingestion/python_parser.py` | tree-sitter chunking: module / class / function / method |
| [#42a] | `python_parser.py` `parse_file` | never crashes; CRLF = LF |
| [#43] | `graph/builder.py` `build` | edges: imports, contains, inherits, calls; resolution rules 1–4 |
| [#44] | `graph/modules.py` `ModuleMap` | file ↔ module names, top-level names |
| [#45] | `graph/queries.py` `GraphIndex` | closure (dependencies) and BFS distances |
| [#46] | `trimming/variants.py` `generate_variants` | the 6-step engine producing 4 tiers |
| [#47] | `trimming/query.py` `analyse_query` | traceback / file / symbol mentions |
| [#48] | `trimming/scoring.py` `score_chunks` | 0.5 × graph closeness + 0.5 × BM25 |
| [#49] | `trimming/packing.py` `build_pool` | the "full" context (gateway: all; benchmark: best files ≤ 32k) |
| [#50] | `packing.py` `tier_budgets` | 15 / 35 / 60 / 100 % |
| [#51] | `packing.py` `TierPacker.pack` | nested greedy packing; [#51a] full code, [#51b] skeletons, [#51c] fit |
| [#52] | `trimming/render.py` | "# File:" headers, code or skeletons |
| [#53] | `tokencut/tokens.py` `count_tokens` | the only token counter (tiktoken proxy) |

### ODE (model choice per task)
| Id | File | What happens |
|---|---|---|
| [#60] | `gateway/ode.py` `Chooser.load` | load the trained prior, allowed arms |
| [#61] | `ode.py` `choose` | agent requests only; numbers + conversation + decide |
| [#62] | `ode/features.py` `raw_features` | the 13 task numbers |
| [#62a] | `ode.py` `task_numbers` | when does a typed task start |
| [#63] | `ode.py` `Chooser._decide` | decide per task, never mid-task |
| [#64] | `ode/bandit.py` `HybridLinUCB.choose` | estimate + bonus − switch cost; switch margin; 5 % exploration |
| [#65] | `ode.py` `apply_arm` | write the arm's model id into the body |
| [#66] | `ode/arms.py` `Arm` | 4 models × 2 trim levels, list prices, context windows |
| [#67] | `ode/reward.py` `reward` | r = solved − 0.4 × normalised cost |
| [#68] | `ode.py` `ModelNameRestorer` | optional: reply shows the requested model name |

### Installed product
| Id | File | What happens |
|---|---|---|
| [#70] | `tokencut/cli.py` `main` | the `tokencut` command; unknown args go to Claude Code |
| [#71] | `tokencut/wizard.py` `run_setup` | `tokencut setup` |
| [#72] | `tokencut/launch.py` `main` | start connector + gateway, then Claude Code; stop them after |
| [#73] | `tokencut/userconfig.py` `gateway_env` / [#73a] `agent_env` | config → environment variables |
| [#74] | `tokencut/litellm_proxy.py` | hidden LiteLLM in a private venv |

---

## 3. One request, worked through

Claude Code, Sonnet, trim mode, moderate tier. Turn 5 of a session. The user typed "the
discount in cart.py is wrong" earlier; since then the agent ran `pytest` (a 3,000-token log)
and read `shop/pricing.py` (2,500 tokens).

1. **[#5]** The request arrives at `/anthropic/v1/messages` with the full conversation.
2. **[#6]** It is a POST to the model endpoint, so it will be analysed.
3. **[#9]** Trim mode: `analyse()` runs in a worker thread before sending.
4. **[#11]** The adapter turns the JSON into segments: system, tools, user text, tool calls,
   two tool results (`command_output` for pytest, `file_read` for pricing.py, **[#12]**).
5. **[#14] → [#15]** On-arrival trimming walks the segments oldest first:
   - pytest log ≥ 2,000 tokens → **[#18]** not protected → **[#20]** keeps the last 40 lines,
     the failure lines with context, the first 15 lines, within 35 % of its size.
   - `shop/pricing.py` ≥ 2,000 tokens → **[#18]** the user named `cart.py`, not `pricing.py`,
     and it was not edited → **[#19]** the engine scores its functions against "the discount
     in cart.py is wrong" + the Read call; the discount functions stay verbatim, the rest
     become `[TokenCut: lines 40-95 of shop/pricing.py omitted (812 tokens); read them again if needed]`.
   - If `cart.py` had been read, it would stay whole (edit safety).
6. **[#21] [#22]** Same conversation, same model, 30 seconds since the last request, small
   context → no cache event. No new typed task → no R10 **[#26]**.
7. **[#27]** Nothing old was pinned yet, so old messages are sent as before. The trims from
   step 5 are the same ones turn 4 made for the same results (they only depend on earlier
   text), so the prompt cache still hits.
8. **[#33]** New body → bytes. **[#34]** Route: Claude (via LiteLLM in the installed tool).
9. **[#35] [#36] [#38]** The reply streams back unchanged; usage is read on the way.
10. **[#39]** One log line: tokens by kind, `saved_by` {"command_output": …, "code": …},
    latency, billed usage. No text.

If the user then switches to Haiku (`/model`) → **[#22]** `model_switch` → **[#24]** old
pytest logs become one-line notes with their error lines and "1 failed" summary, old reads
become "read it again if needed" notes, the last 4 turns stay → **[#27]** from then on these
notes are re-sent identically.

---

## 4. Questions the panel may ask, and where to show the answer

| Question | Short answer | Show |
|---|---|---|
| Where does a request enter? | `forward()` | [#5] |
| How do you support 3 providers with one trimmer? | adapters turn each format into Segments with JSON paths | [#11], [#11c] |
| What exactly do you trim? | only tool results ≥ 2,000 tokens; never user / assistant text, system prompt, tool calls | [#15], [#18] |
| How do you trim code? | tree-sitter chunks + graph + BM25 → keep relevant functions verbatim, markers for the rest | [#19], [#46]–[#51] |
| How do you trim logs? | tail, error lines, head, within budget | [#20] |
| Why doesn't trimming break the prompt cache? | a result's trim depends only on earlier text → identical every turn; old history changes only at cache events, and then pinned | [#15], [#22], [#27]; tests `[TEST KEY]` in test_gateway_trimming.py and test_cache_events.py |
| What is a cache event? | model switch to a cold model, cache TTL expired, context nearly full | [#22] |
| What is R10? | at a new user task, old tasks' outputs become notes if the cache maths says it pays | [#26] (cost formula in the comment) |
| How do you avoid breaking the agent's edits? | kept lines are verbatim; files the user named or the agent edited stay whole; diffs / "full" requests protected | [#18], [#18a], [#19c] |
| What if TokenCut crashes? | fail open: original request sent, error only logged | [#5], [#9], test `test_trim_failure_forwards_original` |
| How do you know the real cost? | billed usage read from the provider's reply, not our token estimate | [#36], [#53] |
| What is shadow mode? | forward unchanged, report what trimming would save | [#9] |
| Is user data logged? | numbers only; full bodies only with TOKENCUT_CAPTURE=1 (local) or INSPECT=1 (RAM) | [#5], [#39] |
| How is the graph built? | imports / contains / inherits / calls, name rules 1–4 | [#43] |
| How is relevance scored? | 0.5 × 1/(1+graph distance) + 0.5 × normalised BM25 | [#48] |
| How do tiers work? | nested greedy packing at 15/35/60/100 % | [#50], [#51] |
| What does ODE do? | picks model × trim level per typed task with a hybrid LinUCB bandit | [#60]–[#67] |
| Why decide per task, not per request? | a model switch rewrites the cache | [#63] |
| How is ODE's reward defined? | solved − 0.4 × min(1, cost / C_ref) | [#67] |
| What are task briefs / the system note? | prompt enhancement; added text, cache-safe, opt-in | [#31], [#32] |
| How is it installed and run? | `tokencut setup`, `tokencut` → connector + gateway + Claude Code | [#70]–[#74] |
| How do Claude and GPT both work? | hidden LiteLLM: GPT translated for ChatGPT, Claude login forwarded | [#34], [#74] |

---

## 5. How to read test results

### 5.1 The unit tests (`pytest -q`)
- A dot = one passing test, `F` = a failed check, `E` = the test could not even set up.
  The last line says e.g. `642 passed in 40s` (the count on this branch).
- Each test name is a sentence that must be true, e.g.
  `test_cache_stays_valid_between_events`.
- Every file starts with `# [TEST GUIDE]`: what it proves and which `[#N]` steps it checks.
- `# [TEST KEY]` marks the tests to show a panel:

| Test | Proves |
|---|---|
| `test_gateway_trimming.py::test_cache_safety_earlier_turns_trim_identically` | on-arrival trimming never changes earlier messages between turns |
| `test_cache_events.py::test_cache_stays_valid_between_events` | history decisions are re-sent byte-identical after an event |
| `test_cache_events.py::test_model_switch_masks_old_output_keeps_recent_and_errors` | notes keep errors and summary, recent turns untouched, every call keeps its result |
| `test_cache_events.py::test_switching_back_to_a_recently_used_model_is_not_an_event` | per-model cache warmth |
| `test_cache_events.py::test_new_task_masks_previous_task_outputs` | R10 masking |
| `test_cache_events.py::test_task_masking_skipped_when_it_does_not_pay_off` | R10's cost check |
| `test_gateway_trimming.py::test_file_trim_keeps_relevant_code_verbatim_with_markers` | code trimming |
| `test_gateway_trimming.py::test_file_named_by_user_is_protected` | edit safety |
| `test_gateway_trimming.py::test_shadow_mode_reports_savings_but_sends_original` | shadow mode |
| `test_gateway_trimming.py::test_trim_failure_forwards_original` | fail open |

Run one test: `.venv/bin/python -m pytest -q "tests/test_cache_events.py::test_cache_stays_valid_between_events"`.

Tests never call a real model: a fake provider (`httpx2.MockTransport`) records exactly what
the gateway would have sent, so tests can compare bytes.

### 5.2 The measured results (where each number comes from)

| Result | Where | How to read it |
|---|---|---|
| Offline benchmark (81 held-out SWE-bench Lite tasks) | `eval/results/benchmark_test.md`, RESULTS_REPORT §1 | "recall" = share of the code chunks the real fix edited that survive as full code at a 15 / 35 / 60 % budget. TokenCut 0.68 / 0.86 / 0.90 ≫ truncation and random (p < 0.001); level with BM25 and embeddings (no significant difference). |
| Latency | RESULTS_REPORT §2 | milliseconds the gateway adds per request, median and p95, by request size |
| Live sessions C1–C7 | RESULTS_REPORT §3 | % of request tokens saved; tool definitions dominate small projects, so tool pruning gives the big saving (71 %), trimming alone ~2–6 % |
| Step D (29 sympy tasks, Haiku) | RESULTS_REPORT §7–§8 | resolved with vs without TokenCut (19/29 vs 18/29 core) and cost per task (about −14 %, not statistically certain); 90 % of the saving came from R10 |
| Prompt router | RESULTS_REPORT §11 | accuracy and brief quality of the 7-label classifier at threshold 0.87 |
| With / without TokenCut (newest, 140 sessions) | `eval/results/with_without/runs/per_run_metrics.csv`, DECISIONS D31 | see 5.3 |

### 5.3 The with / without run, column by column

`per_run_metrics.csv` has one row per session (task × arm). `without` = Claude Code with
Sonnet 5.5 straight to Anthropic. `with` = the same prompt through the gateway (trim,
moderate, ODE on, six arms).

| Column | Meaning |
|---|---|
| `task`, `kind` | SWE-bench / Django task id; bugfix, tests, explain or refactor |
| `arm` | `with` or `without` TokenCut |
| `solved` | 1 = the grader passed (bugfix / tests: FAIL_TO_PASS tests pass; explain: right name and file; refactor: checks and tests) |
| `turns` | user turns in the session |
| `wall_s` | seconds, start to end |
| `requests`, `claude_turns` | gateway requests (with arm) / Claude Code turns |
| `input_tokens`, `cache_read_tokens`, `cache_write_tokens`, `output_tokens` | billed usage summed over the session |
| `cost_usd` | list-price cost: billed tokens × the price table in `ode/arms.py`. GPT turns ran on the ChatGPT plan, so their dollar figure is an equivalent, not money paid |
| `api_s` | time spent waiting for the model |
| `models`, `arms` | which models / ODE arms answered, with request counts |
| `median_request_ms` | median request time through the gateway |
| `trim_tokens_saved` | tokens removed by trimming, summed per request (a tool output re-sent in later requests is counted again, so this overstates unique savings) |
| `overhead_median_ms` | median time TokenCut itself added per request |
| `cli_cost_usd` | Claude Code's own cost figure; it prices every turn as Sonnet, so it overstates Haiku / GPT turns |

Totals, summed from that file on 2026-12-08 (solved counts match DECISIONS D31):

| Kind | Tasks | Solved without | Solved with | Cost without (USD) | Cost with (USD) |
|---|---|---|---|---|---|
| bugfix | 20 | 15 | 12 | 4.64 | 3.55 |
| tests | 19 | 16 | 13 | 4.09 | 3.35 |
| explain | 20 | 15 | 10 | 1.52 | 0.14 |
| refactor | 11 | 5 | 4 | 3.03 | 0.63 |
| **all** | **70** | **51** | **39** | **13.28** | **7.67** |

In plain words: with TokenCut (ODE choosing cheaper models, mostly Haiku and GPT) the list-price
cost was about 42 % lower, but fewer tasks were solved in every task type. D31 reports that
no single type's difference reaches p < 0.05 (exact McNemar, p = 0.12 to 1.00). It is one run
per task, so the honest reading is "cheaper, and possibly less successful; not proven
either way". The planned limits of this test are in `docs/WITH_WITHOUT_TEST_PLAN.md` §6, and
the deviations from the plan are listed in D31.
