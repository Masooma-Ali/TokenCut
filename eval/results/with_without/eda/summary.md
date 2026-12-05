# With / without TokenCut: EDA of the four task types (cleaned)

## Cleaning log

- bugfix: kept: 20
- bugfix: rows read: 20
- bugfix: selected IDs not found in raw data: 0
- explain: kept: 20
- explain: rows read: 20
- refactor: kept: 14
- refactor: rows read: 14
- tests: columns swapped to SWE-bench meaning (SWT-bench layout): 20
- tests: kept: 20
- tests: rows read: 20
- tests: selected IDs not found in raw data: 0

- Task IDs shared between types: 0

## Per type

### bugfix (20 tasks)

- Repos: {'django/django': 20}
- Versions: {'4.0': 6, '3.2': 5, '4.2': 5, '4.1': 2, '5.0': 2}
- Created: 2020-05-13 to 2023-05-31

| measure | median | min | max |
|---|---|---|---|
| fail_to_pass_tests | 1.0 | 1.0 | 7.0 |
| pass_to_pass_tests | 29.0 | 8.0 | 394.0 |
| patch_files | 1.0 | 1.0 | 1.0 |
| patch_changed_lines | 7.5 | 1.0 | 65.0 |
| test_patch_changed_lines | 13.0 | 1.0 | 321.0 |
| problem_chars | 971.5 | 387.0 | 2846.0 |

### tests (20 tasks)

- Repos: {'django/django': 19, 'sympy/sympy': 1}
- Versions: {'4.1': 5, '3.2': 4, '5.0': 4, '4.0': 3, '4.2': 3, '1.9': 1}
- Created: 2020-08-12 to 2023-07-17

| measure | median | min | max |
|---|---|---|---|
| fail_to_pass_tests | 1.0 | 1.0 | 9.0 |
| pass_to_pass_tests | 52.5 | 20.0 | 282.0 |
| patch_files | 0.0 | 0.0 | 3.0 |
| patch_changed_lines | 5.5 | 2.0 | 93.0 |
| test_patch_changed_lines | 20.5 | 10.0 | 88.0 |
| problem_chars | 1330.0 | 145.0 | 4085.0 |

### explain (20 needles)

- Repos: {'psf/black': 3, 'openai/openai-python': 3, 'locustio/locust': 3, 'marshmallow-code/marshmallow': 3, 'Ciphey/Ciphey': 2, 'reactive-python/reactpy': 2, 'python-poetry/poetry': 2, 'ethereum/web3.py': 2}

| measure | median | min | max |
|---|---|---|---|
| function_lines | 16.0 | 5.0 | 43.0 |
| code_ratio | 0.2 | 0.0 | 0.79 |
| question_chars | 840.0 | 525.0 | 1251.0 |

### refactor (14 base tasks)

- Repos: {'django': 14}
- Raw RefactorBench files are not stored locally, so only IDs are profiled.

