# With / without TokenCut: EDA of the four task types (cleaned)

## Cleaning log

- bugfix: kept: 20
- bugfix: rows read: 20
- bugfix: selected IDs not found in raw data: 0
- explain: kept: 20
- explain: rows read: 20
- refactor: kept: 20
- refactor: rows read: 20
- tests: columns swapped to SWE-bench meaning (SWT-bench layout): 20
- tests: kept: 20
- tests: rows read: 20
- tests: selected IDs not found in raw data: 0

- Task IDs shared between types: 0

## Per type

### bugfix (20 tasks)

- Repos: {'django/django': 14, 'matplotlib/matplotlib': 6}
- Versions: {'3.7': 5, '3.2': 4, '4.0': 4, '4.2': 4, '4.1': 1, '5.0': 1, '3.6': 1}
- Created: 2020-05-13 to 2023-05-31

| measure | median | min | max |
|---|---|---|---|
| fail_to_pass_tests | 1.0 | 1.0 | 7.0 |
| pass_to_pass_tests | 29.0 | 8.0 | 817.0 |
| patch_files | 1.0 | 1.0 | 1.0 |
| patch_changed_lines | 8.0 | 1.0 | 69.0 |
| test_patch_changed_lines | 11.0 | 1.0 | 321.0 |
| problem_chars | 1043.0 | 387.0 | 19267.0 |

### tests (20 tasks)

- Repos: {'django/django': 14, 'astropy/astropy': 2, 'matplotlib/matplotlib': 2, 'sphinx-doc/sphinx': 1, 'sympy/sympy': 1}
- Versions: {'3.2': 4, '5.0': 4, '4.1': 3, '5.1': 2, '4.0': 2, '4.2': 1, '3.6': 1, '3.7': 1, '7.2': 1, '1.9': 1}
- Created: 2020-07-21 to 2023-07-17

| measure | median | min | max |
|---|---|---|---|
| fail_to_pass_tests | 1.0 | 1.0 | 9.0 |
| pass_to_pass_tests | 52.5 | 2.0 | 786.0 |
| patch_files | 0.0 | 0.0 | 1.0 |
| patch_changed_lines | 5.5 | 2.0 | 55.0 |
| test_patch_changed_lines | 21.5 | 10.0 | 117.0 |
| problem_chars | 1624.5 | 145.0 | 4907.0 |

### explain (20 needles)

- Repos: {'psf/black': 3, 'openai/openai-python': 3, 'locustio/locust': 3, 'marshmallow-code/marshmallow': 3, 'Ciphey/Ciphey': 2, 'reactive-python/reactpy': 2, 'python-poetry/poetry': 2, 'ethereum/web3.py': 2}

| measure | median | min | max |
|---|---|---|---|
| function_lines | 16.0 | 5.0 | 43.0 |
| code_ratio | 0.2 | 0.0 | 0.79 |
| question_chars | 840.0 | 525.0 | 1251.0 |

### refactor (20 base tasks)

- Repos: {'django': 15, 'requests': 3, 'flask': 2}
- Raw RefactorBench files are not stored locally, so only IDs are profiled.

