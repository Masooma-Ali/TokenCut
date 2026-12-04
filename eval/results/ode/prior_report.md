# ODE phase 5b: prior and offline check

Rows: 893 graded turns, 49 tasks, 8 arms (Opus only in the pilot).
C_ref = $0.3813 (Opus p95, 12 turns); cross-check Sonnet p95 x 2 = $0.3375 (294 turns). lambda = 0.4. Turns at or above C_ref (cost score capped at 1): 4.
Rewards: mean 0.776, min -0.400, max 0.996. Turns with context > 100k: 0 of 893.

## Leave-one-task-out (49 tasks, 146 turns where all 6 compared arms were graded; greedy choice, alpha 0)

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| ODE per turn (leave-one-task-out) | 127 / 146 | $5.50 | 0.830 | haiku-aggressive 70, gpt-aggressive 40, haiku-standard 16, gpt-standard 14, sonnet-aggressive 5, sonnet-standard 1 |
| ODE per session (leave-one-task-out) | 118 / 146 | $2.99 | 0.787 | haiku-aggressive 89, haiku-standard 45, sonnet-aggressive 9, sonnet-standard 3 |
| always haiku-standard | 119 / 146 | $2.60 | 0.796 | haiku-standard 146 |
| always haiku-aggressive | 122 / 146 | $2.22 | 0.820 | haiku-aggressive 146 |
| always gpt-standard | 124 / 146 | $16.07 | 0.737 | gpt-standard 146 |
| always gpt-aggressive | 126 / 146 | $12.95 | 0.770 | gpt-aggressive 146 |
| always sonnet-standard | 124 / 146 | $13.23 | 0.755 | sonnet-standard 146 |
| always sonnet-aggressive | 125 / 146 | $10.64 | 0.780 | sonnet-aggressive 146 |
| best per turn (oracle) | 137 / 146 | $2.48 | 0.920 | haiku-aggressive 85, haiku-standard 51, sonnet-aggressive 4, gpt-aggressive 3, sonnet-standard 2, gpt-standard 1 |
| best per session (oracle) | 137 / 146 | $3.79 | 0.911 | haiku-aggressive 83, haiku-standard 39, gpt-aggressive 9, sonnet-aggressive 9, gpt-standard 3, sonnet-standard 3 |
| random arm (expected) | 123.3 / 146 | $9.62 | 0.776 | - |

Per turn ignores switch costs (the data has no mid-session switches); per session keeps
the turn-1 choice. Oracles know every arm's real result: an upper bound, not a policy.

## By turn type (per turn, leave-one-task-out; best fixed rule = highest mean reward)

### bugfix

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| ODE per turn | 22 / 29 | $0.73 | 0.732 | haiku-aggressive 29 |
| best fixed rule (always haiku-aggressive) | 22 / 29 | $0.73 | 0.732 | haiku-aggressive 29 |
| best per turn (oracle) | 24 / 29 | $0.64 | 0.804 | haiku-aggressive 18, haiku-standard 9, sonnet-standard 1, sonnet-aggressive 1 |

### explain

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| ODE per turn | 48 / 49 | $0.94 | 0.959 | haiku-aggressive 30, haiku-standard 15, sonnet-aggressive 3, sonnet-standard 1 |
| best fixed rule (always haiku-aggressive) | 48 / 49 | $0.62 | 0.966 | haiku-aggressive 49 |
| best per turn (oracle) | 48 / 49 | $0.56 | 0.968 | haiku-aggressive 30, haiku-standard 19 |

### feature

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| ODE per turn | 8 / 10 | $1.22 | 0.672 | gpt-standard 8, sonnet-aggressive 2 |
| best fixed rule (always sonnet-aggressive) | 9 / 10 | $0.54 | 0.843 | sonnet-aggressive 10 |
| best per turn (oracle) | 10 / 10 | $0.30 | 0.968 | haiku-standard 5, haiku-aggressive 2, gpt-standard 1, sonnet-aggressive 1, sonnet-standard 1 |

### refactor

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| ODE per turn | 7 / 10 | $0.16 | 0.683 | haiku-aggressive 9, haiku-standard 1 |
| best fixed rule (always haiku-standard) | 8 / 10 | $0.29 | 0.770 | haiku-standard 10 |
| best per turn (oracle) | 9 / 10 | $0.26 | 0.873 | haiku-standard 5, haiku-aggressive 4, gpt-aggressive 1 |

### run_action

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| ODE per turn | 10 / 10 | $0.41 | 0.957 | gpt-standard 6, gpt-aggressive 2, haiku-aggressive 2 |
| best fixed rule (always haiku-aggressive) | 10 / 10 | $0.07 | 0.992 | haiku-aggressive 10 |
| best per turn (oracle) | 10 / 10 | $0.07 | 0.993 | haiku-aggressive 7, haiku-standard 3 |

### tests

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| ODE per turn | 32 / 38 | $2.04 | 0.786 | gpt-aggressive 38 |
| best fixed rule (always gpt-aggressive) | 32 / 38 | $2.04 | 0.786 | gpt-aggressive 38 |
| best per turn (oracle) | 36 / 38 | $0.65 | 0.929 | haiku-aggressive 24, haiku-standard 10, gpt-aggressive 2, sonnet-aggressive 2 |

## Lambda sweep (per turn, leave-one-task-out; reward scored with that lambda)

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| lambda = 0.0 | 123 / 146 | $11.13 | 0.843 | gpt-standard 47, gpt-aggressive 43, haiku-aggressive 33, sonnet-aggressive 10, sonnet-standard 10, haiku-standard 3 |
| lambda = 0.1 | 125 / 146 | $7.44 | 0.843 | haiku-aggressive 53, gpt-aggressive 38, gpt-standard 34, haiku-standard 14, sonnet-aggressive 4, sonnet-standard 3 |
| lambda = 0.2 | 125 / 146 | $6.18 | 0.834 | haiku-aggressive 66, gpt-aggressive 39, gpt-standard 21, haiku-standard 14, sonnet-aggressive 5, sonnet-standard 1 |
| lambda = 0.4 | 127 / 146 | $5.50 | 0.830 | haiku-aggressive 70, gpt-aggressive 40, haiku-standard 16, gpt-standard 14, sonnet-aggressive 5, sonnet-standard 1 |
| lambda = 0.6 | 126 / 146 | $4.67 | 0.813 | haiku-aggressive 75, gpt-aggressive 37, haiku-standard 19, gpt-standard 7, sonnet-aggressive 7, sonnet-standard 1 |
| lambda = 0.8 | 125 / 146 | $4.32 | 0.794 | haiku-aggressive 79, gpt-aggressive 35, haiku-standard 19, sonnet-aggressive 7, gpt-standard 5, sonnet-standard 1 |
| lambda = 1.0 | 123 / 146 | $3.96 | 0.771 | haiku-aggressive 85, gpt-aggressive 28, haiku-standard 20, sonnet-aggressive 7, gpt-standard 5, sonnet-standard 1 |
| lambda = 2.0 | 121 / 146 | $2.47 | 0.740 | haiku-aggressive 97, haiku-standard 44, gpt-aggressive 5 |

## C_ref sensitivity (per turn, leave-one-task-out)

| Policy | Turns solved | Cost (list price) | Mean reward | Arms chosen |
|---|---|---|---|---|
| C_ref (Opus p95) = $0.381 | 127 / 146 | $5.50 | 0.830 | haiku-aggressive 70, gpt-aggressive 40, haiku-standard 16, gpt-standard 14, sonnet-aggressive 5, sonnet-standard 1 |
| Sonnet p95 x 2 = $0.337 | 126 / 146 | $5.10 | 0.822 | haiku-aggressive 71, gpt-aggressive 39, haiku-standard 18, gpt-standard 10, sonnet-aggressive 7, sonnet-standard 1 |
| C_ref / 2 = $0.191 | 125 / 146 | $4.32 | 0.794 | haiku-aggressive 79, gpt-aggressive 35, haiku-standard 19, sonnet-aggressive 7, gpt-standard 5, sonnet-standard 1 |
| C_ref x 2 = $0.763 | 125 / 146 | $6.01 | 0.835 | haiku-aggressive 67, gpt-aggressive 39, gpt-standard 20, haiku-standard 14, sonnet-aggressive 5, sonnet-standard 1 |

## What the full prior picks for a typical turn of each type (alpha = 1)

| Turn type | Choice | Estimate per arm (bonus) |
|---|---|---|
| bugfix | opus-aggressive | haiku-standard 0.65 (+0.15), haiku-aggressive 0.72 (+0.15), sonnet-standard 0.58 (+0.18), sonnet-aggressive 0.59 (+0.20), opus-standard 0.55 (+0.76), opus-aggressive 0.73 (+0.77), gpt-standard 0.63 (+0.16), gpt-aggressive 0.63 (+0.16) |
| explain | opus-aggressive | haiku-standard 0.96 (+0.14), haiku-aggressive 0.97 (+0.14), sonnet-standard 0.81 (+0.14), sonnet-aggressive 0.88 (+0.14), opus-standard 0.34 (+1.44), opus-aggressive 0.73 (+1.49), gpt-standard 0.83 (+0.14), gpt-aggressive 0.87 (+0.14) |
| feature | opus-aggressive | haiku-standard 0.68 (+0.29), haiku-aggressive 0.69 (+0.29), sonnet-standard 0.75 (+0.30), sonnet-aggressive 0.76 (+0.31), opus-standard -0.05 (+3.90), opus-aggressive 0.49 (+4.37), gpt-standard 0.77 (+0.30), gpt-aggressive 0.74 (+0.29) |
| refactor | opus-aggressive | haiku-standard 0.65 (+0.20), haiku-aggressive 0.70 (+0.20), sonnet-standard 0.60 (+0.21), sonnet-aggressive 0.58 (+0.22), opus-standard 0.60 (+0.93), opus-aggressive 0.75 (+0.96), gpt-standard 0.60 (+0.21), gpt-aggressive 0.60 (+0.21) |
| run_action | opus-aggressive | haiku-standard 0.97 (+0.32), haiku-aggressive 0.99 (+0.32), sonnet-standard 0.88 (+0.37), sonnet-aggressive 0.90 (+0.39), opus-standard -0.16 (+4.52), opus-aggressive 0.70 (+5.06), gpt-standard 1.04 (+0.35), gpt-aggressive 1.02 (+0.33) |
| tests | opus-standard | haiku-standard 0.75 (+0.16), haiku-aggressive 0.74 (+0.16), sonnet-standard 0.65 (+0.22), sonnet-aggressive 0.69 (+0.26), opus-standard 0.60 (+0.85), opus-aggressive 0.36 (+0.81), gpt-standard 0.78 (+0.18), gpt-aggressive 0.82 (+0.18) |
