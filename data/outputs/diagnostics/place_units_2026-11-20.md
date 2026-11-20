# Placement for all units, 2026-11-20

test-plate-002, mix 1/1/1/1, relative realiser. Rule and search, no model call. Limits {'max_candidates': 40, 'time_budget_s': 60.0, 'max_depth': 2}. Machine: 16 cores. Script: tools/diag_place_units.py.

Serial and parallel records identical: True.

## serial (workers 1), wall 32.719 s

| unit | status | sensors before | after | steps | seconds | note |
|---|---|---|---|---|---|---|
| u1 | needs_model | 5/7 | 5/7 | 0 | 19.687 | rule and search left a failing check; no model call |
| u2 | placed | 6/7 | 7/7 | 3 | 1.622 | search: 5 states, 3 search step(s) |
| u3 | needs_model | 6/7 | 6/7 | 0 | 11.41 | rule and search left a failing check; no model call |

## parallel (workers 3), wall 17.219 s

| unit | status | sensors before | after | steps | seconds | note |
|---|---|---|---|---|---|---|
| u1 | needs_model | 5/7 | 5/7 | 0 | 17.195 | rule and search left a failing check; no model call |
| u2 | placed | 6/7 | 7/7 | 3 | 1.706 | search: 5 states, 3 search step(s) |
| u3 | needs_model | 6/7 | 6/7 | 0 | 11.731 | rule and search left a failing check; no model call |

Speed-up 1.90x (serial 32.719 s, parallel 17.219 s).
