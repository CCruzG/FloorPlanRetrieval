# Placement search, five cases (2026-11-20)

## First run

`placement_search.search(base_inputs, rule_steps)` with defaults: max_depth 2, max_candidates 400, time_budget_s 5.0. Start state = the rule pass result. A candidate passes when gates_pass is true and no room is under the 0.10 m margin. Steps listed are those after the rule's steps (the search's own moves plus the rule's repair). Run 2026-11-20 on one machine; seconds vary with load. A run cut by time (last column "no") is not exhaustive and can differ between runs.

| case | passes | rule state | best candidate | best steps (after rule steps) | n steps | states evaluated | seconds | exhausted |
|---|---|---|---|---|---|---|---|---|
| 001b | no | 6/7, gates fail, under margin 0 | 6/7, gates fail, under margin 0, circ 12.6329 m2 | none (best does not beat the rule state) | 0 | 18 | 4.971 | yes |
| 005b | yes | 5/7, gates fail, under margin 1 | 7/7, gates pass, under margin 0, circ 11.9638 m2 | swap_rooms {"a": "r_1", "b": "r_2"}; set_t {"wall": "p0w0", "t": 0.554974}; set_t {"wall": "p8w0", "t": 0.68614}; set_t {"wall": "p9w0", "t": 0.566453}; swap_rooms {"a": "r_0", "b": "r_4"} | 5 | 21 | 5.026 | no (time) |
| tp002-u1 | no | 5/7, gates fail, under margin 3 | 5/7, gates fail, under margin 2, circ 2.9352 m2 | swap_rooms {"a": "r_1", "b": "r_3"}; set_line {"line": "x3", "coord_m": 9.3816} | 2 | 24 | 5.098 | no (time) |
| tp002-u2 | yes | 6/7, gates fail, under margin 1 | 7/7, gates pass, under margin 0, circ 10.5665 m2 | set_line {"line": "x1", "coord_m": 17.592}; set_t {"wall": "p0w0", "t": 0.430665}; set_t {"wall": "p6w0", "t": 0.430665} | 3 | 5 | 0.529 | yes |
| tp002-u3 | no | 6/7, gates fail, under margin 2 | 6/7, gates fail, under margin 1, circ 7.0246 m2 | swap_rooms {"a": "r_0", "b": "r_2"}; set_line {"line": "y2", "coord_m": 18.242} | 2 | 29 | 5.134 | no (time) |

## Second run, after two fixes (arm partners, margin repair)

Repair now lifts rooms under the margin with set_line (also rooms the rule left failing); the daylight open edge may go to any node of a kitchen, living or dining room.



`placement_search.search(base_inputs, rule_steps)` with defaults: max_depth 2, max_candidates 400, time_budget_s 5.0. Start state = the rule pass result. A candidate passes when gates_pass is true and no room is under the 0.10 m margin. Steps listed are those after the rule's steps (the search's own moves plus the rule's repair). Run 2026-11-20 on one machine; seconds vary with load. A run cut by time (last column "no") is not exhaustive and can differ between runs.

| case | passes | rule state | best candidate | best steps (after rule steps) | n steps | states evaluated | seconds | exhausted |
|---|---|---|---|---|---|---|---|---|
| 001b | yes | 6/7, gates fail, under margin 0 | 7/7, gates pass, under margin 0, circ 12.6329 m2 | swap_rooms {"a": "r_2", "b": "r_3"}; set_line {"line": "y1", "coord_m": 8.3744}; set_t {"wall": "p4w0", "t": 0.348358}; set_t {"wall": "p6w0", "t": 0.651642}; set_t {"wall": "p7w0", "t": 0.408983}; set_connection {"u": "r_0/circ1", "v": "r_3", "type": "open"} | 6 | 13 | 5.038 | no (time) |
| 005b | yes | 5/7, gates fail, under margin 1 | 7/7, gates pass, under margin 0, circ 11.9638 m2 | swap_rooms {"a": "r_1", "b": "r_2"}; set_t {"wall": "p0w0", "t": 0.554974}; set_t {"wall": "p8w0", "t": 0.68614}; set_t {"wall": "p9w0", "t": 0.566453}; swap_rooms {"a": "r_0", "b": "r_4"} | 5 | 11 | 5.039 | no (time) |
| tp002-u1 | no | 5/7, gates fail, under margin 3 | 5/7, gates fail, under margin 2, circ 3.1361 m2 | swap_rooms {"a": "r_2", "b": "r_3"}; set_line {"line": "x3", "coord_m": 9.9816} | 2 | 14 | 5.159 | no (time) |
| tp002-u2 | yes | 6/7, gates fail, under margin 1 | 7/7, gates pass, under margin 0, circ 10.5665 m2 | set_line {"line": "x1", "coord_m": 17.592}; set_t {"wall": "p0w0", "t": 0.430665}; set_t {"wall": "p6w0", "t": 0.430665} | 3 | 5 | 1.584 | yes |
| tp002-u3 | no | 6/7, gates fail, under margin 2 | 6/7, gates fail, under margin 1, circ 7.0246 m2 | swap_rooms {"a": "r_0", "b": "r_2"}; set_line {"line": "y2", "coord_m": 18.242} | 2 | 21 | 5.02 | no (time) |
