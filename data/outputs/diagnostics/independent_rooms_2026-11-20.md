# Rooms judged independently, 2026-11-20

Measurement of the proposed rule R1/R2/R3 (see tools/diag_independent_rooms.py docstring). topo_sensors.py unchanged; baselines unchanged. Grid realiser (REALISER=grid), PYTHONHASHSEED=0. Verdict = sensor ok flag; 'plans' = generated plan variants checked.

## Placement gate plans

6 boundaries x top 3 x (off, cpsat, cpsat_dim) x (rooms, nodes); orthogonal boundaries only, as the gate.

### All variants

| rule | plans | pass->fail | fail->pass | gates_pass changes |
|---|---|---|---|---|
| R1 | 108 | 12 | 0 | 2 |
| R2 | 108 | 5 | 0 | 0 |
| R3 | 108 | 0 | 9 | 3 |
| R1+R2+R3 | 108 | 14 | 9 | 2 |

- R1 pass->fail: test_boundary_001#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+cpsat, test_boundary_002#3/nodes+cpsat_dim, test_boundary_001b#1/nodes+cpsat, test_boundary_001b#2/nodes+off, test_boundary_005b#1/nodes+cpsat, test_boundary_005b#1/nodes+cpsat_dim, test_boundary_005b#2/nodes+cpsat, test_boundary_005b#2/nodes+cpsat_dim, test_boundary_005b#3/nodes+cpsat_dim
- R1 gates_pass change: test_boundary_001#1/nodes+cpsat, test_boundary_002#3/nodes+cpsat
- R2 pass->fail: test_boundary_002#1/nodes+off, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+off, test_boundary_002#3/nodes+cpsat_dim
- R3 fail->pass: test_boundary_002#1/nodes+off, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+off, test_boundary_002#3/nodes+cpsat_dim, test_boundary_001b#1/nodes+cpsat, test_boundary_001b#2/nodes+off, test_boundary_001b#2/nodes+cpsat, test_boundary_001b#2/nodes+cpsat_dim
- R3 gates_pass change: test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+cpsat_dim
- R1+R2+R3 pass->fail: test_boundary_001#1/nodes+cpsat, test_boundary_002#1/nodes+off, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+off, test_boundary_002#3/nodes+cpsat, test_boundary_002#3/nodes+cpsat_dim, test_boundary_001b#1/nodes+cpsat, test_boundary_001b#2/nodes+off, test_boundary_005b#1/nodes+cpsat, test_boundary_005b#1/nodes+cpsat_dim, test_boundary_005b#2/nodes+cpsat, test_boundary_005b#2/nodes+cpsat_dim, test_boundary_005b#3/nodes+cpsat_dim
- R1+R2+R3 fail->pass: test_boundary_002#1/nodes+off, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+off, test_boundary_002#3/nodes+cpsat_dim, test_boundary_001b#1/nodes+cpsat, test_boundary_001b#2/nodes+off, test_boundary_001b#2/nodes+cpsat, test_boundary_001b#2/nodes+cpsat_dim
- R1+R2+R3 gates_pass change: test_boundary_001#1/nodes+cpsat, test_boundary_002#3/nodes+cpsat

### Node-expanded variants only

| rule | plans | pass->fail | fail->pass | gates_pass changes |
|---|---|---|---|---|
| R1 | 54 | 12 | 0 | 2 |
| R2 | 54 | 5 | 0 | 0 |
| R3 | 54 | 0 | 9 | 3 |
| R1+R2+R3 | 54 | 14 | 9 | 2 |

- R1 pass->fail: test_boundary_001#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+cpsat, test_boundary_002#3/nodes+cpsat_dim, test_boundary_001b#1/nodes+cpsat, test_boundary_001b#2/nodes+off, test_boundary_005b#1/nodes+cpsat, test_boundary_005b#1/nodes+cpsat_dim, test_boundary_005b#2/nodes+cpsat, test_boundary_005b#2/nodes+cpsat_dim, test_boundary_005b#3/nodes+cpsat_dim
- R1 gates_pass change: test_boundary_001#1/nodes+cpsat, test_boundary_002#3/nodes+cpsat
- R2 pass->fail: test_boundary_002#1/nodes+off, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+off, test_boundary_002#3/nodes+cpsat_dim
- R3 fail->pass: test_boundary_002#1/nodes+off, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+off, test_boundary_002#3/nodes+cpsat_dim, test_boundary_001b#1/nodes+cpsat, test_boundary_001b#2/nodes+off, test_boundary_001b#2/nodes+cpsat, test_boundary_001b#2/nodes+cpsat_dim
- R3 gates_pass change: test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+cpsat_dim
- R1+R2+R3 pass->fail: test_boundary_001#1/nodes+cpsat, test_boundary_002#1/nodes+off, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+off, test_boundary_002#3/nodes+cpsat, test_boundary_002#3/nodes+cpsat_dim, test_boundary_001b#1/nodes+cpsat, test_boundary_001b#2/nodes+off, test_boundary_005b#1/nodes+cpsat, test_boundary_005b#1/nodes+cpsat_dim, test_boundary_005b#2/nodes+cpsat, test_boundary_005b#2/nodes+cpsat_dim, test_boundary_005b#3/nodes+cpsat_dim
- R1+R2+R3 fail->pass: test_boundary_002#1/nodes+off, test_boundary_002#1/nodes+cpsat, test_boundary_002#1/nodes+cpsat_dim, test_boundary_002#3/nodes+off, test_boundary_002#3/nodes+cpsat_dim, test_boundary_001b#1/nodes+cpsat, test_boundary_001b#2/nodes+off, test_boundary_001b#2/nodes+cpsat, test_boundary_001b#2/nodes+cpsat_dim
- R1+R2+R3 gates_pass change: test_boundary_001#1/nodes+cpsat, test_boundary_002#3/nodes+cpsat


## Dev plans (first 300 of plan_sets dev, plus 30 with cpsat)

Per plan: rooms and nodes x describe and identity, placement off, as round_trip_dev; sensors on the generated plan. Invalid specs skipped: 0. Errors: 0.

### All variants

| rule | plans | pass->fail | fail->pass | gates_pass changes |
|---|---|---|---|---|
| R1 | 1320 | 39 | 0 | 14 |
| R2 | 1320 | 11 | 0 | 0 |
| R3 | 1320 | 0 | 5 | 1 |
| R1+R2+R3 | 1320 | 49 | 5 | 14 |

- R1 pass->fail: 59241:nodes/identity/off, 31763:nodes/describe/off, 31763:nodes/identity/off, 80178:nodes/describe/off, 80178:nodes/identity/off, 77144:nodes/identity/off, 66211:nodes/describe/off, 66211:nodes/identity/off, 77923:nodes/identity/off, 48453:nodes/describe/off, 48453:nodes/identity/off, 23284:nodes/identity/off, 42648:nodes/identity/off, 50587:nodes/identity/off, 35529:nodes/identity/off, 56751:nodes/describe/off, 11997:nodes/identity/off, 19827:nodes/describe/off, 19827:nodes/identity/off, 78081:nodes/describe/off (+19 more)
- R1 gates_pass change: 31763:nodes/describe/off, 31763:nodes/identity/off, 77144:nodes/identity/off, 42648:nodes/identity/off, 35529:nodes/identity/off, 72664:nodes/identity/cpsat, 38209:nodes/identity/cpsat, 21922:nodes/describe/cpsat, 21922:nodes/identity/cpsat, 56824:nodes/describe/cpsat, 69442:nodes/describe/cpsat, 69442:nodes/identity/cpsat, 13626:nodes/identity/cpsat, 71339:nodes/describe/cpsat
- R2 pass->fail: 49446:nodes/identity/off, 24332:nodes/describe/off, 24332:nodes/identity/off, 65215:nodes/identity/off, 23284:nodes/identity/off, 77981:nodes/describe/off, 77981:nodes/identity/off, 51444:nodes/describe/off, 51444:nodes/identity/off, 58795:nodes/describe/off, 58795:nodes/identity/off
- R3 fail->pass: 49446:nodes/identity/off, 24332:nodes/describe/off, 24332:nodes/identity/off, 23284:nodes/identity/off, 77981:nodes/describe/off
- R3 gates_pass change: 24332:nodes/describe/off
- R1+R2+R3 pass->fail: 59241:nodes/identity/off, 31763:nodes/describe/off, 31763:nodes/identity/off, 49446:nodes/identity/off, 80178:nodes/describe/off, 80178:nodes/identity/off, 77144:nodes/identity/off, 24332:nodes/describe/off, 24332:nodes/identity/off, 65215:nodes/identity/off, 66211:nodes/describe/off, 66211:nodes/identity/off, 77923:nodes/identity/off, 48453:nodes/describe/off, 48453:nodes/identity/off, 23284:nodes/identity/off, 42648:nodes/identity/off, 50587:nodes/identity/off, 35529:nodes/identity/off, 56751:nodes/describe/off (+29 more)
- R1+R2+R3 fail->pass: 49446:nodes/identity/off, 24332:nodes/describe/off, 24332:nodes/identity/off, 23284:nodes/identity/off, 77981:nodes/describe/off
- R1+R2+R3 gates_pass change: 31763:nodes/describe/off, 31763:nodes/identity/off, 77144:nodes/identity/off, 42648:nodes/identity/off, 35529:nodes/identity/off, 72664:nodes/identity/cpsat, 38209:nodes/identity/cpsat, 21922:nodes/describe/cpsat, 21922:nodes/identity/cpsat, 56824:nodes/describe/cpsat, 69442:nodes/describe/cpsat, 69442:nodes/identity/cpsat, 13626:nodes/identity/cpsat, 71339:nodes/describe/cpsat

### Node-expanded variants only

| rule | plans | pass->fail | fail->pass | gates_pass changes |
|---|---|---|---|---|
| R1 | 660 | 39 | 0 | 14 |
| R2 | 660 | 11 | 0 | 0 |
| R3 | 660 | 0 | 5 | 1 |
| R1+R2+R3 | 660 | 49 | 5 | 14 |

- R1 pass->fail: 59241:nodes/identity/off, 31763:nodes/describe/off, 31763:nodes/identity/off, 80178:nodes/describe/off, 80178:nodes/identity/off, 77144:nodes/identity/off, 66211:nodes/describe/off, 66211:nodes/identity/off, 77923:nodes/identity/off, 48453:nodes/describe/off, 48453:nodes/identity/off, 23284:nodes/identity/off, 42648:nodes/identity/off, 50587:nodes/identity/off, 35529:nodes/identity/off, 56751:nodes/describe/off, 11997:nodes/identity/off, 19827:nodes/describe/off, 19827:nodes/identity/off, 78081:nodes/describe/off (+19 more)
- R1 gates_pass change: 31763:nodes/describe/off, 31763:nodes/identity/off, 77144:nodes/identity/off, 42648:nodes/identity/off, 35529:nodes/identity/off, 72664:nodes/identity/cpsat, 38209:nodes/identity/cpsat, 21922:nodes/describe/cpsat, 21922:nodes/identity/cpsat, 56824:nodes/describe/cpsat, 69442:nodes/describe/cpsat, 69442:nodes/identity/cpsat, 13626:nodes/identity/cpsat, 71339:nodes/describe/cpsat
- R2 pass->fail: 49446:nodes/identity/off, 24332:nodes/describe/off, 24332:nodes/identity/off, 65215:nodes/identity/off, 23284:nodes/identity/off, 77981:nodes/describe/off, 77981:nodes/identity/off, 51444:nodes/describe/off, 51444:nodes/identity/off, 58795:nodes/describe/off, 58795:nodes/identity/off
- R3 fail->pass: 49446:nodes/identity/off, 24332:nodes/describe/off, 24332:nodes/identity/off, 23284:nodes/identity/off, 77981:nodes/describe/off
- R3 gates_pass change: 24332:nodes/describe/off
- R1+R2+R3 pass->fail: 59241:nodes/identity/off, 31763:nodes/describe/off, 31763:nodes/identity/off, 49446:nodes/identity/off, 80178:nodes/describe/off, 80178:nodes/identity/off, 77144:nodes/identity/off, 24332:nodes/describe/off, 24332:nodes/identity/off, 65215:nodes/identity/off, 66211:nodes/describe/off, 66211:nodes/identity/off, 77923:nodes/identity/off, 48453:nodes/describe/off, 48453:nodes/identity/off, 23284:nodes/identity/off, 42648:nodes/identity/off, 50587:nodes/identity/off, 35529:nodes/identity/off, 56751:nodes/describe/off (+29 more)
- R1+R2+R3 fail->pass: 49446:nodes/identity/off, 24332:nodes/describe/off, 24332:nodes/identity/off, 23284:nodes/identity/off, 77981:nodes/describe/off
- R1+R2+R3 gates_pass change: 31763:nodes/describe/off, 31763:nodes/identity/off, 77144:nodes/identity/off, 42648:nodes/identity/off, 35529:nodes/identity/off, 72664:nodes/identity/cpsat, 38209:nodes/identity/cpsat, 21922:nodes/describe/cpsat, 21922:nodes/identity/cpsat, 56824:nodes/describe/cpsat, 69442:nodes/describe/cpsat, 69442:nodes/identity/cpsat, 13626:nodes/identity/cpsat, 71339:nodes/describe/cpsat


## Agent cases (state after rule_pass)

#### 001b (4 rule steps)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | pass | pass | - | - |
| daylight | FAIL | FAIL | r_3 | r_3 |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

#### 005b (0 rule steps)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | FAIL | FAIL | r_2 | r_2 |
| daylight | FAIL | FAIL | r_4 | r_4 |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

#### tp002-u1 (0 rule steps)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | FAIL | FAIL | r_1, r_2, r_3 | r_1, r_2, r_3 |
| daylight | pass | FAIL | - | r_4/primary |
| room_depth | FAIL | pass | r_4/primary | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

#### tp002-u2 (0 rule steps)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | FAIL | FAIL | r_3 | r_3 |
| daylight | pass | pass | - | - |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

#### tp002-u3 (0 rule steps)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | FAIL | FAIL | r_2, r_3/primary | r_2, r_3/primary |
| daylight | pass | FAIL | - | r_3/primary |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

## 001b with extra steps

Rule steps, then swap_rooms r_3/r_2; set_connection r_3 - r_0/circ1 open; set_line y1 8.36. stopped_at: None (None = all applied). Last three log rows: [{"step": 4, "tool": "swap_rooms", "params": {"a": "r_3", "b": "r_2"}, "rejected": null}, {"step": 5, "tool": "set_connection", "params": {"u": "r_3", "v": "r_0/circ1", "type": "open"}, "rejected": null}, {"step": 6, "tool": "set_line", "params": {"line": "y1", "coord_m": 8.36}, "rejected": null}]

#### 001b after extra steps

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | pass | FAIL | - | r_0/primary |
| daylight | pass | FAIL | - | r_3 |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current True, proposed (all three) False.

Run time: 324 s.

## Revised rule: a /circ arm is part of its own room

Room = id-prefix group. Separate hallway room = group whose primary or sole node is a hallway or corridor. Directly joined = any node of one room shares an open edge with any node of the other. R1' is the current check unchanged (see docstring of alt2_min). R2' and R3' judge rooms as groups, one hop, separate hallway rooms never followed. R3' judges a room with its own intake alone on the union of all its nodes. Plans and sets as in the first section.

## Placement gate plans

6 boundaries x top 3 x (off, cpsat, cpsat_dim) x (rooms, nodes); orthogonal boundaries only, as the gate.

### All variants

| rule | plans | pass->fail | fail->pass | gates_pass changes |
|---|---|---|---|---|
| R1 | 108 | 0 | 0 | 0 |
| R2 | 108 | 0 | 0 | 0 |
| R3 | 108 | 7 | 1 | 1 |
| R1+R2+R3 | 108 | 7 | 1 | 1 |

- R3 pass->fail: test_boundary_002#3/nodes+cpsat, test_boundary_003#2/nodes+cpsat, test_boundary_003#2/nodes+cpsat_dim, test_boundary_005b#1/nodes+cpsat, test_boundary_005b#1/nodes+cpsat_dim, test_boundary_005b#3/nodes+off, test_boundary_005b#3/nodes+cpsat
- R3 fail->pass: test_boundary_004#2/nodes+off
- R3 gates_pass change: test_boundary_002#3/nodes+cpsat
- R1+R2+R3 pass->fail: test_boundary_002#3/nodes+cpsat, test_boundary_003#2/nodes+cpsat, test_boundary_003#2/nodes+cpsat_dim, test_boundary_005b#1/nodes+cpsat, test_boundary_005b#1/nodes+cpsat_dim, test_boundary_005b#3/nodes+off, test_boundary_005b#3/nodes+cpsat
- R1+R2+R3 fail->pass: test_boundary_004#2/nodes+off
- R1+R2+R3 gates_pass change: test_boundary_002#3/nodes+cpsat

Separate hallway rooms (not /circ arms): 0 in 0 of 108 plan variants.

### Node-expanded variants only

| rule | plans | pass->fail | fail->pass | gates_pass changes |
|---|---|---|---|---|
| R1 | 54 | 0 | 0 | 0 |
| R2 | 54 | 0 | 0 | 0 |
| R3 | 54 | 7 | 1 | 1 |
| R1+R2+R3 | 54 | 7 | 1 | 1 |

- R3 pass->fail: test_boundary_002#3/nodes+cpsat, test_boundary_003#2/nodes+cpsat, test_boundary_003#2/nodes+cpsat_dim, test_boundary_005b#1/nodes+cpsat, test_boundary_005b#1/nodes+cpsat_dim, test_boundary_005b#3/nodes+off, test_boundary_005b#3/nodes+cpsat
- R3 fail->pass: test_boundary_004#2/nodes+off
- R3 gates_pass change: test_boundary_002#3/nodes+cpsat
- R1+R2+R3 pass->fail: test_boundary_002#3/nodes+cpsat, test_boundary_003#2/nodes+cpsat, test_boundary_003#2/nodes+cpsat_dim, test_boundary_005b#1/nodes+cpsat, test_boundary_005b#1/nodes+cpsat_dim, test_boundary_005b#3/nodes+off, test_boundary_005b#3/nodes+cpsat
- R1+R2+R3 fail->pass: test_boundary_004#2/nodes+off
- R1+R2+R3 gates_pass change: test_boundary_002#3/nodes+cpsat


## Dev plans (first 300 of plan_sets dev, plus 30 with cpsat)

Per plan: rooms and nodes x describe and identity, placement off, as round_trip_dev; sensors on the generated plan. Invalid specs skipped: 0. Errors: 0.

### All variants

| rule | plans | pass->fail | fail->pass | gates_pass changes |
|---|---|---|---|---|
| R1 | 1320 | 0 | 0 | 0 |
| R2 | 1320 | 0 | 0 | 0 |
| R3 | 1320 | 17 | 5 | 3 |
| R1+R2+R3 | 1320 | 17 | 5 | 3 |

- R3 pass->fail: 49501:nodes/describe/off, 49501:nodes/identity/off, 63644:nodes/describe/off, 63644:nodes/identity/off, 60164:nodes/describe/off, 60164:nodes/identity/off, 31220:nodes/describe/off, 31220:nodes/identity/off, 57864:nodes/describe/off, 57864:nodes/identity/off, 10219:nodes/describe/off, 10219:nodes/identity/off, 67481:nodes/describe/off, 67481:nodes/identity/off, 11997:nodes/identity/off, 45882:nodes/describe/off, 9423:nodes/describe/off
- R3 fail->pass: 23284:nodes/describe/off, 61948:nodes/identity/off, 40859:nodes/describe/off, 40859:nodes/identity/off, 72606:nodes/identity/off
- R3 gates_pass change: 57864:nodes/describe/off, 57864:nodes/identity/off, 72606:nodes/identity/off
- R1+R2+R3 pass->fail: 49501:nodes/describe/off, 49501:nodes/identity/off, 63644:nodes/describe/off, 63644:nodes/identity/off, 60164:nodes/describe/off, 60164:nodes/identity/off, 31220:nodes/describe/off, 31220:nodes/identity/off, 57864:nodes/describe/off, 57864:nodes/identity/off, 10219:nodes/describe/off, 10219:nodes/identity/off, 67481:nodes/describe/off, 67481:nodes/identity/off, 11997:nodes/identity/off, 45882:nodes/describe/off, 9423:nodes/describe/off
- R1+R2+R3 fail->pass: 23284:nodes/describe/off, 61948:nodes/identity/off, 40859:nodes/describe/off, 40859:nodes/identity/off, 72606:nodes/identity/off
- R1+R2+R3 gates_pass change: 57864:nodes/describe/off, 57864:nodes/identity/off, 72606:nodes/identity/off

Separate hallway rooms (not /circ arms): 0 in 0 of 1320 plan variants.

### Node-expanded variants only

| rule | plans | pass->fail | fail->pass | gates_pass changes |
|---|---|---|---|---|
| R1 | 660 | 0 | 0 | 0 |
| R2 | 660 | 0 | 0 | 0 |
| R3 | 660 | 17 | 5 | 3 |
| R1+R2+R3 | 660 | 17 | 5 | 3 |

- R3 pass->fail: 49501:nodes/describe/off, 49501:nodes/identity/off, 63644:nodes/describe/off, 63644:nodes/identity/off, 60164:nodes/describe/off, 60164:nodes/identity/off, 31220:nodes/describe/off, 31220:nodes/identity/off, 57864:nodes/describe/off, 57864:nodes/identity/off, 10219:nodes/describe/off, 10219:nodes/identity/off, 67481:nodes/describe/off, 67481:nodes/identity/off, 11997:nodes/identity/off, 45882:nodes/describe/off, 9423:nodes/describe/off
- R3 fail->pass: 23284:nodes/describe/off, 61948:nodes/identity/off, 40859:nodes/describe/off, 40859:nodes/identity/off, 72606:nodes/identity/off
- R3 gates_pass change: 57864:nodes/describe/off, 57864:nodes/identity/off, 72606:nodes/identity/off
- R1+R2+R3 pass->fail: 49501:nodes/describe/off, 49501:nodes/identity/off, 63644:nodes/describe/off, 63644:nodes/identity/off, 60164:nodes/describe/off, 60164:nodes/identity/off, 31220:nodes/describe/off, 31220:nodes/identity/off, 57864:nodes/describe/off, 57864:nodes/identity/off, 10219:nodes/describe/off, 10219:nodes/identity/off, 67481:nodes/describe/off, 67481:nodes/identity/off, 11997:nodes/identity/off, 45882:nodes/describe/off, 9423:nodes/describe/off
- R1+R2+R3 fail->pass: 23284:nodes/describe/off, 61948:nodes/identity/off, 40859:nodes/describe/off, 40859:nodes/identity/off, 72606:nodes/identity/off
- R1+R2+R3 gates_pass change: 57864:nodes/describe/off, 57864:nodes/identity/off, 72606:nodes/identity/off


## Agent cases (state after rule_pass)

#### 001b (4 rule steps; separate hallway rooms 0)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | pass | pass | - | - |
| daylight | FAIL | FAIL | r_3 | r_3 |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

#### 005b (0 rule steps; separate hallway rooms 0)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | FAIL | FAIL | r_2 | r_2 |
| daylight | FAIL | FAIL | r_4 | r_4 |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

#### tp002-u1 (0 rule steps; separate hallway rooms 0)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | FAIL | FAIL | r_1, r_2, r_3 | r_1, r_2, r_3 |
| daylight | pass | pass | - | - |
| room_depth | FAIL | FAIL | r_4/primary | r_4/primary |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

#### tp002-u2 (0 rule steps; separate hallway rooms 0)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | FAIL | FAIL | r_3 | r_3 |
| daylight | pass | pass | - | - |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

#### tp002-u3 (0 rule steps; separate hallway rooms 0)

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | FAIL | FAIL | r_2, r_3/primary | r_2, r_3/primary |
| daylight | pass | pass | - | - |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current False, proposed (all three) False.

## 001b with extra steps

Rule steps, then swap_rooms r_3/r_2; set_connection r_3 - r_0/circ1 open; set_line y1 8.36. stopped_at: None (None = all applied). Last three log rows: [{"step": 4, "tool": "swap_rooms", "params": {"a": "r_3", "b": "r_2"}, "rejected": null}, {"step": 5, "tool": "set_connection", "params": {"u": "r_3", "v": "r_0/circ1", "type": "open"}, "rejected": null}, {"step": 6, "tool": "set_line", "params": {"line": "y1", "coord_m": 8.36}, "rejected": null}]

#### 001b after extra steps

| sensor | current | proposed | rooms failing now | rooms failing proposed |
|---|---|---|---|---|
| min_room_size | pass | pass | - | - |
| daylight | pass | pass | - | - |
| room_depth | pass | pass | - | - |

Other sensors (unchanged): reachability pass, access_typed pass, entrance_valid pass, node_in_room pass. gates_pass current True, proposed (all three) True.

Run time: 308 s.
