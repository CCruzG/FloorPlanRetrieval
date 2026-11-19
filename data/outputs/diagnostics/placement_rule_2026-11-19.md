# Placement rule, 2026-11-19

`rule_pass` (packages/floorplan_core/placement_rule.py), margin_m 0.10, max_rounds 6, choose best. Steps are applied only when they fix a room; partial moves are suggestions. Relative realiser. Script: tools/diag_placement_rule.py.

## 001b rank 1

- before: 5/7; failing daylight ['r_3'], min_room_size ['r_3', 'r_2']
- after: 6/7; failing daylight ['r_3']
- handover: out_of_scope; rooms ['r_3']; detail {"checks": [{"sensor": "daylight", "failing_rooms": ["r_3"]}]}

Round 1: p8w0 (r_2, y1) gain (1, 0.3227); p11w0 (r_3, y5) gain (1, 0.6906); p3w0 (r_3, y5) gain (1, 0.6906)
- chosen p11w0 on y5
Round 2: p8w0 (r_2, y1) gain (1, 0.3227)
- chosen p8w0 on y1

Suggestions (0):


Steps:

```json
[{"tool": "set_t", "params": {"wall": "p11w0", "t": 0.843988}}, {"tool": "set_t", "params": {"wall": "p3w0", "t": 0.843988}}, {"tool": "set_t", "params": {"wall": "p5w0", "t": 0.375065}}, {"tool": "set_t", "params": {"wall": "p8w0", "t": 0.624935}}]
```

## 005b rank 1

- before: 5/7; failing daylight ['r_4'], min_room_size ['r_2']
- after: 5/7; failing daylight ['r_4'], min_room_size ['r_2']
- handover: no_progress; rooms ['r_2']; detail {"conflicts": []}

Round 1: p9w0 (r_2, x3) gain (0, 0.3626)

Suggestions (1):

- p9w0 (r_2, x3): deficit 0.3626 m -> 0.0 m; step [{"tool": "set_t", "params": {"wall": "p0w0", "t": 0.554974}}, {"tool": "set_t", "params": {"wall": "p8w0", "t": 0.68614}}, {"tool": "set_t", "params": {"wall": "p9w0", "t": 0.566453}}]

Steps:

```json
[]
```

## plate-002 u1

- before: 5/7; failing room_depth ['r_4/primary'], min_room_size ['r_1', 'r_2', 'r_3']
- after: 5/7; failing room_depth ['r_4/primary'], min_room_size ['r_1', 'r_2', 'r_3']
- handover: no_progress; rooms ['r_1', 'r_2', 'r_3']; detail {"conflicts": ["p8w0", "p10w0", "p3w0", "p6w0"]}

Round 1: p8w0 (r_1, x5) rejected conflict ['r_2']; p8w0 (r_2, x5) gain (0, 0.0); p9w0 (r_2, x3) gain (0, 0.1967); p10w0 (r_3, x1) rejected conflict []; p3w0 (r_3, x1) rejected conflict []; p6w0 (r_3, x1) rejected conflict []

Suggestions (1):

- p9w0 (r_2, x3): deficit 0.5408 m -> 0.3441 m; step [{"tool": "set_t", "params": {"wall": "p9w0", "t": 0.78142}}]

Steps:

```json
[]
```

## plate-002 u2

- before: 6/7; failing min_room_size ['r_3']
- after: 6/7; failing min_room_size ['r_3']
- handover: conflict; rooms ['r_1', 'r_3']; detail {"failing": ["r_3"], "broken_by": {"p3w0": {"why": "conflict", "detail": {"rooms": ["r_1"], "sensors": []}, "rooms": ["r_1"]}, "p8w0": {"why": "conflict", "detail": {"rooms": ["r_1"], "sensors": []}, "rooms": ["r_1"]}}}

Round 1: p3w0 (r_3, x1) rejected conflict ['r_1']; p8w0 (r_3, x1) rejected conflict ['r_1']

Suggestions (0):


Steps:

```json
[]
```

## plate-002 u3

- before: 6/7; failing min_room_size ['r_2', 'r_3/primary']
- after: 6/7; failing min_room_size ['r_2', 'r_3/primary']
- handover: conflict; rooms ['r_1', 'r_2', 'r_3/primary']; detail {"failing": ["r_2", "r_3/primary"], "broken_by": {"p2w0": {"why": "conflict", "detail": {"rooms": ["r_2"], "sensors": []}, "rooms": ["r_2"]}, "p0w0": {"why": "conflict", "detail": {"rooms": ["r_1"], "sensors": []}, "rooms": ["r_1"]}, "p3w0": {"why": "conflict", "detail": {"rooms": ["r_1"], "sensors": []}, "rooms": ["r_1"]}, "p5w0": {"why": "conflict", "detail": {"rooms": ["r_1"], "sensors": []}, "rooms": ["r_1"]}}}

Round 1: p2w0 (r_2, y2) rejected conflict ['r_3/primary']; p0w0 (r_3/primary, y1) rejected conflict ['r_1']; p2w0 (r_3/primary, y2) rejected conflict ['r_2']; p3w0 (r_3/primary, y1) rejected conflict ['r_1']; p5w0 (r_3/primary, y1) rejected conflict ['r_1']

Suggestions (0):


Steps:

```json
[]
```
