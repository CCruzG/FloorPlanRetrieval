# A1: measurement before the sensor change, 2026-11-19

No package code changed. Scripts: `_scratch/project-44-a1/` in the workspace (`cap_*.py` capture, `rules_proto.py` prototype, `analyse.py`, `r5b.py`, `plate.py`, `perrun.py`, `living.py`, `synth.py`). All runs `PYTHONHASHSEED=0`; gate stages with `REALISER=grid`, workers 1, det-time 1.0. The prototype reproduces the current `min_room_size` failing rooms on all 1,314 captured plans (0 mismatches) and the six baseline `d24_failing` values (12, 10, 11, 11, 6, 7).

## 1. Bedroom count path

Key: `requirements["bedrooms"]` (int).

- `/compose_plate`: `compose.requirements_for` (`packages/floor_plate_design/compose.py:68-76`) gives `{bedrooms: first digit of type, bathrooms: 1, balcony}`. Non-digit type gives 1, so a studio (0) cannot be expressed. Slot at `compose.py:79`; `compose_unit` passes `slot.requirements` at `compose.py:201`; closure `apps/api/server.py:2031-2033` into `_generate_plan(requirements=...)` (`server.py:1176`), then `_run_sensors(..., requirements=requirements)` (`server.py:1308-1310`).
- `/generate`: `body["requirements"]` (`server.py:1328`, `1408`) into the same `_generate_plan`.
- Gate tools: `graph_tools.build_spec` reads `base_inputs["requirements"]` (`graph_tools.py:549`, kept at `:591`); `realise_and_score` (`:595-604`) passes it to `run_sensors`. Moves: `ctx_inputs["requirements"]` (`moves.py:156,246,370`; `server.py:1812`).
- `topo_sensors.run_sensors` (`topo_sensors.py:868,875`) into `_build_ctx(requirements)` (`:162`), stored at `ctx["requirements"]` (`:213`). No sensor reads it today.
- Gate stage `placement`: passes it. Library entry requirements (`tools/diag_placement_topology.py:118,263`) go to `/retrieve` (`:273`) and `/generate` (`:285`). All six boundaries have `bedrooms: 2`.
- Gate stage `round_trip_dev`: does not pass it. `tools/diag_round_trip.py:55` hard-codes `requirements=None`.
- Fallback where the key is absent: count rooms labelled `bedroom` or `master_bedroom` (`topo_signature.BEDROOMS`; study not counted), by room, not by node group. Studio = 0. Used in `round_trip_dev`.
- Check: placement requirement versus label count differs in 1 of 108 plans; test-plate-002 units match.

## 2. test-plate-002 (`/compose_plate`, mix 1,1,1,1, defaults, relative realiser, rank 1)

The mix gives 3 units. Requirements per unit: u1 2B1b (bedrooms 2), u2 2B2b (2), u3 1B1b (1). Kitchens are closed in all three (no open edge to a kitchen). Open edges exist only living to circulation/nook.

| unit | failing check | rooms | margin | detail |
|---|---|---|---|---|
| u1 | room_depth | r_4/primary (living) | -2008.23 | 4.62 m2 beyond 6750 mm of nearest intake (farthest point 8758 mm) |
| u1 | min_room_size | r_1 (master_bedroom), r_2 (bedroom), r_3 (kitchen) | -1728.58 | r_1 edge 2590/3000, 7.82/12.00 m2; r_2 edge 2459/3000, 7.43/9.00; r_3 edge 1344/2400, 1.85/6.00 |
| u2 | min_room_size | r_3 (kitchen) | -496.25 | edge 1904/2400, area 9.33/6.00 |
| u3 | min_room_size | r_2 (master_bedroom), r_3/primary (living) | -1042.55 | r_2 edge 1957/3000, 17.07/12.00; r_3/primary edge 2373/3000, usable 15.95/15.00 |

Result under R1-R4: no unit changes verdict, failing rooms identical.
- u1: living group passes R1 (3.6 m square fits, usable 35.18 m2); kitchen closed, R4 unchanged, fails.
- u2: kitchen closed, R4, fails.
- u3 (1-bed): living area 15.95 m2 clears 10 m2; edge 2373 against 3300 (was 3000) fails with a larger shortfall. No living-kitchen open edge, so R2 does not apply.

## 3. Effect counts (generated plans, current versus rule)

Cumulative: current, R1, R1+R2, R1+R2+R3. R3 alone on current norms also run.

| set | plans | current pass | R1 pass | fail to pass | pass to fail | R2 flips | R3 flips |
|---|---|---|---|---|---|---|---|
| placement, 6 runs x 18 plans | 108 | 55 | 12 | 0 | 43 | 0 | 0 |
| placement, run `off` only | 18 | 8 | 3 | 0 | 5 | 0 | 0 |
| round_trip_dev (300 ids x rooms/nodes x describe/identity, `off`, no cpsat) | 1200 | 234 | 105 | 1 | 130 | 0 | 0 |
| of which node-expanded / room-only | 586 / 614 | 112 / 122 | 49 / 56 | 0 / 1 | 63 / 67 | 0 | 0 |

- Living rooms by class. placement: 108 in class 2-bed. round_trip_dev (label count): 0-1 bed 34, 2 bed 646, 3+ bed 520.
- Living fails R1 (edge 3.3/3.6 m) versus current 3.0 m: placement 72/108 (current 7); 0-1 bed 11/34 (1); 2 bed 438/646 (147); 3+ bed 369/520 (141). R1 area failures are few (3 in placement; 21 + 16 in round trip).
- Open living-kitchen components (open edge, any wall length): 0 in all 1,314 plans. Open kitchens (any open edge): 0. R2 and R3 move nothing. Only the prototype on 5 synthetic plans (`synth.py`) shows the code paths work: component 21.6 m2 passes, 16.56 m2 fails against 17; open kitchen 1.4 m wide with a full long-side wall passes at 1.2 m.
- Per placement run, `d24_failing` current to R1: off 12 to 18, cpsat 10 to 22, cpsat_dim 11 to 22, nodes+off 11 to 22, nodes+cpsat 6 to 18, nodes+cpsat_dim 7 to 20. Plans passing min_room_size: 8 to 3, 8 to 1, 9 to 2, 7 to 2, 12 to 3, 11 to 1.

## 4. 001b and 005b, rank 1, relative realiser

| plan | current failing min_room_size | under R1 | R2 | R3 |
|---|---|---|---|---|
| 001b#1 | r_3 (bedroom), r_2 (kitchen, closed, edge 2077/2400) | adds r_0/primary (living, 2-bed, 3.6 m square does not fit; usable 29.08 m2) | no change | no change |
| 005b#1 | r_2 (master_bedroom) | no change (living 3.6 m fits) | no change | no change |

Open living-kitchen edges: 0. Open kitchens: 0.

## 5. Open edges by pair type and shared-wall length (m)

Open = `separation open` or `connection 2`. Length from polygons (shared boundary of the two rooms).

Generated, 300 dev ids, 1,200 plans (514 plans have an open edge), 889 open edges:

| pair | n | < 0.9 | 0.9-1.2 | 1.2-1.8 | >= 1.8 |
|---|---|---|---|---|---|
| kitchen-living | 0 | | | | |
| kitchen-dining | 0 | | | | |
| living-dining | 0 | | | | |
| any-circulation (hallway arm, ids r_x/circN) | 813 | 27 | 75 | 166 | 545 |
| other | 76 | 4 | 0 | 13 | 59 |

"Other" open pairs: living-living 46 (primary and nook), living-storage 14, bedroom-storage 6, master_bedroom-master_bedroom 6, bedroom-bedroom 2, master_bedroom-storage 2. R5 does not name these.

RPlan, 2,000 plans: curated corpus = 77,307 plans with `keep: true` in `data/curation/curation_c1.jsonl`; `random.Random(0).sample(sorted ids, 2000)`. Open edges: 0. The raw edges carry `connection` 0 (wall) or 1 (door) only; connection 2 does not occur (checked on 3,000 plans). Reference, edges that could be opened (door or wall) in the 2,000:

| pair | door n | < 0.9 | 0.9-1.2 | 1.2-1.8 | >= 1.8 | wall n |
|---|---|---|---|---|---|---|
| kitchen-living | 1871 | 4 | 36 | 170 | 1661 | 17 |
| kitchen-dining | 17 | 0 | 1 | 2 | 14 | 16 |
| living-dining | 40 | 0 | 1 | 3 | 36 | 0 |
| any-circulation | 8 | 0 | 1 | 2 | 5 | 9 |

In the generated set, kitchen-living is 832 door and 103 wall edges, never open.

## 6. Tracked gate metrics (`data/outputs/gates/baselines/main.json`)

Move under R1 only (R2 and R3 move nothing on this data):
- `placement/{off,cpsat,cpsat_dim,nodes+off,nodes+cpsat,nodes+cpsat_dim}/d24_failing` (+6, +12, +11, +11, +12, +13).
- `placement/{same six}/sensors_passed` (-5, -7, -7, -5, -9, -10).
- Per-plan `sensors_ok`/`passed` entries (43 flips).
- `round_trip_dev/{rooms,nodes}/{describe,identity}/{off,cpsat}/gen_passed_mean` and `plans_regressed` (generated and source plans are both judged; cpsat not measured here; off: 130 fewer passing plans in 1,200 means `gen_passed_mean` falls by about 0.11 on average).

Do not move: `entrance_fail`, `reachability_fail`, `lost_source_door_open_edges`, `infeasible`, `order_violated`, `feasible`, `iou_median`, `plans_losing_door`, `lost_door_open`, `entrance_missed`, `all/errors`, unless the living minimum also reaches the generator (see below).

## Contradictions and open points

1. R1 is stricter, not looser. Min edge 3.0 m rises to 3.3 (0-1 bed) and 3.6 (2+ bed), which outweighs the lower area. Pass counts fall 55 to 12 and 234 to 105; one plan improves.
2. "Living alone gets no area check" is implemented as edge check only. Adding the R1 area check back gives the same counts here (no components exist), so the data does not decide it.
3. `MINIMUM_SIZES["living"]` also feeds `boundary_capacity` (`topo_sensors.py:693`), the Spec demands (`spec.py:153`), and the solver minimums (`rectangular_arrange.py:357,433`; `generate.py:68`). A table change moves those metrics (`order_violated`, `lost_source_door_open_edges`, `infeasible`) too. A sensor-only override avoids that. Not measured.
4. No path carries a studio count from compose (`requirements_for` returns 1), and round_trip_dev has no requirements.
5. No kitchen is open to a living room in the gate sets, test-plate-002, 001b/005b or the source corpus; R2 and R3 are untested on real plans. Open edges today come from node expansion (living to circulation arms, living to nook).
6. R2 reading: the sensor already merges a living node group (primary plus arms); I treat that group as the living room. The strict reading (labelled living only) gives the same count (0).
