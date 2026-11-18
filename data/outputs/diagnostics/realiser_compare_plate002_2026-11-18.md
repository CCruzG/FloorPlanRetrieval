# Realiser comparison, test-plate-002, 2026-11-18

Compose via `/compose_plate`, plate_id test-plate-002, mix 1,1,1,1 (1B1b, 2B1b, 2B2b, 3B2b), default options, rank 1 per unit. Only `options.realiser` differs. `split` = split regions (relative: `split_regions`; grid: `clip_splits`). Script: `_scratch`-style one-off, same call as the compose_plate e2e.

## relative

| unit | status | rooms | sensors | gates_pass | dropped rooms | split regions | dropped connections | doors | failing sensors |
|---|---|---|---|---|---|---|---|---|---|
| u1 | generated | 7 | 5/7 | False | 0 | 0 | 0 | 5 | room_depth, min_room_size |
| u2 | generated | 7 | 6/7 | False | 0 | 0 | 0 | 5 | min_room_size |
| u3 | generated | 5 | 6/7 | False | 0 | 0 | 0 | 4 | min_room_size |

Totals relative: 3 units; sensors 17/21; gates_pass 0/3; dropped rooms 0; split regions 0; dropped connections 0; doors 14.

## grid

| unit | status | rooms | sensors | gates_pass | dropped rooms | split regions | dropped connections | doors | failing sensors |
|---|---|---|---|---|---|---|---|---|---|
| u1 | generated | 7 | 5/7 | False | 0 | 0 | 0 | 5 | room_depth, min_room_size |
| u2 | generated | 7 | 7/7 | True | 0 | 0 | 0 | 5 | - |
| u3 | generated | 5 | 6/7 | False | 0 | 0 | 0 | 4 | min_room_size |

Totals grid: 3 units; sensors 18/21; gates_pass 1/3; dropped rooms 0; split regions 0; dropped connections 0; doors 14.

