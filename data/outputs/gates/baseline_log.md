# Baseline log

Baselines change only through `tools/gate_all.py --update-baseline --reason ...`.

- 2026-11-04 | baseline `main` | bd6a072-dirty | stages placement, round_trip_dev | reason: first baseline at bd6a072 plus gate tooling
- 2026-11-05 | baseline `main` | de0d24a-dirty | stages placement | reason: dining term off by default (2026-11-05): retrieval no longer favours the 1.6% of plans with a dining room, so placement runs on different plans. Reviewed and accepted by Camilo.
- 2026-11-09 | baseline `main` | 2b833f0-dirty | stages placement, round_trip_dev | reason: 2026-11-09: (1) reachability fails a shared room (TRANSIT) reachable only through a private room; (2) kitchen minimum area 8 -> 6 m2 (Camilo). Doors derived in the Generator move no metric. CP-SAT modes (not adopted) move both ways; node-driven placement improves.
- 2026-11-16 | baseline `main` | 163f239-dirty | stages placement, round_trip_dev | reason: room_depth: radius from light intake per room; daylight: balcony intake (2026-11-16, commit 163f239)
- 2026-11-24 | baseline `main` | 77dcaff | stages placement, round_trip_dev | reason: F3 (77dcaff, 2026-11-24): touching circulation spaces get an open connection in reconcile_edges. Judged after code, not via a change file (gate_rules requires written_before_code true). Default-rule run vs 163f239: only round_trip_dev nodes/*/off moved, all better (gen_passed_mean +0.02 x2; plans_regressed 143->136, 151->145; 9 plans, 13 runs, +1 sensor each, none worse). Accepted by Camilo.
- 2026-11-24 | baseline `main` | acdd24b | stages placement, round_trip_dev | reason: depth rule (2026-11-24): room_depth (D25) passes at 60% of the judged area lit (DEPTH_MIN_COVERAGE). Judged with change file room_depth_coverage_60.json vs 77dcaff: PASS, every moved metric better (placement +5 to +8 sensors per mode). Accepted by Camilo.
