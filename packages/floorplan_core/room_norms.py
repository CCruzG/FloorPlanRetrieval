"""
Room-size norms: minimum sizes, canvas scale and RPlan room-type map.

Copied verbatim from fitting-prototype/schema.py
(/Users/camilo/Documents/Work_FBI/Artefacts/project-44/code/fitting-prototype/schema.py)
on 2026-11-19. This repo's copy is authoritative for sensors and generator
from this date.
"""

SCALE = 18_000  # mm per normalised unit (canvas width = 18m)

ROOM_TYPE_MAP: dict[int, str] = {
    0: "living",
    1: "master_bedroom",
    2: "bedroom",
    3: "kitchen",
    4: "bathroom",
    5: "dining",
    6: "study",      # fixed 2026-11-03: was "storage" (RPlan v2.1.0 type 6 = StudyRoom)
    7: "storage",    # fixed 2026-11-03: was "hallway" (type 7 = Storage; RPlan has no hallway type)
    8: "balcony",
    9: "entrance",   # fixed 2026-11-03: was "balcony" (type 9 = Entrance)
}

MINIMUM_SIZES: dict[str, dict] = {
    "living":         {"area": 15_000_000, "min_edge": 3_000},
    "master_bedroom": {"area": 12_000_000, "min_edge": 3_000},
    "bedroom":        {"area":  9_000_000, "min_edge": 3_000},  # BADS Vic Table D7: 3.0 × 3.0 m, 9 sqm
    "kitchen":        {"area":  6_000_000, "min_edge": 2_400},  # 6 sqm, Camilo 2026-11-09 (was 8; no BADS source)
    "dining":         {"area":  8_000_000, "min_edge": 2_400},
    "bathroom":       {"area":  3_500_000, "min_edge": 1_500},
    "hallway":        {"area":  2_000_000, "min_edge":   900},
    "storage":        {"area":  1_500_000, "min_edge":   900},
    "balcony":        {"area":  4_000_000, "min_edge": 1_200},
}


# ── kitchen rules (Camilo 2026-11-24; corpus: tools/corpus_kitchen_checks.py) ──
# Kitchen area / living-room area (whole room, hall arms included). Over 0.5 in 0.49% of
# 74,276 curated RPlan plans (3.5% of the 1-bedroom plans).
KITCHEN_LIVING_MAX_RATIO = 0.5

# ── open-kitchen rules (decided 2026-11-19; D24, check_min_room_size) ─────────
# Open edge = the daylight test (connection 2 or separation open). MINIMUM_SIZES
# is unchanged: the living minimum stays 15 m2 / 3.0 m.
OPEN_KITCHEN_AREA_MM2 = 3_500_000        # kitchen alone, open to living or dining
OPEN_KITCHEN_WIDTH_MM = 1_200            # core square when the open wall is on a long side
OPEN_KITCHEN_LONG_SIDE_COVER = 0.6       # open wall covers >= 60% of that long side
OPEN_KITCHEN_LONG_SIDE_WALL_MM = 1_800   # and is >= 1.8 m
OPEN_COMPONENT_ALLOWANCE_MM2 = 5_000_000  # living group + open kitchen: living area min + 5 m2
OPEN_EDGE_MIN_WALL_COMMON_MM = 1_200     # open edge between kitchen / living / dining
OPEN_EDGE_MIN_WALL_OTHER_MM = 900        # any other open pair, and doors


# ── doors, hall width, entrance (Camilo 2026-11-25; change file door_hall_entrance.json) ──
# One value for the shortest shared wall that takes a door: derive_doors lists a door edge with a
# shorter wall in report.doors_unplaced, and the tools, the search and the access door candidates
# (set_connection door, door_candidates) use the same number. Non-door openings keep
# OPEN_EDGE_MIN_WALL_OTHER_MM (900); a balcony's sliding door keeps its own width rule in doors.py.
DOOR_MIN_WALL_MM = 1_000

# hall_width: every hallway part keeps this clear width (morphological opening over the hall and the
# rooms open to it). Separate from the generator demand MINIMUM_SIZES["hallway"]["min_edge"] (900),
# which feeds generation and its baselines. Area lost inside the hall over HALL_NECK_LOST_M2 fails.
HALL_CLEAR_MM = 1_000
HALL_NECK_LOST_M2 = 0.05

# Hall cleanup (absorb_hall): a hall part is excess when its realised short side (largest square that
# fits) is over HALL_EXCESS_SHORT_M (the corridor band limit of part_labels, circ_max_short_m), or when it
# serves at most HALL_EXCESS_MAX_DOORS rooms by door and is open to living or dining.
HALL_EXCESS_SHORT_M = 2.0
HALL_EXCESS_MAX_DOORS = 1

# slide_entrance: the shortest stretch of the corridor edge inside one room that takes the entrance
# (the door minimum wall); a candidate position is the middle of such a stretch.
ENTRANCE_SLIDE_MIN_ROOM_MM = DOOR_MIN_WALL_MM
