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
