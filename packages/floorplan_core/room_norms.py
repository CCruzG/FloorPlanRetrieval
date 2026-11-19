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

