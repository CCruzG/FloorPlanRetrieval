"""
apps/api/server.py — Flask server connecting the browser floor plan tool to the
Python retrieval and adaptation pipeline.

Pipeline stage context:  retrieve → fit → render → present

Routes
------
GET  /                  Serve index.html
GET  /config            Serve browser runtime config (non-secret)
GET  /<path:filename>   Serve allowlisted static files (.html/.js/.json/.bin/.png/.css)
POST /retrieve          Run retrieval and return ranked plans as JSON
POST /fit               Fit rooms to the query boundary, return updated plan JSON
POST /fit_schema        Run the schema.py-native adaptation chain (fitting-prototype),
                         return a plan-drawing-panel-ready fixture
POST /render            Run the selected rendering backend and return an image
POST /comfy_health      Check ComfyUI connectivity
POST /fit_step1         Spatial reasoning agent — reposition layout graph nodes
GET/POST /floor_plates, PUT/DELETE /floor_plates/<id>
                         Floor plate library (packages/floor_plate_design/library.py)
POST /topo_check        Topology-only sensor registry (reachability, typed access,
                         daylight, entrance) over a plan, recomputed fresh
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from packages.floorplan_core.geo_ent_num_retrieval import (
    N_FREQS, N_SAMP, ENT_DIM, ROOM_DIM,
)
from packages.floorplan_core.fit_step1 import FitStep1Error, run_fit_step1_agent
from packages.floorplan_core.fitting import FittingError, fit_rooms_in_boundary
from packages.floorplan_core.index_store import build_index_store, build_index_store_from_npz, ensure_manifest
from packages.floorplan_core.request_parsing import (
    RequestValidationError,
    parse_comfy_health_request,
    parse_fit_request,
    parse_fit_step1_request,
    parse_render_request,
    parse_retrieve_request,
)
from packages.floorplan_core.render_backend import DEFAULT_COMFY_WORKFLOW_FILENAME, check_comfy_health, render
from packages.floorplan_core.retrieval import RetrievalError, run_retrieval
from packages.floorplan_core.schema_bridge import run_fit_pipeline
from packages.floorplan_core.topo_signature import topological_fitness, default_edge_types
from packages.floorplan_core.topo_sensors import run_sensors
from packages.floor_plate_design import library as plate_library
from packages.floorplan_core.arap_bridge import (
    STEPS as ARAP_STEPS,
    CANVAS_STEPS as ARAP_CANVAS_STEPS,
    feasibility_check as arap_feasibility_check,
    rerank_unit as arap_rerank_unit,
)

SHAPE_DIM = N_FREQS                              # 48
TOTAL_DIM = SHAPE_DIM + ENT_DIM + ROOM_DIM      # 64 (canonical: 48 + 5 + 11)

# Canonical retrieval corpus (2026-08-10 decision — see docs/pipeline-architecture.md
# "Cross-cutting concerns" / artefacts.md's Retrieval prototype entry). Lives in
# Artefacts, shared with fitting-prototype and retrieval-prototype, not duplicated
# into this repo's own data/ — 80,788 plans (three duplicate files removed 2026-11-17).
RPLAN_DATASET_DIR = Path(
    "/Users/camilo/Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
)

# ── globals (populated at startup) ───────────────────────────────────────────
WEB_DIR = REPO_ROOT / "apps" / "web"
WEB_UTILITY_DIR = WEB_DIR / "legacy"
DATA_INDEX_DIR = REPO_ROOT / "data" / "index" / "browser"
DATA_MANIFEST_FILE = REPO_ROOT / "data" / "index" / "manifest.json"
CONFIG_WORKFLOWS_DIR = REPO_ROOT / "configs" / "workflows"
ROOM_TYPES_FILE = REPO_ROOT / "configs" / "room_types.json"
DATA_FIXTURES_TEST_DIR = REPO_ROOT / "data" / "fixtures" / "plans" / "test_data"
FIT_STEP1_BRIEF_PATH = REPO_ROOT / "docs" / "dev" / "design" / "fit-step1-brief.md"
INDEX_STORE = None
ALLOWED_STATIC_EXTS = {".html", ".js", ".json", ".bin", ".png", ".css"}
WORKFLOW_STATIC_FILES = {
    "comfyui-flux-depth-workflow.json",
    "comfyui-sdxl-depth-multi-workflow.json",
}
UTILITY_WEB_FILES = {"retrieval_tool.html", "index_explorer.html"}
ALLOW_REMOTE_COMFY = False
DEFAULT_RENDER_BACKEND = "comfy"
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_OPENAI_MODEL = "gpt-image-2.5-flare"
DEFAULT_OPENAI_QUALITY = "medium"
DEFAULT_PLAN_CACHE_KEY = "fp-plans-v1"

app = Flask(__name__, static_folder=None)
logger = logging.getLogger(__name__)


# ── static routes ─────────────────────────────────────────────────────────────

def _git_short_hash():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(Path(__file__).resolve().parents[2]),
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


APP_COMMIT = _git_short_hash()  # read once at server start; written into project files


@app.route("/config")
def client_config():
    """Return non-secret runtime config consumed by the browser app."""
    return jsonify({
        "status": "ok",
        "config": {
            "render": {
                "default_backend": DEFAULT_RENDER_BACKEND,
                "comfy_url": DEFAULT_COMFY_URL,
                "workflow_filename": DEFAULT_COMFY_WORKFLOW_FILENAME,
                "openai_model": DEFAULT_OPENAI_MODEL,
                "openai_quality": DEFAULT_OPENAI_QUALITY,
                "openai_key_set": bool(os.getenv("OPENAI_API_KEY", "").strip()),
            },
            "descriptors": {
                "shape_dim": SHAPE_DIM,
                "ent_dim": ENT_DIM,
                "room_dim": ROOM_DIM,
                "total_dim": TOTAL_DIM,
                "n_freqs": N_FREQS,
                "n_samp": N_SAMP,
                "scale": 256,
            },
            "cache": {
                "plan_cache_key": DEFAULT_PLAN_CACHE_KEY,
            },
            "security": {
                "allow_remote_comfy": ALLOW_REMOTE_COMFY,
            },
            "app_commit": APP_COMMIT,
        },
    })

@app.route("/")
def index():
    if (WEB_DIR / "index.html").exists():
        return send_from_directory(WEB_DIR, "index.html")
    return send_from_directory(REPO_ROOT, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    """Serve static files from explicit safe locations.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_STATIC_EXTS:
        return jsonify({"error": f"disallowed file type: {suffix or '(none)'}"}), 404

    web_full = WEB_DIR / filename
    if web_full.exists():
        return send_from_directory(WEB_DIR, filename)

    # Utility pages are served from apps/web/legacy while keeping stable URLs.
    if filename in UTILITY_WEB_FILES:
        utility_file = WEB_UTILITY_DIR / filename
        if utility_file.exists():
            return send_from_directory(WEB_UTILITY_DIR, filename)

    # Index alias: prefer data-owned index path.
    if filename in {"index.bin", "index_names.json"}:
        idx_path = DATA_INDEX_DIR / filename
        if idx_path.exists():
            return send_from_directory(DATA_INDEX_DIR, filename)

    # Manifest is served from its canonical data-owned path.
    if filename == "manifest.json":
        if DATA_MANIFEST_FILE.exists():
            return send_from_directory(DATA_MANIFEST_FILE.parent, DATA_MANIFEST_FILE.name)

    # Dataset alias: /test_data/<file>.json -> data/fixtures/plans/test_data/<file>.json
    if filename.startswith("test_data/"):
        rel = filename[len("test_data/"):]
        preferred = DATA_FIXTURES_TEST_DIR / rel
        if preferred.exists():
            return send_from_directory(DATA_FIXTURES_TEST_DIR, rel)

    # Workflow config alias: keep URL compatibility while files live in configs/workflows.
    if filename in WORKFLOW_STATIC_FILES:
        wf_path = CONFIG_WORKFLOWS_DIR / filename
        if wf_path.exists():
            return send_from_directory(CONFIG_WORKFLOWS_DIR, filename)

    # Compatibility alias: keep URL stable while room type config lives in configs/.
    if filename == "room_types.json" and ROOM_TYPES_FILE.exists():
        return send_from_directory(ROOM_TYPES_FILE.parent, ROOM_TYPES_FILE.name)

    return jsonify({"error": f"file not found: {filename}"}), 404


# ── /retrieve endpoint ────────────────────────────────────────────────────────

@app.route("/retrieve", methods=["POST"])
def retrieve():
    global INDEX_STORE

    # ── index guard ───────────────────────────────────────────────────────────
    if INDEX_STORE is None:
        return jsonify({"error": "index not loaded"}), 503

    # ── parse request ──────────────────────────────────────────────────────────
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    try:
        parsed = parse_retrieve_request(body)
    except RequestValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    # node-graph daylight (2026-11-03): request "node_daylight" wins, else env NODE_DAYLIGHT (default "1" = on; "0" = off)
    want_nodes = body.get("node_daylight")
    if want_nodes is None:
        want_nodes = os.environ.get("NODE_DAYLIGHT", "1") == "1"  # default on since 2026-11-03
    node_graphs = _node_graphs() if want_nodes else None

    try:
        payload = run_retrieval(
            index_store=INDEX_STORE,
            boundary=parsed["boundary"],
            entrance_point=parsed["entrance_point"],
            requirements=parsed["requirements"],
            topn=parsed["topn"],
            shape_w=parsed["shape_w"],
            ent_w=parsed["ent_w"],
            room_w=parsed["room_w"],
            logger=logger,
            typed_edges=parsed.get("typed_edges"),
            node_graphs=node_graphs,
        )
    except RetrievalError as exc:
        logger.exception("Retrieval failed")
        return jsonify({"error": str(exc)}), 500

    payload["node_daylight"] = node_graphs is not None
    return jsonify(payload)


NODE_GRAPH_SIDECAR = os.environ.get(
    "NODE_GRAPH_SIDECAR",
    str(Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-node-graph/node_graph_v1.2.jsonl.gz"))
_NODE_GRAPHS = None


def _node_graphs():
    """Load the node-graph sidecar once (about 5 s); None if absent. Warns when stale."""
    global _NODE_GRAPHS
    if _NODE_GRAPHS is None:
        try:
            from packages.floorplan_core.node_graph import is_stale, load_sidecar
            meta, graphs = load_sidecar(NODE_GRAPH_SIDECAR)
            if is_stale(meta):
                logger.warning("node-graph sidecar %s is stale (built with other rules/parameters)",
                               NODE_GRAPH_SIDECAR)
            _NODE_GRAPHS = graphs
            logger.info("node-graph sidecar loaded: %d plans", len(graphs))
        except Exception as exc:
            logger.warning("node-graph sidecar unavailable (%s); node_daylight ignored", exc)
            _NODE_GRAPHS = {}
    return _NODE_GRAPHS or None


# ── /fit endpoint ─────────────────────────────────────────────────────────────

@app.route("/fit", methods=["POST"])
def fit():
    """
    Move regular rooms of a floor plan to the nearest position fully inside
    the query boundary.

    Request body (JSON):
        fp       : floor plan dict (v2.1.0)
        boundary : [[x, y], ...] — query boundary in [0, 1] coords
                   (v2.1.0 [x,y,dir,is_door] format also accepted)

    Response (JSON):
        {status, fp, stats: {moved, skipped, no_fit}}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    try:
        parsed = parse_fit_request(body)
    except RequestValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        fitted_fp, stats = fit_rooms_in_boundary(parsed["fp"], parsed["boundary"])
    except FittingError as exc:
        logger.exception("fit_plan failed")
        return jsonify({"error": str(exc)}), 500

    return jsonify({"status": "ok", "fp": fitted_fp, "stats": stats})


# ── /fit_schema endpoint ──────────────────────────────────────────────────────

@app.route("/fit_schema", methods=["POST"])
def fit_schema():
    """
    Run the schema.py-native adaptation chain (place_initial_layout ->
    fit_rooms_to_boundary -> preprocess_layout -> phase25 diagnose/agent/execute
    repair loop, from fitting-prototype) on a retrieved plan against the
    boundary the user drew, and return the same {schema_version, label,
    boundary, plan, violations} fixture shape the architectural-drawing panel
    already renders (docs/pipeline-architecture.md, task 1). The repair loop
    calls a local Ollama model (qwen3.5:9b) for up to 5 passes — can take
    a while; the frontend gives this a generous timeout.

    Request body (JSON):
        fp             : retrieved plan dict (v2.1.0), in the plan's own space
        boundary       : [[x, y], ...] target boundary, same space as fp
                          (i.e. already passed through boundaryInPlanSpace())
        entrance_point : [x, y] target entrance, same space as boundary
        label          : optional string for the returned fixture's label

    Response (JSON):
        {status, fixture: {schema_version, label, boundary, plan, violations}}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    fp = body.get("fp")
    boundary = body.get("boundary")
    entrance_point = body.get("entrance_point")
    if not fp or not boundary or len(boundary) < 3:
        return jsonify({"error": "missing or invalid fp/boundary"}), 400
    if not entrance_point:
        return jsonify({"error": "missing entrance_point"}), 400

    try:
        fixture = run_fit_pipeline(fp, boundary, entrance_point, label=body.get("label", "live"))
    except Exception as exc:
        logger.exception("fit_schema pipeline failed")
        return jsonify({"error": str(exc)}), 500

    return jsonify({"status": "ok", "fixture": fixture})


# ── /arap_step endpoint ───────────────────────────────────────────────────────

@app.route("/arap_step", methods=["POST"])
def arap_step():
    """
    Run the actual ARAP mesh-deformation pipeline (fitting-prototype's
    arap_adapt.py — distinct from /fit_schema's phase1/phase2/phase25 chain,
    which never calls arap_adapt.py at all) up to one named step, and return
    a plan-drawing-panel-ready fixture for that step's geometry. Stateless —
    each step recomputes from scratch through that point (cheap: pure
    numpy/scipy, no LLM), rather than threading state between requests.

    Request body (JSON):
        step           : one of "align" | "rectify" | "reconstruct" | "refine"
        fp             : retrieved plan dict (v2.1.0), in the plan's own space
        boundary       : [[x, y], ...] target boundary, as drawn (query space)
        entrance_point : [x, y] target entrance, same space as boundary

    Response (JSON):
        {status, fixture: {schema_version, label, boundary, plan, violations,
                            score?}}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    step = body.get("step")
    if step not in ARAP_STEPS:
        return jsonify({"error": f"unknown step {step!r} — expected one of {list(ARAP_STEPS)}"}), 400

    fp = body.get("fp")
    boundary = body.get("boundary")
    entrance_point = body.get("entrance_point")
    if not fp or not boundary or len(boundary) < 3:
        return jsonify({"error": "missing or invalid fp/boundary"}), 400
    if not entrance_point:
        return jsonify({"error": "missing entrance_point"}), 400

    try:
        fixture = ARAP_STEPS[step](fp, boundary, entrance_point)
    except Exception as exc:
        logger.exception("arap_step (%s) failed", step)
        return jsonify({"error": str(exc)}), 500

    return jsonify({"status": "ok", "fixture": fixture})


# ── /arap_canvas endpoint ─────────────────────────────────────────────────────

@app.route("/arap_canvas", methods=["POST"])
def arap_canvas():
    """
    Run one ARAP pipeline step and return room polygons in the app's own
    v2.1.0 canvas shape (int type, [0,1]-normalised polygon) — for drawing
    directly via the app's existing drawFP canvas renderer, not a separate
    schema.py-fixture modal. Steps: "align" (build_mesh + similarity_align),
    "solve" (+ compute_handles + arap_solve), "rectify" (+ rectify_mesh +
    rectify_rooms), "fill" (+ fill_boundary_with_living +
    consolidate_living), "oracle" (+ vlm_refine.surface_defects — measures,
    doesn't change), "agent" (+ vlm_refine.orchestrate_refinement — oracle
    + deterministic guard + VLM paired-preference gate; needs Ollama
    serving qwen3-vl:8b) — see arap_bridge.CANVAS_STEPS.

    Request body (JSON): step, fp, boundary, entrance_point — same as /arap_step.
    Response (JSON): {status, rooms: [{id, type, polygon}], ...step-specific
    extras (e.g. "defects" for oracle, "verified"/"log"/"query_id" for agent)}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    step = body.get("step")
    if step not in ARAP_CANVAS_STEPS:
        return jsonify({"error": f"unknown step {step!r} — expected one of {list(ARAP_CANVAS_STEPS)}"}), 400

    fp = body.get("fp")
    boundary = body.get("boundary")
    entrance_point = body.get("entrance_point")
    # Optional: the boundary's own edge classification, as [{edge_index, type}].
    # A floor-plate unit carries it; a freehand boundary omits it and the
    # bridge synthesises the default. Passed through so a unit's shared_wall
    # edges survive the handoff instead of being relabelled external.
    typed_edges = body.get("boundary_typed_edges")
    if not fp or not boundary or len(boundary) < 3:
        return jsonify({"error": "missing or invalid fp/boundary"}), 400
    if not entrance_point:
        return jsonify({"error": "missing entrance_point"}), 400

    try:
        result = ARAP_CANVAS_STEPS[step](fp, boundary, entrance_point, typed_edges=typed_edges)
    except Exception as exc:
        logger.exception("arap_canvas (%s) failed", step)
        return jsonify({"error": str(exc)}), 500

    # Pass through whatever the step returned (rooms always; door when the
    # step tracks it) rather than hardcoding which keys survive — arap_bridge
    # owns what a given step produces, this route shouldn't silently drop
    # fields a step adds (this is exactly how "door" went missing before).
    return jsonify({"status": "ok", **result})


# ── /feasibility_check endpoint ────────────────────────────────────────────────

@app.route("/feasibility_check", methods=["POST"])
def feasibility_check_route():
    """Stage 0 pre-analysis — advisory check that the requested program can fit
    the drawn boundary (area + external frontage), before retrieval. See
    arap_bridge.feasibility_check and docs/re-solve-loop-build-plan.md."""
    body = request.get_json(force=True)
    boundary = body.get("boundary")
    entrance_point = body.get("entrance_point")
    req = body.get("req") or {}
    typed_edges = body.get("boundary_typed_edges")
    if not boundary or len(boundary) < 3:
        return jsonify({"error": "missing or invalid boundary"}), 400
    if not entrance_point:
        return jsonify({"error": "missing entrance_point"}), 400
    try:
        result = arap_feasibility_check(boundary, entrance_point, req, typed_edges)
    except Exception as exc:
        logger.exception("feasibility_check failed")
        return jsonify({"error": str(exc)}), 500
    return jsonify({"status": "ok", **result})


# ── /rerank_unit endpoint ─────────────────────────────────────────────────────

@app.route("/rerank_unit", methods=["POST"])
def rerank_unit_route():
    """Step 4 — viability rerank over a unit's top candidates × mirror state
    (arrangement-refactor-build-plan.md Step 4). Replaces the blind rank-1 pick:
    every variant is adapted and scored by the arrangement viability score, and
    the most viable wins.

    Request body (JSON): variants [{fp, tag, candidate, mirror}], boundary,
    entrance_point, boundary_typed_edges.
    Response (JSON): the winning arrangement (rooms/door/defects, same shape as
    /arap_canvas oracle) plus winner + the scored table.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    variants = body.get("variants")
    boundary = body.get("boundary")
    entrance_point = body.get("entrance_point")
    typed_edges = body.get("boundary_typed_edges")
    if not variants or not boundary or len(boundary) < 3:
        return jsonify({"error": "missing or invalid variants/boundary"}), 400
    if not entrance_point:
        return jsonify({"error": "missing entrance_point"}), 400

    try:
        result = arap_rerank_unit(variants, boundary, entrance_point, typed_edges=typed_edges)
    except Exception as exc:
        logger.exception("rerank_unit failed")
        return jsonify({"error": str(exc)}), 500

    return jsonify({"status": "ok", **result})


# ── /fit_step1 endpoint ───────────────────────────────────────────────────────

@app.route("/fit_step1", methods=["POST"])
def fit_step1():
    """
    Spatial reasoning agent — reposition layout graph nodes.

    Request body (JSON):
        fp       : floor plan dict (v2.1.0) — the retrieved plan to refit
        boundary : [[x, y], ...] — the target boundary in normalised [0,1] coords

    Response (JSON):
        {status, positions: {id: {x, y}, ...}}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    try:
        parsed = parse_fit_step1_request(body)
    except RequestValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    if not FIT_STEP1_BRIEF_PATH.exists():
        return jsonify({"error": "fit-step1 brief not found on server"}), 503

    try:
        result = run_fit_step1_agent(
            plan=parsed["fp"],
            target_boundary=parsed["boundary"],
            entrance_point=parsed["entrance_point"],
            suggested_positions=parsed["suggested_positions"],
            brief_text=FIT_STEP1_BRIEF_PATH.read_text(),
        )
    except FitStep1Error as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.exception("fit_step1 agent failed")
        return jsonify({"error": "agent error — check server logs"}), 500

    return jsonify({"status": "ok", "positions": result["positions"]})


# ── /render endpoint (Phase 6) ───────────────────────────────────────────────

@app.route("/render", methods=["POST"])
def render_image():
    """
    Generate an architectural render from depth map + prompt.

            Request body:
                backend          : "openai" (default) or "comfy"
      prompt           : str
      depth_data_url   : data:image/png;base64,...
        building_mask_data_url : optional data:image/png;base64,...
        depth_invert               : optional bool (reserved)
            comfy_url                  : optional str (comfy backend; default http://127.0.0.1:8188)
            workflow_override          : optional dict (comfy backend; workflow JSON)
            segmentation_data_url      : optional data:image/png;base64,... (comfy backend)
            openai_api_key             : optional str (openai backend; falls back to OPENAI_API_KEY env)
            openai_model               : optional str (openai backend; default gpt-image-2.5-flare)
            openai_quality             : optional str (openai backend; default medium)
            openai_width               : optional int (openai backend target width)
            openai_height              : optional int (openai backend target height)

    Response body:
      {status, backend, image_data_url, meta}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    try:
        parsed = parse_render_request(body)
    except RequestValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    backend = parsed["backend"]

    try:
        image_data_url, meta = render(
            backend=backend,
            params=parsed["params"],
            base_dir=REPO_ROOT,
            logger=logger,
            allow_remote_comfy=ALLOW_REMOTE_COMFY,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Render failed")
        if backend in {"comfy", "comfyui", "local"}:
            return jsonify({"error": f"comfy render failed: {exc}"}), 500
        return jsonify({"error": f"openai render failed: {exc}"}), 500

    resolved_backend = "comfy" if backend in {"comfy", "comfyui", "local"} else "openai"
    return jsonify({
        "status": "ok",
        "backend": resolved_backend,
        "image_data_url": image_data_url,
        "meta": meta,
    })


@app.route("/comfy_health", methods=["POST"])
def comfy_health():
    """Check if ComfyUI is reachable and responding."""
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    comfy_url = parse_comfy_health_request(body)
    try:
        summary = check_comfy_health(comfy_url, allow_remote_comfy=ALLOW_REMOTE_COMFY)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"could not reach ComfyUI at {comfy_url}: {exc}"}), 502

    return jsonify({"status": "ok", "summary": summary})


# ── /generate_floor_plate endpoint ────────────────────────────────────────────

@app.route("/generate_floor_plate", methods=["POST"])
def generate_floor_plate():
    """
    Generate an initial floor plate layout from boundary and unit mix.

    Request body (JSON):
        boundary    : [[x, y], ...] — site boundary in mm coordinates
        unit_mix    : [{"type": "1bed", "count": 3, "target_area": 55}, ...]
        constraints : {
                        "corridor_width": 1500,
                        "max_unit_depth": 8000,
                        "min_entrance_overlap": 1200,
                        "min_common_area": 20,
                        "max_travel_distance": 30000,
                        "core_type": "stair_lift"
                      }

    Response (JSON):
        {
            status: "ok",
            floor_plate: {
                boundary, typology, cores, corridors, units, 
                unresolved_regions, compliance_snapshot, generation_log
            }
        }
    """
    try:
        from packages.floor_plate_design.generator import generate_initial_layout
        from packages.floor_plate_design.types import (
            EdgeType,
            TypologyType,
            SlabSubType,
            ConfidenceLevel,
        )
    except ImportError as exc:
        return jsonify({"error": f"floor_plate_design module not found: {exc}"}), 500

    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    # Validate request
    if "boundary" not in body:
        return jsonify({"error": "missing 'boundary'"}), 400
    if "unit_mix" not in body:
        return jsonify({"error": "missing 'unit_mix'"}), 400

    boundary = body["boundary"]
    unit_mix = body["unit_mix"]
    constraints = body.get("constraints", {})

    # Set defaults for missing constraints
    if "corridor_width" not in constraints:
        constraints["corridor_width"] = 1500
    if "max_unit_depth" not in constraints:
        constraints["max_unit_depth"] = 8000
    if "min_entrance_overlap" not in constraints:
        constraints["min_entrance_overlap"] = 1200
    if "min_common_area" not in constraints:
        constraints["min_common_area"] = 20
    if "max_travel_distance" not in constraints:
        constraints["max_travel_distance"] = 30000
    if "core_type" not in constraints:
        constraints["core_type"] = "stair_lift"

    try:
        # Validate input
        if not isinstance(boundary, list) or len(boundary) < 3:
            return jsonify({"error": "boundary must be a list of at least 3 [x, y] points"}), 400
        if not isinstance(unit_mix, list) or len(unit_mix) == 0:
            return jsonify({"error": "unit_mix must be a non-empty list"}), 400

        # Convert boundary to tuples
        boundary_tuples = [tuple(p) for p in boundary]

        # Generate layout
        floor_plate = generate_initial_layout(boundary_tuples, unit_mix, constraints)

        # Serialize to JSON-compatible format
        result = {
            "boundary": floor_plate.boundary,
            "analysis": floor_plate.analysis,
            "typology": {
                "type": floor_plate.typology.type.value,
                "sub_type": floor_plate.typology.sub_type.value if hasattr(floor_plate.typology.sub_type, 'value') else str(floor_plate.typology.sub_type),
                "confidence": floor_plate.typology.confidence.value,
                "reasoning": floor_plate.typology.reasoning,
            },
            "cores": [
                {
                    "id": core.id,
                    "polygon": core.polygon,
                    "type": core.type.value,
                    "centroid": list(core.centroid),
                    "width": core.width,
                    "depth": core.depth,
                }
                for core in floor_plate.cores
            ],
            "corridors": [
                {
                    "id": corr.id,
                    "polygon": corr.polygon,
                    "width": corr.width,
                    "centreline": corr.centreline,
                }
                for corr in floor_plate.corridors
            ],
            "units": [
                {
                    "id": unit.id,
                    "type": unit.type,
                    "polygon": unit.polygon,
                    "typed_edges": [
                        {"edge_index": e.edge_index, "type": e.type.value}
                        for e in unit.typed_edges
                    ],
                    "entrance_point": list(unit.entrance_point),
                    "depth": unit.depth,
                    "area": unit.area,
                }
                for unit in floor_plate.units
            ],
            "unresolved_regions": floor_plate.unresolved_regions,
            "compliance_snapshot": {
                "common_area_size": {
                    "check_name": floor_plate.compliance_snapshot.common_area_size.check_name,
                    "pass": floor_plate.compliance_snapshot.common_area_size.pass_,
                    "value": floor_plate.compliance_snapshot.common_area_size.value,
                    "limit": floor_plate.compliance_snapshot.common_area_size.limit,
                    "message": floor_plate.compliance_snapshot.common_area_size.message,
                },
                "violations": floor_plate.compliance_snapshot.violations,
                "warnings": floor_plate.compliance_snapshot.warnings,
            },
            "generation_log": floor_plate.generation_log,
        }

        return jsonify({"status": "ok", "floor_plate": result})

    except Exception as exc:
        logger.exception("Floor plate generation failed")
        return jsonify({"error": str(exc)}), 500


# ── /subdivide_floor_plate endpoint ──────────────────────────────────────────

@app.route("/subdivide_floor_plate", methods=["POST"])
def subdivide_floor_plate():
    """Run the subdivision-only contract solver in single or harness mode."""
    try:
        from packages.floor_plate_design.generator import generate_subdivision_response
    except ImportError as exc:
        return jsonify({"error": f"floor_plate_design module not found: {exc}"}), 500

    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    boundary = body.get("boundary")
    unit_mix = body.get("unit_mix")
    constraints = body.get("constraints", {}) or {}
    scoring = body.get("scoring", {}) or {}
    mode = str(body.get("mode", "single") or "single").strip().lower()
    seed = body.get("seed")

    if mode not in {"single", "harness"}:
        return jsonify({"error": "mode must be 'single' or 'harness'"}), 400
    if not isinstance(boundary, list) or len(boundary) < 3:
        return jsonify({"error": "boundary must be a list of at least 3 [x, y] points"}), 400
    if not isinstance(unit_mix, dict):
        return jsonify({"error": "unit_mix must be an object mapping unit type to count"}), 400
    if not isinstance(constraints, dict):
        return jsonify({"error": "constraints must be an object"}), 400
    if not isinstance(scoring, dict):
        return jsonify({"error": "scoring must be an object"}), 400

    def _to_mm(point):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("boundary points must be [x, y]")
        x, y = float(point[0]), float(point[1])
        scale = 1000.0 if max(abs(x), abs(y)) <= 1000.0 else 1.0
        return (x * scale, y * scale)

    try:
        boundary_mm = [_to_mm(point) for point in boundary]
        result = generate_subdivision_response(
            boundary_mm,
            unit_mix,
            constraints=constraints,
            scoring=scoring,
            mode=mode,
            seed=seed if isinstance(seed, int) else None,
        )

        def _to_m_polygon(poly):
            return [[float(x) / 1000.0, float(y) / 1000.0] for x, y in poly]

        def _convert_single_response(payload):
            if not payload:
                return payload
            converted = dict(payload)
            converted["placed_units"] = [
                {
                    **unit,
                    "polygon": _to_m_polygon(unit["polygon"]),
                    **({"entrance_point": [unit["entrance_point"][0] / 1000.0,
                                           unit["entrance_point"][1] / 1000.0]}
                       if unit.get("entrance_point") else {}),
                }
                for unit in payload.get("placed_units", [])
            ]
            converted["residual_zones"] = [
                {
                    **zone,
                    "polygon": _to_m_polygon(zone["polygon"]),
                }
                for zone in payload.get("residual_zones", [])
            ]
            converted["cores"] = [
                {
                    **core,
                    "polygon": _to_m_polygon(core["polygon"]),
                    "centroid": [core["centroid"][0] / 1000.0, core["centroid"][1] / 1000.0],
                    "width": core.get("width", 0) / 1000.0,
                    "depth": core.get("depth", 0) / 1000.0,
                }
                for core in payload.get("cores", [])
            ]
            converted["corridors"] = [
                {
                    **corr,
                    "polygon": _to_m_polygon(corr["polygon"]),
                    "width": corr.get("width", 0) / 1000.0,
                    "centreline": [[p[0] / 1000.0, p[1] / 1000.0] for p in corr.get("centreline", [])],
                }
                for corr in payload.get("corridors", [])
            ]
            if "best" in converted and isinstance(converted["best"], dict):
                converted["best"] = _convert_single_response(converted["best"])
            if isinstance(converted.get("candidates"), list):
                converted["candidates"] = [_convert_single_response(candidate) for candidate in converted["candidates"]]
            return converted

        result = _convert_single_response(result)
        return jsonify({"status": "ok", "response": result})

    except Exception as exc:
        logger.exception("Subdivision solver failed")
        return jsonify({"error": str(exc)}), 500


# ── /fit_harness endpoint ────────────────────────────────────────────────────

@app.route("/fit_harness", methods=["POST"])
def fit_harness():
    """
    Fit a retrieved plan to a boundary using the agent harness tools.

    Pipeline:
    0. scale_plan_to_boundary — uniformly scale all rooms so the plan's bounding
       box approximately matches the query boundary's bounding box.  This replaces
       the edge-push approach: pre-scaling preserves relative room positions and
       avoids the clustering / inter-room overlap that the edge-push creates.
    1. clip_room_to_boundary — clip each non-common room to the boundary polygon
       to handle any rooms that land outside due to non-rectangular boundaries.
    2. resolve overlaps by priority — bedroom > bath/kitchen > misc.  Higher-
       priority rooms cut from lower-priority rooms via subtract_room.
    3. compliance adjustment loop — for each room failing architectural standards
       (G6), runs plan_room_expansion to find the best interior edge push, applies
       it (with counter-move to the neighbor), then re-clips.  Up to MAX_ADJUST_ITERS.
    4. fill_residual — sets the common-area room to boundary minus all others,
       guaranteeing 100% coverage (G4).
    Finally runs run_invariants to check G1–G6.

    Both fp and boundary must be in the same normalized [0,1] coordinate space.
    The caller is responsible for transforming the query boundary into the plan's
    coordinate frame before sending (see boundaryInPlanSpace in main.js).

    Request body (JSON):
        fp       : floor plan dict (v2.1.0) with rooms in normalized [0,1] space
        boundary : [[x, y], ...] — target boundary in the same space

    Response (JSON):
        {status, fp, invariants}
        invariants includes debug_steps showing overlap count at each stage.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    fp = body.get("fp")
    boundary = body.get("boundary")

    if not isinstance(fp, dict) or not fp.get("rooms"):
        return jsonify({"error": "missing or invalid 'fp' (must have rooms)"}), 400
    if not isinstance(boundary, list) or len(boundary) < 3:
        return jsonify({"error": "boundary must be a list of at least 3 [x, y] points"}), 400

    try:
        from packages.floorplan_core.fit_boolean import (
            clip_room_to_boundary, fill_residual, subtract_room,
        )
        from packages.floorplan_core.fit_invariants import run_invariants, check_overlaps
        from packages.floorplan_core.fit_planner import (
            PLAN_MM_PER_UNIT, check_plan_compliance, apply_best_expansion,
        )
        from packages.floorplan_core.fit_transform import scale_plan_to_boundary
    except ImportError as exc:
        return jsonify({"error": f"fit harness modules not found: {exc}"}), 500

    COMMON_TYPES     = {0, 4}
    MAX_ADJUST_ITERS = 10
    OVERLAP_TOL      = 1e-4
    # Lower index = higher priority (keeps its shape when overlapping).
    # Common-area rooms (0, 4) always yield — replaced by fill_residual.
    OVERLAP_PRIORITY = [1, 5, 7, 8, 3, 2, 6, 9, 10, 11, 12]

    def _room_priority(room):
        st = room.get("source_type", 99)
        if st in COMMON_TYPES:
            return 99
        try:
            return OVERLAP_PRIORITY.index(st)
        except ValueError:
            return 50

    def _step_snapshot(label, p):
        n = len([o for o in check_overlaps(p) if o["overlap_area"] > OVERLAP_TOL])
        return {"step": label, "overlap_count": n}

    debug_steps = []

    try:
        # Step 0: pre-scale — uniformly scale rooms so the plan's combined bbox
        # approximately fills the query boundary.  This preserves relative room
        # positions and avoids the heavy inter-room overlaps the edge-push creates.
        plan = scale_plan_to_boundary(fp, boundary)
        debug_steps.append(_step_snapshot("0_prescale", plan))

        # Step 1: clip each non-common room to the boundary polygon.
        # Handles rooms that land slightly outside after scaling a non-rectangular
        # boundary.  No translation applied — rooms keep their relative positions.
        for room in list(plan.get("rooms", [])):
            if room.get("source_type", -1) in COMMON_TYPES:
                continue
            try:
                plan = clip_room_to_boundary(plan, room["id"], boundary)
            except Exception as exc:
                logger.warning("clip_room_to_boundary skipped %s: %s", room["id"], exc)
        debug_steps.append(_step_snapshot("1_clip", plan))

        # Step 2: resolve any residual room-room overlaps by priority.
        # Higher-priority rooms cut from lower-priority rooms.
        non_common = sorted(
            [r for r in plan.get("rooms", []) if r.get("source_type", -1) not in COMMON_TYPES],
            key=_room_priority,
        )
        for i, donor in enumerate(non_common):
            for cutter in non_common[:i]:
                try:
                    plan = subtract_room(plan, donor["id"], cutter["id"])
                except Exception as exc:
                    logger.warning("subtract_room %s←%s: %s", donor["id"], cutter["id"], exc)
        debug_steps.append(_step_snapshot("2_overlap_resolve", plan))

        # Step 3: compliance adjustment loop
        adjust_log = []
        for iteration in range(MAX_ADJUST_ITERS):
            compliance = check_plan_compliance(plan, PLAN_MM_PER_UNIT)
            if compliance["all_compliant"]:
                break
            non_compliant = [
                rid for rid, info in compliance["rooms"].items()
                if info.get("has_standards") and not info.get("compliant")
            ]
            if not non_compliant:
                break
            room_id = non_compliant[0]
            plan, applied = apply_best_expansion(plan, room_id, boundary, PLAN_MM_PER_UNIT)
            if applied is None:
                logger.info("fit_harness adjust: no valid move for %s", room_id)
                break
            adjust_log.append({
                "iteration": iteration + 1,
                "room_id":   room_id,
                "edge":      applied["edge_index"],
                "delta_mm":  applied["delta_mm"],
                "objective": applied["objective"],
                "score":     applied["score"],
            })
            try:
                plan = clip_room_to_boundary(plan, room_id, boundary)
            except Exception as exc:
                logger.warning("clip after expansion failed for %s: %s", room_id, exc)
        debug_steps.append(_step_snapshot("3_compliance_adjust", plan))

        # Step 4: fill residual
        filled = False
        for room in plan.get("rooms", []):
            if room.get("source_type", -1) in COMMON_TYPES:
                try:
                    plan = fill_residual(plan, room["id"], boundary)
                    filled = True
                except Exception as exc:
                    logger.warning("fill_residual failed for %s: %s", room["id"], exc)
                break
        if not filled:
            logger.warning("fit_harness: no common-area room found; G4 may fail")
        debug_steps.append(_step_snapshot("4_fill_residual", plan))

        invariants = run_invariants(plan, boundary, scale_mm_per_unit=PLAN_MM_PER_UNIT)
        invariants["adjust_log"]  = adjust_log
        invariants["debug_steps"] = debug_steps
        return jsonify({"status": "ok", "fp": plan, "invariants": invariants})

    except Exception as exc:
        logger.exception("fit_harness failed")
        return jsonify({"error": str(exc)}), 500


# ── /swap_nodes endpoint ─────────────────────────────────────────────────────

@app.route("/swap_nodes", methods=["POST"])
def swap_nodes_route():
    """
    Swap two rooms' arrangement positions, graph-preserving where possible.

    Request body (JSON):
        fp           : plan dict with 'rooms' ([{id, type/label, polygon}]) and
                       'edges' ([{u, v}] room-id adjacency pairs)
        boundary     : [[x, y], ...] target boundary polygon (mm)
        room_a       : id of the first room to swap
        room_b       : id of the second room to swap
        entrance_mid : optional [x, y] entrance midpoint (mm)

    Response (JSON): the swap_nodes() result — {status, arrangement,
    adjacency_delta, guard} on success, or {status: "rejected", reason,
    adjacency_delta: null} when the rooms share no neighbour.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    fp = body.get("fp")
    boundary = body.get("boundary")
    room_a = body.get("room_a")
    room_b = body.get("room_b")
    entrance_mid = body.get("entrance_mid")

    if not isinstance(fp, dict) or not fp.get("rooms"):
        return jsonify({"error": "missing or invalid 'fp' (must have rooms)"}), 400
    if not isinstance(boundary, list) or len(boundary) < 3:
        return jsonify({"error": "boundary must be a list of at least 3 [x, y] points"}), 400
    if not room_a or not room_b:
        return jsonify({"error": "room_a and room_b are required"}), 400

    room_ids = {r.get("id") for r in fp["rooms"]}
    if room_a not in room_ids or room_b not in room_ids:
        return jsonify({"error": "room_a and room_b must be ids in fp['rooms']"}), 400

    try:
        from packages.floorplan_core.swap import swap_nodes
        result = swap_nodes(fp, room_a, room_b, boundary, entrance_mid)
        return jsonify(result)
    except Exception as exc:
        logger.exception("swap_nodes failed")
        return jsonify({"error": str(exc)}), 500


# ── /topo_check endpoint ──────────────────────────────────────────────────────

@app.route("/topo_check", methods=["POST"])
def topo_check_route():
    """
    Run the topology-only sensor registry (topo_sensors.run_sensors) against a
    plan, re-checkable after edits (swap_nodes, ARAP steps, ...) since it
    recomputes room_edges fresh rather than trusting a stale retrieval-time copy.

    Request body (JSON):
        fp             : plan dict ('rooms', 'edges', 'entrance')
        boundary       : [[x, y], ...] target boundary polygon
        entrance_point : [x, y] target entrance point, same space as boundary
        requirements   : optional {bedrooms, bathrooms}
        typed_edges    : optional target boundary [{edge_index, type}] list
                         (defaulted the same way /retrieve does when absent)

    Response (JSON): run_sensors() result — {summary: {passed, total},
    checks: [{sensor, ok, rooms, detail}, ...]}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    fp = body.get("fp")
    boundary = body.get("boundary")
    entrance_point = body.get("entrance_point")
    requirements = body.get("requirements")
    typed_edges = body.get("typed_edges")

    if not isinstance(fp, dict) or not fp.get("rooms"):
        return jsonify({"error": "missing or invalid 'fp' (must have rooms)"}), 400
    if not isinstance(boundary, list) or len(boundary) < 3:
        return jsonify({"error": "boundary must be a list of at least 3 [x, y] points"}), 400
    if not entrance_point:
        return jsonify({"error": "missing entrance_point"}), 400

    try:
        resolved_types = default_edge_types(boundary, entrance_point)
        for e in typed_edges or []:
            i = e.get("edge_index")
            if i is not None and 0 <= i < len(boundary) and e.get("type"):
                resolved_types[i] = e["type"]
        topo = topological_fitness(
            fp,
            target_boundary=boundary,
            target_edge_types=resolved_types,
            entrance_point=entrance_point,
            requirements=requirements,
        )
        # topology checks only: fp's polygons are not generated geometry yet
        result = run_sensors(fp, topo["room_edges"], requirements, target_boundary=boundary,
                             layer="topology")
    except Exception as exc:
        logger.exception("topo_check failed")
        return jsonify({"error": str(exc)}), 500

    # room_edges + node_pos are returned too so a caller re-checking after an
    # edit can redraw the topology graph (nodes in-boundary + boundary connectors)
    # against the recomputed alignment.
    return jsonify({"status": "ok", "room_edges": topo["room_edges"],
                    "node_pos": topo.get("node_pos", {}), **result})


# ── /generate + /moves/propose: shared Spec/generate/sensors pipeline ────────

def _generate_plan(fp, boundary, entrance_point, typed_edges=None, requirements=None,
                    swap=None, mm_per_unit=None, area_lift=True, core_block=True, core_placement=False, connections=None, precedence=None,
                    node_pos=None, expand_nodes=None, source_grid=False,
                    realiser=None, t_override=None):
    """
    Build the Spec from `fp`, thread boundary_demands, apply an optional swap and
    optional SetConnection edits, run the Stage-0 generator, re-derive room_edges
    on the generated geometry, and score the sensor registry. /generate and
    /moves/propose both call this — the one Spec -> generate -> sensors pipeline,
    so the two routes cannot drift (ARCHITECTURE.md: server.py is wiring only).

    connections : optional [{u, v, type}], type in wall|door|open. Each is applied
    with SetConnectionMove().apply(spec, edit) — after boundary_demands and after
    swap, before generate(spec) (moves.py: "a move edits only the Spec").

    realiser : "grid" or "relative"; else env REALISER, else "relative" (2026-11-18). "relative":
    expand_nodes defaults to True, walls are attached right after fit (spec_walls), `t_override`
    ({wall id: t}) and node-level `node_pos` are applied, and the relative realiser runs.
    Precedence edits are written to the Spec but the relative realiser ignores them (warning).
    "grid" is the generator's own realiser, unchanged.

    Returns {spec, plan, resolved_types, room_edges, sensors, connections_applied, realiser, warnings}.
    Raises ValueError for an invalid connection type or realiser — the caller maps this to 400.
    """
    realiser = realiser or os.environ.get("REALISER") or "relative"
    if realiser not in ("grid", "relative"):
        raise ValueError(f"realiser must be 'grid' or 'relative', got {realiser!r}")
    from packages.floorplan_core.generate import (
        generate, reassign, SCALE as _PLAN_SCALE,
    )
    from packages.floorplan_core.spec import build_options, describe, fit
    from packages.floorplan_core.topo_signature import exact_room_edges, map_rooms_to_target
    from packages.floorplan_core.topo_sensors import run_sensors as _run_sensors
    from packages.floorplan_core.moves import SetConnectionMove, _TYPE_TO_CONNECTION

    # Node-level generation (2026-11-03): expand the plan so every node of its
    # node graph is a room (circulation arms as Hallway, open to the living
    # primary; doors on the node they open onto). Request flag wins, else env
    # NODE_GENERATE (default "0" = off). An already expanded plan passes through.
    if expand_nodes is None:
        expand_nodes = (True if realiser == "relative"
                        else os.environ.get("NODE_GENERATE", "0") == "1")
    if expand_nodes and not fp.get("node_graph_expanded"):
        from packages.floorplan_core.node_graph import build_node_graph, expand_plan
        fp = expand_plan(fp, build_node_graph(fp))
        node_pos = None   # node positions are re-derived for the expanded rooms
    moved_pos = node_pos  # relative: applied to the Spec after the fit

    # The frontend does not send mm_per_unit; without it the solver drops every
    # min_edge to 0. Default to the plan scale (boundary units -> mm).
    if not mm_per_unit:
        mm_per_unit = float(_PLAN_SCALE)
    # Resolve boundary edge types the same way /retrieve and /topo_check do,
    # then compute the topology layer so node_pos (and room_edges for the
    # drawn connectors) match the placement the graph is drawn from.
    resolved_types = default_edge_types(boundary, entrance_point)
    for e in typed_edges or []:
        i = e.get("edge_index")
        if i is not None and 0 <= i < len(boundary) and e.get("type"):
            resolved_types[i] = e["type"]
    topo = topological_fitness(
        fp, target_boundary=boundary, target_edge_types=resolved_types,
        entrance_point=entrance_point, requirements=requirements,
    )
    # Score against the DRAWN entrance (target frame), not the source plan's
    # entrance (source frame): the generated geometry sits in the drawn
    # boundary, so entry-room detection must use where the user put the door.
    drawn_entrance = ([entrance_point[0], entrance_point[1],
                       entrance_point[0], entrance_point[1]]
                      if entrance_point else fp.get("entrance"))
    # describe: the retrieved plan as a Spec. fit: replace the given fields with the
    # input, re-derive pos and boundary_demands from the topology layer.
    spec = fit(
        describe(fp), boundary, edge_types=resolved_types, entrance=drawn_entrance,
        mm_per_unit=mm_per_unit,
        node_pos=(topo.get("node_pos", {}) if realiser == "relative"
                  else node_pos or topo.get("node_pos", {})),
        topo=topo,
    )
    source_rooms = map_rooms_to_target(fp, boundary, entrance_point, topo.get("mirror", False))
    if realiser == "relative":
        # walls straight after fit: t is measured at the fitted (topology) node positions
        from packages.floorplan_core.spec_walls import prepare_relative
        spec = prepare_relative(spec, source_rooms, boundary, t_override, moved_pos)
    # Generator switches: step-0 core placement (False/None/""/"off" -> off;
    # True/"greedy" -> greedy place_cores; "cpsat"/"cpsat_dim" -> CP-SAT, passed
    # through as-is), step-3 core block and min_area lift toggles, and cpsat_dim's
    # source arrangement — the retrieved plan's rooms mapped into the target frame
    # by the SAME display transform node_pos uses (topo["mirror"]).
    options = build_options(
        core_placement=core_placement, core_block=core_block, area_lift=area_lift,
        source_rooms=source_rooms, source_grid=source_grid,
        **({"realiser": "relative"} if realiser == "relative" else {}),
    )
    if swap and len(swap) == 2:
        # The retrieved graph selects rooms; an expanded plan's ids are nodes.
        if fp.get("node_graph_expanded"):
            from packages.floorplan_core.node_graph import anchor_node
            swap = [anchor_node(fp, s) for s in swap]
        spec = reassign(spec, swap[0], swap[1])

    # Stage-2: apply the session's connection edits (SetConnection) to the Spec —
    # after boundary_demands and the swap, before generate() realises it.
    connections_applied = []
    for edit in connections or []:
        etype = edit.get("type")
        if etype not in _TYPE_TO_CONNECTION:
            raise ValueError(f"invalid connection type {etype!r} (must be wall|door|open)")
        move_edit = {"move": "SetConnection", "u": edit.get("u"), "v": edit.get("v"), "type": etype}
        spec = SetConnectionMove().apply(spec, move_edit)
        connections_applied.append(move_edit)
    # Stage-2: the session's SetPrecedence edits ([{winner, loser}]), in order —
    # generate() step 2c realises them.
    from packages.floorplan_core.moves import SetPrecedenceMove
    warnings = []
    if realiser == "relative" and precedence:
        warnings.append("precedence ignored by relative realiser")
    for edit in precedence or []:
        if not edit.get("winner") or not edit.get("loser"):
            raise ValueError("precedence edit needs winner and loser")
        move_edit = {"move": "SetPrecedence", "winner": edit["winner"], "loser": edit["loser"]}
        spec = SetPrecedenceMove().apply(spec, move_edit)
        connections_applied.append(move_edit)

    plan = generate(spec, options)
    # Re-derive room↔boundary from the GENERATED geometry. The solver re-tiles
    # the boundary, so the source's room_edges are stale (a room drawn off an
    # edge still carried the source contact — the LR→west phantom). Polygons are
    # in target space, so read the contacts exactly off the shared walls.
    gen_room_edges = exact_room_edges(plan, boundary, resolved_types)
    # Stage-1: score the generated geometry with the sensor registry, using the
    # freshly re-derived room_edges so daylight/capacity judge the realised frontage.
    sensors = _run_sensors(plan, gen_room_edges,
                           requirements=requirements, target_boundary=boundary,
                           spec=spec, layer="geometry")
    return {
        "spec": spec, "options": options, "plan": plan, "resolved_types": resolved_types,
        "room_edges": gen_room_edges, "sensors": sensors,
        "connections_applied": connections_applied,
        "realiser": realiser, "warnings": warnings,
    }


def _parse_generate_body(body):
    """Shared request-field extraction + validation for /generate and
    /moves/propose (identical bodies). Returns (fp, boundary, entrance_point,
    typed_edges, requirements, swap, mm_per_unit, area_lift, core_block, core_placement, connections, precedence, node_pos,
    realiser, t_override) or (None, error_response) on a validation failure."""
    fp = body.get("fp")
    boundary = body.get("boundary")
    entrance_point = body.get("entrance_point")
    typed_edges = body.get("typed_edges")
    requirements = body.get("requirements")
    swap = body.get("swap")
    mm_per_unit = body.get("mm_per_unit")
    area_lift = body.get("area_lift", True)
    core_block = body.get("core_block", True)
    core_placement = body.get("core_placement", False)
    connections = body.get("connections")
    precedence = body.get("precedence")
    node_pos = body.get("node_pos")
    realiser = body.get("realiser") or None
    t_override = body.get("t_override")

    if realiser is not None and realiser not in ("grid", "relative"):
        return None, (jsonify({"error": "realiser must be 'grid' or 'relative'"}), 400)
    if t_override is not None and not isinstance(t_override, dict):
        return None, (jsonify({"error": "t_override must be an object {wall id: t}"}), 400)
    if not isinstance(fp, dict) or not fp.get("rooms"):
        return None, (jsonify({"error": "missing or invalid 'fp' (must have rooms)"}), 400)
    if not isinstance(boundary, list) or len(boundary) < 3:
        return None, (jsonify({"error": "boundary must be a list of at least 3 [x, y] points"}), 400)
    if not entrance_point:
        return None, (jsonify({"error": "missing entrance_point"}), 400)

    return (fp, boundary, entrance_point, typed_edges, requirements, swap,
            mm_per_unit, area_lift, core_block, core_placement, connections, precedence, node_pos,
            realiser, t_override), None


# ── /generate endpoint (Stage 0 — node-driven geometric solver) ───────────────

@app.route("/generate", methods=["POST"])
def generate_route():
    """
    Stage 0 of the agent harness (docs/agent-harness-build-plan.md): realise room
    geometry from the GRAPH — node positions + boundary — via the node-driven
    solver (packages.floorplan_core.generate), not from the source plan's bboxes.

    Node positions come from the topology layer (topological_fitness, the same
    placement the topology graph is drawn from), so the generated rooms sit on the
    same nodes the Observe/Act loop manipulates. Pass `swap: [id_a, id_b]` to edit
    the Spec's node assignment and re-derive geometry through the seam — the
    Stage-0 proof that the agent writes a Spec and the Generator realises it.

    Request body (JSON):
        fp             : plan dict ('rooms', 'edges', 'entrance')
        boundary       : [[x, y], ...] target boundary polygon
        entrance_point : [x, y] target entrance point, same space as boundary
        typed_edges    : optional target [{edge_index, type}] (defaulted like /retrieve)
        requirements   : optional {bedrooms, bathrooms}
        swap           : optional [id_a, id_b] — reassign two rooms' nodes
        mm_per_unit    : optional float — boundary-units -> mm (enables min-size);
                         defaults to the plan SCALE when omitted
        area_lift      : optional bool — step-3 min_area lift (default true)
        core_block     : optional bool — step-3 min_edge on a per-room core block (default true)
        core_placement : optional False|True|"greedy"|"cpsat" — step-0 core
                         placement, moves nodes (default false; True/"greedy"
                         is the original greedy pass, "cpsat" the CP-SAT solver)
        connections    : optional [{u, v, type}], type in wall|door|open — Stage-2
                         SetConnection edits applied to the Spec before generate()

    Response (JSON): {status, rooms, edges, node_pos, room_edges, spec_nodes,
    feasible, report} — report.debug_steps carries the per-stage snapshot for the
    visual test; report.connections_applied lists the connection edits that were
    written into this generation.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    parsed, err = _parse_generate_body(body)
    if err:
        return err
    (fp, boundary, entrance_point, typed_edges, requirements, swap,
     mm_per_unit, area_lift, core_block, core_placement, connections, precedence, node_pos,
     realiser, t_override) = parsed

    try:
        gen = _generate_plan(
            fp, boundary, entrance_point, typed_edges=typed_edges,
            requirements=requirements, swap=swap, mm_per_unit=mm_per_unit,
            area_lift=area_lift, core_block=core_block, core_placement=core_placement, connections=connections, precedence=precedence, node_pos=node_pos,
            expand_nodes=body.get("expand_nodes"), source_grid=body.get("source_grid") or False,
            realiser=realiser, t_override=t_override,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("generate failed")
        return jsonify({"error": str(exc)}), 500

    plan, spec = gen["plan"], gen["spec"]
    report = plan["report"]
    report["connections_applied"] = gen["connections_applied"]
    report["realiser"] = gen["realiser"]
    if gen["warnings"]:
        report["warnings"] = gen["warnings"]

    return jsonify({
        "status": "ok",
        "rooms": plan["rooms"],
        "edges": plan.get("edges", []),
        "node_pos": plan.get("node_pos", {}),
        "doors": plan.get("doors", []),
        "door_syms": plan.get("door_syms", []),
        "windows": plan.get("windows", []),
        "frame": plan.get("frame"),
        "room_edges": gen["room_edges"],
        "spec_nodes": spec["nodes"],
        "feasible": plan["feasible"],
        "report": report,
        "sensors": gen["sensors"],
    })


# ── /graph_tools (2026-11-18): edit the Spec at the graph placement stage ─────

@app.route("/graph_tools/schema", methods=["GET"])
def graph_tools_schema_route():
    """Tool schemas for an LLM agent: {tools: [{name, description, params}]}."""
    from packages.floorplan_core import graph_tools
    return jsonify({"tools": graph_tools.schemas()})


def _graph_base_inputs(body):
    """Request body -> (base_inputs for graph_tools.run_steps, None) or (None, error response).
    Shared by /graph_tools/run and /placement_agent/run. The relative realiser only."""
    parsed, err = _parse_generate_body(body)
    if err:
        return None, err
    (fp, boundary, entrance_point, typed_edges, requirements, swap,
     mm_per_unit, area_lift, core_block, _core_placement, connections, precedence, node_pos,
     realiser, t_override) = parsed
    if realiser == "grid":
        return None, (jsonify({"error": "graph tools run on the relative realiser"}), 400)
    return {
        "fp": fp, "boundary": boundary, "entrance_point": entrance_point,
        "typed_edges": typed_edges, "requirements": requirements, "swap": swap,
        "mm_per_unit": mm_per_unit, "area_lift": area_lift, "core_block": core_block,
        "connections": connections, "precedence": precedence, "node_pos": node_pos,
        "t_override": t_override, "expand_nodes": body.get("expand_nodes"),
    }, None


@app.route("/graph_tools/run", methods=["POST"])
def graph_tools_run_route():
    """
    Body: the /generate body plus `steps`: [{tool, params}]. The relative realiser is used
    (realiser "grid" is refused). Builds the Spec as _generate_plan does, applies the steps in
    order (packages.floorplan_core.graph_tools), realises after each. A rejected step stops the
    run; it is in `log` with its reason (HTTP 200).
    Response: the /generate shape (status, rooms, edges, node_pos, doors, windows, frame,
    room_edges, spec_nodes, feasible, report, sensors) plus observation, log, initial, stopped_at.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400
    base, err = _graph_base_inputs(body)
    if err:
        return err
    steps = body.get("steps") or []
    if not isinstance(steps, list):
        return jsonify({"error": "steps must be a list of {tool, params}"}), 400
    from packages.floorplan_core import graph_tools
    try:
        out = graph_tools.run_steps(base, steps)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("graph_tools/run failed")
        return jsonify({"error": str(exc)}), 500
    plan, spec = out["plan"], out["spec"]
    report = plan["report"]
    report["connections_applied"] = out["connections_applied"]
    report["realiser"] = "relative"
    if out["warnings"]:
        report["warnings"] = out["warnings"]
    return jsonify({
        "status": "ok",
        "rooms": plan["rooms"],
        "edges": plan.get("edges", []),
        "node_pos": plan.get("node_pos", {}),
        "doors": plan.get("doors", []),
        "door_syms": plan.get("door_syms", []),
        "windows": plan.get("windows", []),
        "frame": plan.get("frame"),
        "room_edges": out["room_edges"],
        "spec_nodes": spec["nodes"],
        "feasible": plan["feasible"],
        "report": report,
        "sensors": out["sensors"],
        "observation": out["observation"],
        "log": out["log"],
        "initial": out["initial"],
        "stopped_at": out["stopped_at"],
    })



# ── /placement_agent/run (C7, 2026-11-20): run the placement agent from the app ─
# Wiring only. The loop is packages.floorplan_core.placement_agent; the CLI runner and the
# Anthropic adapter are tools/run_placement_agent.py. No `api` mode in the app.

PLACEMENT_AGENT_MODES = ("replay", "cli", "local")
PLACEMENT_AGENT_OUT = Path(__file__).resolve().parents[2] / "data" / "outputs" / "agent"
PLACEMENT_CLI_MODEL = "claude-sonnet-5-5"
PLACEMENT_CLI_TIMEOUT_S = 300
PLACEMENT_LOCAL_URL = "http://localhost:11434"
PLACEMENT_LOCAL_MODEL = "qwen3.8:27b"


def _placement_tools_module():
    """tools/run_placement_agent.py as a module (the CLI runner and the Anthropic adapter)."""
    import sys
    tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import run_placement_agent
    return run_placement_agent


def _placement_turns(tr):
    out = []
    for t in tr.get("turns") or []:
        for call, res in zip(t.get("tool_calls") or [], t.get("results") or []):
            out.append({"tool": call.get("name"), "params": call.get("input"),
                        "why": call.get("why"), "accepted": res.get("accepted"),
                        "summary": res.get("summary")})
    return out


def _placement_response(tr, base, wall_s, replayed=None):
    from packages.floorplan_core import graph_tools
    from packages.floorplan_core import placement_agent
    rule = tr.get("rule") or {}
    before = rule.get("sensors_before")
    if before is None:
        before = placement_agent._summary(graph_tools.run_steps(base, [])["sensors"])
    return {
        "status": tr.get("status"), "reason": tr.get("reason"),
        "steps": tr.get("steps") or [], "n_rule_steps": tr.get("n_rule_steps", 0),
        "turns": _placement_turns(tr),
        "sensors_before": before,
        "final_sensors": replayed if replayed is not None else tr.get("final_sensors"),
        "checks_fixed": tr.get("checks_fixed") or [], "checks_broken": tr.get("checks_broken") or [],
        "claimed_solved_false": bool(tr.get("claimed_solved_false")),
        "reverted": bool(tr.get("reverted")),
        "transcript_path": tr.get("transcript_path"), "wall_s": round(wall_s, 2),
        "search": tr.get("search"),
    }


@app.route("/placement_agent/run", methods=["POST"])
def placement_agent_run_route():
    """
    Body: the /graph_tools/run body (fp, boundary, entrance_point, typed_edges, requirements,
    expand_nodes, ...; `steps` is ignored) plus `mode`: "replay" | "cli" | "local" and, for
    replay, `transcript` (a transcript dict or a file name under data/outputs/agent/).
    `use_search` (default true): a search between the rule and the model; a passing candidate
    ends the run as status "solved_by_search" with no model call. false turns it off.
    replay: returns the transcript's steps; no model call. cli: `claude -p` through the MCP
    server (subscription; 300 s). local: Ollama, qwen3.8:27b. cli and local write a transcript
    with case name "app".
    Response: {status, reason, steps (rule steps first), n_rule_steps, turns [{tool, params,
    why, accepted, summary}], sensors_before, final_sensors, checks_fixed, checks_broken,
    claimed_solved_false, reverted, transcript_path, wall_s, search {evaluated, wall_s,
    exhausted, top} or null}. A CLI or Ollama failure gives
    HTTP 200 with status "model_error" and the error text in `reason`.
    """
    import json as _json
    import time as _time
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400
    mode = body.get("mode")
    if mode not in PLACEMENT_AGENT_MODES:
        return jsonify({"error": f"mode must be one of {list(PLACEMENT_AGENT_MODES)}"}), 400
    base, err = _graph_base_inputs(body)
    if err:
        return err
    from packages.floorplan_core import placement_agent
    use_search = body.get("use_search") is not False
    t0 = _time.perf_counter()
    if mode == "replay":
        tr = body.get("transcript")
        if isinstance(tr, str):
            f = PLACEMENT_AGENT_OUT / Path(tr).name  # a name only: no path components
            if f.suffix != ".json" or not f.is_file():
                return jsonify({"error": f"transcript not found: {Path(tr).name}"}), 400
            tr = _json.loads(f.read_text())
        if not isinstance(tr, dict) or not isinstance(tr.get("steps"), list):
            return jsonify({"error": "replay needs `transcript`: a transcript object or file name"}), 400
        try:
            replayed = placement_agent.replay(base, tr)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            logger.exception("placement_agent replay failed")
            return jsonify({"error": str(exc)}), 500
        return jsonify(_placement_response(tr, base, _time.perf_counter() - t0, replayed))

    def model_error(text):
        return jsonify({
            "status": "model_error", "reason": text, "steps": [], "n_rule_steps": 0, "turns": [],
            "sensors_before": None, "final_sensors": None, "checks_fixed": [],
            "checks_broken": [], "claimed_solved_false": False, "reverted": False,
            "transcript_path": None, "wall_s": round(_time.perf_counter() - t0, 2)})

    try:
        R = _placement_tools_module()
        if mode == "cli":
            from types import SimpleNamespace
            a = SimpleNamespace(model=PLACEMENT_CLI_MODEL, no_image=False, no_rule=False,
                                no_search=not use_search)
            r = R.run_cli("app", base, a, PLACEMENT_AGENT_OUT, timeout_s=PLACEMENT_CLI_TIMEOUT_S)
            tr = r["tr"]
        else:
            import anthropic
            client = anthropic.Anthropic(base_url=PLACEMENT_LOCAL_URL, api_key="local", timeout=900)
            model = R.AnthropicModel(PLACEMENT_LOCAL_MODEL, 16000, client=client)
            tr = placement_agent.run(base, model, case="app", out_dir=PLACEMENT_AGENT_OUT,
                                     model_name=PLACEMENT_LOCAL_MODEL, use_search=use_search)
    except Exception as exc:  # noqa: BLE001 - CLI or Ollama failure: status, not a 500
        logger.exception("placement_agent/run failed (%s)", mode)
        return model_error(f"{type(exc).__name__}: {exc}")
    return jsonify(_placement_response(tr, base, _time.perf_counter() - t0))


# ── /relative_grid endpoint (test view, 2026-11-17) ───────────────────────────

@app.route("/relative_grid", methods=["POST"])
def relative_grid_route():
    """
    Relative-grid test view (ARCHITECTURE.md "Grid test tab"). Same body as /generate;
    builds the Spec and `source_rooms` the way _generate_plan does, then returns
    relative_grid.build_relative_grid over the Spec's nodes and adjacencies.
    Body adds `expand_nodes` (default true): expand the plan to its node graph first.
    Response: {status, nodes, lines, pairs, boundary, extent, rooms, edges, expand_nodes}
    where `rooms` = [{id, label, polygon}] are the source room polygons in the target
    frame. Nothing is generated; no existing route is touched.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400
    parsed, err = _parse_generate_body(body)
    if err:
        return err
    fp, boundary, entrance_point, typed_edges, requirements = parsed[:5]
    mm_per_unit = parsed[6]
    try:
        from packages.floorplan_core.generate import SCALE as _PLAN_SCALE
        from packages.floorplan_core.spec import describe, fit
        from packages.floorplan_core.topo_signature import map_rooms_to_target
        from packages.floorplan_core.relative_grid import build_relative_grid
        boundary = [[p[0], p[1]] for p in boundary]
        # expand_nodes (default true): node-level graph, as _generate_plan with expand_nodes on.
        expand = body.get("expand_nodes")
        expand = True if expand is None else bool(expand)
        node_pos_in = body.get("node_pos")
        if expand and not fp.get("node_graph_expanded"):
            from packages.floorplan_core.node_graph import build_node_graph, expand_plan
            fp = expand_plan(fp, build_node_graph(fp))
            node_pos_in = None
        resolved_types = default_edge_types(boundary, entrance_point)
        for e in typed_edges or []:
            i = e.get("edge_index")
            if i is not None and 0 <= i < len(boundary) and e.get("type"):
                resolved_types[i] = e["type"]
        topo = topological_fitness(
            fp, target_boundary=boundary, target_edge_types=resolved_types,
            entrance_point=entrance_point, requirements=requirements)
        drawn_entrance = [entrance_point[0], entrance_point[1], entrance_point[0], entrance_point[1]]
        spec = fit(describe(fp), boundary, edge_types=resolved_types, entrance=drawn_entrance,
                   mm_per_unit=mm_per_unit or float(_PLAN_SCALE),
                   node_pos=node_pos_in or topo.get("node_pos", {}), topo=topo)
        source_rooms = map_rooms_to_target(fp, boundary, entrance_point, topo.get("mirror", False))
        rg = build_relative_grid(spec["nodes"], source_rooms, spec["adjacencies"], boundary)
    except Exception as exc:
        logger.exception("relative_grid failed")
        return jsonify({"error": str(exc)}), 500
    labels = {str(n["id"]): n.get("label") for n in spec["nodes"]}
    rooms = [{"id": k, "label": labels.get(k), "polygon": v} for k, v in source_rooms.items()]
    return jsonify({"status": "ok", **rg, "rooms": rooms, "edges": spec["adjacencies"],
                    "expand_nodes": expand})


@app.route("/relative_grid/generate", methods=["POST"])
def relative_grid_generate_route():
    """
    Phase A2 (ARCHITECTURE.md "Grid test tab"). Body: as /relative_grid plus `node_pos`
    ({node id: [x, y]}, node-level, the moved positions) and `mode` ("line" | "pair").
    Builds the Spec, source_rooms and options as _generate_plan does (source_grid, expand_nodes,
    area_lift, core_block on; core_placement off), builds the relative grid, places the lines for
    the moved nodes, remaps source_rooms through the line map, sets the Spec node positions to the
    moved ones, generates, scores the sensors, and checks where the generated walls landed.
    Response: {status, rooms, feasible, report, sensors, landing, remap, warnings, placed}.
    status "remap_error" (HTTP 200) with rooms null when the placed lines invert order.
    A copy of _generate_plan's steps; _generate_plan itself is untouched.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400
    parsed, err = _parse_generate_body(body)
    if err:
        return err
    fp, boundary, entrance_point, typed_edges, requirements = parsed[:5]
    mm_per_unit = parsed[6]
    mode = body.get("mode") or "line"
    if mode not in ("line", "pair"):
        return jsonify({"error": "mode must be 'line' or 'pair'"}), 400
    realiser = body.get("realiser") or "grid"
    if realiser not in ("grid", "relative"):
        return jsonify({"error": "realiser must be 'grid' or 'relative'"}), 400
    moved = {str(k): v for k, v in (body.get("node_pos") or {}).items()}
    t_override = {str(k): float(v) for k, v in (body.get("t_override") or {}).items()}
    try:
        from packages.floorplan_core.generate import generate, SCALE as _PLAN_SCALE
        from packages.floorplan_core.spec import build_options, describe, fit
        from packages.floorplan_core.topo_signature import exact_room_edges, map_rooms_to_target
        from packages.floorplan_core.topo_sensors import run_sensors as _run_sensors
        from packages.floorplan_core.relative_grid import (
            build_relative_grid, place_lines, remap_source_rooms, line_landing)
        boundary = [[p[0], p[1]] for p in boundary]
        mm = float(mm_per_unit or _PLAN_SCALE)
        expand = body.get("expand_nodes")
        expand = True if expand is None else bool(expand)
        if expand and not fp.get("node_graph_expanded"):
            from packages.floorplan_core.node_graph import build_node_graph, expand_plan
            fp = expand_plan(fp, build_node_graph(fp))
        resolved_types = default_edge_types(boundary, entrance_point)
        for e in typed_edges or []:
            i = e.get("edge_index")
            if i is not None and 0 <= i < len(boundary) and e.get("type"):
                resolved_types[i] = e["type"]
        topo = topological_fitness(
            fp, target_boundary=boundary, target_edge_types=resolved_types,
            entrance_point=entrance_point, requirements=requirements)
        drawn_entrance = [entrance_point[0], entrance_point[1], entrance_point[0], entrance_point[1]]
        spec = fit(describe(fp), boundary, edge_types=resolved_types, entrance=drawn_entrance,
                   mm_per_unit=mm, node_pos=topo.get("node_pos", {}), topo=topo)
        source_rooms = map_rooms_to_target(fp, boundary, entrance_point, topo.get("mirror", False))
        rg = build_relative_grid(spec["nodes"], source_rooms, spec["adjacencies"], boundary)
        placed = place_lines(rg, moved, mode, t_override)
        if realiser == "relative":
            # procedural realiser: walls on the Spec (t measured at the source node positions),
            # then the moved node positions and the t overrides; no remap, no solve
            from packages.floorplan_core.spec_walls import prepare_relative
            spec = prepare_relative(spec, source_rooms, boundary, t_override, moved)
            remap = {"ok": True, "error": None, "moved": {"x": [], "y": []}}
            options = build_options(core_placement=False, core_block=True, area_lift=True,
                                    realiser="relative")
        else:
            new_rooms, remap = remap_source_rooms(rg, placed, source_rooms)
            if new_rooms is None:
                return jsonify({"status": "remap_error", "rooms": None, "remap": remap,
                                "warnings": placed["warnings"]})
            options = build_options(core_placement=False, core_block=True, area_lift=True,
                                    source_rooms=new_rooms, source_grid=True)
        if realiser != "relative":
            for n in spec["nodes"]:
                if str(n["id"]) in moved:
                    n["pos"] = [float(moved[str(n["id"])][0]), float(moved[str(n["id"])][1])]
        plan = generate(spec, options)
        gen_room_edges = exact_room_edges(plan, boundary, resolved_types)
        sensors = _run_sensors(plan, gen_room_edges, requirements=requirements,
                               target_boundary=boundary, spec=spec, layer="geometry")
        landing = line_landing(rg, placed, plan, tol_mm=50.0, mm_per_unit=mm)
    except Exception as exc:
        logger.exception("relative_grid/generate failed")
        return jsonify({"error": str(exc)}), 500
    labels = {str(n["id"]): n.get("label") for n in spec["nodes"]}
    rooms = [{"id": r["id"], "label": r.get("type") or labels.get(str(r["id"])), "polygon": r["polygon"]}
             for r in plan["rooms"]]
    rep = plan.get("report", {})
    contacts = rep.get("boundary_contacts") or {}
    recon = rep.get("edge_reconciliation") or {}
    return jsonify({
        "status": "ok", "realiser": realiser, "rooms": rooms, "feasible": plan.get("feasible"),
        "report": {"unmet": contacts.get("unmet", []),
                   "dropped_connections": recon.get("dropped_connections", []),
                   "dropped_rooms": rep.get("dropped_rooms", []),
                   "min_sizes_met": rep.get("min_sizes_met"), "coverage": rep.get("coverage")},
        "sensors": {"summary": sensors["summary"],
                    "failing": [{"sensor": c["sensor"], "kind": c["kind"],
                                 "failing_rooms": c.get("failing_rooms"), "detail": c.get("detail")}
                                for c in sensors["checks"] if not c["ok"]]},
        "landing": landing, "remap": remap, "warnings": placed["warnings"],
        "placed": {"lines": placed["lines"], "segments": placed["segments"]},
    })


@app.route("/relative_grid/sensors", methods=["POST"])
def relative_grid_sensors_route():
    """
    Live sensors on the grid test tab's cell regions (ARCHITECTURE.md "Grid test tab").
    Body: boundary, entrance_point, typed_edges, requirements, mm_per_unit (optional), expand_nodes
    (accepted, unused: the regions are already node-level), regions {node id: polygon}, adjacencies
    (the Spec's [{u, v, connection}]) and labels {node id: label}. Builds a plan in the generator's
    output shape (one room per node id, type = label, edges = adjacencies whose two regions share a
    wall, entrance = the drawn entrance) and runs run_sensors at layer "geometry" as _generate_plan
    does. Nodes are not merged into source rooms: /generate passes node-level rooms and
    check_min_room_size groups the "r_2/..." ids itself.
    Response: {status, summary, rooms: {node id: {ok, failing: [...], checks: [...]}}, missing}.
    Each check row: {sensor, kind, ok (for this room), margin, text}; `failing` = rows with ok false.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400
    boundary = body.get("boundary")
    entrance_point = body.get("entrance_point")
    regions = body.get("regions")
    if not boundary or not entrance_point or not isinstance(regions, dict):
        return jsonify({"error": "boundary, entrance_point and regions are required"}), 400
    try:
        import re
        from shapely.geometry import Polygon as _SPoly
        from packages.floorplan_core.generate import SCALE as _PLAN_SCALE
        from packages.floorplan_core.topo_signature import exact_room_edges
        from packages.floorplan_core.topo_sensors import run_sensors as _run_sensors
        boundary = [[p[0], p[1]] for p in boundary]
        mm = float(body.get("mm_per_unit") or _PLAN_SCALE)
        labels = {str(k): v for k, v in (body.get("labels") or {}).items()}
        polys = {str(k): [[float(q[0]), float(q[1])] for q in v]
                 for k, v in regions.items() if v and len(v) >= 3}
        shp = {k: _SPoly(v).buffer(0) for k, v in polys.items()}
        edges = []
        for e in body.get("adjacencies") or []:
            u, v = str(e.get("u")), str(e.get("v"))
            if u not in shp or v not in shp:
                continue
            if shp[u].boundary.intersection(shp[v].boundary).length <= 1e-7:
                continue                      # the regions no longer share a wall
            edges.append({"u": u, "v": v, "connection": e.get("connection")})
        rooms = [{"id": k, "polygon": polys[k], "type": labels.get(k) or "room"} for k in polys]
        ent = [entrance_point[0], entrance_point[1], entrance_point[0], entrance_point[1]]
        plan = {"rooms": rooms, "edges": edges, "entrance": ent, "node_pos": {}}
        resolved_types = default_edge_types(boundary, entrance_point)
        for e in body.get("typed_edges") or []:
            i = e.get("edge_index")
            if i is not None and 0 <= i < len(boundary) and e.get("type"):
                resolved_types[i] = e["type"]
        room_edges = exact_room_edges(plan, boundary, resolved_types)
        spec = {"mm_per_unit": mm, "boundary": boundary, "entrance": ent}
        res = _run_sensors(plan, room_edges, requirements=body.get("requirements"),
                           target_boundary=boundary, spec=spec, layer="geometry")
    except Exception as exc:
        logger.exception("relative_grid/sensors failed")
        return jsonify({"error": str(exc)}), 500

    def _text(c, rid):
        """The parts of a check's detail that name this room; the whole detail when none does."""
        pat = re.compile(r"(?<![\w/])" + re.escape(rid) + r"(?![\w/])")
        parts = [p.strip() for p in re.split(r"; | · ", c.get("detail") or "") if pat.search(p)]
        return "; ".join(parts) if parts else (c.get("detail") or "")

    out = {}
    for rid in polys:
        rows = []
        for c in res["checks"]:
            bad = rid in [str(x) for x in (c.get("failing_rooms") or [])]
            rows.append({"sensor": c["sensor"], "kind": c["kind"], "ok": not bad,
                         "margin": c.get("margin"), "text": _text(c, rid) if bad else (c.get("detail") or "")})
        fails = [r for r in rows if not r["ok"]]
        out[rid] = {"ok": not fails, "failing": fails, "checks": rows}
    return jsonify({"status": "ok", "summary": res["summary"], "rooms": out,
                    "global_failing": [{"sensor": c["sensor"], "kind": c["kind"], "margin": c.get("margin"),
                                        "detail": c.get("detail"), "failing_rooms": c.get("failing_rooms")}
                                       for c in res["checks"] if not c["ok"]],
                    "edges_kept": len(edges)})


# ── /moves/propose endpoint (Stage 2 — the Act layer) ─────────────────────────

@app.route("/moves/propose", methods=["POST"])
def moves_propose_route():
    """
    Stage 2 of the agent harness (packages.floorplan_core.moves): build the Spec
    and run generate() exactly as /generate does (via _generate_plan), then run
    every applicable Move in MOVES — today, SetConnection — and return its
    candidate edits ranked with their predicted sensor effect.

    Request body (JSON): identical to /generate, including `connections` — the
    session's current connection edits, applied before moves are proposed so a
    candidate is proposed against where the plan actually stands.

    Response (JSON): {candidates: [{edit, predicted, delta}, ...], sensors}.
        edit      : the move's own edit dict, e.g. {move, u, v, type, reason}
        predicted : {summary, failing} — failing maps sensor -> failing_rooms for
                    every sensor predict_effect leaves failing
        delta     : [{sensor, before_ok, after_ok, cleared}] — one entry per
                    sensor whose ok flips; cleared is true when it flips false->true
        sensors   : the current (pre-candidate) sensor result, run_sensors' own
                    {summary, checks} shape
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON body"}), 400

    parsed, err = _parse_generate_body(body)
    if err:
        return err
    (fp, boundary, entrance_point, typed_edges, requirements, swap,
     mm_per_unit, area_lift, core_block, core_placement, connections, precedence, node_pos,
     realiser, t_override) = parsed

    try:
        gen = _generate_plan(
            fp, boundary, entrance_point, typed_edges=typed_edges,
            requirements=requirements, swap=swap, mm_per_unit=mm_per_unit,
            area_lift=area_lift, core_block=core_block, core_placement=core_placement, connections=connections, precedence=precedence, node_pos=node_pos,
            expand_nodes=body.get("expand_nodes"), source_grid=body.get("source_grid") or False,
            realiser=realiser, t_override=t_override,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("moves/propose: generate failed")
        return jsonify({"error": str(exc)}), 500

    plan, spec, sensors = gen["plan"], gen["spec"], gen["sensors"]
    ctx_inputs = {"room_edges": gen["room_edges"], "requirements": requirements,
                  "target_boundary": boundary, "spec": spec,
                  "options": gen["options"], "resolved_types": gen["resolved_types"]}
    cur_checks = {c["sensor"]: c for c in sensors.get("checks", [])}

    try:
        from packages.floorplan_core.moves import MOVES

        candidates = []
        for move in MOVES:
            if not move.applicable(plan, sensors):
                continue
            for edit in move.propose(plan, sensors, ctx_inputs):
                predicted = move.predict_effect(plan, edit, ctx_inputs)
                pred_checks = {c["sensor"]: c for c in predicted.get("checks", [])}
                delta = []
                for name, cur in cur_checks.items():
                    pred = pred_checks.get(name)
                    if pred is None:
                        continue
                    # per-room change too: a move that fixes one of two failing
                    # rooms leaves the sensor failing but is still progress
                    before = {str(r) for r in cur.get("failing_rooms") or []}
                    after = {str(r) for r in pred.get("failing_rooms") or []}
                    if bool(cur["ok"]) != bool(pred["ok"]) or before != after:
                        delta.append({"sensor": name, "before_ok": cur["ok"],
                                     "after_ok": pred["ok"],
                                     "cleared": (not cur["ok"]) and pred["ok"],
                                     "rooms_fixed": sorted(before - after),
                                     "rooms_broken": sorted(after - before)})
                candidates.append({
                    "edit": edit,
                    "realised": predicted.get("realised", True),
                    "predicted": {
                        "summary": predicted.get("summary", {}),
                        "failing": {c["sensor"]: c["failing_rooms"]
                                   for c in predicted.get("checks", []) if not c["ok"]},
                    },
                    "delta": delta,
                })
    except Exception as exc:
        logger.exception("moves/propose: move evaluation failed")
        return jsonify({"error": str(exc)}), 500
    # one list across moves, best predicted outcome first (stable: each move's own
    # order breaks ties) — SetPrecedence rollouts can lose sensors, so rank them
    candidates.sort(key=lambda c: -(c["predicted"]["summary"].get("passed") or 0))

    return jsonify({"candidates": candidates, "sensors": sensors})


# ── RPlan load + rectangle decomposition (harness view) ──────────────────────

_RPLAN_IDS_CACHE = None


def _rplan_ids():
    """Cached sorted list of plan ids present in RPLAN_DATASET_DIR."""
    global _RPLAN_IDS_CACHE
    if _RPLAN_IDS_CACHE is None:
        ids = []
        if RPLAN_DATASET_DIR.is_dir():
            for f in RPLAN_DATASET_DIR.iterdir():
                if f.suffix == ".json" and f.stem.isdigit():
                    ids.append(int(f.stem))
        _RPLAN_IDS_CACHE = sorted(ids)
    return _RPLAN_IDS_CACHE


def _read_rplan(plan_id):
    """Return the plan dict for plan_id, or None if the file is absent."""
    import json as _json
    path = RPLAN_DATASET_DIR / f"{int(plan_id)}.json"
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return _json.load(fh)


@app.route("/rplan/random")
def rplan_random():
    import random
    ids = _rplan_ids()
    if not ids:
        return jsonify({"error": "no RPlan plans found"}), 404
    plan = _read_rplan(random.choice(ids))
    if plan is None:
        return jsonify({"error": "plan file vanished"}), 404
    return jsonify(plan)


@app.route("/rplan/<int:plan_id>")
def rplan_get(plan_id):
    plan = _read_rplan(plan_id)
    if plan is None:
        return jsonify({"error": f"plan {plan_id} not found"}), 404
    return jsonify(plan)


# ── floor plate library (HTTP only; logic in packages/floor_plate_design/library.py) ──

def _plate_call(fn, *args, ok=200):
    try:
        return jsonify(fn(*args)), ok
    except plate_library.PlateValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except plate_library.PlateNotFoundError:
        return jsonify({"error": f"floor plate '{args[0]}' not found"}), 404
    except plate_library.LibraryFileError as exc:
        logger.exception("floor plate library unreadable")
        return jsonify({"error": str(exc)}), 500


@app.route("/floor_plates", methods=["GET"])
def floor_plates_list():
    return _plate_call(plate_library.list_plates)


@app.route("/floor_plates", methods=["POST"])
def floor_plates_create():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "invalid JSON body"}), 400
    return _plate_call(plate_library.create_plate, body, ok=201)


@app.route("/floor_plates/<plate_id>", methods=["PUT"])
def floor_plates_update(plate_id):
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "invalid JSON body"}), 400
    return _plate_call(plate_library.update_plate, plate_id, body)


@app.route("/floor_plates/<plate_id>", methods=["DELETE"])
def floor_plates_delete(plate_id):
    return _plate_call(lambda pid: (plate_library.delete_plate(pid), {"deleted": pid})[1], plate_id)


def _assemble_from_body(body):
    """Shared by /assemble_floor_plate and /compose_plate. Body: plate_id or boundary_m, mix,
    optional street_edges, north_deg. Returns (assembler result, None) or (None, error response)."""
    from packages.floor_plate_design.assembler import assemble_plate
    if not isinstance(body, dict):
        return None, (jsonify({"error": "invalid JSON body"}), 400)
    mix = body.get("mix")
    if not isinstance(mix, dict):
        return None, (jsonify({"error": "mix must be an object of weights"}), 400)
    street = body.get("street_edges")
    north = body.get("north_deg")
    boundary = body.get("boundary_m")
    plate_id = body.get("plate_id")
    if plate_id is not None:
        try:
            plate = plate_library.get_plate(plate_id)
        except plate_library.PlateNotFoundError:
            return None, (jsonify({"error": f"floor plate '{plate_id}' not found"}), 404)
        except plate_library.LibraryFileError as exc:
            return None, (jsonify({"error": str(exc)}), 500)
        boundary = plate["boundary_m"]
        if street is None:
            street = plate.get("street_edges", [])
        if north is None:
            north = plate.get("north_deg", 0)
    if not isinstance(boundary, list) or len(boundary) < 3 or not all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in p) for p in boundary):
        return None, (jsonify({"error": "plate_id or boundary_m ([[x, y], ...], metres) is required"}), 400)
    street = [] if street is None else street
    if not isinstance(street, list) or not all(isinstance(e, int) and not isinstance(e, bool) for e in street):
        return None, (jsonify({"error": "street_edges must be a list of integers"}), 400)
    if north is not None and (isinstance(north, bool) or not isinstance(north, (int, float))):
        return None, (jsonify({"error": "north_deg must be a number"}), 400)
    layout = body.get("layout", "rows")
    if layout not in ("rows", "circulation_first"):
        return None, (jsonify({"error": "layout must be 'rows' or 'circulation_first'"}), 400)
    try:
        return assemble_plate(boundary, mix, street, north or 0.0, layout=layout), None
    except ValueError as exc:
        return None, (jsonify({"error": str(exc)}), 400)


@app.route("/assemble_floor_plate", methods=["POST"])
def assemble_floor_plate():
    """Plate assembler (ARCHITECTURE.md, "Plate assembler"). Body: plate_id or boundary_m,
    mix {1B1b, 2B1b, 2B2b, 3B2b: weight}, optional street_edges. Always 200 for a result
    (status ok / infeasible / unsupported); 400 for a malformed body; 404 for an unknown plate_id."""
    result, err = _assemble_from_body(request.get_json(silent=True))
    return err if err else jsonify(result)


@app.route("/compose_plate", methods=["POST"])
def compose_plate_route():
    """Plate composition (ARCHITECTURE.md, "Plate composition"). Body: as /assemble_floor_plate,
    plus optional options (generator flags) and balcony (bool, retrieval requirement for every unit). Assembles, then for each unit retrieves (top 5),
    generates the top 3, scores them and keeps the one that realises best. A failing unit is marked failed; the others continue.
    Response: {status:"ok", record} (record = compose.to_record) or the assembler result when
    its status is not ok."""
    from packages.floor_plate_design import compose
    if INDEX_STORE is None:
        return jsonify({"error": "index not loaded"}), 503
    body = request.get_json(silent=True)
    asm, err = _assemble_from_body(body)
    if err:
        return err
    if asm.get("status") != "ok":
        return jsonify(asm)
    opts = body.get("options")
    if opts is not None and not isinstance(opts, dict):
        return jsonify({"error": "options must be an object"}), 400
    allowed = {k: v for k, v in (opts or {}).items() if k in compose.DEFAULT_OPTIONS}
    if allowed.get("realiser") not in (None, "grid", "relative"):
        return jsonify({"error": "options.realiser must be 'grid' or 'relative'"}), 400

    def retrieve(boundary, entrance, typed_edges, requirements, topn):
        node_graphs = _node_graphs() if os.environ.get("NODE_DAYLIGHT", "1") == "1" else None
        payload = run_retrieval(
            index_store=INDEX_STORE, boundary=[[x, y, 0, 0] for x, y in boundary],
            entrance_point=entrance, requirements=requirements, topn=topn,
            shape_w=1.0, ent_w=2.0, room_w=1.0, logger=logger,
            typed_edges=typed_edges, node_graphs=node_graphs)
        return payload.get("plans") or []

    def generate(fp, boundary, entrance, typed_edges, requirements, options):
        gen = _generate_plan(fp, boundary, entrance, typed_edges=typed_edges,
                             requirements=requirements, **options)
        return {**gen["plan"], "room_edges": gen["room_edges"], "sensors": gen["sensors"]}

    balcony = body.get("balcony", False)
    if not isinstance(balcony, bool):
        return jsonify({"error": "balcony must be a boolean"}), 400
    composed = compose.compose_plate(asm, retrieve, generate, allowed, balcony=balcony)
    entrance = body.get("main_entrance_m")
    if entrance is not None:
        if not (isinstance(entrance, (list, tuple)) and len(entrance) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in entrance)):
            return jsonify({"error": "main_entrance_m must be [x, y] in metres"}), 400
        composed.options["main_entrance_m"] = [float(entrance[0]), float(entrance[1])]
    return jsonify({"status": "ok", "record": compose.to_record(composed)})


@app.route("/compose_plate/export", methods=["POST"])
def compose_plate_export():
    """Body: {record} as returned by /compose_plate (possibly edited in the browser).
    Response: compose.to_export (room polygons in plate metres)."""
    from packages.floor_plate_design import compose
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("record"), dict):
        return jsonify({"error": "record required"}), 400
    try:
        return jsonify(compose.to_export(compose.from_record(body["record"])))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/compose_plate/place", methods=["POST"])
def compose_plate_place():
    """Placement for all units (ARCHITECTURE.md, "Placement for all units"). Body: {record,
    workers?, unit_ids?} (record as /compose_plate/export takes it; unit_ids: a list of unit ids,
    only those run; absent: every unit). Each unit starts from its current state (edits kept
    when the plan can be rebuilt; slot.placement.start says which). Each unit with a generated plan goes
    through the placement rule and search (no model call), units in parallel in worker
    processes. A unit that passes becomes status "placed" with its fixed plan; one that does not
    keeps its plan and records needs_model in slot.placement. Response: {status:"ok", record,
    units: [{unit_id, status, sensors_before, sensors_after, steps, n_steps, seconds, error,
    reason}], wall_s, workers}."""
    import multiprocessing
    from packages.floor_plate_design import compose, place_units
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("record"), dict):
        return jsonify({"error": "record required"}), 400
    workers = body.get("workers")
    if workers is not None and (isinstance(workers, bool) or not isinstance(workers, int) or workers < 1):
        return jsonify({"error": "workers must be a whole number of 1 or more"}), 400
    unit_ids = body.get("unit_ids")
    if unit_ids is not None and (not isinstance(unit_ids, list) or not unit_ids
                                 or not all(isinstance(x, str) for x in unit_ids)):
        return jsonify({"error": "unit_ids must be a non-empty list of unit ids"}), 400
    try:
        composed = compose.from_record(body["record"])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if unit_ids is not None:
        unknown = [x for x in unit_ids if x not in composed.slots]
        if unknown:
            return jsonify({"error": f"unknown unit id: {', '.join(unknown)}"}), 400
    try:
        ctx = multiprocessing.get_context("fork")  # spawn would re-run the launching script
    except ValueError:
        ctx = None
    try:
        composed, report = place_units.place_units(
            composed, workers=workers, initializer=place_units.warm_worker, mp_context=ctx,
            unit_ids=unit_ids)
    except Exception as exc:
        logger.exception("compose_plate/place failed")
        return jsonify({"error": str(exc)}), 500
    return jsonify({"status": "ok", "record": compose.to_record(composed), **compose._jsonable(report)})


# -- /compose_plate/agent (A4, 2026-11-26): "Ask the agent" for one unit after "Fix placement" ---
# Wiring only. The pass is placement_agent.Session(agent_pass=...) (start from the plan after the
# fix, no rule, no search, keep the best state); the slot write is place_units.apply_agent.

def _agent_pass_context(body):
    """-> (composed, slot, base, agent_pass, error response or None)."""
    from packages.floor_plate_design import compose, place_units
    if not isinstance(body, dict) or not isinstance(body.get("record"), dict):
        return None, None, None, None, (jsonify({"error": "record required"}), 400)
    uid = body.get("unit_id")
    try:
        composed = compose.from_record(body["record"])
    except ValueError as exc:
        return None, None, None, None, (jsonify({"error": str(exc)}), 400)
    if not isinstance(uid, str) or uid not in composed.slots:
        return None, None, None, None, (jsonify({"error": f"unknown unit id: {uid}"}), 400)
    units = {str(u["id"]): u for u in composed.assembler.get("units", [])}
    if uid not in units:
        return None, None, None, None, (jsonify({"error": f"slot {uid} has no assembled unit"}), 400)
    try:
        base, ap, _start = place_units.agent_inputs(units[uid], composed.slots[uid])
    except ValueError as exc:
        return None, None, None, None, (jsonify({"error": str(exc)}), 400)
    return composed, composed.slots[uid], base, ap, None


def _agent_recordings(base):
    """Recorded agent-pass runs under data/outputs/agent, best match for `base` first."""
    import json as _json
    from packages.floorplan_core import placement_agent
    h = placement_agent._input_hash(base)
    fp = base.get("fp") or {}
    plan_id, rank = fp.get("id", fp.get("plan_id")), base.get("rank")
    out = []
    files = sorted(PLACEMENT_AGENT_OUT.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:300]
    for f in files:
        try:
            tr = _json.loads(f.read_text())
        except Exception:
            continue
        ap = tr.get("agent_pass") if isinstance(tr, dict) else None
        if not ap:
            continue
        inp = tr.get("inputs") or {}
        match = ("exact" if inp.get("input_hash") == h
                 else "unit" if inp.get("plan_id") == plan_id and inp.get("rank") == rank else "other")
        fin = ap.get("sensors_final") or {}
        out.append({"file": f.name, "match": match, "status": tr.get("status"), "model": tr.get("model"),
                    "kept": ap.get("kept"), "plan_id": inp.get("plan_id"), "rank": inp.get("rank"),
                    "n_steps": len(tr.get("steps") or []) - tr.get("n_rule_steps", 0),
                    "after_fix": (ap.get("sensors_after_fix") or {}).get("passed"),
                    "final": fin.get("passed"), "total": fin.get("total"),
                    "wall_s": tr.get("wall_time_s")})
    order = {"exact": 0, "unit": 1, "other": 2}
    out.sort(key=lambda r: (order[r["match"]], -(r["final"] or 0)))  # stable: newest first within a tie
    return out


@app.route("/compose_plate/agent/recordings", methods=["POST"])
def compose_plate_agent_recordings():
    """Body: {record, unit_id}. -> {recordings: [{file, match: exact | unit | other, status, kept,
    n_steps, after_fix, final, total, wall_s, ...}]}, best match first."""
    body = request.get_json(silent=True)
    composed, slot, base, ap, err = _agent_pass_context(body)
    if err:
        return err
    return jsonify({"recordings": _agent_recordings(base)})


@app.route("/compose_plate/agent", methods=["POST"])
def compose_plate_agent():
    """Body: {record, unit_id, mode: "cli" | "local" | "replay", transcript?: file name under
    data/outputs/agent/ (replay)}. The unit's slot must hold a plan (after "fix placement"). The agent
    pass starts from that plan, keeps the best state (more checks pass, none newly failing, no room
    size worse; else the plan stays) and writes it into the slot. cli and local write a transcript
    (case "app"); replay reads one and makes no model call. -> {status:"ok", record, run: {status,
    reason, kept, turns [{tool, params, why, accepted, summary}], n_steps, sensors_before_fix,
    sensors_after_fix, final_sensors, checks_fixed, checks_broken, transcript_path, stages {...},
    wall_s}}. A CLI or Ollama failure gives 200 with run.status "model_error"; the record is unchanged."""
    import json as _json
    import time as _time
    from packages.floor_plate_design import compose, place_units
    from packages.floorplan_core import graph_tools, placement_agent
    t0 = _time.perf_counter()
    body = request.get_json(silent=True)
    mode = (body or {}).get("mode")
    if mode not in PLACEMENT_AGENT_MODES:
        return jsonify({"error": f"mode must be one of {list(PLACEMENT_AGENT_MODES)}"}), 400
    composed, slot, base, ap, err = _agent_pass_context(body)
    if err:
        return err
    t_ctx = _time.perf_counter() - t0
    if mode == "replay":
        name = body.get("transcript")
        f = PLACEMENT_AGENT_OUT / Path(str(name or "")).name  # a name only: no path components
        if f.suffix != ".json" or not f.is_file():
            return jsonify({"error": f"recording not found: {Path(str(name or '')).name}"}), 400
        tr = _json.loads(f.read_text())
        if not isinstance(tr.get("agent_pass"), dict) or not isinstance(tr.get("steps"), list):
            return jsonify({"error": "not an agent-pass recording"}), 400
        st = graph_tools.run_steps(base, tr["steps"], access_guard=False)
        if st["stopped_at"] is not None:
            return jsonify({"error": "the recording does not rebuild on this unit (a different plan)"}), 400
        tr["transcript_path"] = str(f)
    else:
        try:
            R = _placement_tools_module()
            if mode == "cli":
                from types import SimpleNamespace
                a = SimpleNamespace(model=PLACEMENT_CLI_MODEL, no_image=False, no_rule=False, no_search=True)
                tr = R.run_cli("app", base, a, PLACEMENT_AGENT_OUT, timeout_s=PLACEMENT_CLI_TIMEOUT_S,
                               agent_pass=ap)["tr"]
            else:
                import anthropic
                client = anthropic.Anthropic(base_url=PLACEMENT_LOCAL_URL, api_key="local", timeout=900)
                model = R.AnthropicModel(PLACEMENT_LOCAL_MODEL, 16000, client=client)
                tr = placement_agent.run(base, model, case="app", out_dir=PLACEMENT_AGENT_OUT,
                                         model_name=PLACEMENT_LOCAL_MODEL, agent_pass=ap)
        except Exception as exc:  # noqa: BLE001 - CLI or Ollama failure: status, not a 500
            logger.exception("compose_plate/agent failed (%s)", mode)
            return jsonify({"status": "ok", "record": compose.to_record(composed), "run": {
                "status": "model_error", "reason": f"{type(exc).__name__}: {exc}", "turns": [],
                "kept": None, "wall_s": round(_time.perf_counter() - t0, 2)}})
    try:
        place_units.apply_agent(slot, base, tr)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    run = _placement_response(tr, base, _time.perf_counter() - t0)
    apx = tr.get("agent_pass") or {}
    cli = tr.get("cli") or {}
    run.update(kept=apx.get("kept"), sensors_before_fix=apx.get("sensors_before_fix"),
               sensors_after_fix=apx.get("sensors_after_fix"), model=tr.get("model"),
               n_steps=len(tr.get("steps") or []) - tr.get("n_rule_steps", 0),
               finish=tr.get("finish"), replayed=(mode == "replay"), refusals=tr.get("refusals") or [],
                diagnosis=tr.get("diagnosis"), audit=tr.get("audit"),
                rooms_under_margin=placement_agent.margin_note(graph_tools.run_steps(base, tr["steps"], access_guard=False)),
               recorded_wall_s=tr.get("wall_time_s"),
               stages={"context_s": round(t_ctx, 2), "start_s": apx.get("start_s"),
                       "cli_total_s": cli.get("wall_s"),
                       "cli_model_s": round((cli.get("result") or {}).get("duration_ms", 0) / 1000, 2) or None})
    return jsonify({"status": "ok", "record": compose.to_record(composed), "run": compose._jsonable(run)})


@app.route("/compose_plate/massing", methods=["POST"])
def compose_plate_massing():
    """Body: {record, storeys, floor_to_floor_m, ground_floor_to_floor_m?, max_height_m?,
    main_entrance_m?, window_transom_m? (0.9), ground_slab_offset_m? (1.5)}. Response: massing.building_from_composed (plate metres, y down, z up)."""
    from packages.floor_plate_design import compose, massing
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("record"), dict):
        return jsonify({"error": "record required"}), 400
    try:
        composed = compose.from_record(body["record"])
        building = massing.building_from_composed(
            composed, body.get("storeys", 4), body.get("floor_to_floor_m", 3.1),
            body.get("ground_floor_to_floor_m"), body.get("max_height_m"), body.get("main_entrance_m"),
            body.get("window_transom_m", massing.TRANSOM_M),
            body.get("ground_slab_offset_m", massing.GROUND_SLAB_OFFSET_M))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(compose._jsonable(building))


# -- project file (2026-11-26): save and open as a downloaded JSON file. Wiring only; the
# brain is packages/floor_plate_design/project_file.py. ---------------------------------------

@app.route("/project/save", methods=["POST"])
def project_save():
    """Body: {plate, record?, building?, steps?, agent_runs?}. Response: the project dict
    (project_file.to_project) with app_commit and saved_at. The browser downloads it as a file."""
    from packages.floor_plate_design import project_file
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("plate"), dict):
        return jsonify({"error": "plate required"}), 400
    rec = body.get("record")
    if rec is not None and not isinstance(rec, dict):
        return jsonify({"error": "record must be an object"}), 400
    return jsonify(project_file.to_project(body["plate"], rec, body.get("building"), body.get("steps"),
                                           body.get("agent_runs"), app_commit=APP_COMMIT))


@app.route("/project/validate", methods=["POST"])
def project_validate():
    """Body: {project} (the parsed file). Response: {status:"ok", plate, assembler, building, steps,
    record, agent_runs, index, app_commit, saved_at, version, same_commit}, or 400 {error} with a
    message for the user (wrong schema, newer version, damaged data)."""
    from packages.floor_plate_design import project_file
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or "project" not in body:
        return jsonify({"error": "project required"}), 400
    try:
        out = project_file.from_project(body["project"])
    except project_file.ProjectError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"status": "ok", **out, "same_commit": bool(APP_COMMIT) and out.get("app_commit") == APP_COMMIT})


@app.route("/project/replay_check", methods=["POST"])
def project_replay_check():
    """Body: {record, unit_id}. Replays the unit's steps and compares the check summary with the
    saved one. Response: {status:"ok", unit_id, result:{status: same|differs|skipped, reason?, saved, now}}."""
    from packages.floor_plate_design import compose, project_file
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("record"), dict):
        return jsonify({"error": "record required"}), 400
    uid = body.get("unit_id")
    rec = body["record"]
    slot = (rec.get("slots") or {}).get(uid) if isinstance(uid, str) else None
    unit = next((u for u in (rec.get("assembler") or {}).get("units", []) if str(u.get("id")) == uid), None)
    if not slot or not unit:
        return jsonify({"error": f"unknown unit id: {uid}"}), 400
    try:
        result = project_file.replay_slot(unit, slot)
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"status": "ok", "unit_id": uid, "result": compose._jsonable(result)})


@app.route("/decompose", methods=["POST"])
def decompose():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "invalid JSON body"}), 400

    plan = body.get("plan")
    plan_id = body.get("plan_id")
    if plan is None and plan_id is None:
        return jsonify({"error": "give 'plan' (object) or 'plan_id' (int)"}), 400
    if plan is not None:
        if not isinstance(plan, dict) or not isinstance(plan.get("rooms"), list):
            return jsonify({"error": "'plan' must be an object with a 'rooms' list"}), 400
    else:
        if isinstance(plan_id, bool) or not isinstance(plan_id, int) or plan_id < 0:
            return jsonify({"error": "'plan_id' must be a non-negative integer"}), 400
        plan = _read_rplan(plan_id)
        if plan is None:
            return jsonify({"error": f"plan {plan_id} not found"}), 404

    kwargs = {}
    for key in ("sliver_max_m", "merge_min_contact_m"):
        if body.get(key) is not None:
            val = body[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                return jsonify({"error": f"'{key}' must be a non-negative number"}), 400
            kwargs[key] = float(val)

    try:
        from packages.floorplan_core.rect_decompose import decompose_plan  # lazy: module may be absent
    except ImportError as exc:
        return jsonify({"error": f"decompose module unavailable: {exc}"}), 503

    try:
        result = decompose_plan(plan, **kwargs)
    except (ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": f"decompose failed: {exc}"}), 400
    except Exception as exc:
        logger.exception("decompose failed")
        return jsonify({"error": f"decompose failed: {exc}"}), 500

    label_kwargs = {}
    for key in ("door_contact_frac", "absorb_nodoor_max_m", "absorb_door_max_m", "circ_max_short_m",
                "storage_max_short_m", "nook_min_short_m", "ext_min_m", "connect_min_m", "absorb_contact_frac"):
        if body.get(key) is not None:
            val = body[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                return jsonify({"error": f"'{key}' must be a non-negative number"}), 400
            label_kwargs[key] = float(val)

    try:
        from packages.floorplan_core.part_labels import label_parts  # lazy, as for decompose
    except ImportError as exc:
        return jsonify({"error": f"part_labels module unavailable: {exc}"}), 503

    try:
        result["labels"] = label_parts(plan, result, **label_kwargs)
    except Exception as exc:
        logger.exception("label_parts failed")
        return jsonify({"error": f"label_parts failed: {exc}"}), 500

    result["plan_id"] = plan_id if plan_id is not None else plan.get("id")
    return jsonify(result)


# ── CLI / entry point ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s  %(name)s  %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Floor plan retrieval + adaptation server"
    )
    parser.add_argument("--host",          default="127.0.0.1")
    parser.add_argument("--port",          type=int, default=5000)
    parser.add_argument("--data_dir",      default=str(RPLAN_DATASET_DIR),
                        help="Directory containing plan JSON files (default: full RPlan corpus, matches the canonical index)")
    parser.add_argument("--index_npz",     default=str(REPO_ROOT / "data" / "index" / "rplan_index_v5.npz"),
                        help="Path to the canonical .npz descriptor index (shape/entrance/room arrays, complex-valued shape)")
    parser.add_argument("--index_bin",     default=None,
                        help="Legacy flat-.bin descriptor matrix — overrides --index_npz if set (old 4-dim-entrance/real-shape format, not canonical)")
    parser.add_argument("--index_names",   default=str(REPO_ROOT / "data" / "index" / "browser" / "index_names.json"),
                        help="Path to index names JSON (only used with --index_bin)")
    parser.add_argument("--manifest",      default=str(REPO_ROOT / "data" / "index" / "manifest.json"),
                        help="Path to manifest JSON (auto-generated if missing)")
    parser.add_argument("--allow-remote-comfy", action="store_true",
                        help="Allow comfy_url values that are not localhost/127.0.0.1")
    parser.add_argument("--debug",         action="store_true")
    args = parser.parse_args()

    ALLOW_REMOTE_COMFY = bool(args.allow_remote_comfy)

    print("Floor plan server starting…")

    # ── load index ────────────────────────────────────────────────────────────
    try:
        if args.index_bin:
            INDEX_STORE = build_index_store(
                bin_path=args.index_bin,
                names_path=args.index_names,
                data_dir=args.data_dir,
                total_dim=TOTAL_DIM,
                shape_dim=SHAPE_DIM,
                ent_dim=ENT_DIM,
                logger=logger,
            )
        else:
            INDEX_STORE = build_index_store_from_npz(
                npz_path=args.index_npz,
                data_dir=args.data_dir,
                logger=logger,
            )
        n = len(INDEX_STORE.names)
        if INDEX_STORE.shapes is not None:
            print(f"  index:  {n} plans, dim {INDEX_STORE.dim}  "
                  f"[entrance-aware: shape:{SHAPE_DIM} + ent:{ENT_DIM} + rooms:{ROOM_DIM}]")
        else:
            print(f"  index:  {n} plans, dim {INDEX_STORE.dim}  [entrance component unavailable]")
    except FileNotFoundError as exc:
        print(f"  ERROR loading index: {exc}", file=sys.stderr)
        print("  Hint: use --index_bin and --index_names to specify paths.",
              file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"  ERROR loading index: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"  plans:  {len(INDEX_STORE.plan_cache)//2 if INDEX_STORE.plan_cache else 0} JSONs loaded from {args.data_dir}/")

    # ── ensure manifest ───────────────────────────────────────────────────────
    ensure_manifest(args.manifest, args.data_dir, logger=logger)
    print(f"  manifest: {args.manifest}")

    print(f"  url:    http://{args.host}:{args.port}/")
    print()

    app.run(host=args.host, port=args.port, debug=args.debug)
