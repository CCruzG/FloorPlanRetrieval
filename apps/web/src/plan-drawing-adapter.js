// Adapter: a generated plan -> the fixture shape plan-drawing-renderer.js takes.
// Wiring only. The plan (rooms, edges, doors, frame) is read, never changed.
//
//   plan  : {rooms:[{id, polygon}], edges:[{u, v, connection}], doors:[...], frame:{boundary, edge_types}}
//           in plan units (app units; one unit = METRES_PER_UNIT metres)
//   out   : {boundary:{polygon, typed_edges:[{start, end, type}]}, plan:{rooms, edges, doors}}  in mm
//
// Walls: the boundary edges (thickness by type: external 200, shared_wall 150,
// facing_corridor 150) and one internal wall (100) on every stretch two rooms share,
// except between rooms joined by an open edge (connection 2). Doors come from plan.doors,
// windows from plan.windows (cut in the wall, two glazing lines drawn in the gap).

import { METRES_PER_UNIT } from './constants.js';
import { computeWallGeometry } from './plan-drawing-renderer.js';

export const MM_PER_APP_UNIT = METRES_PER_UNIT * 1000;
export const WALL_THICKNESS_MM = { external: 200, shared_wall: 150, facing_corridor: 150, internal: 100, rail: 40 };
const COLLINEAR_MM = 1;   // two edges closer than this to one line count as collinear
const MIN_OVERLAP_MM = 20; // a shared stretch shorter than this is not a wall

function overlap(a0, a1, b0, b1) {
  // collinear overlap of segments a0-a1 and b0-b1 (mm); returns [p, q] or null
  const dx = a1[0] - a0[0];
  const dy = a1[1] - a0[1];
  const len = Math.hypot(dx, dy);
  if (len < MIN_OVERLAP_MM) return null;
  const ux = dx / len;
  const uy = dy / len;
  const off = (p) => (p[0] - a0[0]) * -uy + (p[1] - a0[1]) * ux;
  if (Math.abs(off(b0)) > COLLINEAR_MM || Math.abs(off(b1)) > COLLINEAR_MM) return null;
  const along = (p) => (p[0] - a0[0]) * ux + (p[1] - a0[1]) * uy;
  const t0 = Math.max(0, Math.min(along(b0), along(b1)));
  const t1 = Math.min(len, Math.max(along(b0), along(b1)));
  if (t1 - t0 < MIN_OVERLAP_MM) return null;
  return [[a0[0] + ux * t0, a0[1] + uy * t0], [a0[0] + ux * t1, a0[1] + uy * t1]];
}

/**
 * @param plan  generated plan in plan units
 * @param opts  {boundary, edgeTypes, mmPerUnit}: fall back to plan.frame
 */
export function planToDrawingFixture(plan, opts = {}) {
  const frame = plan.frame || {};
  const k = opts.mmPerUnit ?? frame.mm_per_unit ?? MM_PER_APP_UNIT;
  const bUnits = opts.boundary || frame.boundary || [];
  const types = opts.edgeTypes || frame.edge_types || [];
  const polygon = bUnits.map(([x, y]) => [x * k, y * k]);
  const rooms = {};
  for (const r of plan.rooms || []) {
    if ((r.polygon || []).length < 3) continue;
    rooms[String(r.id)] = { polygon: r.polygon.map(([x, y]) => [x * k, y * k]), type: r.type };
  }
  const ids = Object.keys(rooms);

  // Boundary edges. A stretch that a balcony's side lies on becomes a 'rail' (40 mm), not a wall:
  // the edge is split where the balcony starts and ends. The walls between the balcony and its
  // neighbours are internal edges and stay.
  const balconyIds = new Set(ids.filter((id) => rooms[id].type === 'balcony'));
  const typedEdges = [];
  polygon.forEach((p, i) => {
    const q = polygon[(i + 1) % polygon.length];
    const type = types[i] || 'external';
    const len = Math.hypot(q[0] - p[0], q[1] - p[1]);
    const ux = len ? (q[0] - p[0]) / len : 0;
    const uy = len ? (q[1] - p[1]) / len : 0;
    const spans = [];
    for (const id of balconyIds) {
      const pb = rooms[id].polygon;
      for (let b = 0; b < pb.length; b++) {
        const seg = overlap(p, q, pb[b], pb[(b + 1) % pb.length]);
        if (!seg) continue;
        const t0 = (seg[0][0] - p[0]) * ux + (seg[0][1] - p[1]) * uy;
        const t1 = (seg[1][0] - p[0]) * ux + (seg[1][1] - p[1]) * uy;
        spans.push([Math.min(t0, t1), Math.max(t0, t1)]);
      }
    }
    if (!spans.length) { typedEdges.push({ start: p, end: q, type }); return; }
    spans.sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const s of spans) {
      const last = merged[merged.length - 1];
      if (last && s[0] <= last[1] + 1) last[1] = Math.max(last[1], s[1]); else merged.push([...s]);
    }
    const at = (t) => (t <= 0 ? p : t >= len ? q : [p[0] + ux * t, p[1] + uy * t]);
    let cur = 0;
    const push = (a, b, ty) => { if (b - a > 1e-6) typedEdges.push({ start: at(a), end: at(b), type: ty }); };
    for (const [a, b] of merged) { push(cur, a, type); push(a, b, 'rail'); cur = b; }
    push(cur, len, type);
  });
  const openPairs = new Set();
  for (const e of plan.edges || []) {
    // An open edge to a balcony keeps its wall: the generator puts a sliding door in it (2026-11-24).
    if (e.connection === 2 && !balconyIds.has(String(e.u)) && !balconyIds.has(String(e.v))) {
      openPairs.add([String(e.u), String(e.v)].sort().join('|'));
    }
  }

  const edges = {};
  let n = 0;
  for (let i = 0; i < ids.length; i++) {
    for (let j = i + 1; j < ids.length; j++) {
      if (openPairs.has([ids[i], ids[j]].sort().join('|'))) continue;
      const pa = rooms[ids[i]].polygon;
      const pb = rooms[ids[j]].polygon;
      for (let a = 0; a < pa.length; a++) {
        for (let b = 0; b < pb.length; b++) {
          const seg = overlap(pa[a], pa[(a + 1) % pa.length], pb[b], pb[(b + 1) % pb.length]);
          if (seg) edges[`w${n++}`] = { room_a: ids[i], room_b: ids[j], start: seg[0], end: seg[1] };
        }
      }
    }
  }

  const doors = (plan.doors || []).map((d) => {
    const wall = d.wall.map(([x, y]) => [x * k, y * k]);
    let edgeType = 'external';
    if (d.kind === 'entrance') {
      const c = [d.centre[0] * k, d.centre[1] * k];
      let best = Infinity;
      for (const te of typedEdges) {
        const dx = te.end[0] - te.start[0];
        const dy = te.end[1] - te.start[1];
        const l2 = dx * dx + dy * dy || 1;
        const t = Math.max(0, Math.min(1, ((c[0] - te.start[0]) * dx + (c[1] - te.start[1]) * dy) / l2));
        const dd = Math.hypot(c[0] - te.start[0] - t * dx, c[1] - te.start[1] - t * dy);
        if (dd < best) { best = dd; edgeType = te.type; }
      }
    }
    return {
      u: d.u, v: d.v, kind: d.kind, wall, edgeType,
      centre: [d.centre[0] * k, d.centre[1] * k], width: d.width_mm,
    };
  });

  // Windows (plan.windows, from the Generator): centre, width and the contact run's ends, in mm.
  // The wall's thickness follows the boundary edge the window sits on.
  const windows = (plan.windows || []).filter((w) => !balconyIds.has(String(w.room))).map((w) => ({
    room: w.room, kind: 'window', wall: w.wall.map(([x, y]) => [x * k, y * k]),
    centre: [w.centre[0] * k, w.centre[1] * k], width: w.width_mm,
    edgeType: types[w.edge_index] || 'external',
  }));

  return {
    schema_version: 'generated-plan',
    boundary: { polygon, typed_edges: typedEdges },
    plan: { rooms, edges, doors, windows },
  };
}

/** Wall poché + door leaves for a generated plan, in mm (plan units x mm per unit). */
export function wallGeometryForPlan(plan, opts = {}) {
  const geo = computeWallGeometry(planToDrawingFixture(plan, opts), {
    perEdgeBoundary: true, thicknessMm: WALL_THICKNESS_MM,
  });
  // Door swing symbols from the generator (plan.door_syms, plan units), in mm like the walls.
  // Absent when the plan comes from an older server; the renderer then derives them (fallback).
  if (geo && Array.isArray(plan.door_syms)) {
    const k = opts.mmPerUnit ?? plan.frame?.mm_per_unit ?? MM_PER_APP_UNIT;
    geo.doorSyms = plan.door_syms.map((s) => ({
      hinge: [s.hinge[0] * k, s.hinge[1] * k], u: s.u, n: s.n, w: s.w * k, doorIndex: s.door_index,
      kind: s.kind || 'swing',
    }));
  }
  return geo;
}
