// Grid test tab (2026-11-17). Test view only: draws the relative grid of a retrieved plan
// and recomputes line positions in the browser while nodes are dragged.
// `placeLines` follows packages/floorplan_core/relative_grid.py `place_lines` for segments and
// warnings, and realise_relative.line_coordinates for line coordinates (2026-11-18), so the live
// view shows the relative realiser's walls (see ARCHITECTURE.md "Grid test tab"). The server builds the grid
// (POST /relative_grid); the browser only places lines.
import { postJsonWithTimeout } from './retrieval.js';
import { wallGeometryForPlan, MM_PER_APP_UNIT } from './plan-drawing-adapter.js';
import { drawWallGeometry } from './plan-drawing-renderer.js';

const LIB_KEY = 'fp_boundary_library';   // same key as boundary-editor.js

const AX = (a) => (a === 'x' ? 0 : 1);

// ── placement (port of place_lines) ─────────────────────────────────────────
export function placeLines(rg, nodePos, mode, tOverride) {
  if (mode !== 'line' && mode !== 'pair') throw new Error("mode must be 'line' or 'pair'");
  const base = {};
  for (const n of rg.nodes) base[n.id] = n.pos;
  const cur = { ...base };
  for (const [k, v] of Object.entries(nodePos || {})) if (k in base) cur[k] = [Number(v[0]), Number(v[1])];
  const walls = {}, owner = {};
  for (const p of rg.pairs) for (const w of p.walls) { walls[w.id] = w; owner[w.id] = p; }
  const ov = tOverride || {};
  const disp = (w) => {
    const p = owner[w.id], a = AX(w.axis);
    if (Object.prototype.hasOwnProperty.call(ov, w.id)) {   // override: wall at u + t' (v - u), current nodes
      const u = cur[p.u][a], v = cur[p.v][a];
      return (u + Number(ov[w.id]) * (v - u)) - w.coord;
    }
    // every wall, as realise_relative: current u + t (v - u) minus its source coordinate
    const u = cur[p.u][a], v = cur[p.v][a];
    return (u + w.t * (v - u)) - w.coord;
  };
  // Line rule = realise_relative.line_coordinates (2026-11-18), so the tab draws where the realiser
  // puts walls: source = mean of the line's wall `coord` (not the cluster mean); a line whose source
  // is within SNAP_FRAC (0.5%) of a boundary coordinate is merged into it (drawn fixed there); a fixed
  // line, or one with only degenerate walls, stays at its source; else source + mean displacement.
  const bnd = rg.boundary || [];
  const ext = { x: [Math.min(...bnd.map((p) => p[0])), Math.max(...bnd.map((p) => p[0]))],
                y: [Math.min(...bnd.map((p) => p[1])), Math.max(...bnd.map((p) => p[1]))] };
  const nearB = (axis, c) => {
    const a = AX(axis), snap = 0.005 * Math.max(ext[axis][1] - ext[axis][0], 1e-9);
    let best = null;
    for (const p of bnd) if (Math.abs(c - p[a]) <= snap && (best === null || Math.abs(c - p[a]) < Math.abs(c - best))) best = p[a];
    return best;
  };
  const lines = [];
  const segPos = {};
  for (const ln of rg.lines) {
    const ws = ln.walls.map((i) => walls[i]);
    const movers = ws.filter((w) => !w.degenerate);
    const d = {};
    for (const w of movers) d[w.id] = disp(w);
    const src = ws.length ? ws.reduce((s, w) => s + w.coord, 0) / ws.length : ln.coordinate;
    const merged = ws.length && bnd.length ? nearB(ln.axis, src) : null;
    const fixed = ln.fixed || merged !== null || !movers.length;
    const meanD = !fixed ? movers.reduce((s, w) => s + d[w.id], 0) / movers.length : 0;
    const coord = merged !== null ? merged : (ws.length ? src : ln.coordinate) + meanD;
    for (const wid of ln.walls) {
      const w = walls[wid];
      if (mode === 'line') segPos[wid] = coord;
      else if (fixed || w.degenerate) segPos[wid] = w.coord;
      else segPos[wid] = w.coord + d[wid];
    }
    lines.push({ id: ln.id, axis: ln.axis, coordinate: coord, fixed: ln.fixed || merged !== null, walls: ln.walls.slice(), violation: false });
  }
  const segments = [];
  for (const p of rg.pairs) for (const w of p.walls) {
    segments.push({ wall: w.id, pair: p.id, line: w.line, axis: w.axis, coordinate: segPos[w.id], a0: w.a0, a1: w.a1,
      degenerate: w.degenerate, violation: false });
  }
  const warnings = [];
  const src = {};
  for (const ln of rg.lines) src[ln.id] = ln.coordinate;
  for (const axis of ['x', 'y']) {
    const al = lines.filter((l) => l.axis === axis).sort((a, b) => src[a.id] - src[b.id]);
    if (mode === 'line') {
      for (let i = 0; i + 1 < al.length; i++) {
        const a = al[i], b = al[i + 1];
        if (a.coordinate > b.coordinate) {
          a.violation = b.violation = true;
          warnings.push(`${axis}-line ${a.id} passes ${axis}-line ${b.id}`);
        }
      }
    } else {
      const segs = segments.filter((s) => s.axis === axis);
      const lmap = {};
      for (const l of al) lmap[l.id] = l;
      for (let i = 0; i < segs.length; i++) {
        for (let j = i + 1; j < segs.length; j++) {
          const s = segs[i], r = segs[j];
          if (s.line === r.line) continue;
          if (Math.min(s.a1, r.a1) - Math.max(s.a0, r.a0) <= 0) continue;
          const [lo, hi] = src[s.line] < src[r.line] ? [s, r] : [r, s];
          if (lo.coordinate > hi.coordinate) {
            lo.violation = hi.violation = true;
            lmap[lo.line].violation = lmap[hi.line].violation = true;
            const w = `${axis}-line ${lo.line} passes ${axis}-line ${hi.line}`;
            if (!warnings.includes(w)) warnings.push(w);
          }
        }
      }
    }
  }
  return { mode, lines, segments, warnings };
}


// ── cells (live regions) ────────────────────────────────────────────────────
// Grid = placed line coordinates on each axis + the boundary's vertex coordinates. Cells = rectangles
// between consecutive coordinates whose centre lies inside the boundary. Assignment as the generator's
// step 2: each node first takes the cell containing it, every other cell goes to the nearest node
// (node position to cell centre, Euclidean). Ties: lower node id (ids sorted as strings).
const CELL_EPS = 1e-9;
function dedupeSorted(vs) {
  const a = vs.slice().sort((p, q) => p - q), out = [];
  for (const v of a) if (!out.length || v - out[out.length - 1] > CELL_EPS) out.push(v);
  return out;
}
function pointInPoly(poly, x, y) {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}
export function computeCells(boundary, lines, nodes, pos) {
  const xs = dedupeSorted([...lines.filter((l) => l.axis === 'x').map((l) => l.coordinate), ...boundary.map((p) => p[0])]);
  const ys = dedupeSorted([...lines.filter((l) => l.axis === 'y').map((l) => l.coordinate), ...boundary.map((p) => p[1])]);
  const nx = xs.length - 1, ny = ys.length - 1;
  const ids = nodes.map((n) => n.id).sort();
  const owner = new Int32Array(Math.max(nx * ny, 0)).fill(-2);          // -2 outside, -1 not yet assigned
  const cx = (i) => (xs[i] + xs[i + 1]) / 2, cy = (j) => (ys[j] + ys[j + 1]) / 2;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) if (pointInPoly(boundary, cx(i), cy(j))) owner[i * ny + j] = -1;
  const cellOf = (x, y) => {
    let ci = -1, cj = -1;
    for (let i = 0; i < nx; i++) if (x >= xs[i] && x < xs[i + 1]) { ci = i; break; }
    for (let j = 0; j < ny; j++) if (y >= ys[j] && y < ys[j + 1]) { cj = j; break; }
    return ci < 0 || cj < 0 ? -1 : ci * ny + cj;
  };
  ids.forEach((id, k) => {                                              // seed: the cell containing the node
    const p = pos[id]; if (!p) return;
    const c = cellOf(p[0], p[1]);
    if (c >= 0 && owner[c] === -1) owner[c] = k;
  });
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {            // fill: nearest node
    if (owner[i * ny + j] !== -1) continue;
    let best = -1, bd = Infinity;
    ids.forEach((id, k) => {
      const p = pos[id]; if (!p) return;
      const d = (p[0] - cx(i)) ** 2 + (p[1] - cy(j)) ** 2;
      if (d < bd) { bd = d; best = k; }
    });
    owner[i * ny + j] = best;
  }
  const at = (i, j) => (i < 0 || j < 0 || i >= nx || j >= ny ? -2 : owner[i * ny + j]);
  const regions = {};
  const nv = ny + 1;                                                    // vertex index = i * nv + j
  ids.forEach((id, k) => {
    const next = new Map();
    const add = (a, b) => { if (!next.has(a)) next.set(a, []); next.get(a).push(b); };
    const cellsOf = [];
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      if (owner[i * ny + j] !== k) continue;
      cellsOf.push([i, j]);
      const A = i * nv + j, B = (i + 1) * nv + j, C = (i + 1) * nv + j + 1, D = i * nv + j + 1;
      if (at(i, j - 1) !== k) add(A, B);
      if (at(i + 1, j) !== k) add(B, C);
      if (at(i, j + 1) !== k) add(C, D);
      if (at(i - 1, j) !== k) add(D, A);
    }
    if (!cellsOf.length) return;
    const loops = [];
    for (const [start] of next) {
      while (next.get(start) && next.get(start).length) {
        const loop = [start];
        let cur = next.get(start).pop();
        while (cur !== start) {
          loop.push(cur);
          const outs = next.get(cur);
          if (!outs || !outs.length) break;
          cur = outs.pop();
        }
        loops.push(loop);
      }
    }
    const xyOf = (v) => [xs[Math.floor(v / nv)], ys[v % nv]];
    const clean = loops.map((lp) => {
      const horiz = (u, w) => Math.floor(u / nv) !== Math.floor(w / nv);   // i changes: horizontal step
      const keep = lp.filter((v, q) => horiz(lp[(q + lp.length - 1) % lp.length], v) !== horiz(v, lp[(q + 1) % lp.length]));
      return keep.map(xyOf);
    });
    const area = (pl) => { let a = 0; for (let q = 0; q < pl.length; q++) { const [x1, y1] = pl[q], [x2, y2] = pl[(q + 1) % pl.length]; a += x1 * y2 - x2 * y1; } return a / 2; };
    const outer = clean.reduce((b, c) => (b === null || Math.abs(area(c)) > Math.abs(area(b)) ? c : b), null);
    let sx = 0, sy = 0, sa = 0;
    for (const [i, j] of cellsOf) { const a = (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]); sx += a * cx(i); sy += a * cy(j); sa += a; }
    let centre = [cx(cellsOf[0][0]), cy(cellsOf[0][1])], bdist = Infinity;
    for (const [i, j] of cellsOf) { const d = (cx(i) - sx / sa) ** 2 + (cy(j) - sy / sa) ** 2; if (d < bdist) { bdist = d; centre = [cx(i), cy(j)]; } }
    regions[id] = { loops: clean, poly: outer, centre, cells: cellsOf.length, area: sa };
  });
  return { xs, ys, nx, ny, owner, ids, regions,
    roomAt(x, y) { const c = cellOf(x, y); return c >= 0 && owner[c] >= 0 ? ids[owner[c]] : null; } };
}

// ── view ────────────────────────────────────────────────────────────────────
const ROOM_FILL = {
  kitchen: '#f59e0b', livingroom: '#3b82f6', living: '#3b82f6', dining: '#06b6d4',
  masterbedroom: '#a855f7', master_bedroom: '#a855f7', bedroom: '#8b5cf6', bathroom: '#14b8a6',
  hallway: '#94a3b8', circulation: '#94a3b8', balcony: '#84cc16', study: '#ec4899', storage: '#78716c',
  laundry: '#f97316', entrance: '#eab308',
};
const fillFor = (label) => ROOM_FILL[String(label || '').toLowerCase().replace(/[\s-]/g, '')] || '#64748b';

function libLoad() {
  try { return JSON.parse(localStorage.getItem(LIB_KEY) || '[]'); } catch { return []; }
}

export function initGridTest({ getAppState }) {
  const el = (id) => document.getElementById(id);
  const panel = el('panel-gridtest');
  if (!panel) return { onShow() {} };
  const canvas = el('gt-canvas');
  const ctx = canvas.getContext('2d');
  const S = {
    boundary: null,     // [[x, y], ...]
    entrance: null,     // [x, y]
    edgeTypes: [],
    req: { bedrooms: 2, bathrooms: 1 },
    plans: [],
    rank: 0,
    rg: null, rooms: [], edges: [], expand: true,
    pos: {},            // current node positions
    mode: 'line',
    placed: null,
    drag: null,
    hover: null,        // {kind:'line'|'seg', id}
    gen: null,          // last /relative_grid/generate response
    genSeq: 0,          // request counter: only the newest response is applied
    genBusy: false,
    view: null,
    tOv: {},            // {wall id: t'} overrides (feature 3)
    sel: null,          // selected graph edge {u, v, pair: pair id | null}
    cells: null,        // computeCells result for the current placement
    sensors: null,      // last /relative_grid/sensors response
    senSeq: 0,          // request counter: only the newest response is applied
    senTimer: null,
    senBusy: false,
    hoverRoom: null,
    steps: [],          // graph tool steps [{tool, params, undo}] sent to /graph_tools/run
    selNodes: [],       // up to two selected node ids (click a node without dragging)
    run: null,          // last /graph_tools/run response
    agent: null,        // last /placement_agent/run response
    runSeq: 0,
  };

  const status = (msg, cls) => { const s = el('gt-status'); s.textContent = msg; s.className = cls || ''; };

  // boundary sources
  function refreshLibrary() {
    const sel = el('gt-lib');
    const lib = libLoad();
    sel.innerHTML = `<option value="">${lib.length ? 'library…' : 'library empty'}</option>` + lib.map((e, i) => `<option value="${i}">${e.name}</option>`).join('');
  }
  function setBoundary(vertices, entrance, edgeTypes, req, label) {
    S.boundary = vertices.map(({ x, y }) => [x, y]);
    S.entrance = entrance ? [entrance.x, entrance.y] : defaultEntrance(S.boundary);
    S.edgeTypes = Array.isArray(edgeTypes) ? edgeTypes.slice() : [];
    if (req) S.req = { bedrooms: req.bedrooms ?? 2, bathrooms: req.bathrooms ?? 1 };
    S.plans = []; S.rg = null; S.rank = 0;
    el('gt-rank').innerHTML = '';
    el('gt-bdry-info').textContent = `${label} · ${S.boundary.length} vertices${entrance ? '' : ' · entrance defaulted to edge 0 midpoint'}`;
    el('gt-retrieve').disabled = false;
    status('boundary set · press retrieve');
    S.zoom = { s: 1, px: 0, py: 0 };
    fitView(); draw();
  }
  function defaultEntrance(b) {
    return [(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2];
  }
  el('gt-lib').onchange = (e) => {
    const entry = libLoad()[Number(e.target.value)];
    if (entry) setBoundary(entry.vertices, entry.entrance, entry.edgeTypes, entry.requirements, `library: ${entry.name}`);
  };
  // adopt the app's current boundary (left-panel library load or Unit-tab drawing)
  function adoptAppBoundary(label, quiet) {
    const a = getAppState();
    if (!a.closed || a.boundary.length < 3) {
      if (!quiet) status('draw and close a boundary in the Unit tab first', 'warn');
      return false;
    }
    S.req = { bedrooms: a.req.bedrooms, bathrooms: a.req.bathrooms };
    setBoundary(a.boundary, a.entrance, a.edgeTypes, a.req, label);
    return true;
  }
  el('gt-use-drawn').onclick = () => adoptAppBoundary('drawn in Unit tab');

  // retrieve + grid
  el('gt-retrieve').onclick = async () => {
    if (!S.boundary) return;
    const a = getAppState();
    const typed = [];
    S.edgeTypes.forEach((t, i) => { if (t) typed.push({ edge_index: i, type: t }); });
    status('retrieving…', 'warn');
    try {
      const { data } = await postJsonWithTimeout('/retrieve', {
        boundary: S.boundary.map(([x, y]) => [x, y, 0, 0]),
        entrance_point: S.entrance, requirements: S.req, topn: 10,
        shape_w: a.params.shape_w, ent_w: a.params.ent_w, room_w: a.params.room_w, typed_edges: typed,
      }, { timeoutMs: 30000 });
      if (data.error) throw new Error(data.error);
      S.plans = data.plans || [];
      el('gt-rank').innerHTML = S.plans.map((p, i) => `<option value="${i}">rank ${i + 1} · ${p.id}</option>`).join('');
      if (!S.plans.length) { status('no plans returned', 'warn'); return; }
      await loadRank(0);
    } catch (err) { console.error('grid test retrieve failed', err); status(`retrieve failed (${err.message})`, 'err'); }
  };
  el('gt-rank').onchange = (e) => loadRank(Number(e.target.value));
  el('gt-expand').onchange = (e) => { S.expand = e.target.checked; if (S.plans.length) loadRank(S.rank); };

  async function loadRank(i) {
    S.rank = i;
    const typed = [];
    S.edgeTypes.forEach((t, k) => { if (t) typed.push({ edge_index: k, type: t }); });
    status('building relative grid…', 'warn');
    try {
      const { data } = await postJsonWithTimeout('/relative_grid', {
        fp: S.plans[i], boundary: S.boundary, entrance_point: S.entrance,
        typed_edges: typed, requirements: S.req, expand_nodes: S.expand,
      }, { timeoutMs: 30000 });
      if (data.error) throw new Error(data.error);
      S.rg = data; S.rooms = data.rooms || []; S.edges = data.edges || [];
      S.tOv = {}; S.sel = null; S.sensors = null; renderT();
      S.steps = []; S.selNodes = []; S.run = null; S.agent = null; renderTools(); showRun(); showAgent();
      resetNodes();
      const allWalls = data.pairs.flatMap((p) => p.walls);
      const nd = allWalls.filter((w) => w.degenerate).length;
      const multi = data.pairs.filter((p) => p.walls.length >= 2).length;
      status(`rank ${i + 1}: ${data.nodes.length} nodes, ${data.pairs.length} pairs (pairs with 2+ walls: ${multi}), ${allWalls.length} walls (${nd} degenerate), ${data.lines.length} lines`, 'ok');
    } catch (err) { console.error('relative_grid failed', err); status(`relative grid failed (${err.message})`, 'err'); }
  }

  function resetNodes() {
    if (!S.rg) return;
    S.pos = {};
    for (const n of S.rg.nodes) S.pos[n.id] = [n.pos[0], n.pos[1]];
    S.hover = null;
    S.gen = null; S.genSeq++; showGen();
    el('gt-generate').disabled = false;
    replace(); fitView(); draw();
  }
  el('gt-reset').onclick = resetNodes;
  el('gt-fit').onclick = () => { resetZoom(); draw(); };
  document.querySelectorAll('input[name="gt-mode"]').forEach((r) => {
    r.onchange = () => { if (r.checked) { S.mode = r.value; replace(); draw(); } };
  });

  function replace() {
    S.placed = S.rg ? placeLines(S.rg, S.pos, S.mode, S.tOv) : null;
    S.cells = S.rg ? computeCells(S.boundary, S.placed.lines, S.rg.nodes, S.pos) : null;
    scheduleSensors();
    const w = el('gt-warn');
    w.textContent = S.placed && S.placed.warnings.length ? 'order warning: ' + S.placed.warnings.join('; ') : '';
  }

  // view transform
  function fitView() {
    const r = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(r.width * dpr)); canvas.height = Math.max(1, Math.floor(r.height * dpr));
    canvas.style.width = r.width + 'px'; canvas.style.height = r.height + 'px';
    S.dpr = dpr; S.cw = r.width; S.ch = r.height;
    if (!S.boundary) return;
    const xs = S.boundary.map((p) => p[0]), ys = S.boundary.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const pad = 50;
    const k = Math.min((S.cw - 2 * pad) / Math.max(x1 - x0, 1e-9), (S.ch - 2 * pad) / Math.max(y1 - y0, 1e-9));
    S.fit = { k, ox: (S.cw - k * (x1 - x0)) / 2 - k * x0, oy: (S.ch - k * (y1 - y0)) / 2 - k * y0 };
    S.view = { k, ox: S.fit.ox, oy: S.fit.oy, x0, x1, y0, y1 };
    applyZoom();
  }
  // zoom and pan (2026-11-18): a screen-space transform over the fit, screen' = s * screen + (px, py).
  // Kept across rank changes and tab switches; reset by a new boundary or "fit view".
  if (!S.zoom) S.zoom = { s: 1, px: 0, py: 0 };
  function applyZoom() {
    if (!S.fit || !S.view) return;
    const z = S.zoom;
    S.view.k = z.s * S.fit.k; S.view.ox = z.s * S.fit.ox + z.px; S.view.oy = z.s * S.fit.oy + z.py;
  }
  function resetZoom() { S.zoom = { s: 1, px: 0, py: 0 }; applyZoom(); }
  const W2S = (x, y) => [S.view.k * x + S.view.ox, S.view.k * y + S.view.oy];
  const S2W = (sx, sy) => [(sx - S.view.ox) / S.view.k, (sy - S.view.oy) / S.view.k];

  // drawing
  function draw() {
    syncWallsBox();
    ctx.setTransform(S.dpr, 0, 0, S.dpr, 0, 0);
    ctx.clearRect(0, 0, S.cw, S.ch);
    if (!S.view) {
      ctx.fillStyle = '#94a3b8'; ctx.font = '13px monospace'; ctx.textAlign = 'center';
      const msg = libLoad().length
        ? 'pick a boundary from the library dropdown (or use the one drawn in the Unit tab), then press retrieve'
        : 'boundary library is empty: import boundary_library.json in the Unit tab sidebar, or draw a boundary there';
      ctx.fillText(msg, S.cw / 2, S.ch / 2);
      return;
    }
    const poly = (pts) => { pts.forEach(([x, y], i) => { const [sx, sy] = W2S(x, y); i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy); }); ctx.closePath(); };
    // cells: live regions, filled in the node's room colour; region outline thicker
    if (S.cells && el('gt-showcells').checked) {
      const label = Object.fromEntries(S.rg.nodes.map((n) => [n.id, n.label]));
      S.cells.ids.forEach((id) => {
        const reg = S.cells.regions[id]; if (!reg) return;
        const path = new Path2D();
        for (const lp of reg.loops) {
          lp.forEach(([x, y], q) => { const [sx, sy] = W2S(x, y); if (q) path.lineTo(sx, sy); else path.moveTo(sx, sy); });
          path.closePath();
        }
        ctx.globalAlpha = 0.42; ctx.fillStyle = fillFor(label[id]); ctx.fill(path, 'evenodd');
        ctx.globalAlpha = 1; ctx.strokeStyle = fillFor(label[id]); ctx.lineWidth = S.hoverRoom === id ? 4.5 : 3; ctx.stroke(path);
      });
    }
    // source rooms (option)
    if (el('gt-showsrc').checked) for (const r of S.rooms) {
      ctx.beginPath(); poly(r.polygon);
      ctx.globalAlpha = 0.14; ctx.fillStyle = fillFor(r.label); ctx.fill();
      ctx.globalAlpha = 0.35; ctx.strokeStyle = '#64748b'; ctx.lineWidth = 1; ctx.stroke();
      ctx.globalAlpha = 1;
    }
    // boundary
    if (!wallsOn()) { ctx.beginPath(); poly(S.boundary); ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 2; ctx.stroke(); }
    if (S.entrance) { const [ex, ey] = W2S(...S.entrance); ctx.fillStyle = '#eab308'; ctx.fillRect(ex - 4, ey - 4, 8, 8); }
    if (resultOn()) { drawResult(poly); return; }
    if (!S.rg || !S.placed) return;
    const { x0, x1, y0, y1 } = S.view;
    // source positions (faint reference)
    ctx.setLineDash([2, 4]); ctx.strokeStyle = 'rgba(148,163,184,.35)'; ctx.lineWidth = 1;
    for (const ln of S.rg.lines) {
      ctx.beginPath();
      if (ln.axis === 'x') { const [a, b] = W2S(ln.coordinate, y0), [, d] = W2S(ln.coordinate, y1); ctx.moveTo(a, b); ctx.lineTo(a, d); }
      else { const [a, b] = W2S(x0, ln.coordinate), [c] = W2S(x1, ln.coordinate); ctx.moveTo(a, b); ctx.lineTo(c, b); }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    // grid lines or segments
    const hv = S.hover;
    const colour = (violation, fixed) => (violation ? '#ef4444' : fixed ? '#64748b' : '#38bdf8');
    if (S.mode === 'line') {
      for (const ln of S.placed.lines) {
        ctx.beginPath(); ctx.strokeStyle = colour(ln.violation, ln.fixed);
        ctx.lineWidth = hv && hv.id === ln.id ? 3.5 : 1.8; ctx.setLineDash(ln.fixed ? [6, 4] : []);
        if (ln.axis === 'x') { const [a, b] = W2S(ln.coordinate, y0), [, d] = W2S(ln.coordinate, y1); ctx.moveTo(a, b); ctx.lineTo(a, d); }
        else { const [a, b] = W2S(x0, ln.coordinate), [c] = W2S(x1, ln.coordinate); ctx.moveTo(a, b); ctx.lineTo(c, b); }
        ctx.stroke();
      }
      ctx.setLineDash([]);
    } else {
      for (const ln of S.placed.lines) {          // fixed lines stay drawn as context
        if (!ln.fixed) continue;
        ctx.beginPath(); ctx.strokeStyle = colour(ln.violation, true); ctx.lineWidth = 1; ctx.setLineDash([6, 4]);
        if (ln.axis === 'x') { const [a, b] = W2S(ln.coordinate, y0), [, d] = W2S(ln.coordinate, y1); ctx.moveTo(a, b); ctx.lineTo(a, d); }
        else { const [a, b] = W2S(x0, ln.coordinate), [c] = W2S(x1, ln.coordinate); ctx.moveTo(a, b); ctx.lineTo(c, b); }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      for (const s of S.placed.segments) {
        ctx.beginPath(); ctx.strokeStyle = colour(s.violation, false);
        ctx.lineWidth = hv && hv.id === s.wall ? 5 : 3.2; ctx.setLineDash(s.degenerate ? [3, 3] : []);
        if (s.axis === 'x') { const [a, b] = W2S(s.coordinate, s.a0), [, d] = W2S(s.coordinate, s.a1); ctx.moveTo(a, b); ctx.lineTo(a, d); }
        else { const [a, b] = W2S(s.a0, s.coordinate), [c, d] = W2S(s.a1, s.coordinate); ctx.moveTo(a, b); ctx.lineTo(c, d); }
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    // generated rooms (outlines)
    if (S.gen && S.gen.rooms && el('gt-showgen').checked) {
      ctx.lineWidth = 1.6; ctx.strokeStyle = '#fb923c';
      for (const r of S.gen.rooms) { ctx.beginPath(); poly(r.polygon); ctx.stroke(); }
      ctx.font = '9px monospace'; ctx.fillStyle = '#fdba74'; ctx.textAlign = 'center';
      for (const r of S.gen.rooms) {
        const xs = r.polygon.map((q) => q[0]), ys = r.polygon.map((q) => q[1]);
        const [cx, cy] = W2S((Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2);
        ctx.fillText(String(r.id), cx, cy + 3);
      }
      ctx.textAlign = 'left';
    }
    // rooms of the last tools run
    if (S.run && S.run.rooms && el('gt-showrun').checked) {
      ctx.lineWidth = 2.2; ctx.strokeStyle = '#a78bfa';
      for (const r of S.run.rooms) { ctx.beginPath(); poly(r.polygon); ctx.globalAlpha = 0.12; ctx.fillStyle = '#a78bfa'; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke(); }
      ctx.font = '9px monospace'; ctx.fillStyle = '#c4b5fd'; ctx.textAlign = 'center';
      for (const r of S.run.rooms) {
        const xs = r.polygon.map((q) => q[0]), ys = r.polygon.map((q) => q[1]);
        const [cx, cy] = W2S((Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2);
        ctx.fillText(String(r.id), cx, cy - 6);
      }
      ctx.textAlign = 'left';
    }
    // adjacency edges
    drawEdgeList(S.edges, (id) => S.pos[id]);
    // nodes
    const label = Object.fromEntries(S.rg.nodes.map((n) => [n.id, n.label]));
    drawNodeList(S.rg.nodes.map((n) => ({ id: n.id, label: label[n.id], pos: S.pos[n.id] })));
    drawBadges();
  }

  function drawEdgeList(edges, posOf) {
    for (const e of edges) {
      const u = posOf(e.u), v = posOf(e.v);
      if (!u || !v) continue;
      const [ax, ay] = W2S(...u), [bx, by] = W2S(...v);
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
      if (e.connection === 1) { ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 2.2; ctx.setLineDash([]); }
      else if (e.connection === 2) { ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1.6; ctx.setLineDash([2, 4]); }
      else { ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1.6; ctx.setLineDash([]); }
      ctx.stroke(); ctx.setLineDash([]);
      if (S.sel && ((S.sel.u === e.u && S.sel.v === e.v) || (S.sel.u === e.v && S.sel.v === e.u))) {
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.strokeStyle = 'rgba(248,250,252,.85)'; ctx.lineWidth = 5; ctx.globalAlpha = 0.5; ctx.stroke(); ctx.globalAlpha = 1;
      }
    }
  }
  function drawNodeList(nodes) {
    ctx.font = '10px monospace'; ctx.textAlign = 'left';
    for (const n of nodes) {
      if (!n.pos) continue;
      const [sx, sy] = W2S(...n.pos);
      ctx.beginPath(); ctx.arc(sx, sy, 7, 0, Math.PI * 2);
      ctx.fillStyle = S.drag && S.drag.id === n.id ? '#f8fafc' : '#0f172a'; ctx.fill();
      ctx.strokeStyle = S.selNodes.includes(n.id) ? '#facc15' : '#e2e8f0'; ctx.lineWidth = S.selNodes.includes(n.id) ? 4 : 2; ctx.stroke();
      ctx.fillStyle = '#e2e8f0'; ctx.fillText(`${n.id}${n.label ? ' ' + n.label : ''}`, sx + 10, sy + 3);
    }
  }

  // result view: the final state of the last /graph_tools/run (agent steps never change the local state)
  const resultOn = () => !!(S.run && !S.run.error && S.run.rooms && S.run.observation && S.run.spec_nodes && el('gt-showresult').checked);
  function polyCentroid(pts) {
    let a = 0, cx = 0, cy = 0;
    for (let i = 0; i < pts.length; i++) {
      const [x0, y0] = pts[i], [x1, y1] = pts[(i + 1) % pts.length];
      const k = x0 * y1 - x1 * y0; a += k; cx += (x0 + x1) * k; cy += (y0 + y1) * k;
    }
    if (Math.abs(a) < 1e-12) return [pts[0][0], pts[0][1]];
    return [cx / (3 * a), cy / (3 * a)];
  }
  function runRoomAt(x, y) {
    if (!resultOn()) return null;
    for (const r of S.run.rooms) if (r.polygon && r.polygon.length >= 3 && pointInPoly(r.polygon, x, y)) return String(r.id);
    return null;
  }
  const runLabel = (id) => { const o = S.run.observation.rooms[id]; return o ? o.label : (S.run.rooms.find((r) => String(r.id) === id) || {}).type; };
  // what the result view draws: final rooms (by label), nodes (label, position), edges, lines, badges (run sensors)
  function resultModel() {
    if (!resultOn()) return null;
    const R = S.run, obs = R.observation, mp = obs.units.m_per_unit;
    const rooms = R.rooms.filter((r) => r.polygon && r.polygon.length >= 3).map((r) => ({ id: String(r.id), label: runLabel(String(r.id)), polygon: r.polygon }));
    const nodes = R.spec_nodes.map((n) => ({ id: String(n.id), label: n.label, pos: (R.node_pos || {})[n.id] || n.pos }));
    const lines = Object.entries(obs.lines || {}).filter(([, l]) => l.coord_m !== null && l.coord_m !== undefined)
      .map(([id, l]) => ({ id, axis: l.axis, fixed: l.fixed, coordinate: l.coord_m / mp }));
    const badges = rooms.filter((r) => obs.rooms[r.id]).map((r) => ({ id: r.id, at: polyCentroid(r.polygon), failing: obs.rooms[r.id].failing.map((c) => c.sensor) }));
    return { rooms, nodes, lines, badges, edges: R.edges || [], sensors: R.sensors.summary };
  }
  function syncWallsBox() { el('gt-drawwalls-lbl').style.display = resultOn() ? '' : 'none'; }
  // wall poche, door leaves and glazing of the run's final plan (plan-drawing-adapter); cached per run
  const wallsOn = () => resultOn() && !!el('gt-drawwalls').checked;
  function runWalls() {
    if (!S.run || S.run.error) return null;
    if (S.run._walls === undefined) {
      try { S.run._walls = wallGeometryForPlan(S.run); } catch (e) { console.warn('wall drawing failed', e); S.run._walls = null; }
    }
    return S.run._walls;
  }
  function drawResult(poly) {
    const M = resultModel();
    const walls = wallsOn() ? runWalls() : null;
    for (const r of M.rooms) {
      const id = r.id, col = fillFor(r.label);
      ctx.beginPath(); poly(r.polygon);
      ctx.globalAlpha = 0.42; ctx.fillStyle = col; ctx.fill();
      ctx.globalAlpha = 1;
      if (!walls) { ctx.strokeStyle = col; ctx.lineWidth = S.hoverRoom === id ? 4.5 : 3; ctx.stroke(); }
    }
    if (walls) {
      const k = (S.run.frame && S.run.frame.mm_per_unit) || MM_PER_APP_UNIT;
      drawWallGeometry(ctx, walls, ([x, y]) => W2S(x / k, y / k));
    } else {
      ctx.beginPath(); poly(S.boundary); ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 2; ctx.stroke();
    }
    if (S.entrance) { const [ex, ey] = W2S(...S.entrance); ctx.fillStyle = '#eab308'; ctx.fillRect(ex - 4, ey - 4, 8, 8); }
    const { x0, x1, y0, y1 } = S.view;
    for (const ln of M.lines) {
      const c = ln.coordinate;
      ctx.beginPath(); ctx.strokeStyle = ln.fixed ? '#64748b' : '#38bdf8'; ctx.lineWidth = 1.2; ctx.setLineDash(ln.fixed ? [6, 4] : [3, 3]);
      if (ln.axis === 'x') { const [a, b] = W2S(c, y0), [, d] = W2S(c, y1); ctx.moveTo(a, b); ctx.lineTo(a, d); }
      else { const [a, b] = W2S(x0, c), [e] = W2S(x1, c); ctx.moveTo(a, b); ctx.lineTo(e, b); }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    const at = Object.fromEntries(M.nodes.map((n) => [n.id, n.pos]));
    drawEdgeList(M.edges, (id) => at[id]);
    drawNodeList(M.nodes);
    drawBadges();
  }

  // sensor badge per room at its region centre: green = no check fails, red = names of the failing checks
  function drawBadges() {
    if (resultOn()) {
      ctx.font = '10px monospace'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (const b of resultModel().badges) {
        const [sx, sy] = W2S(...b.at);
        if (!b.failing.length) {
          ctx.beginPath(); ctx.arc(sx, sy, 7, 0, Math.PI * 2); ctx.fillStyle = '#16a34a'; ctx.fill();
          ctx.strokeStyle = '#052e16'; ctx.lineWidth = 1.5; ctx.stroke();
          ctx.fillStyle = '#f0fdf4'; ctx.fillText('\u2713', sx, sy + 0.5);
        } else {
          const txt = b.failing.join(', ');
          const w = ctx.measureText(txt).width + 12;
          ctx.fillStyle = '#dc2626'; ctx.beginPath(); ctx.roundRect(sx - w / 2, sy - 8, w, 16, 6); ctx.fill();
          ctx.strokeStyle = '#450a0a'; ctx.lineWidth = 1.5; ctx.stroke();
          ctx.fillStyle = '#fef2f2'; ctx.fillText(txt, sx, sy + 0.5);
        }
      }
      ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left';
      return;
    }
    if (!S.cells || !S.sensors || !S.sensors.rooms || !el('gt-showcells').checked) return;
    ctx.font = '10px monospace'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (const [id, reg] of Object.entries(S.cells.regions)) {
      const r = S.sensors.rooms[id]; if (!r) continue;
      const [sx, sy] = W2S(...reg.centre);
      if (r.ok) {
        ctx.beginPath(); ctx.arc(sx, sy, 7, 0, Math.PI * 2); ctx.fillStyle = '#16a34a'; ctx.fill();
        ctx.strokeStyle = '#052e16'; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.fillStyle = '#f0fdf4'; ctx.fillText('\u2713', sx, sy + 0.5);
      } else {
        const txt = r.failing.map((c) => c.sensor).join(', ');
        const w = ctx.measureText(txt).width + 12;
        ctx.fillStyle = '#dc2626'; ctx.beginPath(); ctx.roundRect(sx - w / 2, sy - 8, w, 16, 6); ctx.fill();
        ctx.strokeStyle = '#450a0a'; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.fillStyle = '#fef2f2'; ctx.fillText(txt, sx, sy + 0.5);
      }
    }
    ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left';
  }

  // generate from the moved nodes (POST /relative_grid/generate); never blocks dragging
  function movedNodes() {
    const out = {};
    for (const n of S.rg.nodes) {
      const p = S.pos[n.id];
      if (Math.abs(p[0] - n.pos[0]) > 1e-12 || Math.abs(p[1] - n.pos[1]) > 1e-12) out[n.id] = [p[0], p[1]];
    }
    return out;
  }
  function showGen() {
    const box = el('gt-genpanel');
    const g = S.gen;
    if (!g) { box.style.display = 'none'; box.textContent = ''; return; }
    box.style.display = 'block';
    if (g.pending) { box.textContent = 'generating…'; return; }
    if (g.error) { box.textContent = 'generate failed: ' + g.error; return; }
    if (g.status === 'remap_error') { box.textContent = 'no plan: ' + (g.remap && g.remap.error); return; }
    const sm = g.sensors.summary;
    const L = g.landing || [];
    const met = L.filter((l) => l.met).length;
    const rows = L.map((l) => `${l.line} (${l.axis}) ${l.miss_mm === null ? 'no edge' : l.miss_mm.toFixed(0) + ' mm'} ${l.met ? 'met' : 'MISS'}`);
    const fails = g.sensors.failing.map((c) => c.sensor + (c.failing_rooms && c.failing_rooms.length ? ` [${c.failing_rooms.join(',')}]` : ''));
    box.textContent = [
      `sensors ${sm.passed}/${sm.total}${sm.gates_pass ? '' : '  (hard gate fails)'}${fails.length ? '  failing: ' + fails.join(', ') : ''}`,
      `lines met ${met} of ${L.length} (tol 50 mm)`,
      ...rows,
      `unmet contacts ${g.report.unmet.length}, dropped connections ${g.report.dropped_connections.length}, dropped rooms ${g.report.dropped_rooms.length}`,
    ].join('\n');
  }
  async function generate() {
    if (!S.rg) return;
    const seq = ++S.genSeq;
    const typed = [];
    S.edgeTypes.forEach((t, k) => { if (t) typed.push({ edge_index: k, type: t }); });
    S.gen = { pending: true }; showGen();
    try {
      const { data } = await postJsonWithTimeout('/relative_grid/generate', {
        fp: S.plans[S.rank], boundary: S.boundary, entrance_point: S.entrance, typed_edges: typed,
        requirements: S.req, expand_nodes: S.expand, node_pos: movedNodes(), mode: S.mode, t_override: { ...S.tOv },
        realiser: el('gt-realiser').value,
      }, { timeoutMs: 120000 });
      if (seq !== S.genSeq) return;             // a newer request or a reset superseded this one
      if (data.error) throw new Error(data.error);
      S.gen = data;
    } catch (err) {
      if (seq !== S.genSeq) return;
      console.warn('generate failed', err);
      S.gen = { error: err.message };
    }
    showGen(); draw();
  }
  el('gt-generate').onclick = generate;
  el('gt-realiser').onchange = () => { if (S.gen && !S.gen.pending) generate(); };
  el('gt-showgen').onchange = draw;
  el('gt-showcells').onchange = () => { draw(); readout(); };
  el('gt-showsrc').onchange = draw;
  el('gt-showrun').onchange = draw;
  el('gt-showresult').onchange = () => { syncWallsBox(); showSensors(); draw(); readout(); };
  el('gt-drawwalls').onchange = draw;

  // live sensors (POST /relative_grid/sensors): debounced 150 ms after the last change, newest response wins
  function scheduleSensors() {
    if (S.senTimer) clearTimeout(S.senTimer);
    if (!S.rg) return;
    S.senTimer = setTimeout(runSensors, 150);
  }
  async function runSensors() {
    S.senTimer = null;
    if (!S.rg || !S.cells) return;
    const regions = {};
    for (const [id, reg] of Object.entries(S.cells.regions)) if (reg.poly && reg.poly.length >= 3) regions[id] = reg.poly;
    const typed = [];
    S.edgeTypes.forEach((t, k) => { if (t) typed.push({ edge_index: k, type: t }); });
    const seq = ++S.senSeq;
    S.senBusy = true; showSensors();
    try {
      const { data } = await postJsonWithTimeout('/relative_grid/sensors', {
        boundary: S.boundary, entrance_point: S.entrance, typed_edges: typed, requirements: S.req,
        expand_nodes: S.expand, regions, adjacencies: S.edges,
        labels: Object.fromEntries(S.rg.nodes.map((n) => [n.id, n.label])),
      }, { timeoutMs: 30000 });
      if (seq !== S.senSeq) return;             // a newer request superseded this one
      if (data.error) throw new Error(data.error);
      S.sensors = data;
    } catch (err) {
      if (seq !== S.senSeq) return;
      console.warn('sensors failed', err);
      S.sensors = { error: err.message };
    }
    S.senBusy = false;
    showSensors(); draw(); readout();
  }
  function showSensors() {
    const box = el('gt-sensors');
    if (resultOn()) {
      const sm = S.run.sensors.summary, bad = S.run.sensors.checks.filter((c) => !c.ok);
      box.textContent = `sensors (run result) ${sm.passed}/${sm.total}  gates_pass ${sm.gates_pass}` +
        (bad.length ? '\nfailing: ' + bad.map((c) => c.sensor + (c.failing_rooms && c.failing_rooms.length ? ` [${c.failing_rooms.join(',')}]` : '')).join(', ') : '');
      return;
    }
    const d = S.sensors;
    if (!S.rg) { box.textContent = 'sensors: waiting for a grid'; return; }
    if (!d) { box.textContent = 'sensors: running…'; return; }
    if (d.error) { box.textContent = 'sensors failed: ' + d.error; return; }
    const sm = d.summary;
    const missing = S.rg.nodes.filter((n) => !(S.cells && S.cells.regions[n.id])).map((n) => n.id);
    box.textContent = `sensors ${sm.passed}/${sm.total}  gates_pass ${sm.gates_pass}${S.senBusy ? '  (updating…)' : ''}` +
      (d.global_failing.length ? '\nfailing: ' + d.global_failing.map((c) => c.sensor + (c.failing_rooms && c.failing_rooms.length ? ` [${c.failing_rooms.join(',')}]` : '')).join(', ') : '') +
      (missing.length ? '\nno cell: ' + missing.join(', ') : '');
  }

  // t per wall: panel for the selected graph edge
  const T_STEP = 0.005;
  function selPair() { return S.sel && S.sel.pair ? S.rg.pairs.find((p) => p.id === S.sel.pair) : null; }
  function renderT() {
    const box = el('gt-tpanel');
    if (!S.rg) { box.textContent = 'click a graph edge to set t per wall'; return; }
    const nOv = Object.keys(S.tOv).length;
    const head = `<div style="display:flex;gap:6px;align-items:center;margin-bottom:4px"><b>t per wall</b>` +
      `<button id="gt-tpair-reset" class="clear-btn" style="margin:0;width:auto;padding:2px 6px"${selPair() ? '' : ' disabled'}>reset t</button>` +
      `<button id="gt-tall-reset" class="clear-btn" style="margin:0;width:auto;padding:2px 6px"${nOv ? '' : ' disabled'}>reset all</button>` +
      `<span style="color:var(--muted)">${nOv} overridden</span></div>`;
    let body;
    if (!S.sel) body = 'click a graph edge (the line between two nodes)';
    else if (!S.sel.pair) body = `edge ${S.sel.u} - ${S.sel.v}: no shared wall in the source plan`;
    else {
      const p = selPair();
      const rows = p.walls.map((w) => {
        const line = S.rg.lines.find((l) => l.id === w.line);
        const hdr = `${w.id} axis ${w.axis}  line ${w.line}${line && line.fixed ? ' (fixed: t has no effect)' : ''}`;
        if (w.degenerate || w.t === null) return `<div style="margin-top:4px">${hdr}<br>no t (degenerate)  source ${w.coord.toFixed(4)}</div>`;
        const lo = Math.min(0, w.t) - 0.25, hi = Math.max(1, w.t) + 0.25;
        const cur = Object.prototype.hasOwnProperty.call(S.tOv, w.id) ? S.tOv[w.id] : w.t;
        return `<div style="margin-top:4px">${hdr}<br>source t ${w.t.toFixed(3)}  now <span data-tval="${w.id}">${cur.toFixed(3)}</span>` +
          `  at <span data-at="${w.id}"></span><br><input type="range" data-wall="${w.id}" min="${lo}" max="${hi}" step="${T_STEP}" value="${cur}" style="width:100%"></div>`;
      }).join('');
      body = `<div>pair ${p.id}: ${p.u} - ${p.v}</div>` + rows;
    }
    box.innerHTML = head + body;
    el('gt-tpair-reset').onclick = () => { const p = selPair(); if (p) for (const w of p.walls) delete S.tOv[w.id]; refreshAfterT(); renderT(); };
    el('gt-tall-reset').onclick = () => { S.tOv = {}; refreshAfterT(); renderT(); };
    box.querySelectorAll('input[data-wall]').forEach((inp) => {
      inp.oninput = () => {
        S.tOv[inp.dataset.wall] = Number(inp.value);
        box.querySelector(`[data-tval="${inp.dataset.wall}"]`).textContent = Number(inp.value).toFixed(3);
        refreshAfterT(true);
        el('gt-tall-reset').disabled = false;
      };
      inp.onchange = () => recordSetT(inp.dataset.wall, Number(inp.value));
    });
    updateAt();
  }
  function updateAt() {
    const box = el('gt-tpanel');
    if (!S.placed) return;
    box.querySelectorAll('[data-at]').forEach((sp) => {
      const seg = S.placed.segments.find((q) => q.wall === sp.dataset.at);
      sp.textContent = seg ? seg.coordinate.toFixed(4) : '';
    });
  }
  function refreshAfterT(keepPanel) {
    replace(); draw(); readout();
    if (keepPanel) updateAt();
  }
  function hitEdge(sx, sy) {
    if (!S.rg) return null;
    let best = null, bd = 6;
    for (const e of S.edges) {
      const u = S.pos[e.u], v = S.pos[e.v]; if (!u || !v) continue;
      const [ax, ay] = W2S(...u), [bx, by] = W2S(...v);
      const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy || 1e-9;
      const q = Math.max(0, Math.min(1, ((sx - ax) * dx + (sy - ay) * dy) / L2));
      const d = Math.hypot(sx - (ax + q * dx), sy - (ay + q * dy));
      if (d < bd) { bd = d; best = e; }
    }
    return best;
  }

  // graph tools (POST /graph_tools/run): the step list, node selection, run, observation
  const esc = (v) => String(v).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  const f2 = (v) => (v === null || v === undefined ? 'n/a' : Number(v).toFixed(2));
  function pushStep(tool, params, undo) {
    S.steps.push({ tool, params, undo });
    S.run = null; showRun(); showSensors(); renderTools(); draw(); readout();
  }
  function recordMove(id, from, to) { pushStep('move_node', { id, pos: to }, { kind: 'pos', id, from }); }
  function recordSetT(wall, t) {
    const last = S.steps[S.steps.length - 1];
    if (!el('gt-rec').checked) return;
    if (last && last.tool === 'set_t' && last.params.wall === wall) { last.params.t = t; S.run = null; showRun(); showSensors(); renderTools(); return; }
    const p = S.rg.pairs.flatMap((q) => q.walls).find((w) => w.id === wall);
    pushStep('set_t', { wall, t }, { kind: 'tov', wall, had: Object.prototype.hasOwnProperty.call(S.tOv, wall), from: p ? p.t : null });
  }
  function toggleSelect(id) {
    const i = S.selNodes.indexOf(id);
    if (i >= 0) S.selNodes.splice(i, 1); else { S.selNodes.push(id); if (S.selNodes.length > 2) S.selNodes.shift(); }
    renderTools(); draw();
  }
  function needTwo() {
    if (S.selNodes.length !== 2) { status('select two nodes first (click a node, no drag)', 'warn'); return null; }
    return S.selNodes.slice();
  }
  // swap rooms (decision 2026-11-19, mirror of graph_tools._swap_rooms): a and b stand for their
  // rooms. Members of kind whole, primary or nook take the other room's label (the label of its
  // primary or whole node); circ and stor keep theirs. A private label landing on a room turns
  // every open edge between a member and a node outside the room into a door (live S.edges).
  const PRIVATE_LABELS = ['masterbedroom', 'bedroom', 'study', 'bathroom'];
  const normLabel = (l) => String(l || '').toLowerCase().replace(/[\s_-]/g, '');
  const roomOf = (n) => n.room_id || n.id;
  const kindOf = (n) => n.kind || 'whole';
  function roomSwapPlan(a, b) {
    const na = S.rg.nodes.find((n) => n.id === a), nb = S.rg.nodes.find((n) => n.id === b);
    if (!na || !nb) return { error: 'unknown node' };
    const ra = roomOf(na), rb = roomOf(nb);
    if (ra === rb) return { error: 'swap: a and b are in the same room' };
    const ma = S.rg.nodes.filter((n) => roomOf(n) === ra), mb = S.rg.nodes.filter((n) => roomOf(n) === rb);
    const pa = ma.find((n) => ['whole', 'primary'].includes(kindOf(n))), pb = mb.find((n) => ['whole', 'primary'].includes(kindOf(n)));
    if (!pa || !pb) return { error: 'swap: a room has no primary or whole node' };
    if (normLabel(pa.label) === normLabel(pb.label)) return { error: 'swap: both rooms have the same label' };
    return { ma, mb, ra, rb, la: pa.label, lb: pb.label };
  }
  function swapRooms(a, b) {
    const pl = roomSwapPlan(a, b);
    if (pl.error) return pl;
    const undo = { kind: 'swap', labels: [], edges: [] };
    for (const [members, nl] of [[pl.ma, pl.lb], [pl.mb, pl.la]]) {
      for (const n of members) {
        if (!['whole', 'primary', 'nook'].includes(kindOf(n))) continue;
        undo.labels.push([n.id, n.label]); n.label = nl;
      }
    }
    const priv = [];
    if (PRIVATE_LABELS.includes(normLabel(pl.lb))) priv.push(pl.ra);
    if (PRIVATE_LABELS.includes(normLabel(pl.la))) priv.push(pl.rb);
    const roomById = Object.fromEntries(S.rg.nodes.map((n) => [n.id, roomOf(n)]));
    S.edges.forEach((e, i) => {
      if (e.connection !== 2) return;
      const ru = roomById[e.u], rv = roomById[e.v];
      if (ru === rv || !(priv.includes(ru) || priv.includes(rv))) return;
      undo.edges.push([i, e]);
      const d = { ...e, connection: 1 }; delete d.separation; S.edges[i] = d;
    });
    replace(); draw(); readout();
    return { undo };
  }
  function restoreSwap(u) {
    for (const [id, lab] of u.labels) { const n = S.rg.nodes.find((q) => q.id === id); if (n) n.label = lab; }
    for (const [i, e] of u.edges) S.edges[i] = e;
    replace(); draw(); readout();
  }
  el('gt-t-swap').onclick = () => {
    const ab = needTwo(); if (!ab) return;
    const r = swapRooms(ab[0], ab[1]);
    if (r.error) { status(r.error, 'warn'); return; }
    pushStep('swap_rooms', { a: ab[0], b: ab[1] }, r.undo);
  };
  function adjacency(present) {
    const ab = needTwo(); if (!ab) return;
    const params = { u: ab[0], v: ab[1], present };
    const axis = el('gt-t-axis').value;
    if (present && axis) params.axis = axis;
    const same = (e) => (e.u === ab[0] && e.v === ab[1]) || (e.u === ab[1] && e.v === ab[0]);
    const had = S.edges.filter(same);
    const rgBefore = { pairs: JSON.parse(JSON.stringify(S.rg.pairs)), lines: JSON.parse(JSON.stringify(S.rg.lines)) };
    if (present && !had.length) { S.edges.push({ u: ab[0], v: ab[1], connection: 0, tools: true }); addPairWall(ab[0], ab[1], params.axis); }
    if (!present) { S.edges = S.edges.filter((e) => !same(e)); removePairWalls(ab[0], ab[1]); }
    pushStep('set_adjacency', params, { kind: 'adj', present, ab, had, rgBefore });
    replace(); renderT(); draw();
  }
  // Mirror of graph_tools._set_adjacency in the tab's relative grid (2026-11-18): the new pair gets one
  // wall at t 0.5 on the given axis, else the axis where the nodes are further apart; it joins a line on
  // that axis within 2% of the extent (placed coordinate), else a new line. Ids follow graph_tools
  // (_pair_index, _new_line_id: next index over wall ids / wall line ids).
  function addPairWall(u, v, axisGiven) {
    const pu = S.pos[u], pv = S.pos[v];
    const axis = axisGiven || (Math.abs(pv[0] - pu[0]) > Math.abs(pv[1] - pu[1]) ? 'x' : 'y');
    const a = AX(axis), o = 1 - a;
    const coord = pu[a] + 0.5 * (pv[a] - pu[a]);
    const bv = S.boundary.map((p) => p[a]);
    const radius = 0.02 * Math.max(Math.max(...bv) - Math.min(...bv), 1e-9);
    const allW = S.rg.pairs.flatMap((p) => p.walls);
    let pi = -1; for (const w of allW) { const m = /^p(\d+)w\d+$/.exec(w.id); if (m) pi = Math.max(pi, +m[1]); }
    // a trailing ' marks a display-only rename (see below); the index is the graph_tools one
    let li = -1; for (const w of allW) { const m = new RegExp(`^${axis}(\\d+)'*$`).exec(w.line); if (w.axis === axis && m) li = Math.max(li, +m[1]); }
    const placed = (S.placed ? S.placed.lines : []).filter((l) => l.axis === axis && l.walls.length && Math.abs(l.coordinate - coord) <= radius)
      .sort((p, q) => Math.abs(p.coordinate - coord) - Math.abs(q.coordinate - coord));
    let lineId;
    if (placed.length) lineId = placed[0].id;
    else {
      lineId = `${axis}${li + 1}`;
      if (S.rg.lines.some((l) => l.id === lineId)) lineId += "'";     // a wall-less rg line has that id; display name only
      S.rg.lines.push({ id: lineId, axis, coordinate: coord, fixed: false, walls: [] });
    }
    const wid = `p${pi + 1}w0`;
    const wall = { id: wid, axis, coord, a0: Math.min(pu[o], pv[o]), a1: Math.max(pu[o], pv[o]), t: 0.5, degenerate: false, line: lineId, added: true };
    S.rg.pairs.push({ id: `p${pi + 1}`, u, v, connection: 0, walls: [wall] });
    S.rg.lines.find((l) => l.id === lineId).walls.push(wid);
  }
  function removePairWalls(u, v) {
    const same = (p) => (p.u === u && p.v === v) || (p.u === v && p.v === u);
    const gone = new Set(S.rg.pairs.filter(same).flatMap((p) => p.walls.map((w) => w.id)));
    S.rg.pairs = S.rg.pairs.filter((p) => !same(p));
    const emptied = new Set();     // a line whose last walls go disappears, as its group does in the realiser
    for (const ln of S.rg.lines) {
      const left = ln.walls.filter((w) => !gone.has(w));
      if (left.length < ln.walls.length && !left.length) emptied.add(ln.id);
      ln.walls = left;
    }
    S.rg.lines = S.rg.lines.filter((ln) => !emptied.has(ln.id));
    for (const w of gone) delete S.tOv[w];
  }
  // set_connection: appends the step and sets the connection on the tab's live edge, so the live
  // sensors judge it too (as swap and adjacency change the live state); the server checks the
  // realised wall length on run. Undo restores the edge.
  el('gt-t-conn-set').onclick = () => {
    const ab = needTwo(); if (!ab) return;
    const type = el('gt-t-conn').value;
    const i = S.edges.findIndex((e) => (e.u === ab[0] && e.v === ab[1]) || (e.u === ab[1] && e.v === ab[0]));
    const before = i >= 0 ? { ...S.edges[i] } : null;
    if (i >= 0) {
      const e = { ...S.edges[i], connection: { wall: 0, door: 1, open: 2 }[type] };
      delete e.separation;                 // connection is authoritative once set here
      S.edges[i] = e;
    }
    pushStep('set_connection', { u: ab[0], v: ab[1], type }, { kind: 'conn', i, before });
    replace();
  };
  el('gt-t-adj-add').onclick = () => adjacency(true);
  el('gt-t-adj-rm').onclick = () => adjacency(false);
  el('gt-t-undo').onclick = () => {
    const st = S.steps.pop(); if (!st) return;
    if (!st.undo) {                    // applied by a run (agent or run button): nothing local to undo, re-run the rest
      if (!S.clearing) { S.run = null; showRun(); renderTools(); if (S.steps.length) runTools(); else { showSensors(); draw(); readout(); } }
      return;
    }
    const u = st.undo;
    if (u.kind === 'pos') S.pos[u.id] = u.from.slice();
    else if (u.kind === 'swap') restoreSwap(u);
    else if (u.kind === 'tov') {      // the slider override goes back to the last remaining step for this wall
      const prev = [...S.steps].reverse().find((q) => q.tool === 'set_t' && q.params.wall === u.wall);
      if (prev) S.tOv[u.wall] = prev.params.t; else delete S.tOv[u.wall];
      renderT();
    }
    else if (u.kind === 'adj') {
      const same = (e) => (e.u === u.ab[0] && e.v === u.ab[1]) || (e.u === u.ab[1] && e.v === u.ab[0]);
      S.edges = S.edges.filter((e) => !same(e)).concat(u.had);
      if (u.rgBefore) { S.rg.pairs = u.rgBefore.pairs; S.rg.lines = u.rgBefore.lines; renderT(); }
    }
    else if (u.kind === 'conn' && u.before) S.edges[u.i] = u.before;
    S.run = null; showRun(); showSensors(); replace(); renderTools(); draw(); readout();
  };
  el('gt-t-clear').onclick = () => {
    S.clearing = true;
    try { while (S.steps.length) el('gt-t-undo').onclick(); } finally { S.clearing = false; }
    S.run = null; showRun(); renderTools(); showSensors(); draw(); readout();
  };
  function renderTools() {
    el('gt-tsel').textContent = S.selNodes.length ? 'selected: ' + S.selNodes.join(', ') : 'click two nodes to select';
    const log = S.run && S.run.log ? S.run.log : [];
    el('gt-steps').textContent = S.steps.length ? S.steps.map((st, i) => {
      const l = log[i];
      const mark = !l ? '  ' : l.rejected ? 'X ' : 'ok';
      const by = !st.undo ? (S.agent && st.agent ? ' [agent, applied by run]' : ' [applied by run]') : '';
      const pr = Object.entries(st.params).map(([k, v]) => `${k}=${Array.isArray(v) ? '[' + v.map((q) => Number(q).toFixed(3)) + ']' : typeof v === 'number' ? Number(v).toFixed(3) : v}`).join(' ');
      return `${mark} ${i + 1}. ${st.tool} ${pr}${by}` + (l && l.rejected ? `\n     rejected: ${l.rejected}` : '') + (l && l.warnings && l.warnings.length ? `\n     ${l.warnings.join(' ')}` : '');
    }).join('\n') : 'no steps';
  }
  async function runTools() {
    if (!S.rg) return;
    const seq = ++S.runSeq;
    const typed = [];
    S.edgeTypes.forEach((t, k) => { if (t) typed.push({ edge_index: k, type: t }); });
    status('running steps…', 'warn');
    try {
      const { data } = await postJsonWithTimeout('/graph_tools/run', {
        fp: S.plans[S.rank], boundary: S.boundary, entrance_point: S.entrance, typed_edges: typed,
        requirements: S.req, expand_nodes: S.expand,
        steps: S.steps.map(({ tool, params }) => ({ tool, params })),
      }, { timeoutMs: 120000 });
      if (seq !== S.runSeq) return;
      if (data.error) throw new Error(data.error);
      S.run = data; el('gt-showresult').checked = true; syncWallsBox();
      status(`run: ${S.steps.length} step(s), sensors ${data.sensors.summary.passed}/${data.sensors.summary.total}` + (data.stopped_at !== null ? `, stopped at step ${data.stopped_at + 1}` : ''), data.stopped_at !== null ? 'warn' : 'ok');
    } catch (err) {
      if (seq !== S.runSeq) return;
      console.warn('graph tools run failed', err);
      S.run = { error: err.message };
      status(`run failed (${err.message})`, 'err');
    }
    renderTools(); showRun(); showSensors(); draw(); readout();
  }
  el('gt-t-run').onclick = runTools;

  // placement agent (POST /placement_agent/run): cli, local or replay of a recorded transcript.
  // The returned steps (rule steps first) replace the step list and run through /graph_tools/run.
  const modeSel = el('gt-a-mode');
  const syncMode = () => { el('gt-a-file').style.display = modeSel.value === 'replay' ? '' : 'none'; };
  modeSel.onchange = syncMode; syncMode();
  const sens = (s) => (s ? `${s.passed}/${s.total}` + (s.failing && s.failing.length ? ' (failing ' + s.failing.map((c) => c.sensor).join(', ') + ')' : '') : 'n/a');
  function showAgent() {
    const box = el('gt-agent'), d = S.agent;
    if (!d) { box.style.display = 'none'; box.textContent = ''; return; }
    box.style.display = 'block';
    const head = [`agent ${d.status}${d.reason ? ': ' + d.reason : ''}`,
      `sensors before ${sens(d.sensors_before)}; after ${sens(d.final_sensors)}${d.reverted ? '; REVERTED to the rule state' : ''}${d.claimed_solved_false ? '; solved claim false' : ''}`,
      `${d.steps.length} steps (${d.n_rule_steps} rule), fixed ${(d.checks_fixed || []).join(', ') || '-'}, broken ${(d.checks_broken || []).join(', ') || '-'}, ${d.wall_s} s`];
    if (d.search) head.push(`search: ${d.search.evaluated} states in ${d.search.wall_s} s${d.status === 'solved_by_search' ? ', solved' : ''}`);
    const rows = (d.turns || []).map((t, i) => {
      const pr = Object.entries(t.params || {}).map(([k, v]) => `${k}=${typeof v === 'number' ? Number(v).toFixed(3) : JSON.stringify(v)}`).join(' ');
      return `${t.accepted ? 'ok' : 'X '} ${i + 1}. ${t.tool} ${pr}\n     why: ${t.why || ''}\n     ${t.summary || ''}`;
    });
    box.textContent = head.concat(rows).join('\n');
  }
  async function runAgent() {
    if (!S.rg) { status('retrieve a plan first', 'warn'); return; }
    const mode = modeSel.value;
    const body = {
      fp: S.plans[S.rank], boundary: S.boundary, entrance_point: S.entrance, expand_nodes: S.expand, mode,
      typed_edges: S.edgeTypes.map((t, k) => (t ? { edge_index: k, type: t } : null)).filter(Boolean),
      requirements: S.req,
    };
    if (mode === 'replay') {
      const f = el('gt-a-file').files[0];
      if (!f) { status('replay: choose a transcript JSON file', 'warn'); return; }
      try { body.transcript = JSON.parse(await f.text()); } catch (err) { status('transcript is not JSON', 'err'); return; }
    }
    const seq = ++S.runSeq;
    const t0 = Date.now(), st = el('gt-a-status');
    const tick = () => { st.textContent = `agent ${mode} running ${Math.round((Date.now() - t0) / 1000)} s`; };
    tick(); const timer = setInterval(tick, 1000);
    el('gt-a-run').disabled = true;
    let data = null;
    try {
      ({ data } = await postJsonWithTimeout('/placement_agent/run', body, { timeoutMs: mode === 'cli' ? 330000 : mode === 'local' ? 1800000 : 120000 }));
      if (data.error) throw new Error(data.error);
    } catch (err) {
      if (seq === S.runSeq) { status(`agent failed (${err.message})`, 'err'); S.agent = { status: 'error', reason: err.message, steps: [], n_rule_steps: 0, turns: [], wall_s: Math.round((Date.now() - t0) / 1000) }; showAgent(); }
      data = null;
    } finally {
      clearInterval(timer); el('gt-a-run').disabled = false;
      if (seq === S.runSeq) st.textContent = '';
    }
    if (!data || seq !== S.runSeq) return;       // a newer request (agent or run) owns the panel
    S.agent = data;
    S.steps = data.steps.map(({ tool, params }) => ({ tool, params, undo: null, agent: true }));
    status(`agent ${data.status}: ${data.steps.length} step(s) loaded, running them`, data.status === 'solved' || data.status === 'no_handover' || data.status === 'solved_by_search' ? 'ok' : 'warn');
    showAgent(); renderTools();
    await runTools();
  }
  el('gt-a-run').onclick = runAgent;
  function showRun() {
    const box = el('gt-obs');
    const d = S.run;
    if (!d) { box.style.display = 'none'; box.innerHTML = ''; return; }
    box.style.display = 'block';
    if (d.error) { box.textContent = 'run failed: ' + d.error; return; }
    const o = d.observation, sm = o.sensors;
    const rows = Object.entries(o.rooms).map(([id, r]) => {
      const bad = r.failing.length > 0;
      return `<tr${bad ? ' style="color:var(--ds-magenta)"' : ''}><td>${esc(id)}</td><td>${esc(r.label)}</td><td>${f2(r.area_m2)}</td><td>${f2(r.min_side_m)}</td>` +
        `<td>${f2(r.min_edge_m)}</td><td>${f2(r.min_area_m2)}</td><td>${f2(r.norm_area_m2)}</td><td>${f2(r.size_ratio)}</td><td>${esc(r.failing.map((x) => x.sensor).join(', '))}</td></tr>`;
    }).join('');
    const rr = o.realiser;
    const init = d.initial;
    box.innerHTML = `<div><b>observation</b> sensors ${sm.passed}/${sm.total} gates_pass ${sm.gates_pass} (before steps ${init.passed}/${init.total})` +
      `${sm.failing.length ? ' &middot; failing: ' + esc(sm.failing.map((c) => c.sensor + ' [' + c.failing_rooms.join(',') + ']').join(', ')) : ''}</div>` +
      `<table style="border-collapse:collapse;margin-top:4px"><thead><tr style="color:var(--muted)"><th>room</th><th>label</th><th>area m2</th><th>min side m</th><th>min edge m</th><th>min area m2</th><th>norm m2</th><th>ratio</th><th>failing</th></tr></thead><tbody>${rows}</tbody></table>` +
      `<div style="margin-top:4px;color:var(--muted)">dropped ${rr.dropped.length}, split ${rr.split_regions.length}, dropped connections ${rr.dropped_connections.length}, unmet ${rr.unmet.length}, adjacency not realised ${rr.adjacency_not_realised.length}` +
      `${rr.adjacency_not_realised.length ? ' (' + esc(rr.adjacency_not_realised.map((a) => a.u + '-' + a.v).join(', ')) + ')' : ''}</div>`;
  }

  // readout
  function readout() {
    const box = el('gt-readout');
    if (resultOn()) {
      const o = S.hoverRoom ? S.run.observation.rooms[S.hoverRoom] : null;
      if (!o) { box.textContent = 'hover a room (run result)'; return; }
      box.textContent = [`room ${S.hoverRoom} ${o.label || ''} (run result): ${o.failing.length ? o.failing.length + ' check(s) fail' : 'no check fails'}`,
        `area ${f2(o.area_m2)} m2, min side ${f2(o.min_side_m)} m, min edge ${f2(o.min_edge_m)} m, min area ${f2(o.min_area_m2)} m2`,
        ...o.failing.map((c) => `FAIL ${c.sensor}  margin ${f2(c.margin)}  ${c.text || ''}`)].join('\n');
      return;
    }
    const h = S.hover;
    if (!h && S.hoverRoom && S.sensors && S.sensors.rooms && S.sensors.rooms[S.hoverRoom]) {
      const id = S.hoverRoom, r = S.sensors.rooms[id];
      const lab = (S.rg.nodes.find((n) => n.id === id) || {}).label;
      const rows = r.checks.map((c) => `${c.ok ? 'ok  ' : 'FAIL'} ${c.sensor} (${c.kind})  margin ${c.margin === null || c.margin === undefined ? 'n/a' : Number(c.margin).toFixed(2)}${c.ok ? '' : '  ' + c.text}`);
      box.textContent = [`room ${id}${lab ? ' ' + lab : ''}: ${r.ok ? 'no check fails' : r.failing.length + ' check(s) fail'}`, ...rows].join('\n');
      return;
    }
    if (!h || !S.rg) { box.textContent = 'hover a line or a room'; return; }
    const out = [];
    const allWalls = S.rg.pairs.flatMap((p) => p.walls.map((w) => ({ p, w })));
    const hit = h.kind === 'line' ? null : allWalls.find((x) => x.w.id === h.id);
    const line = S.rg.lines.find((l) => l.id === (h.kind === 'line' ? h.id : hit.w.line));
    const placed = S.placed.lines.find((l) => l.id === line.id);
    out.push(`line ${line.id} (${line.axis}) ${line.fixed ? 'FIXED' : 'free'}  source ${line.coordinate.toFixed(4)}  now ${placed.coordinate.toFixed(4)}`);
    const fmt = ({ p, w }) => {
      const seg = S.placed.segments.find((s) => s.wall === w.id);
      return `${w.id} pair ${p.id} ${p.u}-${p.v}  t=${w.t === null ? 'n/a' : w.t.toFixed(3)}${w.degenerate ? '  DEGENERATE' : ''}  at ${seg.coordinate.toFixed(4)}${seg.violation ? '  ORDER' : ''}`;
    };
    for (const wid of line.walls) out.push(fmt(allWalls.find((x) => x.w.id === wid)));
    if (!line.walls.length) out.push('no walls on this line');
    if (hit) {
      const others = hit.p.walls.filter((w) => w.id !== hit.w.id);
      out.push(`wall ${hit.w.id}: pair ${hit.p.id} ${hit.p.u}-${hit.p.v}; ` + (others.length ? 'other walls of the pair: ' + others.map((w) => `${w.id} (${w.axis}, line ${w.line})`).join(', ') : 'no other walls in the pair'));
    }
    box.textContent = out.join('\n');
  }

  // interaction
  const mouse = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  function hitNode(sx, sy) {
    if (!S.rg) return null;
    if (resultOn()) {
      for (const n of S.run.spec_nodes) { const p = (S.run.node_pos || {})[n.id] || n.pos; const [x, y] = W2S(...p); if (Math.hypot(x - sx, y - sy) <= 10) return String(n.id); }
      return null;
    }
    for (const n of S.rg.nodes) { const [x, y] = W2S(...S.pos[n.id]); if (Math.hypot(x - sx, y - sy) <= 10) return n.id; }
    return null;
  }
  function hitLine(sx, sy) {
    if (!S.placed) return null;
    let best = null, bd = 7;
    const { x0, x1, y0, y1 } = S.view;
    if (S.mode === 'line') {
      for (const ln of S.placed.lines) {
        const d = ln.axis === 'x' ? Math.abs(W2S(ln.coordinate, y0)[0] - sx) : Math.abs(W2S(x0, ln.coordinate)[1] - sy);
        const [wx, wy] = S2W(sx, sy);
        const inside = ln.axis === 'x' ? wy >= y0 && wy <= y1 : wx >= x0 && wx <= x1;
        if (inside && d < bd) { bd = d; best = { kind: 'line', id: ln.id }; }
      }
    } else {
      for (const s of S.placed.segments) {
        const [wx, wy] = S2W(sx, sy);
        const along = s.axis === 'x' ? wy : wx;
        if (along < s.a0 || along > s.a1) continue;
        const d = s.axis === 'x' ? Math.abs(W2S(s.coordinate, 0)[0] - sx) : Math.abs(W2S(0, s.coordinate)[1] - sy);
        if (d < bd) { bd = d; best = { kind: 'seg', id: s.wall }; }
      }
    }
    return best;
  }
  canvas.addEventListener('wheel', (e) => {
    if (!S.view) return;
    e.preventDefault();
    const [mx, my] = mouse(e);
    const z = S.zoom;
    const s = Math.min(40, Math.max(0.2, z.s * Math.exp(-e.deltaY * 0.0015)));
    const f = s / z.s;                                   // zoom about the cursor
    S.zoom = { s, px: mx - f * (mx - z.px), py: my - f * (my - z.py) };
    applyZoom(); draw();
  }, { passive: false });
  canvas.addEventListener('auxclick', (e) => { if (e.button === 1) e.preventDefault(); });
  canvas.onmousedown = (e) => {
    if (e.button === 1) {                                // middle button: pan
      e.preventDefault();
      const [sx, sy] = mouse(e);
      S.pan = { sx, sy, px: S.zoom.px, py: S.zoom.py };
      canvas.style.cursor = 'move';
      return;
    }
    if (e.button !== 0) return;
    const [sx, sy] = mouse(e);
    const id = hitNode(sx, sy);
    S.downNode = !!id;
    if (id) { S.drag = { id, start: S.pos[id].slice(), sx, sy, moved: false }; canvas.style.cursor = 'grabbing'; draw(); }
  };
  canvas.onclick = (e) => {
    if (S.downNode) { S.downNode = false; return; }
    const [sx, sy] = mouse(e);
    if (hitNode(sx, sy)) return;
    const ed = hitEdge(sx, sy);
    if (!ed) return;
    const p = S.rg.pairs.find((q) => (q.u === ed.u && q.v === ed.v) || (q.u === ed.v && q.v === ed.u));
    S.sel = { u: ed.u, v: ed.v, pair: p ? p.id : null };
    renderT(); draw();
  };
  canvas.onmousemove = (e) => {
    const [sx, sy] = mouse(e);
    if (S.pan) {
      S.zoom = { s: S.zoom.s, px: S.pan.px + sx - S.pan.sx, py: S.pan.py + sy - S.pan.sy };
      applyZoom(); draw();
      return;
    }
    if (S.drag) {
      if (Math.hypot(sx - S.drag.sx, sy - S.drag.sy) >= 3 && !S.drag.moved) {
        S.drag.moved = true;
        if (S.run) { S.run = null; showRun(); renderTools(); showSensors(); }      // a manual edit returns to the local state
      }
      S.pos[S.drag.id] = S2W(sx, sy);
      replace(); draw(); readout();
      return;
    }
    const on = resultOn();
    const h = on ? null : hitLine(sx, sy);
    const [wx, wy] = S2W(sx, sy);
    const room = on ? runRoomAt(wx, wy) : (S.cells ? S.cells.roomAt(wx, wy) : null);
    const changed = JSON.stringify(h) !== JSON.stringify(S.hover) || room !== S.hoverRoom;
    S.hover = h; S.hoverRoom = room;
    canvas.style.cursor = hitNode(sx, sy) ? 'grab' : 'default';
    if (changed) { draw(); readout(); }
  };
  const endDrag = () => {
    if (S.pan) { S.pan = null; canvas.style.cursor = 'default'; }
    if (S.drag) {
      const d = S.drag;
      S.drag = null; canvas.style.cursor = 'default';
      if (!d.moved) { S.pos[d.id] = d.start; replace(); toggleSelect(d.id); return; }     // a click selects, it does not move (lines and cells recomputed at the start position)
      if (el('gt-rec').checked) recordMove(d.id, d.start, S.pos[d.id].slice());
      draw();
      if (el('gt-auto').checked) generate();
    }
  };
  canvas.onmouseup = endDrag;
  canvas.onmouseleave = endDrag;
  window.addEventListener('resize', () => { if (panel.style.display !== 'none') { fitView(); draw(); } });

  // test hook: lets the e2e script read the live state without a debug route
  window.__gridTest = { state: S, resultModel, wallStats: () => { const g = wallsOn() ? runWalls() : null; return g ? { polygons: g.wallPolygons.length, doors: g.doors.length, windows: (g.windows || []).length } : null; }, placeLines, computeCells, generate, runSensors, runTools, runAgent, toggleSelect };

  refreshLibrary(); renderTools();
  return {
    onShow() {
      refreshLibrary();
      if (!S.boundary) adoptAppBoundary('from left panel', true);
      fitView(); draw(); readout();
    },
    // left-panel library load while this tab is open: take the boundary and retrieve
    onAppBoundaryLoaded() {
      if (panel.style.display === 'none') return;
      if (adoptAppBoundary('from left panel', true)) el('gt-retrieve').click();
    },
  };
}
