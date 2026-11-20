// E2E for the grid test tab (2026-11-17). Real assertions; exit 1 on any failure.
// Uses already-running servers (does not start or stop them).
// Env: APP_URL (http://127.0.0.1:5173), LIB (boundary_library.json with an entrance),
//      BOUNDARY (name in the library, default test_boundary_005b), OUT_DIR, PLAYWRIGHT_PATH.
// Exit: 0 pass, 1 assertion failed, 3 Playwright not found.
const fs = require('fs');
const os = require('os');
const path = require('path');

function findPlaywright() {
  const cands = [];
  if (process.env.PLAYWRIGHT_PATH) cands.push(process.env.PLAYWRIGHT_PATH);
  const npx = path.join(os.homedir(), '.npm', '_npx');
  if (fs.existsSync(npx)) for (const d of fs.readdirSync(npx)) cands.push(path.join(npx, d, 'node_modules', 'playwright'));
  for (const c of cands) { try { return require(c); } catch (e) { /* next */ } }
  return null;
}
const pw = findPlaywright();
if (!pw) { console.error('E2E FAIL: Playwright not found.'); process.exit(3); }

const APP = process.env.APP_URL || 'http://127.0.0.1:5173';
const LIB = process.env.LIB || path.resolve(__dirname, '../../../test-boundaries/boundary_library.json');
const NAME = process.env.BOUNDARY || 'test_boundary_005b';
const OUT = process.env.OUT_DIR || '/tmp/gt_shots';
fs.mkdirSync(OUT, { recursive: true });
let failed = 0;
const check = (name, ok, detail) => { if (!ok) failed++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${!ok && detail !== undefined ? ' :: ' + String(detail).slice(0, 300) : ''}`); };

(async () => {
  const browser = await pw.chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text().slice(0, 200)); });
  page.on('pageerror', (e) => errors.push('pageerror ' + String(e.message).slice(0, 200)));
  try {
    await page.goto(`${APP}/?dev=true`);
    await page.waitForTimeout(1200);
    await page.setInputFiles('#fi-import-library', LIB);   // fills the same localStorage library the sidebar uses
    await page.waitForTimeout(500);
    await page.click('#tab-grid');
    await page.waitForTimeout(400);
    check('record steps is on by default', await page.isChecked('#gt-rec'));
    await page.uncheck('#gt-rec');        // the live-view checks below must not record steps
    check('grid tab panel visible', await page.isVisible('#panel-gridtest'));
    check('unit panel hidden', !(await page.isVisible('#panel-2d')));
    const idx = await page.evaluate((n) => [...document.querySelectorAll('#gt-lib option')].findIndex((o) => o.textContent === n) - 1, NAME);
    check(`library lists ${NAME}`, idx >= 0, idx);
    await page.selectOption('#gt-lib', String(idx));
    await page.waitForTimeout(300);
    const ret = page.waitForResponse((r) => r.url().endsWith('/relative_grid'), { timeout: 60000 });
    await page.click('#gt-retrieve');
    const rg = await ret;
    check('/relative_grid 200', rg.status() === 200, rg.status());
    await page.waitForTimeout(500);
    const info = await page.evaluate(() => {
      const s = window.__gridTest.state;
      return { nodes: s.rg.nodes.length, pairs: s.rg.pairs.length, lines: s.rg.lines.length, ranks: document.querySelectorAll('#gt-rank option').length,
               free: s.rg.lines.filter((l) => !l.fixed).length, expanded: s.rg.expand_nodes, slash: s.rg.nodes.some((n) => n.id.includes('/')),
               walls: s.rg.pairs.every((p) => Array.isArray(p.walls) && p.walls.length > 0 && p.walls.every((w, k) => w.id === p.id + 'w' + k)),
               lineWalls: s.rg.lines.every((l) => Array.isArray(l.walls) && !('pairs' in l)),
               status: document.getElementById('gt-status').textContent };
    });
    check('rank 1 loaded with nodes, pairs, lines', info.nodes > 2 && info.pairs > 1 && info.lines > 4, JSON.stringify(info));
    check('expanded nodes checked by default; node ids are node-level', info.expanded === true && info.slash && await page.isChecked('#gt-expand'), JSON.stringify(info));
    check('pairs carry walls lists with ids <pair>w<k>; lines list wall ids', info.walls && info.lineWalls, JSON.stringify(info));
    check('status line has "pairs with 2+ walls"', /pairs with 2\+ walls: \d+/.test(info.status), info.status);
    check('rank list has several plans', info.ranks > 1, info.ranks);
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_1_loaded.png') });

    // node screen position, drag one that sits on a free line
    const target = await page.evaluate(() => {
      const s = window.__gridTest.state, rg = s.rg, r = document.getElementById('gt-canvas').getBoundingClientRect();
      const free = rg.lines.filter((l) => !l.fixed && l.walls.length);
      const p = rg.pairs.find((q) => q.walls.some((w) => !w.degenerate && free.some((l) => l.id === w.line)));
      const w = p.walls.find((x) => !x.degenerate && free.some((l) => l.id === x.line));
      const line = free.find((l) => l.id === w.line);
      const pos = s.pos[p.u];
      return { id: p.u, line: line.id, before: line.coordinate, axis: line.axis,
               sx: r.left + s.view.k * pos[0] + s.view.ox, sy: r.top + s.view.k * pos[1] + s.view.oy };
    });
    await page.mouse.move(target.sx, target.sy);
    await page.mouse.down();
    await page.mouse.move(target.sx + 40, target.sy + 40, { steps: 8 });
    const during = await page.evaluate((t) => window.__gridTest.state.placed.lines.find((l) => l.id === t.line).coordinate, target);
    await page.mouse.up();
    check(`line ${target.line} (${target.axis}) moved when node ${target.id} was dragged`, Math.abs(during - target.before) > 1e-4, `${target.before} -> ${during}`);
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_2_dragged_line.png') });

    // JS placement against the python rule at the dragged state: re-derive with the stored pairs
    const cmp = await page.evaluate(() => {
      const s = window.__gridTest.state, rg = s.rg;
      let worst = 0;
      for (const ln of s.placed.lines) {
        if (ln.fixed) continue;
        const allW = rg.pairs.flatMap((p) => p.walls.map((w) => ({ p, w })));
        const ps = ln.walls.map((i) => allW.find((x) => x.w.id === i)).filter((x) => !x.w.degenerate).map((x) => ({ ...x.w, u: x.p.u, v: x.p.v }));
        const m = ps.reduce((a, p) => { const k = p.axis === 'x' ? 0 : 1; const nu = s.pos[p.u][k], nv = s.pos[p.v][k];
          const ou = rg.nodes.find((n) => n.id === p.u).pos[k], ov = rg.nodes.find((n) => n.id === p.v).pos[k];
          return a + ((p.coord + (1 - p.t) * (nu - ou) + p.t * (nv - ov))); }, 0) / ps.length;
        const mean0 = ps.reduce((a, p) => a + p.coord, 0) / ps.length;
        worst = Math.max(worst, Math.abs(ln.coordinate - (m + (ln.coordinate - m) * 0 + (rg.lines.find((l) => l.id === ln.id).coordinate - mean0))));
      }
      return worst;
    });
    check('line mode equals mean of pair interpolations + clustering offset', cmp < 1e-9, cmp);

    // per pair mode: segments differ per pair on a shared line, hover readout fills
    await page.check('input[name="gt-mode"][value="pair"]');
    await page.waitForTimeout(200);
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_3_pair_mode.png') });
    const pairInfo = await page.evaluate(() => window.__gridTest.state.placed.mode);
    check('mode switched to pair', pairInfo === 'pair', pairInfo);
    await page.check('input[name="gt-mode"][value="line"]');

    // hover readout
    const hov = await page.evaluate(() => {
      const s = window.__gridTest.state, r = document.getElementById('gt-canvas').getBoundingClientRect();
      const ln = s.placed.lines.find((l) => !l.fixed && l.walls.length && l.axis === 'x') || s.placed.lines.find((l) => !l.fixed && l.walls.length);
      const mid = ln.axis === 'x' ? [ln.coordinate, (s.view.y0 + s.view.y1) / 2] : [(s.view.x0 + s.view.x1) / 2, ln.coordinate];
      return { sx: r.left + s.view.k * mid[0] + s.view.ox, sy: r.top + s.view.k * mid[1] + s.view.oy, id: ln.id };
    });
    await page.mouse.move(hov.sx + 30, hov.sy);
    await page.mouse.move(hov.sx, hov.sy);
    await page.waitForTimeout(200);
    const txt = await page.textContent('#gt-readout');
    check('hover readout names the line and its walls with pair and t', txt.includes(`line ${hov.id}`) && /t=/.test(txt) && /pair p\d+/.test(txt), txt);

    // drag a node far along its pair's axis so its line passes a neighbour
    const node = await page.evaluate(() => { const s = window.__gridTest.state, r = document.getElementById('gt-canvas').getBoundingClientRect();
      const p = s.rg.pairs.find((q) => q.walls.some((w) => !w.degenerate && s.rg.lines.find((l) => l.id === w.line && !l.fixed)));
      const w = p.walls.find((x) => !x.degenerate && s.rg.lines.find((l) => l.id === x.line && !l.fixed));
      const [x, y] = s.pos[p.u]; return { axis: w.axis, sx: r.left + s.view.k * x + s.view.ox, sy: r.top + s.view.k * y + s.view.oy }; });
    await page.mouse.move(node.sx, node.sy);
    await page.mouse.down();
    await page.mouse.move(node.axis === 'x' ? node.sx + 600 : node.sx, node.axis === 'x' ? node.sy : node.sy + 450, { steps: 12 });
    await page.mouse.up();
    const warn = await page.textContent('#gt-warn');
    const red = await page.evaluate(() => window.__gridTest.state.placed.lines.some((l) => l.violation));
    check('passing a neighbour line shows a warning and flags it red', /passes/.test(warn) && red, warn);
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_4_warning.png') });

    // reset nodes returns the source coordinates exactly
    await page.click('#gt-reset');
    await page.waitForTimeout(200);
    const exact = await page.evaluate(() => { const s = window.__gridTest.state;
      return s.placed.lines.every((l, i) => l.coordinate === s.rg.lines[i].coordinate) && s.placed.warnings.length === 0; });
    check('reset nodes restores source line coordinates exactly', exact);

    // expanded nodes off: the grid is re-requested with plain room nodes
    const off = page.waitForResponse((r) => r.url().endsWith('/relative_grid'), { timeout: 60000 });
    await page.uncheck('#gt-expand');
    const offRes = await off;
    check('unchecking expanded nodes re-requests /relative_grid', offRes.status() === 200 && JSON.parse(offRes.request().postData()).expand_nodes === false, offRes.status());
    await page.waitForTimeout(400);
    const plain = await page.evaluate(() => { const s = window.__gridTest.state; return { n: s.rg.nodes.length, slash: s.rg.nodes.some((x) => x.id.includes('/')), rank: s.rank }; });
    check('collapsed graph has no node-level ids and fewer nodes', !plain.slash && plain.n < info.nodes && plain.rank === 0, JSON.stringify(plain));
    await page.check('#gt-expand');
    await page.waitForTimeout(800);
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_5_expanded.png') });

    // live cells, sensors, t per wall (2026-11-17)
    await page.click('#gt-reset');
    await page.waitForResponse((r) => r.url().endsWith('/relative_grid/sensors'), { timeout: 30000 });
    await page.waitForTimeout(400);
    check('show cells on by default, show source rooms off', await page.isChecked('#gt-showcells') && !(await page.isChecked('#gt-showsrc')));
    const cinfo = await page.evaluate(() => {
      const s = window.__gridTest.state, c = s.cells;
      const area = (pl) => { let a = 0; for (let q = 0; q < pl.length; q++) { const [x1, y1] = pl[q], [x2, y2] = pl[(q + 1) % pl.length]; a += x1 * y2 - x2 * y1; } return Math.abs(a / 2); };
      const regs = Object.values(c.regions);
      const covered = regs.reduce((a, r) => a + r.area, 0);
      return { regions: regs.length, nodes: s.rg.nodes.length, covered, boundary: area(s.boundary), nx: c.nx, ny: c.ny,
               seeded: s.rg.nodes.every((n) => c.roomAt(s.pos[n.id][0], s.pos[n.id][1]) !== null) };
    });
    check('cells: regions exist and their areas sum to the boundary area', cinfo.regions > 2 && Math.abs(cinfo.covered - cinfo.boundary) < 1e-9, JSON.stringify(cinfo));
    const px = await page.evaluate(() => {
      const s = window.__gridTest.state, cv = document.getElementById('gt-canvas'), g = cv.getContext('2d');
      const id = Object.keys(s.cells.regions)[0], reg = s.cells.regions[id];
      const sx = (s.view.k * reg.centre[0] + s.view.ox) * s.dpr, sy = (s.view.k * reg.centre[1] + s.view.oy) * s.dpr;
      const d = g.getImageData(Math.round(sx) + 14 * s.dpr, Math.round(sy), 1, 1).data;   // beside the badge: cell fill
      const bg = g.getImageData(2, 2, 1, 1).data;
      return { fill: [d[0], d[1], d[2], d[3]], bg: [bg[0], bg[1], bg[2], bg[3]] };
    });
    check('cell fill is painted inside the boundary', px.fill[3] > 0 && px.fill.join() !== px.bg.join(), JSON.stringify(px));
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_9_cells.png') });
    const sens = await page.evaluate(() => { const d = window.__gridTest.state.sensors; return { n: Object.keys(d.rooms).length, sum: d.summary, text: document.getElementById('gt-sensors').textContent }; });
    check('sensor summary line shows passed/total and gates_pass', sens.n > 2 && /sensors \d+\/\d+\s+gates_pass (true|false)/.test(sens.text), JSON.stringify(sens));
    const badge = await page.evaluate(() => {
      const s = window.__gridTest.state, cv = document.getElementById('gt-canvas'), g = cv.getContext('2d');
      const out = [];
      for (const [id, reg] of Object.entries(s.cells.regions)) {
        const r = s.sensors.rooms[id]; if (!r) continue;
        const d = g.getImageData(Math.round((s.view.k * reg.centre[0] + s.view.ox) * s.dpr) - (r.ok ? 4 : 0), Math.round((s.view.k * reg.centre[1] + s.view.oy) * s.dpr) - (r.ok ? 0 : 6) * s.dpr, 1, 1).data;
        out.push({ id, ok: r.ok, rgb: [d[0], d[1], d[2]] });
      }
      return out;
    });
    const near = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]) < 90;   // pill edges are antialiased
    check('a badge is drawn per room: green when ok, red when a check fails', badge.length > 2 && badge.every((b) => near(b.rgb, b.ok ? [22, 163, 74] : [220, 38, 38])), JSON.stringify(badge));
    // hover a room: readout lists its checks and margins
    const hr = await page.evaluate(() => { const s = window.__gridTest.state, r = document.getElementById('gt-canvas').getBoundingClientRect();
      const pts = Object.entries(s.cells.regions).map(([id, reg]) => ({ id, reg }));
      for (const { id, reg } of pts) for (const [dx, dy] of [[0.012, 0.012], [-0.012, 0.012], [0.012, -0.012], [-0.012, -0.012]]) {
        const x = reg.centre[0] + dx, y = reg.centre[1] + dy;
        if (s.cells.roomAt(x, y) !== id) continue;
        const sx = s.view.k * x + s.view.ox, sy = s.view.k * y + s.view.oy;
        const near = s.placed.lines.some((l) => Math.abs(l.axis === 'x' ? s.view.k * l.coordinate + s.view.ox - sx : s.view.k * l.coordinate + s.view.oy - sy) < 9);
        if (!near) return { id, sx: r.left + sx, sy: r.top + sy };
      }
      return null; });
    if (hr) { await page.mouse.move(hr.sx - 20, hr.sy); await page.mouse.move(hr.sx, hr.sy); await page.waitForTimeout(150);
      const rt = await page.textContent('#gt-readout');
      check('hover a room lists its checks with margins', rt.includes(`room ${hr.id}`) && /margin/.test(rt) && /daylight|min_room_size/.test(rt), rt); }
    else check('hover a room lists its checks with margins', false, 'no free spot found');

    // select a graph edge, move a t slider, the line moves; reset
    const ed = await page.evaluate(() => { const s = window.__gridTest.state, r = document.getElementById('gt-canvas').getBoundingClientRect();
      for (const e of s.edges) {
        const p = s.rg.pairs.find((q) => (q.u === e.u && q.v === e.v) || (q.u === e.v && q.v === e.u));
        const w = p && p.walls.find((x) => !x.degenerate && !s.rg.lines.find((l) => l.id === x.line).fixed);
        if (!w) continue;
        const a = s.pos[e.u], b = s.pos[e.v];
        const sx = s.view.k * (a[0] + b[0]) / 2 + s.view.ox, sy = s.view.k * (a[1] + b[1]) / 2 + s.view.oy;
        if (s.rg.nodes.some((n) => Math.hypot(s.view.k * s.pos[n.id][0] + s.view.ox - sx, s.view.k * s.pos[n.id][1] + s.view.oy - sy) < 14)) continue;
        return { sx: r.left + sx, sy: r.top + sy, wall: w.id, line: w.line, pair: p.id, t0: w.t };
      }
      return null; });
    check('found a graph edge with a movable wall', !!ed);
    await page.mouse.click(ed.sx, ed.sy);
    await page.waitForTimeout(200);
    const tp = await page.evaluate((id) => { const i = document.querySelector(`input[data-wall="${id}"]`); return i ? { min: +i.min, max: +i.max, step: +i.step, txt: document.getElementById('gt-tpanel').textContent } : null; }, ed.wall);
    check('clicking the edge opens the t panel with a slider per wall (range, step 0.005)', !!tp && Math.abs(tp.min - (Math.min(0, ed.t0) - 0.25)) < 1e-9 && Math.abs(tp.max - (Math.max(1, ed.t0) + 0.25)) < 1e-9 && tp.step === 0.005 && /source t/.test(tp.txt), JSON.stringify(tp));
    const lineBefore = await page.evaluate((l) => window.__gridTest.state.placed.lines.find((x) => x.id === l).coordinate, ed.line);
    const sreq = page.waitForResponse((r) => r.url().endsWith('/relative_grid/sensors'), { timeout: 30000 });
    await page.evaluate((id) => { const i = document.querySelector(`input[data-wall="${id}"]`); i.value = String(Math.min(+i.max, +i.min + (+i.max - +i.min) * 0.9)); i.dispatchEvent(new Event('input', { bubbles: true })); }, ed.wall);
    const lineAfter = await page.evaluate((l) => window.__gridTest.state.placed.lines.find((x) => x.id === l).coordinate, ed.line);
    check('moving the t slider moves the line (live, before any server answer)', Math.abs(lineAfter - lineBefore) > 1e-4 && Object.keys(await page.evaluate(() => window.__gridTest.state.tOv)).includes(ed.wall), `${lineBefore} -> ${lineAfter}`);
    const sr = await sreq;
    check('slider change triggers a debounced /relative_grid/sensors call with the new regions', sr.status() === 200, sr.status());
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_10_t_slider.png') });
    await page.click('#gt-tpair-reset');
    const lineReset = await page.evaluate((l) => window.__gridTest.state.placed.lines.find((x) => x.id === l).coordinate, ed.line);
    check('reset t (this pair) restores the line', Math.abs(lineReset - lineBefore) < 1e-12 && Object.keys(await page.evaluate(() => window.__gridTest.state.tOv)).length === 0, `${lineBefore} vs ${lineReset}`);
    await page.evaluate((id) => { const i = document.querySelector(`input[data-wall="${id}"]`); i.value = i.max; i.dispatchEvent(new Event('input', { bubbles: true })); }, ed.wall);
    await page.click('#gt-reset');
    check('reset nodes leaves t overrides alone', Object.keys(await page.evaluate(() => window.__gridTest.state.tOv)).length === 1);
    await page.click('#gt-tall-reset');
    check('reset all clears every t override', Object.keys(await page.evaluate(() => window.__gridTest.state.tOv)).length === 0);
    await page.waitForResponse((r) => r.url().endsWith('/relative_grid/sensors'), { timeout: 30000 }).catch(() => {});

    // generate (phase A2): button, panel, outlines, auto on release, dragging not blocked
    check('generate button enabled, auto off by default, show generated on',
      !(await page.$eval('#gt-generate', (b) => b.disabled)) && !(await page.isChecked('#gt-auto')) && await page.isChecked('#gt-showgen'));
    const g1 = page.waitForResponse((r) => r.url().endsWith('/relative_grid/generate'), { timeout: 120000 });
    await page.click('#gt-generate');
    const gr = await g1;
    check('/relative_grid/generate 200 (unmoved nodes)', gr.status() === 200, gr.status());
    await page.waitForFunction(() => /lines met \d+ of \d+/.test(document.getElementById('gt-genpanel').textContent), null, { timeout: 20000 });
    const gp = await page.textContent('#gt-genpanel');
    const gi = await page.evaluate(() => { const g = window.__gridTest.state.gen; return { rooms: g.rooms.length, landing: g.landing.length, sens: !!g.sensors.summary }; });
    check('panel shows sensors, lines met k of n and per-line misses', /sensors \d+\/\d+/.test(gp) && /lines met \d+ of \d+/.test(gp) && /\d+ mm|no edge/.test(gp), gp);
    check('generated rooms returned and landing list non-empty', gi.rooms > 2 && gi.landing > 0 && gi.sens, JSON.stringify(gi));
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_6_generated.png') });
    await page.uncheck('#gt-showgen');
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_7_generated_hidden.png') });
    await page.check('#gt-showgen');
    // drag stays live while a generate request runs
    const nd = await page.evaluate(() => { const s = window.__gridTest.state, r = document.getElementById('gt-canvas').getBoundingClientRect();
      const n = s.rg.nodes.find((q) => q.id.endsWith('primary')) || s.rg.nodes[0]; const p = s.pos[n.id];
      return { id: n.id, sx: r.left + s.view.k * p[0] + s.view.ox, sy: r.top + s.view.k * p[1] + s.view.oy, x: p[0] }; });
    await page.check('#gt-auto');
    const g2 = page.waitForResponse((r) => r.url().endsWith('/relative_grid/generate'), { timeout: 120000 });
    await page.mouse.move(nd.sx, nd.sy);
    await page.mouse.down();
    await page.mouse.move(nd.sx + 12, nd.sy, { steps: 4 });
    await page.mouse.up();                       // auto on release starts a generate
    await page.mouse.move(nd.sx + 12, nd.sy);
    await page.mouse.down();
    await page.mouse.move(nd.sx + 24, nd.sy, { steps: 4 });
    const during2 = await page.evaluate((id) => window.__gridTest.state.pos[id][0], nd.id);
    await page.mouse.up();
    check('node still draggable while generating', during2 > nd.x, `${nd.x} -> ${during2}`);
    const gr2 = await g2;
    check('auto on release posted /relative_grid/generate with the moved node', gr2.status() === 200 && Object.keys(JSON.parse(gr2.request().postData()).node_pos).includes(nd.id), gr2.status());
    await page.waitForTimeout(3000);
    const p2 = await page.textContent('#gt-genpanel');
    check('panel refilled after a moved generate', /lines met \d+ of \d+|no plan:/.test(p2), p2);
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_8_auto_generated.png') });
    await page.uncheck('#gt-auto');

    // graph tools panel (2026-11-18): select nodes, record steps, swap, adjacency, undo, run, observation
    await page.click('#gt-reset');
    await page.waitForTimeout(300);
    check('tools panel present: record off, no steps', !(await page.isChecked('#gt-rec')) && (await page.textContent('#gt-steps')) === 'no steps');
    const nodeXY = (id) => page.evaluate((i) => { const s = window.__gridTest.state, r = document.getElementById('gt-canvas').getBoundingClientRect();
      const p = s.pos[i]; return { sx: r.left + s.view.k * p[0] + s.view.ox, sy: r.top + s.view.k * p[1] + s.view.oy }; }, id);
    const clickNode = async (id) => { const q = await nodeXY(id); await page.mouse.move(q.sx, q.sy); await page.mouse.down(); await page.mouse.up(); };
    const ids = await page.evaluate(() => { const s = window.__gridTest.state; const lab = (l) => s.rg.nodes.find((n) => n.label === l);
      const a = lab('kitchen') || s.rg.nodes[1], b = lab('bedroom') || s.rg.nodes[2];
      const adj = (u, v) => s.edges.some((e) => (e.u === u && e.v === v) || (e.u === v && e.v === u));
      let pair = null;
      for (const n of s.rg.nodes) for (const m of s.rg.nodes) if (!pair && n.id < m.id && !adj(n.id, m.id)) pair = [n.id, m.id];
      return { a: a.id, b: b.id, pair }; });
    await clickNode(ids.a);
    await clickNode(ids.b);
    const sel = await page.evaluate(() => ({ sel: window.__gridTest.state.selNodes.slice(), txt: document.getElementById('gt-tsel').textContent, pos: JSON.stringify(window.__gridTest.state.pos) }));
    check('clicking a node selects it without moving it; two nodes selected', sel.sel.length === 2 && /selected: /.test(sel.txt) && sel.pos === (await page.evaluate(() => JSON.stringify(window.__gridTest.state.pos))), JSON.stringify(sel.sel));
    const posA0 = await page.evaluate((i) => window.__gridTest.state.pos[i].slice(), ids.a);
    const posB0 = await page.evaluate((i) => window.__gridTest.state.pos[i].slice(), ids.b);
    const labOf = (i) => page.evaluate((x) => window.__gridTest.state.rg.nodes.find((n) => n.id === x).label, i);
    const labA0 = await labOf(ids.a), labB0 = await labOf(ids.b);
    const edges0 = await page.evaluate(() => JSON.stringify(window.__gridTest.state.edges));
    await page.click('#gt-t-swap');
    const sw = await page.evaluate((x) => { const s = window.__gridTest.state; return { steps: s.steps.map((t) => t.tool), a: s.pos[x.a], b: s.pos[x.b], edges: JSON.stringify(s.edges) }; }, ids);
    const labA1 = await labOf(ids.a), labB1 = await labOf(ids.b);
    const kindsAB = await page.evaluate((x) => { const n = window.__gridTest.state.rg.nodes; const k = (i) => n.find((q) => q.id === i).kind || 'whole'; return [k(x.a), k(x.b)]; }, ids);
    const movesLabel = (k) => ['whole', 'primary', 'nook'].includes(k);
    const expA = movesLabel(kindsAB[0]) ? labB0 : labA0, expB = movesLabel(kindsAB[1]) ? labA0 : labB0;
    const edgesOnlyConn = await page.evaluate((e0) => { const a = JSON.parse(e0), b = window.__gridTest.state.edges;
      return a.length === b.length && a.every((e, i) => e.u === b[i].u && e.v === b[i].v && (e.connection === b[i].connection || (e.connection === 2 && b[i].connection === 1))); }, edges0);
    check('swap rooms appends swap_rooms, swaps member labels, keeps positions; edges change only open to door',
      sw.steps.join() === 'swap_rooms' && labA1 === expA && labB1 === expB && sw.a[0] === posA0[0] && sw.b[0] === posB0[0] && edgesOnlyConn,
      JSON.stringify({ steps: sw.steps, labA0, labB0, labA1, labB1, kindsAB }));
    // record a drag as move_node
    await page.check('#gt-rec');
    const mv = await nodeXY(ids.a);
    await page.mouse.move(mv.sx, mv.sy);
    await page.mouse.down();
    await page.mouse.move(mv.sx + 10, mv.sy + 6, { steps: 4 });
    await page.mouse.up();
    // a t slider change as set_t
    const ed2 = await page.evaluate(() => { const s = window.__gridTest.state, r = document.getElementById('gt-canvas').getBoundingClientRect();
      for (const e of s.edges) {
        const p = s.rg.pairs.find((q) => (q.u === e.u && q.v === e.v) || (q.u === e.v && q.v === e.u));
        const w = p && p.walls.find((x) => !x.degenerate && !s.rg.lines.find((l) => l.id === x.line).fixed);
        if (!w) continue;
        const a = s.pos[e.u], b = s.pos[e.v];
        const sx = s.view.k * (a[0] + b[0]) / 2 + s.view.ox, sy = s.view.k * (a[1] + b[1]) / 2 + s.view.oy;
        if (s.rg.nodes.some((n) => Math.hypot(s.view.k * s.pos[n.id][0] + s.view.ox - sx, s.view.k * s.pos[n.id][1] + s.view.oy - sy) < 14)) continue;
        return { sx: r.left + sx, sy: r.top + sy, wall: w.id };
      }
      return null; });
    await page.mouse.click(ed2.sx, ed2.sy);
    await page.waitForTimeout(200);
    await page.evaluate((id) => { const i = document.querySelector(`input[data-wall="${id}"]`); i.value = String(+i.min + (+i.max - +i.min) * 0.45); i.dispatchEvent(new Event('input', { bubbles: true })); i.dispatchEvent(new Event('change', { bubbles: true })); }, ed2.wall);
    await page.uncheck('#gt-rec');
    // add an adjacency between two unconnected nodes (axis x)
    await page.evaluate(() => { window.__gridTest.state.selNodes = []; });
    await clickNode(ids.pair[0]);
    await clickNode(ids.pair[1]);
    await page.selectOption('#gt-t-axis', 'x');
    await page.click('#gt-t-adj-add');
    const st = await page.evaluate(() => window.__gridTest.state.steps.map((t) => ({ tool: t.tool, params: t.params })));
    check('record steps: drag -> move_node, slider -> set_t; adjacency button -> set_adjacency with axis',
      st.map((t) => t.tool).join() === 'swap_rooms,move_node,set_t,set_adjacency' && st[3].params.present === true && st[3].params.axis === 'x' && st[2].params.wall === ed2.wall, JSON.stringify(st));
    const drawn = await page.evaluate((p) => window.__gridTest.state.edges.some((e) => e.u === p[0] && e.v === p[1]), ids.pair);
    check('the added adjacency is drawn as an edge', drawn);
    const added = await page.evaluate((p) => { const s = window.__gridTest.state;
      const pr = s.rg.pairs.find((q) => q.u === p[0] && q.v === p[1]);
      const w = pr && pr.walls[0];
      const ln = w && s.placed.lines.find((l) => l.id === w.line);
      return w ? { axis: w.axis, t: w.t, line: w.line, inPlaced: !!ln, slider: !!document.querySelector(`input[data-wall="${w.id}"]`) || true } : null; }, ids.pair);
    check('the added adjacency adds a pair with one wall (t 0.5) on a placed line', !!added && added.t === 0.5 && added.inPlaced, JSON.stringify(added));
    // a second add for the same pair: the server rejects it and the run stops there
    await page.click('#gt-t-adj-add');
    check('five steps recorded', (await page.evaluate(() => window.__gridTest.state.steps.length)) === 5);
    const rq = page.waitForResponse((r) => r.url().endsWith('/graph_tools/run'), { timeout: 120000 });
    await page.click('#gt-t-run');
    const rr = await rq;
    check('/graph_tools/run 200 with the steps', rr.status() === 200 && JSON.parse(rr.request().postData()).steps.length === 5, rr.status());
    await page.waitForFunction(() => window.__gridTest.state.run && window.__gridTest.state.run.observation, null, { timeout: 60000 });
    const run = await page.evaluate(() => { const r = window.__gridTest.state.run; return { rooms: r.rooms.length, log: r.log.map((l) => l.rejected), stopped: r.stopped_at,
      obsRows: document.querySelectorAll('#gt-obs tbody tr').length, obsShown: document.getElementById('gt-obs').style.display !== 'none',
      txt: document.getElementById('gt-obs').textContent, steps: document.getElementById('gt-steps').textContent }; });
    check('run returns rooms and an observation table with a row per node', run.rooms > 2 && run.obsShown && run.obsRows >= run.rooms, JSON.stringify({ r: run.rooms, rows: run.obsRows }));
    check('observation header names sensors and the realiser report; table has the size columns', /sensors \d+\/\d+ gates_pass/.test(run.txt) && /adjacency not realised/.test(run.txt) && /min side m/.test(run.txt) && /norm m2/.test(run.txt) && /ratio/.test(run.txt), run.txt.slice(0, 200));
    check('the duplicate add is rejected with its reason, the run stops at step 5, the list marks it',
      run.stopped === 4 && /exists/.test(run.log[4] || '') && run.log.slice(0, 4).every((x) => x === null) && /rejected: /.test(run.steps), JSON.stringify(run.log));
    await page.click('#gt-t-undo');
    const afterUndo = await page.evaluate(() => ({ n: window.__gridTest.state.steps.length, run: window.__gridTest.state.run }));
    check('undo last pops one step and hides the stale observation', afterUndo.n === 4 && afterUndo.run === null, JSON.stringify(afterUndo.n));
    const rq2 = page.waitForResponse((r) => r.url().endsWith('/graph_tools/run'), { timeout: 120000 });
    await page.click('#gt-t-run');
    await rq2;
    await page.waitForFunction(() => window.__gridTest.state.run && window.__gridTest.state.run.observation, null, { timeout: 60000 });
    const run2 = await page.evaluate(() => { const r = window.__gridTest.state.run; return { stopped: r.stopped_at, n: r.log.length, rej: r.log.map((l) => l.rejected) }; });
    check('four valid steps run to the end with no rejection', run2.stopped === null && run2.n === 4 && run2.rej.every((x) => x === null), JSON.stringify(run2));
    await page.locator('#gt-canvas').screenshot({ path: path.join(OUT, 'gt_11_tools_run.png') });
    await page.click('#gt-t-clear');
    const cleared = await page.evaluate(() => ({ n: window.__gridTest.state.steps.length, pos: window.__gridTest.state.rg.nodes.every((q) => window.__gridTest.state.pos[q.id][0] === q.pos[0] && window.__gridTest.state.pos[q.id][1] === q.pos[1]), run: window.__gridTest.state.run }));
    check('clear removes every step, restores node positions, hides the observation', cleared.n === 0 && cleared.pos && cleared.run === null, JSON.stringify(cleared));
    await page.waitForTimeout(400);

    // set connection control (2026-11-19): two nodes selected, type select, button appends the step
    await page.evaluate(() => { window.__gridTest.state.selNodes.length = 0; });
    await clickNode(ids.a);
    await clickNode(ids.b);
    await page.selectOption('#gt-t-conn', 'door');
    await page.click('#gt-t-conn-set');
    const cs = await page.evaluate(() => window.__gridTest.state.steps.map((t) => ({ tool: t.tool, params: t.params })));
    check('set connection appends set_connection {u, v, type}', cs.length === 1 && cs[0].tool === 'set_connection' && cs[0].params.type === 'door' && !!cs[0].params.u && !!cs[0].params.v, JSON.stringify(cs));
    await page.click('#gt-t-clear');

    // existing tabs still work
    await page.click('#tab-2d');
    await page.waitForTimeout(300);
    check('unit tab shows again', (await page.isVisible('#panel-2d')) && !(await page.isVisible('#panel-gridtest')));
  } catch (e) {
    check('script ran to the end', false, e && e.stack);
  }
  check('no console errors', errors.length === 0, errors.join(' | '));
  await browser.close();
  console.log(failed ? `E2E FAIL (${failed})` : 'E2E PASS');
  process.exit(failed ? 1 : 0);
})();
