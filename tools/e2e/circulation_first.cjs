// E2E for the circulation-first layout (2026-11-26). Copy of open_unit.cjs setup. Layout control left at its UI default.
// Four plates assembled (screenshots); test-plate-007: compose, fix placement, open a unit; test-plate-008: compose, build 3D. Real assertions; exit 1 on any failure.
// Starts its own backend (Flask app only) and its own Vite on ports that are neither the dev
// ports (5002, 5173), the gate's (5012, 5183) nor floor_plate_library.cjs's (5022, 5193).
// FLOOR_PLATE_LIBRARY is a temp copy of data/floor_plates/library.json; the real file is never touched.
//
// Env: API_PORT (5023), WEB_PORT (5194), SHOT_DIR (screenshots, default os.tmpdir()), PLAYWRIGHT_PATH (optional).
// Per plate: open the Floor plate tab, hide dev panel and readouts, load the plate, click "assemble plate",
// assert the overlay draws units (type + area labels counted on the canvas), save assembled2_<plate-id>.png.
// Exit: 0 pass, 1 assertion failed, 3 Playwright not found.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const REPO = path.resolve(__dirname, '..', '..');
const API_PORT = process.env.API_PORT || '5030';
const WEB_PORT = process.env.WEB_PORT || '5230';
const APP = `http://127.0.0.1:${WEB_PORT}`;
const API = `http://127.0.0.1:${API_PORT}`;
const SHOT_DIR = process.env.SHOT_DIR || path.join(REPO, 'data/outputs/diagnostics/circulation_app_2026-11-26');
fs.mkdirSync(SHOT_DIR, { recursive: true });
const PY = process.env.PYTHON || path.join(REPO, '.venv', 'bin', 'python');
const REAL_LIB = path.join(REPO, 'data', 'floor_plates', 'library.json');  // holds the four circulation-first plates (symlink to the main repo copy)

function findPlaywright() {
  const cands = [];
  if (process.env.PLAYWRIGHT_PATH) cands.push(process.env.PLAYWRIGHT_PATH);
  const npx = path.join(os.homedir(), '.npm', '_npx');
  if (fs.existsSync(npx)) for (const d of fs.readdirSync(npx)) cands.push(path.join(npx, d, 'node_modules', 'playwright'));
  for (const c of cands) { try { return require(c); } catch (e) { /* next */ } }
  return null;
}
const pw = findPlaywright();
if (!pw) { console.error('E2E FAIL: Playwright not found. Set PLAYWRIGHT_PATH or run `npx playwright --version` once.'); process.exit(3); }

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok });
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail !== undefined && !ok ? ' :: ' + String(detail).slice(0, 300) : ''}`);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitHttp(url, secs) {
  const end = Date.now() + secs * 1000;
  while (Date.now() < end) {
    try { const r = await fetch(url); if (r.status < 500) return true; } catch (e) { /* retry */ }
    await sleep(500);
  }
  return false;
}
async function portFree(port) {
  try { await fetch(`http://127.0.0.1:${port}/`); return false; } catch (e) { return true; }
}

(async () => {
  for (const p of [API_PORT, WEB_PORT]) {
    if (!(await portFree(p))) { console.error(`E2E FAIL: port ${p} is in use`); process.exit(1); }
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fp_asm_e2e_'));
  const libFile = path.join(tmpDir, 'library.json');
  fs.copyFileSync(REAL_LIB, libFile);
  const plates = JSON.parse(fs.readFileSync(libFile, 'utf8')).plates;
  const env = { ...process.env, PYTHONHASHSEED: '0', FLOOR_PLATE_LIBRARY: libFile, GATE_API_PORT: API_PORT };
  const procs = [];
  const start = (cmd, args, opts) => { const p = spawn(cmd, args, { ...opts, detached: true, stdio: 'ignore' }); procs.push(p); return p; };
  let browser = null;
  let code = 1;
  try {
    start(PY, ['tools/e2e/run_backend.py', '--port', API_PORT], { cwd: REPO, env });
    start('./node_modules/.bin/vite', ['--port', WEB_PORT, '--strictPort', '--host', '127.0.0.1'], { cwd: path.join(REPO, 'apps/web'), env });
    if (!(await waitHttp(`${API}/floor_plates`, 240))) throw new Error('backend did not start');
    if (!(await waitHttp(`${APP}/`, 60))) throw new Error('vite did not start');

    browser = await pw.chromium.launch({ headless: true });
    const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
    const dialogs = [];
    const pageErrors = [];
    page.on('dialog', async (d) => { dialogs.push(d.message()); await d.dismiss(); });
    page.on('pageerror', (e) => pageErrors.push(String(e.message).slice(0, 200)));
    let cmpRes = null, plcRes = null, bldRes = null;
    page.on('response', async (r) => {
      try {
        if (r.url().endsWith('/compose_plate')) cmpRes = await r.json();
        if (r.url().endsWith('/compose_plate/place')) plcRes = await r.json();
        if (r.url().endsWith('/compose_plate/massing')) bldRes = await r.json();
      } catch (e) { /* */ }
    });
    let lastResponse = null;
    let lastRequest = null;
    page.on('request', (r) => {
      if (r.url().endsWith('/assemble_floor_plate')) { try { lastRequest = JSON.parse(r.postData()); } catch (e) { lastRequest = null; } }
    });
    page.on('response', async (r) => {
      if (r.url().endsWith('/assemble_floor_plate')) { try { lastResponse = await r.json(); } catch (e) { lastResponse = null; } }
    });
    // Record the text the main canvas draws in the current frame (reset on a full clearRect).
    await page.addInitScript(() => {
      window.__texts = [];
      const P = CanvasRenderingContext2D.prototype;
      const ft = P.fillText;
      P.fillText = function (...a) {
        if (this.canvas && this.canvas.id === 'main-canvas') window.__texts.push(String(a[0]));
        return ft.apply(this, a);
      };
      const cr = P.clearRect;
      P.clearRect = function (...a) {
        if (this.canvas && this.canvas.id === 'main-canvas' && a[0] === 0 && a[1] === 0) window.__texts = [];
        return cr.apply(this, a);
      };
    });

    const PLATES = ['plate-5', 'test-plate-006', 'test-plate-007', 'test-plate-008'];
    const waitFor = async (f, n) => { for (let i = 0; i < n && !f(); i++) await sleep(100); };
    const toFp = async () => {
      await page.goto(`${APP}/?dev=true`);
      await sleep(1500);
      await page.click('#tab-fp');
      await page.waitForSelector('#fpl-section', { state: 'visible', timeout: 5000 });
      if (await page.isVisible('#hud-head')) await page.click('#hud-head');
      await page.waitForSelector('.fpl-row', { timeout: 5000 });
    };
    const assemble = async (pid) => {
      await page.click(`.fpl-row[data-id="${pid}"] .fpl-load`);
      await sleep(400);
      for (const [t, v] of [['1B1b', '1'], ['2B1b', '1'], ['2B2b', '1'], ['3B2b', '0']]) await page.fill(`#fpl-mix-${t}`, v);
      lastResponse = null;
      await page.click('#fpl-btn-assemble');
      await waitFor(() => lastResponse, 100);
      await sleep(700);
      check(`${pid}: assemble ok`, lastResponse && lastResponse.status === 'ok', lastResponse && lastResponse.reason);
    };
    await toFp();
    check('layout control defaults to circulation first', await page.isChecked('#fpl-layout-circ'));
    for (const pid of PLATES) {
      await assemble(pid);
      const r = lastResponse || { units: [], cores: [], corridors: [], metrics: {} };
      check(`${pid}: request carried layout circulation_first`, lastRequest && lastRequest.layout === 'circulation_first', JSON.stringify(lastRequest && lastRequest.layout));
      check(`${pid}: response is circulation first`, r.metrics.layout === 'circulation_first');
      check(`${pid}: units carry typed edges incl. facing_corridor and an entrance on one`, r.units.length > 0 && r.units.every((u) => {
        const te = u.typed_edges || [];
        return te.some((e) => e.type === 'facing_corridor') && te.some((e) => e.type === 'external') && Array.isArray(u.entrance_point);
      }));
      check(`${pid}: cores carry stair and lift polygons`, r.cores.some((c) => c.stair_polygon) && r.cores.some((c) => c.lift_polygon));
      const texts = await page.evaluate(() => window.__texts.slice());
      check(`${pid}: canvas draws STAIR and LIFT`, texts.includes('STAIR') && texts.includes('LIFT'), JSON.stringify(texts.slice(0, 30)));
      await page.screenshot({ path: path.join(SHOT_DIR, `assembled_${pid}.png`) });
    }
    // test-plate-007: compose, fix placement, open one unit
    await toFp();
    await assemble('test-plate-007');
    cmpRes = null;
    await page.click('#fpl-btn-compose');
    await waitFor(() => cmpRes, 3000);
    await sleep(800);
    check('007: compose ok', cmpRes && cmpRes.status === 'ok', JSON.stringify(cmpRes).slice(0, 200));
    const slots = cmpRes && cmpRes.record ? Object.values(cmpRes.record.slots) : [];
    check('007: every unit generated', slots.length === 9 && slots.every((s) => s.status === 'generated'), JSON.stringify(slots.map((s) => s.status)));
    plcRes = null;
    await page.click('#fpl-btn-place');
    await waitFor(() => plcRes, 3000);
    await sleep(1500);
    check('007: fix placement returns ok', plcRes && plcRes.status === 'ok', JSON.stringify(plcRes).slice(0, 200));
    const placed = plcRes && plcRes.units ? plcRes.units.filter((x) => x.status === 'placed').map((x) => x.unit_id) : [];
    console.log('placed units:', JSON.stringify(placed));
    const openId = placed[0] || 'u5';
    await page.dblclick(`#fpl-unit-buttons button[data-unit="${openId}"]`);
    await sleep(1500);
    check('007: Unit tab active after open', await page.evaluate(() => document.getElementById('tab-2d').classList.contains('active')));
    await page.screenshot({ path: path.join(SHOT_DIR, `unit_007_${openId}_after_fix_placement.png`) });
    // test-plate-008: compose, build 3D
    await toFp();
    await assemble('test-plate-008');
    cmpRes = null;
    await page.click('#fpl-btn-compose');
    await waitFor(() => cmpRes, 3000);
    await sleep(800);
    check('008: compose ok', cmpRes && cmpRes.status === 'ok', JSON.stringify(cmpRes).slice(0, 200));
    bldRes = null;
    await page.click('#fpl-btn-build3d');
    await waitFor(() => bldRes, 600);
    await sleep(3000);
    check('008: massing ok with stair and lift as two cores', bldRes && !bldRes.error && bldRes.prisms.filter((p) => p.role === 'core').length === 2, JSON.stringify(bldRes && bldRes.prisms ? bldRes.prisms.filter((p) => p.role === 'core').length : bldRes));
    check('008: 3D tab active', await page.evaluate(() => document.getElementById('tab-3d').classList.contains('active')));
    await page.screenshot({ path: path.join(SHOT_DIR, 'building_test-plate-008_3d.png') });
    check('no page errors', pageErrors.length === 0, JSON.stringify(pageErrors));
    code = results.every((r) => r.ok) ? 0 : 1;
  } catch (e) {
    console.error('E2E ERROR', e && e.stack || e);
    code = 1;
  } finally {
    if (browser) await browser.close().catch(() => {});
    for (const p of procs) { try { process.kill(-p.pid, 'SIGTERM'); } catch (e) { /* gone */ } }
    await sleep(500);
    for (const p of procs) { try { process.kill(-p.pid, 'SIGKILL'); } catch (e) { /* gone */ } }
    try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch (e) { /* ignore */ }
  }
  const bad = results.filter((r) => !r.ok);
  console.log(`${results.length - bad.length}/${results.length} checks passed`);
  process.exit(bad.length ? 1 : code);
})();
