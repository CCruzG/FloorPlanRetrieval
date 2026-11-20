// E2E for demo mode (2026-11-20): with dev off the app shows only the demo path.
// Checks: tabs Floor plate / Unit / 3D render, Floor plate active on load, dev-only controls hidden,
// the four plate steps on test-plate-002 (assemble, generate all units, fix placement, generate 3D)
// reach the 3D tab with a building, the 3D render panel shows only the demo fields and, with no
// OPENAI_API_KEY on the server, Generate Render shows a clear message and sends no /render request.
// Then the dev checkbox turns every tab and tool back on. Real assertions; exit 1 on any failure.
// Starts its own backend and Vite on ports 5028 / 5199 (the other e2e scripts use 5022-5027, 5193-5198).
// FLOOR_PLATE_LIBRARY is a temp copy of the G0 fixture; the real file is never touched.
//
// Env: API_PORT (5028), WEB_PORT (5199), SHOT_DIR (screenshots, default os.tmpdir()), PLAYWRIGHT_PATH (optional).
// Exit: 0 pass, 1 assertion failed, 3 Playwright not found.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const REPO = path.resolve(__dirname, '..', '..');
const API_PORT = process.env.API_PORT || '5028';
const WEB_PORT = process.env.WEB_PORT || '5199';
const APP = `http://127.0.0.1:${WEB_PORT}`;
const API = `http://127.0.0.1:${API_PORT}`;
const SHOT_DIR = process.env.SHOT_DIR || os.tmpdir();
const PY = process.env.PYTHON || path.join(REPO, '.venv', 'bin', 'python');
const REAL_LIB = path.join(REPO, 'tests', 'fixtures', 'floor_plates_g0.json');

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
  fs.mkdirSync(SHOT_DIR, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fp_b3d_e2e_'));
  const libFile = path.join(tmpDir, 'library.json');
  fs.copyFileSync(REAL_LIB, libFile);
  const env = { ...process.env, PYTHONHASHSEED: '0', FLOOR_PLATE_LIBRARY: libFile, GATE_API_PORT: API_PORT };
  delete env.OPENAI_API_KEY;   // the test needs the "no key on the server" case
  const procs = [];
  const start = (cmd, args, opts) => { const p = spawn(cmd, args, { ...opts, detached: true, stdio: 'ignore' }); procs.push(p); return p; };
  let browser = null;
  let code = 1;
  const summary = {};
  try {
    start(PY, ['tools/e2e/run_backend.py', '--port', API_PORT], { cwd: REPO, env });
    start('./node_modules/.bin/vite', ['--port', WEB_PORT, '--strictPort', '--host', '127.0.0.1'], { cwd: path.join(REPO, 'apps/web'), env });
    if (!(await waitHttp(`${API}/floor_plates`, 240))) throw new Error('backend did not start');
    if (!(await waitHttp(`${APP}/`, 60))) throw new Error('vite did not start');

    browser = await pw.chromium.launch({ headless: true, args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
    const ctx = await browser.newContext({ viewport: { width: 1500, height: 950 } });
    const page = await ctx.newPage();
    const dialogs = [];
    const pageErrors = [];
    const consoleErrors = [];
    page.on('dialog', async (d) => { dialogs.push(d.message()); await d.dismiss(); });
    page.on('pageerror', (e) => pageErrors.push(String(e.message).slice(0, 200)));
    page.on('console', (m) => { if (m.type() === 'error' && !/favicon|Failed to load resource/.test(m.text())) consoleErrors.push(m.text().slice(0, 200)); });
    let asmRes = null;
    let cmpRes = null;
    let bldRes = null;
    page.on('response', async (r) => {
      try {
        if (r.url().endsWith('/assemble_floor_plate')) asmRes = await r.json();
        if (r.url().endsWith('/compose_plate')) cmpRes = await r.json();
        if (r.url().endsWith('/compose_plate/massing')) bldRes = await r.json();
      } catch (e) { /* ignore */ }
    });
    const scene = () => page.evaluate(() => {
      const v = window.__viewer3D;
      const out = { prisms: 0, windows: 0, ground: 0, roles: {}, capture: {}, lastBuild: v && v.lastBuild, groundVisible: null, y: [0, 0] };
      if (!v || !v.planGroup) return out;
      let ymin = Infinity, ymax = -Infinity;
      v.planGroup.children.forEach((o) => {
        const pr = o.userData.prismRole;
        const cr = o.userData.captureRole;
        if (cr) out.capture[cr] = (out.capture[cr] || 0) + 1;
        if (pr === 'window') out.windows++;
        else if (pr) { out.prisms++; out.roles[pr] = (out.roles[pr] || 0) + 1; }
        if (cr === 'ground') { out.ground++; out.groundVisible = o.visible; }
        else if (window.THREE) { const b = new window.THREE.Box3().setFromObject(o); ymin = Math.min(ymin, b.min.y); ymax = Math.max(ymax, b.max.y); }
      });
      out.y = [ymin, ymax];
      return out;
    });

    const PID = process.env.PLATE || 'test-plate-002';
    const visibleTabs = () => page.evaluate(() => [...document.querySelectorAll('.view-tab')].filter((b) => b.offsetParent !== null).map((b) => b.textContent.trim()));
    const vis = (sel) => page.isVisible(sel);
    let renderReqs = 0;
    page.on('request', (r) => { if (r.url().endsWith('/render')) renderReqs++; });

    await page.goto(APP);
    await sleep(1500);
    check('dev checkbox is off', !(await page.isChecked('#chk-dev')));
    check('body has no dev class', await page.evaluate(() => !document.body.classList.contains('dev')));
    const tabs = await visibleTabs();
    check('visible tabs are Floor plate, Unit, 3D render', JSON.stringify(tabs) === JSON.stringify(['Floor plate', 'Unit', '3D render']), JSON.stringify(tabs));
    check('Floor plate tab is active on load', await page.evaluate(() => document.getElementById('tab-fp').classList.contains('active')));
    await page.waitForSelector('#fpl-section', { state: 'visible', timeout: 5000 });
    for (const sel of ['#tab-fit', '#tab-grid', '#lib-section', '#btn-measure-mode', '#btn-edge-type-mode', '#decompose-section', '#dev-drawer', '#moves-section',
      '#fp-dev-toggle', '#fp-dev-panel', '#btn-generate-3d', '#s-idx', '#fpl-mix-1B1b', '#run-btn', '#requirements-section']) {
      check(`hidden on the Floor plate tab: ${sel}`, !(await vis(sel)));
    }
    for (const sel of ['#fpl-section', '#btn-draw-boundary', '#fpl-btn-assemble', '#fpl-list']) {
      check(`visible on the Floor plate tab: ${sel}`, await vis(sel));
    }
    check('mix weights sit in a closed details block', await page.evaluate(() => { const d = document.getElementById('fpl-mix-details'); return !!d && !d.open; }));
    check('plate steps: assemble step shows not run', /not run/.test(await page.textContent('#fpl-step-status-1')));

    await page.waitForSelector('.fpl-row', { timeout: 5000 });
    await page.click(`.fpl-row[data-id="${PID}"] .fpl-load`);
    await sleep(500);
    asmRes = null;
    // test-plate-002 needs 2B2b and 3B2b units; the default mix (1B1b, 2B1b) is infeasible on it
    await page.click('#fpl-mix-details summary');
    check('mix weights open on click', await vis('#fpl-mix-1B1b'));
    for (const t of ['1B1b', '2B1b', '2B2b', '3B2b']) await page.fill(`#fpl-mix-${t}`, '1');
    await page.click('#fpl-btn-assemble');
    for (let i = 0; i < 100 && !asmRes; i++) await sleep(100);
    await sleep(500);
    check('1 assemble ok', asmRes && asmRes.status === 'ok', asmRes && asmRes.reason);
    check('step 1 status says ok', /^ok/.test(await page.textContent('#fpl-step-status-1')), await page.textContent('#fpl-step-status-1'));
    check('steps 3 and 4 hidden before generate', !(await vis('#fpl-btn-place')) && !(await vis('#fpl-btn-build3d')));
    check('realiser select and export hidden', !(await vis('#fpl-sel-realiser')) && !(await vis('#fpl-btn-export')));

    await page.click('#fpl-btn-compose');
    await page.waitForFunction(() => /units generated/.test(document.getElementById('fpl-step-status-2').textContent), null, { timeout: 180000 });
    check('2 generate all units: status shows units generated', true, await page.textContent('#fpl-step-status-2'));
    check('steps 3 and 4 shown after generate', (await vis('#fpl-btn-place')) && (await vis('#fpl-btn-build3d')));
    check('storeys, floor-to-floor and max height sit with step 4', (await vis('#fpl-storeys')) && (await vis('#fpl-f2f')) && (await vis('#fpl-maxh')));

    await page.click('#fpl-btn-place');
    await page.waitForFunction(() => /^fixed|failed|error|HTTP/i.test(document.getElementById('fpl-step-status-3').textContent), null, { timeout: 300000 });
    const s3 = await page.textContent('#fpl-step-status-3');
    check('3 fix placement: status says fixed', /^fixed/.test(s3), s3);

    await page.click('#fpl-btn-build3d');
    await page.waitForFunction(() => document.getElementById('tab-3d').classList.contains('active') && window.__viewer3D && window.__viewer3D.lastBuild && window.__viewer3D.lastBuild.source === 'building', null, { timeout: 60000 });
    await sleep(1500);
    const n3d = await page.evaluate(() => window.__viewer3D.planGroup ? window.__viewer3D.planGroup.children.length : 0);
    check('4 generate 3D: 3D tab shows a building', n3d > 0, n3d);
    await page.screenshot({ path: path.join(SHOT_DIR, 'demo_mode_3d.png') });

    for (const sel of ['#btn-capture-maps', '#capture-panel', '#render-comfy-url', '#render-openai-key', '#render-openai-model', '#workflow-file', '#render-comfy-invert', '#render-prompt-preview', '#backend-switch']) {
      check(`hidden on the 3D tab: ${sel}`, !(await vis(sel)));
    }
    for (const sel of ['#render-style', '#render-view', '#render-light', '#render-material', '#render-context', '#render-prompt', '#btn-generate-render']) {
      check(`visible on the 3D tab: ${sel}`, await vis(sel));
    }
    check('Generate Render is enabled without Capture Maps', await page.evaluate(() => !document.getElementById('btn-generate-render').disabled));
    const keySet = await page.evaluate(async () => (await (await fetch('/config')).json()).config.render.openai_key_set);
    check('server /config reports no OpenAI key (test env)', keySet === false, keySet);
    await page.click('#btn-generate-render');
    await sleep(800);
    const msg = await page.textContent('#render-demo-msg');
    check('Generate Render shows a clear message when the env key is missing', /OPENAI_API_KEY/.test(msg) && await vis('#render-demo-msg'), msg);
    check('no /render request without a key', renderReqs === 0, renderReqs);

    await page.click('#tab-2d');
    await sleep(500);
    check('Unit tab reachable', await page.evaluate(() => document.getElementById('tab-2d').classList.contains('active')));
    check('Unit tab shows requirements and retrieve', (await vis('#requirements-section')) && (await vis('#run-btn')));
    check('Unit tab hides the floor plate section', !(await vis('#fpl-section')));
    check('Unit tab hides swap, weights, draw', !(await vis('#btn-swap-nodes')) && !(await vis('#btn-draw-boundary')));
    await page.click('#tab-fp');
    await sleep(500);
    check('Floor plate tab shows again', await vis('#fpl-section'));

    // dev on
    await page.click('#chk-dev');
    await sleep(500);
    const tabs5 = await visibleTabs();
    check('dev on: five tabs', tabs5.length === 5 && tabs5.includes('Fit') && tabs5.includes('grid test') && tabs5.includes('3D render'), JSON.stringify(tabs5));
    check('dev on: body has the dev class', await page.evaluate(() => document.body.classList.contains('dev')));
    check('dev on: dev drawer visible', await vis('#dev-drawer') || await page.evaluate(() => getComputedStyle(document.getElementById('dev-drawer')).display !== 'none'));
    check('dev choice is stored', (await page.evaluate(() => localStorage.getItem('fpr-dev-ui'))) === '1');
    await page.reload();
    await sleep(1500);
    check('dev stays on after reload', await page.isChecked('#chk-dev'));
    await page.goto(`${APP}/?dev=false`);
    await sleep(1500);
    check('?dev=false overrides the stored value', !(await page.isChecked('#chk-dev')));

    check('no page errors', pageErrors.length === 0, JSON.stringify(pageErrors));
    check('no console errors', consoleErrors.length === 0, JSON.stringify(consoleErrors));
    check('no dialogs', dialogs.length === 0, JSON.stringify(dialogs));
    console.log('SUMMARY', JSON.stringify(summary));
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
