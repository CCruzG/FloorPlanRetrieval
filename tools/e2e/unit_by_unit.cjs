// E2E for the unit-by-unit flow (2026-11-26): assemble, open one unit, generate it alone, Fix placement, Back to plate; the unit stays on the plate, a second unit does not erase the first. Plates test-plate-002 (rows) and test-plate-007 (circulation first). Env SHOT_DIR for screenshots.  Real assertions; exit 1 on any failure.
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
const API_PORT = process.env.API_PORT || '5025';
const WEB_PORT = process.env.WEB_PORT || '5196';
const APP = `http://127.0.0.1:${WEB_PORT}`;
const API = `http://127.0.0.1:${API_PORT}`;
const SHOT_DIR = process.env.SHOT_DIR || os.tmpdir();
const PY = process.env.PYTHON || path.join(REPO, '.venv', 'bin', 'python');
const REAL_LIB = path.join(REPO, 'data', 'floor_plates', 'library.json');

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


const PLATES = [['test-plate-002', 'rows'], ['test-plate-007', 'circulation']];
(async () => {
  for (const p of [API_PORT, WEB_PORT]) {
    if (!(await portFree(p))) { console.error(`E2E FAIL: port ${p} is in use`); process.exit(1); }
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'unit_by_unit_e2e_'));
  const libFile = path.join(tmpDir, 'library.json');
  fs.copyFileSync(REAL_LIB, libFile);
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
    fs.mkdirSync(SHOT_DIR, { recursive: true });
    browser = await pw.chromium.launch({ headless: true });
    for (const [plateId, layout] of PLATES) {
      const tag = (s) => `${plateId}: ${s}`;
      const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
      const dialogs = [], pageErrors = [], log = [];
      let asm = null;
      page.on('dialog', async (d) => { dialogs.push(d.message()); await d.dismiss(); });
      page.on('pageerror', (e) => pageErrors.push(String(e.message).slice(0, 200)));
      page.on('response', async (r) => {
        const u = r.url().replace(API, '').replace(/^.*\/\/[^/]+/, '');
        if (/assemble_floor_plate$/.test(u)) { try { asm = await r.json(); } catch (e) { /* */ } }
        if (/(generate|compose_plate\/place|retrieve)$/.test(u)) {
          let n = ''; try { const j = await r.json(); n = JSON.stringify(j.record ? Object.fromEntries(Object.entries(j.record.slots).map(([k, v]) => [k, v.status])) : (j.units ? j.units.map((x) => x.status) : Object.keys(j).slice(0, 6))); } catch (e) { /* */ }
          log.push(`${r.status()} ${u} ${n.slice(0, 160)}`);
        }
      });
      await page.addInitScript(() => {
        window.__texts = [];
        const P = CanvasRenderingContext2D.prototype;
        const ft = P.fillText;
        P.fillText = function (...a) { if (this.canvas && this.canvas.id === 'main-canvas') window.__texts.push(String(a[0])); return ft.apply(this, a); };
        const cr = P.clearRect;
        P.clearRect = function (...a) { if (this.canvas && this.canvas.id === 'main-canvas' && a[0] === 0 && a[1] === 0) window.__texts = []; return cr.apply(this, a); };
      });
      await page.goto(`${APP}/?dev=true`);
      await sleep(1500);
      await page.click('#tab-fp');
      await page.waitForSelector('#fpl-section', { state: 'visible', timeout: 5000 });
      if (await page.isVisible('#hud-head')) await page.click('#hud-head');
      await page.waitForSelector('.fpl-row', { timeout: 5000 });
      await page.click(`.fpl-row[data-id="${plateId}"] .fpl-load`);
      await sleep(400);
      if (layout === 'rows') await page.check('#fpl-layout-rows'); else await page.check('#fpl-layout-circ').catch(async () => { await page.check('input[name="fpl-layout"][value="circulation_first"]'); });
      await page.click('#fpl-btn-assemble');
      for (let i = 0; i < 200 && !asm; i++) await sleep(100);
      await sleep(600);
      check(tag('assemble ok'), asm && asm.status === 'ok', asm && asm.reason);
      const units = asm ? asm.units : [];
      if (units.length < 2) { check(tag('at least two units'), false, units.length); continue; }
      // A generated unit draws its room labels and a score ("U1 2B1b 15/16 edited"); an ungenerated one draws only its tag ("U1 2B1b").
      const scores = () => page.evaluate(() => window.__texts.filter((t) => /^U\d+ \S+ (\d+\/\d+|failed)/i.test(t)).length);
      const roomTexts = () => page.evaluate(() => window.__texts.filter((t) => !/^U\d+ /.test(t)).length);
      let nDone = 0;
      const badge = async () => (await scores()) >= nDone && (await scores()) > 0;
      const shot = (n) => page.screenshot({ path: path.join(SHOT_DIR, `${plateId}_${n}.png`) });
      const slotState = async () => page.evaluate(() => window.__texts.slice(0, 60));
      check(tag('no unit scored before any generation'), (await scores()) === 0);
      async function oneUnit(u, withFix) {
        await page.dblclick(`#fpl-unit-buttons button[data-unit="${u.id}"]`);
        await sleep(700);
        await page.click('#run-btn');
        await page.waitForSelector('.result-card', { timeout: 60000 });
        await sleep(500);
        await page.locator('.result-card').first().click();
        await sleep(400);
        const gp = page.waitForResponse((r) => r.url().endsWith('/generate'), { timeout: 120000 });
        await page.evaluate(() => document.getElementById('btn-generate').click());
        await gp;
        await sleep(1200);
        const rooms = await page.evaluate(() => window.__texts.length);
        check(tag(`${u.id}: generated in unit tab`), rooms > 0, rooms);
        if (withFix) {
          await shot('1_unit_generated');
          const pp = page.waitForResponse((r) => r.url().endsWith('/compose_plate/place'), { timeout: 240000 }).catch(() => null);
          await page.click('#btn-fix-placement');
          const pr = await pp;
          await sleep(1500);
          const st = await page.textContent('#unit-fix-status');
          console.log(tag(`${u.id} fix status: ${st}`));
          check(tag(`${u.id}: Fix placement sent /compose_plate/place and gave no error`), !!pr && pr.status() === 200 && !/open a unit|no result|error/i.test(st), st);
          await shot('2_after_fix_placement');
        }
        await page.click('#btn-back-to-plate');
        await sleep(1200);
        check(tag(`${u.id}: Floor plate tab shown after Back to plate`), await page.isVisible('#fpl-section'));
        nDone++;
        check(tag(`${u.id}: unit drawn on the plate after Back to plate (${nDone} scored)`), await badge(), `scores ${await scores()} :: ` + JSON.stringify(await slotState()));
        if (withFix) await shot('3_after_back_to_plate');
      }
      await oneUnit(units[0], true);
      await oneUnit(units[1], false);
      check(tag('both generated units still scored after the second'), (await scores()) === 2, await scores());
      const third = units[2];
      if (third) check(tag(`${third.id} (never generated) not scored`), (await scores()) === 2);
      console.log(tag('requests:\n  ' + log.join('\n  ')));
      check(tag('no page errors'), pageErrors.length === 0, JSON.stringify(pageErrors));
      await page.close();
    }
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
