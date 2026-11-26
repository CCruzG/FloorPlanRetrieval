// E2E for Save project / Open project (2026-11-26). test-plate-007 (circulation first): assemble, generate u1 and u2,
// Fix placement on u1, replay a recorded agent run when one matches, Back to plate, Save (download), reload the page,
// Open the file, check every slot status, step count and check summary against the saved file, no regeneration on open,
// Save again gives an equivalent file, u1 opens with its plan drawn, build 3D works, Fix placement still works on u2.
// Also test-plate-002 (rows), plate only: save and open. Rejection of a wrong schema and a newer version.
// Env: API_PORT (5031), WEB_PORT (5231), SHOT_DIR (screenshots + saved files, default os.tmpdir()), SAVE_SAMPLE (path: copy the 007 file there), PLAYWRIGHT_PATH.
// Starts its own backend (tools/e2e/run_backend.py) and Vite. Exit: 0 pass, 1 fail, 3 Playwright not found.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const REPO = path.resolve(__dirname, '..', '..');
const API_PORT = process.env.API_PORT || '5031';
const WEB_PORT = process.env.WEB_PORT || '5231';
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
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail !== undefined && !ok ? ' :: ' + String(detail).slice(0, 400) : ''}`);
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
async function portFree(port) { try { await fetch(`http://127.0.0.1:${port}/`); return false; } catch (e) { return true; } }
const strip = (p) => { const c = JSON.parse(JSON.stringify(p)); delete c.saved_at; return c; };

(async () => {
  for (const p of [API_PORT, WEB_PORT]) {
    if (!(await portFree(p))) { console.error(`E2E FAIL: port ${p} is in use`); process.exit(1); }
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'project_e2e_'));
  const libFile = path.join(tmpDir, 'library.json');
  fs.copyFileSync(REAL_LIB, libFile);
  fs.mkdirSync(SHOT_DIR, { recursive: true });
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

    async function newPage(requests) {
      const page = await browser.newPage({ viewport: { width: 1500, height: 950 }, acceptDownloads: true });
      const errs = [];
      page.on('dialog', async (d) => { errs.push('dialog ' + d.message()); await d.dismiss(); });
      page.on('console', (m) => { if (/\[project\]/.test(m.text())) console.log('  ' + m.text()); });
      page.on('pageerror', (e) => errs.push(String(e.message).slice(0, 200)));
      page.on('request', (r) => { if (requests) requests.push(r.url().replace(/^.*\/\/[^/]+/, '')); });
      await page.addInitScript(() => {
        window.__texts = [];
        const P = CanvasRenderingContext2D.prototype;
        const ft = P.fillText;
        P.fillText = function (...a) { if (this.canvas && this.canvas.id === 'main-canvas') window.__texts.push(String(a[0])); return ft.apply(this, a); };
        const cr = P.clearRect;
        P.clearRect = function (...a) { if (this.canvas && this.canvas.id === 'main-canvas' && a[0] === 0 && a[1] === 0) window.__texts = []; return cr.apply(this, a); };
      });
      page.errs = errs;
      return page;
    }
    async function loadPlate(page, plateId, layoutValue) {
      await page.goto(`${APP}/?dev=true`);
      await sleep(1500);
      await page.click('#tab-fp');
      await page.waitForSelector('#fpl-section', { state: 'visible', timeout: 5000 });
      if (await page.isVisible('#hud-head')) await page.click('#hud-head');
      await page.waitForSelector('.fpl-row', { timeout: 5000 });
      await page.click(`.fpl-row[data-id="${plateId}"] .fpl-load`);
      await sleep(400);
      await page.check(`input[name="fpl-layout"][value="${layoutValue}"]`);
    }
    async function download(page, trigger) {
      const dl = page.waitForEvent('download', { timeout: 30000 });
      await trigger();
      const d = await dl;
      const dest = path.join(tmpDir, d.suggestedFilename());
      await d.saveAs(dest);
      return { name: d.suggestedFilename(), file: dest, json: JSON.parse(fs.readFileSync(dest, 'utf8')) };
    }
    const status = (page) => page.textContent('#project-status');
    async function waitStatus(page, re, ms = 120000) {
      const end = Date.now() + ms;
      while (Date.now() < end) { const t = await status(page); if (re.test(t)) return t; await sleep(300); }
      return await status(page);
    }

    // ── test-plate-007, circulation first ──
    {
      const tag = (s) => `007: ${s}`;
      const page = await newPage(null);
      let asm = null;
      page.on('response', async (r) => { if (/assemble_floor_plate$/.test(r.url())) { try { asm = await r.json(); } catch (e) { /* */ } } });
      await loadPlate(page, 'test-plate-007', 'circulation_first');
      await page.click('#fpl-btn-assemble');
      for (let i = 0; i < 200 && !asm; i++) await sleep(100);
      await sleep(600);
      check(tag('assemble ok'), asm && asm.status === 'ok', asm && asm.reason);
      const units = asm.units;
      // plate-only save first (assembled, no unit generated)
      const a0 = await download(page, () => page.click('#btn-save-project'));
      check(tag('assembled-only save: file name <plate>-<date>.p44.json'), /^.+-\d{4}-\d{2}-\d{2}-\d{4}\.p44\.json$/.test(a0.name), a0.name);
      check(tag('assembled-only save: schema, version, app_commit, saved_at'), a0.json.schema === 'p44-project' && a0.json.version === 1 && !!a0.json.app_commit && !!a0.json.saved_at, JSON.stringify([a0.json.schema, a0.json.version, a0.json.app_commit]));
      check(tag('assembled-only save: assembler kept, no slots'), a0.json.assembler && a0.json.assembler.units.length === units.length && Object.keys(a0.json.slots).length === 0);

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
        if (withFix) {
          const pp = page.waitForResponse((r) => r.url().endsWith('/compose_plate/place'), { timeout: 240000 }).catch(() => null);
          await page.click('#btn-fix-placement');
          const pr = await pp;
          await sleep(1500);
          check(tag(`${u.id}: Fix placement ok`), !!pr && pr.status() === 200, await page.textContent('#unit-fix-status'));
          if (await page.isVisible('#agent-replay-row')) {
            const rp = page.waitForResponse((r) => r.url().endsWith('/compose_plate/agent'), { timeout: 120000 }).catch(() => null);
            await page.click('#btn-agent-replay');
            const rr = await rp;
            await sleep(1500);
            check(tag(`${u.id}: recorded agent run replayed`), !!rr && rr.status() === 200, await page.textContent('#agent-status'));
            console.log('  replayed a recorded agent run on ' + u.id);
          } else console.log('  no recorded agent run matches ' + u.id + ': agent replay skipped');
        }
        await page.click('#btn-back-to-plate');
        await sleep(1200);
      }
      await oneUnit(units[0], true);
      await oneUnit(units[1], false);
      await page.screenshot({ path: path.join(SHOT_DIR, '1_before_save_plate.png') });
      const f1 = await download(page, () => page.keyboard.press('Control+s'));
      check(tag('Ctrl+S downloads the project'), /\.p44\.json$/.test(f1.name), f1.name);
      if (process.env.SAVE_SAMPLE) fs.copyFileSync(f1.file, process.env.SAVE_SAMPLE);
      fs.copyFileSync(f1.file, path.join(SHOT_DIR, f1.name));
      const j1 = f1.json;
      const i1 = j1.index;
      const ids = Object.keys(i1);
      check(tag('file holds one slot per unit'), ids.length === units.length, ids.length);
      check(tag(`${units[0].id} saved as placed or edited with steps and a check summary`), ['placed', 'edited'].includes(i1[units[0].id].status) && i1[units[0].id].n_steps > 0 && !!i1[units[0].id].check, JSON.stringify(i1[units[0].id]));
      check(tag(`${units[1].id} saved as edited (generated, back to plate)`), i1[units[1].id].status === 'edited', JSON.stringify(i1[units[1].id]));
      check(tag('rest of the units pending'), units.slice(2).every((u) => i1[u.id].status === 'pending'));
      check(tag('file has no render or image data'), !/data:image|"render"/.test(JSON.stringify(j1)));
      await page.close();

      // ── reopen in a fresh page ──
      const reqs = [];
      const p2 = await newPage(reqs);
      await p2.goto(`${APP}/?dev=true`);
      await sleep(1500);
      await p2.click('#tab-fp');
      await p2.waitForSelector('#fpl-section', { state: 'visible', timeout: 5000 });
      if (await p2.isVisible('#hud-head')) await p2.click('#hud-head');
      await p2.screenshot({ path: path.join(SHOT_DIR, '0_buttons.png'), clip: { x: 0, y: 0, width: 1500, height: 60 } });
      reqs.length = 0;
      await p2.setInputFiles('#project-file', f1.file);
      let st = await waitStatus(p2, /opened /);
      check(tag('open: status line says opened'), /opened .*\.p44\.json/.test(st), st);
      await sleep(800);
      const regen = reqs.filter((u) => /\/(generate|retrieve|compose_plate|assemble_floor_plate)(\?|$|\/)/.test(u) && !/recordings|replay_check/.test(u));
      check(tag('open: nothing regenerated (no generate, retrieve, compose or assemble request)'), regen.length === 0, regen.join(' '));
      await p2.screenshot({ path: path.join(SHOT_DIR, '2_after_open.png') });
      st = await waitStatus(p2, /replay check:/);
      check(tag('open: background replay check finished, all the same'), /replay check: \d+ units? replayed, all the same/.test(st), st);
      const rc = reqs.filter((u) => /replay_check/.test(u)).length;
      check(tag('open: one replay check per placed or edited unit'), rc === 2, rc);
      const f2 = await download(p2, () => p2.click('#btn-save-project'));
      const j2 = f2.json;
      check(tag('save again: slot statuses equal'), JSON.stringify(Object.fromEntries(Object.entries(j2.index).map(([k, v]) => [k, v.status]))) === JSON.stringify(Object.fromEntries(Object.entries(j1.index).map(([k, v]) => [k, v.status]))));
      check(tag('save again: step count and check summary per slot equal'), JSON.stringify(j2.index) === JSON.stringify(j1.index), JSON.stringify(j2.index).slice(0, 300));
      const same = JSON.stringify(strip(j2)) === JSON.stringify(strip(j1));
      if (!same) { fs.writeFileSync(path.join(SHOT_DIR, 'diff_a.json'), JSON.stringify(strip(j1), null, 1)); fs.writeFileSync(path.join(SHOT_DIR, 'diff_b.json'), JSON.stringify(strip(j2), null, 1)); }
      check(tag('save again: the whole file is equal except saved_at'), same, 'see diff_a.json / diff_b.json in SHOT_DIR');
      // unit 1 opens with its plan drawn
      await p2.dblclick(`#fpl-unit-buttons button[data-unit="${units[0].id}"]`);
      await sleep(1200);
      check(tag(`${units[0].id}: Unit tab shown`), !(await p2.isVisible('#fpl-section')));
      const rooms = await p2.evaluate(() => window.__texts.length);
      check(tag(`${units[0].id}: plan drawn in the Unit tab`), rooms > 3, rooms);
      check(tag(`${units[0].id}: unit status row`), /placed|edited/.test(await p2.textContent('#uc-status')));
      await p2.screenshot({ path: path.join(SHOT_DIR, '3_unit_tab_after_open.png') });
      await p2.click('#btn-back-to-plate');
      await sleep(1000);
      // build 3D
      const mp = p2.waitForResponse((r) => r.url().endsWith('/compose_plate/massing'), { timeout: 120000 }).catch(() => null);
      await p2.click('#fpl-btn-build3d');
      const mr = await mp;
      await sleep(1500);
      check(tag('build 3D works after open'), !!mr && mr.status() === 200);
      await p2.click('#tab-fp');
      await sleep(600);
      // Fix placement on u2
      await p2.dblclick(`#fpl-unit-buttons button[data-unit="${units[1].id}"]`);
      await sleep(900);
      const pp = p2.waitForResponse((r) => r.url().endsWith('/compose_plate/place'), { timeout: 240000 }).catch(() => null);
      await p2.click('#btn-fix-placement');
      const pr = await pp;
      await sleep(1500);
      const fx = await p2.textContent('#unit-fix-status');
      check(tag(`${units[1].id}: Fix placement works after open`), !!pr && pr.status() === 200 && !/open a unit|no result|error/i.test(fx), fx);
      await p2.click('#btn-back-to-plate');
      await sleep(800);
      const f3 = await download(p2, () => p2.click('#btn-save-project'));
      check(tag('save after more work: u2 now placed or edited with steps'), ['placed', 'edited'].includes(f3.json.index[units[1].id].status) && f3.json.index[units[1].id].n_steps > 0, JSON.stringify(f3.json.index[units[1].id]));
      check(tag('no page errors'), p2.errs.length === 0, JSON.stringify(p2.errs));

      // ── a copy with one saved check edited: the older-version badge ──
      const edited = JSON.parse(JSON.stringify(j1));
      const target = units[0].id;
      const sm = edited.slots[target].sensors.summary;
      sm.passed = Math.max(0, sm.passed - 1);
      const editedFile = path.join(tmpDir, 'edited.p44.json');
      fs.writeFileSync(editedFile, JSON.stringify(edited));
      await p2.setInputFiles('#project-file', editedFile);
      st = await waitStatus(p2, /replay check:/);
      check(tag('edited copy: unit marked saved with an older version'), new RegExp(`older version \\(.*${target}`).test(st), st);
      await sleep(500);
      check(tag('edited copy: unit row carries the badge text'), /older version/.test(await p2.textContent(`#fpl-unit-buttons .unit-row[data-id="${target}"]`)));
      const kept = await download(p2, () => p2.click('#btn-save-project'));
      check(tag('edited copy: the saved result is not overwritten'), kept.json.slots[target].sensors.summary.passed === sm.passed);
      await p2.screenshot({ path: path.join(SHOT_DIR, '4_older_version_badge.png') });
      // rejections
      const bad1 = path.join(tmpDir, 'bad1.p44.json'); fs.writeFileSync(bad1, JSON.stringify({ ...j1, schema: 'other' }));
      await p2.setInputFiles('#project-file', bad1);
      st = await waitStatus(p2, /open failed/, 10000);
      check(tag('wrong schema rejected with a message'), /open failed: this is not a project file/.test(st), st);
      const bad2 = path.join(tmpDir, 'bad2.p44.json'); fs.writeFileSync(bad2, JSON.stringify({ ...j1, version: 2 }));
      await p2.setInputFiles('#project-file', bad2);
      await sleep(1500);
      st = await status(p2);
      check(tag('newer version rejected with a message'), /newer version/.test(st), st);
      const bad3 = path.join(tmpDir, 'bad3.p44.json'); fs.writeFileSync(bad3, 'not json');
      await p2.setInputFiles('#project-file', bad3);
      await sleep(800);
      check(tag('invalid JSON rejected with a message'), /not valid JSON/.test(await status(p2)));
      await p2.close();
    }

    // ── test-plate-002, rows, plate only ──
    {
      const tag = (s) => `002: ${s}`;
      const page = await newPage(null);
      await loadPlate(page, 'test-plate-002', 'rows');
      await page.fill('#fpl-north', '30');
      const nBefore = await page.textContent('#s-bv');
      const f = await download(page, () => page.click('#btn-save-project'));
      check(tag('plate-only save: no assembler, no slots, layout rows'), f.json.assembler == null && Object.keys(f.json.slots).length === 0 && f.json.plate.layout === 'rows' && f.json.plate.north_deg === 30, JSON.stringify(f.json.plate).slice(0, 200));
      await page.close();
      const p2 = await newPage(null);
      await p2.goto(`${APP}/?dev=true`);
      await sleep(1500);
      await p2.click('#tab-fp');
      await p2.waitForSelector('#fpl-section', { state: 'visible', timeout: 5000 });
      await p2.setInputFiles('#project-file', f.file);
      const st = await waitStatus(p2, /opened /, 20000);
      check(tag('plate-only open: status says plate only'), /plate only/.test(st), st);
      check(tag('plate-only open: vertices, north and layout restored'), (await p2.textContent('#s-bv')) === nBefore && (await p2.inputValue('#fpl-north')) === '30' && (await p2.isChecked('#fpl-layout-rows')), nBefore);
      const g = await download(p2, () => p2.click('#btn-save-project'));
      check(tag('plate-only save again equal'), JSON.stringify(strip(g.json)) === JSON.stringify(strip(f.json)));
      check(tag('plate-only: assemble works after open'), await (async () => { const r = p2.waitForResponse((x) => /assemble_floor_plate$/.test(x.url()), { timeout: 60000 }); await p2.click('#fpl-btn-assemble'); return (await r).status() === 200; })());
      check(tag('no page errors'), p2.errs.length === 0, JSON.stringify(p2.errs));
      await p2.close();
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
