// E2E for the agent pass (A4, 2026-11-26), no model call: on test-plate-002 (mix 1/1/1/0, balconies, Rows layout) generate all
// units, fix placement, open u3 (a hard check still fails after the fix): "Ask the agent" is visible, the picker
// lists the recorded run for the unit (data/outputs/agent/2026-11-26_app_2.json, Sonnet 5.5, 8 steps, 13/14 to 14/14),
// "Replay recorded run" sends mode replay (never cli), shows each step with tool, arguments and why, the finish
// reason and the checks before the fix, after the fix and after the agent, and writes the kept state into the slot
// (14/14, status placed). The backend runs with the model route blocked: no `claude` on PATH, proxy variables
// pointing at a closed port, no API key. Own ports 5029 / 5200. Real assertions; exit 1 on any failure.
// Env: API_PORT, WEB_PORT, SHOT_DIR, PLAYWRIGHT_PATH, RECORDING (file name). Exit: 0 pass, 1 fail, 3 no Playwright.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const REPO = path.resolve(__dirname, '..', '..');
const API_PORT = process.env.API_PORT || '5029';
const WEB_PORT = process.env.WEB_PORT || '5200';
const APP = `http://127.0.0.1:${WEB_PORT}`;
const API = `http://127.0.0.1:${API_PORT}`;
const SHOT_DIR = process.env.SHOT_DIR || os.tmpdir();
const PY = process.env.PYTHON || path.join(REPO, '.venv', 'bin', 'python');
const REAL_LIB = path.join(REPO, 'data', 'floor_plates', 'library.json');   // the app's library (test-plate-002 as the demo uses it); copied to a temp file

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
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fp_agent_e2e_'));
  const libFile = path.join(tmpDir, 'library.json');
  fs.copyFileSync(REAL_LIB, libFile);
  const noClaudePath = (process.env.PATH || '').split(path.delimiter).filter((d) => !fs.existsSync(path.join(d, 'claude'))).join(path.delimiter);
  const env = {
    ...process.env, PYTHONHASHSEED: '0', FLOOR_PLATE_LIBRARY: libFile, GATE_API_PORT: API_PORT,
    PATH: noClaudePath, HTTP_PROXY: 'http://127.0.0.1:9', HTTPS_PROXY: 'http://127.0.0.1:9', ALL_PROXY: 'http://127.0.0.1:9',
    NO_PROXY: '127.0.0.1,localhost', ANTHROPIC_BASE_URL: 'http://127.0.0.1:9',
  };
  delete env.OPENAI_API_KEY; delete env.ANTHROPIC_API_KEY;
  check('the backend env has no claude executable on PATH', !noClaudePath.split(path.delimiter).some((d) => fs.existsSync(path.join(d, 'claude'))));
  const procs = [];
  const start = (cmd, args, opts) => { const p = spawn(cmd, args, { ...opts, detached: true, stdio: 'ignore' }); procs.push(p); return p; };
  let browser = null;
  let code = 1;
  try {
    start(PY, ['tools/e2e/run_backend.py', '--port', API_PORT], { cwd: REPO, env });
    // vite keeps the normal PATH (node needs it); only the backend is cut off from the model
    start('./node_modules/.bin/vite', ['--port', WEB_PORT, '--strictPort', '--host', '127.0.0.1'], { cwd: path.join(REPO, 'apps/web'), env: { ...process.env, GATE_API_PORT: API_PORT } });
    if (!(await waitHttp(`${API}/floor_plates`, 240))) throw new Error('backend did not start');
    if (!(await waitHttp(`${APP}/`, 60))) throw new Error('vite did not start');

    browser = await pw.chromium.launch({ headless: true });
    const page = await (await browser.newContext({ viewport: { width: 1500, height: 950 } })).newPage();
    const pageErrors = [];
    page.on('pageerror', (e) => pageErrors.push(String(e.message).slice(0, 200)));
    const agentReqs = [];
    const agentRes = [];
    page.on('request', (r) => { if (/\/compose_plate\/agent$/.test(r.url())) { try { agentReqs.push(JSON.parse(r.postData())); } catch (e) { agentReqs.push(null); } } });
    page.on('response', async (r) => { if (/\/compose_plate\/agent$/.test(r.url())) { try { agentRes.push(await r.json()); } catch (e) { agentRes.push(null); } } });
    const vis = (sel) => page.isVisible(sel);

    await page.goto(APP);
    await page.waitForSelector('.fpl-row', { timeout: 20000 });
    await page.click('.fpl-row[data-id="test-plate-002"] .fpl-load');
    await sleep(500);
    for (const [t, v] of [['1B1b', '1'], ['2B1b', '1'], ['2B2b', '1'], ['3B2b', '0']]) await page.fill(`#fpl-mix-${t}`, v);
    if (!(await page.isChecked('#fpl-chk-balcony'))) await page.check('#fpl-chk-balcony');
    await page.check('#fpl-layout-rows');   // the recorded run is on the rows layout; the UI default is circulation first since dev/circulation
    await page.click('#fpl-btn-assemble');
    await page.waitForFunction(() => !/^(not run|assembling)/.test(document.getElementById('fpl-step-status-1').textContent), null, { timeout: 60000 });
    const s1 = await page.textContent('#fpl-step-status-1');
    check('1 assemble ok', /^ok/.test(s1), s1);
    await page.click('#fpl-btn-compose');
    await page.waitForFunction(() => /units generated/.test(document.getElementById('fpl-step-status-2').textContent), null, { timeout: 180000 });
    await page.click('#fpl-btn-place');
    await page.waitForFunction(() => /^fixed|failed|error|HTTP/i.test(document.getElementById('fpl-step-status-3').textContent), null, { timeout: 300000 });
    await page.dblclick('#fpl-unit-buttons button[data-unit="u3"]');
    await sleep(2500);
    check('Unit tab is active', await page.evaluate(() => document.getElementById('tab-2d').classList.contains('active')));
    check('"Ask the agent" is visible when a hard check still fails', await vis('#btn-ask-agent'));
    // 2026-11-26: "Ask the agent" first writes the Unit tab's work into the slot (as fixInUnit does). The backend
    // has no claude executable, so the request fails fast; only the request body is read.
    await page.click('#btn-ask-agent');
    await page.waitForFunction(() => /model|error|claude|Error|HTTP/i.test(document.getElementById('agent-status').textContent), null, { timeout: 60000 });
    const askReq = agentReqs[0];
    const rs = askReq && askReq.record && askReq.record.slots && askReq.record.slots.u3;
    check('the agent request carries the Unit tab work (slot u3 status edited, tab plan and sensors)', askReq && askReq.mode === 'cli' && rs && rs.status === 'edited' && rs.plan && rs.plan.rooms && rs.plan.rooms.length > 0 && rs.sensors && rs.sensors.summary, JSON.stringify(rs && [rs.status, !!rs.plan, !!rs.sensors]));
    agentReqs.length = 0; agentRes.length = 0;
    const rec = process.env.RECORDING || '2026-11-26_app_2.json';
    const opts = await page.$$eval('#agent-recording option', (os) => os.map((o) => o.value));
    check('the picker lists the recorded run for this unit', opts.includes(rec), JSON.stringify(opts));
    check('the recorded run is first (exact match)', opts[0] === rec, JSON.stringify(opts));
    check('"Replay recorded run" is visible', await vis('#btn-agent-replay'));
    await page.screenshot({ path: path.join(SHOT_DIR, 'agent_e2e_1_button.png') });

    await page.selectOption('#agent-recording', rec);
    await page.click('#btn-agent-replay');
    await page.waitForFunction(() => /replayed|Error|not|rebuild|HTTP/i.test(document.getElementById('agent-status').textContent) && !/replaying/.test(document.getElementById('agent-status').textContent), null, { timeout: 60000 });
    await sleep(500);
    check('one request, mode replay, no cli request', agentReqs.length === 1 && agentReqs[0].mode === 'replay' && agentReqs[0].unit_id === 'u3' && agentReqs[0].transcript === rec, JSON.stringify(agentReqs.map((q) => q && [q.mode, q.unit_id, q.transcript])));
    const run = agentRes[0] && agentRes[0].run;
    check('response: replayed, kept the agent state, 8 steps', run && run.replayed === true && run.kept === 'agent' && run.n_steps === 8, JSON.stringify(run && [run.replayed, run.kept, run.n_steps]));
    check('response: after the fix not all pass, after the agent all pass (counts read from the run)', run && run.sensors_after_fix.passed < run.sensors_after_fix.total && run.final_sensors.passed === run.final_sensors.total, JSON.stringify(run && [run.sensors_after_fix.passed, run.final_sensors.passed, run.final_sensors.total]));
    const slot = agentRes[0] && agentRes[0].record.slots.u3;
    check('slot u3 holds the kept state (placed, all pass, agent record, pre_plan kept)', slot && slot.status === 'placed' && slot.sensors.summary.passed === slot.sensors.summary.total && slot.placement.agent && slot.placement.agent.kept === 'agent' && !!slot.placement.pre_plan, JSON.stringify(slot && [slot.status, slot.sensors.summary, Object.keys(slot.placement)]));
    const items = await page.$$eval('#agent-run li', (ls) => ls.map((l) => ({ tool: l.querySelector('.ag-tool').textContent.trim(), args: l.querySelector('.ag-args').textContent, why: l.querySelector('.ag-why').textContent })));
    check('the step list shows 8 steps, each with tool, arguments and why', items.length === 8 && items.every((i) => i.tool && i.args.startsWith('{') && i.why.length > 3), JSON.stringify(items.slice(0, 2)));
    check('step 1 is swap_rooms r_4 r_1', /swap_rooms/.test(items[0].tool) && /r_4/.test(items[0].args) && /r_1/.test(items[0].args), JSON.stringify(items[0]));
    const fin = await page.textContent('#agent-run .ag-fin');
    check('the finish status and reason show', /finish solved/.test(fin) && /All 14 checks pass/.test(fin), fin);
    const checks = await page.textContent('#agent-run .ag-checks');
    check('checks before the fix, after the fix and after the agent show', /before fix \d+\/\d+/.test(checks) && /after fix \d+\/\d+/.test(checks) && /after agent (\d+)\/\1\b/.test(checks), checks);
    check('"Ask the agent" is hidden once every hard check passes', !(await vis('#btn-ask-agent')));
    check('the unit header shows all sensors pass', /(\d+) of \1 sensors pass/.test(await page.textContent('body')));
    await page.screenshot({ path: path.join(SHOT_DIR, 'agent_e2e_2_replay.png') });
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
