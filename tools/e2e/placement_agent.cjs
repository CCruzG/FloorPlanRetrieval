// E2E for "run agent" in the grid test tab (C7, 2026-11-20), replay mode only (no model call).
// Starts its own backend and Vite on ports that are none of the dev (5002, 5173), gate (5012, 5183),
// floor_plate_library (5022, 5193) or compose_plate (5025, 5196) ports. Stops only what it started.
// Env: API_PORT (5027), WEB_PORT (5197), TRANSCRIPT (a 001b transcript, default
// data/outputs/agent/2026-11-20_001b_1.json), LIB (boundary_library.json), SHOT_DIR, PLAYWRIGHT_PATH.
// Flow: import the library, load test_boundary_001b, retrieve, mode replay, choose the transcript,
// click "run agent"; check the status line, the step list, the agent log and the overlay (the
// returned steps ran through /graph_tools/run and the sensors equal the transcript's final sensors).
// Exit: 0 pass, 1 assertion failed, 3 Playwright not found.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const REPO = path.resolve(__dirname, '..', '..');
const API_PORT = process.env.API_PORT || '5027';
const WEB_PORT = process.env.WEB_PORT || '5197';
const APP = `http://127.0.0.1:${WEB_PORT}`;
const API = `http://127.0.0.1:${API_PORT}`;
const SHOT_DIR = process.env.SHOT_DIR || os.tmpdir();
const PY = process.env.PYTHON || path.join(REPO, '.venv', 'bin', 'python');
const LIB = process.env.LIB || path.resolve(REPO, '../test-boundaries/boundary_library.json');
const TRANSCRIPT = process.env.TRANSCRIPT || path.join(REPO, 'data/outputs/agent/2026-11-20_001b_1.json');
const NAME = 'test_boundary_001b';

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

let failed = 0;
const check = (name, ok, detail) => { if (!ok) failed++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${!ok && detail !== undefined ? ' :: ' + String(detail).slice(0, 300) : ''}`); };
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

(async () => {
  for (const p of [API_PORT, WEB_PORT]) {
    if (!(await portFree(p))) { console.error(`E2E FAIL: port ${p} is in use`); process.exit(1); }
  }
  const tr = JSON.parse(fs.readFileSync(TRANSCRIPT, 'utf8'));
  fs.mkdirSync(SHOT_DIR, { recursive: true });
  const env = { ...process.env, PYTHONHASHSEED: '0', GATE_API_PORT: API_PORT };
  const procs = [];
  const start = (cmd, args, opts) => { const p = spawn(cmd, args, { ...opts, detached: true, stdio: 'ignore' }); procs.push(p); return p; };
  let browser = null;
  let code = 1;
  try {
    start(PY, ['tools/e2e/run_backend.py', '--port', API_PORT], { cwd: REPO, env });
    start('./node_modules/.bin/vite', ['--port', WEB_PORT, '--strictPort', '--host', '127.0.0.1'], { cwd: path.join(REPO, 'apps/web'), env });
    if (!(await waitHttp(`${API}/graph_tools/schema`, 240))) throw new Error('backend did not start');
    if (!(await waitHttp(`${APP}/`, 60))) throw new Error('vite did not start');

    browser = await pw.chromium.launch({ headless: true });
    const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
    const errors = [];
    page.on('pageerror', (e) => errors.push('pageerror ' + String(e.message).slice(0, 200)));
    let agentReq = null, agentRes = null;
    page.on('request', (r) => { if (r.url().endsWith('/placement_agent/run')) { try { agentReq = JSON.parse(r.postData() || '{}'); } catch (e) { agentReq = {}; } } });
    page.on('response', async (r) => { if (r.url().endsWith('/placement_agent/run')) { try { agentRes = await r.json(); } catch (e) { /* ignore */ } } });

    await page.goto(APP);
    await sleep(1200);
    await page.setInputFiles('#fi-import-library', LIB);
    await sleep(500);
    await page.click('#tab-grid');
    await sleep(400);
    const idx = await page.evaluate((n) => [...document.querySelectorAll('#gt-lib option')].findIndex((o) => o.textContent === n) - 1, NAME);
    check(`library lists ${NAME}`, idx >= 0, idx);
    await page.selectOption('#gt-lib', String(idx));
    await sleep(300);
    const ret = page.waitForResponse((r) => r.url().endsWith('/relative_grid'), { timeout: 60000 });
    await page.click('#gt-retrieve');
    await ret;
    await sleep(500);

    check('mode select defaults to cli', (await page.inputValue('#gt-a-mode')) === 'cli');
    check('file input hidden outside replay', !(await page.isVisible('#gt-a-file')));
    await page.selectOption('#gt-a-mode', 'replay');
    check('file input shown in replay', await page.isVisible('#gt-a-file'));
    await page.setInputFiles('#gt-a-file', TRANSCRIPT);
    const res = page.waitForResponse((r) => r.url().endsWith('/graph_tools/run'), { timeout: 120000 });
    await page.click('#gt-a-run');
    await res;
    await sleep(800);

    check('request carried mode replay and the transcript', agentReq && agentReq.mode === 'replay' && agentReq.transcript && Array.isArray(agentReq.transcript.steps));
    check('/placement_agent/run answered with steps', agentRes && Array.isArray(agentRes.steps) && agentRes.steps.length === tr.steps.length, JSON.stringify(agentRes).slice(0, 200));
    const st = await page.evaluate(() => {
      const s = window.__gridTest.state;
      return { steps: s.steps.map((x) => x.tool), run: s.run && !s.run.error, log: s.run && s.run.log ? s.run.log.length : -1,
               stopped: s.run ? s.run.stopped_at : 'none', passed: s.run && s.run.sensors ? s.run.sensors.summary.passed : -1,
               list: document.getElementById('gt-steps').textContent, agent: document.getElementById('gt-agent').textContent,
               agentShown: document.getElementById('gt-agent').style.display, obs: document.getElementById('gt-obs').style.display,
               btn: document.getElementById('gt-a-run').disabled, a_status: document.getElementById('gt-a-status').textContent };
    });
    check('step list holds the returned steps', st.steps.length === tr.steps.length && st.steps.every((t, i) => t === tr.steps[i].tool), JSON.stringify(st.steps));
    check('step list text numbers every step', st.list.includes(`${tr.steps.length}. ${tr.steps[tr.steps.length - 1].tool}`), st.list);
    check('steps ran through /graph_tools/run (overlay data)', st.run && st.log === tr.steps.length && st.stopped === null, JSON.stringify(st));
    check('sensors equal the transcript final sensors', st.passed === tr.final_sensors.passed, `${st.passed} vs ${tr.final_sensors.passed}`);
    check('observation overlay visible', st.obs === 'block');
    check('agent log shows status, sensors and why', st.agentShown === 'block' && st.agent.includes(`agent ${tr.status}`) && /sensors before \d+\/\d+.*; after \d+\/\d+/.test(st.agent) && /why:/.test(st.agent), st.agent);
    check('button enabled and elapsed text cleared', !st.btn && st.a_status === '', `${st.btn} ${st.a_status}`);
    check('no page errors', errors.length === 0, errors.join(' | '));
    await page.screenshot({ path: path.join(SHOT_DIR, 'placement_agent_replay.png') });
    code = failed ? 1 : 0;
  } catch (e) {
    console.error('E2E ERROR', e && e.message);
    code = 1;
  } finally {
    if (browser) await browser.close();
    for (const p of procs) { try { process.kill(-p.pid, 'SIGTERM'); } catch (e) { /* gone */ } }
  }
  console.log(code === 0 ? 'E2E PASS' : 'E2E FAIL');
  process.exit(code);
})();
