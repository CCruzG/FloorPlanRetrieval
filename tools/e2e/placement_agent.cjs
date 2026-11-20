// E2E for "run agent" in the grid test tab (C7, 2026-11-20), replay mode only (no model call).
// Starts its own backend and Vite on ports that are none of the dev (5002, 5173), gate (5012, 5183),
// floor_plate_library (5022, 5193) or compose_plate (5025, 5196) ports. Stops only what it started.
// Env: API_PORT (5027), WEB_PORT (5197), TRANSCRIPT (a 001b transcript, default
// data/outputs/agent/2026-11-20_001b_1.json), LIB (boundary_library.json), SHOT_DIR, PLAYWRIGHT_PATH.
// Flow: import the library, load test_boundary_001b, retrieve, mode replay, choose the transcript,
// click "run agent"; then the result view (canvas model: labels, positions, badges from the run), a swap+move run, undo, clear. Check the status line, the step list, the agent log and the overlay (the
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
    page.on('console', (m) => { if (m.type() === 'error') errors.push('console ' + m.text().slice(0, 200)); });
    page.on('pageerror', (e) => errors.push('pageerror ' + String(e.message).slice(0, 200)));
    let agentReq = null, agentRes = null;
    page.on('request', (r) => { if (r.url().endsWith('/placement_agent/run')) { try { agentReq = JSON.parse(r.postData() || '{}'); } catch (e) { agentReq = {}; } } });
    page.on('response', async (r) => { if (r.url().endsWith('/placement_agent/run')) { try { agentRes = await r.json(); } catch (e) { /* ignore */ } } });

    await page.goto(`${APP}/?dev=true`);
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
    // result view: the canvas shows the run's final state
    const rv = await page.evaluate(() => {
      const g = window.__gridTest, S = g.state, m = g.resultModel();
      const fail = (S.run.sensors.checks || []).filter((c) => !c.ok);
      return { on: document.getElementById('gt-showresult').checked, model: !!m, nbadge: m ? m.badges.length : -1,
               badRooms: m ? m.badges.filter((b) => b.failing.length).map((b) => b.id).sort() : [],
               runBad: [...new Set(fail.flatMap((c) => c.failing_rooms || []))].sort(),
               badNames: m ? [...new Set(m.badges.flatMap((b) => b.failing))].sort() : [], runNames: fail.map((c) => c.sensor).sort(),
               passed: m ? m.sensors.passed : -1, panel: document.getElementById('gt-sensors').textContent,
               stepsText: document.getElementById('gt-steps').textContent };
    });
    check('show result is on after the run and the model exists', rv.on && rv.model, JSON.stringify(rv));
    check('badges come from the run sensors', rv.nbadge > 0 && rv.passed === tr.final_sensors.passed && rv.badRooms.every((id) => rv.runBad.includes(id)), JSON.stringify(rv));
    check('sensor panel reads the run result', rv.panel.includes('run result') && rv.panel.includes(`${tr.final_sensors.passed}/`), rv.panel);
    check('agent steps are marked as applied by the run', rv.stepsText.includes('applied by run'), rv.stepsText);

    // walls, doors, windows on the result view
    const wl = await page.evaluate(() => { const g = window.__gridTest; const lbl = document.getElementById('gt-drawwalls-lbl'); return { vis: lbl.style.display !== 'none', on: document.getElementById('gt-drawwalls').checked, w: g.wallStats() }; });
    check('walls checkbox shown and on in the result view', wl.vis && wl.on, JSON.stringify(wl));
    check('wall geometry has polygons, doors > 0 and windows > 0', wl.w && wl.w.polygons > 0 && wl.w.doors > 0 && wl.w.windows > 0, JSON.stringify(wl.w));
    await page.uncheck('#gt-drawwalls');
    check('walls off gives no wall stats', (await page.evaluate(() => window.__gridTest.wallStats())) === null);
    await page.check('#gt-drawwalls');
    await page.screenshot({ path: path.join(SHOT_DIR, 'placement_agent_walls.png') });

    // a step list the panel did not apply itself: swap r_2 and r_3, move r_4; the canvas model shows the final label and position
    const before = await page.evaluate(() => { const S = window.__gridTest.state; return { lab: Object.fromEntries(S.rg.nodes.map((n) => [n.id, n.label])), ids: S.rg.nodes.map((n) => n.id), pos: (S.pos['r_4'] || []).slice() }; });
    const mv = [before.pos[0] + 0.03, before.pos[1]];
    await page.evaluate(([mv]) => { const S = window.__gridTest.state; S.steps = [{ tool: 'swap_rooms', params: { a: 'r_2', b: 'r_3' }, undo: null }, { tool: 'move_node', params: { id: 'r_4', pos: mv }, undo: null }]; }, [mv]);
    const res2 = page.waitForResponse((r) => r.url().endsWith('/graph_tools/run'), { timeout: 120000 });
    await page.click('#gt-t-run');
    await res2;
    await sleep(600);
    const sw = await page.evaluate(() => {
      const g = window.__gridTest, S = g.state, m = g.resultModel();
      const n = (id) => (m ? m.nodes.find((q) => q.id === id) : null) || {};
      return { stopped: S.run.stopped_at, l2: n('r_2').label, l3: n('r_3').label, p0: n('r_4').pos, localL2: S.rg.nodes.find((q) => q.id === 'r_2').label,
               roomL2: m ? (m.rooms.find((q) => q.id === 'r_2') || {}).label : null, localPos: S.pos['r_4'].slice() };
    });
    check('swap ran (no rejection)', sw.stopped === null, JSON.stringify(sw));
    check('canvas model shows the swapped labels', sw.l2 === before.lab['r_3'] && sw.l3 === before.lab['r_2'] && sw.roomL2 === before.lab['r_3'], JSON.stringify([sw, before.lab]));
    check('canvas model shows the final node position', sw.p0 && Math.abs(sw.p0[0] - mv[0]) < 1e-6 && Math.abs(sw.p0[1] - mv[1]) < 1e-6, JSON.stringify([sw.p0, mv]));
    check('local state is untouched by the run', sw.localL2 === before.lab['r_2'] && Math.abs(sw.localPos[0] - before.pos[0]) < 1e-9);
    await page.uncheck('#gt-showresult');
    const off = await page.evaluate(() => ({ m: window.__gridTest.resultModel(), panel: document.getElementById('gt-sensors').textContent }));
    check('show result off returns to the local view', off.m === null && !off.panel.includes('run result'), off.panel);
    await page.check('#gt-showresult');
    // undo last on a run-applied step: drop it and re-run the rest
    const res3 = page.waitForResponse((r) => r.url().endsWith('/graph_tools/run'), { timeout: 120000 });
    await page.click('#gt-t-undo');
    const r3 = await (await res3).json();
    await sleep(600);
    const un = await page.evaluate(() => { const g = window.__gridTest, S = g.state, m = g.resultModel(); return { steps: S.steps.map((x) => x.tool), p0: m ? m.nodes.find((q) => q.id === 'r_4').pos : null, l2: m ? m.nodes.find((q) => q.id === 'r_2').label : null }; });
    check('undo re-ran the remaining steps', un.steps.length === 1 && un.steps[0] === 'swap_rooms' && r3.log.length === 1, JSON.stringify([un, r3.log.length]));
    check('result view updated after undo', un.p0 && Math.abs(un.p0[0] - before.pos[0]) < 1e-6 && un.l2 === before.lab['r_3'], JSON.stringify([un, before]));
    await page.click('#gt-t-clear');
    await sleep(300);
    const cl = await page.evaluate(() => { const g = window.__gridTest; return { steps: g.state.steps.length, run: g.state.run, m: g.resultModel() }; });
    check('clear returns to the local state', cl.steps === 0 && cl.run === null && cl.m === null, JSON.stringify(cl));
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
