// E2E: Unit tab room swap (F2, 2026-11-24). Not in the gate stage.
// Flow: 005b, retrieve, rank 1, relative realiser, generate; select two nodes of the generated
// plan and press "swap selected rooms". The swap must go to /graph_tools/run as a swap_rooms
// step on the generated plan and redraw it. A later "generate" replays the swap; "undo last
// swap" drops it and generates through /generate again.
//
// Env: APP_URL (default http://127.0.0.1:5173), LIB (boundary_library.json), OUT_DIR,
//      PLAYWRIGHT_PATH (optional). Needs a running backend behind the Vite proxy.
// Exit: 0 pass, 1 a check failed, 3 Playwright not found.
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

const REPO = path.resolve(__dirname, '..', '..');
const APP = process.env.APP_URL || 'http://127.0.0.1:5173';
const LIB = process.env.LIB || path.resolve(REPO, '..', 'test-boundaries', 'boundary_library.json');
const OUT = process.env.OUT_DIR || '/tmp/e2e_unit_swap';
fs.mkdirSync(OUT, { recursive: true });

let failed = 0;
function check(name, ok, detail) {
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail !== undefined && !ok ? ' :: ' + String(detail).slice(0, 300) : ''}`);
}

(async () => {
  const browser = await pw.chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
  const pageErrors = [];
  const calls = [];   // [route, request body, response json]
  page.on('pageerror', (e) => pageErrors.push(String(e.message).slice(0, 200)));
  page.on('response', async (r) => {
    const u = r.url();
    if (r.request().method() !== 'POST') return;
    const route = u.endsWith('/graph_tools/run') ? 'tools' : u.endsWith('/generate') ? 'generate' : u.endsWith('/swap_nodes') ? 'swap_nodes' : null;
    if (!route) return;
    let body = null, json = null;
    try { body = JSON.parse(r.request().postData()); } catch (e) { /* ignore */ }
    try { json = await r.json(); } catch (e) { /* ignore */ }
    calls.push([route, body, json, r.status()]);
  });
  await page.addInitScript(() => {
    window.__arcs = [];
    const P = CanvasRenderingContext2D.prototype;
    const oa = P.arc;
    P.arc = function (...a) {
      if (this.canvas && this.canvas.id === 'main-canvas') {
        const m = this.getTransform();
        window.__arcs.push([m.a * a[0] + m.c * a[1] + m.e, m.b * a[0] + m.d * a[1] + m.f, a[2] * Math.abs(m.a), this.canvas.width]);
      }
      return oa.apply(this, a);
    };
    const oc = P.clearRect;
    P.clearRect = function (...a) {
      if (this.canvas && this.canvas.id === 'main-canvas' && a[0] === 0 && a[1] === 0) window.__arcs = [];
      return oc.apply(this, a);
    };
  });
  const clk = (id) => page.evaluate((i) => document.getElementById(i).click(), id);
  const readout = () => page.evaluate(() => document.getElementById('swap-readout').textContent);
  const waitRoute = (suffix) => page.waitForResponse((r) => r.url().endsWith(suffix) && r.request().method() === 'POST', { timeout: 90000 });
  const nodeArcs = () => page.evaluate(() => {
    const r = document.getElementById('main-canvas').getBoundingClientRect();
    const seen = new Map();
    for (const o of window.__arcs) {
      const k = Math.round(o[0]) + ',' + Math.round(o[1]);
      if (o[2] >= 3 && o[2] <= 40) seen.set(k, [r.x + o[0] * r.width / o[3], r.y + o[1] * r.width / o[3]]);
    }
    return [...seen.values()];
  });

  try {
    await page.goto(`${APP}/?dev=true`);
    await page.waitForTimeout(1200);
    await page.evaluate(() => { document.getElementById('sel-realiser').value = 'relative'; });
    await page.setInputFiles('#fi-import-library', LIB);
    await page.waitForTimeout(500);
    const hit = await page.evaluate(() => {
      const els = [...document.querySelectorAll('#lib-list *')].filter((e) => e.children.length === 0 && /005b/.test(e.textContent));
      if (els[0]) { els[0].click(); return els[0].textContent; }
      return null;
    });
    check('boundary 005b loaded', hit !== null);
    await page.click('#run-btn');
    await page.waitForSelector('.result-card', { timeout: 60000 });
    await page.waitForTimeout(800);
    await page.locator('.result-card').nth(0).click();
    await page.waitForTimeout(600);

    await Promise.all([waitRoute('/generate'), clk('btn-generate')]);
    await page.waitForTimeout(500);
    const g0 = calls.filter((c) => c[0] === 'generate').at(-1);
    check('generate (relative) ok', g0 && g0[3] === 200 && !g0[2].error, g0 && g0[2] && g0[2].error);
    // graph on, so the generated plan's nodes are drawn and clickable
    await page.evaluate(() => { const c = document.getElementById('chk-show-graph'); if (c && !c.checked) c.click(); });
    await page.waitForTimeout(400);

    // Try node pairs until a swap is accepted (same-label pairs are rejected by design).
    const arcs = await nodeArcs();
    check('generated plan draws nodes', arcs.length >= 2, arcs.length);
    let swapped = null, tried = 0, rejections = [];
    outer: for (let i = 0; i < arcs.length && tried < 12; i++) {
      for (let j = i + 1; j < arcs.length && tried < 12; j++) {
        // clear the selection: a third click drops the oldest, so click i and j fresh after a reset
        await page.evaluate(() => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })));
        const sel = async () => page.evaluate(() => document.getElementById('btn-swap-nodes').disabled);
        await page.mouse.click(arcs[i][0], arcs[i][1]); await page.waitForTimeout(120);
        await page.mouse.click(arcs[j][0], arcs[j][1]); await page.waitForTimeout(120);
        if (await sel()) continue;
        tried++;
        await Promise.all([waitRoute('/graph_tools/run'), clk('btn-swap-nodes')]);
        await page.waitForTimeout(500);
        const txt = await readout();
        if (/^Swapped/.test(txt)) { swapped = txt; break outer; }
        rejections.push(txt);
      }
    }
    check('a swap was accepted', !!swapped, rejections.slice(0, 4).join(' | '));
    check('no /swap_nodes call', !calls.some((c) => c[0] === 'swap_nodes'));
    const t1 = calls.filter((c) => c[0] === 'tools').at(-1);
    if (swapped && t1) {
      const steps = t1[1].steps || [];
      check('request: one swap_rooms step', steps.length === 1 && steps[0].tool === 'swap_rooms', JSON.stringify(steps));
      check('response: status ok, not stopped, sensors present', t1[2].status === 'ok' && t1[2].stopped_at === null && !!t1[2].sensors, JSON.stringify(t1[2].stopped_at));
      const labelsOf = (resp) => Object.fromEntries((resp.rooms || []).map((r) => [r.id, r.type]));
      const before = labelsOf(g0[2]), after = labelsOf(t1[2]);
      const changed = Object.keys(after).filter((k) => before[k] !== undefined && before[k] !== after[k]);
      check('swapped rooms changed label', changed.length >= 2, JSON.stringify(changed));
      const edits = await page.evaluate(() => document.getElementById('moves-applied')?.textContent || '');
      check('edits list shows the swap', /swap /.test(edits), edits);
      const undoVisible = await page.evaluate(() => getComputedStyle(document.getElementById('btn-swap-reset')).display !== 'none');
      check('undo last swap visible', undoVisible);
      await page.locator('#main-canvas').screenshot({ path: path.join(OUT, 'swapped.png') });

      // regenerate keeps the swap
      await Promise.all([waitRoute('/graph_tools/run'), clk('btn-generate')]);
      await page.waitForTimeout(400);
      const t2 = calls.filter((c) => c[0] === 'tools').at(-1);
      check('generate replays the swap through /graph_tools/run', t2 !== t1 && (t2[1].steps || []).length === 1, JSON.stringify(t2 && t2[1].steps));

      // undo goes back to /generate
      await Promise.all([waitRoute('/generate'), clk('btn-swap-reset')]);
      await page.waitForTimeout(400);
      const g1 = calls.filter((c) => c[0] === 'generate').at(-1);
      check('undo regenerates through /generate', g1 !== g0 && g1[3] === 200);
      check('undo restores the labels', JSON.stringify(labelsOf(g1[2])) === JSON.stringify(before));
      check('undo readout', /Swaps cleared/.test(await readout()), await readout());
    }
    check('no page errors', pageErrors.length === 0, pageErrors.join(' | '));
  } catch (err) {
    check('script ran', false, err.stack);
  }
  await browser.close();
  console.log(failed ? `E2E FAIL (${failed})` : 'E2E PASS');
  process.exit(failed ? 1 : 0);
})();
