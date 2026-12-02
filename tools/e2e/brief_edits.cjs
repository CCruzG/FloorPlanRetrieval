// Repro for two Unit-tab brief bugs (2026-12-02): balcony unticked on open; study stays ticked in the next unit.
// Read-only against a running app: APP (default 5173) and its backend. Does not start servers.
const fs = require('fs'), os = require('os'), path = require('path');
const APP = process.env.APP || 'http://127.0.0.1:5173';
const PLATE = process.env.PLATE || 'plate-5';
function findPlaywright() {
  const cands = [process.env.PLAYWRIGHT_PATH].filter(Boolean);
  const npx = path.join(os.homedir(), '.npm', '_npx');
  if (fs.existsSync(npx)) for (const d of fs.readdirSync(npx)) cands.push(path.join(npx, d, 'node_modules', 'playwright'));
  for (const c of cands) { try { return require(c); } catch (e) { /* next */ } }
  return null;
}
const pw = findPlaywright();
if (!pw) { console.error('Playwright not found'); process.exit(3); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const states = (page) => page.evaluate(() => Object.fromEntries(['balcony', 'study', 'storage', 'dining'].map((k) => [k, document.getElementById('chk-' + k).checked])));
(async () => {
  const browser = await pw.chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
  let cmp = null;
  page.on('response', async (r) => { if (r.url().endsWith('/compose_plate')) { try { cmp = await r.json(); } catch (e) { /* */ } } });
  await page.addInitScript(() => {
    window.__texts = [];
    const P = CanvasRenderingContext2D.prototype, ft = P.fillText, cr = P.clearRect;
    P.fillText = function (...a) { if (this.canvas && this.canvas.id === 'main-canvas') window.__texts.push(String(a[0])); return ft.apply(this, a); };
    P.clearRect = function (...a) { if (this.canvas && this.canvas.id === 'main-canvas' && a[0] === 0 && a[1] === 0) window.__texts = []; return cr.apply(this, a); };
  });
  await page.goto(`${APP}/${process.env.DEV==='0'?'':'?dev=true'}`); await sleep(1500);
  await page.click('#tab-fp');
  await page.waitForSelector('.fpl-row');
  if (await page.isVisible('#hud-head')) await page.click('#hud-head');
  await page.click(`.fpl-row[data-id="${PLATE}"] .fpl-load`); await sleep(400);
  if (process.env.MIX) for (const [t, v] of [['1B1b', 0], ['2B1b', 1], ['2B2b', 2], ['3B2b', 3]].map(([t, i]) => [t, process.env.MIX.split(',')[i === 0 ? 0 : i]])) await page.fill(`#fpl-mix-${t}`, v);
  if (process.env.LATE !== '1') await page.check('#fpl-chk-balcony');
  await page.click('#fpl-btn-assemble'); await sleep(3000);
  if (process.env.LATE === '1') { await page.check('#fpl-chk-balcony'); await sleep(1500); }
  if (process.env.MODE !== 'gen') {
    // The user's steps, no generate before the first open: open u1, tick balcony and study, back, open u3.
    const ids0 = await page.$$eval('#fpl-unit-buttons button[data-unit]', (bs) => bs.map((b) => b.dataset.unit));
    const badge = () => page.evaluate(() => window.__texts.filter((t) => / · /.test(t)));
    console.log('badges', JSON.stringify(await badge()));
    await page.dblclick(`#fpl-unit-buttons button[data-unit="${ids0[0]}"]`); await sleep(1200);
    console.log(ids0[0], 'open     ', JSON.stringify(await states(page)));
    await page.evaluate(() => { const b = document.getElementById('chk-balcony'); if (!b.checked) b.click(); document.getElementById('chk-study').click(); });
    console.log(ids0[0], 'bal+study', JSON.stringify(await states(page)));
    await page.click('#btn-back-to-plate'); await sleep(1500);
    console.log('badges', JSON.stringify(await badge()));
    await page.dblclick(`#fpl-unit-buttons button[data-unit="${ids0[2]}"]`); await sleep(1200);
    console.log(ids0[2], 'open     ', JSON.stringify(await states(page)));
    await page.click('#btn-back-to-plate'); await sleep(1000);
    let body = null;
    page.on('request', (r) => { if (r.url().endsWith('/compose_plate')) { try { body = JSON.parse(r.postData()); } catch (e) { /* */ } } });
    await page.click('#fpl-btn-compose');
    for (let i = 0; i < 3000 && !cmp; i++) await sleep(100);
    console.log('request briefs', JSON.stringify(body && body.briefs));
    for (const [id, sl] of Object.entries(cmp.record.slots)) console.log('slot', id, sl.status, JSON.stringify(sl.requirements), JSON.stringify(sl.brief_notes));
    await browser.close(); return;
  }
  await page.click('#fpl-btn-compose');
  for (let i = 0; i < 3000 && !cmp; i++) await sleep(100);
  await sleep(800);
  const slots = cmp.record.slots;
  for (const [id, s] of Object.entries(slots)) console.log('slot', id, s.status, JSON.stringify(s.requirements));
  const ids = Object.keys(slots);
  for (const leave of ['back', 'tab']) {
    console.log('--- leave by', leave);
    await page.dblclick(`#fpl-unit-buttons button[data-unit="${ids[0]}"]`); await sleep(1200);
    console.log(ids[0], 'open     ', JSON.stringify(await states(page)));
    await page.evaluate(() => document.getElementById('chk-study').click());
    console.log(ids[0], 'study on ', JSON.stringify(await states(page)));
    if (leave === 'back') await page.click('#btn-back-to-plate'); else await page.click('#tab-fp');
    await sleep(2500);
    await page.dblclick(`#fpl-unit-buttons button[data-unit="${ids[1]}"]`); await sleep(1200);
    console.log(ids[1], 'open     ', JSON.stringify(await states(page)));
    await page.click('#btn-back-to-plate'); await sleep(2000);
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
