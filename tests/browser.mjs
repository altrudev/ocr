// The whole app in a real browser, with pictures it draws itself. Needs Playwright, which is not part of this repo:
//   PLAYWRIGHT=/folder/that/has/node_modules  [CHROME=/path/to/chrome]  [SHOTS=/folder]  node tests/browser.mjs
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import assert from 'node:assert/strict';
import { createRequire } from 'node:module'; import { fileURLToPath } from 'node:url';
const { chromium } = createRequire(path.resolve(process.env.PLAYWRIGHT || '.') + '/')('playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), shots = process.env.SHOTS;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json', '.png': 'image/png' };
let broken = false;
const server = http.createServer((q, a) => {
  let p = path.join(root, decodeURIComponent(q.url.split('?')[0]).replace(/^\/ocr\//, '/')); if (p.endsWith('/')) p += 'index.html';
  if ((broken && p.endsWith('.onnx')) || !q.url.startsWith('/ocr/') || !fs.existsSync(p)) { a.writeHead(404); return a.end(); }
  a.writeHead(200, { 'content-type': TYPES[path.extname(p)] || 'application/octet-stream' }); fs.createReadStream(p).pipe(a);
}).listen(0);
const home = `http://localhost:${server.address().port}/ocr/`;
const browser = await chromium.launch({ executablePath: process.env.CHROME, args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] });
const context = await browser.newContext({ viewport: { width: 360, height: 780 }, permissions: ['camera', 'clipboard-read', 'clipboard-write'] });
const page = await context.newPage(), errors = [], outside = [];
page.on('pageerror', e => errors.push(e.message)); page.on('console', m => m.type() === 'error' && !broken && errors.push(m.text()));
context.on('request', r => { if (!/^(blob:)?http:\/\/localhost/.test(r.url())) outside.push(r.url()); });

const draw = o => page.evaluate(async ({ lines, w = 1100, h = 900, size = 40, turn = 0, ink = '#111', paper = '#fff', noise = 0, shade = false }) => {
  const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d');
  x.fillStyle = paper; x.fillRect(0, 0, w, h); x.translate(w / 2, h / 2); x.rotate(turn * Math.PI / 180); x.translate(-w / 2, -h / 2);
  x.fillStyle = ink; x.font = `${size}px sans-serif`; lines.forEach((l, i) => x.fillText(l, size * 1.5, size * 3 + i * size * 1.9));
  x.setTransform(1, 0, 0, 1, 0, 0);
  if (shade) { const g = x.createLinearGradient(0, 0, w, h); g.addColorStop(0, 'rgba(0,0,0,0)'); g.addColorStop(1, 'rgba(0,0,0,.55)'); x.fillStyle = g; x.fillRect(0, 0, w, h); }
  if (noise) { const d = x.getImageData(0, 0, w, h); let s = 1; for (let i = 0; i < d.data.length; i += 4) { s = (s * 16807) % 2147483647; const n = (s / 2147483647 - .5) * noise; for (let k = 0; k < 3; k++) d.data[i + k] += n; } x.putImageData(d, 0, 0); }
  return c.toDataURL(w * h > 4e6 ? 'image/jpeg' : 'image/png', 0.85).split(',')[1];
}, o).then(a => Buffer.from(a, 'base64'));
const settled = () => page.waitForFunction(() => document.getElementById('progress').hidden && !/^(Load|Clean|Read(ing)?$|The text will)/.test(document.getElementById('status').textContent), null, { timeout: 90000 });
const read = async buffer => {
  await page.evaluate(() => { document.getElementById('status').textContent = 'The text will'; });
  await page.setInputFiles('#file', { name: 'x.png', mimeType: 'image/png', buffer }); await settled();
  return page.evaluate(() => ({ text: document.getElementById('output').hidden ? null : document.getElementById('text').value, status: document.getElementById('status').textContent }));
};
const near = (got, want) => { const a = got.replace(/\s+/g, ' ').trim(), b = want.join(' '); const m = Array.from({ length: a.length + 1 }, (_, i) => [i]); for (let j = 1; j <= b.length; j++) m[0][j] = j; for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) m[i][j] = Math.min(m[i - 1][j] + 1, m[i][j - 1] + 1, m[i - 1][j - 1] + (a[i - 1] !== b[j - 1])); return 1 - m[a.length][b.length] / b.length; };
let failed = 0;
const check = async (name, f) => { const t = Date.now(); try { const n = await f(); console.log('ok  ', name, n ?? '', `${Date.now() - t} ms`); } catch (e) { failed++; console.log('FAIL', name, '\n    ', e.message.slice(0, 900)); } };

const NOTE = ['Meeting notes for Tuesday', 'The quick brown fox jumps over 13 lazy dogs.', 'Invoice total: $1,284.50', 'Please reply by 14 March 2027.'];
const reads = (name, o, least) => check(name, async () => { const r = await read(await draw(o)), s = r.text ? near(r.text, o.lines) : 0; assert.ok(s >= least, `${(s * 100).toFixed(1)}% right:\n${r.text || r.status}`); return (s * 100).toFixed(1) + '% right'; });

await page.goto(home); await page.waitForFunction(() => navigator.serviceWorker.controller);
if (shots) await page.screenshot({ path: shots + '/start.png', fullPage: true });
await check('missing engine file: says so, and trying again works', async () => {
  broken = true; const r = await read(await draw({ lines: NOTE })); assert.match(r.status, /missing/); broken = false;
  const s = await read(await draw({ lines: NOTE })); assert.ok(s.text, s.status);
});
await reads('plain page', { lines: NOTE }, 0.98);
if (shots) { await page.screenshot({ path: shots + '/phone.png', fullPage: true }); await page.setViewportSize({ width: 1280, height: 860 }); await page.screenshot({ path: shots + '/desktop.png' }); await page.setViewportSize({ width: 360, height: 780 }); }
await reads('tilted 4 degrees', { lines: NOTE, turn: 4 }, 0.95);
await reads('tilted -6 degrees', { lines: NOTE, turn: -6 }, 0.95);
await reads('screenshot, small light text on dark', { lines: NOTE, w: 700, h: 300, size: 18, ink: '#ddd', paper: '#1b2330' }, 0.95);
await reads('phone photo, 12 megapixels, shaded and grainy', { lines: [...NOTE, ...NOTE], w: 3000, h: 4000, size: 110, shade: true, noise: 60 }, 0.95);
await reads('old page', { lines: NOTE, shade: true, noise: 80, paper: '#e6d9b8' }, 0.9);
await reads('receipt', { lines: ['HARBOUR COFFEE', 'Latte 4.75', 'Muffin 3.50', 'TOTAL 8.25'], w: 500, h: 700, size: 34, noise: 30 }, 0.95);
await check('text that looks like HTML stays text', async () => { const r = await read(await draw({ lines: ['<img src=x onerror=pwned=1>', 'Hello world'], size: 50 })); assert.match(r.text, /<img/); assert.match(r.text, /Hello world/); assert.equal(await page.evaluate(() => window.pwned), undefined); assert.equal(await page.evaluate(() => document.querySelectorAll('#lines img').length), 0); });
await check('blank picture', async () => assert.match((await read(await draw({ lines: [] }))).status, /No text found/));
await check('a file that is not a picture', async () => assert.match((await read(Buffer.from('hello'))).status, /could not be opened/));
await check('copy', async () => { await read(await draw({ lines: NOTE })); await page.click('#copy'); assert.match(await page.evaluate(() => navigator.clipboard.readText()), /Invoice/); });
await check('camera: open, take a picture, camera light off', async () => {
  await page.click('#camera'); await page.waitForFunction(() => document.getElementById('video').videoWidth > 0);
  await page.evaluate(() => { window.track = document.getElementById('video').srcObject.getTracks()[0]; document.getElementById('status').textContent = 'The text will'; });
  await page.click('#shoot'); await settled(); assert.equal(await page.evaluate(() => window.track.readyState), 'ended');
});
await check('the second of two quick pictures wins', async () => {
  const [a, b] = [await draw({ lines: ['First picture here'] }), await draw({ lines: ['Second picture here'] })];
  await page.setInputFiles('#file', { name: 'a.png', mimeType: 'image/png', buffer: a }); await page.waitForTimeout(60); assert.match((await read(b)).text, /Second/);
  await page.waitForTimeout(1500); assert.match(await page.inputValue('#text'), /Second/);
});
await check('coupon module: name, date, offer, checked barcode', async () => {
  await page.addScriptTag({ url: 'instantly-ocr.js' });
  const png = await draw({ lines: ['Harbour Coffee', '20% off any drink', 'Valid until 12/25/2027', '036000291452'], size: 50 });
  const r = await page.evaluate(async bytes => { const i = await createImageBitmap(new Blob([new Uint8Array(bytes)])); const o = new InstantlyOCR(); await o.init(); return o.analyze(i); }, [...png]);
  assert.equal(r.merchantName, 'Harbour Coffee'); assert.equal(r.expiryDate, '12/25/2027'); assert.equal(r.barcode.rawValue, '036000291452'); assert.equal(r.barcode.verified, true); assert.equal(r.category, 'coupon');
});
await check('works with the server gone', async () => {
  await page.waitForFunction(() => /Works offline/.test(document.getElementById('offline').textContent)); await context.setOffline(true); await new Promise(r => { server.closeAllConnections(); server.close(r); });
  await page.reload(); const s = await read(await draw({ lines: NOTE })); assert.match(s.text, /Invoice total/); await context.setOffline(false);
});
await check('nothing asked for from any other server', () => assert.deepEqual(outside, []));
await check('no errors on the page', () => assert.deepEqual(errors, []));
await check('fits a 360 px phone', async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)));
await browser.close(); console.log(failed ? `${failed} failed` : 'all passed'); process.exit(failed ? 1 : 0);
