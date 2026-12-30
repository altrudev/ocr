// node --test tests/
import test from 'node:test'; import assert from 'node:assert/strict'; import fs from 'node:fs'; import crypto from 'node:crypto';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url), here = p => new URL('../' + p, import.meta.url);
globalThis.ImageData = class { constructor(d, w, h) { this.data = d; this.width = w; this.height = h; } };
const E = require('../engine.js'); require('../instantly-ocr.js'); const P = globalThis.InstantlyOCR.parts;

const heat = (w, h, rects) => { const m = new Float32Array(w * h); for (const [x, y, rw, rh] of rects) for (let j = y; j < y + rh; j++) for (let i = x; i < x + rw; i++) m[j * w + i] = 0.9; return m; };

test('a text line is grown equally on every side, so letters keep their tops and bottoms', () => {
  const [b] = E.extractBoxes(heat(320, 96, [[40, 40, 200, 10]]), 320, 96, 320, 96);
  const top = 40 - b[0][1], left = 40 - b[0][0];
  assert.ok(top >= 7, `only ${top} added on top of a line 10 high`); assert.ok(Math.abs(top - left) <= 1);
});
test('text touching the edge of the picture is found', () => assert.equal(E.extractBoxes(heat(64, 64, [[0, 0, 40, 8]]), 64, 64, 64, 64).length, 1));
test('reading order: lines top to bottom, words on one line left to right', () => {
  const b = (x, y, h = 20) => [[x, y], [x + 50, y], [x + 50, y + h], [x, y + h]];
  assert.deepEqual(E.readingOrder([b(200, 12), b(0, 60), b(100, 7), b(0, 0)]).map(q => q[0]), [[0, 0], [100, 7], [200, 12], [0, 60]]);
});
test('the space between words is a character too', () => {
  const d = E.parseDictionary(fs.readFileSync(here('vendor/models/en_dict.txt'), 'utf8'));
  assert.equal(d.length, 95); assert.equal(E.alignDictionary(d, 97)[95], ' '); assert.equal(E.alignDictionary(['a'], 2).length, 1);
  assert.throws(() => E.alignDictionary(d, 6000), /does not match/);
});
test('decoding: repeats merge, a gap separates doubles, spaces stay, the score is the mean probability', () => {
  const dict = ['a', 'b', ' '], seq = [1, 1, 0, 1, 3, 2], out = new Float32Array(seq.length * 4).fill(0.05);
  seq.forEach((c, t) => { out[t * 4 + c] = 0.8; });
  const r = E.ctcDecode(out, seq.length, 4, dict); assert.equal(r.text, 'aa b'); assert.ok(Math.abs(r.score - 0.8) < 1e-6);
});
test('no picture can be blown up without end', () => {
  for (const [w, h] of [[600, 20], [20000, 900], [1, 1], [3000, 3000], [800, 60000]]) {
    const f = E.scaleFactor(w, h); assert.ok(f <= 3 && Math.max(w, h) * f <= 3000.5, `${w}x${h} -> ${f}`);
  }
});
test('unclear lines are left out, the rest keep the order they are read in', () => {
  const box = y => [[0, y], [100, y], [100, y + 20], [0, y + 20]];
  assert.deepEqual(E.analyzeLayout([{ text: 'a', score: 0.9, box: box(100) }, { text: 'b', score: 0.2, box: box(200) }, { text: 'c', score: 0.7, box: box(300) }], 400, 1000).map(l => l.text), ['a', 'c']);
});
test('light text on dark is turned round, paper is left as it is', () => {
  const px = v => new ImageData(new Uint8ClampedArray(64 * 64 * 4).fill(v), 64, 64), light = px(230);
  assert.equal(E.invertIfDark(px(30)).data[0], 225); assert.equal(E.invertIfDark(light), light);
});
test('tilt: found within 0.2 degrees, and blank, noisy or level pictures are left alone', () => {
  const w = 600, h = 400, page = deg => { const m = new Uint8Array(w * h), a = -deg * Math.PI / 180; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const u = x - w / 2, v = y - h / 2, r = u * Math.sin(-a) + v * Math.cos(a), c = u * Math.cos(a) + v * Math.sin(a); if (Math.abs(r) < 130 && Math.abs(c) < 220 && ((r + 130) % 30) < 9 && (c + 220) % 9 < 5) m[y * w + x] = 1; } return m; };
  for (const d of [-7.3, -3, 2.5, 6]) assert.ok(Math.abs(Math.abs(E.skewOfInk(page(d), w, h)) - Math.abs(d)) <= 0.2, `${d}: ${E.skewOfInk(page(d), w, h)}`);
  assert.equal(Math.sign(E.skewOfInk(page(4), w, h)), -Math.sign(E.skewOfInk(page(-4), w, h)));
  assert.equal(E.skewOfInk(page(0), w, h), 0); assert.equal(E.skewOfInk(new Uint8Array(w * h), w, h), 0);
  let s = 7; assert.equal(E.skewOfInk(Uint8Array.from({ length: w * h }, () => (s = s * 16807 % 2147483647) % 10 === 0 ? 1 : 0), w, h), 0);
});
test('a shadow is not ink', () => {
  const w = 200, h = 200, g = new Uint8ClampedArray(w * h * 4); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) g[(y * w + x) * 4] = 240 - x * 0.8;
  assert.equal(E.inkMask(g, w, h).reduce((a, b) => a + b), 0); g[(100 * w + 100) * 4] = 40; assert.equal(E.inkMask(g, w, h)[100 * w + 100], 1);
});
test('contrast repair leaves blank paper almost alone', () => {
  const w = 256, h = 256, d = new Uint8ClampedArray(w * h * 4); for (let i = 0; i < w * h; i++) { d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = 240 + (i * 7) % 5; d[i * 4 + 3] = 255; }
  const o = E.clahe(new ImageData(d, w, h)).data; let lo = 255, hi = 0; for (let i = 0; i < o.length; i += 4) { lo = Math.min(lo, o[i]); hi = Math.max(hi, o[i]); }
  assert.ok(hi - lo < 90, `paper grain was spread over ${hi - lo} levels`);
});
test('printed barcode numbers count as checked only with the right check digit', () => {
  const L = t => [{ text: t, score: 0.9 }];
  assert.equal(P.extractBarcodeDigits(L('0 36000 29145 2')).verified, true); assert.equal(P.extractBarcodeDigits(L('4006381333931')).format, 'ean_13');
  assert.equal(P.extractBarcodeDigits(L('036000291453')).verified, false); assert.equal(P.extractBarcodeDigits(L('12 MAIN ST')), null);
});
test('expiry dates and offers', () => {
  const L = t => [{ text: t }]; assert.equal(P.extractExpiryDate(L('Valid until 12/25/2027')), '12/25/2027'); assert.deepEqual(P.extractPromoDetails(L('20% off any drink')), ['20% off']);
});
test('every file in vendor/ is the one that was checked', () => {
  const want = Object.fromEntries(fs.readFileSync(here('vendor/SHA256SUMS'), 'utf8').trim().split('\n').map(l => l.split(/\s+/).reverse()));
  for (const f of Object.values(E.FILES)) assert.equal(crypto.createHash('sha256').update(fs.readFileSync(here(f))).digest('hex'), want[f.replace('vendor/', '')], f);
});
test('the page never puts text into HTML and names no other server', () => {
  for (const f of ['app.js', 'engine.js', 'instantly-ocr.js', 'sw.js']) { const s = fs.readFileSync(here(f), 'utf8'); assert.doesNotMatch(s, /innerHTML|insertAdjacentHTML|document\.write|https?:\/\//, f); }
  assert.match(fs.readFileSync(here('index.html'), 'utf8'), /connect-src 'self'/);
});
