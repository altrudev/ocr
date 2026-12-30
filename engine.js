/**
 * ALTRU OCR engine: image clean-up + PaddleOCR models + reading order.
 * By ALTRU.dev. MIT licence.
 *
 * One engine for app.js and instantly-ocr.js. Nothing is fetched from anywhere but the folder this file is in.
 */
(function (global) {
'use strict';

const BASE = (typeof document !== 'undefined' && document.currentScript && document.currentScript.src)
  ? new URL('.', document.currentScript.src).href : './';
const FILES = {
  runtime: 'vendor/ort/ort.wasm.min.js',
  loader: 'vendor/ort/ort-wasm-simd-threaded.mjs',
  wasm: 'vendor/ort/ort-wasm-simd-threaded.wasm',
  det: 'vendor/models/PP-OCRv5_mobile_det_infer.onnx',
  rec: 'vendor/models/en_PP-OCRv4_mobile_rec_infer.onnx',
  dict: 'vendor/models/en_dict.txt',
};
const MAX_SIDE = 3000;      // bigger photos are scaled down first, so a phone doesn't run out of memory
const MIN_CONFIDENCE = 0.5; // lines the model itself doubts more than this are left out

// ── Canvas helpers ──
function createCanvas(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas'); c.width = w; c.height = h; return c;
}
function getCtx(canvas) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('This browser could not open a drawing surface.');
  return ctx;
}
function clamp(v, lo = 0, hi = 255) { return v < lo ? lo : v > hi ? hi : v; }
function lum(r, g, b) { return 0.299 * r + 0.587 * g + 0.114 * b; }

/** Pixels of an image, canvas or video, on white, no side longer than MAX_SIDE. */
function imageDataFromSource(source) {
  if (typeof ImageData !== 'undefined' && source instanceof ImageData) return source;
  const w = source.naturalWidth || source.videoWidth || source.width;
  const h = source.naturalHeight || source.videoHeight || source.height;
  if (!w || !h) throw new Error('The picture is empty.');
  const s = Math.min(1, MAX_SIDE / Math.max(w, h));
  const cw = Math.max(1, Math.round(w * s)), ch = Math.max(1, Math.round(h * s));
  const ctx = getCtx(createCanvas(cw, ch));
  ctx.fillStyle = '#FFF'; ctx.fillRect(0, 0, cw, ch);
  ctx.drawImage(source, 0, 0, cw, ch);
  return ctx.getImageData(0, 0, cw, ch);
}

// ── Clean-up steps ──
function toGrayscale(imageData) {
  const { data, width, height } = imageData;
  const out = new Uint8ClampedArray(data.length);
  for (let i = 0; i < data.length; i += 4) {
    const g = lum(data[i], data[i+1], data[i+2]);
    out[i] = out[i+1] = out[i+2] = g;
    out[i+3] = data[i+3];
  }
  return new ImageData(out, width, height);
}

// The image is split into a grid (8 x 8), not into tiles of 8 pixels: tiny tiles turn paper grain into noise.
function clahe(imageData, grid = 8, clipLimit = 2.0) {
  const gray = toGrayscale(imageData);
  const { data, width, height } = gray;
  const out = new Uint8ClampedArray(data.length);
  const tilesX = Math.max(1, Math.min(grid, width >> 4));
  const tilesY = Math.max(1, Math.min(grid, height >> 4));
  const tw = width / tilesX, th = height / tilesY;

  const cdfs = [];
  for (let ty = 0; ty < tilesY; ty++) {
    cdfs[ty] = [];
    for (let tx = 0; tx < tilesX; tx++) {
      const hist = new Float64Array(256);
      const x0 = Math.round(tx * tw), y0 = Math.round(ty * th);
      const x1 = Math.round((tx+1) * tw), y1 = Math.round((ty+1) * th);
      const area = Math.max(1, (x1-x0) * (y1-y0));
      for (let y = y0; y < y1 && y < height; y++)
        for (let x = x0; x < x1 && x < width; x++)
          hist[data[(y*width+x)*4]]++;
      const limit = Math.max(1, clipLimit * (area/256));
      let excess = 0;
      for (let i = 0; i < 256; i++) { if (hist[i]>limit) { excess+=hist[i]-limit; hist[i]=limit; } }
      const inc = excess/256;
      for (let i = 0; i < 256; i++) hist[i] += inc;
      const cdf = new Float64Array(256);
      cdf[0] = hist[0];
      for (let i = 1; i < 256; i++) cdf[i] = cdf[i-1]+hist[i];
      const cMin = cdf[0], cMax = cdf[255], den = Math.max(1, cMax-cMin);
      for (let i = 0; i < 256; i++) cdf[i] = Math.round(((cdf[i]-cMin)/den)*255);
      cdfs[ty][tx] = cdf;
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const pi = (y*width+x)*4, v = data[pi];
      const ftx = (x/tw)-0.5, fty = (y/th)-0.5;
      const tx0 = clamp(Math.floor(ftx),0,tilesX-1), ty0 = clamp(Math.floor(fty),0,tilesY-1);
      const tx1 = Math.min(tx0+1,tilesX-1), ty1 = Math.min(ty0+1,tilesY-1);
      const fx = Math.max(0,Math.min(1,ftx-tx0)), fy = Math.max(0,Math.min(1,fty-ty0));
      const r = (1-fy)*((1-fx)*cdfs[ty0][tx0][v]+fx*cdfs[ty0][tx1][v])+fy*((1-fx)*cdfs[ty1][tx0][v]+fx*cdfs[ty1][tx1][v]);
      out[pi]=out[pi+1]=out[pi+2]=clamp(Math.round(r)); out[pi+3]=255;
    }
  }
  return new ImageData(out, width, height);
}

/** 1 where a pixel is clearly darker than what is around it. Shadows and coloured paper don't count as ink. */
function inkMask(gray, w, h, half = 8, darker = 18) {
  const sums = new Float64Array((w + 1) * (h + 1)), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) { let row = 0; for (let x = 0; x < w; x++) { row += gray[(y * w + x) * 4]; sums[(y + 1) * (w + 1) + x + 1] = sums[y * (w + 1) + x + 1] + row; } }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const y0 = Math.max(0, y - half), y1 = Math.min(h, y + half + 1), x0 = Math.max(0, x - half), x1 = Math.min(w, x + half + 1);
    const mean = (sums[y1 * (w + 1) + x1] - sums[y0 * (w + 1) + x1] - sums[y1 * (w + 1) + x0] + sums[y0 * (w + 1) + x0]) / ((y1 - y0) * (x1 - x0));
    out[y * w + x] = gray[(y * w + x) * 4] < mean - darker ? 1 : 0;
  }
  return out;
}

/**
 * How sharply the ink falls into rows when it is turned by each angle: straight text lines give the strongest rows.
 * Answers 0 when no angle is clearly better than leaving the picture alone.
 */
function skewOfInk(ink, w, h, range = 10) {
  const xs = [], ys = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (ink[y * w + x]) { xs.push(x - w / 2); ys.push(y - h / 2); }
  if (xs.length < 50) return 0;
  const size = Math.ceil(Math.hypot(w, h)) + 4, rows = new Float64Array(size);
  const score = deg => {
    const s = Math.sin(deg * Math.PI / 180), c = Math.cos(deg * Math.PI / 180); rows.fill(0);
    for (let i = 0; i < xs.length; i++) rows[Math.round(xs[i] * s + ys[i] * c + size / 2)]++;
    let t = 0; for (let i = 1; i < size; i++) t += (rows[i] - rows[i - 1]) ** 2; return t;
  };
  const flat = score(0); let best = 0, top = flat;
  const look = (from, to, step) => { for (let a = from; a <= to + 1e-9; a += step) { const v = score(a); if (v > top) { top = v; best = a; } } };
  look(-range, range, 0.5); look(best - 0.4, best + 0.4, 0.1);
  return top > flat * 1.15 && Math.abs(best) < range ? Math.round(best * 10) / 10 : 0;
}

/** The angle, in degrees, to turn the picture by so its lines are level. */
function estimateSkewAngle(gray) {
  const { width, height } = gray, scale = Math.min(1, 800 / Math.max(width, height));
  const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale));
  const src = createCanvas(width, height); getCtx(src).putImageData(gray, 0, 0);
  const ctx = getCtx(createCanvas(w, h)); ctx.imageSmoothingQuality = 'high'; ctx.drawImage(src, 0, 0, w, h);
  return skewOfInk(inkMask(ctx.getImageData(0, 0, w, h).data, w, h), w, h);
}

function turn(imageData, angle) {
  const { width, height } = imageData, rad = angle * Math.PI / 180;
  const cos = Math.abs(Math.cos(rad)), sin = Math.abs(Math.sin(rad));
  const nw = Math.round(width * cos + height * sin), nh = Math.round(width * sin + height * cos);
  const src = createCanvas(width, height); getCtx(src).putImageData(imageData, 0, 0);
  const ctx = getCtx(createCanvas(nw, nh));
  ctx.fillStyle = '#FFF'; ctx.fillRect(0, 0, nw, nh);
  ctx.translate(nw / 2, nh / 2); ctx.rotate(rad); ctx.drawImage(src, -width / 2, -height / 2);
  return ctx.getImageData(0, 0, nw, nh);
}

/** How much to scale: small text up (at most 3x), big pictures down, never past MAX_SIDE. */
function scaleFactor(width, height, minH = 800, maxH = 2500) {
  const want = height < minH ? Math.min(3, minH / height) : height > maxH ? maxH / height : 1;
  return Math.min(want, MAX_SIDE / Math.max(width, height));
}
function normalizeScale(imageData) {
  const { width, height } = imageData;
  const factor = scaleFactor(width, height);
  if (Math.abs(factor - 1) < 0.01) return { imageData, factor: 1 };
  const nw = Math.max(1, Math.round(width * factor)), nh = Math.max(1, Math.round(height * factor));
  const src = createCanvas(width, height); getCtx(src).putImageData(imageData, 0, 0);
  const ctx = getCtx(createCanvas(nw, nh));
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, nw, nh);
  return { imageData: ctx.getImageData(0, 0, nw, nh), factor };
}

/** Light text on a dark screen is turned into dark text on light: the models learned from paper. */
function invertIfDark(gray) {
  const d = gray.data; let sum = 0, n = 0;
  for (let i = 0; i < d.length; i += 64) { sum += d[i]; n++; }
  if (sum / n >= 110) return gray;
  const out = new Uint8ClampedArray(d.length);
  for (let i = 0; i < d.length; i += 4) { out[i] = out[i + 1] = out[i + 2] = 255 - d[i]; out[i + 3] = 255; }
  return new ImageData(out, gray.width, gray.height);
}

/**
 * Size, grey, dark screens turned round, contrast, level lines. There is no noise filter and no black-and-white step:
 * both made the models read worse on every test picture.
 */
function preprocess(imageData) {
  const { imageData: sized, factor } = normalizeScale(imageData);
  const img = clahe(invertIfDark(toGrayscale(sized)));
  const angle = estimateSkewAngle(img);
  return { imageData: angle ? turn(img, angle) : img, meta: { factor, skewAngle: angle } };
}

// ── Text detection and reading ──

/**
 * Text boxes from the detector's heat map. The detector marks a shrunken core of each line, so every box is grown by
 * the same distance on all sides (area x ratio / perimeter). Growing by a share of the width instead cuts off the tops
 * and bottoms of the letters.
 */
function extractBoxes(heatmap, w, h, origW, origH, { binThresh = 0.3, boxThresh = 0.6, unclipRatio = 1.6 } = {}) {
  const boxes = [], visited = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (visited[i] || heatmap[i] <= binThresh) continue;
    let minX = w, maxX = 0, minY = h, maxY = 0, sum = 0, cnt = 0;
    const q = [i]; visited[i] = 1;
    while (q.length) {
      const ci = q.pop(), cx = ci % w, cy = (ci / w) | 0;
      if (cx < minX) minX = cx; if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
      sum += heatmap[ci]; cnt++;
      for (const ni of [cx + 1 < w ? ci + 1 : -1, cx > 0 ? ci - 1 : -1, cy + 1 < h ? ci + w : -1, cy > 0 ? ci - w : -1]) {
        if (ni >= 0 && !visited[ni] && heatmap[ni] > binThresh) { visited[ni] = 1; q.push(ni); }
      }
    }
    if (cnt < 10 || sum / cnt < boxThresh) continue;
    const bw = maxX - minX + 1, bh = maxY - minY + 1;
    const pad = (bw * bh * unclipRatio) / (2 * (bw + bh));
    const sx = origW / w, sy = origH / h;
    const x0 = Math.max(0, Math.floor((minX - pad) * sx)), y0 = Math.max(0, Math.floor((minY - pad) * sy));
    const x1 = Math.min(origW, Math.ceil((maxX + 1 + pad) * sx)), y1 = Math.min(origH, Math.ceil((maxY + 1 + pad) * sy));
    if (x1 - x0 < 3 || y1 - y0 < 3) continue;
    boxes.push([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
  }
  return readingOrder(boxes);
}

/** Top to bottom; boxes whose middles sit on the same line go left to right. */
function readingOrder(boxes) {
  const mid = b => (b[0][1] + b[2][1]) / 2, high = b => b[2][1] - b[0][1];
  const rows = [];
  for (const b of boxes.slice().sort((p, q) => mid(p) - mid(q))) {
    const row = rows[rows.length - 1];
    if (row && Math.abs(mid(b) - mid(row[0])) < 0.5 * Math.min(high(b), high(row[0]))) row.push(b);
    else rows.push([b]);
  }
  return rows.flatMap(r => r.sort((p, q) => p[0][0] - q[0][0]));
}

function parseDictionary(text) { return text.split(/\r?\n/).filter(l => l !== ''); }

/** The models have one more class than the list has lines: the space between words, last. */
function alignDictionary(dictionary, classes) {
  if (dictionary.length + 1 === classes) return dictionary;
  if (dictionary.length + 2 === classes) return dictionary.concat(' ');
  throw new Error('The character list does not match the reading model.');
}

/** Class 0 is "nothing here"; class n is dictionary line n. The score is the model's own mean probability. */
function ctcDecode(output, seqLen, classes, dictionary) {
  let text = '', prev = 0, total = 0, count = 0;
  for (let t = 0; t < seqLen; t++) {
    let best = 0, bestV = -Infinity;
    for (let v = 0; v < classes; v++) { const x = output[t * classes + v]; if (x > bestV) { bestV = x; best = v; } }
    if (best !== 0 && best !== prev) { text += dictionary[best - 1]; total += bestV; count++; }
    prev = best;
  }
  return { text: text.trim(), score: count ? clamp(total / count, 0, 1) : 0 };
}

async function load(name, as) {
  let r;
  try { r = await fetch(BASE + FILES[name]); }
  catch { throw new Error('Could not load the reading engine. Check your connection and try again.'); }
  if (!r.ok) throw new Error('A part of the reading engine is missing (' + FILES[name] + ', ' + r.status + ').');
  return r[as]();
}

let runtime = null;
function loadRuntime() {
  if (global.ort) return Promise.resolve();
  if (!runtime) {
    runtime = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = BASE + FILES.runtime;
      s.onload = resolve;
      s.onerror = () => { runtime = null; s.remove(); reject(new Error('Could not load the reading engine. Check your connection and try again.')); };
      document.head.appendChild(s);
    });
  }
  return runtime;
}

class PaddleOCR {
  constructor() { this.det = null; this.rec = null; this.dictionary = []; this._ready = null; this._queue = Promise.resolve(); }

  /** Safe to call many times. A failed load can be tried again. */
  init(onProgress) {
    if (!this._ready) this._ready = this._init(onProgress).catch(e => { this._ready = null; throw e; });
    return this._ready;
  }

  async _init(onProgress = () => {}) {
    onProgress('Loading the reading engine', 0.05);
    await loadRuntime();
    const ort = global.ort;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = { mjs: BASE + FILES.loader, wasm: BASE + FILES.wasm };
    const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    onProgress('Loading the part that finds text', 0.35);
    this.det = await ort.InferenceSession.create(await load('det', 'arrayBuffer'), opts);
    onProgress('Loading the part that reads text', 0.6);
    this.rec = await ort.InferenceSession.create(await load('rec', 'arrayBuffer'), opts);
    this.dictionary = parseDictionary(await load('dict', 'text'));
    onProgress('Ready', 1);
  }

  /** One picture at a time: the runtime can't run two at once. */
  recognize(imageData) {
    const run = this._queue.then(() => this._recognize(imageData));
    this._queue = run.catch(() => {});
    return run;
  }

  async _recognize(imageData) {
    await this.init();
    const ort = global.ort;
    const { width, height } = imageData;
    const ratio = Math.min(1, 960 / Math.max(width, height));
    const rw = Math.max(32, Math.round(width * ratio / 32) * 32), rh = Math.max(32, Math.round(height * ratio / 32) * 32);
    const full = createCanvas(width, height); getCtx(full).putImageData(imageData, 0, 0);
    const small = getCtx(createCanvas(rw, rh));
    small.imageSmoothingQuality = 'high';
    small.drawImage(full, 0, 0, rw, rh);
    const detIn = toTensor(small.getImageData(0, 0, rw, rh), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    const detOut = await this.det.run({ [this.det.inputNames[0]]: new ort.Tensor('float32', detIn, [1, 3, rh, rw]) });
    const boxes = extractBoxes(detOut[this.det.outputNames[0]].data, rw, rh, width, height);

    const lines = [];
    for (const box of boxes) {
      const [x, y] = box[0], bw = box[2][0] - x, bh = box[2][1] - y;
      const cw = Math.max(8, Math.round(bw * 48 / bh));
      const ctx = getCtx(createCanvas(cw, 48));
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(full, x, y, bw, bh, 0, 0, cw, 48);
      const input = toTensor(ctx.getImageData(0, 0, cw, 48), [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
      const res = await this.rec.run({ [this.rec.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, 48, cw]) });
      const out = res[this.rec.outputNames[0]];
      const d = ctcDecode(out.data, out.dims[1], out.dims[2], alignDictionary(this.dictionary, out.dims[2]));
      if (d.text) lines.push({ text: d.text, score: d.score, box });
    }
    return { text: lines.map(l => l.text).join('\n'), lines };
  }

  destroy() { this.det?.release?.(); this.rec?.release?.(); this.det = this.rec = this._ready = null; }
}

function toTensor(img, mean, std) {
  const n = img.width * img.height, d = img.data, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = (d[i * 4 + c] / 255 - mean[c]) / std[c];
  return out;
}

// ── Layout ──
function analyzeLayout(lines, imgW, imgH) {
  const heights = lines.map(l => l.box[2][1] - l.box[0][1]).sort((a, b) => a - b);
  const medH = heights[heights.length >> 1] || 20;
  return lines.filter(l => l.score >= MIN_CONFIDENCE).map((l, i) => {
    const y = l.box[0][1], h = l.box[2][1] - y;
    let type = 'paragraph';
    if (h / medH > 1.6 && l.text.length < 100) type = 'heading';
    else if (h / medH < 0.7 && l.text.length < 80) type = 'caption';
    else if (y + h < imgH * 0.06) type = 'header';
    else if (y > imgH * 0.94) type = 'footer';
    return { text: l.text, confidence: l.score, box: l.box, type, order: i + 1 };
  });
}

const api = { PaddleOCR, FILES, BASE, MIN_CONFIDENCE, preprocess, imageDataFromSource, analyzeLayout, extractBoxes,
  readingOrder, invertIfDark, inkMask, skewOfInk, parseDictionary, alignDictionary, ctcDecode, scaleFactor, toGrayscale, clahe };
global.AltruOCR = api;
if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : self);
