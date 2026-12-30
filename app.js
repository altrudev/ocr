/** ALTRU OCR: the page. The reading itself is in engine.js. MIT licence, ALTRU.dev. */
'use strict';

const $ = id => document.getElementById(id);
const engine = new AltruOCR.PaddleOCR();
const ENGINE_CACHE = 'altru-ocr-engine-v1'; // the same name as in sw.js
let stream = null, job = 0, previewUrl = null;

// Text from a picture is only ever put on the page as text, never as HTML.
function say(message, kind = '') { $('status').textContent = message; $('status').className = kind; }
function progress(v) { $('progress').hidden = v === null; if (v !== null) $('progress').value = v; }
const paint = () => new Promise(r => setTimeout(r, 30));

function showPreview(blob) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(blob);
  $('preview').src = previewUrl; $('preview').hidden = false; $('hint').hidden = true;
}

async function readFile(file) {
  if (!file) return;
  closeCamera();
  const mine = ++job;
  $('output').hidden = true;
  let bitmap;
  try { bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch { progress(null); say('This file could not be opened as a picture. Try a JPG, PNG or WebP.', 'bad'); return; }
  if (mine !== job) return;
  showPreview(file);
  const pixels = AltruOCR.imageDataFromSource(bitmap);
  bitmap.close();
  await readPixels(pixels, mine);
}

async function readPixels(pixels, mine) {
  const start = performance.now();
  $('output').hidden = true;
  try {
    progress(0.02);
    say('Loading the reading engine');
    await engine.init((m, v) => { if (mine === job) { say(m); progress(v * 0.6); } });
    keepOffline();
    if (mine !== job) return;
    say('Cleaning up the picture'); progress(0.65); await paint();
    const { imageData, meta } = AltruOCR.preprocess(pixels);
    if (mine !== job) return;
    say('Reading'); progress(0.75); await paint();
    const found = await engine.recognize(imageData);
    if (mine !== job) return;
    show(AltruOCR.analyzeLayout(found.lines, imageData.width, imageData.height), found.lines.length, meta, performance.now() - start);
  } catch (e) {
    if (mine === job) say(e && e.message ? e.message : 'Something went wrong while reading this picture.', 'bad');
  } finally { if (mine === job) progress(null); }
}

function show(lines, all, meta, ms) {
  if (!lines.length) {
    say(all ? 'There may be text here, but it was too unclear to read. Try a sharper picture.'
            : 'No text found in this picture.', 'bad');
    return;
  }
  const unsure = lines.filter(l => l.confidence < 0.8).length, left = all - lines.length;
  say(`Read ${lines.length} ${lines.length === 1 ? 'line' : 'lines'}.` +
    (unsure ? ` Check ${unsure} of them: the reading is unsure.` : '') +
    (left ? ` ${left} unclear ${left === 1 ? 'line was' : 'lines were'} left out.` : ''));
  $('text').value = lines.map(l => l.text).join('\n');
  $('lines').replaceChildren(...lines.map(l => {
    const li = document.createElement('li'), t = document.createElement('span'), c = document.createElement('span');
    t.textContent = l.text; c.textContent = `${Math.round(l.confidence * 100)}% sure`; c.className = 'sure';
    if (l.confidence < 0.8) li.className = 'unsure';
    li.append(t, c); return li;
  }));
  $('facts').textContent = `Took ${(ms / 1000).toFixed(1)} seconds.` +
    (meta.skewAngle ? ` Straightened by ${Math.abs(meta.skewAngle).toFixed(1)} degrees.` : '');
  $('output').hidden = false;
  if ($('status').getBoundingClientRect().top > innerHeight * 0.7) $('status').scrollIntoView({ block: 'start' });
}

// ── Offline: only claimed once every file is really stored ──
async function keepOffline() {
  if (!('caches' in window) || !navigator.serviceWorker?.controller) return checkOffline();
  try {
    const cache = await caches.open(ENGINE_CACHE);
    for (const f of Object.values(AltruOCR.FILES)) if (!await cache.match(f)) await cache.add(f);
  } catch { /* no room or no connection: the page still works online */ }
  return checkOffline();
}
async function checkOffline() {
  let ready = false;
  try {
    if (navigator.serviceWorker?.controller && await caches.has(ENGINE_CACHE)) {
      const cache = await caches.open(ENGINE_CACHE);
      ready = (await Promise.all(Object.values(AltruOCR.FILES).map(f => cache.match(f)))).every(Boolean);
    }
  } catch { /* private window */ }
  $('offline').textContent = ready ? 'Works offline on this device' : 'The first picture downloads about 24 MB';
}

// ── Camera ──
async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia) return say('This browser has no camera access here. Choose a picture instead.', 'bad');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
  } catch (e) {
    return say(e.name === 'NotAllowedError' ? 'The camera is blocked for this page. Allow it in the browser, or choose a picture.'
      : 'No camera could be opened. Choose a picture instead.', 'bad');
  }
  $('video').srcObject = stream;
  cameraMode(true); $('shoot').focus();
}
function closeCamera() {
  if (!stream) return;
  stream.getTracks().forEach(t => t.stop()); stream = null;
  $('video').srcObject = null; cameraMode(false);
}
function cameraMode(on) {
  for (const id of ['video', 'shoot', 'cancel']) $(id).hidden = !on;
  for (const id of ['pick', 'camera']) $(id).hidden = on;
  $('preview').hidden = on || !previewUrl; $('hint').hidden = on || !!previewUrl;
}
async function shoot() {
  const v = $('video');
  if (!v.videoWidth) return say('The camera is still starting. Try again in a moment.');
  const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  closeCamera();
  const blob = await new Promise(r => c.toBlob(r, 'image/png'));
  readFile(blob);
}

// ── Wiring ──
$('file').addEventListener('change', e => { readFile(e.target.files[0]); e.target.value = ''; });
$('camera').addEventListener('click', openCamera);
$('cancel').addEventListener('click', () => { closeCamera(); $('camera').focus(); });
$('shoot').addEventListener('click', shoot);
$('copy').addEventListener('click', async () => {
  let ok = true;
  try { await navigator.clipboard.writeText($('text').value); }
  catch { $('text').select(); ok = document.execCommand('copy'); }
  $('copy').textContent = ok ? 'Copied' : 'Could not copy. Select the text instead.';
  setTimeout(() => { $('copy').textContent = 'Copy the text'; }, 2000);
});
const frame = $('frame');
for (const t of ['dragover', 'drop', 'dragleave']) document.addEventListener(t, e => {
  if (t !== 'dragleave') e.preventDefault();
  frame.classList.toggle('over', t === 'dragover');
  if (t === 'drop' && e.dataTransfer.files[0]) readFile(e.dataTransfer.files[0]);
});
document.addEventListener('paste', e => {
  const f = [...(e.clipboardData?.files || [])].find(x => x.type.startsWith('image/'));
  if (f) { e.preventDefault(); readFile(f); }
});
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.addEventListener('controllerchange', checkOffline);
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
checkOffline();
