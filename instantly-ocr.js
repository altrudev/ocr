/**
 * ═══════════════════════════════════════════════════════════════
 * !nstantly✓ OCR Module — powered by ALTRU.dev OCR Engine
 * ═══════════════════════════════════════════════════════════════
 *
 * Barcode scanning + text reading for !nstantly✓. Load engine.js first.
 *
 * BARCODE SCANNING (2 ways):
 *   Tier 1: Native BarcodeDetector API (Chrome/Edge/Android — 0KB)
 *   Tier 2: OCR of the printed digits. EAN/UPC numbers are only accepted when their check digit is right;
 *           other numbers come back with verified: false, so ask the person to confirm them.
 *
 * TEXT OCR (PaddleOCR via ONNX Runtime Web):
 *   - Merchant/store name extraction
 *   - Expiry date detection
 *   - Promo/coupon detail extraction
 *   - Smart auto-categorization
 *
 * USAGE:
 *   const ocr = new InstantlyOCR();
 *   await ocr.init(msg => statusEl.textContent = msg);
 *
 *   // Full analysis (barcode + text + category)
 *   const result = await ocr.analyze(canvasOrImage);
 *   // result.barcode → { format, rawValue, tier }
 *   // result.merchantName → "Costco"
 *   // result.expiryDate → "12/25/2026"
 *   // result.category → "coupon"
 *   // result.suggestedCard → { name, barcodeData, barcodeType, ... }
 *
 *   // Just barcode
 *   const codes = await ocr.scanBarcode(source);
 *
 *   // Just text
 *   const text = await ocr.extractText(source);
 *
 *   // Live camera scanning
 *   ocr.startCameraScan(videoEl, result => { ... });
 *   ocr.stopCameraScan();
 *
 * PLATFORMS: Browser PWA, Android (Capacitor), iOS (Capacitor)
 * DEPENDENCIES: engine.js and the vendor/ folder next to it. Nothing is loaded from another server.
 * LICENSE: MIT — ALTRU.dev, Code for Humanity
 * ═══════════════════════════════════════════════════════════════
 */

(function(global) {
'use strict';

// engine.js has to be on the page first: <script src="engine.js"></script> <script src="instantly-ocr.js"></script>
var E = global.AltruOCR;
if (!E) throw new Error('Load engine.js before instantly-ocr.js.');
var preprocess = E.preprocess, PaddleOCR = E.PaddleOCR, toPixels = E.imageDataFromSource;


/* ═══════════════════════════════════════════════════════════════
   BARCODE SCANNING — TIER 1: Native BarcodeDetector API
   ═══════════════════════════════════════════════════════════════ */

var NativeBarcodeScanner = {
  available: false,
  detector: null,

  init: async function() {
    if (typeof BarcodeDetector === 'undefined') { this.available = false; return; }
    try {
      var formats = await BarcodeDetector.getSupportedFormats();
      if (formats.length > 0) {
        this.detector = new BarcodeDetector({ formats: formats });
        this.available = true;
      }
    } catch(e) { this.available = false; }
  },

  detect: async function(source) {
    if (!this.detector) return [];
    try {
      var results = await this.detector.detect(source);
      return results.map(function(r) {
        return { format: r.format, rawValue: r.rawValue, tier: 1,
                 boundingBox: r.boundingBox, cornerPoints: r.cornerPoints };
      });
    } catch(e) { return []; }
  }
};


/* ═══════════════════════════════════════════════════════════════
   SMART TEXT EXTRACTION — Merchant, Dates, Promos
   ═══════════════════════════════════════════════════════════════ */

var DATE_PATTERNS = [
  /(?:exp(?:ir[ey]s?)?|valid\s*(?:thru|until|to)|best\s*before|use\s*by|good\s*thru)[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})/i,
  /(?:exp(?:ir[ey]s?)?|valid\s*(?:thru|until|to))[:\s]*(\d{1,2}[\/\-\.]\d{2,4})/i,
  /(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})/
];

var PROMO_PATTERNS = [
  /(\d+%\s*off)/i, /(buy\s+\d+\s+get\s+\d+)/i, /(save\s+\$?\d+)/i,
  /(free\s+\w+)/i, /(\$\d+(?:\.\d{2})?\s*off)/i, /(bogo|b[12]g[12])/i,
  /(extra\s+\d+%)/i
];

function extractMerchantName(ocrLines) {
  if (!ocrLines || ocrLines.length === 0) return null;
  // Topmost, longest, non-numeric text = likely merchant
  var sorted = ocrLines.slice().sort(function(a, b) {
    var ay = Math.min(a.box[0][1], a.box[1][1]);
    var by = Math.min(b.box[0][1], b.box[1][1]);
    if (Math.abs(ay - by) > 30) return ay - by;
    return b.text.length - a.text.length;
  });
  for (var i = 0; i < Math.min(sorted.length, 5); i++) {
    var t = sorted[i].text.trim();
    if (t.length < 2) continue;
    if (/^\d+$/.test(t)) continue;
    if (/^https?:\/\//i.test(t)) continue;
    if (/^[\d\s\-\.\/]+$/.test(t)) continue;
    if (t.length > 2 && sorted[i].score > 0.4) return t;
  }
  return ocrLines[0] ? ocrLines[0].text.trim() : null;
}

function extractExpiryDate(ocrLines) {
  var fullText = ocrLines.map(function(l){return l.text;}).join(' ');
  for (var i = 0; i < DATE_PATTERNS.length; i++) {
    var match = fullText.match(DATE_PATTERNS[i]);
    if (match) return match[1] || match[0];
  }
  return null;
}

function extractPromoDetails(ocrLines) {
  var promos = [];
  var fullText = ocrLines.map(function(l){return l.text;}).join(' ');
  for (var i = 0; i < PROMO_PATTERNS.length; i++) {
    var match = fullText.match(PROMO_PATTERNS[i]);
    if (match) promos.push(match[1] || match[0]);
  }
  return promos.length > 0 ? promos : null;
}

/** The last digit of an EAN-8, UPC-A or EAN-13 number is worked out from the others. */
function checkDigitOk(digits) {
  var sum = 0;
  for (var i = digits.length - 2, w = 3; i >= 0; i--, w = 4 - w) sum += w * +digits[i];
  return (10 - sum % 10) % 10 === +digits[digits.length - 1];
}

function extractBarcodeDigits(ocrLines) {
  var candidates = [];
  for (var i = 0; i < ocrLines.length; i++) {
    var text = ocrLines[i].text.replace(/\s/g, '');
    if (!/^\d{8,20}$/.test(text)) continue;
    var retail = { 8: 'ean_8', 12: 'upc_a', 13: 'ean_13' }[text.length];
    var ok = !!retail && checkDigitOk(text);
    candidates.push({ value: text, format: ok ? retail : 'code_128', verified: ok, score: ocrLines[i].score });
  }
  candidates.sort(function(a,b){ return (b.verified - a.verified) || (b.score - a.score); });
  return candidates[0] || null;
}


/* ═══════════════════════════════════════════════════════════════
   AUTO-CATEGORIZATION
   ═══════════════════════════════════════════════════════════════ */

var CATEGORY_ICONS = {
  membership:'🪪', loyalty:'⭐', coupon:'🏷️', boarding_pass:'✈️',
  ticket:'🎫', gift_card:'🎁', payment:'💳', id:'🆔', other:'📋'
};
var CATEGORY_LABELS = {
  membership:'Membership', loyalty:'Loyalty', coupon:'Coupon',
  boarding_pass:'Boarding Pass', ticket:'Ticket', gift_card:'Gift Card',
  payment:'Payment', id:'ID', other:'Other'
};

function autoCategorizeCombined(barcodeResult, ocrLines) {
  var fullText = (ocrLines||[]).map(function(l){return l.text;}).join(' ').toLowerCase();
  var barcodeData = (barcodeResult && barcodeResult.rawValue) ? barcodeResult.rawValue.toLowerCase() : '';
  var barcodeFormat = (barcodeResult && barcodeResult.format) ? barcodeResult.format : '';
  var combined = fullText + ' ' + barcodeData;

  if (/boarding|flight|gate|seat|airline|iata/i.test(combined)) return 'boarding_pass';
  if (/ticket|event|admit|concert|show|venue|stadium/i.test(combined)) return 'ticket';
  if (/coupon|promo|discount|%\s*off|save\s*\$|bogo|deal|offer/i.test(combined)) return 'coupon';
  if (/gift\s*card|gift\s*certificate|balance/i.test(combined)) return 'gift_card';
  if (/member|loyalty|reward|points|club|vip/i.test(combined)) return 'membership';
  if (/exp(?:ir|iry)|valid|good\s*thru|use\s*by/i.test(combined)) return 'coupon';
  if (barcodeFormat === 'pdf417' || barcodeFormat === 'aztec') return 'boarding_pass';
  if (barcodeFormat === 'ean_13' || barcodeFormat === 'upc_a') return 'loyalty';
  return 'other';
}


/* ═══════════════════════════════════════════════════════════════
   MAIN CLASS: InstantlyOCR
   ═══════════════════════════════════════════════════════════════ */

function InstantlyOCR(options) {
  this.options = options || {};
  this.ocrEngine = new PaddleOCR();
  this.ocrReady = false;
  this._cameraLoop = null;
  this._cameraToken = null;
  this.barcodeTier = 0;
}

/** Initialize. Call once before any scan/extract. */
InstantlyOCR.prototype.init = async function(onProgress) {
  // Init native barcode scanner (instant, no downloads)
  await NativeBarcodeScanner.init();
  this.barcodeTier = NativeBarcodeScanner.available ? 1 : 2;
  if (onProgress) onProgress('Barcode: Tier ' + this.barcodeTier +
    (this.barcodeTier === 1 ? ' (native)' : ' (printed digits)'));

  // OCR is lazy-loaded on first use (downloads ~10MB models)
  if (this.options.eagerLoadOCR) {
    await this._initOCR(onProgress);
  }
  if (onProgress) onProgress('Ready.');
};

/** Internal: load the reading engine on first use. A failed load can be tried again. */
InstantlyOCR.prototype._initOCR = async function(onProgress) {
  await this.ocrEngine.init(onProgress);
  this.ocrReady = true;
};

/** Internal: the lines of text in a picture. */
InstantlyOCR.prototype._readLines = async function(source) {
  var pixels = toPixels(source);
  await this._initOCR(this.options.onProgress);
  return (await this.ocrEngine.recognize(preprocess(pixels).imageData)).lines;
};

/**
 * Scan barcodes from an image source. Uses best available tier.
 * @param {HTMLImageElement|HTMLCanvasElement|HTMLVideoElement|ImageBitmap} source
 * @returns {Promise<Array<{format, rawValue, tier}>>}
 */
InstantlyOCR.prototype.scanBarcode = async function(source, ocrLines) {
  if (NativeBarcodeScanner.available) {
    var native = await NativeBarcodeScanner.detect(source);
    if (native.length > 0) return native;
  }
  var digits = extractBarcodeDigits(ocrLines || await this._readLines(source));
  return digits ? [{ format: digits.format, rawValue: digits.value, verified: digits.verified, tier: 2, _ocrScore: digits.score }] : [];
};

/**
 * Extract text from an image. Initializes OCR on first call.
 * @returns {Promise<{lines, fullText, merchantName, expiryDate, promoDetails}>}
 */
InstantlyOCR.prototype.extractText = async function(source) {
  var lines = await this._readLines(source);
  return {
    lines: lines,
    fullText: lines.map(function(l){return l.text;}).join('\n'),
    merchantName: extractMerchantName(lines),
    expiryDate: extractExpiryDate(lines),
    promoDetails: extractPromoDetails(lines)
  };
};

/**
 * Full analysis: barcode + text + auto-categorize.
 * Main method for !nstantly✓ PRO "smart import".
 * @returns {Promise<InstantlyAnalysisResult>}
 */
InstantlyOCR.prototype.analyze = async function(source) {
  // The picture is read once, and the barcode search uses the same lines.
  var textData = await this.extractText(source);
  var barcodes = await this.scanBarcode(source, textData.lines);

  var bestBarcode = barcodes[0] || null;
  var category = autoCategorizeCombined(bestBarcode, textData.lines);

  return {
    barcode: bestBarcode ? {
      format: bestBarcode.format,
      rawValue: bestBarcode.rawValue,
      verified: bestBarcode.tier === 1 || !!bestBarcode.verified,
      tier: bestBarcode.tier
    } : null,
    allBarcodes: barcodes,

    merchantName: textData.merchantName,
    expiryDate: textData.expiryDate,
    promoDetails: textData.promoDetails,
    fullText: textData.fullText,
    ocrLines: textData.lines,

    category: category,
    categoryIcon: CATEGORY_ICONS[category] || '📋',
    categoryLabel: CATEGORY_LABELS[category] || 'Other',

    suggestedCard: {
      name: textData.merchantName || 'Unknown Card',
      barcodeData: bestBarcode ? bestBarcode.rawValue : null,
      barcodeType: bestBarcode ? bestBarcode.format : null,
      category: category,
      expiryDate: textData.expiryDate || null,
      notes: textData.promoDetails ? textData.promoDetails.join(', ') : null
    }
  };
};

/**
 * Start continuous camera barcode scanning.
 * @param {HTMLVideoElement} videoElement — must have active stream
 * @param {function} onResult — callback(result)
 * @param {object} opts — { intervalMs: 200, autoStop: true }
 */
InstantlyOCR.prototype.startCameraScan = function(videoElement, onResult, opts) {
  opts = opts || {};
  var intervalMs = opts.intervalMs || 200;
  var autoStop = opts.autoStop !== false;
  var self = this;
  this.stopCameraScan();
  var token = this._cameraToken = {};
  function on() { return self._cameraToken === token; }

  function scan() {
    if (!on() || videoElement.paused || videoElement.ended) return;
    self.scanBarcode(videoElement).then(function(barcodes) {
      if (!on()) return;
      if (barcodes.length > 0 && barcodes[0].rawValue) {
        onResult({ barcode: barcodes[0], allBarcodes: barcodes });
        if (autoStop) { self._cameraToken = null; return; }
      }
      if (on()) self._cameraLoop = setTimeout(scan, intervalMs);
    }).catch(function() {
      if (on()) self._cameraLoop = setTimeout(scan, intervalMs);
    });
  }
  scan();
};

/** Stop continuous camera scanning. */
InstantlyOCR.prototype.stopCameraScan = function() {
  this._cameraToken = null;
  if (this._cameraLoop) { clearTimeout(this._cameraLoop); this._cameraLoop = null; }
};

/** Platform capabilities report. */
InstantlyOCR.prototype.getCapabilities = function() {
  return {
    nativeBarcodeDetector: NativeBarcodeScanner.available,
    barcodeTier: this.barcodeTier,
    ocrLoaded: this.ocrReady,
    camera: !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
    platform: /iPhone|iPad|iPod/.test(navigator.userAgent) ? 'ios' :
              /Android/.test(navigator.userAgent) ? 'android' : 'desktop'
  };
};

/** Release resources. */
InstantlyOCR.prototype.destroy = function() {
  this.stopCameraScan();
  this.ocrEngine.destroy();
  this.ocrReady = false;
};

/* ═══════════════════════════════════════════════════════════════
   EXPORTS
   ═══════════════════════════════════════════════════════════════ */

global.InstantlyOCR = InstantlyOCR;
global.InstantlyOCR.CATEGORY_ICONS = CATEGORY_ICONS;
global.InstantlyOCR.CATEGORY_LABELS = CATEGORY_LABELS;
global.InstantlyOCR.parts = { checkDigitOk: checkDigitOk, extractBarcodeDigits: extractBarcodeDigits, extractExpiryDate: extractExpiryDate, extractPromoDetails: extractPromoDetails };

})(typeof globalThis !== 'undefined' ? globalThis : typeof window !== 'undefined' ? window : self);
