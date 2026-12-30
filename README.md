# ALTRU OCR

**Read the text in a photo or scan, on your own device. Your pictures are never uploaded.**

[**Open the app**](https://altrudev.github.io/ocr/)

## What it does

- Choose, drop or paste a picture, or take one with the camera. The text appears in a box you can edit and copy.
- Straightens tilted pages (up to about 10 degrees), evens out shadows, and handles light text on a dark screen.
- Says which lines it is unsure of, and how many unclear lines it left out.
- Works without a connection once the first picture has been read. The page says so when everything is really stored.
- Can be installed on a phone or computer from the browser menu.

## What it doesn't do

- It reads **printed English** (letters, digits and common signs, no accents). Other languages come out wrong.
- Handwriting, and pages turned sideways or upside down, are not supported.
- It can misread. Check numbers, dates and amounts against the picture.
- The first picture downloads about 24 MB from the site the app is on.

## Privacy

The page carries a rule (Content Security Policy) that makes the browser refuse every connection except to the site the
app itself came from. The app only fetches its own files from there. There are no accounts, cookies or statistics. The
site that hosts the app can still see that you visited, as with any website.

## Host it yourself

Copy this folder to any web server with HTTPS. There is nothing to build. To try it on your own computer:

    python3 -m http.server 8000

then open `http://localhost:8000`. Opening `index.html` straight from the disk doesn't work, because browsers block the
engine there.

## Files

| File | What it is |
|---|---|
| `index.html`, `app.css`, `app.js` | The page |
| `engine.js` | Cleans up the picture, finds the lines, reads them |
| `instantly-ocr.js` | Extra for card and coupon apps: name, expiry date, offer and barcode number. Load `engine.js` first |
| `sw.js` | Keeps the app working offline |
| `vendor/` | The models and the runtime, with their licences and checksums. See `vendor/README.md` |

## Tests

    node --test                                   # the logic, nothing to install
    PLAYWRIGHT=/folder node tests/browser.mjs     # the whole app in a real browser (needs Playwright)

The browser test draws its own pictures, and checks the text it gets back against what it drew. On 30 December 2026:
plain, tilted (4 and -6 degrees), dark-screen, 12-megapixel shaded, and receipt pictures were read without a mistake, and
a grainy yellowed page at 99.2%. These are drawn pictures. Real photos are harder.

## Credits

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) by Baidu: the models (Apache 2.0)
- [ppu-paddle-ocr](https://github.com/PT-Perkasa-Pilar-Utama/ppu-paddle-ocr): the models in ONNX form
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) by Microsoft (MIT)

## License

MIT, except `vendor/`, which keeps its own licences. By [ALTRU.dev](https://altru.dev).
