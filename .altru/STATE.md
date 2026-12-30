# STATE - ocr
Updated: 2026-12-30, VPS

## Now
Merged to main on 2026-12-30. Published with GitHub Pages from main, root: https://altrudev.github.io/ocr/

## Last session
- The model repo the app downloaded from was gone: every visitor was stuck at "Downloading detection model".
- With working models it still read almost nothing. Fixed in engine.js: boxes cut letters, tilt was corrected the wrong way, spaces were dropped.
- Text from pictures went into the page as HTML. Fixed, and the browser now blocks other servers.

## Next
1. Watch that the live page updates after each push.
2. Try real photos on Val's phone.

## Gotchas
- vendor/ is 23 MB. Raise ENGINE_CACHE in sw.js and app.js together when it changes.
- No GitHub Actions here, on purpose (commit 15b35a9). Run the tests by hand. GitHub Pages only publishes without Actions because of .nojekyll: keep it.
