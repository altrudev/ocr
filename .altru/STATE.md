# STATE - ocr
Updated: 2026-12-30, VPS

## Now
Works, on branch altru/finish. Not published: GitHub Pages is off, so the README link doesn't open yet.

## Last session
- The model repo the app downloaded from was gone: every visitor was stuck at "Downloading detection model".
- With working models it still read almost nothing. Fixed in engine.js: boxes cut letters, tilt was corrected the wrong way, spaces were dropped.
- Text from pictures went into the page as HTML. Fixed, and the browser now blocks other servers.

## Next
1. Val: merge, then turn on GitHub Pages (Settings, Pages, main, root).
2. Try real photos on Val's phone.

## Gotchas
- vendor/ is 23 MB. Raise ENGINE_CACHE in sw.js and app.js together when it changes.
- No GitHub Actions here, on purpose (commit 15b35a9). Run the tests by hand.
