# Files from other projects

Kept here so the app never depends on someone else's server. The model repository the app used before was taken down.

| Files | From | Licence |
|---|---|---|
| `ort/` | npm `onnxruntime-web` 1.20.1, `dist/` | MIT, `ort/LICENSE` |
| `models/` | github.com/PT-Perkasa-Pilar-Utama/ppu-paddle-ocr at `d0525570a5c83c2e65d897bdb6906fb463fe0aa6`, `models/`. The two `.onnx` files match the checksums that project's own model repository records | Apache 2.0, `models/LICENSE` |

`SHA256SUMS` lists every file; the tests check them. When a file changes, raise `ENGINE_CACHE` in `sw.js` and `app.js`.
