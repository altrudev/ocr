/* Keeps ALTRU OCR working without a connection. Raise ENGINE_CACHE (here and in app.js) when a file in vendor/ changes. */
const SHELL_CACHE = 'altru-ocr-shell-v2';
const ENGINE_CACHE = 'altru-ocr-engine-v1';
const SHELL = ['./', 'index.html', 'engine.js', 'app.js', 'app.css', 'manifest.json', 'favicon.ico', 'icon-192.png', 'icon-512.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(SHELL_CACHE).then(c => c.addAll(SHELL.map(u => new Request(u, { cache: 'reload' })))).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    // Only this app's old caches: other apps can share the same address.
    for (const k of await caches.keys()) if (k.startsWith('altru-ocr-') && k !== SHELL_CACHE && k !== ENGINE_CACHE) await caches.delete(k);
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin) return;
  if (url.pathname.includes('/vendor/')) {
    e.respondWith((async () => {
      const cache = await caches.open(ENGINE_CACHE), hit = await cache.match(e.request);
      if (hit) return hit;
      const r = await fetch(e.request);
      if (r.ok) e.waitUntil(cache.put(e.request, r.clone()).catch(() => {}));
      return r;
    })());
    return;
  }
  // The page itself: newest first, the stored copy when there is no connection.
  e.respondWith((async () => {
    const cache = await caches.open(SHELL_CACHE);
    try {
      const r = await fetch(e.request);
      if (r.ok) e.waitUntil(cache.put(e.request, r.clone()).catch(() => {}));
      return r;
    } catch (err) {
      const hit = await cache.match(e.request, { ignoreSearch: true });
      if (hit) return hit;
      throw err;
    }
  })());
});
