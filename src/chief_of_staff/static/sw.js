const CACHE_NAME = 'cos-v4';
const ASSETS = ['/', '/manifest.json', '/icon-192.svg', '/icon-512.svg', '/marathon-tokens.css', '/marathon-components.css', '/marathon-widgets.css', '/safe-dom.js'];

self.addEventListener('install', (e) => {
    e.waitUntil(caches.open(CACHE_NAME).then(c => c.addAll(ASSETS)));
    self.skipWaiting();
});

self.addEventListener('activate', (e) => {
    e.waitUntil(
        caches.keys().then(keys =>
            Promise.all(keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k)))
        )
    );
    self.clients.claim();
});

self.addEventListener('fetch', (e) => {
    // Network-first for API/WebSocket, cache-first for static assets
    if (e.request.url.includes('/ws/') || e.request.url.includes('/health')) {
        return;
    }
    // Cross-origin (Google Fonts) goes straight to the browser: the page CSP governs it.
    if (new URL(e.request.url).origin !== self.location.origin) {
        return;
    }
    e.respondWith(
        fetch(e.request).catch(() => caches.match(e.request))
    );
});
