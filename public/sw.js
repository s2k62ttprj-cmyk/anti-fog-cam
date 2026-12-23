// Offline cache. Also adds the isolation headers static hosts such as GitHub Pages cannot send;
// from the second launch they let the WebAssembly detector use several threads.
const CACHE = "clearvision-v1";
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => { for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k); await self.clients.claim(); })()));

// The first visit loads the page before this worker exists, so the page reports what it loaded and it is stored here.
self.addEventListener("message", (e) => e.waitUntil((async () => {
  const c = await caches.open(CACHE);
  for (const u of e.data?.keep ?? []) if (u.startsWith(location.origin) && !(await c.match(u, { ignoreVary: true }))) await c.add(u).catch(() => {});
})()));

const isolate = (r) => {
  if (!r || r.status === 0 || r.type === "opaque") return r;
  const h = new Headers(r.headers); h.set("Cross-Origin-Opener-Policy", "same-origin"); h.set("Cross-Origin-Embedder-Policy", "require-corp"); h.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
};
self.addEventListener("fetch", (e) => {
  const q = e.request, u = new URL(q.url);
  if (q.method !== "GET" || u.origin !== location.origin) return;
  // Built assets have content hashes and models change with CACHE, so both are safe to serve from cache first.
  const fixed = /\/(assets|models)\//.test(u.pathname);
  e.respondWith((async () => {
    const c = await caches.open(CACHE), hit = await c.match(q, { ignoreSearch: q.mode === "navigate", ignoreVary: true });
    if (fixed && hit) return isolate(hit);
    try {
      const r = await fetch(q);
      if (r.status === 200) e.waitUntil(c.put(q.mode === "navigate" ? u.origin + u.pathname : q, r.clone()).catch(() => {}));
      return isolate(r);
    } catch (x) { if (hit) return isolate(hit); throw x; }
  })());
});
