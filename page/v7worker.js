// v7worker.js — vertex 7 in the browser, in its own worker. It runs after the kernels it needs (V7_SOURCES: femto-cube's tokenizer and src/v7.mjs) in the same scope.
// It does nothing until the user asks for vertex 7. Then it downloads, from this site and only from this site, the int8 ONNX model (in parts: GitHub Pages serves
// files up to 100 MB), its tokenizer tables and onnxruntime-web, checks the model's SHA-256, keeps them in the browser's cache so the next visit works offline, and
// reads the user's notes on the user's own machine. The model's bytes get one field appended (V7.withOutput) so that the hidden state of one layer is an output;
// the weights are untouched. Everything it sends is a GET for a file of vertex 7. The user's text is never in an address or a body: it comes in by message and the
// vectors go back by message.
let session = null, tok = null, ort = null, busy = false;
const post = (m) => self.postMessage(m);
// every fetch this worker makes, with its method, kept so the page can show exactly what vertex 7 asked the network for (the worker's own resource timeline is kept beside it)
const NETLOG = [];
{ const raw = self.fetch.bind(self); self.fetch = (u, o) => { NETLOG.push({ url: String((u && u.url) || u), method: String((o && o.method) || (u && u.method) || 'GET').toUpperCase() }); return raw(u, o); }; }
const CACHE = 'the-weave-vertex7-r3';
async function get(base, path) {
  const url = base + path;
  try { const c = await caches.open(CACHE), hit = await c.match(url); if (hit) return hit; const r = await fetch(url); if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`); await c.put(url, r.clone()); return r; }
  catch (e) { if (String(e.message).includes('HTTP')) throw e; const r = await fetch(url); if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`); return r; }
}
const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
const handlers = {
  async net() { return { fetches: NETLOG.slice(), entries: performance.getEntriesByType('resource').map((e) => ({ url: e.name, type: e.initiatorType, bytes: e.transferSize })) }; },
  async load({ base }) {
    if (session) return { ready: true };
    const man = await (await get(base, 'manifest.json')).json();
    ort = await import(base + man.ort);
    ort.env.wasm.wasmPaths = base + 'ort/'; ort.env.wasm.numThreads = Math.max(1, Math.min(4, (self.crossOriginIsolated && self.navigator.hardwareConcurrency) || 1));
    tok = FC_BPE.makeTokenizer(await (await get(base, man.vocab)).json(), await (await get(base, man.merges)).text());
    const t = V7.tail(V7.OUT), buf = new Uint8Array(man.bytes + t.length);
    let off = 0;
    for (const p of man.parts) {
      const reader = (await get(base, p)).body.getReader();
      for (;;) { const { done, value } = await reader.read(); if (done) break; buf.set(value, off); off += value.length; post({ progress: { kind: 'v7load', done: off / man.bytes } }); }
    }
    if (off !== man.bytes || hex(await crypto.subtle.digest('SHA-256', buf.subarray(0, man.bytes))) !== man.sha256) throw new Error('vertex 7 did not arrive whole (size or SHA-256 differs): reload to fetch it again');
    buf.set(t, man.bytes);
    session = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    return { ready: true, bytes: man.bytes, threads: ort.env.wasm.numThreads };
  },
  // embed({ texts }) → [{ s, T, q }]: the mean state of the layer over each text's tokens, int8 and a scale (one text at a time: int8 scales each run's activations)
  async embed({ texts }) {
    if (!session) throw new Error('vertex 7 is not loaded');
    if (busy) throw new Error('vertex 7 is reading');
    busy = true;
    try {
      const out = [], t = (a) => new ort.Tensor('int64', BigInt64Array.from(a, (v) => BigInt(v)), [1, a.length]);
      for (const [i, text] of texts.entries()) {
        const ids = tok.encode(String(text), V7.MAXLEN), r = await session.run({ input_ids: t(ids), attention_mask: t(ids.map(() => 1)) }, [V7.OUT]);
        const o = r[V7.OUT] || Object.values(r)[0], v = V7.quant(V7.pool(o.data, ids.length, V7.DIM));
        out.push({ s: v.s, T: ids.length, q: v.q });
        if (texts.length > 1) post({ progress: { kind: 'v7embed', done: i + 1, of: texts.length } });
      }
      return out;
    } finally { busy = false; }
  },
};
self.onmessage = async (e) => {
  const { id, cmd, args } = e.data;
  try { post({ id, ok: true, result: await handlers[cmd](args || {}) }); } catch (err) { post({ id, ok: false, error: String(err && err.message || err) }); }
};
