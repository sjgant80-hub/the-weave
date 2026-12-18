// worker.js — the mind's runtime inside the page. It runs after the kernels (SOURCES) in the same scope, so the code that answers here is the
// gated code. The page talks to it by messages; nothing in here can reach the network (those doors are shut and counted).
let mind = null, peer = null, traffic = [], engineInfo = null, gpu = null;
const post = (m) => self.postMessage(m);
const net = { calls: 0 };
for (const k of ['fetch', 'XMLHttpRequest', 'WebSocket', 'EventSource', 'importScripts']) {
  if (self[k]) self[k] = function () { net.calls++; post({ net: net.calls }); throw new Error('the mind makes no network calls'); };
}
const name = (t) => mind.topics[t];
const snip = (id) => { const it = mind.items[id]; return { topic: name(it.topic), text: it.text.slice(0, 170) }; };
const tick = () => new Promise((r) => setTimeout(r, 0));
const summary = () => ({ v7: mind.v7 ? { have: mind.v7.vecs.size, ready: MIND.v7Ready(mind) } : null, engine: engineInfo, topics: mind.topics.map((t, i) => ({ name: t, count: mind.items.filter((x) => x.topic === i).length })), items: mind.items.length, groups: mind.groupOf, nGroups: mind.nGroups, read: mind.readIds.length, spent: mind.spent, hasWorld: !!mind.world, chars: mind.mem.chars });
const shape = (o) => ({
  topic: name(o.topic), p: o.p, h: o.h, thr: o.thr, escalated: o.escalated, tiny: { topic: name(o.tiny.topic), p: o.tiny.p, h: o.tiny.h },
  big: o.big && { topic: name(o.big.topic), p: o.big.p, h: o.big.h }, ops: o.ops, notes: o.notes.map(snip), asked: mind.asked, escalatedCount: mind.escalated,
  coord: { mean: mind.coord.mean, sd: Math.sqrt(Math.max(0, mind.coord.v)) },
});

// ---- the memory's engine: the fast kernel held to the gated one, and WebGPU held to the CPU, both on every load ---------------------------------------------------
const SAMPLE_CHARS = 1800;
const lossOf = (lg, tg) => { let mx = -Infinity; for (const x of lg) if (x > mx) mx = x; let sm = 0; for (const x of lg) sm += Math.exp(x - mx); return Math.log(sm) + mx - lg[tg]; };
// checkText(m, g, ids, bump) → the same characters on the gated CPU kernel and on the GPU: every character's loss and the whole carried state compared, and the three timings.
// bump adds a number to every GPU loss (the test of the fallback: a GPU that disagrees must not be used).
async function checkText(m, g, ids, bump = 0) {
  const nexts = Array.from(ids, (x, i) => (i + 1 < ids.length ? ids[i + 1] : -1)), run = LW_FUSED.runner(m, { f32: true }), cpuLoss = new Float64Array(ids.length - 1);
  let t0 = performance.now();
  for (let t = 0; t < ids.length - 1; t++) cpuLoss[t] = lossOf(run.step(ids[t], true), ids[t + 1]);
  run.step(ids[ids.length - 1], false);
  const cpuState = run.snapshot(), gatedMs = performance.now() - t0, fast = FASTMEM.fastRunner(m, {});
  t0 = performance.now(); for (let t = 0; t < ids.length - 1; t++) fast.step(ids[t], true); const fastMs = performance.now() - t0;
  g.reset(); await g.run(ids, nexts);   // a first run compiles; the second is timed
  g.reset(); t0 = performance.now();
  const res = await g.run(ids, nexts), gpuState = await g.readState(), gpuMs = performance.now() - t0;
  const gpuLoss = new Float64Array(ids.length - 1); for (let t = 0; t < ids.length - 1; t++) gpuLoss[t] = res.out[6 * t] + bump;
  return { cmp: GPUCHECK.compare({ loss: cpuLoss, state: cpuState }, { loss: gpuLoss, state: gpuState }), gatedMs, fastMs, gpuMs, chars: ids.length };
}
async function setupEngines(m, text, bump = 0) {
  const ids = GPUCHECK.tokens(String(text).slice(0, SAMPLE_CHARS)), ag = FASTMEM.agree(m, ids), info = { engine: ag.ok ? 'fast' : 'gated', agree: { ok: ag.ok, logit: ag.logit, state: ag.state }, gpu: { on: false, why: 'not tried' } };
  gpu = null;
  try {
    const g = typeof makeGpuTTT === 'function' ? await makeGpuTTT(m, { shared: false }) : { ok: false, why: 'this browser has no WebGPU' };
    if (!g.ok) info.gpu = { on: false, why: g.why };
    else {
      const c = await checkText(m, g, ids, bump), cpuMs = info.engine === 'fast' ? c.fastMs : c.gatedMs, pick = GPUCHECK.choose(c.cmp, { cpu: cpuMs, gpu: c.gpuMs });
      info.gpu = { on: pick === 'gpu', agree: c.cmp.ok, loss: c.cmp.loss, state: c.cmp.state, cpuMs, gatedMs: c.gatedMs, fastMs: c.fastMs, gpuMs: c.gpuMs, chars: c.chars, why: c.cmp.ok ? (pick === 'gpu' ? 'agrees with the CPU kernel and is faster' : 'agrees with the CPU kernel but is not faster here, so the CPU reads') : 'does not agree with the CPU kernel, so the CPU reads', shared: g.shared };
      if (pick === 'gpu') gpu = g;
    }
  } catch (e) { info.gpu = { on: false, why: String(e && e.message || e) }; }
  engineInfo = info; return info;
}
// the memory read on the GPU: write the carried state in, run the note, read the state back. Same bookkeeping as memory.read.
async function gpuRead(mem, text) {
  const ids = GPUCHECK.tokens(text);
  if (!ids || ids.length < 2) return null;
  if (mem.snap) gpu.writeState(mem.snap); else gpu.reset();
  const n = ids.length - 1, res = await gpu.run(ids, Array.from(ids, (x, i) => (i < n ? ids[i + 1] : -1)));
  let nats = 0, right = 0; for (let t = 0; t < n; t++) { nats += res.out[6 * t]; right += res.out[6 * t + 1]; }
  mem.snap = await gpu.readState(); mem.chars += ids.length; mem.turns += 1;
  return { bits: nats / n / Math.LN2, n, right };
}
const answerNow = async (m) => ({ z0: MIND.stateOf(m), rel: new Float64Array(5), goal: null, seq: [5], cost: 0, action: 5 });

const handlers = {
  async init({ model, text }) {
    const parsed = TEXT.parseCorpus(text);
    if (parsed.topics.length < 2) return { error: 'Give it at least two topics: a heading line (### Name) before each group of notes.' };
    if (parsed.topics.length > PEER.MAX_TOPICS) return { error: `The tongue carries up to ${PEER.MAX_TOPICS} topics; this has ${parsed.topics.length}.` };
    const m = LW_TTT.fromJSON(model), eng = await setupEngines(m, text);
    mind = MIND.newMind({ model: m, topics: parsed.topics, items: parsed.items, seed: 3, engine: eng.engine });
    peer = null; traffic = [];
    if (!mind) return { error: 'Could not build a mind from that.' };
    return { ...summary(), skipped: parsed.skipped, engine: eng };
  },
  async read() {
    const todo = mind.items.filter((it) => !mind.readIds.includes(it.id)), turns = TEXT.chunks(todo, 2500);
    let done = 0;
    for (const turn of turns) {
      const text = turn.map((x) => x.text).join('\n'), frozen = MEMORY.probe(mind.mem, text, 'frozen');
      const r = gpu ? await MIND.readItemsWith(mind, turn, false, gpuRead) : MIND.readItems(mind, turn, false);
      done++;
      post({ progress: { kind: 'read', turn: done, of: turns.length, chars: mind.mem.chars, carried: r.bits, frozen: frozen ? frozen.bits : null } });
      await tick();
    }
    MIND.learn(mind);
    return summary();
  },
  async practise({ episodes }) {
    const r = await MIND.practise(mind, { episodes, steps: 500, seed: 5, progress: async (e, n) => { post({ progress: { kind: 'practise', episode: e, of: n } }); await tick(); } });
    return { ...summary(), logs: r.logs, loss: r.loss };
  },
  async ask({ text, force }) {
    const o = MIND.ask(mind, text, force ? { force } : {});
    if (!o) return { error: 'Read some notes first.' };
    traffic.push(PEER.msg('ask', o.topic, o.p, o.ops.tiny));
    return shape(o);
  },
  // the grounded turn: the planner (when it has practised) looks and reads, the question is filed, the notes are searched and the best one quoted, the memory writes it
  async turn({ text }) {
    const t0 = performance.now();
    const r = await MIND.turn(mind, text, { key: 7, decideFn: mind.world ? MIND.decide : answerNow, onStep: async (s) => { post({ progress: { kind: 'plan', step: s.action, z: s.z, plan: s.plan, rel: s.rel } }); await tick(); } });
    return { trace: r.trace, answer: r.answer && shape(r.answer), recall: r.recall, wrote: r.wrote, spent: mind.spent, read: mind.readIds.length, ms: performance.now() - t0, v7: !!(r.answer && r.answer.big && r.answer.big.v7) };
  },
  // vertex 7's readings: the read notes it has not read yet, and what it read
  async v7need() { const have = mind.v7 ? mind.v7.vecs : new Map(), done = new Set(mind.readIds); return mind.items.filter((it) => done.has(it.id) && !have.has(it.id)).map((it) => ({ id: it.id, text: it.text })); },
  // would the tiny node hand this question up? (the gate's decision without folding the question into its baseline: only then is vertex 7 asked to read it)
  async v7want({ text }) { const tm = TINY.tinyModel(mind.tiny); if (!tm || !mind.readIds.length) return { would: false }; const t = TINY.answer(tm.model, text); return { would: !(t.h <= FC_COORD.threshold(mind.coord, MIND.COORD.k)) }; },
  // the measurement behind claim U10: texts through the GPU and the gated CPU kernel, and the fallback when the GPU is made to disagree
  async gpuTest({ texts }) {
    const m = mind.mem.model, g = typeof makeGpuTTT === 'function' ? await makeGpuTTT(m, { shared: false }) : { ok: false, why: 'this browser has no WebGPU' };
    if (!g.ok) return { adapter: 0, why: g.why };
    const rows = [];
    for (const t of texts) { const c = await checkText(m, g, GPUCHECK.tokens(t)); rows.push({ chars: c.chars, loss: c.cmp.loss, state: c.cmp.state, ok: c.cmp.ok, gatedMs: c.gatedMs, fastMs: c.fastMs, gpuMs: c.gpuMs }); }
    const bad = await setupEngines(m, texts[0], 0.5), badOn = bad.gpu.on, cpuStill = !gpu;
    const before = mind.mem.chars, r = MEMORY.read(mind.mem, 'A note read after the fallback.');   // the CPU reads on
    await setupEngines(m, texts[0], 0);
    return { adapter: 1, texts: rows.length, rows, agree: rows.every((x) => x.ok) ? 1 : 0, maxLoss: Math.max(...rows.map((x) => x.loss)), maxState: Math.max(...rows.map((x) => x.state)), fallback: !badOn && cpuStill && !!r && mind.mem.chars > before ? 1 : 0, shared: g.shared };
  },
  async v7dump() { return mind.v7 ? [...mind.v7.vecs].map(([id, v]) => ({ id, s: v.s, text: mind.items.find((x) => x.id === id).text, topic: mind.items.find((x) => x.id === id).topic, q: Array.from(v.q) })) : []; },
  async v7notes({ vecs }) { MIND.attachV7(mind, new Map(vecs.map((v) => [v.id, { q: v.q, s: v.s }]))); return { have: mind.v7.vecs.size, ready: MIND.v7Ready(mind) }; },
  async v7q({ text, vec }) { MIND.setQuestionV7(mind, text, { q: vec.q, s: vec.s, T: vec.T }); return { ok: true }; },
  async respond({ text }) {
    const r = await MIND.respond(mind, text, { key: 7, onStep: async (s) => { post({ progress: { kind: 'plan', step: s.action, z: s.z, plan: s.plan, rel: s.rel } }); await tick(); } });
    return { trace: r.trace, answer: r.answer && shape(r.answer), spent: mind.spent, read: mind.readIds.length };
  },
  async cold() {
    const world = mind.world, shared = mind.shared;
    mind = MIND.cold(mind); mind.world = world; mind.shared = shared; peer = null; traffic = [];
    return summary();
  },
  async peer() {
    if (mind.readIds.length < mind.K * 4) return { error: 'Read your notes first.' };
    const items = mind.items.filter((it) => mind.readIds.includes(it.id)), K = mind.K;
    const anchors = items.filter((_, i) => i % 6 === 0).slice(0, 60), rest = items.filter((_, i) => i % 6 !== 0);
    const nodeA = PEER.makeNode([...anchors, ...rest.filter((_, i) => i % 2 === 0)], K, 21, TINY.feats);
    const nodeB = PEER.makeNode([...anchors, ...rest.filter((_, i) => i % 2 === 1)], K, 22, PEER.viewB);
    const st = PEER.stitch(anchors.map((x) => PEER.vec(nodeA, x.text)), anchors.map((x) => PEER.vec(nodeB, x.text)), 24);
    if (!st) return { error: 'Not enough notes to align two nodes.' };
    const bItems = [...anchors, ...rest.filter((_, i) => i % 2 === 1)];
    const cB = PEER.centroids(bItems.map((x) => PEER.inB(st, PEER.vec(nodeB, x.text))), bItems.map((x) => x.topic), K);
    const dims = PEER.vocab(K), boot = [];
    for (let t = 0; t < K; t++) boot.push(PEER.msg('ask', t, 0.7, 500), PEER.msg('answer', t, 0.9, 500));
    const table = PEER.grow(dims, [...traffic, ...boot]);
    peer = { nodeA, nodeB, st, cB, dims, table };
    return { k: st.k, anchors: anchors.length, nests: Object.keys(table.nests).length, cells: Object.keys(table.signs).reduce((a, d) => a + Object.keys(table.signs[d]).length, 0) };
  },
  async peerAsk({ text }) {
    if (!peer) return { error: 'Connect the second node first.' };
    const o = MIND.ask(mind, text, { force: 'tiny' }), vA = PEER.vec(peer.nodeA, text), toB = PEER.aToB(peer.st, vA), reply = PEER.classify(peer.cB, toB);
    const sent = PEER.msg('ask', o ? o.topic : 0, o ? o.p : 0.3, o ? o.ops.tiny : 500), up = PEER.send(peer.table, peer.dims, sent), seen = PEER.receive(peer.table, peer.dims, up);
    const back = PEER.msg('answer', reply.topic < 0 ? 0 : reply.topic, Math.max(0, Math.min(1, reply.sim)), 4000), down = PEER.send(peer.table, peer.dims, back), got = PEER.receive(peer.table, peer.dims, down);
    traffic.push(sent, back);
    const hex = (u) => Array.from(u, (b) => b.toString(16).padStart(2, '0')).join(' ');
    return { topic: name(reply.topic < 0 ? 0 : reply.topic), sim: reply.sim, mine: o && name(o.topic), up: { bytes: up.length, hex: hex(up), words: JSON.stringify(sent), read: JSON.stringify(seen) }, down: { bytes: down.length, hex: hex(down), words: JSON.stringify(back), read: JSON.stringify(got) },
      english: new TextEncoder().encode(dims(peer).map((d) => sent[d.name]).join(' ')).length };
  },
  async export() {
    const extras = { tongue: peer && { dims: peer.dims, table: peer.table }, peer: null };
    return JSON.stringify(BUNDLE.toBundle(mind, extras));
  },
  async load({ text }) {
    const r = BUNDLE.fromBundle(JSON.parse(text));
    if (!r) return { error: 'That file is not a whole weave mind: the wrong format, or a byte changed.' };
    mind = r.mind; peer = null; traffic = [];
    return { ...summary(), tongue: !!r.tongue };
  },
};
function dims(p) { return p.dims; }
self.onmessage = async (e) => {
  const { id, cmd, args } = e.data;
  try { post({ id, ok: true, result: await handlers[cmd](args || {}) }); } catch (err) { post({ id, ok: false, error: String(err && err.message || err) }); }
};
