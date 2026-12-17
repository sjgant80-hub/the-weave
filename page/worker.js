// worker.js — the mind's runtime inside the page. It runs after the kernels (SOURCES) in the same scope, so the code that answers here is the
// gated code. The page talks to it by messages; nothing in here can reach the network (those doors are shut and counted).
let mind = null, peer = null, traffic = [];
const post = (m) => self.postMessage(m);
const net = { calls: 0 };
for (const k of ['fetch', 'XMLHttpRequest', 'WebSocket', 'EventSource', 'importScripts']) {
  if (self[k]) self[k] = function () { net.calls++; post({ net: net.calls }); throw new Error('the mind makes no network calls'); };
}
const name = (t) => mind.topics[t];
const snip = (id) => { const it = mind.items[id]; return { topic: name(it.topic), text: it.text.slice(0, 170) }; };
const tick = () => new Promise((r) => setTimeout(r, 0));
const summary = () => ({ topics: mind.topics.map((t, i) => ({ name: t, count: mind.items.filter((x) => x.topic === i).length })), items: mind.items.length, groups: mind.groupOf, nGroups: mind.nGroups, read: mind.readIds.length, spent: mind.spent, hasWorld: !!mind.world, chars: mind.mem.chars });
const shape = (o) => ({
  topic: name(o.topic), p: o.p, h: o.h, thr: o.thr, escalated: o.escalated, tiny: { topic: name(o.tiny.topic), p: o.tiny.p, h: o.tiny.h },
  big: o.big && { topic: name(o.big.topic), p: o.big.p, h: o.big.h }, ops: o.ops, notes: o.notes.map(snip), asked: mind.asked, escalatedCount: mind.escalated,
  coord: { mean: mind.coord.mean, sd: Math.sqrt(Math.max(0, mind.coord.v)) },
});

const handlers = {
  async init({ model, text }) {
    const parsed = TEXT.parseCorpus(text);
    if (parsed.topics.length < 2) return { error: 'Give it at least two topics: a heading line (### Name) before each group of notes.' };
    if (parsed.topics.length > PEER.MAX_TOPICS) return { error: `The tongue carries up to ${PEER.MAX_TOPICS} topics; this has ${parsed.topics.length}.` };
    const m = LW_TTT.fromJSON(model);
    mind = MIND.newMind({ model: m, topics: parsed.topics, items: parsed.items, seed: 3 });
    peer = null; traffic = [];
    if (!mind) return { error: 'Could not build a mind from that.' };
    return { ...summary(), skipped: parsed.skipped };
  },
  async read() {
    const todo = mind.items.filter((it) => !mind.readIds.includes(it.id)), turns = TEXT.chunks(todo, 2500);
    let done = 0;
    for (const turn of turns) {
      const text = turn.map((x) => x.text).join('\n'), frozen = MEMORY.probe(mind.mem, text, 'frozen');
      const r = MIND.readItems(mind, turn, false);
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
