import test from 'node:test';
import assert from 'node:assert/strict';
import TTT from '../vendor/organs/live-weights/ttt.mjs';
import { newMind, readAll, ask, readItems, nextChunk, practise, decide, cold } from '../src/mind.mjs';
import { toJSON as memToJSON } from '../src/memory.mjs';
import { toBundle, fromBundle, FORMAT } from '../src/bundle.mjs';

const model = TTT.make('ttt', { V: 97, d: 8, h: 8, S: 2 }, 1);
const WORDS = [['coral', 'reef', 'polyps', 'atoll', 'lagoon', 'limestone'], ['court', 'verdict', 'contract', 'defendant', 'plaintiff', 'judge'], ['planet', 'orbit', 'comet', 'telescope', 'gravity', 'galaxy']];
const para = (t, i) => Array.from({ length: 26 }, (_, k) => WORDS[t][(i + k * 5 + (k >> 1)) % 6]).join(' ') + ` ${i}`;
const build = () => { const items = []; for (let t = 0; t < 3; t++) for (let i = 0; i < 9; i++) items.push({ id: items.length, topic: t, text: para(t, i) }); return newMind({ model, topics: ['reefs', 'courts', 'stars'], items, seed: 2 }); };
const q = 'the coral reef and the polyps of the atoll lagoon';

test('a bundle carries a format, a SHA-256 over the rest, and the notes; it is plain JSON', () => {
  const m = build(); readAll(m);
  const b = toBundle(m, { tongue: { x: 1 }, peer: null });
  assert.equal(b.format, FORMAT); assert.equal(FORMAT, 'the-weave/1'); assert.match(b.sha256, /^[0-9a-f]{64}$/);
  assert.equal(b.items.length, 27); assert.deepEqual(b.topics, ['reefs', 'courts', 'stars']); assert.deepEqual(b.tongue, { x: 1 }); assert.equal(b.peer, null);
  assert.ok(b.items.every((it) => it.idx === undefined));
  assert.equal(toBundle(null), null);
  assert.deepEqual(JSON.parse(JSON.stringify(b)), b);
  assert.equal(toBundle(m).tongue, null); assert.equal(toBundle(m).peer, null);
  assert.deepEqual(toBundle(m, { peer: { y: 2 } }).peer, { y: 2 });
});
test('a mind loaded from its bundle answers, reads and plans exactly as the one that was saved', async () => {
  const m = build(); readAll(m); await practise(m, { episodes: 3, steps: 20, seed: 4 }); ask(m, q, { force: 'big' });
  const b = JSON.parse(JSON.stringify(toBundle(m, { tongue: { dims: 1 }, peer: null }))), back = fromBundle(b);
  assert.deepEqual(back.tongue, { dims: 1 }); assert.equal(back.peer, null);
  const n = back.mind;
  assert.deepEqual(n.readIds, m.readIds); assert.equal(n.spent, m.spent); assert.deepEqual(n.coord, m.coord); assert.equal(n.asked, m.asked); assert.equal(n.escalated, m.escalated); assert.equal(n.seed, m.seed);
  assert.equal(Buffer.compare(Buffer.from(n.tiny.W.buffer), Buffer.from(m.tiny.W.buffer)), 0); assert.equal(Buffer.compare(Buffer.from(n.tiny.G.buffer), Buffer.from(m.tiny.G.buffer)), 0);
  assert.equal(n.tiny.seen, m.tiny.seen);
  assert.deepEqual(Array.from(n.big.bytes), Array.from(m.big.bytes));
  assert.equal(JSON.stringify(memToJSON(n.mem)), JSON.stringify(memToJSON(m.mem)));
  assert.equal(JSON.stringify(ask(n, q, { force: 'tiny' })), JSON.stringify(ask(m, q, { force: 'tiny' })));
  assert.equal(JSON.stringify(ask(n, q, { force: 'big' })), JSON.stringify(ask(m, q, { force: 'big' })));
  const dm = await decide(m, q, 9), dn = await decide(n, q, 9);
  assert.deepEqual(dn.seq, dm.seq); assert.equal(dn.cost, dm.cost);
  // read one more note in each: the memory and the tiny node stay identical
  const extra = [{ id: 500, topic: 1, text: para(1, 40) }];
  for (const x of [m, n]) { x.items.push({ ...extra[0] }); readItems(x, [x.items[x.items.length - 1]], true); }
  assert.equal(JSON.stringify(memToJSON(n.mem)), JSON.stringify(memToJSON(m.mem)));
  assert.equal(Buffer.compare(Buffer.from(n.tiny.W.buffer), Buffer.from(m.tiny.W.buffer)), 0);
});
test('a bundle with nothing read, no big node and no world loads too', () => {
  const m = build(), back = fromBundle(JSON.parse(JSON.stringify(toBundle(m))));
  assert.equal(back.mind.readIds.length, 0); assert.equal(back.mind.big, null); assert.equal(back.mind.world, null); assert.equal(back.mind.mem.snap, null);
});
test('a changed byte, a wrong format, a missing hash are refused', async () => {
  const m = build(); readAll(m);
  const b = JSON.parse(JSON.stringify(toBundle(m)));
  assert.ok(fromBundle(b));
  assert.equal(fromBundle({ ...b, items: b.items.map((it, i) => (i ? it : { ...it, text: it.text + 'x' })) }), null);
  assert.equal(fromBundle({ ...b, spent: b.spent + 1 }), null);
  assert.equal(fromBundle({ ...b, sha256: '0'.repeat(64) }), null);
  assert.equal(fromBundle({ ...b, sha256: undefined }), null);
  assert.equal(fromBundle({ ...b, format: 'the-weave/2' }), null);
  assert.equal(fromBundle(null), null); assert.equal(fromBundle({}), null); assert.equal(fromBundle('x'), null);
  const body = { ...b }; delete body.sha256;
  const rehash = async (o) => { const { sha256, hex } = await import('../vendor/light/sha256.mjs'); return { ...o, sha256: hex(sha256(new TextEncoder().encode(JSON.stringify(o)))) }; };
  return Promise.all([rehash({ ...body, items: 'nope' }), rehash({ ...body, readIds: null }), rehash({ ...body, topics: 5 })]).then((bad) => { for (const x of bad) assert.equal(fromBundle(x), null); });
});
test('a bundle that is whole by its hash but does not fit is refused, never thrown', async () => {
  const { sha256, hex } = await import('../vendor/light/sha256.mjs');
  const re = (body) => ({ ...body, sha256: hex(sha256(new TextEncoder().encode(JSON.stringify(body)))) });
  const m = build(); readAll(m); await practise(m, { episodes: 2, steps: 10, seed: 4 }); ask(m, q, { force: 'big' });
  const { sha256: _h, ...body } = JSON.parse(JSON.stringify(toBundle(m)));
  assert.ok(fromBundle(re(body)));
  const badModel = { ...body, model: { ...body.model, format: 'nope' } }; assert.equal(fromBundle(re(badModel)), null);
  const oneTopic = { ...body, topics: ['only'] }; assert.equal(fromBundle(re(oneTopic)), null);
  assert.equal(fromBundle(re({ ...body, format: 'the-weave/2' })), null);
  const badTiny = (k, v) => re({ ...body, tiny: { ...body.tiny, [k]: v } });
  for (const k of ['W', 'G', 'b', 'Gb']) assert.equal(fromBundle(badTiny(k, '!!!')), null, k);
  assert.equal(fromBundle(badTiny('W', body.tiny.b)), null); assert.equal(fromBundle(badTiny('G', body.tiny.b)), null);
  assert.equal(fromBundle(badTiny('b', body.tiny.W)), null); assert.equal(fromBundle(badTiny('Gb', body.tiny.W)), null);
  assert.equal(fromBundle(badTiny('K', 4)), null);
  assert.equal(fromBundle(re({ ...body, memory: { chars: 1, turns: 1, snap: { M1: 'AAAA' } } })), null);
  assert.equal(fromBundle(re({ ...body, big: { bytes: '!!!' } })), null);
  assert.equal(fromBundle(re({ ...body, big: { bytes: body.tiny.b } })), null);
  assert.equal(fromBundle(re({ ...body, world: { steps: 1, layers: [] } })), null);
});

import { attachV7, setQuestionV7 } from '../src/mind.mjs';
import { quant } from '../src/v7.mjs';
test('a mind with vertex 7\'s readings saves them (int8 and a scale) and loads them, and answers the same; one without carries no v7 field', () => {
  const m = build(); readAll(m);
  assert.equal(toBundle(m).v7, undefined);
  const vo = (t, i) => quant(Float32Array.from([0, 1, 2, 3, 4, 5].map((j) => (j === t * 2 ? 1 : 0) + 0.05 * Math.sin(i + j))));
  attachV7(m, new Map(m.items.map((it) => [it.id, vo(it.topic, it.id)]))); setQuestionV7(m, q, { ...vo(0, 99), T: 14 });
  const b = JSON.parse(JSON.stringify(toBundle(m))); assert.equal(b.v7.notes.length, 27); assert.equal(b.v7.questions.length, 1); assert.equal(b.v7.questions[0][0], q); assert.equal(b.v7.questions[0][2], 14);
  const n = fromBundle(b).mind; assert.equal(n.v7.vecs.size, 27); assert.deepEqual(Array.from(n.v7.vecs.get(5).q), Array.from(m.v7.vecs.get(5).q)); assert.equal(n.v7.vecs.get(5).s, m.v7.vecs.get(5).s); assert.equal(n.v7.qs.get(q).T, 14);
  assert.equal(JSON.stringify(ask(n, q, { force: 'big' })), JSON.stringify(ask(m, q, { force: 'big' })));
  const bad = JSON.parse(JSON.stringify(b)); bad.v7.notes[0][1] = 0; bad.sha256 = undefined; assert.equal(fromBundle(bad), null);
  const flip = JSON.parse(JSON.stringify(b)); flip.v7.notes[0][2] = flip.v7.notes[0][2].slice(0, -4) + 'AAAA'; assert.equal(fromBundle(flip), null);   // the hash no longer matches
});

import { sha256, hex } from '../vendor/light/sha256.mjs';
test('a bundle whose vertex-7 scale is zero is refused, for a note and for a question, even when its hash is right', () => {
  const m = build(); readAll(m);
  const vo = (t) => quant(Float32Array.from([0, 1, 2, 3, 4, 5].map((j) => (j === t * 2 ? 1 : 0.1))));
  attachV7(m, new Map(m.items.map((it) => [it.id, vo(it.topic)]))); setQuestionV7(m, q, { ...vo(0), T: 5 });
  const rehash = (b) => { const { sha256: _, ...body } = b; return { ...body, sha256: hex(sha256(new TextEncoder().encode(JSON.stringify(body)))) }; };
  const good = JSON.parse(JSON.stringify(toBundle(m))); assert.notEqual(fromBundle(rehash(good)), null);
  const note0 = JSON.parse(JSON.stringify(good)); note0.v7.notes[0][1] = 0; assert.equal(fromBundle(rehash(note0)), null);
  const q0 = JSON.parse(JSON.stringify(good)); q0.v7.questions[0][1] = 0; assert.equal(fromBundle(rehash(q0)), null);
  const nbad = JSON.parse(JSON.stringify(good)); nbad.v7.notes[1][2] = '!!'; assert.equal(fromBundle(rehash(nbad)), null);
  const qbad = JSON.parse(JSON.stringify(good)); qbad.v7.questions[0][3] = '!!'; assert.equal(fromBundle(rehash(qbad)), null);
});
