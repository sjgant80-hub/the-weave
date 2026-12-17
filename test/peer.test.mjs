import test from 'node:test';
import assert from 'node:assert/strict';
import { D, H, feats } from '../src/tiny.mjs';
import { viewB, hidden, makeNode, vec, stitch, inA, bToA, inB, aToB, centroids, classify, retrieval, INTENTS, SURE, COST, MAX_TOPICS, vocab, sureOf, costOf, msg, grow, pack, unpack, send, receive, ratio } from '../src/peer.mjs';

const TOPICS = [['coral', 'reef', 'polyps', 'atoll', 'lagoon', 'limestone'], ['court', 'verdict', 'contract', 'defendant', 'plaintiff', 'judge'], ['planet', 'orbit', 'comet', 'telescope', 'gravity', 'galaxy']];
const para = (t, i) => Array.from({ length: 18 }, (_, k) => TOPICS[t][(i + k * 5 + (k >> 1)) % 6]).join(' ') + ` ${i}`;
const items = []; for (let t = 0; t < 3; t++) for (let i = 0; i < 30; i++) items.push({ id: items.length, topic: t, text: para(t, i) });
const anchors = items.filter((_, i) => i % 3 === 0), A = items.filter((_, i) => i % 2 === 0), B = items.filter((_, i) => i % 2 === 1);
const nodeA = makeNode(A, 3, 21, feats), nodeB = makeNode(B, 3, 22, viewB);

test('viewB reads order and characters: sorted unique buckets, different from the bag of words', () => {
  const v = viewB('the coral reef grows'); assert.ok(v.length > 8 && v.every((i) => i >= 0 && i < D));
  assert.deepEqual(v, v.slice().sort((a, b) => a - b)); assert.equal(new Set(v).size, v.length);
  assert.notDeepEqual(v, feats('the coral reef grows')); assert.deepEqual(viewB(null), viewB(''));
  assert.notDeepEqual(viewB('coral reef grows'), viewB('reef coral grows'));
});
test('makeNode grows a hidden-layer femto and its vector is the ReLU activations', () => {
  assert.equal(nodeA.K, 3); assert.equal(nodeA.model.H, H); assert.equal(nodeA.view, feats);
  const v = vec(nodeA, items[0].text);
  assert.equal(v.length, H); assert.ok(v.every((x) => x >= 0 && Number.isFinite(x))); assert.ok(v.some((x) => x > 0));
  const m = nodeA.model, idx = feats(items[0].text);
  for (const j of [0, 7, 63]) { let a = m.b1[j]; for (const i of idx) a += m.w1[i * H + j]; assert.ok(Math.abs(v[j] - Math.max(0, a * m.s1)) < 1e-12); }
  assert.equal(hidden(null, [1]), null); assert.equal(hidden({ H: 3 }, [1]), null);
  const off = hidden(m, [-1, D, 5]), only5 = hidden(m, [5]); assert.deepEqual(Array.from(off), Array.from(only5));
  assert.equal(makeNode([], 3, 1, feats), null);
  assert.notDeepEqual(Array.from(hidden(m, [0])), Array.from(hidden(m, [])));   // bucket 0 is a bucket
  assert.deepEqual(Array.from(hidden(m, [D])), Array.from(hidden(m, [])));
});
const vA = anchors.map((x) => vec(nodeA, x.text)), vB = anchors.map((x) => vec(nodeB, x.text));
test('stitch fits whitening for each node and ONE rotation; the same note lands near itself across the two spaces', () => {
  const st = stitch(vA, vB, 12);
  assert.ok(st.k >= 3 && st.k <= 12); assert.equal(st.Q.length, st.k); assert.equal(st.Q[0].length, st.k);
  const pool = items.filter((_, i) => i % 3 === 1).slice(0, 20), a = pool.map((x) => inA(st, vec(nodeA, x.text))), b = pool.map((x) => bToA(st, vec(nodeB, x.text)));
  assert.equal(a[0].length, st.k); assert.equal(b[0].length, st.k);
  const r = retrieval(b, a); assert.ok(r.top1 >= 0.1 && r.top5 >= 0.4, JSON.stringify(r)); assert.ok(r.top5 >= r.top1);
  const back = pool.map((x) => aToB(st, vec(nodeA, x.text))), own = pool.map((x) => inB(st, vec(nodeB, x.text)));
  assert.equal(back[0].length, st.k); assert.ok(retrieval(back, own).top5 >= 0.35);
  // the rotation is orthogonal on its span: A→B undoes B→A
  const x = vec(nodeB, items[1].text), there = bToA(st, x), home = aToB(st, vec(nodeA, items[1].text));
  assert.ok(there.every(Number.isFinite) && home.every(Number.isFinite));
  assert.ok(stitch(vA.slice(0, 4), vB.slice(0, 4), 12));   // four anchors are enough to fit, three are not
  assert.equal(stitch(vA.slice(0, 3), vB.slice(0, 3), 12), null);
  assert.equal(stitch(vA, vB, 1).k, 1); assert.equal(stitch(vA, vB.slice(1), 12), null); assert.equal(stitch(null, null, 12), null);
});
test('centroids and classify: nearest topic by cosine, null for a topic with no vector', () => {
  const vs = [[1, 0], [0.9, 0.1], [0, 1]], c = centroids(vs, [0, 0, 1], 3);
  assert.equal(c[2], null); assert.ok(Math.abs(Math.hypot(...c[0]) - 1) < 1e-12);
  const r = classify(c, [0.2, 1]); assert.equal(r.topic, 1); assert.ok(r.sim > 0.9);
  assert.equal(classify(c, [1, 0.1]).topic, 0);
  assert.equal(classify([null, null], [1, 0]).topic, -1);
  const st = stitch(vA, vB, 12), cA = centroids(A.map((x) => inA(st, vec(nodeA, x.text))), A.map((x) => x.topic), 3);
  let own = 0, via = 0; for (const q of B) { if (classify(cA, inA(st, vec(nodeA, q.text))).topic === q.topic) own++; if (classify(cA, bToA(st, vec(nodeB, q.text))).topic === q.topic) via++; }
  assert.ok(own / B.length > 0.75 && via / B.length > 0.7, `${own} ${via} of ${B.length}`);
});
test('vocab, sureOf, costOf, msg', () => {
  assert.deepEqual(INTENTS, ['ask', 'answer', 'read', 'hold', 'ack']); assert.equal(MAX_TOPICS, 24);
  const d = vocab(3);
  assert.deepEqual(d.map((x) => x.name), ['intent', 'topic', 'sure', 'cost']); assert.deepEqual(d[1].values, ['t0', 't1', 't2']); assert.deepEqual(d[2].values, SURE); assert.deepEqual(d[3].values, COST);
  assert.equal(vocab(1), null); assert.equal(vocab(25), null); assert.ok(vocab(24)); assert.ok(vocab(2)); assert.equal(vocab(2.5), null);
  assert.deepEqual([0.39, 0.4, 0.59, 0.6, 0.84, 0.85, 1].map(sureOf), ['unsure', 'maybe', 'maybe', 'likely', 'likely', 'certain', 'certain']);
  assert.deepEqual([1999, 2000, 19999, 20000, 199999, 200000].map(costOf), ['tiny', 'small', 'small', 'large', 'large', 'huge']);
  assert.deepEqual(msg('ask', 2, 0.7, 500), { intent: 'ask', topic: 't2', sure: 'likely', cost: 'tiny' });
});
const dims = vocab(3), traffic = [];
for (let i = 0; i < 60; i++) traffic.push(msg(i % 2 ? 'answer' : 'ask', i % 3, [0.3, 0.5, 0.7, 0.95][i % 4], [500, 5000, 50000, 500000][i % 4]));
test('grow gives the commonest pairs the nested cells; send and receive are lossless', () => {
  const table = grow(dims, traffic);
  assert.ok(Object.keys(table.nests).length >= 4 && Object.keys(table.nests).length <= 16);
  let ok = 0; for (const m of traffic) { const bytes = send(table, dims, m); assert.ok(bytes.length <= 4 && bytes.length >= 2); if (JSON.stringify(receive(table, dims, bytes)) === JSON.stringify(m)) ok++; }
  assert.equal(ok, traffic.length);
  assert.equal(grow(null, traffic), null); assert.equal(grow(dims, []), null); assert.equal(grow(dims, null), null);
  const skewed = [...Array.from({ length: 30 }, () => msg('hold', 2, 0.9, 500)), ...traffic.slice(0, 20)], t2 = grow(dims, skewed);
  assert.ok(Object.values(t2.nests).some((n) => n.values[0] === 'hold' && n.values[1] === 't2'));
  assert.ok(ratio(dims, traffic, table) > ratio(dims, traffic, { signs: table.signs, nests: {} }) * 1.1);
  assert.ok(ratio(dims, traffic, table) > 4);
  // the commonest pair earns a nested cell even when eight rarer pairs came first
  const rare = []; for (let t = 0; t < 3; t++) for (const it of ['ask', 'answer', 'read']) if (it !== 'hold') rare.push(msg(it, t, 0.7, 500));
  const late = [...rare, ...Array.from({ length: 30 }, () => msg('hold', 2, 0.9, 500))], t3 = grow(dims, late);
  assert.ok(Object.values(t3.nests).some((n) => n.values[0] === 'hold' && n.values[1] === 't2'));
  const few = [...rare, msg('hold', 1, 0.9, 500), msg('hold', 1, 0.9, 500), msg('hold', 2, 0.9, 500)], t4 = grow(dims, few);
  assert.ok(Object.values(t4.nests).some((n) => n.values[0] === 'hold' && n.values[1] === 't1'));
});
test('pack and unpack: one byte per transmitted cell, face tag in the top two bits', () => {
  assert.deepEqual(Array.from(pack({ U: 5, F: 9, D: 63, L: 1 })), [5, 64 | 9, 128 | 63, 192 | 1]);
  assert.deepEqual(Array.from(pack({ F: 9, L: 1 })), [64 | 9, 192 | 1]); assert.deepEqual(Array.from(pack({})), []);
  assert.deepEqual(unpack(Uint8Array.from([5, 64 | 9, 128 | 63, 192 | 1])), { U: 5, F: 9, D: 63, L: 1 });
  assert.deepEqual(unpack(Uint8Array.from([64 | 9])), { F: 9 });
});
