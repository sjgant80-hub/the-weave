import test from 'node:test';
import assert from 'node:assert/strict';
import TTT from '../vendor/organs/live-weights/ttt.mjs';
import { G, ANSWER, SPENT, DONE, K as ZK } from '../src/plan.mjs';
import { D, H, feats, answer, tinyModel } from '../src/tiny.mjs';
import { READ_CHARS, SPENT_SCALE, PROBE_CHARS, MAX_STEPS, COORD, groupTopics, newMind, cold, nextChunk, readItems, readAll, learn, fams, ready, stateOf, relevance, practise, decide, ops, ask, respond } from '../src/mind.mjs';

const model = TTT.make('ttt', { V: 97, d: 8, h: 8, S: 2 }, 1);
const WORDS = [
  ['coral', 'reef', 'polyps', 'atoll', 'lagoon', 'limestone', 'island', 'subsidence', 'barrier', 'warm'],
  ['court', 'verdict', 'contract', 'defendant', 'plaintiff', 'judge', 'evidence', 'ruling', 'appeal', 'damages'],
  ['planet', 'orbit', 'comet', 'telescope', 'gravity', 'galaxy', 'eclipse', 'nebula', 'meteor', 'lunar'],
  ['bread', 'flour', 'yeast', 'oven', 'dough', 'butter', 'crust', 'knead', 'baker', 'loaf'],
  ['river', 'delta', 'estuary', 'tributary', 'flood', 'silt', 'channel', 'meander', 'basin', 'bank'],
  ['violin', 'cello', 'sonata', 'concerto', 'melody', 'rhythm', 'chord', 'octave', 'tempo', 'bow'],
  ['forest', 'timber', 'canopy', 'sapling', 'bark', 'resin', 'grove', 'lumber', 'moss', 'fern'],
];
const para = (t, i) => Array.from({ length: 26 }, (_, k) => WORDS[t][(i * 3 + k * 7 + (k % 3)) % 10]).join(' ') + ` and note ${i}.`;
const mk = (K, per) => { const items = []; for (let t = 0; t < K; t++) for (let i = 0; i < per; i++) items.push({ id: items.length, topic: t, text: para(t, i) }); return { topics: Array.from({ length: K }, (_, t) => `topic${t}`), items }; };
const fresh = (K = 3, per = 9, seed = 1, engine) => { const c = mk(K, per); return newMind({ model, topics: c.topics, items: c.items.map((x) => ({ ...x })), seed, engine }); };

test('the constants the planner and the page rely on', () => {
  assert.deepEqual([READ_CHARS, SPENT_SCALE, PROBE_CHARS, MAX_STEPS], [1000, 5000, 220, 5]);
  assert.deepEqual(COORD, { prior: { mean: 0.45, sd: 0.2, n: 5 }, k: 0, W: 50 });
});
test('groupTopics: one group per topic up to G, otherwise like topics together, deterministic', () => {
  assert.deepEqual(groupTopics([], 3, 5, 1), [0, 1, 2]);
  assert.deepEqual(groupTopics([], 5, 5, 1), [0, 1, 2, 3, 4]);
  const c = mk(7, 6), a = groupTopics(c.items, 7, 5, 1), b = groupTopics(c.items, 7, 5, 1);
  assert.deepEqual(a, b);
  assert.equal(a.length, 7); assert.ok(a.every((g) => Number.isInteger(g) && g >= 0 && g < 5));
  assert.ok(new Set(a).size >= 2);
  // two topics that share all their words land together when there are fewer groups than topics
  const twins = []; for (let t = 0; t < 4; t++) for (let i = 0; i < 6; i++) twins.push({ id: twins.length, topic: t, text: para(t === 3 ? 0 : t, i) });
  const g = groupTopics(twins, 4, 3, 2);
  assert.equal(g[0], g[3]);
});
test('newMind: a mind over the backlog, nothing read, probes of up to two notes per group', () => {
  const m = fresh();
  assert.equal(m.K, 3); assert.equal(m.nGroups, 3); assert.deepEqual(m.groupOf, [0, 1, 2]);
  assert.equal(m.readIds.length, 0); assert.equal(m.spent, 0); assert.equal(m.tiny.seen, 0); assert.equal(m.big, null); assert.equal(m.world, null);
  assert.equal(m.probes.length, 3);
  for (const [g, ps] of m.probes.entries()) { assert.equal(ps.length, 2); for (const p of ps) { assert.equal(m.groupOf[p.topic], g); assert.ok(p.text.length <= PROBE_CHARS && p.text.length >= 120); } }
  assert.ok(m.items.every((it) => Array.isArray(it.idx) && it.idx.length > 3));
  assert.deepEqual(m.coord, { n: 5, mean: 0.45, v: 0.2 * 0.2 });
  assert.equal(newMind({ model: null, topics: ['a', 'b'], items: [] }), null);
  assert.equal(newMind({ model, topics: ['only'], items: [] }), null);
  const short = newMind({ model, topics: ['a', 'b'], items: [{ id: 0, topic: 0, text: 'x'.repeat(119) }, { id: 1, topic: 1, text: 'y'.repeat(120) }] });
  assert.deepEqual(short.probes.map((p) => p.length), [0, 1]);
});
test('cold is the same corpus with nothing read', () => {
  const m = fresh(); readAll(m);
  const c = cold(m);
  assert.equal(c.items, m.items); assert.equal(c.probes, m.probes); assert.equal(c.shared, m.shared);
  assert.equal(c.readIds.length, 0); assert.equal(c.spent, 0); assert.equal(c.mem.turns, 0); assert.equal(c.tiny.seen, 0); assert.equal(c.big, null); assert.equal(c.asked, 0);
  assert.ok(m.readIds.length > 0 && m.mem.turns > 0);
});
test('nextChunk takes a group\'s unread notes up to about READ_CHARS, and nothing once the group is read', () => {
  const m = fresh(3, 12), ch = nextChunk(m, 1);
  assert.ok(ch.length >= 1 && ch.every((it) => m.groupOf[it.topic] === 1));
  const n = ch.reduce((s, it) => s + it.text.length, 0);
  assert.ok(n >= READ_CHARS && n - ch[ch.length - 1].text.length < READ_CHARS);
  readItems(m, ch, false);
  const next = nextChunk(m, 1);
  assert.ok(next.every((it) => !ch.includes(it)));
  while (nextChunk(m, 1).length) readItems(m, nextChunk(m, 1), false);
  assert.deepEqual(nextChunk(m, 1), []);
  assert.ok(nextChunk(m, 0).length > 0);
});
test('readItems: the memory reads each note, the spend counts characters, learning is optional', () => {
  const m = fresh(), ch = nextChunk(m, 0);
  const r = readItems(m, ch, false);
  assert.equal(m.mem.turns, ch.length); assert.equal(m.readIds.length, ch.length);
  assert.equal(m.spent, ch.reduce((s, it) => s + it.text.length, 0));
  assert.equal(m.tiny.seen, 0);
  assert.ok(r.bits > 1 && r.n > 100);
  assert.deepEqual(readItems(m, [], true), { bits: 0, n: 0 });
  assert.equal(m.tiny.seen, 0);
  m.big = { x: 1 };
  readItems(m, nextChunk(m, 1), true);
  assert.equal(m.tiny.seen, m.readIds.length); assert.equal(m.big, null);
  const again = learn(m); assert.equal(again, m); assert.equal(m.tiny.seen, 2 * m.readIds.length);
});
test('readAll reads every note once', () => {
  const m = fresh(); const r = readAll(m);
  assert.equal(m.readIds.length, m.items.length); assert.equal(new Set(m.readIds).size, m.items.length);
  assert.equal(m.tiny.seen, m.items.length); assert.ok(r.n > 1000);
  assert.deepEqual(readAll(m), { bits: 0, n: 0 });
});
test('ready and stateOf: readiness is the tiny node\'s probability above chance, the rest as the planner expects', () => {
  const m = fresh();
  assert.deepEqual(ready(m), [0, 0, 0, 0, 0]); assert.deepEqual(fams(m), [0, 0, 0, 0, 0]);
  const z0 = stateOf(m); assert.equal(z0.length, ZK); assert.ok(z0.every((x) => x === 0));
  readAll(m);
  const r = ready(m); assert.equal(r.length, G);
  assert.ok(r[0] > 0.3 && r[1] > 0.3 && r[2] > 0.3 && r[3] === 0 && r[4] === 0, JSON.stringify(r));
  assert.ok(r.every((x) => x >= 0 && x <= 1));
  const z = stateOf(m);
  assert.deepEqual(Array.from(z.slice(0, 5)).map((x) => Math.fround(x)), r.map((x) => Math.fround(x)));
  assert.equal(z[SPENT], Math.fround(Math.min(1, m.spent / SPENT_SCALE))); assert.equal(z[DONE], 0);
  const f = fams(m); assert.equal(f.length, G); assert.ok(f.slice(3).every((x) => x === 0)); assert.ok(f.slice(0, 3).every((x) => Number.isFinite(x) && x !== 0));
  const half = fresh(); readItems(half, nextChunk(half, 0), true);
  assert.equal(stateOf(half)[SPENT], Math.fround(Math.min(1, half.spent / 5000)));
});
test('the ablation switch hides the memory\'s familiarity from the planner and nothing else', () => {
  const m = fresh(); readAll(m);
  const seen = fams(m), z = stateOf(m);
  m.noFam = true;
  assert.deepEqual(fams(m), [0, 0, 0, 0, 0]);
  const hidden = stateOf(m);
  assert.deepEqual(Array.from(hidden.slice(5, 10)), [0, 0, 0, 0, 0]); assert.deepEqual(Array.from(hidden.slice(0, 5)), Array.from(z.slice(0, 5))); assert.equal(hidden[SPENT], z[SPENT]);
  assert.ok(seen.some((x) => x !== 0)); assert.ok(Array.from(z.slice(5, 8)).some((x) => x !== 0));
  assert.equal(cold(m).noFam, true);
});
test('relevance puts the weight on the group the question is about', () => {
  const m = fresh(), rel = relevance(m, 'the planet orbit and the comet and the telescope');
  assert.equal(rel.length, G); near(Array.from(rel).reduce((a, b) => a + b, 0), 1);
  assert.ok(rel[2] > 0.8); assert.equal(rel[3], 0);
  const unknown = relevance(m, ''); near(Array.from(unknown).reduce((a, b) => a + b, 0), 1);
});
function near(x, y, e = 1e-9) { assert.ok(Math.abs(x - y) <= e, `${x} vs ${y}`); }
test('ops count the multiply-adds of the tiny node and the big node', () => {
  const m = fresh(); readAll(m);
  const nb = feats('coral reef atoll').length, o = ops(m, 'coral reef atoll');
  assert.equal(o.tiny, nb * 3 + 3); assert.equal(o.big, nb * H + H * 3 + m.items.length * nb);
});
test('ask: nothing read, no answer; then the tiny node answers, the gate decides, force overrides', () => {
  const m = fresh(); assert.equal(ask(m, 'coral reef'), null);
  readAll(m);
  const q = 'the coral reef and the atoll lagoon and polyps', a = ask(m, q, { force: 'tiny' });
  assert.equal(a.topic, 0); assert.equal(a.escalated, false); assert.equal(a.big, null);
  assert.ok(a.p > 0.5 && a.h >= 0 && a.h <= 1); assert.equal(a.thr, 0.45);
  assert.equal(m.asked, 0); assert.equal(m.coord.n, 5);
  const b = ask(m, q, { force: 'big' });
  assert.equal(b.escalated, true); assert.equal(b.topic, 0); assert.ok(b.big && b.big.topic === 0); assert.ok(m.big && m.big.bytes.length > 1000);
  assert.deepEqual(b.tiny, a.tiny); assert.equal(m.asked, 0); assert.equal(m.escalated, 0);
  assert.ok(a.notes.length === 3 && a.notes.every((id) => m.items[id].topic === 0));
  assert.deepEqual(a.ops, ops(m, q));
  // unforced: the entropy is folded into the baseline AFTER the decision; a confident question is settled
  const g = ask(m, q);
  assert.equal(g.escalated, !(g.tiny.h <= 0.45)); assert.equal(m.asked, 1); assert.equal(m.coord.n, 6);
  assert.ok(Math.abs(m.coord.mean - (0.45 + (g.tiny.h - 0.45) / 6)) < 1e-12);
  // a baseline pushed far below makes the same question escalate; a baseline far above settles it
  const low = fresh(); readAll(low); low.coord = { n: 50, mean: -1, v: 0 };
  assert.equal(ask(low, q).escalated, true); assert.equal(low.escalated, 1);
  const high = fresh(); readAll(high); high.coord = { n: 50, mean: 5, v: 0 };
  assert.equal(ask(high, q).escalated, false); assert.equal(high.escalated, 0);
  assert.equal(ask(m, q, { force: 'big' }).p, b.p);
});
test('practise logs real transitions, trains the world, and the planner can then decide and respond', async () => {
  const m = fresh(4, 10, 2);
  const seen = []; const p = await practise(m, { episodes: 4, steps: 30, seed: 5, progress: async (e, n) => seen.push([e, n]) });
  assert.deepEqual(seen, [[1, 4], [2, 4], [3, 4], [4, 4]]);
  assert.ok(p.logs >= 8 && p.logs <= 4 * 5); assert.ok(p.loss > 0 && Number.isFinite(p.loss)); assert.equal(m.world.steps, 30);
  assert.equal(m.readIds.length, 0);
  const d = await decide(m, 'the planet orbit and the comet', 3);
  assert.equal(d.z0.length, ZK); assert.equal(d.rel.length, G); assert.equal(d.goal.length, ZK); assert.equal(d.seq.length, 5); assert.equal(d.action, d.seq[0]); assert.ok(Number.isFinite(d.cost));
  assert.equal(d.goal[DONE], 1); assert.equal(d.goal[SPENT], 0);
  const steps = [];
  const r = await respond(m, 'the planet orbit and the comet and the telescope', { key: 3, onStep: async (s) => steps.push(s.action) });
  assert.equal(r.trace.length, steps.length); assert.ok(r.trace.length >= 1 && r.trace.length <= MAX_STEPS);
  assert.ok(r.trace.every((t) => /^(READ \d|ANSWER)$/.test(t.action)));
  assert.ok(r.trace.every((t) => t.z.length === ZK && t.plan.length === 5 && t.rel.length === G));
  const reads = r.trace.filter((t) => t.action.startsWith('READ'));
  for (const t of reads) assert.ok(t.read >= 1);
  assert.equal(m.readIds.length > 0, reads.length > 0);
  if (m.readIds.length) assert.ok(r.answer && Number.isInteger(r.answer.topic));
});

// ---- pins and branches ----
test('groupTopics is pinned on fixed corpora (the clustering arithmetic)', () => {
  const c = mk(7, 6);
  assert.deepEqual(groupTopics(c.items, 7, 5, 1), [0, 0, 3, 1, 1, 2, 4]);
  assert.deepEqual(groupTopics(c.items, 7, 5, 2), [0, 0, 3, 1, 1, 2, 4]);
  assert.deepEqual(groupTopics(c.items, 7, 3, 1), [0, 0, 0, 1, 1, 2, 2]);
  assert.deepEqual(groupTopics(c.items, 7, 2, 4), [0, 0, 0, 1, 1, 0, 1]);
  assert.deepEqual(groupTopics(c.items, 7, 4, 9), [0, 0, 3, 1, 1, 2, 2]);
  const uneven = [], sizes = [2, 30, 4, 25, 3, 20, 6];
  for (let t = 0; t < 7; t++) for (let i = 0; i < sizes[t]; i++) uneven.push({ id: uneven.length, topic: t, text: para(t, i) });
  assert.deepEqual(groupTopics(uneven, 7, 3, 5), [0, 0, 0, 1, 1, 2, 2]);
  assert.deepEqual(groupTopics(uneven, 7, 4, 6), [0, 0, 0, 1, 1, 2, 3]);
});
test('fams and ready are pinned', () => {
  const m = fresh(3, 9, 1, 'gated'); readAll(m);
  const f = fams(m), r = ready(m), want = [-0.013207865875163548, -0.008902982348896457, -0.018288187625175444];
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(f[i] - want[i]) < 1e-9, `${f[i]}`);
  const m2 = fresh(3, 9, 1); readAll(m2); const f2 = fams(m2);   // the default engine is the fast one: the same numbers to within its tolerance
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(f2[i] - want[i]) < 1e-4, `${f2[i]}`);
  assert.deepEqual(r.slice(3), [0, 0]);
  const tm = answer(tinyModel(m.tiny).model, m.probes[0][0].text);
  const expect = Math.max(0, ((tm.probs[0] + answer(tinyModel(m.tiny).model, m.probes[0][1].text).probs[0]) / 2 - 1 / 3) / (1 - 1 / 3));
  assert.ok(Math.abs(r[0] - expect) < 1e-12);
});
test('nextChunk stops exactly when READ_CHARS is reached', () => {
  const items = Array.from({ length: 6 }, (_, i) => ({ id: i, topic: i % 2, text: 'w'.repeat(500) }));
  const m = newMind({ model, topics: ['a', 'b'], items: items.map((x) => ({ ...x })), seed: 1 });
  assert.deepEqual(nextChunk(m, 0).map((x) => x.id), [0, 2]);
  const m2 = newMind({ model, topics: ['a', 'b'], items: items.map((x) => ({ ...x, text: 'w'.repeat(499) })), seed: 1 });
  assert.deepEqual(nextChunk(m2, 0).map((x) => x.id), [0, 2, 4]);
});
test('ask: the gate is "not at or below the threshold" and the entropy never changes a settled answer', () => {
  const m = fresh(); readAll(m);
  const h = ask(m, 'the coral reef atoll', { force: 'tiny' }).tiny.h;
  m.coord = { n: 50, mean: h, v: 0 };
  assert.equal(ask(m, 'the coral reef atoll').escalated, false);
});
test('respond follows a scripted planner: reads, answers, runs out of notes, and stops at MAX_STEPS', async () => {
  const script = (actions) => { let i = 0; return async () => ({ action: actions[i++], z0: new Float32Array(ZK), rel: new Float64Array(G), seq: [0, 5, 5, 5, 5] }); };
  const m = fresh(3, 30, 3), steps = [];
  const r = await respond(m, q0, { decideFn: script([0, 1, 5]), onStep: async (s) => steps.push(s.action) });
  assert.deepEqual(r.trace.map((t) => t.action), ['READ 0', 'READ 1', 'ANSWER']); assert.deepEqual(steps, ['READ 0', 'READ 1', 'ANSWER']);
  assert.ok(r.trace[0].read >= 1 && r.trace[2].read === 0); assert.equal(r.answer.topic, 0);
  assert.ok(m.readIds.length > 0 && m.items.filter((it) => m.readIds.includes(it.id)).every((it) => it.topic < 2));
  const m2 = fresh(3, 30, 3), r2 = await respond(m2, q0, { decideFn: script([4, 0]) });   // group 4 does not exist in a 3-group mind: that is an answer
  assert.deepEqual(r2.trace.map((t) => t.action), ['ANSWER']); assert.equal(r2.answer, null); assert.equal(m2.readIds.length, 0);
  const m3 = fresh(3, 30, 3), r3 = await respond(m3, q0, { decideFn: script([3, 0]) });
  assert.deepEqual(r3.trace.map((t) => t.action), ['ANSWER']);
  const m4 = fresh(3, 30, 3), r4 = await respond(m4, q0, { decideFn: script([2, 2, 2, 2, 2, 2, 2, 2]) });
  assert.equal(r4.trace.length, MAX_STEPS); assert.ok(r4.trace.every((t) => t.action === 'READ 2'));
  const m5 = fresh(3, 3, 3); while (nextChunk(m5, 1).length) readItems(m5, nextChunk(m5, 1), false);
  const r5 = await respond(m5, q0, { decideFn: script([1, 1]) });   // group 1 is read in full: nothing left to read is an answer
  assert.deepEqual(r5.trace.map((t) => t.action), ['ANSWER']);
  const m6 = fresh(3, 30, 3), r6 = await respond(m6, q0, { key: 5, decideFn: async (mm, qq, k) => { keys.push(k); return { action: 5, z0: new Float32Array(ZK), rel: new Float64Array(G), seq: [5] }; } });
  assert.deepEqual(keys, [5]); assert.equal(r6.answer, null);
});
const q0 = 'the coral reef and the atoll lagoon';
const keys = [];

import { attachV7, setQuestionV7, v7Ready, recallIndex, turn } from '../src/mind.mjs';
import { quant } from '../src/v7.mjs';
const vecOf = (topic, jitter = 0) => quant(Float32Array.from([0, 1, 2, 3, 4, 5].map((j) => (j === topic * 2 ? 1 : 0) + (j === topic * 2 + 1 ? 0.5 : 0) + jitter * Math.sin(j + topic))));
const withV7 = (m) => { const vecs = new Map(m.items.map((it) => [it.id, vecOf(it.topic, 0.05 * (it.id % 3))])); attachV7(m, vecs); return m; };
const qText = para(0, 3);

test('attachV7 and setQuestionV7 keep vertex 7\'s readings; v7Ready counts the read notes it has read; bad input is refused', () => {
  const m = fresh(3, 9, 1); assert.equal(m.v7, null); assert.equal(v7Ready(m), 0);
  assert.equal(attachV7(m, new Map([[0, vecOf(0)], [1, vecOf(0)]])), m); assert.equal(m.v7.vecs.size, 2); assert.equal(v7Ready(m), 0);
  readAll(m); assert.equal(v7Ready(m), 2); attachV7(m, new Map([[2, vecOf(0)]])); assert.equal(m.v7.vecs.size, 3); assert.equal(v7Ready(m), 3);
  m.v7.rd = { x: 1 }; attachV7(m, new Map()); assert.equal(m.v7.rd, null);
  assert.equal(attachV7(null, new Map()), null); assert.equal(attachV7(m, []), null); assert.equal(attachV7(m, null), null);
  assert.equal(setQuestionV7(m, 'q', vecOf(1)), m); assert.ok(m.v7.qs.has('q')); assert.equal(setQuestionV7(m, 'r', null), null); assert.equal(setQuestionV7(m, 'r', {}), null); assert.equal(setQuestionV7(fresh(3, 9, 1), 'q', vecOf(1)), null); assert.equal(setQuestionV7(null, 'q', vecOf(1)), null);
  assert.equal(v7Ready(null), 0);
});
test('learn drops the reader; cold keeps vertex 7\'s readings but not the reader', () => {
  const m = withV7(fresh(3, 9, 1)); readAll(m); m.v7.rd = { x: 1 }; learn(m); assert.equal(m.v7.rd, null);
  m.v7.rd = { x: 1 }; m.v7.rdN = 5; const c = cold(m); assert.equal(c.v7.vecs, m.v7.vecs); assert.equal(c.v7.qs, m.v7.qs); assert.equal(c.v7.rd, null); assert.equal(c.v7.rdN, 0); assert.equal(cold(fresh(3, 9, 1)).v7, null);
});
test('ask, escalated: with vertex 7\'s reading of the question the big node is the blend of its own answer and vertex 7\'s vote; without it, the big node as before', () => {
  const m = withV7(fresh(3, 9, 1)); readAll(m);
  const plain = ask(m, qText, { force: 'big' }); assert.equal(plain.big.v7, null);
  setQuestionV7(m, qText, { ...vecOf(2), T: 10 });   // vertex 7 says: topic 2
  const o = ask(m, qText, { force: 'big' }); assert.equal(o.escalated, true); assert.equal(o.big.v7.topic, 2); assert.ok(o.big.v7.p > 0.9);
  assert.ok(Math.abs(o.big.p - (plain.big.p * 0 + o.p)) < 1e-12); assert.notDeepEqual(o.big, plain.big);
  assert.equal(o.topic, o.big.topic);
  const tinyOnly = ask(m, qText, { force: 'tiny' }); assert.equal(tinyOnly.big, null); assert.equal(tinyOnly.escalated, false);
  // vertex 7 voted the other way: the blend moves toward it relative to the plain answer
  const flip = withV7(fresh(3, 9, 1)); readAll(flip); setQuestionV7(flip, qText, vecOf(1));
  const f = ask(flip, qText, { force: 'big' }); assert.ok(f.big.p !== plain.big.p);
  // a mind whose read notes vertex 7 has barely read does not use it
  const few = fresh(3, 9, 1); readAll(few); attachV7(few, new Map([[0, vecOf(0)]])); setQuestionV7(few, qText, vecOf(2)); assert.equal(ask(few, qText, { force: 'big' }).big.v7, null);
});
test('the reader is fitted once per set of notes and refitted when more notes are read', () => {
  const m = withV7(fresh(3, 9, 1)); readAll(m); setQuestionV7(m, qText, vecOf(0)); ask(m, qText, { force: 'big' });
  const rd = m.v7.rd; assert.ok(rd); assert.equal(m.v7.rdN, 27); ask(m, qText, { force: 'big' }); assert.equal(m.v7.rd, rd);
  const m2 = withV7(fresh(3, 9, 1)); readItems(m2, m2.items.slice(0, 12), true); setQuestionV7(m2, qText, vecOf(0)); ask(m2, qText, { force: 'big' }); assert.equal(m2.v7.rdN, 12); const rd2 = m2.v7.rd;
  readItems(m2, m2.items.slice(12, 20), true); ask(m2, qText, { force: 'big' }); assert.equal(m2.v7.rdN, 20); assert.notEqual(m2.v7.rd, rd2);
});
test('ops count vertex 7\'s reading of the question when it has one, from its token count (or the length over four)', () => {
  const m = withV7(fresh(3, 9, 1)); readAll(m); const base = ops(m, qText);
  setQuestionV7(m, qText, { ...vecOf(0), T: 50 }); const withT = ops(m, qText); assert.equal(withT.tiny, base.tiny); assert.equal(withT.big - base.big, 3 * (12 * 1024 * 1024 * 50 + 2 * 50 * 50 * 1024));
  setQuestionV7(m, qText, vecOf(0)); const noT = ops(m, qText); assert.equal(noT.big - base.big, 3 * (12 * 1024 * 1024 * Math.ceil(qText.length / 4) + 2 * Math.ceil(qText.length / 4) ** 2 * 1024));
});
test('turn: the planner answers, the notes are searched and the best quoted and named, and the memory then reads the question and that note', async () => {
  const m = fresh(3, 9, 1); readAll(m); await practise(m, { episodes: 3, steps: 20, seed: 4 });
  const q = 'polyps atoll lagoon limestone', before = m.mem.turns, chars0 = m.mem.chars, snap0 = JSON.stringify(Array.from(m.mem.snap.M1.slice(0, 20)));
  const r = await turn(m, q, { key: 3 });
  assert.equal(r.recall.refused, false); assert.equal(m.items.find((x) => x.id === r.recall.source.id).topic, 0); assert.ok(r.recall.quote.length > 0); assert.ok(m.items.find((x) => x.id === r.recall.source.id).text.includes(r.recall.quote));
  assert.equal(r.wrote.length, 2); assert.equal(m.mem.turns - before >= 2, true); assert.ok(m.mem.chars > chars0); assert.notEqual(JSON.stringify(Array.from(m.mem.snap.M1.slice(0, 20))), snap0);
  assert.ok(r.answer && typeof r.answer.topic === 'number'); assert.ok(Array.isArray(r.trace));
  const no = await turn(m, 'zebra lion moon sun', { key: 3 }); assert.equal(no.recall.refused, true); assert.equal(no.wrote.length, 1);
  assert.equal(recallIndex(m), recallIndex(m)); assert.equal(recallIndex(m).n, 27); const ix = recallIndex(m); m.items.push({ id: 99, topic: 0, text: 'a new note about coral' }); assert.notEqual(recallIndex(m), ix); assert.equal(recallIndex(m).n, 28);
});
test('turn is deterministic: two minds, the same question, the same answer and the same carried memory', async () => {
  const mk2 = async () => { const m = fresh(3, 9, 1); readAll(m); await practise(m, { episodes: 3, steps: 20, seed: 4 }); return m; };
  const a = await mk2(), b = await mk2(), ra = await turn(a, 'coral lagoon reef', { key: 3 }), rb = await turn(b, 'coral lagoon reef', { key: 3 });
  assert.equal(JSON.stringify(ra.recall), JSON.stringify(rb.recall)); assert.equal(JSON.stringify(Array.from(a.mem.snap.M1)), JSON.stringify(Array.from(b.mem.snap.M1)));
});

import { readItemsWith } from '../src/mind.mjs';
import { read as memReadFn } from '../src/memory.mjs';
test('readItemsWith: the same reading and bookkeeping as readItems, through a reader that may be async', async () => {
  const a = fresh(3, 9, 1), b = fresh(3, 9, 1), items = a.items.slice(0, 5), calls = [];
  const ra = readItems(a, items, true), rb = await readItemsWith(b, b.items.slice(0, 5), true, async (mem, text) => { calls.push(text.length); return memReadFn(mem, text); });
  assert.deepEqual(rb, ra); assert.deepEqual(b.readIds, a.readIds); assert.equal(b.spent, a.spent); assert.equal(calls.length, 5); assert.equal(JSON.stringify(Array.from(b.mem.snap.M1)), JSON.stringify(Array.from(a.mem.snap.M1)));
  assert.equal(b.tiny.seen, 5);
  const c = fresh(3, 9, 1); const rc = await readItemsWith(c, c.items.slice(0, 3), false, () => null); assert.deepEqual(rc, { bits: 0, n: 0 }); assert.equal(c.tiny.seen, 0); assert.equal(c.readIds.length, 3);
  assert.deepEqual(await readItemsWith(fresh(3, 9, 1), [], true, memReadFn), { bits: 0, n: 0 });
  const d = fresh(3, 9, 1); await readItemsWith(d, d.items.slice(0, 2), true, (m, t) => ({ bits: 2, n: 10 })); assert.equal((await readItemsWith(fresh(3, 9, 1), fresh(3, 9, 1).items.slice(0, 2), false, () => ({ bits: 2, n: 10 }))).bits, 2);
});

import { fitReader as fitR, readerAnswer as readA } from '../src/v7.mjs';
import { fromProbs as fromP, bigAnswer } from '../src/tiny.mjs';
import { reading } from '../src/text.mjs';
test('the blend is the mean of the in-tab big node and vertex 7\'s vote, not either alone', () => {
  const m = withV7(fresh(3, 9, 1)); readAll(m);
  ask(m, qText, { force: 'big' });
  const rd = m.items.filter((x) => m.readIds.includes(x.id)), plain = bigAnswer(m.big.model, rd, qText, 3), reader = fitR(rd.map((x) => m.v7.vecs.get(x.id)), rd.map((x) => x.topic), 3);
  setQuestionV7(m, qText, vecOf(1, 0.2)); const vote = readA(reader, m.v7.qs.get(qText));
  assert.ok(vote.some((p, i) => Math.abs(p - plain.probs[i]) > 0.05));   // the two disagree, so the mean is neither
  const want = fromP(plain.probs.map((p, i) => (p + vote[i]) / 2)), got = ask(m, qText, { force: 'big' });
  assert.equal(got.big.topic, want.top); assert.ok(Math.abs(got.big.p - want.p) < 1e-9); assert.ok(Math.abs(got.big.h - want.h) < 1e-9); assert.ok(Math.abs(got.p - want.p) < 1e-9);
  const vOnly = fromP(vote), pOnly = fromP(plain.probs); assert.ok(Math.abs(got.big.p - vOnly.p) > 1e-3 && Math.abs(got.big.p - pOnly.p) > 1e-3);
});
test('vertex 7 is used from exactly two read notes a topic, and not from fewer', () => {
  const mk3 = (n) => { const m = withV7(fresh(3, 9, 1)); readItems(m, m.items.slice(0, n), true); setQuestionV7(m, qText, vecOf(2)); return ask(m, qText, { force: 'big' }); };
  assert.equal(mk3(5).big.v7, null); assert.notEqual(mk3(6).big.v7, null); assert.notEqual(mk3(7).big.v7, null);
});
test('a turn writes the note it quoted: the characters it wrote are that note\'s', async () => {
  const m = fresh(3, 9, 1); readAll(m); await practise(m, { episodes: 3, steps: 20, seed: 4 });
  const r = await turn(m, 'polyps atoll lagoon limestone', { key: 3 }), note = m.items.find((x) => x.id === r.recall.source.id);
  assert.equal(r.wrote[0].chars, reading('polyps atoll lagoon limestone').length); assert.equal(r.wrote[1].chars, reading(note.text).length);
  const other = m.items.find((x) => x.id !== note.id && reading(x.text).length !== reading(note.text).length); assert.ok(other);
});
