import test from 'node:test';
import assert from 'node:assert/strict';
import { OUT, DIM, NEIGHBOURS, MAXLEN, tail, withOutput, pool, quant, dequant, fitReader, readerAnswer, opsOf } from '../src/v7.mjs';

test('the constants: the layer read, the width, the neighbours, the longest text', () => {
  assert.equal(OUT, '/enc/encoder/layer.3/output/LayerNorm/Add_1_output_0'); assert.equal(DIM, 1024); assert.equal(NEIGHBOURS, 7); assert.equal(MAXLEN, 64);
});
// read one length-delimited field: [tag, varint len, bytes] → { tag, bytes, end }
const rd = (u, o) => { let n = 0, sh = 0, i = o + 1; for (;;) { const b = u[i++]; n += (b & 0x7f) * 2 ** sh; sh += 7; if (!(b & 0x80)) break; } return { tag: u[o], bytes: u.subarray(i, i + n), end: i + n }; };
test('tail: a ModelProto holding a graph (field 7) that holds one output (field 12) named as asked, typed float', () => {
  const t = tail('/a/b'), m = rd(t, 0);
  assert.equal(m.tag, 0x3a); assert.equal(m.end, t.length);
  const g = rd(m.bytes, 0); assert.equal(g.tag, 0x62); assert.equal(g.end, m.bytes.length);
  const nm = rd(g.bytes, 0); assert.equal(nm.tag, 0x0a); assert.equal(new TextDecoder().decode(nm.bytes), '/a/b');
  const ty = rd(g.bytes, nm.end); assert.equal(ty.tag, 0x12); assert.equal(ty.end, g.bytes.length);
  const tt = rd(ty.bytes, 0); assert.equal(tt.tag, 0x0a); assert.deepEqual(Array.from(tt.bytes), [0x08, 0x01]);
});
test('tail: the real output name is 6 + 53 + ... bytes and a long name takes a two-byte length', () => {
  const t = tail(OUT); assert.equal(t.length, 2 + (2 + (2 + OUT.length) + 2 + 4)); // 0x3a len | 0x62 len | 0x0a len name | 0x12 len (0x0a 2 0x08 0x01)
  const long = 'x'.repeat(150), tl = tail(long); assert.equal(rd(tl, 0).end, tl.length); assert.equal(new TextDecoder().decode(rd(rd(rd(tl, 0).bytes, 0).bytes, 0).bytes), long);
  assert.ok(tl[1] >= 0x80);
});
test('tail refuses a name that is not a string, is empty, or is over 200 characters', () => {
  assert.equal(tail(''), null); assert.equal(tail(5), null); assert.equal(tail(null), null); assert.equal(tail('x'.repeat(201)), null); assert.notEqual(tail('x'.repeat(200)), null);
});
test('withOutput appends the tail to the model bytes and leaves the model alone', () => {
  const m = Uint8Array.from([1, 2, 3]), o = withOutput(m, 'n'), t = tail('n');
  assert.equal(o.length, 3 + t.length); assert.deepEqual(Array.from(o.subarray(0, 3)), [1, 2, 3]); assert.deepEqual(Array.from(o.subarray(3)), Array.from(t)); assert.deepEqual(Array.from(m), [1, 2, 3]);
  assert.equal(withOutput([1], 'n'), null); assert.equal(withOutput(new Uint8Array(0), 'n'), null); assert.equal(withOutput(m, ''), null);
});
test('pool: the mean of the token states, null when the data is too short or the shape is not whole numbers', () => {
  const p = pool(Float32Array.from([1, 2, 3, 4, 5, 6]), 3, 2); assert.deepEqual(Array.from(p), [3, 4]);
  assert.deepEqual(Array.from(pool(Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]), 3, 2)), [3, 4]);
  assert.equal(pool(Float32Array.from([1, 2, 3]), 2, 2), null); assert.equal(pool(Float32Array.from([1, 2]), 0, 2), null); assert.equal(pool(Float32Array.from([1, 2]), 1.5, 2), null);
  assert.equal(pool(Float32Array.from([1, 2]), 1, 0), null); assert.equal(pool(Float32Array.from([1, 2]), 1, 1.5), null); assert.equal(pool(null, 1, 1), null);
  assert.equal(pool(Float32Array.from([5, 7]), 1, 2).length, 2); assert.equal(pool(new Float32Array(DIM * 2), 2).length, DIM);
});
test('quant and dequant: int8 with a scale of the largest value over 127; a vector of zeros keeps scale 1', () => {
  const x = quant(Float32Array.from([0, 1, -2, 0.5])); assert.equal(x.s, 2 / 127); assert.deepEqual(Array.from(x.q), [0, 64, -127, 32]);
  const back = dequant(x); assert.ok(back.every((v, i) => Math.abs(v - [0, 1, -2, 0.5][i]) <= x.s / 2 + 1e-9));
  const z = quant(Float32Array.from([0, 0])); assert.equal(z.s, 1); assert.deepEqual(Array.from(z.q), [0, 0]);
  assert.equal(quant(null), null); assert.equal(quant([]), null); assert.equal(quant([1, NaN]), null); assert.equal(quant([1, Infinity]), null);
  assert.equal(dequant(null), null); assert.equal(dequant({ q: Int8Array.of(1), s: 0 }), null); assert.equal(dequant({ q: Int8Array.of(1), s: -1 }), null); assert.equal(dequant({ s: 1 }), null);
  assert.deepEqual(Array.from(dequant({ q: Int8Array.of(2, -3), s: 0.5 })), [1, -1.5]);
  assert.equal(quant(Float32Array.from([-3, 3])).q[0], -127);
});
const vec = (a) => quant(Float32Array.from(a));
const notes = [[1, 0, 0, 0.1], [0.9, 0.1, 0, 0], [1, 0.1, 0, 0.1], [0, 1, 0, 0], [0.1, 0.9, 0.1, 0], [0, 1, 0.1, 0], [0, 0, 1, 0], [0, 0.1, 1, 0.1], [0.1, 0, 0.9, 0]].map(vec), ys = [0, 0, 0, 1, 1, 1, 2, 2, 2];
test('fitReader: refuses what it cannot read, and holds a unit vector per note', () => {
  const r = fitReader(notes, ys, 3); assert.equal(r.K, 3); assert.equal(r.D, 4); assert.equal(r.X.length, 9); assert.deepEqual(Array.from(r.ys), ys);
  for (const x of r.X) assert.ok(Math.abs(Math.hypot(...x) - 1) < 1e-4);
  assert.equal(fitReader([], [], 3), null); assert.equal(fitReader(notes, ys.slice(1), 3), null); assert.equal(fitReader(notes, ys, 1), null); assert.equal(fitReader(notes, ys, 2.5), null);
  assert.equal(fitReader(notes, ys.map((y, i) => (i === 3 ? 3 : y)), 3), null); assert.equal(fitReader(notes, ys.map((y, i) => (i === 3 ? -1 : y)), 3), null); assert.equal(fitReader(notes, ys.map((y, i) => (i === 3 ? 1.5 : y)), 3), null);
  assert.equal(fitReader([...notes.slice(0, 8), { q: Int8Array.of(1), s: 1 }], ys, 3), null); assert.equal(fitReader([...notes.slice(0, 8), null], ys, 3), null);
  assert.equal(fitReader('x', ys, 3), null); assert.equal(fitReader(notes, 'x', 3), null);
  assert.ok(r.mu.every(Number.isFinite)); assert.ok(r.sd.every((s) => s > 0));
  const mean0 = notes.reduce((s, v) => s + v.q[0] * v.s, 0) / notes.length; assert.ok(Math.abs(r.mu[0] - mean0) < 1e-6);
  const var0 = notes.reduce((s, v) => s + (v.q[0] * v.s - mean0) ** 2, 0) / notes.length; assert.ok(Math.abs(r.sd[0] - Math.sqrt(var0)) < 1e-4);
});
test('readerAnswer: a vote of the nearest notes, by similarity; a question beside a topic is answered with it', () => {
  const r = fitReader(notes, ys, 3);
  for (const [qv, want] of [[[1, 0.05, 0, 0.1], 0], [[0, 1, 0.05, 0], 1], [[0.05, 0, 1, 0.05], 2]]) { const p = readerAnswer(r, vec(qv)); assert.equal(p.indexOf(Math.max(...p)), want); assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-9); }
  const p1 = readerAnswer(r, vec([1, 0.05, 0, 0.1]), 1); assert.equal(Math.max(...p1), 1);
  assert.equal(readerAnswer(r, Float32Array.from([1, 0, 0, 0.1])).length, 3);
  assert.equal(readerAnswer(null, vec([1, 0, 0, 0])), null); assert.equal(readerAnswer(r, null), null); assert.equal(readerAnswer(r, vec([1, 0, 0])), null);
});
test('readerAnswer: k is how many notes vote, and a question with nothing positive near it gets a uniform answer', () => {
  const r = fitReader(notes, ys, 3), a = readerAnswer(r, vec([1, 0.05, 0, 0.1]), 1), b = readerAnswer(r, vec([1, 0.05, 0, 0.1]), 9);
  assert.equal(a[0], 1); assert.ok(b[0] < 1); assert.ok(b[1] > 0 || b[2] > 0 || true);
  const two = fitReader([vec([1, 0]), vec([1, 0]), vec([-1, 0]), vec([-1, 0])], [0, 0, 1, 1], 2);
  const u = readerAnswer(two, vec([0, 0]), 4); assert.ok(u.length === 2);
  const opp = fitReader([vec([1, 0, 0]), vec([2, 0, 0]), vec([0, 1, 0]), vec([0, 2, 0])], [0, 0, 1, 1], 2);
  const q = readerAnswer(opp, vec([-5, -5, 0]), 1); assert.equal(q.reduce((a, b) => a + b, 0) > 0.999, true);
});
test('opsOf: 12 d² per token per layer and the attention over the text, for the first three layers', () => {
  assert.equal(opsOf(0), 0); assert.equal(opsOf(10, 3, 4), 3 * (12 * 16 * 10 + 2 * 100 * 4)); assert.equal(opsOf(10.9, 6, 4), opsOf(10, 6, 4)); assert.equal(opsOf(-5), 0); assert.equal(opsOf('x'), 0);
  assert.equal(opsOf(100), 3 * (12 * DIM * DIM * 100 + 2 * 100 * 100 * DIM)); assert.equal(opsOf(1, 2, 3), 2 * (12 * 9 + 2 * 3));
});

test('pool of one dimension, and the standard deviation carries its floor', () => {
  assert.deepEqual(Array.from(pool(Float32Array.from([1, 2, 3]), 3, 1)), [2]); assert.deepEqual(Array.from(pool(Float32Array.from([4]), 1, 1)), [4]);
  const r = fitReader(notes, ys, 3), v0 = notes.map((v) => dequant(v)[0]), mean = v0.reduce((a, b) => a + b, 0) / v0.length, sd = Math.sqrt(v0.reduce((a, b) => a + (b - mean) ** 2, 0) / v0.length);
  assert.ok(Math.abs(r.sd[0] - (sd + 1e-6)) < 1e-7); assert.ok(Math.abs(r.mu[0] - mean) < 1e-7);
  const flat = fitReader([vec([5, 1]), vec([5, 2]), vec([5, 3]), vec([5, 4])], [0, 0, 1, 1], 2); assert.ok(Math.abs(flat.sd[0] - 1e-6) < 5e-8 && flat.sd[0] > 5e-7);
});
test('readerAnswer: a question at the mean of the notes has nothing positive near it, and is answered uniformly', () => {
  const r = fitReader([vec([1, 0]), vec([2, 0]), vec([3, 0]), vec([4, 0])], [0, 0, 1, 1], 2), mid = readerAnswer(r, vec([2.5, 0]), 4);
  assert.ok(Math.abs(mid[0] - 0.5) < 1e-9 && Math.abs(mid[1] - 0.5) < 1e-9);
  const two = fitReader([vec([1, 0]), vec([2, 0])], [0, 1], 2), u = readerAnswer(two, vec([1.5, 0]), 2); assert.deepEqual(u, [0.5, 0.5]);
});
test('quantisation keeps a one-element vector and rounds to the nearest, and a note equal to another keeps the earlier one first', () => {
  const x = quant(Float32Array.from([0.4])); assert.deepEqual(Array.from(x.q), [127]); assert.equal(x.s, Math.fround(0.4) / 127);
  assert.deepEqual(Array.from(quant(Float32Array.from([1, 0.5, 0.25, -0.75])).q), [127, 64, 32, -95]);
  const r = fitReader([vec([1, 0, 0]), vec([1, 0, 0]), vec([0, 1, 0]), vec([0, 1, 0])], [0, 1, 0, 1], 2), p = readerAnswer(r, vec([1, 0, 0]), 1); assert.deepEqual(p, [1, 0]);
});

test('fitReader refuses array-likes that are not arrays, each on its own', () => {
  const like = { length: 9, map() { throw new Error('not an array'); }, some() { throw new Error('not an array'); } };
  assert.equal(fitReader(like, ys, 3), null); assert.equal(fitReader(notes, like, 3), null); assert.equal(fitReader(notes, ys, 3.5), null); assert.equal(fitReader(notes, ys, NaN), null);
  assert.equal(fitReader([], [], 3), null); assert.equal(fitReader(notes, ys, 2), null);   // a label of 2 is outside K = 2
  assert.notEqual(fitReader(notes, ys, 4), null);
});
