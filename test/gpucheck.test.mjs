import test from 'node:test';
import assert from 'node:assert/strict';
import { TOL, tokens, compare, choose } from '../src/gpucheck.mjs';
import { encode } from '../vendor/organs/live-weights/tasks.mjs';

test('TOL, and the tokens are the ids the memory reads: the reading form and a newline', () => {
  assert.equal(TOL, 2e-3); assert.deepEqual(tokens('Hello   world'), encode('Hello world\n')); assert.deepEqual(tokens('  a \n b '), encode('a b\n')); assert.equal(tokens('x').length, 2);
});
const st = (v) => ({ M1: Float32Array.of(v, 1), M2: Float32Array.of(2, v), S1: Float32Array.of(3, 3), S2: Float32Array.of(4, 4) });
test('compare: the largest difference of a loss and of any carried number, ok only when both are within the tolerance', () => {
  const a = { loss: [1, 2, 3], state: st(5) };
  const same = compare(a, { loss: [1, 2, 3], state: st(5) }); assert.deepEqual(same, { ok: true, loss: 0, state: 0 });
  const near = compare(a, { loss: [1, 2.001, 3], state: st(5.0015) }); assert.equal(near.ok, true); assert.ok(Math.abs(near.loss - 0.001) < 1e-9); assert.ok(Math.abs(near.state - 0.0015) < 1e-6);
  assert.equal(compare(a, { loss: [1, 2.003, 3], state: st(5) }).ok, false); assert.equal(compare(a, { loss: [1, 2, 3], state: st(5.003) }).ok, false);
  assert.equal(compare(a, { loss: [1, 2.003, 3], state: st(5) }, 0.01).ok, true); assert.equal(compare(a, { loss: [1, 2.002, 3], state: st(5) }, 0.002).ok, true);
  for (const f of ['M1', 'M2', 'S1', 'S2']) { const g = { loss: [1, 2, 3], state: st(5) }; g.state[f] = Float32Array.of(9, 9); assert.equal(compare(a, g).ok, false, f); }
  assert.equal(compare(a, { loss: [1, 2, 3], state: { ...st(5), M2: Float32Array.of(2) } }).ok, false);
  assert.equal(compare(a, { loss: [1, 2], state: st(5) }).ok, false); assert.equal(compare(a, { loss: [1, NaN, 3], state: st(5) }).ok, false); assert.equal(compare(a, { loss: [1, 2, 3], state: { ...st(5), S1: Float32Array.of(NaN, 3) } }).ok, false);
  assert.equal(compare(null, a).ok, false); assert.equal(compare(a, null).ok, false); assert.equal(compare({ loss: [], state: st(1) }, { loss: [], state: st(1) }).ok, false); assert.equal(compare({ state: st(1) }, a).ok, false); assert.equal(compare(a, { loss: [1, 2, 3] }).ok, false); assert.equal(compare({ loss: [1] }, { loss: [1] }).ok, false);
  assert.equal(compare(a, { loss: [1, 2, 3], state: { M1: null, M2: null, S1: null, S2: null } }).state, Infinity);
});
test('choose: the GPU only when it agrees and is faster', () => {
  assert.equal(choose({ ok: true }, { cpu: 100, gpu: 50 }), 'gpu'); assert.equal(choose({ ok: true }, { cpu: 100, gpu: 100 }), 'cpu'); assert.equal(choose({ ok: true }, { cpu: 100, gpu: 150 }), 'cpu');
  assert.equal(choose({ ok: false }, { cpu: 100, gpu: 50 }), 'cpu'); assert.equal(choose(null, { cpu: 100, gpu: 50 }), 'cpu'); assert.equal(choose({ ok: true }, null), 'cpu'); assert.equal(choose({ ok: true }, { cpu: 100 }), 'cpu'); assert.equal(choose({ ok: true }, { gpu: 1 }), 'cpu'); assert.equal(choose({ ok: true }, { cpu: NaN, gpu: 1 }), 'cpu'); assert.equal(choose({ ok: true }, { cpu: 1, gpu: -1 }), 'gpu');
});

test('compare: exactly at the tolerance is ok, and each half of the pair must be whole', () => {
  const a = { loss: [1, 2], state: st(5) };
  assert.equal(compare(a, { loss: [1, 2.5], state: st(5) }, 0.5).ok, true); assert.equal(compare(a, { loss: [1, 2], state: st(5.5) }, 0.5).ok, true); assert.equal(compare(a, { loss: [1, 2.5], state: st(5.5) }, 0.5).ok, true);
  assert.equal(compare(a, { loss: [1, 2.5], state: st(5) }, 0.25).ok, false); assert.equal(compare(a, { loss: [1, 2], state: st(5.5) }, 0.25).ok, false);
  assert.equal(compare({ loss: [1], state: null }, { loss: [1], state: st(5) }).ok, false); assert.equal(compare({ loss: [1], state: st(5) }, { state: st(5) }).ok, false); assert.equal(compare({ loss: [1], state: st(5) }, { loss: [], state: st(5) }).ok, false);
  assert.equal(compare({ loss: null, state: st(5) }, { loss: null, state: st(5) }).ok, false); assert.equal(compare({ loss: [1], state: st(5) }, { loss: [1], state: null }).ok, false);
  assert.equal(compare({ loss: [1, 2, 3], state: st(5) }, { loss: [1, 2], state: st(5) }).ok, false); assert.equal(compare({ loss: [], state: st(5) }, { loss: [1], state: st(5) }).ok, false);
});
