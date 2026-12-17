import test from 'node:test';
import assert from 'node:assert/strict';
import { enc, dec } from '../src/codec.mjs';

test('enc is the base64 of the array bytes, for every typed array', () => {
  assert.equal(enc(Uint8Array.from([104, 105])), 'aGk=');
  assert.equal(enc(new Uint8Array(0)), '');
  assert.equal(enc(new Float32Array([1])), 'AACAPw==');
  assert.equal(enc(new Float64Array([1])), 'AAAAAAAA8D8=');
  const view = new Float32Array([5, 1, 2]).subarray(1);
  assert.equal(enc(view), enc(new Float32Array([1, 2])));
});
test('dec reads the bytes back as the typed array asked for, exactly', () => {
  assert.deepEqual(Array.from(dec('aGk=', Uint8Array)), [104, 105]);
  assert.deepEqual(Array.from(dec('AACAPw==', Float32Array)), [1]);
  const a = Float64Array.from([Math.PI, -0, 1e-300, NaN]);
  const b = dec(enc(a), Float64Array);
  assert.ok(b instanceof Float64Array);
  assert.equal(Buffer.compare(Buffer.from(a.buffer), Buffer.from(b.buffer)), 0);
});
test('a long array round-trips across the encoding chunks', () => {
  const a = Uint8Array.from({ length: 20000 }, (_, i) => (i * 7 + 3) & 255);
  assert.deepEqual(dec(enc(a), Uint8Array), a);
  const exactlyOne = new Uint8Array(0x2000).fill(7), justOver = new Uint8Array(0x2000 + 1).fill(9);
  assert.deepEqual(dec(enc(exactlyOne), Uint8Array), exactlyOne);
  assert.deepEqual(dec(enc(justOver), Uint8Array), justOver);
});
test('bad input is refused with null, never thrown', () => {
  assert.equal(enc('text'), null);
  assert.equal(enc(null), null);
  assert.equal(enc([1, 2]), null);
  assert.equal(dec('AAAA', Float32Array), null);       // 3 bytes is not a whole float32
  assert.equal(dec('!!!', Uint8Array), null);
  assert.equal(dec(5, Uint8Array), null);
  assert.equal(dec('AAAA', null), null);
  assert.equal(dec('AAAA', Array), null);
  assert.equal(dec('', Float64Array).length, 0);
});
