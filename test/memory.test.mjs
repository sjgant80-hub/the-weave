import test from 'node:test';
import assert from 'node:assert/strict';
import TTT from '../vendor/organs/live-weights/ttt.mjs';
import { newMemory, read, probe, familiarity, toJSON, fromJSON } from '../src/memory.mjs';
import { runner } from '../vendor/organs/live-weights/fused.mjs';
import { encode } from '../vendor/organs/live-weights/tasks.mjs';
import { enc } from '../src/codec.mjs';

const model = TTT.make('ttt', { V: 97, d: 8, h: 8, S: 2 }, 1);
const T1 = 'The reef grows slowly in warm shallow seas, and the polyps build it. ' + 'Coral reef coral reef coral reef. '.repeat(3);

test('newMemory accepts only a TTT model', () => {
  const m = newMemory(model);
  assert.equal(m.model, model); assert.equal(m.snap, null); assert.equal(m.chars, 0); assert.equal(m.turns, 0);
  assert.equal(newMemory(null), null);
  assert.equal(newMemory({ kind: 'frozen', cfg: model.cfg, P: model.P }), null);
  assert.equal(newMemory({ kind: 'ttt' }), null);
});
test('read carries the state: chars, turns, a snapshot, bits per character, and exact-match count', () => {
  const m = newMemory(model), r = read(m, T1);
  const text = T1.replace(/\s+/g, ' ').trim() + '\n';
  assert.equal(m.chars, text.length); assert.equal(m.turns, 1);
  assert.equal(r.n, text.length - 1);
  assert.ok(r.bits > 2 && r.bits < 12);
  assert.ok(Number.isInteger(r.right) && r.right >= 0 && r.right <= r.n);
  assert.ok(m.snap && m.snap.M1.length === 64 && m.snap.hist.length === 16);
  const r2 = read(m, 'More about the reef.');
  assert.equal(m.turns, 2); assert.equal(m.chars, text.length + 'More about the reef.'.length + 1); assert.equal(r2.n, 'More about the reef.'.length);
  assert.equal(read(m, ''), null); assert.equal(read(m, '   '), null); assert.equal(read(null, 'abc'), null);
  assert.equal(m.turns, 2);
});
test('reading is deterministic and the second turn starts from the first turn\'s state', () => {
  const a = newMemory(model), b = newMemory(model);
  read(a, T1); read(b, T1);
  assert.deepEqual(Array.from(a.snap.M1), Array.from(b.snap.M1));
  const ra = read(a, 'The reef again.'), rb = read(b, 'The reef again.'), cold = read(newMemory(model), 'The reef again.');
  assert.equal(ra.bits, rb.bits);
  assert.notEqual(ra.bits, cold.bits);
});
test('probe reads a copy: the memory is untouched, and the three modes differ', () => {
  const m = newMemory(model); read(m, T1);
  const before = JSON.stringify(toJSON(m));
  const c = probe(m, 'The reef again.', 'carried'), f = probe(m, 'The reef again.', 'fresh'), z = probe(m, 'The reef again.', 'frozen');
  assert.equal(JSON.stringify(toJSON(m)), before);
  assert.equal(c.n, 'The reef again.'.length);
  assert.ok(c.bits !== f.bits && f.bits !== z.bits && c.bits !== z.bits);
  assert.equal(f.bits, read(newMemory(model), 'The reef again.').bits);
  const emptyCarried = probe(newMemory(model), 'The reef again.', 'carried');
  assert.equal(emptyCarried.bits, f.bits);
  assert.equal(probe(m, 'x', 'nope'), null); assert.equal(probe(m, '', 'carried'), null); assert.equal(probe(null, 'abc', 'carried'), null);
});
test('familiarity is (fresh − carried) / fresh, and 0 for an empty memory', () => {
  const m = newMemory(model);
  assert.equal(familiarity(m, 'The reef again.'), 0);
  read(m, T1);
  const c = probe(m, 'The reef again.', 'carried').bits, f = probe(m, 'The reef again.', 'fresh').bits;
  assert.ok(Math.abs(familiarity(m, 'The reef again.') - (f - c) / f) < 1e-12);
  assert.equal(familiarity(m, ''), 0); assert.equal(familiarity(null, 'x'), 0);
});
test('toJSON / fromJSON carry the fast state exactly, and refuse a state that does not fit', () => {
  const m = newMemory(model); read(m, T1);
  const j = JSON.parse(JSON.stringify(toJSON(m))), back = fromJSON(model, j);
  assert.equal(back.chars, m.chars); assert.equal(back.turns, m.turns);
  for (const k of ['M1', 'M2', 'S1', 'S2', 'hist']) assert.equal(Buffer.compare(Buffer.from(back.snap[k].buffer), Buffer.from(m.snap[k].buffer)), 0);
  assert.deepEqual(Array.from(back.snap.recent), Array.from(m.snap.recent));
  assert.equal(back.snap.filled, m.snap.filled);
  assert.equal(read(back, 'Next.').bits, read(m, 'Next.').bits);
  const empty = fromJSON(model, JSON.parse(JSON.stringify(toJSON(newMemory(model)))));
  assert.equal(empty.snap, null);
  assert.equal(toJSON(null), null);
  assert.equal(fromJSON(model, null), null); assert.equal(fromJSON(null, j), null); assert.equal(fromJSON(model, 5), null);
  for (const k of ['M1', 'M2', 'S1', 'S2', 'hist']) { const bad = JSON.parse(JSON.stringify(j)); bad.snap[k] = 'AAAA'; assert.equal(fromJSON(model, bad), null); }
  const bad2 = JSON.parse(JSON.stringify(j)); bad2.snap.M1 = '!!!'; assert.equal(fromJSON(model, bad2), null);
});

test('read and probe score exactly what the fused kernel scores, character by character', () => {
  const model = TTT.make('ttt', { V: 97, d: 8, h: 8, S: 2 }, 1); model.P.hb.v[50] = 50;   // it now always guesses a capital R, so exactly the R after a space-free run is right
  const text = 'Reef Reef Reef; the reef grows.', ids = encode(text + '\n');
  const r = runner(model, { f32: true });
  let nats = 0, right = 0;
  for (let t = 0; t + 1 < ids.length; t++) {
    const lg = r.step(ids[t], true); let mx = Math.max(...lg), s = 0; for (const x of lg) s += Math.exp(x - mx);
    nats += Math.log(s) + mx - lg[ids[t + 1]];
    let b = 0; for (let j = 1; j < lg.length; j++) if (lg[j] > lg[b]) b = j;
    if (b === ids[t + 1]) right++;
  }
  const want = nats / (ids.length - 1) / Math.LN2, got = read(newMemory(model, 'gated'), text), p = probe(newMemory(model, 'gated'), text, 'fresh');
  assert.ok(Math.abs(got.bits - want) < 1e-12 && Math.abs(p.bits - want) < 1e-12);
  assert.equal(got.right, right); assert.equal(p.right, right);
  assert.equal(right, 2);
  // the fast engine (the default) scores the same text to within the tolerance the page holds it to, and the same characters right
  const fast = read(newMemory(model), text), fp = probe(newMemory(model), text, 'fresh');
  assert.ok(Math.abs(fast.bits - want) < 1e-4 && Math.abs(fp.bits - want) < 1e-4); assert.equal(fast.right, right); assert.equal(fp.right, right);
  assert.equal(newMemory(model).engine, 'fast'); assert.equal(newMemory(model, 'gated').engine, 'gated'); assert.equal(newMemory(model, 'other').engine, 'fast');
});
test('a one-character text is still a turn', () => {
  const m = newMemory(model);
  assert.equal(read(m, 'a').n, 1);
  assert.equal(probe(m, 'a', 'fresh').n, 1);
  assert.equal(probe(m, 'a', 'frozen').n, 1);
});
test('fromJSON refuses each carried array that is missing or the wrong size, and a missing snapshot is an empty memory', () => {
  const m = newMemory(model); read(m, T1);
  const j = JSON.parse(JSON.stringify(toJSON(m)));
  for (const k of ['M1', 'M2', 'S1', 'S2', 'hist']) {
    const wrong = JSON.parse(JSON.stringify(j)); wrong.snap[k] = enc(new Float32Array(3)); assert.equal(fromJSON(model, wrong), null, k);
    const gone = JSON.parse(JSON.stringify(j)); delete gone.snap[k]; assert.equal(fromJSON(model, gone), null, k);
  }
  const noRecent = JSON.parse(JSON.stringify(j)); delete noRecent.snap.recent; assert.equal(fromJSON(model, noRecent), null);
  const noSnap = fromJSON(model, { chars: 5.9, turns: 2.2 });
  assert.equal(noSnap.snap, null); assert.equal(noSnap.chars, 5); assert.equal(noSnap.turns, 2);
});
