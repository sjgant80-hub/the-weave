import { test } from 'node:test';
import assert from 'node:assert/strict';
import K, { CLAIMS, verdicts, receipts, value, holds } from '../src/claims.mjs';

// a run in which every claim passes with room to spare; every number is dyadic so a bar can be hit exactly
const FIX = () => ({
  u1: { last: { carried: 3, frozen: 5, reset: 3.25 }, aheadShare: 1, recall: { n: 280, carried: 3.5, frozen: 5, reset: 3.75 } },
  u2: { n: 200, escalated: 50, tinyAcc: 0.5, bigAcc: 0.75, gateAcc: 0.625, randomAcc: 0.5, tinyOnSettled: 0.75, tinyOnEscalated: 0.25, opsGate: 100, opsBig: 800, opsTiny: 10, tinyBytes: 16000, bigBytes: 130000 },
  u3: { n: 60, coldReads: 1, coldRightGroup: 0.5, warmAnswers: 1, plannedAcc: 0.5, randomAcc: 0.25, meanSpent: 1000, readAllChars: 160000, readAllAcc: 0.75 },
  u4: { answersSame: 1, bigSame: 1, memorySame: true, tinySame: true, tamperRefused: true, runnerSame: 1, bytes: 1000 },
  u5: { calls: 0, actions: 12 },
  u6: { messages: 400, lossless: 1, ratioGrown: 8, ratioPlain: 4, bytesPerMessage: 2, englishBytes: 20 },
  u7: { n: 200, r1: 0.25, r5: 0.5, chance: 0.0078125, ownAcc: 0.5, viaRotationAcc: 0.5, unrotatedAcc: 0.125 },
});
const get = (o, p) => p.split('.').reduce((x, k) => x[k], o);
const set = (o, p, v) => { const ks = p.split('.'), last = ks.pop(); ks.reduce((x, k) => x[k], o)[last] = v; return o; };
const EPS = 2 ** -10;
// two checks that share a field cannot both sit on their bar in one run: the other one is moved out of the way first
const PATCH = { 'U1:0': (r) => set(r, 'u1.last.reset', 100), 'U1:1': (r) => set(r, 'u1.last.frozen', 100), 'U6:1': (r) => set(r, 'u6.ratioPlain', 2) };

test('the fixture passes every claim, and every claim has an id, a name, a bar in words and checks', () => {
  const vs = verdicts(FIX());
  assert.deepEqual(vs.map((v) => v.id), ['U1', 'U1R', 'U2', 'U3', 'U4', 'U5', 'U6', 'U7']);
  for (const v of vs) assert.equal(v.pass, true, `${v.id}: ${v.result}`);
  for (const c of CLAIMS) { assert.ok(c.name.length > 8 && c.bar.length > 40 && c.checks.length >= 2); assert.ok(['u1', 'u2', 'u3', 'u4', 'u5', 'u6', 'u7'].includes(c.run)); }
  assert.equal(new Set(CLAIMS.map((c) => c.id)).size, CLAIMS.length);
});
test('with no run every claim is pending: never passed, never failed, by default', () => {
  for (const bad of [null, undefined, 7, 'x', {}, [], { u2: null }]) { assert.deepEqual(verdicts(bad).map((v) => v.pass), CLAIMS.map(() => null), JSON.stringify(bad)); for (const v of verdicts(bad)) assert.equal(v.result, 'the run has not been made'); }
  assert.deepEqual(receipts(null), []); assert.deepEqual(receipts(7), []); assert.deepEqual(receipts({}), []);
  const half = FIX(); delete half.u5; delete half.u3;
  assert.deepEqual(verdicts(half).map((v) => [v.id, v.pass]), [['U1', true], ['U1R', true], ['U2', true], ['U3', null], ['U4', true], ['U5', null], ['U6', true], ['U7', true]]);
  assert.equal(receipts(half).length, 5);
});
// every check of every claim: exactly at its bar passes, one step beyond fails, and only that claim moves
for (const c of CLAIMS) {
  c.checks.forEach((k, i) => {
    test(`${c.id} check ${i + 1}: ${k.a}${k.b ? ' vs ' + k.b : ''} ${k.op} ${k.bar}`, () => {
      const put = (t) => { const r = FIX(); if (PATCH[`${c.id}:${i}`]) PATCH[`${c.id}:${i}`](r); const base = k.b ? get(r, k.b) : 0; set(r, k.a, k.f === 'abs' ? t : k.f === 'diff' ? base + t : base * t); return r; };
      const verdictOf = (r) => verdicts(r).find((v) => v.id === c.id).pass;
      assert.equal(verdictOf(put(k.bar)), true, 'at the bar');
      if (k.op === '>=') { assert.equal(verdictOf(put(k.bar - EPS)), false, 'just under'); assert.equal(verdictOf(put(k.bar + EPS)), true); }
      if (k.op === '<=') { assert.equal(verdictOf(put(k.bar + EPS)), false, 'just over'); assert.equal(verdictOf(put(k.bar - EPS)), true); }
      if (k.op === '===') { assert.equal(verdictOf(put(k.bar + EPS)), false); assert.equal(verdictOf(put(k.bar - EPS)), false); }
      const fail = verdicts(put(k.bar + (k.op === '<=' ? EPS : -EPS)));
      for (const v of fail) if (v.id !== c.id && !(CLAIMS.find((x) => x.id === v.id).run === c.run)) assert.equal(v.pass, true, `${v.id} should not move`);
    });
  });
}
test('a missing or non-numeric field fails its claim (it is not pending, the run is there)', () => {
  const r = FIX(); delete r.u2.gateAcc;
  assert.equal(verdicts(r).find((v) => v.id === 'U2').pass, false);
  assert.match(verdicts(r).find((v) => v.id === 'U2').result, /missing/);
  const s = FIX(); s.u6.lossless = 'yes'; assert.equal(verdicts(s).find((v) => v.id === 'U6').pass, false);
  const t = FIX(); t.u4.runnerSame = undefined; assert.equal(verdicts(t).find((v) => v.id === 'U4').pass, false);
  const z = FIX(); z.u2.opsBig = 0; assert.equal(verdicts(z).find((v) => v.id === 'U2').pass, false);
});
test('value and holds', () => {
  const run = { a: 6, b: 3, t: true, f: false, s: 'x' };
  assert.equal(value(run, { a: 'a', f: 'abs' }), 6); assert.equal(value(run, { a: 'a', b: 'b', f: 'diff' }), 3); assert.equal(value(run, { a: 'a', b: 'b', f: 'ratio' }), 2);
  assert.equal(value(run, { a: 't', f: 'abs' }), 1); assert.equal(value(run, { a: 'f', f: 'abs' }), 0);
  assert.ok(Number.isNaN(value(run, { a: 'a', b: 'zz', f: 'diff' }))); assert.ok(Number.isNaN(value(run, { a: 'zz', b: 'b', f: 'ratio' }))); assert.ok(Number.isNaN(value(run, { a: 'a', b: 'b', f: 'what' })));
  assert.ok(Number.isNaN(value({ a: '6', b: 3 }, { a: 'a', b: 'b', f: 'diff' }))); assert.ok(Number.isNaN(value({ a: 6, b: '3' }, { a: 'a', b: 'b', f: 'ratio' })));
  assert.equal(value(null, { a: 'a', f: 'abs' }), undefined);
  assert.equal(value({ a: { b: { c: 4 } } }, { a: 'a.b.c', f: 'abs' }), 4); assert.equal(value({ a: null }, { a: 'a.b', f: 'abs' }), undefined);
  assert.equal(holds(5, '>=', 5), true); assert.equal(holds(4.99, '>=', 5), false); assert.equal(holds(5, '<=', 5), true); assert.equal(holds(5.01, '<=', 5), false);
  assert.equal(holds(1, '===', 1), true); assert.equal(holds(2, '===', 1), false); assert.equal(holds(1, '??', 1), false);
  assert.equal(holds(NaN, '>=', 0), false); assert.equal(holds('5', '>=', 0), false); assert.equal(holds(undefined, '<=', 9), false); assert.equal(holds(Infinity, '>=', 0), false);
});
test('receipts are the page numbers, each from the run', () => {
  const rc = receipts(FIX());
  assert.deepEqual(rc.map((r) => [r.was, r.now]), [['5.00', '3.00'], ['50%', '63%'], ['160k', '1k'], ['saved', 'identical'], ['12', '0'], ['20.00 B', '2.00 B'], ['1%', '25%']]);
  assert.match(rc[1].label, /25%/); assert.match(rc[2].label, /50%.*25%/);
  const noLast = FIX(); delete noLast.u1.last; assert.equal(receipts(noLast).length, 6);
  assert.equal(K.verdicts, verdicts);
});
