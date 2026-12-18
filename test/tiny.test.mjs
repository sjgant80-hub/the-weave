import test from 'node:test';
import assert from 'node:assert/strict';
import { D, H, lcg, feats, newTiny, fitRows, rowsOf, tinyModel, answer, fitHidden, neighbours, vote, bigAnswer } from '../src/tiny.mjs';

const A = ['the coral reef grows slowly from limestone and polyps', 'reef atoll lagoon coral island subsidence', 'polyps build the coral atoll in warm seas', 'a barrier reef encircles the island lagoon'];
const B = ['the court heard the contract dispute and the verdict', 'a verdict was entered against the defendant in court', 'the judge ruled the contract void in court', 'defendant and plaintiff argued the contract'];
const items = [...A.map((text, i) => ({ id: i, text, topic: 0 })), ...B.map((text, i) => ({ id: 4 + i, text, topic: 1 }))];

test('lcg is deterministic, in [0, 1), and seed-dependent', () => {
  const a = lcg(5), b = lcg(5), c = lcg(6);
  const xs = Array.from({ length: 50 }, () => a()), ys = Array.from({ length: 50 }, () => b());
  assert.deepEqual(xs, ys);
  assert.ok(xs.every((x) => x >= 0 && x < 1));
  assert.notEqual(c(), xs[0]);
  assert.equal(lcg(0)(), (1013904223 >>> 0) / 4294967296);
});
test('feats hashes text to sorted buckets below D and tolerates anything', () => {
  const f = feats('the coral reef');
  assert.ok(f.length > 3 && f.every((i) => Number.isInteger(i) && i >= 0 && i < D));
  assert.deepEqual(f, f.slice().sort((x, y) => x - y));
  assert.deepEqual(feats(null), feats(''));
  assert.deepEqual(feats('coral'), feats('coral'));
  assert.notDeepEqual(feats('coral reef'), feats('court verdict'));
});
test('newTiny refuses a bad topic count and starts empty', () => {
  for (const k of [1, 0, 256, -3, 2.5, NaN, null]) assert.equal(newTiny(k), null);
  const t = newTiny(3);
  assert.equal(t.K, 3); assert.equal(t.D, D); assert.equal(t.seen, 0);
  assert.equal(t.W.length, 3 * D); assert.ok(t.W.every((x) => x === 0)); assert.ok(t.G.every((x) => x === 1e-8)); assert.equal(t.b.length, 3); assert.equal(t.Gb.length, 3);
  assert.ok(newTiny(255)); assert.ok(newTiny(2));
});
test('fitRows trains: the right topic gets the probability, deterministically, and counts what it saw', () => {
  const s1 = fitRows(newTiny(2), rowsOf(items), 6, 3), s2 = fitRows(newTiny(2), rowsOf(items), 6, 3);
  assert.equal(s1.seen, 8);
  assert.deepEqual(Array.from(s1.W), Array.from(s2.W));
  const m = tinyModel(s1).model;
  for (const it of items) assert.equal(answer(m, it.text).top, it.topic);
  assert.equal(answer(m, 'coral polyps atoll').top, 0);
  assert.equal(answer(m, 'the defendant in court').top, 1);
  assert.ok(answer(m, 'coral polyps atoll').p > 0.8);
  const s3 = fitRows(newTiny(2), rowsOf(items), 6, 4);
  assert.notDeepEqual(Array.from(s3.W), Array.from(s1.W));
  assert.equal(fitRows(null, [], 1, 1), null);
  assert.equal(fitRows(newTiny(2), 'x', 1, 1), null);
  assert.equal(fitRows(newTiny(2), [], 0, 1), null);
});
test('fitRows clips every weight to ±8, applies the L2 pull and keeps the AdaGrad state', () => {
  const rows = [{ idx: [1, 2, 3], y: 0 }];
  const s = fitRows(newTiny(2), rows, 400, 1);
  assert.ok(Math.max(...s.W) <= 8 && Math.min(...s.W) >= -8);
  assert.ok(s.G[1] > 1e-8 && s.Gb[0] > 1e-8);
  assert.equal(s.W[0 * D + 4], 0);
  const one = fitRows(newTiny(3), [{ idx: [7], y: 2 }], 1, 1);
  assert.ok(one.W[2 * D + 7] > 0 && one.W[0 * D + 7] < 0 && one.W[1 * D + 7] < 0);
  assert.ok(Math.abs(one.W[2 * D + 7] - 0.25 * (2 / 3) / Math.sqrt(1e-8 + (2 / 3) ** 2 + 0)) < 1e-6 || one.W[2 * D + 7] > 0.2);
  assert.ok(one.b[2] > 0 && one.b[0] < 0);
});
test('tinyModel is the packed int8 femto and nothing else; null for a broken state', () => {
  const s = fitRows(newTiny(2), rowsOf(items), 2, 1), t = tinyModel(s);
  assert.equal(t.bytes.length, 11 + 2 + 2 * D);
  assert.equal(t.model.K, 2); assert.equal(t.model.D, D);
  assert.equal(tinyModel(null), null);
  assert.equal(tinyModel({ K: 2, D: 4, W: new Float64Array(3), b: new Float64Array(2) }), null);
});
test('answer returns probs that sum to 1, the top, its probability, the margin and the normalised entropy', () => {
  const s = fitRows(newTiny(2), rowsOf(items), 4, 1), a = answer(tinyModel(s).model, 'coral reef polyps');
  assert.ok(Math.abs(a.probs.reduce((x, y) => x + y, 0) - 1) < 1e-9);
  assert.equal(a.top, a.probs.indexOf(Math.max(...a.probs)));
  assert.equal(a.p, a.probs[a.top]);
  assert.ok(Math.abs(a.margin - (a.p - Math.min(...a.probs))) < 1e-12);
  assert.ok(a.h >= 0 && a.h <= 1);
  const blank = answer(tinyModel(newTiny(2)).model, 'x');
  assert.ok(Math.abs(blank.h - 1) < 1e-12);
  assert.equal(answer(null, 'x'), null);
});
test('fitHidden builds the hidden-layer femto (FMT2) and it answers', () => {
  const big = fitHidden(rowsOf(items), 2, 5);
  assert.equal(big.bytes.length, 17 + H + D * H + 2 + 2 * H);
  assert.equal(big.model.H, H);
  let right = 0; for (const it of items) if (answer(big.model, it.text).top === it.topic) right++;
  assert.ok(right >= 7);
  assert.deepEqual(Array.from(fitHidden(rowsOf(items), 2, 5).bytes), Array.from(big.bytes));
  assert.notDeepEqual(Array.from(fitHidden(rowsOf(items), 2, 6).bytes), Array.from(big.bytes));
  assert.equal(fitHidden([], 2, 1), null); assert.equal(fitHidden(null, 2, 1), null); assert.equal(fitHidden('x', 2, 1), null); assert.equal(fitHidden(rowsOf(items), '2', 1), null); assert.equal(fitHidden(rowsOf(items), NaN, 1), null); assert.equal(fitHidden(rowsOf(items), 1, 1), null); assert.equal(fitHidden(rowsOf(items), 2.5, 1), null);
});
test('neighbours ranks read items by cosine over buckets, ties by id, and ignores a text with no buckets', () => {
  const nn = neighbours(items, 'coral reef polyps', 3);
  assert.equal(nn.length, 3);
  assert.ok(nn.every((x) => x.item.topic === 0));
  assert.ok(nn[0].sim >= nn[1].sim && nn[1].sim >= nn[2].sim);
  assert.equal(neighbours(items, '', 3).length, 0);
  assert.equal(neighbours(null, 'coral', 3).length, 0);
  assert.equal(neighbours([], 'coral', 3).length, 0);
  assert.equal(neighbours(items, 'coral reef', 1).length, 1);
  const dup = [{ id: 9, text: 'alpha beta gamma delta', topic: 0 }, { id: 3, text: 'alpha beta gamma delta', topic: 1 }];
  assert.deepEqual(neighbours(dup, 'alpha beta gamma delta', 2).map((x) => x.item.id), [3, 9]);
  const f = feats('coral reef'), q = new Set(f), it = items[0], fi = feats(it.text), hit = fi.filter((i) => q.has(i)).length;
  assert.ok(Math.abs(neighbours([{ ...it }], 'coral reef', 1)[0].sim - hit / Math.sqrt(fi.length * q.size)) < 1e-12);
});
test('vote is similarity-weighted and uniform when nothing matches', () => {
  const v = vote(items, 'coral polyps atoll lagoon', 2, 3);
  assert.ok(v[0] > 0.9 && Math.abs(v[0] + v[1] - 1) < 1e-12);
  assert.deepEqual(vote([], 'coral', 3, 3), [1 / 3, 1 / 3, 1 / 3]);
  assert.deepEqual(vote(items, '', 2, 3), [0.5, 0.5]);
  const mix = vote([{ id: 0, text: 'alpha beta gamma delta epsilon', topic: 0 }, { id: 1, text: 'alpha beta gamma delta zeta', topic: 1 }], 'alpha beta gamma delta epsilon', 2, 2);
  assert.ok(mix[0] > mix[1] && mix[1] > 0);
});
test('bigAnswer averages the hidden femto with the vote, and falls back to the vote alone', () => {
  const big = fitHidden(rowsOf(items), 2, 5), a = bigAnswer(big.model, items, 'the defendant and the contract in court', 2);
  assert.equal(a.top, 1);
  assert.ok(Math.abs(a.probs[0] + a.probs[1] - 1) < 1e-9);
  assert.equal(a.p, a.probs[a.top]);
  assert.ok(Math.abs(a.margin - (a.p - Math.min(...a.probs))) < 1e-12);
  const v = vote(items, 'coral atoll', 2, 7), only = bigAnswer(null, items, 'coral atoll', 2);
  assert.deepEqual(only.probs, v);
  const h = answer(big.model, 'coral atoll').probs, both = bigAnswer(big.model, items, 'coral atoll', 2);
  assert.ok(Math.abs(both.probs[0] - (h[0] + v[0]) / 2) < 1e-12);
});

// ---- pins: the exact arithmetic of the training loops, from a fixed seed (a changed constant or comparison moves these) ----
const abs = (a) => Array.from(a).reduce((x, y) => x + Math.abs(y), 0), sum = (a) => Array.from(a).reduce((x, y) => x + y, 0);
const near = (x, y) => assert.ok(Math.abs(x - y) <= 1e-9 * Math.max(1, Math.abs(y)), `${x} vs ${y}`);
const fnv = (bytes) => Array.from(bytes).reduce((h, b) => (Math.imul(h ^ b, 16777619) >>> 0), 2166136261);
test('fitRows arithmetic is pinned', () => {
  const s = fitRows(newTiny(2), rowsOf(items), 6, 3);
  near(abs(s.W), 134.3322462651283); near(sum(s.G), 195.57410076644464); near(abs(s.b), 0.09898228877387122); near(sum(s.Gb), 2.4943953381951207);
  const s2 = fitRows(newTiny(3), [{ idx: [1, 2, 3], y: 2 }, { idx: [2, 5], y: 0 }, { idx: [7], y: 1 }], 40, 9);
  near(abs(s2.W), 17.029454695715003); near(sum(s2.G), 13.15897547891028); near(abs(s2.b), 1.1706587442230183);
});
test('fitRows clips a weight pushed past ±8 back to exactly ±8', () => {
  const up = newTiny(2); up.W[1] = 100;
  fitRows(up, [{ idx: [1], y: 0 }], 1, 1);
  assert.equal(up.W[1], 8);
  const down = newTiny(2); down.W[1] = -100;
  fitRows(down, [{ idx: [1], y: 1 }], 1, 1);
  assert.equal(down.W[1], -8);
  const inside = newTiny(2); inside.W[1] = 7.9;
  fitRows(inside, [{ idx: [1], y: 1 }], 1, 1);
  assert.ok(inside.W[1] < 7.9 && inside.W[1] > 7);
});
test('fitHidden arithmetic is pinned', () => {
  assert.equal(fnv(fitHidden(rowsOf(items), 2, 5).bytes), 2615725015);
  assert.equal(fnv(fitHidden([{ idx: [], y: 1 }, { idx: [1, 2], y: 0 }, { idx: [], y: 1 }], 2, 3).bytes), 3408648149);   // a note with no active bucket leaves a hidden unit at exactly 0
  assert.equal(fnv(fitHidden([{ idx: [1, 2, 3], y: 2 }, { idx: [2, 5], y: 0 }, { idx: [7], y: 1 }], 3, 4).bytes), 1553591319);
});

import { fromProbs, blend, bigAnswer as bigAns } from '../src/tiny.mjs';
test('fromProbs: top, its probability, the margin to the second, the entropy; null unless a distribution of two or more', () => {
  const a = fromProbs([0.2, 0.5, 0.3]); assert.equal(a.top, 1); assert.equal(a.p, 0.5); assert.ok(Math.abs(a.margin - 0.2) < 1e-12); assert.ok(a.h > 0 && a.h < 1); assert.deepEqual(a.probs, [0.2, 0.5, 0.3]);
  assert.equal(fromProbs([0.5, 0.5]).h, 1); assert.ok(fromProbs([1, 0]).h === 0 || Object.is(fromProbs([1, 0]).h, -0)); assert.equal(fromProbs([0.5, 0.5]).top, 0);
  assert.equal(fromProbs([1]), null); assert.equal(fromProbs([]), null); assert.equal(fromProbs(null), null); assert.equal(fromProbs('ab'), null);
});
test('blend: the mean of two answers\' distributions, null when either is missing or they differ in length', () => {
  const b = blend(fromProbs([0.8, 0.2, 0]), fromProbs([0, 0.4, 0.6])); assert.ok([0.4, 0.3, 0.3].every((x, i) => Math.abs(b.probs[i] - x) < 1e-12)); assert.equal(b.top, 0);
  assert.equal(blend(fromProbs([0.9, 0.1]), fromProbs([0.1, 0.9])).top, 0); assert.equal(blend(null, fromProbs([0.5, 0.5])), null); assert.equal(blend(fromProbs([0.5, 0.5]), null), null);
  assert.equal(blend(fromProbs([0.5, 0.5]), fromProbs([0.2, 0.3, 0.5])), null); assert.equal(blend({}, fromProbs([0.5, 0.5])), null); assert.equal(blend(fromProbs([0.5, 0.5]), {}), null);
});
