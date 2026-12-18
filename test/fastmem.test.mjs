import test from 'node:test';
import assert from 'node:assert/strict';
import TTT from '../vendor/organs/live-weights/ttt.mjs';
import { runner } from '../vendor/organs/live-weights/fused.mjs';
import { TOL, tables, fastRunner, engineOf, agree } from '../src/fastmem.mjs';

const mk = (kind = 'ttt', cfg = { V: 31, d: 8, h: 12, S: 3 }, seed = 5) => TTT.make(kind, cfg, seed);
const model = mk(), ids = Array.from({ length: 140 }, (_, i) => (i * 7 + (i >> 2) * 3 + 1) % 31);
const maxdiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const same = (x, y) => { for (const f of ['M1', 'M2', 'S1', 'S2', 'hist']) assert.ok(maxdiff(x[f], y[f]) < 1e-4, f); assert.equal(x.filled, y.filled); assert.deepEqual(Array.from(x.recent), Array.from(y.recent)); };

test('TOL is the tolerance the page accepts', () => { assert.equal(TOL, 1e-3); });
test('tables: one projection per slot and character for k, v, q and per gate; null for a model that is not ttt or frozen', () => {
  const t = tables(model); assert.equal(t.PK.length, 3); assert.equal(t.PV.length, 3); assert.equal(t.PQ.length, 3); assert.equal(t.PG.length, 3); assert.equal(t.PG[0].length, 3);
  assert.equal(t.PK[0].length, 31 * 8); assert.equal(t.PG[1][2].length, 31);
  const E = model.P.E.v, K0 = model.P.K0.v; let a = 0; for (let i = 0; i < 8; i++) a += E[4 * 8 + i] * K0[i * 8 + 2]; assert.ok(Math.abs(t.PK[0][4 * 8 + 2] - a) < 1e-6);
  const w = model.P.G_beta1.v; let g = 0; for (let i = 0; i < 8; i++) g += E[9 * 8 + i] * w[i]; assert.ok(Math.abs(t.PG[2][1][9] - g) < 1e-6);
  assert.equal(tables(null), null); assert.equal(tables({ kind: 'attn', cfg: {}, P: {} }), null); assert.notEqual(tables(mk('frozen')), null);
});
test('the fast runner and the gated kernel read the same characters to the same logits and the same carried state (ttt)', () => {
  const a = runner(model, { f32: true }), b = fastRunner(model, {});
  for (let t = 0; t < ids.length; t++) { const x = a.step(ids[t], t % 3 !== 1), y = b.step(ids[t], t % 3 !== 1); if (t % 3 === 1) { assert.equal(x, null); assert.equal(y, null); } else assert.ok(maxdiff(x, y) < 1e-4, `step ${t}: ${maxdiff(x, y)}`); }
  same(a.snapshot(), b.snapshot()); assert.equal(b.count(), ids.length); assert.equal(b.kind, 'ttt');
  assert.ok(Math.max(...Array.from(b.snapshot().M1).map(Math.abs)) > 0);
});
test('the memory it carries is the memory the gated kernel carries: both continue from a snapshot to the same place, and a snapshot differs from the trained start', () => {
  const a = runner(model, { f32: true }), b = fastRunner(model, {});
  for (const id of ids.slice(0, 60)) { a.step(id, false); b.step(id, false); }
  const sa = a.snapshot(), sb = b.snapshot(); same(sa, sb);
  assert.ok(maxdiff(sa.M1, model.P.W1.v) > 1e-3);
  const a2 = runner(model, { f32: true, from: sa }), b2 = fastRunner(model, { from: sb });
  for (const id of ids.slice(60)) { const x = a2.step(id, true), y = b2.step(id, true); assert.ok(maxdiff(x, y) < 1e-4); }
  same(a2.snapshot(), b2.snapshot());
  const fresh = fastRunner(model, {}); fresh.step(ids[0], true); const c = fastRunner(model, { from: sb }), d = fastRunner(model, {});
  assert.ok(maxdiff(c.step(ids[61], true), d.step(ids[61], true)) > 1e-5);
});
test('a snapshot with no characters recorded (recent all -1) is still read: the slots are projected from their stored embeddings', () => {
  const a = runner(model, { f32: true }); for (const id of ids.slice(0, 20)) a.step(id, false);
  const s = a.snapshot(), blind = { ...s, recent: new Int32Array(3).fill(-1) };
  const g = runner(model, { f32: true, from: blind }), f = fastRunner(model, { from: blind });
  for (const id of ids.slice(20, 30)) { assert.ok(maxdiff(g.step(id, true), f.step(id, true)) < 1e-4); }
  const g2 = runner(model, { f32: true, from: { ...s, recent: undefined } }), f2 = fastRunner(model, { from: { ...s, recent: undefined } });
  assert.ok(maxdiff(g2.step(ids[30], true), f2.step(ids[30], true)) < 1e-4);
});
test('frozen: the fast weights never change, and it agrees with the gated frozen kernel', () => {
  const fm = mk('frozen'), a = runner(fm, { f32: true }), b = fastRunner(fm, {});
  for (const id of ids.slice(0, 80)) assert.ok(maxdiff(a.step(id, true), b.step(id, true)) < 1e-4);
  same(a.snapshot(), b.snapshot()); assert.ok(maxdiff(b.snapshot().M1, fm.P.W1.v) < 1e-6); assert.equal(b.kind, 'frozen');
});
test('a token outside the alphabet gives null and leaves the runner usable; a model it does not cover gives null', () => {
  const b = fastRunner(model, {}); assert.equal(b.step(-1, true), null); assert.equal(b.step(31, true), null); assert.equal(b.step(1.5, true), null); assert.notEqual(b.step(3, true), null); assert.equal(b.count(), 1);
  assert.equal(fastRunner(null, {}), null); assert.equal(fastRunner({ kind: 'attn', cfg: { d: 2, h: 2, S: 1, V: 4 }, P: {} }, {}), null); assert.equal(fastRunner({ kind: 'ttt' }, {}), null);
});
test('agree: ok on the same characters, with the largest differences reported; not ok when a character is outside the alphabet or the model is not covered', () => {
  const r = agree(model, ids); assert.equal(r.ok, true); assert.ok(r.logit < 1e-4 && r.logit >= 0); assert.ok(r.state < 1e-4 && r.state >= 0); assert.ok(Number.isFinite(r.logit) && Number.isFinite(r.state));
  assert.equal(agree(model, [1, 2, 99]).ok, false); assert.equal(agree(model, [1, 2, 99]).logit, Infinity); assert.equal(agree(null, ids).ok, false); assert.equal(agree(model, 'x').ok, false); assert.equal(agree(model, null).ok, false);
  assert.equal(agree(model, Int32Array.from(ids.slice(0, 10))).ok, true); assert.equal(agree(mk('frozen'), ids.slice(0, 30)).ok, true); assert.equal(agree(model, []).ok, true);
});
test('engineOf: the fast runner by default, the vendored kernel when asked, and the vendored kernel for a model the tables do not cover', () => {
  assert.equal(engineOf('gated'), runner); const f = engineOf('fast'), r = f(model, {}); assert.equal(typeof r.count, 'function'); assert.equal(typeof engineOf()(model, {}).count, 'function');
  const attn = TTT.make('attn', { V: 31, d: 8, h: 12, S: 3, ha: 8 }, 2), r2 = f(attn, { f32: true }); assert.ok(r2 && typeof r2.step === 'function'); assert.equal(r2.count, undefined);
});

test('agree: both the logits and the carried state must be within the tolerance, and the default is TOL', () => {
  const r = agree(model, ids), lo = Math.min(r.logit, r.state), hi = Math.max(r.logit, r.state);
  assert.ok(lo < hi); const mid = (lo + hi) / 2;
  assert.equal(agree(model, ids, mid).ok, false); assert.equal(agree(model, ids, hi).ok, true); assert.equal(agree(model, ids, lo / 2).ok, false); assert.equal(agree(model, ids, 1e-12).ok, false); assert.equal(agree(model, ids, 1e-12).logit, r.logit);
  assert.equal(agree(model, ids, TOL).ok, true);
});
test('character 0 is a character like any other', () => {
  const a = runner(model, { f32: true }), b = fastRunner(model, {});
  for (const id of [0, 0, 5, 0, 3]) assert.ok(maxdiff(a.step(id, true), b.step(id, true)) < 1e-4);
  same(a.snapshot(), b.snapshot());
});
test('agree: the tolerance is inclusive for the logits and for the state, each tried on a model whose larger difference is that one', () => {
  let byLogit = null, byState = null;
  for (let seed = 1; seed <= 40 && !(byLogit && byState); seed++) {
    const m = mk('ttt', { V: 31, d: 8, h: 12, S: 3 }, seed), r = agree(m, ids.slice(0, 60));
    if (r.logit > r.state && !byLogit) byLogit = { m, r }; if (r.state > r.logit && !byState) byState = { m, r };
  }
  assert.ok(byLogit && byState);
  for (const { m, r } of [byLogit, byState]) { const hi = Math.max(r.logit, r.state); assert.equal(agree(m, ids.slice(0, 60), hi).ok, true); assert.equal(agree(m, ids.slice(0, 60), hi * 0.999).ok, false); }
});
