import test from 'node:test';
import assert from 'node:assert/strict';
import { G, ANSWER, K, SPENT, DONE, FAM_SCALE, TARGET, scaleFam, startState, goalFor, newWorld, trainWorld, imagine, choose, toJSON, fromJSON } from '../src/plan.mjs';

const near = (x, y, e = 1e-6) => assert.ok(Math.abs(x - y) <= e, `${x} vs ${y}`);
// a world where action a (0..4) lifts readiness of group a by 0.25, costs 0.2, and ANSWER raises the done flag
const logs = [];
for (let i = 0; i < 300; i++) {
  const a = i % 6, z = new Float32Array(K); z[0] = (i % 7) / 10; z[1] = (i % 5) / 10; z[SPENT] = (i % 4) / 10;
  const z1 = Float32Array.from(z);
  if (a < 5) { z1[a] = Math.min(1, z1[a] + 0.25); z1[SPENT] += 0.2; } else z1[DONE] = 1;
  logs.push({ z, a, z1 });
}
const world = (await trainWorld(newWorld(3), logs, 700, 3)).world;

test('constants are the shape the planner is built on', () => {
  assert.deepEqual([G, ANSWER, K, SPENT, DONE, FAM_SCALE, TARGET], [5, 5, 12, 10, 11, 8, 0.8]);
});
test('scaleFam is familiarity × 8 clipped to [-1, 1]', () => {
  near(scaleFam(0.05), 0.4); assert.equal(scaleFam(0), 0); assert.equal(scaleFam(1), 1); assert.equal(scaleFam(-1), -1); near(scaleFam(-0.0625), -0.5); assert.equal(scaleFam(0.125), 1);
});
test('startState puts readiness first (clipped to 0..1), scaled familiarity second, nothing spent, not answered', () => {
  const z = startState([0.5, 2, -1, 0, 0.25], [0.0625, 0, -0.5, 1, 0]);
  assert.ok(z instanceof Float32Array); assert.equal(z.length, K);
  assert.deepEqual(Array.from(z.slice(0, 5)), [0.5, 1, 0, 0, 0.25]);
  assert.deepEqual(Array.from(z.slice(5, 10)), [0.5, 0, -1, 1, 0]);
  assert.equal(z[SPENT], 0); assert.equal(z[DONE], 0);
  const empty = startState([], []); assert.ok(empty.every((x) => x === 0));
});
test('goalFor aims at TARGET for the most relevant group, in proportion for the others, keeps what is already higher, spent 0, answered 1', () => {
  const z0 = startState([0.1, 0.9, 0, 0, 0], [0, 0, 0, 0, 0]);
  const g = goalFor(z0, [0.5, 0.25, 0.25, 0, 0], 5);
  near(g[0], 0.8); near(g[1], 0.9); near(g[2], 0.4); assert.equal(g[3], 0); assert.equal(g[4], 0);
  assert.equal(g[SPENT], 0); assert.equal(g[DONE], 1);
  assert.deepEqual(Array.from(g.slice(5, 10)), [0, 0, 0, 0, 0]);
  const narrow = goalFor(z0, [0.5, 0.5, 0.5, 9, 9], 3);   // groups beyond nGroups are not aimed at, and do not set the top
  near(narrow[0], 0.8); assert.equal(narrow[3], 0);
  const none = goalFor(z0, [0, 0, 0, 0, 0], 5);
  near(none[0], 0.1); near(none[1], 0.9);
});
test('newWorld is an MLP of K + 6 → 64 → 64 → K with no output ReLU', () => {
  const w = newWorld(1);
  assert.deepEqual(w.pred.layers.map((l) => [l.nIn, l.nOut]), [[K + 6, 64], [64, 64], [64, K]]);
  assert.equal(w.pred.lastRelu, false); assert.equal(w.steps, 0);
  assert.notDeepEqual(Array.from(newWorld(2).pred.layers[0].W.slice(0, 8)), Array.from(w.pred.layers[0].W.slice(0, 8)));
});
test('trainWorld learns what each action does, counts its steps, and refuses nonsense', async () => {
  assert.equal(world.steps, 700);
  const z = new Float32Array(K); z[0] = 0.3; z[SPENT] = 0.1;
  const read0 = await imagine(world, z, 0), read1 = await imagine(world, z, 1), ans = await imagine(world, z, ANSWER);
  assert.ok(read0 instanceof Float32Array && read0.length === K);
  assert.ok(Math.abs(read0[0] - 0.55) < 0.06, `${read0[0]}`);
  assert.ok(Math.abs(read1[1] - 0.25) < 0.06 && Math.abs(read1[0] - 0.3) < 0.06);
  assert.ok(Math.abs(read0[SPENT] - 0.3) < 0.06);
  assert.ok(ans[DONE] > 0.9 && Math.abs(ans[0] - 0.3) < 0.06);
  assert.equal(await trainWorld(null, logs, 1, 1), null);
  assert.equal(await trainWorld(newWorld(1), [], 1, 1), null);
  assert.equal(await trainWorld(newWorld(1), 'x', 1, 1), null);
  const a = (await trainWorld(newWorld(5), logs.slice(0, 40), 20, 5)), b = (await trainWorld(newWorld(5), logs.slice(0, 40), 20, 5));
  assert.deepEqual(Array.from(a.world.pred.layers[2].W), Array.from(b.world.pred.layers[2].W));
  assert.ok(a.loss > 0 && Number.isFinite(a.loss));
  const more = await trainWorld(a.world, logs.slice(0, 40), 5, 5);
  assert.equal(more.world.steps, 25);
});
test('choose plans: lift the group it is asked to, and answer at once when nothing is left to do', async () => {
  const z0 = new Float32Array(K), goal = Float32Array.from(z0); goal[0] = 0.8; goal[DONE] = 1;
  const c = await choose(world, z0, goal, 11);
  assert.equal(c.seq.length, 5); assert.ok(c.seq.every((a) => a >= 0 && a <= 5)); assert.ok(Number.isFinite(c.cost));
  assert.equal(c.seq[0], 0, JSON.stringify(c.seq));
  assert.ok(c.seq.includes(ANSWER));
  const done = Float32Array.from(z0); done[0] = 0.8;
  const goalDone = Float32Array.from(done); goalDone[DONE] = 1;
  const d = await choose(world, done, goalDone, 11);
  assert.equal(d.seq[0], ANSWER, JSON.stringify(d.seq));
  const again = await choose(world, z0, goal, 11);
  assert.deepEqual(again.seq, c.seq); assert.equal(again.cost, c.cost);
});
test('toJSON / fromJSON carry the world model exactly and refuse a model that does not fit', async () => {
  const j = JSON.parse(JSON.stringify(toJSON(world))), back = fromJSON(j);
  assert.equal(back.steps, 700);
  for (let i = 0; i < 3; i++) { assert.deepEqual(Array.from(back.pred.layers[i].W), Array.from(world.pred.layers[i].W)); assert.deepEqual(Array.from(back.pred.layers[i].b), Array.from(world.pred.layers[i].b)); }
  const z = new Float32Array(K); z[2] = 0.4;
  assert.deepEqual(Array.from(await imagine(back, z, 3)), Array.from(await imagine(world, z, 3)));
  assert.equal(toJSON(null), null);
  assert.equal(fromJSON(null), null); assert.equal(fromJSON({}), null); assert.equal(fromJSON({ layers: [] }), null);
  const short = JSON.parse(JSON.stringify(j)); short.layers.pop(); assert.equal(fromJSON(short), null);
  const badW = JSON.parse(JSON.stringify(j)); badW.layers[1].W = badW.layers[1].b; assert.equal(fromJSON(badW), null);
  const badB = JSON.parse(JSON.stringify(j)); badB.layers[0].b = badB.layers[0].W; assert.equal(fromJSON(badB), null);
  const badEnc = JSON.parse(JSON.stringify(j)); badEnc.layers[2].W = '!!!'; assert.equal(fromJSON(badEnc), null);
});

test('trainWorld arithmetic is pinned, and choose answers null when the world is broken', async () => {
  const t = await trainWorld(newWorld(5), logs.slice(0, 40), 20, 5);
  const abs = (a) => Array.from(a).reduce((x, y) => x + Math.abs(y), 0);
  near(t.loss, 0.013703220594756848, 1e-9); near(abs(t.world.pred.layers[2].W), 101.04265583632514, 1e-6); near(abs(t.world.pred.layers[0].W), 309.4200022438522, 1e-6); near(abs(t.world.pred.layers[1].b), 0.825894286390394, 1e-6);
  assert.equal(await choose({ pred: null }, new Float32Array(K), new Float32Array(K), 1), null);
});
