import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { judge, inLane, health } from '../genome/cell.mjs';

const seed = JSON.parse(readFileSync(new URL('../seed.json', import.meta.url), 'utf8'));
test('the genome cell tells the seed\'s good run from its bad one', async () => {
  assert.equal(await judge(seed.judge.cases.good), 'verified'); assert.equal(await judge(seed.judge.cases.bad), 'unverified');
  assert.equal(await judge(null), 'refused'); assert.equal(await inLane(seed.boundary.inLane), true); assert.equal(await inLane(seed.boundary.outOfLane), false);
  assert.ok(seed.purpose.length >= 20 && seed.purpose.length <= 400);
});
test('a run with a claim nothing is measured for is refused, and is not in lane', async () => {
  const half = JSON.parse(JSON.stringify(seed.judge.cases.good)); delete half.u5;
  assert.equal(await judge(half), 'refused'); assert.equal(await inLane(half), false);
  assert.equal(await judge({}), 'refused'); assert.equal(await inLane({}), false); assert.equal(await inLane(null), false);
  const red = JSON.parse(JSON.stringify(seed.judge.cases.good)); red.u7.r5 = 0;
  assert.equal(await judge(red), 'unverified'); assert.equal(await inLane(red), true);
});
test('the cell says plainly that a repository cannot see its callers', async () => {
  assert.deepEqual(await health(), { used: null, dependedOn: null, lastEarned: null });
});
