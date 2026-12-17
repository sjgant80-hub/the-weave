import test from 'node:test';
import assert from 'node:assert/strict';
import { hash32, reading, headingOf, parseCorpus, holdout, byTopic, chunks, shuffled, MIN_ITEM, MAX_ITEM } from '../src/text.mjs';

test('hash32 is FNV-1a over the UTF-16 code units, uint32', () => {
  assert.equal(hash32(''), 0x811c9dc5);
  assert.equal(hash32('a'), 0xe40c292c);
  assert.equal(hash32('foobar'), 0xbf9cf968);
  assert.equal(hash32(null), hash32('null'));
  assert.equal(hash32(5), hash32('5'));
});
test('reading collapses whitespace, trims, cuts at MAX_ITEM, never throws', () => {
  assert.equal(reading('  a \n\t b   c  '), 'a b c');
  assert.equal(reading(null), '');
  assert.equal(reading(undefined), '');
  assert.equal(reading(42), '42');
  assert.equal(reading('x'.repeat(MAX_ITEM + 100)).length, MAX_ITEM);
  assert.equal(reading('x'.repeat(MAX_ITEM)).length, MAX_ITEM);
});
test('headingOf reads every heading form and nothing else', () => {
  assert.equal(headingOf('### FILE notes.md'), 'notes.md');
  assert.equal(headingOf('## FILE  two'), 'two');
  assert.equal(headingOf('# Name'), 'Name');
  assert.equal(headingOf('## Second'), 'Second');
  assert.equal(headingOf('### Third'), 'Third');
  assert.equal(headingOf('  ### Padded  '), 'Padded');
  assert.equal(headingOf('== Wiki style =='), 'Wiki style');
  assert.equal(headingOf('=== Deeper ==='), 'Deeper');
  assert.equal(headingOf('Topic: Billing'), 'Billing');
  assert.equal(headingOf('topic:   lower'), 'lower');
  assert.equal(headingOf('#NoSpace'), null);
  assert.equal(headingOf('#### four hashes'), null);
  assert.equal(headingOf('A plain sentence about a topic: not a heading.'), null);
  assert.equal(headingOf('#   '), null);
  assert.equal(headingOf('Topic:   '), null);
  assert.equal(headingOf(''), null);
  assert.equal(headingOf(null), null);
  assert.equal(headingOf('# ' + 'n'.repeat(80)), 'n'.repeat(60));
});
const P = (s) => `${s} `.repeat(8).trim() + '.';
test('parseCorpus: topics, items, ids, skipped, default topic, CRLF', () => {
  const text = [P('orphan'), '', '### FILE One', '', P('alpha'), '', 'short', '', P('beta'), 'continued line', '', '### Empty', '', '## Two', '', P('gamma')].join('\r\n');
  const r = parseCorpus(text);
  assert.deepEqual(r.topics, ['notes', 'One', 'Two']);
  assert.equal(r.skipped, 1);
  assert.equal(r.items.length, 4);
  assert.deepEqual(r.items.map((x) => x.id), [0, 1, 2, 3]);
  assert.deepEqual(r.items.map((x) => x.topic), [0, 1, 1, 2]);
  assert.equal(r.items[2].text, `${P('beta')} continued line`);
  assert.equal(r.items[0].text, P('orphan'));
});
test('parseCorpus: a topic with no item is dropped and the others are renumbered; an item exactly MIN_ITEM long counts', () => {
  const edge = 'e'.repeat(MIN_ITEM);
  const r = parseCorpus(['# Dead', '', '# Live', '', edge, '', 'e'.repeat(MIN_ITEM - 1)].join('\n'));
  assert.deepEqual(r.topics, ['Live']);
  assert.equal(r.items.length, 1);
  assert.equal(r.items[0].topic, 0);
  assert.equal(r.skipped, 1);
});
test('parseCorpus: a topic returns to an earlier name; garbage in gives nothing', () => {
  const r = parseCorpus(['# A', '', P('a1'), '# B', '', P('b1'), '# A', '', P('a2')].join('\n'));
  assert.deepEqual(r.topics, ['A', 'B']);
  assert.deepEqual(r.items.map((x) => x.topic), [0, 1, 0]);
  for (const bad of [null, undefined, '']) assert.deepEqual(parseCorpus(bad), { topics: [], items: [], skipped: 0 });
  for (const bad of [5, {}]) assert.deepEqual(parseCorpus(bad), { topics: [], items: [], skipped: 1 });
});
test('holdout is deterministic, a partition, and uses the seed and the id', () => {
  const items = Array.from({ length: 200 }, (_, id) => ({ id, topic: id % 4, text: 't' }));
  const a = holdout(items, 's', 3), b = holdout(items, 's', 3);
  assert.deepEqual(a, b);
  assert.equal(a.read.length + a.held.length, 200);
  for (const it of a.held) assert.equal(hash32(`s:${it.id}`) % 3, 0);
  for (const it of a.read) assert.notEqual(hash32(`s:${it.id}`) % 3, 0);
  assert.notDeepEqual(holdout(items, 't', 3).held, a.held);
  assert.ok(a.held.length > 40 && a.held.length < 100);
  assert.equal(holdout(items, 's', 1).held.length, 200);
  assert.deepEqual(a.read.map((x) => x.id), a.read.map((x) => x.id).sort((x, y) => x - y));
});
test('byTopic groups items by topic index and ignores out-of-range topics', () => {
  const items = [{ topic: 0, id: 0 }, { topic: 2, id: 1 }, { topic: 0, id: 2 }, { topic: 5, id: 3 }, { topic: -1, id: 4 }, { topic: 3, id: 5 }];
  const g = byTopic(items, 3);
  assert.deepEqual(g.map((x) => x.map((i) => i.id)), [[0, 2], [], [1]]);
});
test('chunks cut at about `size` characters and never split an item', () => {
  const items = Array.from({ length: 7 }, (_, id) => ({ id, text: 'x'.repeat(9) }));   // 10 chars each with its newline
  const c = chunks(items, 25);
  assert.deepEqual(c.map((x) => x.length), [3, 3, 1]);
  assert.deepEqual(chunks(items, 10).map((x) => x.length), [1, 1, 1, 1, 1, 1, 1]);
  assert.deepEqual(chunks([], 10), []);
  assert.deepEqual(chunks(items, 1000).map((x) => x.length), [7]);
  assert.deepEqual(chunks(items, 30).map((x) => x.length), [3, 3, 1]);
  assert.deepEqual(chunks(items, 31).map((x) => x.length), [4, 3]);
});
test('shuffled is a permutation, seeded by its rng, and leaves its input alone', () => {
  const xs = [1, 2, 3, 4, 5, 6, 7, 8];
  let s = 1; const rng = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const out = shuffled(xs, rng);
  assert.deepEqual(out.slice().sort(), xs);
  assert.deepEqual(xs, [1, 2, 3, 4, 5, 6, 7, 8]);
  s = 1; assert.deepEqual(shuffled(xs, rng), out);
  assert.notDeepEqual(out, xs);
  assert.deepEqual(shuffled([], rng), []);
  assert.deepEqual(shuffled([9], rng), [9]);
  const fixed = shuffled([1, 2, 3], () => 0);
  assert.deepEqual(fixed, [2, 3, 1]);
  assert.deepEqual(shuffled(xs, () => 0.999), xs);
  let calls = 0; shuffled(xs, () => { calls++; return 0.5; });
  assert.equal(calls, xs.length - 1);
});
