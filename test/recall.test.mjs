import test from 'node:test';
import assert from 'node:assert/strict';
import R, { terms, buildIndex, search, coverage, missingTerms, sentences, bestQuote, isRefusal, quotesIn, quotesGrounded, citesSource, rank, recall, verdict, REFUSAL, MIN_COVERAGE } from '../src/recall.mjs';

test('the refusal sentence and the coverage a note must reach', () => { assert.equal(REFUSAL, "I don't have that in my memory."); assert.equal(MIN_COVERAGE, 0.75); assert.equal(R.REFUSAL, REFUSAL); assert.equal(R.recall, recall); });
test('terms: lower-cased content words, plural s dropped, stop words and short fragments dropped, numbers kept', () => {
  assert.deepEqual(terms('The Cats, and the glasses of 42 Dogs; is it so?'), ['cat', 'glasse', '42', 'dog']);
  assert.deepEqual(terms('class boss bus'), ['class', 'boss', 'bus']);
  assert.deepEqual(terms('ox is at an up of'), []);
  assert.deepEqual(terms('go to 7'), ['7']); assert.deepEqual(terms(null), []); assert.deepEqual(terms({ toString() { throw new Error('x'); } }), []);
  assert.deepEqual(terms('abc abcs yes'), ['abc', 'abc']);
});
const docs = [{ text: 'The reef of coral grows in warm lagoon water.' }, { text: 'The judge read the verdict and the contract to the court.' }, { text: 'A comet crossed the orbit of the planet at night.' }, { text: 'Coral polyps build the reef; the reef shelters fish. Coral again.' }];
test('buildIndex and search: BM25 over the notes; the best note first, ties by position, terms that no note holds find nothing', () => {
  const ix = buildIndex(docs); assert.equal(ix.n, 4); assert.equal(ix.len.length, 4); assert.ok(ix.avg > 5 && ix.avg < 12); assert.ok(ix.post.get('coral').length === 2);
  const a = search(ix, 'coral reef'); assert.deepEqual(a.map((x) => x.i), [3, 0]); assert.ok(a[0].score > a[1].score);
  assert.deepEqual(search(ix, 'verdict contract').map((x) => x.i), [1]); assert.deepEqual(search(ix, 'zebra'), []); assert.deepEqual(search(ix, ''), []);
  assert.equal(search(ix, 'the coral', 1).length, 1); assert.deepEqual(search(null, 'coral'), []); assert.deepEqual(search({}, 'coral'), []);
  assert.equal(buildIndex([]).n, 0); assert.equal(buildIndex(null).n, 0); assert.deepEqual(search(buildIndex([]), 'coral'), []);
  const tie = buildIndex([{ text: 'alpha beta' }, { text: 'alpha beta' }]); assert.deepEqual(search(tie, 'alpha').map((x) => x.i), [0, 1]);
  const s1 = search(ix, 'coral', 10, { k1: 1.2, b: 0 }), s2 = search(ix, 'coral', 10, { k1: 1.2, b: 1 }); assert.notEqual(s1[0].score, s2[0].score);
  const long = buildIndex([{ text: 'coral ' + 'filler '.repeat(40) }, { text: 'coral reef' }]); assert.equal(search(long, 'coral')[0].i, 1);
  const rare = buildIndex([{ text: 'coral zebra' }, { text: 'coral' }, { text: 'coral' }, { text: 'coral' }]); assert.ok(search(rare, 'zebra')[0].score > search(rare, 'coral')[3].score);
  const freq = buildIndex([{ text: 'coral coral coral coral' }, { text: 'coral' }]); const f = search(freq, 'coral'); assert.equal(f.length, 2);
});
test('coverage and missingTerms', () => {
  assert.equal(coverage('coral reef lagoon', docs[0].text), 1); assert.equal(coverage('coral reef zebra lion', docs[0].text), 0.5); assert.equal(coverage('', 'x'), 0); assert.equal(coverage('coral coral', 'coral'), 1);
  assert.deepEqual(missingTerms('coral zebra reef', [docs[0]]), ['zebra']); assert.deepEqual(missingTerms('coral', docs), []); assert.deepEqual(missingTerms('zebra zebra', []), ['zebra']); assert.deepEqual(missingTerms('x', null), []);
});
test('sentences and bestQuote: the sentence that holds the most of the question, whole words, verbatim, never past max', () => {
  assert.deepEqual(sentences('One two. Three four!  Five six? Seven'), ['One two.', 'Three four!', 'Five six?', 'Seven']); assert.deepEqual(sentences(''), []); assert.deepEqual(sentences(null), []); assert.deepEqual(sentences('A.B. c'), ['A.B.', 'c']);
  const t = 'The sea is wide. The coral reef grows in warm water. Birds fly over it.';
  assert.equal(bestQuote(t, 'coral reef water'), 'The coral reef grows in warm water. Birds fly over it.');
  assert.equal(bestQuote(t, 'birds'), 'Birds fly over it.'); assert.equal(bestQuote(t, 'sea wide'), 'The sea is wide. The coral reef grows in warm water.'); assert.equal(bestQuote('', 'x'), ''); assert.equal(bestQuote('One only.', 'zebra'), 'One only.');
  assert.equal(bestQuote('He said "hello there" now. Next.', 'hello'), "He said 'hello there' now. Next.");
  assert.equal(bestQuote(t, 'coral', 20).length <= 20, true);
  const long = 'First short. ' + ('word '.repeat(40) + 'coral ' + 'more '.repeat(40)).trim() + '. Last.';
  const q = bestQuote(long, 'coral', 100); assert.ok(q.length <= 100); assert.ok(q.includes('coral')); assert.ok(long.includes(q)); assert.ok(!q.startsWith(' ') && !q.endsWith(' '));
  const q2 = bestQuote(long, 'coral', 60); assert.ok(long.includes(q2)); assert.ok(q2.length <= 60);
  assert.equal(bestQuote('Alpha beta gamma delta. Epsilon zeta.', 'epsilon', 15), 'Epsilon zeta.');
  const mid = 'x'.repeat(10) + '. ' + 'y'.repeat(150) + ' needle ' + 'z'.repeat(150) + '. tail.'; const mq = bestQuote(mid, 'needle', 200); assert.ok(mq.includes('needle')); assert.ok(mid.includes(mq));
  const nosp = 'a'.repeat(400) + ' coral.'; assert.ok(bestQuote(nosp, 'coral', 100).length <= 100);
});
test('isRefusal, quotesIn, quotesGrounded, citesSource: the checks on an answer', () => {
  assert.ok(isRefusal(REFUSAL)); assert.ok(isRefusal("I do not have that in my memory.")); assert.ok(isRefusal('i dont have it in my memory')); assert.ok(!isRefusal('I have that in my memory')); assert.ok(!isRefusal('I do not have any money')); assert.ok(!isRefusal(null));
  assert.ok(isRefusal("I don't have anything about that in my memory")); assert.ok(isRefusal("I don't have this in my memory"));
  assert.deepEqual(quotesIn('He said "the coral reef grows" and "no" and “warm lagoon water here”.'), ['the coral reef grows', 'warm lagoon water here']); assert.deepEqual(quotesIn(''), []); assert.deepEqual(quotesIn('"a b"'), []);
  const ch = [{ text: 'The coral reef grows in warm water.', source: 'Reefs · note 3' }];
  assert.deepEqual(quotesGrounded('See "coral reef grows in warm" ok', ch, 'q'), { ok: true, ungrounded: [] });
  assert.deepEqual(quotesGrounded('See "the sea grows cold now" ok', ch, 'q'), { ok: false, ungrounded: ['the sea grows cold now'] });
  assert.equal(quotesGrounded('He asked "tell me about the reef"', ch, 'Tell me about the reef.').ok, true);
  assert.equal(quotesGrounded('"I don\'t have that in my memory."', [], 'q').ok, true); assert.equal(quotesGrounded('"I do not have that in my memory."', [], 'q').ok, true);
  assert.equal(quotesGrounded('x "a b c d e f" y', null, 'q').ok, false);
  assert.ok(citesSource('see [M2]', [])); assert.ok(citesSource('From Reefs, note 3', ch)); assert.ok(!citesSource('From nowhere', ch)); assert.ok(!citesSource('x', [{ source: 'ab' }])); assert.ok(citesSource('the courts thing', [{ source: 'Courts · n' }])); assert.ok(!citesSource('the reefs thing', [{ source: 'Reefs · n' }]));
  assert.ok(!citesSource('', null));
});
test('rank: only notes that cover enough of the question, most covering first, no duplicates, at most n', () => {
  const c = [{ text: 'coral reef water', id: 1 }, { text: 'coral reef lagoon water', id: 2 }, { text: 'coral reef water', id: 3 }, { text: 'nothing here', id: 4 }, { text: '', id: 5 }, { id: 6 }, null, { text: 'coral', id: 7 }];
  const r = rank('coral reef lagoon water', c, { n: 5, minCoverage: 0.5 }); assert.deepEqual(r.map((x) => x.id), [2, 1]); assert.equal(r[0].coverage, 1); assert.equal(r[1].coverage, 0.75);
});
test('rank, details: the cut-off is the coverage asked, ties keep the retriever\'s order, n bounds it', () => {
  const c = [{ text: 'coral reef', id: 1, source: 's1' }, { text: 'coral reef', id: 2 }, { text: 'coral reef water', id: 3 }, { text: 'coral water', id: 4 }];
  assert.deepEqual(rank('coral reef water', c, { n: 5, minCoverage: 1 }).map((x) => x.id), [3]);
  assert.deepEqual(rank('coral reef water', c, { n: 5, minCoverage: 0.6 }).map((x) => x.id), [3, 1, 4]);
  assert.deepEqual(rank('coral reef water', c, { n: 2, minCoverage: 0.6 }).map((x) => x.id), [3, 1]);
  assert.deepEqual(rank('coral reef water', c, { n: 0 }).map((x) => x.id), []); assert.deepEqual(rank('coral reef water', c, { n: -1 }), []); assert.equal(rank('coral reef water', c).length <= 3, true);
  assert.deepEqual(rank('coral reef', c, { minCoverage: 1 }).map((x) => x.id), [1, 3, 4].filter((i) => i !== 4)); assert.equal(rank('x', null).length, 0);
  assert.equal(rank('coral reef water', c, { minCoverage: 0.6 })[1].source, 's1'); assert.equal(rank('coral reef water', c, { minCoverage: 0.6 })[1].pos, 0);
  assert.equal(rank('coral reef water', [{ text: 'coral reef', topic: 4 }], { minCoverage: 0.5 })[0].topic, 4);
  assert.equal(rank('coral reef water', [{ text: 'coral reef' }, { text: '  coral   reef  ' }], { minCoverage: 0.5 }).length, 1);
});
const items = [{ id: 10, topic: 0, text: 'The reef of coral grows in warm lagoon water. Fish hide in it.' }, { id: 11, topic: 1, text: 'The judge read the verdict and the contract to the court. The defendant stood.' }, { id: 12, topic: 0, text: 'Coral polyps build the reef; the reef shelters fish. Storms break it.' }];
const topics = ['Reefs', 'Courts'], ix = buildIndex(items);
test('recall: the best note quoted and named, the other notes that cover it listed', () => {
  const r = recall(ix, items, topics, 'Tell me about the judge, verdict and contract.');
  assert.equal(r.refused, false); assert.equal(r.source.id, 11); assert.equal(r.source.name, 'Courts'); assert.equal(r.source.label, 'Courts · note 11'); assert.equal(r.source.topic, 1);
  assert.equal(r.quote, 'The judge read the verdict and the contract to the court. The defendant stood.'); assert.equal(r.answer, `From your notes, Courts · note 11: "${r.quote}"`); assert.deepEqual(r.missing, []); assert.equal(r.coverage, 1);
  assert.deepEqual(r.sources, [{ id: 11, topic: 1, coverage: 1 }]);
  const two = recall(ix, items, topics, 'coral reef fish'); assert.equal(two.source.topic, 0); assert.equal(two.sources.length, 2); assert.match(two.answer, / Also in: Reefs · note \d+\.$/);
  assert.deepEqual(recall(ix, items, topics, 'coral reef fish', { n: 1 }).sources.length, 1);
});
test('recall: nothing covers the question, so it says it does not have it, names the nearest note and quotes nothing', () => {
  const r = recall(ix, items, topics, 'Tell me about the judge and the zebra and the lion and the moon.');
  assert.equal(r.refused, true); assert.equal(r.quote, null); assert.equal(r.source, null); assert.deepEqual(r.sources, []); assert.ok(r.answer.startsWith(REFUSAL)); assert.match(r.answer, /The nearest note is Courts \(note 11\), which holds 25% of the words you used\.$/);
  assert.ok(isRefusal(r.answer)); assert.equal(r.coverage, 0.25); assert.ok(r.missing.includes('zebra')); assert.equal(quotesIn(r.answer).length, 0);
  const none = recall(ix, items, topics, 'zebra'); assert.equal(none.answer, REFUSAL); assert.equal(none.coverage, 0); assert.deepEqual(none.missing, ['zebra']);
  assert.equal(recall(ix, items, topics, '').refused, true); assert.equal(recall(null, items, topics, 'coral').refused, true); assert.equal(recall(ix, null, topics, 'coral').refused, true);
  assert.equal(recall(ix, items, topics, 'judge verdict contract', { minCoverage: 1.1 }).refused, true); assert.equal(recall(ix, items, topics, 'coral zebra', { minCoverage: 0.4 }).refused, false); assert.equal(recall(ix, items, topics, 'coral zebra').refused, true);
  assert.equal(recall(ix, items, [], 'judge verdict').source.name, 'your notes'); assert.equal(recall(ix, items, topics, 'judge verdict', { pool: 0 }).refused, true);
});
test('recall: it quotes only what the note says, and the check of the turn finds it so', () => {
  for (const q of ['coral reef fish', 'judge verdict contract', 'polyps shelters storms', 'zebra moon']) { const r = recall(ix, items, topics, q), v = verdict(r, items, q); if (r.refused) assert.equal(v.refused, true); else assert.deepEqual({ r: v.refused, c: v.cited, q: v.quotesOk, n: v.inNamedNote }, { r: false, c: true, q: true, n: true }); }
  const r = recall(ix, items, topics, 'judge verdict contract'); const forged = { ...r, quote: 'The judge sold the verdict and the contract.', answer: 'From your notes, Courts · note 11: "The judge sold the verdict and the contract."' };
  const v = verdict(forged, items, 'judge verdict contract'); assert.equal(v.quotesOk, false); assert.equal(v.inNamedNote, false);
  const wrong = { ...r, source: { ...r.source, id: 10 } }; assert.equal(verdict(wrong, items, 'q').inNamedNote, false);
  assert.equal(verdict(null, items, 'q').inNamedNote, false); assert.equal(verdict({ answer: 'x' }, null, 'q').cited, false);
  assert.equal(verdict({ ...r, answer: 'no source here "the judge read the verdict"' }, items, 'q').cited, false);
});
test('hostile input never throws', () => {
  const bad = [null, undefined, 5, {}, [], 'x', { text: { toString() { throw new Error('boom'); } } }];
  for (const b of bad) { assert.doesNotThrow(() => { buildIndex(b); search(b, b); coverage(b, b); missingTerms(b, b); sentences(b); bestQuote(b, b); isRefusal(b); quotesIn(b); quotesGrounded(b, b, b); citesSource(b, b); rank(b, b); recall(b, b, b, b); verdict(b, b, b); }); }
  assert.doesNotThrow(() => recall(buildIndex([{ get text() { throw new Error('x'); } }]), [{ get text() { throw new Error('x'); } }], [], 'q'));
});

test('quotesIn counts three words as a quotation; bestQuote merges a short sentence with the next only inside the limit; a tie keeps the first sentence', () => {
  assert.deepEqual(quotesIn('say "one two three" now'), ['one two three']); assert.deepEqual(quotesIn('say "one two" now'), []);
  assert.equal(bestQuote('Aaaa bbb. Ccccc ddd.', 'zzz', 20), 'Aaaa bbb. Ccccc ddd.');   // 9 + 1 + 10 = 20: at the limit, merged
  assert.equal(bestQuote('Aaaa bbbb. Ccccc ddd.', 'zzz', 20), 'Aaaa bbbb.');             // the first is 10 = max/2: not short, so alone
  assert.equal(bestQuote('Aaaa bbb. Ccccc dddde.', 'zzz', 20), 'Aaaa bbb.');             // 9 + 1 + 11 = 21: over the limit, alone
  assert.equal(bestQuote('One coral here. Two coral there.', 'coral', 40), 'One coral here. Two coral there.'); assert.equal(bestQuote('One coral here. Two coral there.', 'coral', 17), 'One coral here.');
  assert.equal(bestQuote('First one reef. Second one reef. Third one.', 'reef', 20), 'First one reef.');
  assert.equal(bestQuote('Last only.', 'zzz'), 'Last only.');
});
test('bestQuote cuts a long sentence at word boundaries around the first term, and leaves one of exactly the limit whole', () => {
  const exact = 'xx '.repeat(9) + 'coral'; assert.equal(exact.length, 32); assert.equal(bestQuote(exact + '.', 'coral', 33), exact + '.'); assert.equal(bestQuote(exact, 'coral', 32), exact);
  const word = (n) => 'w' + 'a'.repeat(n);
  const sentence = [word(5), word(6), word(7), word(8), word(9), word(10), 'coral', word(4), word(3), word(12), word(11)].join(' ') + '.';
  const q = bestQuote(sentence, 'coral', 40);
  assert.ok(q.length <= 40); assert.ok(sentence.includes(q)); assert.ok(q.includes('coral')); assert.ok(/^\w/.test(q)); const at = sentence.indexOf(q); assert.ok(at === 0 || sentence[at - 1] === ' '); assert.ok(at + q.length === sentence.length || sentence[at + q.length] === ' ');
  const head = ['coral', word(5), word(6), word(7), word(8), word(9), word(10), word(11)].join(' ') + '.', hq = bestQuote(head, 'coral', 30); assert.ok(hq.startsWith('coral')); assert.ok(hq.length <= 30); assert.ok(head.includes(hq)); assert.ok(hq.endsWith('w') || /\w$/.test(hq));
  const tailEnd = [word(5), word(6), word(7), word(8), word(9), word(10), word(11), word(12), 'coral'].join(' ') + '.', tq = bestQuote(tailEnd, 'coral', 30); assert.ok(tq.includes('coral')); assert.ok(tailEnd.includes(tq));
  const dup = ['zzz ' + word(30) + ' coral ' + word(30)].join(' ') + '.', dq = bestQuote(dup, 'coral zzz', 50); assert.ok(dq.includes('zzz') || dq.includes('coral')); assert.ok(dup.includes(dq));
});
test('bestQuote starts at the earliest question term in the sentence, whichever the question names first, and ignores one that is not there', () => {
  const t = ['alpha', 'b'.repeat(40), 'beta', 'c'.repeat(40), 'gamma', 'd'.repeat(40)].join(' ') + '.';
  const q1 = bestQuote(t, 'gamma beta', 60), q2 = bestQuote(t, 'beta gamma', 60), q3 = bestQuote(t, 'zebra gamma', 60);
  assert.equal(q1, q2); assert.ok(q1.includes('beta')); assert.ok(q3.includes('gamma')); assert.ok(q3.length <= 60);
  const same = 'x'.repeat(30) + ' coral ' + 'y'.repeat(30) + ' coral ' + 'z'.repeat(30) + '.'; const sq = bestQuote(same, 'coral', 50); assert.ok(same.includes(sq));
});
test('verdict builds its chunks even when the result names no source; the index counts a repeated term; recall ignores notes without text', () => {
  const v = verdict({ sources: [{ id: 10 }], source: null, answer: 'x', quote: null }, items, 'q'); assert.equal(v.inNamedNote, false); assert.equal(v.cited, false);
  const freq = buildIndex([{ text: 'coral coral coral coral reef' }, { text: 'coral reef reef' }]), f = search(freq, 'coral'); assert.equal(f[0].i, 0); assert.ok(f[0].score > f[1].score);
  const odd = [{ id: 1, topic: 0, text: 'coral reef lagoon water' }, { id: 2, topic: 0, text: 5 }, null], ix2 = buildIndex(odd); assert.equal(recall(ix2, odd, ['T'], 'coral reef lagoon').source.id, 1);
});

test('bestQuote: a sentence of exactly half the limit stands alone; a cut that reaches the end of the sentence keeps its last word', () => {
  assert.equal(bestQuote('Aaaa bbbb. Cccc dd.', 'zzz', 20), 'Aaaa bbbb.');       // the first is 10 = max/2 and the two together would be 20: still alone
  assert.equal(bestQuote('Aaaa bbb. Cccc dd.', 'zzz', 20), 'Aaaa bbb. Cccc dd.'); // 9 < 10 and 9 + 1 + 8 = 18: merged
  const w = (n) => 'w'.repeat(n), t = [w(5), w(6), w(7), w(8), w(9), w(10), 'coral', w(4)].join(' ') + '.';   // 70 characters, the term at 56
  const q = bestQuote(t, 'coral', 40); assert.ok(q.length <= 40); assert.ok(q.endsWith('wwww.')); assert.ok(t.endsWith(q));
});
