// diagnose-u2.mjs — AFTER the sealed run, not a claim. U2's gate beat escalating at random by less than its bar. Why? This measures, on the same
// sealed notes, how far the big node's mistakes overlap the tiny node's, and whether a big node that reads a different view of the text
// (the order of words and characters, as the second node does) would have paid more. Written to data/diagnose-u2.json.
import { readFileSync, writeFileSync } from 'node:fs';
import { pickBooks, corpusText } from '../tools/corpus.mjs';
import { parseCorpus, holdout } from '../src/text.mjs';
import * as M from '../src/mind.mjs';
import * as TN from '../src/tiny.mjs';
import * as P from '../src/peer.mjs';
import { predict } from '../vendor/organs/femto-cube/femto.mjs';
import { entropy } from '../vendor/organs/femto-cube/coordinator.mjs';
import TTT from '../vendor/organs/live-weights/ttt.mjs';
import { stream } from '../vendor/organs/femto-cube/coordinator.mjs';

const CFG = { bin: 'seal', books: 8, perBook: 80, minParas: 250, seed: 'weave-seal', corpusSeed: 11, holdEvery: 3 };
const index = JSON.parse(readFileSync('data/books-index.json', 'utf8'));
const books = pickBooks(index, CFG.bin, CFG.seed, CFG.books, CFG.minParas).map((b) => ({ ...b, title: `${b.title.slice(0, 40)} ${b.pg}` }));
const { topics, items } = parseCorpus(corpusText(books, CFG.perBook, CFG.corpusSeed));
const { read: backlog, held } = holdout(items, 'weave', CFG.holdEvery);
const model = TTT.fromJSON(JSON.parse(readFileSync('data/models/weave-text.json', 'utf8')));
const mind = M.newMind({ model, topics, items: backlog.map((x) => ({ ...x })), seed: 3 });
mind.readIds = mind.items.map((x) => x.id); M.learn(mind);   // the tiny node is independent of the memory: the same fit as the sealed run's
const K = mind.K, rd = mind.items;
const tinyM = TN.tinyModel(mind.tiny).model, bigM = TN.fitHidden(TN.rowsOf(rd), K, mind.seed + 99).model;
const rowsB = rd.map((it) => ({ idx: P.viewB(it.text), y: it.topic })), bigB = TN.fitHidden(rowsB, K, mind.seed + 98);
const top = (p) => p.indexOf(Math.max(...p));
const rows = held.map((q) => {
  const t = TN.answer(tinyM, q.text), b = TN.bigAnswer(bigM, rd, q.text, K), v = TN.vote(rd, q.text, K, 7), hb = predict(bigB.model, P.viewB(q.text), q.text).probs;
  const b2 = hb.map((x, i) => (x + v[i]) / 2);
  return { h: t.h, tiny: t.top === q.topic, big: b.top === q.topic, big2: top(b2) === q.topic };
});
const n = rows.length, acc = (f) => rows.filter(f).length / n, cond = (a, b) => { const s = rows.filter(a); return s.length ? s.filter(b).length / s.length : null; };
const gate = stream(rows.map((r) => r.h), { prior: M.COORD.prior, k: M.COORD.k, W: M.COORD.W }).map((g) => g.route), nEsc = gate.filter(Boolean).length, r = (() => { let s = 1; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); })();
const marginFor = (key) => { let rand = 0; for (let k = 0; k < 200; k++) rand += rows.filter((x, i) => (r() < nEsc / n ? x[key] : x.tiny)).length / n; const withGate = rows.filter((x, i) => (gate[i] ? x[key] : x.tiny)).length / n; return { withGate, random: rand / 200, margin: withGate - rand / 200 }; };
const out = {
  note: 'after the sealed run; not a claim; the same 213 sealed held-out notes',
  n, escalated: nEsc, tinyAcc: acc((x) => x.tiny), bigAcc: acc((x) => x.big), big2Acc: acc((x) => x.big2),
  bigWrongGivenTinyWrong: cond((x) => !x.tiny, (x) => !x.big), bigWrongGivenTinyRight: cond((x) => x.tiny, (x) => !x.big),
  big2WrongGivenTinyWrong: cond((x) => !x.tiny, (x) => !x.big2), big2WrongGivenTinyRight: cond((x) => x.tiny, (x) => !x.big2),
  gateWithBig: marginFor('big'), gateWithBigOtherView: marginFor('big2'),
};
writeFileSync('data/diagnose-u2.json', JSON.stringify(out, null, 1) + '\n'); console.log(JSON.stringify(out));
