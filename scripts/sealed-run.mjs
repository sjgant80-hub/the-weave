// sealed-run.mjs — the measurement of the weave's wiring, claims U1–U7 (CLAIMS.md), on books no model was trained on.
//   node scripts/sealed-run.mjs [--bin seal|dev] [--model data/models/weave-text.json] [--out data/run.json] [--only U1,U2]
// The corpus, the seeds, the models and the kernels are fixed by SEAL.json before the sealed run. The run records every number the page
// re-derives. Nothing here is tuned on the sealed bin: `--bin dev` is the development run on other books.
import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { pickBooks, corpusText } from '../tools/corpus.mjs';
import { parseCorpus, holdout, chunks } from '../src/text.mjs';
import * as M from '../src/mind.mjs';
import * as MEM from '../src/memory.mjs';
import * as TN from '../src/tiny.mjs';
import * as P from '../src/peer.mjs';
import { toBundle, fromBundle } from '../src/bundle.mjs';
import { lcg } from '../src/tiny.mjs';
import { G, ANSWER } from '../src/plan.mjs';
import TTT from '../vendor/organs/live-weights/ttt.mjs';
import { stream } from '../vendor/organs/femto-cube/coordinator.mjs';

const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i < 0 ? d : a[i + 1]; };
const BIN = opt('--bin', 'seal'), MODEL = opt('--model', 'data/models/weave-text.json'), OUT = opt('--out', BIN === 'seal' ? 'data/run.json' : 'data/dev-run.json');
const ONLY = opt('--only', 'U1,U2,U3,U4,U6,U7').split(',');
export const CFG = { round: 2, bin: BIN, books: 8, perBook: 80, minParas: 250, seed: 'weave-' + BIN, corpusSeed: 11, holdEvery: 3, session: { turns: 10, itemsPerTurn: 2, probes: 12 }, practise: { episodes: 60, steps: 500, seed: 5 }, questions: 60, anchors: 120, k: 40 };
const sha = (b) => createHash('sha256').update(b).digest('hex');
const t0 = Date.now(), log = (...x) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s]`, ...x);
const model = TTT.fromJSON(JSON.parse(readFileSync(MODEL, 'utf8')));
const index = JSON.parse(readFileSync('data/books-index.json', 'utf8'));
const books = pickBooks(index, BIN, CFG.seed, CFG.books, CFG.minParas).map((b) => ({ ...b, title: `${b.title.slice(0, 40)} ${b.pg}` }));
const corpus = corpusText(books, CFG.perBook, CFG.corpusSeed);
const { topics, items } = parseCorpus(corpus);
const { read: backlog, held } = holdout(items, 'weave', CFG.holdEvery);
const run = { v: 'the-weave-run/1', cfg: CFG, at: new Date().toISOString(), model: sha(readFileSync(MODEL)), corpus: { sha256: sha(corpus), topics, books: books.map((b) => b.pg), backlog: backlog.length, held: held.length, chars: backlog.reduce((s, x) => s + x.text.length, 0) } };
log('corpus', topics.length, 'topics', backlog.length, 'backlog', held.length, 'held');
const acc = (rows) => (rows.length ? rows.filter(Boolean).length / rows.length : 0);

// ---- U1: the memory is carried between turns ---------------------------------------------------------------------------------------
if (ONLY.includes('U1')) {
  const S = CFG.session, bk = books[0], docItems = items.filter((x) => x.topic === 0);
  const turnsItems = docItems.slice(0, S.turns * S.itemsPerTurn), probes = docItems.slice(S.turns * S.itemsPerTurn, S.turns * S.itemsPerTurn + S.probes);
  const mem = MEM.newMemory(model), curve = [];
  const bits = (m, mode) => { let b = 0, n = 0, r = 0; for (const p of probes) { const x = MEM.probe(m, p.text, mode); b += x.bits * x.n; n += x.n; r += x.right; } return { bits: b / n, acc: r / n }; };
  const seen = new Set();
  for (let t = 0; t <= S.turns; t++) {
    if (t > 0) for (const it of turnsItems.slice((t - 1) * S.itemsPerTurn, t * S.itemsPerTurn)) { MEM.read(mem, it.text); for (const w of it.text.match(/[A-Za-z]{6,}/g) || []) seen.add(w.toLowerCase()); }
    const c = bits(mem, 'carried'), f = bits(mem, 'frozen'), r = bits(mem, 'fresh');
    curve.push({ turn: t, chars: mem.chars, carried: c.bits, frozen: f.bits, reset: r.bits, carriedAcc: c.acc, frozenAcc: f.acc, resetAcc: r.acc });
  }
  // recall of earlier material: the characters of words (6+ letters) that the session has read before, from their third letter on
  const recall = { carried: 0, frozen: 0, reset: 0, n: 0 };
  const { encode } = await import('../vendor/organs/live-weights/tasks.mjs');
  for (const p of probes) {
    const txt = p.text, ids = encode(txt.replace(/\s+/g, ' ').trim() + '\n'), mask = new Uint8Array(ids.length);
    for (const m of txt.matchAll(/[A-Za-z]{6,}/g)) if (seen.has(m[0].toLowerCase())) for (let i = m.index + 2; i < m.index + m[0].length; i++) mask[i] = 1;
    for (const mode of ['carried', 'frozen', 'reset']) {
      const { runner } = await import('../vendor/organs/live-weights/fused.mjs');
      const r = runner({ ...model, kind: mode === 'frozen' ? 'frozen' : 'ttt' }, { f32: true, from: mode === 'carried' ? mem.snap : undefined });
      for (let t = 0; t + 1 < ids.length; t++) {
        const lg = r.step(ids[t], true); let mx = -Infinity; for (const x of lg) if (x > mx) mx = x; let s = 0; for (const x of lg) s += Math.exp(x - mx);
        if (mask[t + 1]) { recall[mode] += (Math.log(s) + mx - lg[ids[t + 1]]) / Math.LN2; if (mode === 'carried') recall.n++; }
      }
    }
  }
  const late = curve.filter((c) => c.turn >= 3);
  run.u1 = { book: bk.pg, curve, last: curve[curve.length - 1], aheadShare: late.filter((c) => c.carried < c.frozen).length / late.length, recall: { n: recall.n, carried: recall.carried / recall.n, frozen: recall.frozen / recall.n, reset: recall.reset / recall.n } };
  log('U1', JSON.stringify(curve[curve.length - 1]), JSON.stringify(run.u1.recall));
}

// ---- the mind over the whole backlog, read in order -----------------------------------------------------------------------------------
let full = null;
if (['U2', 'U4', 'U6', 'U7'].some((u) => ONLY.includes(u))) {
  full = M.newMind({ model, topics, items: backlog.map((x) => ({ ...x })), seed: 3 });
  const t1 = Date.now(); M.readAll(full); log('read all', backlog.length, 'items', ((Date.now() - t1) / 1000).toFixed(1), 's');
}

// ---- U2: the router escalates only when it is unsure ---------------------------------------------------------------------------------------
if (ONLY.includes('U2')) {
  const rows = held.map((q) => { const t = TN.answer(TN.tinyModel(full.tiny).model, q.text); return { q, h: t.h, tiny: t.top === q.topic }; });
  const rd = full.items.filter((x) => full.readIds.includes(x.id));
  const bigRight = held.map((q) => { if (!full.big) full.big = TN.fitHidden(TN.rowsOf(rd), full.K, full.seed + 99); return TN.bigAnswer(full.big.model, rd, q.text, full.K).top === q.topic; });
  const gate = stream(rows.map((r) => r.h), { prior: M.COORD.prior, k: M.COORD.k, W: M.COORD.W });
  const esc = gate.map((g) => g.route), nEsc = esc.filter(Boolean).length, n = held.length;
  const withGate = rows.map((r, i) => (esc[i] ? bigRight[i] : r.tiny)), r = lcg(77);
  let rand = 0; const reps = 200;
  for (let k = 0; k < reps; k++) { const pick = held.map(() => r() < nEsc / n); rand += acc(rows.map((x, i) => (pick[i] ? bigRight[i] : x.tiny))); }
  const opsT = held.map((q) => M.ops(full, q.text));
  const settled = rows.filter((_, i) => !esc[i]).map((x) => x.tiny), escalated = rows.filter((_, i) => esc[i]).map((x) => x.tiny);
  run.u2 = { n, escalated: nEsc, tinyAcc: acc(rows.map((x) => x.tiny)), bigAcc: acc(bigRight), gateAcc: acc(withGate), randomAcc: rand / reps, tinyOnSettled: acc(settled), tinyOnEscalated: acc(escalated), bigOnEscalated: acc(bigRight.filter((_, i) => esc[i])),
    opsGate: opsT.reduce((s, o, i) => s + o.tiny + (esc[i] ? o.big : 0), 0), opsBig: opsT.reduce((s, o) => s + o.big, 0), opsTiny: opsT.reduce((s, o) => s + o.tiny, 0), tinyBytes: TN.tinyModel(full.tiny).bytes.length, bigBytes: full.big.bytes.length };
  log('U2', JSON.stringify(run.u2));
}

// ---- U3: the planner uses the memory ----------------------------------------------------------------------------------------------------------
if (ONLY.includes('U3')) {
  const mind = M.newMind({ model, topics, items: backlog.map((x) => ({ ...x })), seed: 3 });
  const pr = await M.practise(mind, CFG.practise);
  log('practise', JSON.stringify(pr));
  // round 2: the questions are spread evenly over all the held-out notes (round 1 took the first 60 by number, which are the first topics only)
  const Q = Array.from({ length: CFG.questions }, (_, i) => held[Math.floor((i * held.length) / CFG.questions)]), grp = (q) => mind.groupOf[q.topic], per = [];
  let readAllAcc = null;
  if (full) { const rows = Q.map((q) => { const x = M.ask(full, q.text, { force: 'big' }); return x && x.topic === q.topic; }); readAllAcc = acc(rows); }
  for (const [i, q] of Q.entries()) {
    const c = M.cold(mind); c.world = mind.world; c.shared = mind.shared;
    const d0 = await M.decide(c, q.text, 100 + i);                    // cold: nothing read
    const r = await M.respond(c, q.text, { key: 100 + i });
    const planned = r.answer && r.answer.topic === q.topic, spent = c.spent;
    // matched-cost random reading
    const rr = lcg(900 + i), b = M.cold(mind);
    while (b.spent < spent && b.nGroups) { const g = Math.floor(rr() * b.nGroups), ch = M.nextChunk(b, g); if (!ch.length) { if (!Array.from({ length: b.nGroups }, (_, k) => M.nextChunk(b, k).length).some(Boolean)) break; continue; } M.readItems(b, ch, true); }
    const ra = M.ask(b, q.text), randomRight = !!(ra && ra.topic === q.topic);
    // warm: the question's own group read in full, then the planner looks again
    const w = M.cold(mind); w.world = mind.world; w.shared = mind.shared;
    for (let g2 = grp(q), ch; (ch = M.nextChunk(w, g2)).length;) M.readItems(w, ch, true);
    const d1 = await M.decide(w, q.text, 100 + i);
    per.push({ i, group: grp(q), coldFirst: d0.action, coldPlan: d0.seq, warmFirst: d1.action, warmPlan: d1.seq, planned, randomRight, spent, steps: r.trace.length, firstRead: r.trace[0].action });
  }
  // the ablation: the same mind, practised and asked again with the memory's familiarity hidden from the planner
  const blind = M.newMind({ model, topics, items: backlog.map((x) => ({ ...x })), seed: 3 }); blind.noFam = true;
  await M.practise(blind, CFG.practise);
  const blindRows = [];
  for (const [i, q] of Q.entries()) { const c = M.cold(blind); c.world = blind.world; c.shared = blind.shared; const r = await M.respond(c, q.text, { key: 100 + i }); blindRows.push({ right: !!(r.answer && r.answer.topic === q.topic), spent: c.spent }); }
  const coldRead = per.filter((x) => x.coldFirst < ANSWER), n = per.length;
  run.u3 = { n, logs: pr.logs, worldLoss: pr.loss, plannedAcc: acc(per.map((x) => x.planned)), randomAcc: acc(per.map((x) => x.randomRight)), meanSpent: per.reduce((s, x) => s + x.spent, 0) / n, readAllChars: backlog.reduce((s, x) => s + x.text.length, 0), readAllAcc,
    blindAcc: acc(blindRows.map((x) => x.right)), blindSpent: blindRows.reduce((s, x) => s + x.spent, 0) / n,
    coldReads: coldRead.length / n, coldRightGroup: per.filter((x) => x.coldFirst === x.group).length / n, warmAnswers: per.filter((x) => x.warmFirst === ANSWER).length / n, coldAnswers: per.filter((x) => x.coldFirst === ANSWER).length / n, per };
  log('U3', JSON.stringify({ ...run.u3, per: undefined }));
}

// ---- U4: the export reloads the whole mind ---------------------------------------------------------------------------------------------------------
if (ONLY.includes('U4')) {
  const tongueDims = P.vocab(full.K);
  const b0 = toBundle(full, { tongue: null, peer: null }), text = JSON.stringify(b0), back = fromBundle(JSON.parse(text));
  const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
  const qs = Array.from({ length: 30 }, (_, i) => held[Math.floor((i * held.length) / 30)]);
  const answers = qs.map((q) => same(M.ask(full, q.text, { force: 'tiny' }), M.ask(back.mind, q.text, { force: 'tiny' })));
  const bigSame = qs.slice(0, 10).map((q) => same(M.ask(full, q.text, { force: 'big' }), M.ask(back.mind, q.text, { force: 'big' })));
  // read three more notes in both; the memory, the tiny node and the gate must stay identical
  const more = held.slice(30, 33), a1 = { ...full, mem: { ...full.mem }, readIds: full.readIds.slice(), tiny: { ...full.tiny, W: full.tiny.W.slice(), G: full.tiny.G.slice(), b: full.tiny.b.slice(), Gb: full.tiny.Gb.slice() }, coord: { ...full.coord } };
  const a2 = back.mind; for (const m of [a1, a2]) { M.readItems(m, more.map((x, k) => ({ ...x, id: 90000 + k })), true); }
  const memSame = same(MEM.toJSON(a1.mem), MEM.toJSON(a2.mem)), tinySame = Buffer.compare(Buffer.from(a1.tiny.W.buffer), Buffer.from(a2.tiny.W.buffer)) === 0;
  const flipped = text.replace('"sha256":"' + b0.sha256.slice(0, 4), '"sha256":"0000'), tamper = fromBundle(JSON.parse(flipped)) === null && fromBundle(JSON.parse(text.replace(backlog[0].text.slice(0, 12), 'XXXXXXXXXXXX'))) === null;
  mkdirSync('dist', { recursive: true }); writeFileSync('dist/u4-bundle.json', text);
  run.u4 = { bytes: text.length, answersSame: acc(answers), bigSame: acc(bigSame), n: qs.length, memorySame: memSame, tinySame, tamperRefused: tamper, sha256: b0.sha256 };
  if (existsSync('dist/weave-runner.mjs')) {
    const out = [], ref = [];
    for (const q of qs.slice(0, 10)) { const r = spawnSync(process.execPath, ['dist/weave-runner.mjs', 'dist/u4-bundle.json', '--ask', q.text, '--force', 'tiny', '--json'], { encoding: 'utf8', maxBuffer: 1 << 26 }); out.push(r.stdout.trim()); ref.push(JSON.stringify(((o) => ({ topic: o.topic, p: o.p, h: o.h, escalated: o.escalated }))(M.ask(full, q.text, { force: 'tiny' })))); }
    run.u4.runnerSame = out.filter((x, i) => x === ref[i]).length / out.length;
  }
  log('U4', JSON.stringify(run.u4));
}

// ---- U6 + U7: the second node, the one rotation, the private tongue -------------------------------------------------------------------------------
if (ONLY.includes('U6') || ONLY.includes('U7')) {
  const K = full.K, r = lcg(31), shuffle = (xs) => { const b = xs.slice(); for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
  const sh = shuffle(backlog), anchors = sh.slice(0, CFG.anchors), restA = sh.slice(CFG.anchors, CFG.anchors + (sh.length - CFG.anchors) / 2), restB = sh.slice(CFG.anchors + (sh.length - CFG.anchors) / 2);
  const nodeA = P.makeNode([...anchors, ...restA], K, 21, TN.feats), nodeB = P.makeNode([...anchors, ...restB], K, 22, P.viewB);
  const st = P.stitch(anchors.map((x) => P.vec(nodeA, x.text)), anchors.map((x) => P.vec(nodeB, x.text)), CFG.k);
  const vA = held.map((q) => P.inA(st, P.vec(nodeA, q.text))), vB = held.map((q) => P.vec(nodeB, q.text)), vBA = vB.map((v) => P.bToA(st, v));
  const rot = P.retrieval(vBA, vA), raw = P.retrieval(vB.map((v) => v.slice(0, vA[0].length)), vA);
  const labelsA = [...anchors, ...restA].map((x) => x.topic), cA = P.centroids([...anchors, ...restA].map((x) => P.inA(st, P.vec(nodeA, x.text))), labelsA, K);
  const ownA = acc(held.map((q, i) => P.classify(cA, vA[i]).topic === q.topic)), viaB = acc(held.map((q, i) => P.classify(cA, vBA[i]).topic === q.topic)), unrot = acc(held.map((q, i) => P.classify(cA, vB[i].slice(0, vA[0].length)).topic === q.topic));
  run.u7 = { n: held.length, anchors: anchors.length, k: st.k, r1: rot.top1, r5: rot.top5, r1Unrotated: raw.top1, chance: 1 / held.length, ownAcc: ownA, viaRotationAcc: viaB, unrotatedAcc: unrot };
  log('U7', JSON.stringify(run.u7));
  // the tongue: traffic is the two nodes' real messages about the held-out notes: A asks, B answers
  const dims = P.vocab(K), traffic = [];
  const rd = full.items.filter((x) => full.readIds.includes(x.id)), cB = P.centroids([...anchors, ...restB].map((x) => P.inA(st, P.vec(nodeB, x.text) && P.bToA(st, P.vec(nodeB, x.text)))), [...anchors, ...restB].map((x) => x.topic), K);
  for (const q of held) {
    const o = M.ask(full, q.text, { force: 'tiny' }), v = P.bToA(st, P.vec(nodeB, q.text)), ans = P.classify(cA, v);
    traffic.push(P.msg('ask', o.topic, o.p, o.ops.tiny), P.msg('answer', ans.topic < 0 ? 0 : ans.topic, Math.max(0, Math.min(1, ans.sim)), o.ops.tiny));
  }
  const grown = P.grow(dims, traffic.slice(0, 100)), plain = { signs: grown.signs, nests: {} };
  let lossless = 0; for (const m of traffic) { const back = P.receive(grown, dims, P.send(grown, dims, m)); if (JSON.stringify(back) === JSON.stringify(m)) lossless++; }
  run.u6 = { messages: traffic.length, lossless: lossless / traffic.length, ratioGrown: P.ratio(dims, traffic, grown), ratioPlain: P.ratio(dims, traffic, plain), nests: Object.keys(grown.nests).length, bytesPerMessage: traffic.reduce((s, m) => s + P.send(grown, dims, m).length, 0) / traffic.length, englishBytes: traffic.reduce((s, m) => s + new TextEncoder().encode(dims.map((d) => m[d.name]).join(' ')).length, 0) / traffic.length };
  log('U6', JSON.stringify(run.u6));
}
run.seconds = Math.round((Date.now() - t0) / 1000);
mkdirSync('data', { recursive: true }); writeFileSync(OUT, JSON.stringify(run));
log('wrote', OUT);
