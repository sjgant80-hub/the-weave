// sealed-run.mjs — the measurement of the weave's wiring, claims U1–U4, U6–U9 (CLAIMS.md), on books no model was trained on.
//   node scripts/sealed-run.mjs [--set fresh|r1|dev] [--model data/models/weave-text.json] [--out data/run.json] [--only U1,U2]
// Round 3. The primary set is `fresh` (six books the earlier rounds never loaded); `r1` is round 1's and 2's set, run again as a frozen secondary check;
// `dev` is the development set. The corpus, the seeds, the models, the vertex-7 readings and the kernels are fixed by SEAL.json before the sealed run.
// The run records every number the page re-derives. Nothing here is tuned on a sealed set.
import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { loadSet } from './sets.mjs';
import { makeQuestion } from './qgen.mjs';
import { chunks } from '../src/text.mjs';
import * as M from '../src/mind.mjs';
import * as MEM from '../src/memory.mjs';
import * as TN from '../src/tiny.mjs';
import * as P from '../src/peer.mjs';
import * as R from '../src/recall.mjs';
import * as V7 from '../src/v7.mjs';
import { agree } from '../src/fastmem.mjs';
import { tokens } from '../src/gpucheck.mjs';
import { dec } from '../src/codec.mjs';
import { toBundle, fromBundle } from '../src/bundle.mjs';
import { lcg } from '../src/tiny.mjs';
import { G, ANSWER } from '../src/plan.mjs';
import TTT from '../vendor/organs/live-weights/ttt.mjs';
import { stream } from '../vendor/organs/femto-cube/coordinator.mjs';

const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i < 0 ? d : a[i + 1]; };
const SET = opt('--set', 'fresh'), MODEL = opt('--model', 'data/models/weave-text.json'), OUT = opt('--out', SET === 'fresh' ? 'data/run.json' : `data/run-${SET}.json`);
const ONLY = opt('--only', 'U1,U2,U3,U4,U6,U7,U8,U9').split(',');
export const CFG = { round: 3, set: SET, perBook: 80, seed: 'weave-' + SET, corpusSeed: 11, holdEvery: 3, session: { turns: 10, itemsPerTurn: 2, probes: 12 }, practise: { episodes: 60, steps: 500, seed: 5 }, questions: 60, anchors: 120, k: 40, recall: { answerable: 90, unanswerable: 90, seed: 'u8', turns: 10 }, speed: { notes: 60, turns: 24, cold: 8 } };
const sha = (b) => createHash('sha256').update(b).digest('hex');
const t0 = Date.now(), log = (...x) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s]`, ...x);
const model = TTT.fromJSON(JSON.parse(readFileSync(MODEL, 'utf8')));
const set = loadSet(SET), { books, topics, items, backlog, held } = set, corpus = set.corpus;
const run = { v: 'the-weave-run/2', cfg: CFG, at: new Date().toISOString(), model: sha(readFileSync(MODEL)), corpus: { set: SET, sha256: sha(corpus), topics, books: books.map((b) => b.pg), backlog: backlog.length, held: held.length, chars: backlog.reduce((s, x) => s + x.text.length, 0) } };
log('corpus', SET, topics.length, 'topics', backlog.length, 'backlog', held.length, 'held');
// vertex 7's readings of every note (scripts/v7-embed.mjs), by the SHA-256 of the note's text
const v7file = existsSync(`data/v7-${SET}-wasm.json`) ? `data/v7-${SET}-wasm.json` : `data/v7-${SET}.json`, v7data = existsSync(v7file) ? JSON.parse(readFileSync(v7file, 'utf8')) : null, keyOf = (t) => createHash('sha256').update(t).digest('hex').slice(0, 16);
const vecOf = (t) => { const e = v7data && v7data.notes[keyOf(t)]; return e ? { q: dec(e[2], Int8Array), s: e[0], T: e[1] } : null; };
if (v7data) { run.v7 = { file: v7file, sha256: sha(readFileSync(v7file)), model: v7data.model, runtime: v7data.runtime, layer: v7data.layer, maxlen: v7data.maxlen, notes: Object.keys(v7data.notes).length }; log('vertex 7 readings', run.v7.notes, run.v7.runtime); }
const withV7 = (m) => { if (!v7data) return m; M.attachV7(m, new Map(backlog.map((x) => [x.id, vecOf(x.text)]))); for (const q of held) M.setQuestionV7(m, q.text, vecOf(q.text)); return m; };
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
  // recall of earlier material: the characters of words (6+ letters) that the session has read before, from their third letter on. Round 4: the same session is made on EVERY
  // book of the set that has the notes for it (ten turns of two notes, twelve probes) and the characters are pooled: that pool is the U1R verdict (u1.recallAll); book 0's own is kept (u1.recall)
  const { encode } = await import('../vendor/organs/live-weights/tasks.mjs'), { engineOf } = await import('../src/fastmem.mjs');
  const recallOf = (m, probeItems, seenWords) => {
    const rc = { carried: 0, frozen: 0, reset: 0, n: 0 };
    for (const p of probeItems) {
      const txt = p.text, ids = encode(txt.replace(/\s+/g, ' ').trim() + '\n'), mask = new Uint8Array(ids.length);
      for (const w of txt.matchAll(/[A-Za-z]{6,}/g)) if (seenWords.has(w[0].toLowerCase())) for (let i = w.index + 2; i < w.index + w[0].length; i++) mask[i] = 1;
      for (const mode of ['carried', 'frozen', 'reset']) {
        const r = engineOf('fast')({ ...model, kind: mode === 'frozen' ? 'frozen' : 'ttt' }, { f32: true, from: mode === 'carried' ? m.snap : undefined });
        for (let t = 0; t + 1 < ids.length; t++) {
          const lg = r.step(ids[t], true); let mx = -Infinity; for (const x of lg) if (x > mx) mx = x; let sm = 0; for (const x of lg) sm += Math.exp(x - mx);
          if (mask[t + 1]) { rc[mode] += (Math.log(sm) + mx - lg[ids[t + 1]]) / Math.LN2; if (mode === 'carried') rc.n++; }
        }
      }
    }
    return rc;
  };
  const recall = recallOf(mem, probes, seen), pooled = { ...recall }, perBook = [{ book: books[0].pg, n: recall.n, carried: recall.carried / recall.n, frozen: recall.frozen / recall.n, reset: recall.reset / recall.n }];
  for (let tpc = 1; tpc < topics.length; tpc++) {
    const di = items.filter((x) => x.topic === tpc); if (di.length < S.turns * S.itemsPerTurn + S.probes) continue;
    const m2 = MEM.newMemory(model), seen2 = new Set();
    for (const it of di.slice(0, S.turns * S.itemsPerTurn)) { MEM.read(m2, it.text); for (const w of it.text.match(/[A-Za-z]{6,}/g) || []) seen2.add(w.toLowerCase()); }
    const rb = recallOf(m2, di.slice(S.turns * S.itemsPerTurn, S.turns * S.itemsPerTurn + S.probes), seen2);
    for (const k of ['carried', 'frozen', 'reset', 'n']) pooled[k] += rb[k];
    perBook.push({ book: books[tpc].pg, n: rb.n, carried: rb.carried / rb.n, frozen: rb.frozen / rb.n, reset: rb.reset / rb.n });
  }
  const late = curve.filter((c) => c.turn >= 3);
  run.u1 = { book: bk.pg, curve, last: curve[curve.length - 1], aheadShare: late.filter((c) => c.carried < c.frozen).length / late.length, recall: { n: recall.n, carried: recall.carried / recall.n, frozen: recall.frozen / recall.n, reset: recall.reset / recall.n }, recallAll: { books: perBook.length, n: pooled.n, carried: pooled.carried / pooled.n, frozen: pooled.frozen / pooled.n, reset: pooled.reset / pooled.n }, perBook };
  log('U1', JSON.stringify(curve[curve.length - 1]), JSON.stringify(run.u1.recall), 'pooled', JSON.stringify(run.u1.recallAll));
}

// ---- the mind over the whole backlog, read in order -----------------------------------------------------------------------------------
let full = null, practisedMind = null;
if (['U2', 'U4', 'U6', 'U7'].some((u) => ONLY.includes(u))) {
  full = withV7(M.newMind({ model, topics, items: backlog.map((x) => ({ ...x })), seed: 3 }));
  const t1 = Date.now(); M.readAll(full); log('read all', backlog.length, 'items', ((Date.now() - t1) / 1000).toFixed(1), 's');
}

// ---- U2: the router escalates only when it is unsure ---------------------------------------------------------------------------------------
if (ONLY.includes('U2')) {
  const tm = TN.tinyModel(full.tiny).model, rd = full.items.filter((x) => full.readIds.includes(x.id));
  const rows = held.map((q) => { const t = TN.answer(tm, q.text); return { q, h: t.h, tiny: t.top === q.topic }; });
  // the big node as the mind escalates to it: vertex 7's reading of the question blended with the in-tab big femto (src/mind.mjs ask). Three arms are recorded:
  // the in-tab big node alone (what rounds 1 and 2 escalated to), vertex 7's nearest-note vote alone, and the blend (the node the claim is judged on)
  const bigO = held.map((q) => M.ask(full, q.text, { force: 'big' })), oldA = held.map((q) => TN.bigAnswer(full.big.model, rd, q.text, full.K));
  const reader = v7data ? V7.fitReader(rd.map((x) => full.v7.vecs.get(x.id)), rd.map((x) => x.topic), full.K) : null;
  const v7A = reader ? held.map((q) => V7.readerAnswer(reader, full.v7.qs.get(q.text))) : null;
  const bigRight = bigO.map((o, i) => o.topic === held[i].topic), oldRight = oldA.map((o, i) => o.top === held[i].topic), v7Right = v7A ? v7A.map((p, i) => p.indexOf(Math.max(...p)) === held[i].topic) : null;
  const gate = stream(rows.map((r) => r.h), { prior: M.COORD.prior, k: M.COORD.k, W: M.COORD.W });
  const esc = gate.map((g) => g.route), nEsc = esc.filter(Boolean).length, n = held.length;
  const withGate = rows.map((r, i) => (esc[i] ? bigRight[i] : r.tiny)), r = lcg(77);
  let rand = 0; const reps = 200;
  for (let k = 0; k < reps; k++) { const pick = held.map(() => r() < nEsc / n); rand += acc(rows.map((x, i) => (pick[i] ? bigRight[i] : x.tiny))); }
  const opsT = held.map((q) => M.ops(full, q.text));
  const settled = rows.filter((_, i) => !esc[i]).map((x) => x.tiny), escalated = rows.filter((_, i) => esc[i]).map((x) => x.tiny);
  const cond = (right) => { const w = rows.map((x, i) => i).filter((i) => !rows[i].tiny), ok = rows.map((x, i) => i).filter((i) => rows[i].tiny); return { wrongGivenTinyWrong: w.filter((i) => !right[i]).length / w.length, wrongGivenTinyRight: ok.filter((i) => !right[i]).length / ok.length }; };
  run.u2 = { n, escalated: nEsc, tinyAcc: acc(rows.map((x) => x.tiny)), bigAcc: acc(bigRight), gateAcc: acc(withGate), randomAcc: rand / reps, tinyOnSettled: acc(settled), tinyOnEscalated: acc(escalated), bigOnEscalated: acc(bigRight.filter((_, i) => esc[i])),
    opsGate: opsT.reduce((s, o, i) => s + o.tiny + (esc[i] ? o.big : 0), 0), opsBig: opsT.reduce((s, o) => s + o.big, 0), opsTiny: opsT.reduce((s, o) => s + o.tiny, 0), tinyBytes: TN.tinyModel(full.tiny).bytes.length, bigBytes: full.big.bytes.length,
    v7: !!v7data, v7Bytes: v7data ? rd.length * (V7.DIM + 4) : 0, v7ModelBytes: 358343704,
    // what each arm of the node would have done on the same questions
    arms: { oldBigAcc: acc(oldRight), v7Acc: v7Right && acc(v7Right), blendAcc: acc(bigRight), oldGate: acc(rows.map((x, i) => (esc[i] ? oldRight[i] : x.tiny))), v7Gate: v7Right && acc(rows.map((x, i) => (esc[i] ? v7Right[i] : x.tiny))) },
    diag: { old: cond(oldRight), v7: v7Right && cond(v7Right), blend: cond(bigRight) } };
  log('U2', JSON.stringify(run.u2));
}

// ---- U3: the planner uses the memory ----------------------------------------------------------------------------------------------------------
if (ONLY.includes('U3')) {
  const mind = M.newMind({ model, topics, items: backlog.map((x) => ({ ...x })), seed: 3 });
  const pr = await M.practise(mind, CFG.practise); practisedMind = mind;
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
    for (const force of ['tiny', 'big']) for (const q of qs.slice(0, 10)) {
      const r = spawnSync(process.execPath, ['dist/weave-runner.mjs', 'dist/u4-bundle.json', '--ask', q.text, '--force', force, '--json'], { encoding: 'utf8', maxBuffer: 1 << 26 });
      out.push(r.stdout.trim()); ref.push(JSON.stringify(((o) => ({ topic: o.topic, p: o.p, h: o.h, escalated: o.escalated }))(M.ask(full, q.text, { force }))));
    }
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
// ---- U8: grounded recall — the notes quoted, or an honest "I don't have that" ----------------------------------------------------------------------------
if (ONLY.includes('U8')) {
  const C = CFG.recall, even = (xs, n) => Array.from({ length: n }, (_, i) => xs[Math.floor((i * xs.length) / n)]);
  const ix = R.buildIndex(backlog), qa = even(backlog, C.answerable).map((n) => makeQuestion(n, C.seed)).filter(Boolean), qu = even(set.other.items, C.unanswerable).map((n) => makeQuestion(n, C.seed)).filter(Boolean);
  let answered = 0, names = 0, grounded = 0, invented = 0, cited = 0; const sample = [];
  for (const q of qa) {
    const r = R.recall(ix, backlog, topics, q.text), v = R.verdict(r, backlog, q.text);
    if (!r.refused) { answered++; if (v.quotesOk && v.cited && v.inNamedNote) grounded++; if (v.cited) cited++; }
    if (r.source && r.source.id === q.id) names++;
    if (!v.quotesOk) invented++;
    if (sample.length < 4) sample.push({ q: q.text, answer: r.answer.slice(0, 260), refused: r.refused, right: !!(r.source && r.source.id === q.id) });
  }
  let refused = 0, sampleNo = [];
  for (const q of qu) {
    const r = R.recall(ix, backlog, topics, q.text), v = R.verdict(r, backlog, q.text);
    if (r.refused) refused++;
    if (!v.quotesOk) invented++;
    if (sampleNo.length < 4) sampleNo.push({ q: q.text, answer: r.answer.slice(0, 260), refused: r.refused });
  }
  // the turn: the planner's answer, the recall, and the memory writing the question and the note it recalled. Ten turns on two minds built the same way
  // (a scripted planner that answers at once, so the check is the recall and the write, not the planner): the memory changes every turn, and the two minds end identical.
  const answerNow = async (mind) => ({ z0: M.stateOf(mind), rel: new Float64Array(G), goal: null, seq: [ANSWER], cost: 0, action: ANSWER });
  const mkTurn = () => { const m = withV7(M.newMind({ model, topics, items: backlog.map((x) => ({ ...x })), seed: 3 })); M.readItems(m, m.items.slice(0, 60), true); return m; };
  const A = mkTurn(), B = mkTurn(), turnQs = qa.slice(0, C.turns), outA = [], outB = []; let adapted = 0;
  for (const q of turnQs) {
    const before = JSON.stringify(Array.from(A.mem.snap.M1.slice(0, 64))), ra = await M.turn(A, q.text, { decideFn: answerNow }), rb = await M.turn(B, q.text, { decideFn: answerNow });
    if (JSON.stringify(Array.from(A.mem.snap.M1.slice(0, 64))) !== before && ra.wrote.length >= 1) adapted++;
    outA.push(JSON.stringify([ra.recall.answer, ra.wrote])); outB.push(JSON.stringify([rb.recall.answer, rb.wrote]));
  }
  const same = outA.every((x, i) => x === outB[i]) && JSON.stringify(MEM.toJSON(A.mem)) === JSON.stringify(MEM.toJSON(B.mem));
  run.u8 = { nAnswerable: qa.length, nUnanswerable: qu.length, answered: answered / qa.length, namesSource: names / qa.length, grounded: answered ? grounded / answered : 0, cited: answered ? cited / answered : 0, refused: refused / qu.length, refusedBare: 0, invented,
    turns: turnQs.length, turnsAdapted: adapted / turnQs.length, turnsSame: same ? 1 : 0, minCoverage: R.MIN_COVERAGE, sample, sampleNo };
  log('U8', JSON.stringify({ ...run.u8, sample: undefined, sampleNo: undefined }));
}

// ---- U9: speed — the same turn, the round-2 mechanism and this one, on this machine, in this run ------------------------------------------------------------------
if (ONLY.includes('U9')) {
  const S = CFG.speed, even = (xs, n) => Array.from({ length: n }, (_, i) => xs[Math.floor((i * xs.length) / n)]), sec = (t) => (performance.now() - t) / 1000, med = (xs) => xs.slice().sort((p, q) => p - q)[Math.floor(xs.length / 2)];
  const mk = (engine) => withV7(M.newMind({ model, topics, items: backlog.map((x) => ({ ...x })), seed: 3, engine }));
  // the read: the memory reads the same S.notes notes, as the round-2 mechanism (the vendored kernel itself) and as this build (fastmem)
  const readRate = (engine) => { const m = mk(engine), t = performance.now(); M.readItems(m, m.items.slice(0, S.notes), false); return m.spent / sec(t); };
  const baselineReadRate = readRate('gated'), rate = readRate('fast');
  // the turn: both minds have read every note; the planner is the one the U3 run practised (the world model does not depend on the memory engine)
  const world = practisedMind ? practisedMind.world : (await (async () => { const m = mk('fast'); await M.practise(m, { episodes: 20, steps: 300, seed: 5 }); return m.world; })());
  const nm = mk('fast'), bm = mk('gated'); M.readAll(nm); M.readAll(bm); nm.world = world; bm.world = world; bm.shared = { fresh: new Map() };
  const qs = even(held, S.turns), tNew = [], tOld = [];
  for (const [i, q] of qs.entries()) {
    let t = performance.now(); await M.turn(nm, q.text, { key: 100 + i }); tNew.push(sec(t));
    t = performance.now(); await M.respond(bm, q.text, { key: 100 + i }); tOld.push(sec(t));
  }
  // a cold mind: the planner reads what it needs, so the turn includes reading
  const cq = even(held, S.cold), cNew = [], cOld = [];
  for (const [i, q] of cq.entries()) {
    const a1 = M.cold(nm), b1 = M.cold(bm); a1.world = world; b1.world = world; a1.shared = nm.shared; b1.shared = bm.shared;
    let t = performance.now(); await M.turn(a1, q.text, { key: 100 + i }); cNew.push(sec(t));
    t = performance.now(); await M.respond(b1, q.text, { key: 100 + i }); cOld.push(sec(t));
  }
  const ids = tokens(backlog[3].text + ' ' + backlog[40].text + ' ' + backlog[200].text), ag = agree(model, ids);
  run.u9 = { n: tNew.length, median: med(tNew), baselineMedian: med(tOld), mean: tNew.reduce((x, y) => x + y, 0) / tNew.length, baselineMean: tOld.reduce((x, y) => x + y, 0) / tOld.length, max: Math.max(...tNew), baselineMax: Math.max(...tOld),
    medianCold: med(cNew), baselineMedianCold: med(cOld), readRate: rate, baselineReadRate, readChars: S.notes, agreeLogit: ag.logit, agreeState: ag.state, agreeOk: ag.ok, node: process.version, cpus: (await import('node:os')).cpus().length,
    note: 'a turn is: the planner looks and reads what it needs, the question is filed (tiny node, vertex 7 when unsure), the notes are searched and the best one quoted, the memory reads the question and that note. The round-2 turn is the planner and the filing only. Vertex 7\'s own reading of an escalated question is not in these times: the sealed run holds it ahead of time (median ' + (v7data ? 'see v7 file' : 'n/a') + ').' };
  log('U9', JSON.stringify(run.u9));
}
run.seconds = Math.round((Date.now() - t0) / 1000);
mkdirSync('data', { recursive: true }); writeFileSync(OUT, JSON.stringify(run));
log('wrote', OUT);
