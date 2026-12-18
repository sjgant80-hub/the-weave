// mind.mjs — the weave: one mind that holds the five organs and passes state between them.
//   MEMORY   (live-weights)   memory.read: what the mind reads is written into its fast weights and carried to the next turn
//   ROUTER   (femto-cube)     ask: the tiny node answers; the coordinator reads its entropy against its own baseline and hands the
//                             unsure ones to the big node
//   PLANNER  (world-engine)   respond: the mind looks at its own memory state, imagines which notes to read before it answers, reads
//                             them, looks again, and answers when the plan says answer
//   TONGUE, ALIGNMENT         peer.mjs: a second node, one rotation, a private cube code
//   READER   (vertex 7)       v7: when the router escalates, the question is read by femto-cube's vertex 7 (an int8 roberta-large the page loads on
//                             demand) and answered by the notes it is nearest to in that reader's space; it knows English the notes do not teach
//   RECALL   (grounded chat)  recall.mjs: the notes searched, the best one quoted and named, or an honest refusal; the turn writes what it recalled into the memory
// A mind is plain data plus these functions. Pure and deterministic: the same corpus, model and seed give the same mind.
import { newMemory, read as memRead, probe, familiarity } from './memory.mjs';
import { newTiny, fitRows, rowsOf, tinyModel, answer, fitHidden, bigAnswer, blend, fromProbs, vote, neighbours, feats, D, H } from './tiny.mjs';
import { fitReader, readerAnswer, opsOf } from './v7.mjs';
import { buildIndex, recall } from './recall.mjs';
import { baseline, observe, threshold } from '../vendor/organs/femto-cube/coordinator.mjs';
import { G, ANSWER, K as ZK, SPENT, DONE, startState, goalFor, newWorld, trainWorld, choose, imagine } from './plan.mjs';
import { lcg } from './tiny.mjs';
import { normalize, cosine } from '../vendor/organs/platonic-stitch/kernel.mjs';

export const READ_CHARS = 1000;
export const SPENT_SCALE = 5000;
export const PROBE_CHARS = 220;
export const MAX_STEPS = 5;
export const COORD = { prior: { mean: 0.45, sd: 0.2, n: 5 }, k: 0, W: 50 };   // fixed on the development books, before the seal

/** groupTopics(items, K, nGroups, seed) → groupOf[topic] — each topic in one of at most nGroups groups of like topics (identity when K ≤ nGroups).
 *  A topic is the unit vector of its notes' bucket counts; the centres are chosen farthest first, then eight rounds of k-means by cosine. */
export function groupTopics(items, K, nGroups, seed) {
  if (K <= nGroups) return Array.from({ length: K }, (_, t) => t);
  const sums = Array.from({ length: K }, () => new Float64Array(D));
  for (const it of items) for (const i of it.idx || (it.idx = feats(it.text))) sums[it.topic][i] += 1;
  const cent = sums.map((v) => normalize(v)), r = lcg(seed), centres = [Math.floor(r() * K)];
  while (centres.length < nGroups) {
    let best = -1, bd = Infinity;
    for (let t = 0; t < K; t++) {
      if (centres.includes(t)) continue;
      const m = Math.max(...centres.map((c) => cosine(cent[t], cent[c])));
      if (m < bd) { bd = m; best = t; }
    }
    centres.push(best);
  }
  const nearest = (v, anchors) => { let b = 0; anchors.forEach((a, g) => { if (a && cosine(v, a) > cosine(v, anchors[b])) b = g; }); return b; };
  let groupOf = cent.map((v) => nearest(v, centres.map((c) => cent[c])));
  for (let iter = 0; iter < 8; iter++) {
    const mean = Array.from({ length: nGroups }, () => null);
    cent.forEach((v, t) => { const g = groupOf[t]; mean[g] = mean[g] ? mean[g].map((x, i) => x + v[i]) : Array.from(v); });
    groupOf = cent.map((v) => nearest(v, mean));
  }
  return groupOf;
}

/** newMind({ model, topics, items, seed }) → a mind over the user's backlog: nothing read yet, a tiny node that knows nothing, no world model */
export function newMind({ model, topics, items, seed = 1, engine = 'fast' }) {
  const K = topics.length, memory = newMemory(model, engine);
  if (!memory || K < 2) return null;
  for (const it of items) it.idx = feats(it.text);
  const groupOf = groupTopics(items, K, G, seed), nGroups = Math.max(...groupOf) + 1;
  const probes = Array.from({ length: nGroups }, (_, g) => items.filter((it) => groupOf[it.topic] === g && it.text.length >= 120).slice(0, 2).map((it) => ({ id: it.id, topic: it.topic, text: it.text.slice(0, PROBE_CHARS) })));
  return {
    seed, K, topics, items, groupOf, nGroups, probes, mem: memory, shared: { fresh: new Map() },
    readIds: [], spent: 0, tiny: newTiny(K), big: null, world: null,
    coord: baseline(COORD.prior), asked: 0, escalated: 0, v7: null,
  };
}

/** cold(mind) → the same corpus, model and probes, with an empty memory and nothing read (what the planner practises on) */
export function cold(mind) {
  return { ...mind, mem: newMemory(mind.mem.model, mind.mem.engine), readIds: [], spent: 0, tiny: newTiny(mind.K), big: null, coord: baseline(COORD.prior), asked: 0, escalated: 0, v7: mind.v7 ? { vecs: mind.v7.vecs, qs: mind.v7.qs, rd: null, rdN: 0 } : null };
}

const unread = (mind, g) => { const done = new Set(mind.readIds); return mind.items.filter((it) => mind.groupOf[it.topic] === g && !done.has(it.id)); };
const readItemsOf = (mind) => { const done = new Set(mind.readIds); return mind.items.filter((it) => done.has(it.id)); };

/** nextChunk(mind, g) → the next unread notes of group g, about READ_CHARS characters (none when the group is read) */
export function nextChunk(mind, g) {
  const out = []; let n = 0;
  for (const it of unread(mind, g)) { out.push(it); n += it.text.length; if (n >= READ_CHARS) break; }
  return out;
}

/** learn(mind) → the tiny node trains on everything read so far (two AdaGrad passes) and the big node is dropped, to be built again on demand */
export function learn(mind) {
  fitRows(mind.tiny, rowsOf(readItemsOf(mind)), 2, mind.seed + mind.readIds.length);
  mind.big = null; if (mind.v7) mind.v7.rd = null;
  return mind;
}

/** readItems(mind, items, learn) → the memory reads each item in turn and, when learn, the tiny node trains on everything read so far */
export function readItems(mind, items, doLearn = true) {
  let bits = 0, n = 0;
  for (const it of items) {
    const r = memRead(mind.mem, it.text);
    if (r) { bits += r.bits * r.n; n += r.n; }
    mind.readIds.push(it.id); mind.spent += it.text.length;
  }
  if (doLearn && items.length) learn(mind);
  return { bits: n ? bits / n : 0, n };
}

/** readItemsWith(mind, items, doLearn, reader) → readItems with the memory read by reader(mem, text) → { bits, n } | null, which may be async: the page
 *  reads on the GPU through this. Same bookkeeping, same result shape. */
export async function readItemsWith(mind, items, doLearn, reader) {
  let bits = 0, n = 0;
  for (const it of items) {
    const r = await reader(mind.mem, it.text);
    if (r) { bits += r.bits * r.n; n += r.n; }
    mind.readIds.push(it.id); mind.spent += it.text.length;
  }
  if (doLearn && items.length) learn(mind);
  return { bits: n ? bits / n : 0, n };
}

/** readAll(mind) → read every item of the backlog, in order, then learn once */
export function readAll(mind) {
  const done = new Set(mind.readIds);
  return readItems(mind, mind.items.filter((it) => !done.has(it.id)), true);
}

// ---- the state the planner looks at -------------------------------------------------------------------------------------------
function freshBits(mind, p) {
  if (!mind.shared.fresh.has(p.id)) mind.shared.fresh.set(p.id, probe(mind.mem, p.text, 'fresh').bits);
  return mind.shared.fresh.get(p.id);
}
/** fams(mind) → the memory's familiarity with each group: the mean of (fresh − carried) / fresh over the group's probes */
export function fams(mind) {
  if (mind.noFam) return Array.from({ length: G }, () => 0);   // the ablation: the planner is not shown the memory's familiarity
  return Array.from({ length: G }, (_, g) => {
    const ps = g < mind.nGroups ? mind.probes[g] : [];
    if (!ps.length || !mind.mem.snap) return 0;
    let s = 0; for (const p of ps) { const f = freshBits(mind, p); s += (f - probe(mind.mem, p.text, 'carried').bits) / f; }
    return s / ps.length;
  });
}
/** ready(mind) → how ready the mind is for each group: the tiny node's probability of the right topic on the group's probe notes, above chance */
export function ready(mind) {
  const tm = mind.readIds.length ? tinyModel(mind.tiny) : null;
  return Array.from({ length: G }, (_, g) => {
    const ps = g < mind.nGroups ? mind.probes[g] : [];
    if (!ps.length || !tm) return 0;
    let s = 0; for (const p of ps) s += answer(tm.model, p.text).probs[p.topic];
    return Math.max(0, (s / ps.length - 1 / mind.K) / (1 - 1 / mind.K));
  });
}
/** stateOf(mind) → z: readiness and familiarity of each group, the reading spent, answered = 0 */
export function stateOf(mind) {
  const z = startState(ready(mind), fams(mind));
  z[SPENT] = Math.min(1, mind.spent / SPENT_SCALE);
  return z;
}

/** relevance(mind, text) → how much each group is what the question is about: the nearest notes of the whole backlog (read or not), by group */
export function relevance(mind, text) {
  const p = vote(mind.items, text, mind.K, 9), rel = new Float64Array(G);
  p.forEach((v, t) => { rel[mind.groupOf[t]] += v; });
  return rel;
}

// ---- practise: the mind reads its own notes in random orders and watches what its memory does ----------------------------------
/** practise(mind, { episodes, steps, seed }) → { logs, loss } and mind.world trained on what happened */
export async function practise(mind, { episodes = 60, steps = 400, seed = 5, progress } = {}) {
  const r = lcg(seed), logs = [];
  for (let e = 0; e < episodes; e++) {
    const c = cold(mind), n = 1 + Math.floor(r() * 4);
    for (let s = 0; s < n; s++) {
      const open = Array.from({ length: c.nGroups }, (_, g) => g).filter((g) => unread(c, g).length);
      if (!open.length) break;
      const g = open[Math.floor(r() * open.length)], z = stateOf(c);
      readItems(c, nextChunk(c, g), true);
      logs.push({ z, a: g, z1: stateOf(c) });
    }
    const z = stateOf(c), z1 = Float32Array.from(z); z1[DONE] = 1;
    logs.push({ z, a: ANSWER, z1 });
    if (progress) await progress(e + 1, episodes);
  }
  mind.world = newWorld(seed);
  const t = await trainWorld(mind.world, logs, steps, seed);
  return { logs: logs.length, loss: t ? t.loss : null };
}

/** decide(mind, question, key) → what the planner would do now: the state, the goal, the imagined plan */
export async function decide(mind, question, key) {
  const z0 = stateOf(mind), rel = relevance(mind, question), goal = goalFor(z0, rel, mind.nGroups), c = await choose(mind.world, z0, goal, key);
  return { z0, rel, goal, seq: c.seq, cost: c.cost, action: c.seq[0] };
}

// ---- ask: the tiny node, the entropy gate, the big node -----------------------------------------------------------------------
/** ops(mind, text) → multiply-adds the two nodes spend on a text */
export function ops(mind, text) {
  const nb = feats(text).length, nread = mind.readIds.length, q = mind.v7 && mind.v7.qs.get(text);
  const own = nb * H + H * mind.K + nread * nb;
  return { tiny: nb * mind.K + mind.K, big: own + (q ? opsOf(q.T || Math.ceil(String(text).length / 4)) : 0) };
}

// ---- vertex 7: the reader the router escalates to ---------------------------------------------------------------------------------
/** attachV7(mind, vecs) → the mind holds vertex 7's vectors for notes: vecs is a Map of note id → { q: Int8Array, s } (a note's reading by vertex 7) */
export function attachV7(mind, vecs) {
  if (!mind || !(vecs instanceof Map)) return null;
  mind.v7 = mind.v7 || { vecs: new Map(), qs: new Map(), rd: null, rdN: 0 };
  for (const [id, v] of vecs) mind.v7.vecs.set(id, v);
  mind.v7.rd = null;
  return mind;
}
/** setQuestionV7(mind, text, v) → vertex 7's reading of a question, kept so that asking is exact and a saved mind answers the same */
export function setQuestionV7(mind, text, v) {
  if (!mind || !mind.v7 || !v || !v.q) return null;
  mind.v7.qs.set(String(text), v);
  return mind;
}
/** v7Ready(mind) → how many of the notes the mind has read vertex 7 has read too */
export function v7Ready(mind) {
  if (!mind || !mind.v7) return 0;
  const done = new Set(mind.readIds); let n = 0;
  for (const id of done) if (mind.v7.vecs.has(id)) n++;
  return n;
}
// vertex 7's vote on a question: the read notes (those it has read) nearest to the question in its space; null without the reading of the question
function v7Probs(mind, rd, text) {
  const v = mind.v7, qv = v && v.qs.get(text);
  if (!qv) return null;
  const have = rd.filter((it) => v.vecs.has(it.id));
  if (have.length < 2 * mind.K) return null;
  if (!v.rd || v.rdN !== have.length) { v.rd = fitReader(have.map((it) => v.vecs.get(it.id)), have.map((it) => it.topic), mind.K); v.rdN = have.length; }
  return v.rd && readerAnswer(v.rd, qv);
}
/** ask(mind, text, { force }) → the mind's answer: the topic, how sure, whether the big node was called, and the notes it leaned on.
 *  The coordinator folds this question's entropy into its baseline AFTER deciding (no label is read). force: 'tiny' | 'big' skips the gate. */
export function ask(mind, text, { force } = {}) {
  const tm = tinyModel(mind.tiny);
  if (!tm || !mind.readIds.length) return null;
  const t = answer(tm.model, text), thr = threshold(mind.coord, COORD.k);
  const route = force ? force === 'big' : !(t.h <= thr);
  if (!force) { mind.coord = observe(mind.coord, t.h, COORD.W); mind.asked++; }
  const rd = readItemsOf(mind);
  let a = t, big = null;
  if (route) {
    if (!mind.big) mind.big = fitHidden(rowsOf(rd), mind.K, mind.seed + 99);
    big = bigAnswer(mind.big && mind.big.model, rd, text, mind.K);
    const pv = v7Probs(mind, rd, text), vr = pv && fromProbs(pv), mixed = vr && blend(big, vr);
    if (mixed) big = { ...mixed, v7: { topic: vr.top, p: vr.p } };
    a = big;
    if (!force) mind.escalated++;
  }
  return { topic: a.top, p: a.p, h: a.h, thr, escalated: route, tiny: { topic: t.top, p: t.p, h: t.h }, big: big && { topic: big.top, p: big.p, h: big.h, v7: big.v7 || null }, ops: ops(mind, text), notes: neighbours(rd, text, 3).map((x) => x.item.id) };
}

// ---- respond: plan, read, look again, answer ----------------------------------------------------------------------------------
/** respond(mind, question, { key, onStep, decideFn }) → { answer, trace }: the planner chooses; a READ is carried out and the planner looks again;
 *  ANSWER (or a read with nothing left to read) ends. decideFn defaults to decide: the tests hand in a scripted planner. */
export async function respond(mind, question, { key = 1, onStep, decideFn = decide } = {}) {
  const trace = [];
  for (let s = 0; s < MAX_STEPS; s++) {
    const d = await decideFn(mind, question, key + s), a = d.action;
    const chunk = nextChunk(mind, a);   // a group that does not exist (and ANSWER, 5) has no notes: nothing to read is an answer
    trace.push({ z: Array.from(d.z0), plan: d.seq, rel: Array.from(d.rel), action: chunk.length ? `READ ${a}` : 'ANSWER', read: chunk.length });
    if (onStep) await onStep(trace[trace.length - 1]);
    if (!chunk.length) break;
    readItems(mind, chunk, true);
  }
  return { answer: ask(mind, question), trace };
}

// ---- turn: one grounded turn that recalls and learns ---------------------------------------------------------------------------------
/** recallIndex(mind) → the BM25 index over every note the user loaded (read or not), built once: recalling a note needs no reading */
export function recallIndex(mind) {
  if (!mind.rx || mind.rx.n !== mind.items.length) mind.rx = buildIndex(mind.items);
  return mind.rx;
}
/** turn(mind, question, opts) → the whole turn: the planner reads what it needs, the question is filed (tiny node, escalated to vertex 7 when unsure), the
 *  notes are searched and the best one quoted and named (or the mind says it does not have it), and the memory then READS the question and the note it
 *  recalled, so the next turn starts from a memory that has this one in it. */
export async function turn(mind, question, opts = {}) {
  const r = await respond(mind, question, opts), g = recall(recallIndex(mind), mind.items, mind.topics, question, opts.recall);
  const note = g.source ? mind.items.find((x) => x.id === g.source.id) : null, wrote = [];
  for (const t of [question, note && note.text]) if (t) { const x = memRead(mind.mem, t); if (x) wrote.push({ chars: x.n, bits: x.bits }); }
  return { ...r, recall: g, wrote };
}

export { imagine, ZK };
