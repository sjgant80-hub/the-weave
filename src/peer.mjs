// peer.mjs — the weave talks to a second node. Two things are wired here and nothing else:
//   ALIGNMENT (platonic-stitch)  node A and node B each grow their own hidden-layer femto from their own notes, over their own view of the text.
//                                Their hidden vectors are PCA-whitened and joined by ONE orthogonal rotation fitted on a handful of
//                                notes both hold (orthogonal Procrustes). Through it B's vector reads in A's space and the other way.
//   TONGUE (emergent-language)   what the nodes say to each other is a meaning tuple over a small vocabulary; the tongue grows a dot-cube
//                                code for it from the traffic itself (the commonest pairs get a single nested cell) and every message
//                                travels as 1-byte cells.
// Pure and total: a bad input yields null, never an exception.
import { orderFeatures, charFeatures } from '../vendor/organs/femto-cube/featurize.mjs';
import { matmul, transpose, procrustes, pcaProject, normalize, cosine, retrievalScore } from '../vendor/organs/platonic-stitch/kernel.mjs';
import { whitener } from '../vendor/organs/platonic-stitch/align.mjs';
import { growTongue, encodeCube, decodeCube, bitRatio } from '../vendor/organs/emergent-language/tongue.mjs';
import { fitHidden, feats, D, H } from './tiny.mjs';

// ---- the nodes ----------------------------------------------------------------------------------------------------------------
/** viewB(text) → node B reads the order of words and the characters, not the bag of words node A reads */
export function viewB(text) {
  return [...new Set([...orderFeatures(String(text ?? ''), D), ...charFeatures(String(text ?? ''), D)])].sort((a, b) => a - b);
}
/** hidden(model, idx) → the H hidden activations (ReLU) of a hidden-layer femto for the active buckets idx */
export function hidden(model, idx) {
  if (!model || model.H !== H) return null;
  const a = new Float64Array(H);
  for (let j = 0; j < H; j++) a[j] = model.b1[j];
  for (const i of idx) if (i >= 0 && i < model.D) for (let j = 0; j < H; j++) a[j] += model.w1[i * H + j];
  for (let j = 0; j < H; j++) a[j] = Math.max(0, a[j] * model.s1);
  return a;
}
/** makeNode(items, K, seed, view) → a node: a hidden-layer femto over `view` (text → buckets), grown from items { text, topic } */
export function makeNode(items, K, seed, view) {
  const rows = items.map((it) => ({ idx: view(it.text), y: it.topic })), m = fitHidden(rows, K, seed);
  return m && { model: m.model, view, K };
}
/** vec(node, text) → the node's hidden vector of a text */
export const vec = (node, text) => hidden(node.model, node.view(text));

// ---- the stitch ---------------------------------------------------------------------------------------------------------------
const cut = (w, Y, kk) => pcaProject(w.pca, Y).map((r) => r.slice(0, kk).map((v, j) => v / w.sd[j]));
/** stitch(vecsA, vecsB, k) → { wa, wb, Q, k }: whitening for each node and ONE rotation Q taking B's whitened space onto A's, fitted on the paired anchor vectors */
export function stitch(vecsA, vecsB, k) {
  if (!Array.isArray(vecsA) || vecsA.length !== vecsB.length || vecsA.length < 4) return null;
  const wa = whitener(vecsA.map((v) => Array.from(v)), k), wb = whitener(vecsB.map((v) => Array.from(v)), k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return null;
  const fa = cut(wa, vecsA.map((v) => Array.from(v)), kk), fb = cut(wb, vecsB.map((v) => Array.from(v)), kk), { Q } = procrustes(fb, fa);
  if (!Q.length) return null;
  return { wa: { pca: wa.pca, sd: wa.sd }, wb: { pca: wb.pca, sd: wb.sd }, Q, k: kk };
}
/** inA(st, vA) / bToA(st, vB) → a vector of node A / node B in A's space (B's through the rotation) */
export const inA = (st, v) => cut(st.wa, [Array.from(v)], st.k)[0];
export const bToA = (st, v) => matmul(cut(st.wb, [Array.from(v)], st.k), st.Q)[0];
/** inB(st, vB) / aToB(st, vA) → a vector of node B / node A in B's space (A's through the rotation turned back) */
export const inB = (st, v) => cut(st.wb, [Array.from(v)], st.k)[0];
export const aToB = (st, v) => matmul(cut(st.wa, [Array.from(v)], st.k), transpose(st.Q))[0];

/** centroids(vectors, labels, K) → the mean unit vector of each topic (null for a topic with no vector) */
export function centroids(vectors, labels, K) {
  const c = Array.from({ length: K }, () => null);
  vectors.forEach((v, i) => { const u = normalize(v), t = labels[i]; c[t] = c[t] ? c[t].map((x, j) => x + u[j]) : u.slice(); });
  return c.map((x) => (x ? normalize(x) : null));
}
/** classify(cents, v) → { topic, sim } by cosine to the nearest centroid */
export function classify(cents, v) {
  let b = -1, bs = -Infinity;
  cents.forEach((c, t) => { if (!c) return; const s = cosine(v, c); if (s > bs) { bs = s; b = t; } });
  return { topic: b, sim: bs };
}
/** retrieval(qs, pool) → { top1, top5 } of query i finding pool row i (kernel.retrievalScore) */
export const retrieval = (qs, pool) => retrievalScore(qs, pool);

// ---- the tongue ---------------------------------------------------------------------------------------------------------------
export const INTENTS = ['ask', 'answer', 'read', 'hold', 'ack'];
export const SURE = ['unsure', 'maybe', 'likely', 'certain'];
export const COST = ['tiny', 'small', 'large', 'huge'];
export const MAX_TOPICS = 24;
/** vocab(K) → the four dimensions a message is made of: intent, topic (t0…), sure, cost — null past MAX_TOPICS topics */
export function vocab(K) {
  if (!Number.isInteger(K) || K < 2 || K > MAX_TOPICS) return null;
  return [{ name: 'intent', values: INTENTS }, { name: 'topic', values: Array.from({ length: K }, (_, i) => 't' + i) }, { name: 'sure', values: SURE }, { name: 'cost', values: COST }];
}
/** sureOf(p) → the word for a probability */
export const sureOf = (p) => (p < 0.4 ? 'unsure' : p < 0.6 ? 'maybe' : p < 0.85 ? 'likely' : 'certain');
/** costOf(ops) → the word for multiply-adds spent */
export const costOf = (ops) => (ops < 2000 ? 'tiny' : ops < 20000 ? 'small' : ops < 200000 ? 'large' : 'huge');
/** msg(intent, topic, p, ops) → a meaning tuple */
export const msg = (intent, topic, p, ops) => ({ intent, topic: 't' + topic, sure: sureOf(p), cost: costOf(ops) });

/** grow(dims, traffic) → the tongue's table, grown from traffic (meanings, commonest pair first so the commonest pairs earn the nested cells) */
export function grow(dims, traffic) {
  if (!dims || !Array.isArray(traffic) || !traffic.length) return null;
  const count = new Map();
  for (const m of traffic) { const k = m[dims[0].name] + '|' + m[dims[1].name]; count.set(k, (count.get(k) || 0) + 1); }
  const order = traffic.map((m, i) => [m, i]).sort((a, b) => count.get(b[0][dims[0].name] + '|' + b[0][dims[1].name]) - count.get(a[0][dims[0].name] + '|' + a[0][dims[1].name]) || a[1] - b[1]).map((x) => x[0]);
  return growTongue(dims, order);
}
const FACE = ['U', 'F', 'D', 'L'];
/** pack(cells) → bytes: one byte per transmitted cell, face tag in the top two bits, the cell in the low six */
export function pack(cells) {
  const out = [];
  FACE.forEach((f, i) => { if (cells[f] !== undefined) out.push((i << 6) | cells[f]); });
  return Uint8Array.from(out);
}
/** unpack(bytes) → cells */
export function unpack(bytes) {
  const cells = {};
  for (const b of bytes) cells[FACE[b >> 6]] = b & 63;
  return cells;
}
/** send(table, dims, meaning) → the message as bytes · receive(table, dims, bytes) → the meaning */
export const send = (table, dims, meaning) => pack(encodeCube(table, dims, meaning));
export const receive = (table, dims, bytes) => decodeCube(table, dims, unpack(bytes));
/** ratio(dims, traffic, table) → how many times fewer bits than the same meanings written in words */
export const ratio = (dims, traffic, table) => bitRatio(dims, traffic, table);
