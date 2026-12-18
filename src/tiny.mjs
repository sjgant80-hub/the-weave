// tiny.mjs — the router's two nodes, grown from the user's own items. Both answer "which topic does this belong to" and both
// are femto-cube kernels at the bottom: textFeatures hashes a text to buckets, femto.predict reads a packed int8 model.
//   the tiny node  one int8 softmax regression (FMT1) — a few kilobytes — trained online: each item the mind reads is one more
//                  AdaGrad pass (fitRows is femto-cube's tools/fit-lib.mjs fit(), made incremental: the accumulators live in the state)
//   the big node   a hidden-layer femto (FMT2) plus the nearest read items (cosine over the same buckets), averaged — about forty
//                  times the bytes and the arithmetic, built on demand from everything read so far
// Pure and total: a bad input yields null, never an exception.
import { textFeatures } from '../vendor/organs/femto-cube/featurize.mjs';
import { quantize, quantizeHidden, pack, predict } from '../vendor/organs/femto-cube/femto.mjs';
import { entropy } from '../vendor/organs/femto-cube/coordinator.mjs';

export const D = 2048;
export const H = 64;
const LR = 0.25, CLIP = 8, L2 = 2e-6;
const HLR = 0.04, HCLIP1 = 3, HCLIP2 = 4, HL2 = 2e-6, HINIT = 0.05, HEPOCHS = 14;

/** lcg(seed) → a generator in [0, 1) */
export function lcg(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }

/** feats(text) → the active buckets of a text */
export const feats = (text) => textFeatures(String(text ?? ''), D);

/** newTiny(K) → an untrained tiny node for K topics (null unless 2 ≤ K ≤ 255) */
export function newTiny(K) {
  if (!Number.isInteger(K) || K < 2 || K > 255) return null;
  return { K, D, W: new Float64Array(K * D), G: new Float64Array(K * D).fill(1e-8), b: new Float64Array(K), Gb: new Float64Array(K).fill(1e-8), seen: 0 };
}

/** fitRows(st, rows, epochs, seed) → st, after `epochs` shuffled AdaGrad passes over rows [{ idx, y }] (idx: buckets, y: topic) */
export function fitRows(st, rows, epochs, seed) {
  if (!st || !Array.isArray(rows) || !(epochs >= 1)) return null;
  const { K } = st, r = lcg(seed), order = Array.from({ length: rows.length }, (_, i) => i), z = new Float64Array(K), p = new Float64Array(K);
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    for (const oi of order) {
      const { idx, y } = rows[oi];
      let mx = -Infinity;
      for (let k = 0; k < K; k++) { let s = st.b[k]; for (const i of idx) s += st.W[k * D + i]; z[k] = s; if (s > mx) mx = s; }
      let tot = 0; for (let k = 0; k < K; k++) { p[k] = Math.exp(z[k] - mx); tot += p[k]; }
      for (let k = 0; k < K; k++) {
        const g = p[k] / tot - (k === y ? 1 : 0);
        for (const i of idx) {
          const q = k * D + i, gg = g + L2 * st.W[q];
          st.G[q] += gg * gg; st.W[q] -= (LR * gg) / Math.sqrt(st.G[q]);
          if (st.W[q] > CLIP) st.W[q] = CLIP; else if (st.W[q] < -CLIP) st.W[q] = -CLIP;
        }
        st.Gb[k] += g * g; st.b[k] -= (LR * g) / Math.sqrt(st.Gb[k]);
      }
    }
  }
  st.seen += rows.length;
  return st;
}

/** rowsOf(items) → [{ idx, y }] for items { text, topic } */
export const rowsOf = (items) => (Array.isArray(items) ? items : []).map((it) => ({ idx: feats(it.text), y: it.topic }));

/** tinyModel(st) → the packed femto (int8, FMT1) of a tiny node, and its bytes */
export function tinyModel(st) {
  const m = st && quantize(st.W, st.b, st.K, st.D);
  return m ? { model: m, bytes: pack(m) } : null;
}

/** answer(model, text) → { probs, top, p, margin, h } — the femto's answer and its normalised entropy h in [0, 1] */
export function answer(model, text) {
  const r = predict(model, feats(text), String(text ?? ''));
  return r ? { ...r, h: entropy(r.probs) } : null;
}

// ---- the big node ---------------------------------------------------------------------------------------------------------

/** fitHidden(rows, K, seed) → the hidden-layer femto (FMT2: D buckets → H ReLU units → K topics), per-example AdaGrad as in femto-cube */
export function fitHidden(rows, K, seed) {
  if (!Array.isArray(rows) || !rows.length || !Number.isInteger(K) || K < 2) return null;
  const r = lcg(seed), u = () => r() * 2 - 1, clip = (v, c) => (v > c ? c : v < -c ? -c : v);
  const W1 = Float64Array.from({ length: D * H }, () => u() * HINIT), b1 = new Float64Array(H);
  const W2 = Float64Array.from({ length: K * H }, () => u() / Math.sqrt(H)), b2 = new Float64Array(K);
  const G1 = new Float64Array(D * H).fill(1e-8), Gb1 = new Float64Array(H).fill(1e-8), G2 = new Float64Array(K * H).fill(1e-8), Gb2 = new Float64Array(K).fill(1e-8);
  const order = Array.from({ length: rows.length }, (_, i) => i), a = new Float64Array(H), h = new Float64Array(H), z = new Float64Array(K), p = new Float64Array(K), dh = new Float64Array(H);
  for (let ep = 0; ep < HEPOCHS; ep++) {
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    for (const oi of order) {
      const { idx, y } = rows[oi];
      for (let j = 0; j < H; j++) a[j] = b1[j];
      for (const i of idx) { const o = i * H; for (let j = 0; j < H; j++) a[j] += W1[o + j]; }
      for (let j = 0; j < H; j++) h[j] = a[j] > 0 ? a[j] : 0;
      let mx = -Infinity;
      for (let k = 0; k < K; k++) { let s = b2[k]; const o = k * H; for (let j = 0; j < H; j++) s += W2[o + j] * h[j]; z[k] = s; if (s > mx) mx = s; }
      let tot = 0; for (let k = 0; k < K; k++) { p[k] = Math.exp(z[k] - mx); tot += p[k]; }
      dh.fill(0);
      for (let k = 0; k < K; k++) {
        const g = p[k] / tot - (k === y ? 1 : 0), o = k * H;
        for (let j = 0; j < H; j++) {
          dh[j] += g * W2[o + j];
          const gg = g * h[j] + HL2 * W2[o + j], q = o + j; G2[q] += gg * gg; W2[q] = clip(W2[q] - (HLR * gg) / Math.sqrt(G2[q]), HCLIP2);
        }
        Gb2[k] += g * g; b2[k] = clip(b2[k] - (HLR * g) / Math.sqrt(Gb2[k]), HCLIP2);
      }
      for (let j = 0; j < H; j++) {
        if (!(a[j] > 0)) continue;
        const g = dh[j];
        for (const i of idx) { const q = i * H + j, gg = g + HL2 * W1[q]; G1[q] += gg * gg; W1[q] = clip(W1[q] - (HLR * gg) / Math.sqrt(G1[q]), HCLIP1); }
        Gb1[j] += g * g; b1[j] = clip(b1[j] - (HLR * g) / Math.sqrt(Gb1[j]), HCLIP1);
      }
    }
  }
  const m = quantizeHidden({ w1: W1, b1, w2: W2, b2 }, K, D, H);
  return m ? { model: m, bytes: pack(m) } : null;
}

/** neighbours(read, text, k) → the k read items nearest to text by cosine over buckets, [{ item, sim }] best first */
export function neighbours(read, text, k) {
  const q = new Set(feats(text)), out = [];
  if (!q.size || !Array.isArray(read)) return out;
  for (const it of read) {
    const f = it.idx || (it.idx = feats(it.text));
    let hit = 0; for (const i of f) if (q.has(i)) hit++;
    if (hit) out.push({ item: it, sim: hit / Math.sqrt(f.length * q.size) });
  }
  out.sort((x, y) => y.sim - x.sim || x.item.id - y.item.id);
  return out.slice(0, k);
}

/** vote(read, text, K, k) → a distribution over K topics from the k nearest read items, weighted by similarity (uniform when none match) */
export function vote(read, text, K, k) {
  const p = new Float64Array(K).fill(0), nn = neighbours(read, text, k);
  if (!nn.length) return Array.from(p, () => 1 / K);
  let tot = 0;
  for (const { item, sim } of nn) { p[item.topic] += sim; tot += sim; }
  return Array.from(p, (v) => v / tot);
}

/** fromProbs(probs) → { probs, top, p, margin, h } for a distribution over topics (null for an empty one) */
export function fromProbs(probs) {
  if (!Array.isArray(probs) || probs.length < 2) return null;
  const top = probs.indexOf(Math.max(...probs)), second = Math.max(...probs.filter((_, i) => i !== top));
  return { probs, top, p: probs[top], margin: probs[top] - second, h: entropy(probs) };
}

/** blend(a, b) → the answer whose distribution is the mean of two answers' (null when either is missing or they are not the same length) */
export function blend(a, b) {
  if (!a || !b || !a.probs || !b.probs || a.probs.length !== b.probs.length) return null;
  return fromProbs(a.probs.map((x, i) => (x + b.probs[i]) / 2));
}

/** bigAnswer(bigModel, read, text, K) → { probs, top, p, margin, h } — the hidden femto and the nearest-items vote, averaged */
export function bigAnswer(bigModel, read, text, K) {
  const a = bigModel ? answer(bigModel, text) : null, v = vote(read, text, K, 7);
  return fromProbs(a ? a.probs.map((x, i) => (x + v[i]) / 2) : v);
}
