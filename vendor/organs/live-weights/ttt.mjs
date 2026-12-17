// ttt.mjs — the three models, built on the double-backprop tape, and how the outer loop trains them.
//   'ttt'    the test-time-training layer (Titans-style fast weights). Its hidden state is a small network M (d→h→d, tanh).
//            On EVERY token it takes a gradient step on itself: inner loss ‖M(k)−v‖², step size η, momentum β, forgetting α,
//            all three chosen per token by the token itself. Then it reads with q. Memory: the weights of M and their momentum,
//            the same size at token 10 and at token 10 million.
//   'frozen' the same layer with the inner step switched off: M stays at its trained start. The static-weights baseline.
//   'attn'   a standard attention layer with a KV-cache and ALiBi position bias: every token's key and value is kept and attended over. Given a window
//            (a memory budget, in tokens) it keeps only the newest ones. Its feed-forward block is sized so it has at least as
//            many trained parameters as the TTT layer.
// Every model: tokens → embedding → a short causal mix of the last S tokens into k, v, q (and the gates) → the layer → + the
// current embedding → logits. The outer loop trains all slow weights by backpropagating THROUGH the inner gradient steps.
// Pure: no DOM, no I/O. Malformed input at the exported edge yields null.
import T from './tape.mjs';
import { adamStep, rng32, randn } from './nn.mjs';

export const GATES = ['eta', 'alpha', 'beta'];
// the trained-parameter shapes of a model, in a fixed order (this order is the export format)
function shapesRaw(kind, cfg) {
  const { V, d, h, S } = cfg, out = [['E', V, d]];
  for (let s = 0; s < S; s++) out.push(['K' + s, d, d], ['V' + s, d, d], ['Q' + s, d, d]);
  if (kind === 'attn') out.push(['F1', d, cfg.ha], ['f1', 1, cfg.ha], ['F2', cfg.ha, d], ['f2', 1, d], ['alibi', 1, 1]);
  else {
    for (const g of GATES) { for (let s = 0; s < S; s++) out.push(['G_' + g + s, d, 1]); out.push(['g_' + g, 1, 1]); }
    out.push(['W1', d, h], ['W2', h, d]);
  }
  out.push(['H', d, V], ['hb', 1, V]);
  return out;
}
function countRaw(kind, cfg) { return shapesRaw(kind, cfg).reduce((a, [, r, c]) => a + r * c, 0); }
// the smallest feed-forward width that gives the attention baseline at least the TTT layer's parameter count
function matchHaRaw(cfg) {
  const extra = countRaw('ttt', cfg) - countRaw('attn', { ...cfg, ha: 0 });
  return Math.max(1, Math.ceil(extra / (2 * cfg.d + 1)));
}
function makeRaw(kind, cfg, seed) {
  if (!['ttt', 'frozen', 'attn'].includes(kind)) throw new Error('kind');
  const rng = rng32(seed), P = {};
  const c = { etaMax: 1 / cfg.h, alphaMax: 0.2, window: Infinity, ...cfg };
  if (kind === 'attn' && !(c.ha >= 1)) c.ha = matchHaRaw(c);
  for (const [name, r, cc] of shapesRaw(kind, c)) {
    const v = new Float64Array(r * cc);
    const scale = name === 'E' ? 1 : /^[KVQ]\d/.test(name) ? 1 / Math.sqrt(c.d * c.S) : name === 'W1' ? 1 / Math.sqrt(c.d) : name === 'W2' ? 0.5 / Math.sqrt(c.h)
      : name === 'F1' ? 1 / Math.sqrt(c.d) : name === 'F2' ? 0.5 / Math.sqrt(c.ha) : name === 'H' ? 1 / Math.sqrt(c.d) : /^G_/.test(name) ? 0.1 / Math.sqrt(c.d) : 0;
    for (let i = 0; i < v.length; i++) v[i] = randn(rng) * scale;
    if (name === 'g_beta') v.fill(-2);
    if (name === 'g_alpha') v.fill(-4);
    if (name === 'alibi') v.fill(Math.log(1 / 256));   // the standard ALiBi slope for one head, 2^-8
    P[name] = { v, r, c: cc };
  }
  return { kind, cfg: c, P };
}

// ---- the forward pass on the tape ------------------------------------------------------------------------------------
const sig = (x) => 1 / (1 + Math.exp(-x));
// mix(hist, L, name): Σ_s hist[s] · L[name+s] — the causal mix of the newest S embeddings (hist[0] is the current token)
function mix(hist, L, name) { let acc = null; for (let s = 0; s < hist.length; s++) { const m = T.matmul(hist[s], L[name + s]); acc = acc ? T.add(acc, m) : m; } return acc; }
// unit(x): x scaled to length 1 (keys and queries live on the sphere, so one inner step cannot blow the memory up)
const unit = (x) => T.div(x, T.sqrt(T.add(T.sum(T.mul(x, x)), T.fill(1e-6, 1, 1))));
const ce = (logits, target) => {
  let mx = -Infinity; for (const x of logits.v) mx = Math.max(mx, x);
  const shift = T.sub(logits, T.fill(mx, 1, 1)), lse = T.log(T.sum(T.exp(shift)));
  const oh = new Float64Array(logits.c); oh[target] = 1;
  return T.sub(lse, T.sum(T.mul(shift, T.leaf(oh, 1, logits.c))));
};
// forward(model, seq, L) → { loss (a tape scalar, mean CE over the targets), right, n }. L: the parameters as tape leaves.
// seq: { ids: [...], targets: [[pos, token], ...] }. Only positions with a target produce an output.
function forwardRaw(model, seq, L, outer = true) {
  const { kind, cfg } = model, { S } = cfg, want = new Map(seq.targets);
  let M1 = L.W1, M2 = L.W2, S1 = null, S2 = null, total = null, right = 0, hist = [];
  // seq.from: the state after a prefix the fused kernel has already read (its snapshot) — the fast weights and their momentum
  // as constants, the recent tokens as embeddings. The outer gradient is taken from there on (truncated through the prefix).
  const f = seq.from;
  if (f) {
    const { d, h } = cfg;
    M1 = T.leaf(f.M1, d, h); M2 = T.leaf(f.M2, h, d); S1 = T.leaf(f.S1, d, h); S2 = T.leaf(f.S2, h, d);
    hist = [...f.recent].filter((tok) => tok >= 0).slice(0, S).map((tok) => T.rows(L.E, [tok]));
  }
  const cacheK = [], cacheV = [];
  for (const [t, tok] of seq.ids.entries()) {
    const x = T.rows(L.E, [tok]);
    hist.unshift(x); if (hist.length > S) hist.pop();
    // the TTT layer's keys and queries live on the sphere (one inner step cannot blow its memory up); the attention baseline
    // is a standard transformer: raw keys and queries, scaled by 1/√d, so its attention can sharpen onto one key
    const kr = mix(hist, L, 'K'), qr = mix(hist, L, 'Q'), v = mix(hist, L, 'V'), k = kind === 'attn' ? kr : unit(kr), q = kind === 'attn' ? qr : unit(qr);
    let out = null;
    if (kind === 'attn') {
      cacheK.push(k); cacheV.push(v);
      if (cacheK.length > cfg.window) { cacheK.shift(); cacheV.shift(); }
      if (want.has(t)) {
        // ALiBi: each score gains slope × its place in the cache, oldest 0 (slope = e^alibi, learned): the same as losing slope ×
        // its distance back, since a softmax ignores a constant, so attention can prefer what is recent
        const pos = T.leaf(cacheK.map((_, i) => i), 1, cacheK.length);
        const sc = T.add(T.mul(T.matmul(q, T.stack(cacheK), false, true), T.fill(1 / Math.sqrt(cfg.d), 1, 1)), T.mul(pos, T.exp(L.alibi)));
        let mx = -Infinity; for (const s of sc.v) mx = Math.max(mx, s);
        const e = T.exp(T.sub(sc, T.fill(mx, 1, 1))), p = T.div(e, T.sum(e));
        const a = T.matmul(p, T.stack(cacheV));
        out = T.add(a, T.add(T.matmul(T.tanh(T.add(T.matmul(a, L.F1), L.f1)), L.F2), L.f2));
      }
    } else {
      if (kind === 'ttt') {
        const gate = (g) => { let acc = L['g_' + g]; for (let s = 0; s < hist.length; s++) acc = T.add(acc, T.matmul(hist[s], L['G_' + g + s])); return T.sigmoid(acc); };
        const eta = T.mul(gate('eta'), T.fill(cfg.etaMax, 1, 1)), keep = T.sub(T.fill(1, 1, 1), T.mul(gate('alpha'), T.fill(cfg.alphaMax, 1, 1))), beta = gate('beta');
        const err = T.sub(T.matmul(T.tanh(T.matmul(k, M1)), M2), v);
        const [g1, g2] = T.grad(T.sum(T.mul(err, err)), [M1, M2], { create: !!outer });
        S1 = S1 ? T.sub(T.mul(beta, S1), T.mul(eta, g1)) : T.mul(T.fill(-1, 1, 1), T.mul(eta, g1));
        S2 = S2 ? T.sub(T.mul(beta, S2), T.mul(eta, g2)) : T.mul(T.fill(-1, 1, 1), T.mul(eta, g2));
        M1 = T.add(T.mul(keep, M1), S1); M2 = T.add(T.mul(keep, M2), S2);
      }
      if (want.has(t)) out = T.matmul(T.tanh(T.matmul(q, M1)), M2);
    }
    if (out) {
      const logits = T.add(T.matmul(T.add(out, x), L.H), L.hb), tg = want.get(t);
      // the first of the largest (a later value must be strictly larger to take over)
      const best = logits.v.reduce((b, v, i, a) => (v > a[b] ? i : b), 0);
      if (best === tg) right++;
      const l = ce(logits, tg); total = total ? T.add(total, l) : l;
    }
  }
  const n = seq.targets.length;
  return { loss: T.mul(total, T.fill(1 / n, 1, 1)), right, n };
}
function leavesRaw(model, req = true) { const L = {}; for (const [k, p] of Object.entries(model.P)) L[k] = T.leaf(p.v, p.r, p.c, req); return L; }
// evaluate(model, seq) → the mean CE and accuracy over the targets, with no tape kept
// (the inner steps still need their gradient, so the tape runs; only the outer graph through them is not built)
function evalRaw(model, seq) { const r = forwardRaw(model, seq, leavesRaw(model, true), false); return { loss: r.loss.v[0], right: r.right, n: r.n }; }
// gradOf(model, seqs) → { loss, grads: {name: Float64Array} } averaged over the sequences: the outer gradient, taken through
// every inner gradient step of the TTT layer
function gradRaw(model, seqs) {
  const names = Object.keys(model.P), acc = Object.fromEntries(names.map((k) => [k, new Float64Array(model.P[k].v.length)]));
  let loss = 0, right = 0, n = 0;
  for (const seq of seqs) {
    const L = leavesRaw(model, true), r = forwardRaw(model, seq, L);
    const gs = T.grad(r.loss, names.map((k) => L[k]));
    names.forEach((k, i) => { const a = acc[k], g = gs[i].v; for (let j = a.length; j--;) a[j] += g[j] / seqs.length; });
    loss += r.loss.v[0] / seqs.length; right += r.right; n += r.n;
  }
  return { loss, right, n, grads: acc };
}
// trainStep(model, seqs, step, opt) → the outer AdamW step; returns { loss, acc, norm }
function trainStepRaw(model, seqs, step, opt = {}) {
  const g = gradRaw(model, seqs);
  if (!model.opt) model.opt = Object.keys(model.P).map((k) => ({ k, w: model.P[k].v, g: null, decay: false }));
  for (const p of model.opt) p.g = g.grads[p.k];
  const norm = adamStep(model.opt, step, opt);
  return { loss: g.loss, acc: g.right / g.n, norm };
}

// ---- export: the model as plain JSON (Float32, base64) -----------------------------------------------------------------
const b64 = (f32) => btoa(Array.from(new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength), (b) => String.fromCharCode(b)).join(''));
const unb64 = (s) => new Float32Array(Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0)).buffer);
function toJSONRaw(model) {
  const cfg = { ...model.cfg, window: Number.isFinite(model.cfg.window) ? model.cfg.window : null };
  return { format: 'live-weights/1', kind: model.kind, cfg, params: Object.fromEntries(Object.entries(model.P).map(([k, p]) => [k, { r: p.r, c: p.c, f32: b64(Float32Array.from(p.v)) }])) };
}
function fromJSONRaw(j) {
  if (j.format !== 'live-weights/1') throw new Error('format');
  const cfg = { ...j.cfg, window: j.cfg.window == null ? Infinity : j.cfg.window }, P = {};
  for (const [name, r, c] of shapesRaw(j.kind, cfg)) { const p = j.params[name], v = unb64(p.f32); if (p.r !== r || p.c !== c || v.length !== r * c) throw new Error('shape'); P[name] = { v: Float64Array.from(v), r, c }; }
  return { kind: j.kind, cfg, P };
}

const safe = (fn) => (...a) => { try { return fn(...a); } catch { return null; } };
export const shapes = safe(shapesRaw);
export const count = safe(countRaw);
export const matchHa = safe(matchHaRaw);
export const make = safe(makeRaw);
export const forward = safe(forwardRaw);
export const leaves = safe(leavesRaw);
export const evaluate = safe(evalRaw);
export const gradOf = safe(gradRaw);
export const trainStep = safe(trainStepRaw);
export const toJSON = safe(toJSONRaw);
export const fromJSON = safe(fromJSONRaw);
export const sigmoid = safe(sig);
export default { GATES, shapes, count, matchHa, make, forward, leaves, evaluate, gradOf, trainStep, toJSON, fromJSON, sigmoid };
