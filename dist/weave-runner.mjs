#!/usr/bin/env node
// weave-runner.mjs — the weave's mind, offline: the five organs' kernels and the wiring, in one file. No packages, no network.
//   node weave-runner.mjs mind.json --ask "a note to file" [--force tiny|big] [--json]
//   node weave-runner.mjs mind.json --read more-notes.txt --export mind2.json
// Powered by the Konomi architecture, created by Thomas Frumkin.
// DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
// vendor/organs/live-weights/nn.mjs, inlined byte for byte (imports read the scopes above; export removed)
const LW_NN = (() => {
// nn.mjs — the two primitives this build takes from platonic-stitch (src/nn.mjs there, mutation-gated): the one matrix
// multiply every layer goes through, and AdamW with global-norm clipping. Forked here and gated again with this build's own
// tests. One change: gemm returns the same array type it is given, so the autodiff tape can run in Float64 (exact enough to
// check second derivatives by finite differences) and the live path in Float32. Pure: no DOM, no I/O.

// C (M×N) = op(A) (M×K) · op(B) (K×N); with tA, A is stored K×M; with tB, B is stored N×K. Row-major typed arrays.
function gemmRaw(A, B, M, K, N, tA = false, tB = false) {
  const C = new A.constructor(M * N);
  if (!tA && !tB) {
    for (let i = M; i--;) { const ci = i * N; for (let k = 0; k < K; k++) { const a = A[i * K + k]; const bk = k * N; for (let j = 0; j < N; j++) C[ci + j] += a * B[bk + j]; } }
  } else if (tA && !tB) {
    for (let k = 0; k < K; k++) { const bk = k * N, ak = k * M; for (let i = M; i--;) { const a = A[ak + i]; const ci = i * N; for (let j = 0; j < N; j++) C[ci + j] += a * B[bk + j]; } }
  } else if (!tA && tB) {
    for (let i = M; i--;) for (let j = N; j--;) { let s = 0; const ai = i * K, bj = j * K; for (let k = 0; k < K; k++) s += A[ai + k] * B[bj + k]; C[i * N + j] = s; }
  } else {
    for (let i = M; i--;) for (let j = N; j--;) { let s = 0; const bj = j * K; for (let k = 0; k < K; k++) s += A[k * M + i] * B[bj + k]; C[i * N + j] = s; }
  }
  return C;
}

// AdamW with global-norm gradient clipping. State lives on the params list (m, v) so a run is resumable and deterministic.
// params: [{ w, g, decay }]; returns the gradient norm before clipping.
function adamStepRaw(params, step, opt) {
  const o = { lr: 1e-3, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.0, clip: 1, ...opt };
  let n2 = 0; for (const p of params) for (let i = 0; i < p.g.length; i++) n2 += p.g[i] * p.g[i];
  const norm = Math.sqrt(n2), scale = o.clip > 0 ? Math.min(1, o.clip / norm) : 1;
  const c1 = 1 - Math.pow(o.b1, step), c2 = 1 - Math.pow(o.b2, step);
  for (const p of params) {
    if (!p.m) { p.m = new Float64Array(p.w.length); p.v = new Float64Array(p.w.length); }
    for (let i = p.w.length; i--;) {
      const g = p.g[i] * scale;
      p.m[i] = o.b1 * p.m[i] + (1 - o.b1) * g; p.v[i] = o.b2 * p.v[i] + (1 - o.b2) * g * g;
      if (p.decay) p.w[i] -= o.lr * o.wd * p.w[i];
      p.w[i] -= o.lr * (p.m[i] / c1) / (Math.sqrt(p.v[i] / c2) + o.eps);
    }
  }
  return norm;
}

// cosine learning-rate schedule with linear warm-up
function lrAt(step, total, rate, warm = 50) {
  const base = Math.max(0, rate);
  if (!(total > 0)) return 0;
  if (step < warm) return base * (step + 1) / warm;
  const p = Math.min(1, (step - warm) / Math.max(1, total - warm));
  return base * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * p)));
}

// a seeded generator (mulberry32) and a normal draw from it, so every run is reproducible from its seed
function rng32Raw(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function randnRaw(rng) { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }

// ---- the public boundary: malformed input yields null instead of an exception -----------------------------------------
const safe = (fn) => (...a) => { try { return fn(...a); } catch { return null; } };
const gemm = safe(gemmRaw);
const adamStep = safe(adamStepRaw);
const rng32 = safe(rng32Raw);
const randn = safe(randnRaw);
return { lrAt, gemm, adamStep, rng32, randn };
})();

// vendor/organs/live-weights/tape.mjs, inlined byte for byte (imports read the scopes above; export removed)
const LW_TAPE = (() => {
// tape.mjs — reverse-mode automatic differentiation that can differentiate its own gradients (double backprop).
// Every node is a row-major matrix (r × c) of Float64. Every op's backward rule is written in these same ops, so when a
// gradient is taken with { create: true } the gradient is itself recorded on the tape and can be differentiated again.
// That is what a test-time-training layer needs: its forward pass takes a gradient step on its own fast weights, and the
// outer loop has to backpropagate THROUGH that step (second derivatives of tanh, products of the inputs, and all).
// Pure: no DOM, no I/O. Malformed input at the exported edge yields null, never an exception.
const { gemm } = LW_NN;

let REC = true;              // false: ops make constants with no history (inference, or a gradient taken without create)
let NEXT = 1;
const node = (v, r, c, parents, back) => {
  const live = REC && parents.some((p) => p.req);
  return { id: NEXT++, v, r, c, req: live, p: live ? parents : [], b: live ? back : null };
};
const F = (n) => new Float64Array(n);

// leaves
function leafRaw(v, r, c, req = false) { if (v.length !== r * c) throw new Error('shape'); return { id: NEXT++, v: Float64Array.from(v), r, c, req: !!req, p: [], b: null }; }
function fillRaw(x, r, c) { return { id: NEXT++, v: F(r * c).fill(x), r, c, req: false, p: [], b: null }; }
const ONE = () => fillRaw(1, 1, 1), MINUS = () => fillRaw(-1, 1, 1);

// broadcasting: each dim of the output is the larger; an operand dim must equal it or be 1
const outDim = (a, b) => { if (a !== b && a !== 1 && b !== 1) throw new Error('broadcast'); return Math.max(a, b); };
// op: 0 add, 1 sub, 2 mul, 3 div — one loop per op (a closure per element was the hot spot). Every loop counts DOWN to
// zero (for (let i = n; i--;)): it carries no bound that could run past the end of the array.
function zip(A, B, op) {
  const r = outDim(A.r, B.r), c = outDim(A.c, B.c), n = r * c, v = F(n), a = A.v, b = B.v;
  if (a.length === n && b.length === n) {
    if (op === 0) for (let i = n; i--;) v[i] = a[i] + b[i];
    else if (op === 1) for (let i = n; i--;) v[i] = a[i] - b[i];
    else if (op === 2) for (let i = n; i--;) v[i] = a[i] * b[i];
    else for (let i = n; i--;) v[i] = a[i] / b[i];
    return { v, r, c };
  }
  const ar = A.r === 1 ? 0 : A.c, ac = A.c === 1 ? 0 : 1, br = B.r === 1 ? 0 : B.c, bc = B.c === 1 ? 0 : 1;
  for (let i = r; i--;) for (let j = c; j--;) {
    const x = a[i * ar + j * ac], y = b[i * br + j * bc];
    v[i * c + j] = op === 0 ? x + y : op === 1 ? x - y : op === 2 ? x * y : x / y;
  }
  return { v, r, c };
}
// sum a gradient down to the shape [r, c] it was broadcast from (r is X.r or 1, c is X.c or 1)
function sumToRaw(X, r, c) {
  if (X.r === r && X.c === c) return X;
  if ((r !== X.r && r !== 1) || (c !== X.c && c !== 1)) throw new Error('sumTo');
  const v = F(r * c);
  if (r === 1 && c === 1) v[0] = X.v.reduce((s, x) => s + x, 0);
  else if (r === 1) for (let j = c; j--;) { let s = 0; for (let i = 0; i < X.r; i++) s += X.v[i * X.c + j]; v[j] = s; }
  else for (let i = r; i--;) { let s = 0; for (let j = 0; j < X.c; j++) s += X.v[i * X.c + j]; v[i] = s; }
  return node(v, r, c, [X], (g) => [expandRaw(g, X.r, X.c)]);
}
function expandRaw(X, r, c) {
  if (X.r === r && X.c === c) return X;
  const z = zip(X, fillRaw(0, r, c), 0);
  if (z.r !== r || z.c !== c) throw new Error('expand');
  return node(z.v, r, c, [X], (g) => [sumToRaw(g, X.r, X.c)]);
}
function addRaw(A, B) { const z = zip(A, B, 0); return node(z.v, z.r, z.c, [A, B], (g) => [sumToRaw(g, A.r, A.c), sumToRaw(g, B.r, B.c)]); }
function subRaw(A, B) { const z = zip(A, B, 1); return node(z.v, z.r, z.c, [A, B], (g) => [sumToRaw(g, A.r, A.c), sumToRaw(mulRaw(g, MINUS()), B.r, B.c)]); }
function mulRaw(A, B) { const z = zip(A, B, 2); return node(z.v, z.r, z.c, [A, B], (g) => [sumToRaw(mulRaw(g, B), A.r, A.c), sumToRaw(mulRaw(g, A), B.r, B.c)]); }
function divRaw(A, B) {
  const z = zip(A, B, 3), out = node(z.v, z.r, z.c, [A, B], null);
  if (out.req) out.b = (g) => [sumToRaw(divRaw(g, B), A.r, A.c), sumToRaw(mulRaw(MINUS(), divRaw(mulRaw(g, out), B)), B.r, B.c)];
  return out;
}
// C = op(A) · op(B), through the one forked gemm. The four backward rules are the four transposition cases.
function matmulRaw(A, B, tA = false, tB = false) {
  const M = tA ? A.c : A.r, K = tA ? A.r : A.c, N = tB ? B.r : B.c;
  if ((tB ? B.c : B.r) !== K) throw new Error('matmul');
  return node(gemm(A.v, B.v, M, K, N, tA, tB), M, N, [A, B], (g) => {
    if (!tA && !tB) return [matmulRaw(g, B, false, true), matmulRaw(A, g, true, false)];
    if (tA && !tB) return [matmulRaw(B, g, false, true), matmulRaw(A, g, false, false)];
    if (!tA && tB) return [matmulRaw(g, B, false, false), matmulRaw(g, A, true, false)];
    return [matmulRaw(B, g, true, true), matmulRaw(g, A, true, true)];
  });
}
function tanhRaw(X) {
  const x = X.v, v = F(x.length); for (let i = x.length; i--;) v[i] = Math.tanh(x[i]);
  const out = node(v, X.r, X.c, [X], null);
  if (out.req) out.b = (g) => [mulRaw(g, subRaw(ONE(), mulRaw(out, out)))];
  return out;
}
function sigmoidRaw(X) {
  const x = X.v, v = F(x.length); for (let i = x.length; i--;) v[i] = 1 / (1 + Math.exp(-x[i]));
  const out = node(v, X.r, X.c, [X], null);
  if (out.req) out.b = (g) => [mulRaw(g, mulRaw(out, subRaw(ONE(), out)))];
  return out;
}
function expRaw(X) {
  const x = X.v, v = F(x.length); for (let i = x.length; i--;) v[i] = Math.exp(x[i]);
  const out = node(v, X.r, X.c, [X], null);
  if (out.req) out.b = (g) => [mulRaw(g, out)];
  return out;
}
function sqrtRaw(X) {
  const x = X.v, v = F(x.length); for (let i = x.length; i--;) v[i] = Math.sqrt(x[i]);
  const out = node(v, X.r, X.c, [X], null);
  if (out.req) out.b = (g) => [divRaw(mulRaw(g, fillRaw(0.5, 1, 1)), out)];
  return out;
}
function logRaw(X) { const x = X.v, v = F(x.length); for (let i = x.length; i--;) v[i] = Math.log(x[i]); return node(v, X.r, X.c, [X], (g) => [divRaw(g, X)]); }
// rows(E, ids): the rows of E named by ids (an embedding lookup); its adjoint scatters them back
function rowsRaw(E, ids) {
  const v = F(ids.length * E.c);
  for (let i = 0; i < ids.length; i++) { if (!(ids[i] >= 0 && ids[i] < E.r)) throw new Error('row'); v.set(E.v.subarray(ids[i] * E.c, ids[i] * E.c + E.c), i * E.c); }
  return node(v, ids.length, E.c, [E], (g) => [scatterRaw(g, ids, E.r)]);
}
function scatterRaw(G, ids, n) {
  const v = F(n * G.c);
  ids.forEach((id, i) => { for (let j = 0; j < G.c; j++) v[id * G.c + j] += G.v[i * G.c + j]; });
  return node(v, n, G.c, [G], (g) => [rowsRaw(g, ids)]);
}
// stack([1×c or r_i×c, …]) → one matrix of their rows; its adjoint slices them back out
function stackRaw(given) {
  const list = [...given], c = list[0].c, n = list.reduce((a, x) => a + x.r, 0), v = F(n * c), at = [];
  let o = 0; for (const x of list) { if (x.c !== c) throw new Error('stack'); v.set(x.v, o * c); at.push(o); o += x.r; }
  return node(v, n, c, list, (g) => list.map((x, i) => sliceRowsRaw(g, at[i], x.r)));
}
function sliceRowsRaw(X, i0, n) {
  if (!(i0 >= 0 && n >= 1 && i0 + n <= X.r)) throw new Error('slice');
  return node(X.v.slice(i0 * X.c, (i0 + n) * X.c), n, X.c, [X], (g) => [padRowsRaw(g, i0, X.r)]);
}
function padRowsRaw(G, i0, n) {
  const v = F(n * G.c); v.set(G.v, i0 * G.c);
  return node(v, n, G.c, [G], (g) => [sliceRowsRaw(g, i0, G.r)]);
}
// a scalar: the sum of every element
function sumRaw(X) { return sumToRaw(X, 1, 1); }

// grad(y, xs, { create }) → the gradient of the scalar y with respect to each node in xs. Walks only the part of the tape
// between y and xs (it stops at xs, so a fast weight's past is not re-walked). With create, the gradient is recorded and can
// itself be differentiated; without, it is a constant.
let STAMP = 0;
function gradRaw(y, xs, opt = {}) {
  if (y.v.length !== 1) throw new Error('grad of a non-scalar');
  const st = ++STAMP, order = [];
  for (const x of xs) x._stop = st;
  // iterative post-order over the nodes that lie on a path from y down to some x (marks live on the nodes, by stamp)
  const ns = [y], is = [0]; y._seen = st;
  while (ns.length) {
    const top = ns.length - 1, n = ns[top], i = is[top];
    if (n._stop === st || i >= n.p.length) {
      ns.pop(); is.pop();
      let on = n._stop === st;
      for (let j = 0; j < n.p.length && !on; j++) on = n.p[j]._rel === st;
      if (on) { n._rel = st; order.push(n); }
      continue;
    }
    is[top] = i + 1;
    const p = n.p[i];
    if (p._seen !== st) { p._seen = st; ns.push(p); is.push(0); }
  }
  const was = REC; REC = !!opt.create;
  y._gs = st; y._g = fillRaw(1, 1, 1);
  try {
    for (const n of order.reverse()) {
      if (n._gs !== st || n._stop === st || !n.b) continue;
      const gs = n.b(n._g);
      for (let i = 0; i < n.p.length; i++) {
        const p = n.p[i];
        if (p._rel !== st) continue;
        if (p._gs === st) p._g = addRaw(p._g, gs[i]); else { p._gs = st; p._g = gs[i]; }
      }
    }
  } finally { REC = was; }
  return xs.map((x) => (x._gs === st ? x._g : fillRaw(0, x.r, x.c)));
}
// run fn with recording off (inference: no history is kept)
function noGradRaw(fn) { const was = REC; REC = false; try { return fn(); } finally { REC = was; } }

// ---- the public boundary: malformed input yields null instead of an exception --------------------------------------------
const safe = (fn) => (...a) => { try { return fn(...a); } catch { return null; } };
const leaf = safe(leafRaw);
const fill = safe(fillRaw);
const add = safe(addRaw);
const sub = safe(subRaw);
const mul = safe(mulRaw);
const div = safe(divRaw);
const matmul = safe(matmulRaw);
const tanh = safe(tanhRaw);
const sigmoid = safe(sigmoidRaw);
const exp = safe(expRaw);
const log = safe(logRaw);
const sqrt = safe(sqrtRaw);
const rows = safe(rowsRaw);
const scatter = safe(scatterRaw);
const sumTo = safe(sumToRaw);
const expand = safe(expandRaw);
const sum = safe(sumRaw);
const stack = safe(stackRaw);
const sliceRows = safe(sliceRowsRaw);
const padRows = safe(padRowsRaw);
const grad = safe(gradRaw);
const noGrad = safe(noGradRaw);
return { leaf, fill, add, sub, mul, div, matmul, tanh, sigmoid, exp, log, sqrt, rows, scatter, sumTo, expand, sum, stack, sliceRows, padRows, grad, noGrad };
})();

// vendor/organs/live-weights/ttt.mjs, inlined byte for byte (imports read the scopes above; export removed)
const LW_TTT = (() => {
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
const T = LW_TAPE;
const { adamStep, rng32, randn } = LW_NN;

const GATES = ['eta', 'alpha', 'beta'];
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
const shapes = safe(shapesRaw);
const count = safe(countRaw);
const matchHa = safe(matchHaRaw);
const make = safe(makeRaw);
const forward = safe(forwardRaw);
const leaves = safe(leavesRaw);
const evaluate = safe(evalRaw);
const gradOf = safe(gradRaw);
const trainStep = safe(trainStepRaw);
const toJSON = safe(toJSONRaw);
const fromJSON = safe(fromJSONRaw);
const sigmoid = safe(sig);
return { GATES, shapes, count, matchHa, make, forward, leaves, evaluate, gradOf, trainStep, toJSON, fromJSON, sigmoid };
})();

// vendor/organs/live-weights/tasks.mjs, inlined byte for byte (imports read the scopes above; export removed)
const LW_TASKS = (() => {
// tasks.mjs — the token streams the models are trained and judged on, each from a seed so every stream can be re-made.
//   needle   a haystack of filler words with one or more key→value pairs hidden in it; at the end, "? key" asks for its value
//   rules    a stream of pairs a→R(a) under a rule R drawn fresh for every stream; partway through, R is replaced by a new rule
//            in which every symbol's answer changes. The model must pick the rule up from the stream itself.
//   text     characters: any text, as the model reads it (printable ASCII, newline, and one "other" symbol)
// Pure: no DOM, no I/O. Malformed input at the exported edge yields null.
const { rng32 } = LW_NN;

const NEEDLE = { NF: 32, NK: 16, NV: 16 };
const nd = NEEDLE;
const NEEDLE_V = nd.NF + nd.NK + nd.NV + 1;
const QUERY = nd.NF + nd.NK + nd.NV;
const pick = (rng, n) => Math.floor(rng() * n);
// needle(seed, L, opt) → { ids, targets, key, value, at }: L filler tokens with `pairs` key→value pairs placed at random
// (or the first at depth ∈ [0,1] of the haystack), then QUERY and the asked key. One target: the asked key's value.
function needleRaw(seed, L, opt = {}) {
  const rng = rng32(seed), pairs = opt.pairs || 1;
  if (!(L >= 4 * pairs + 2)) throw new Error('length');
  const ids = Array.from({ length: L }, () => pick(rng, nd.NF));
  const keys = [];
  while (keys.length < pairs) { const k = pick(rng, nd.NK); if (!keys.includes(k)) keys.push(k); }
  const used = new Set(), at = [];
  for (let i = 0; i < pairs; i++) {
    let p;
    do { p = i === 0 && opt.depth != null ? Math.min(L - 2, Math.floor(opt.depth * (L - 2))) : pick(rng, L - 1); } while (used.has(p) || used.has(p + 1) || used.has(p - 1));
    used.add(p); used.add(p + 1); at.push(p);
  }
  const values = keys.map(() => pick(rng, nd.NV));
  keys.forEach((k, i) => { ids[at[i]] = nd.NF + k; ids[at[i] + 1] = nd.NF + nd.NK + values[i]; });
  const ask = opt.depth != null ? 0 : pick(rng, pairs);
  ids.push(QUERY, nd.NF + keys[ask]);
  return { ids, targets: [[ids.length - 1, nd.NF + nd.NK + values[ask]]], key: keys[ask], value: values[ask], at: at[ask] };
}

const RULES = { NA: 8 };
const RULES_V = 2 * RULES.NA;
function perm(rng, n) { const p = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = pick(rng, i + 1); [p[i], p[j]] = [p[j], p[i]]; } return p; }
// rules(seed, pairs, shiftAt) → { ids, targets, shiftAt, r1, r2 }: `pairs` pairs a, R(a); from pair shiftAt on, R2 replaces
// R1, and R2(a) ≠ R1(a) for every a. Targets: at every a, the b that follows it.
function rulesRaw(seed, pairs, shiftAt) {
  const rng = rng32(seed), n = RULES.NA;
  if (!(pairs >= 1 && shiftAt >= 0 && shiftAt <= pairs)) throw new Error('rules');
  const r1 = perm(rng, n);
  let r2; do { r2 = perm(rng, n); } while (r2.some((b, a) => b === r1[a]));
  const ids = [], targets = [];
  for (let i = 0; i < pairs; i++) { const a = pick(rng, n), b = (i < shiftAt ? r1 : r2)[a]; targets.push([ids.length, n + b]); ids.push(a, n + b); }
  return { ids, targets, shiftAt, r1, r2 };
}

// text: printable ASCII 32..126 → 0..94, newline → 95, anything else → 96
const TEXT_V = 97;
function encodeRaw(s) { const out = []; for (const ch of String(s)) { const c = ch.codePointAt(0); out.push(c === 10 ? 95 : c >= 32 && c <= 126 ? c - 32 : 96); } return out; }
// the 96 symbols in order (printable ASCII, then newline); any other id reads as one mark
const ALPHA = [...Array.from({ length: 95 }, (_, i) => String.fromCharCode(i + 32)), '\n'];
function decodeRaw(ids) { return ids.map((i) => ALPHA[i] ?? '·').join(''); }
// textSeq(ids, start, L) → a window of a text with a target at every position: the next character
function textSeqRaw(ids, start, L) {
  if (!(start >= 0 && start + L + 1 <= ids.length)) throw new Error('window');
  const w = ids.slice(start, start + L + 1);
  return { ids: w.slice(0, L), targets: w.slice(1).map((t, i) => [i, t]) };
}

const safe = (fn) => (...a) => { try { return fn(...a); } catch { return null; } };
const needle = safe(needleRaw);
const rules = safe(rulesRaw);
const encode = safe(encodeRaw);
const decode = safe(decodeRaw);
const textSeq = safe(textSeqRaw);
return { NEEDLE, NEEDLE_V, RULES, RULES_V, TEXT_V, needle, rules, encode, decode, textSeq };
})();

// vendor/organs/live-weights/fused.mjs, inlined byte for byte (imports read the scopes above; export removed)
const LW_FUSED = (() => {
// fused.mjs — the live path: one token in, one step out, no tape. This is the exact arithmetic of src/ttt.mjs's forward pass
// written as plain loops over flat arrays, so it runs a million tokens without building a graph; the WebGPU kernel on the page
// is held to agree with it. A runner keeps its state between tokens:
//   ttt     the fast weights M1 (d×h), M2 (h×d), their momentum S1, S2, and the last S embeddings. Constant size.
//   frozen  M1, M2 never change.
//   attn    every token's key and value, in a cache that grows (doubling, as a real KV-cache does) up to its window.
// Pure: no DOM, no I/O. Malformed input at the exported edge yields null.

// runner(model, opt) → { step(token, want) → logits | null, bytes(), cached(), n }. opt.f32: Float32 state (the live page).
function runnerRaw(model, opt = {}) {
  const { kind, cfg, P } = model, { d, h, S, V } = cfg, A = opt.f32 ? Float32Array : Float64Array, B = A.BYTES_PER_ELEMENT;
  const p = (k) => A.from(P[k].v);
  const E = p('E'), H = p('H'), hb = p('hb'), K = [], Vp = [], Q = [];
  for (let s = 0; s < S; s++) { K.push(p('K' + s)); Vp.push(p('V' + s)); Q.push(p('Q' + s)); }
  const hist = Array.from({ length: S }, () => new A(d)); let filled = 0;
  const from = opt.from || null, recent = new Int32Array(S).fill(-1);   // the last S tokens, newest first
  if (from) { for (let s = 0; s < S; s++) hist[s].set(from.hist.subarray(s * d, s * d + d)); filled = from.filled; if (from.recent) recent.set(from.recent); }
  const k = new A(d), v = new A(d), q = new A(d), z = new A(d), logits = new A(V);
  const st = { kind, n: 0, loss: 0, eta: 0, alpha: 0, beta: 0 };
  // mix the newest `filled` embeddings through projection set W into out
  const mix = (W, out) => { out.fill(0); for (let s = 0; s < filled; s++) { const x = hist[s], m = W[s]; for (let i = 0; i < d; i++) { const xi = x[i]; for (let j = d; j--;) out[j] += xi * m[i * d + j]; } } };
  const unit = (x) => { let s = 1e-6; for (let i = 0; i < d; i++) s += x[i] * x[i]; s = Math.sqrt(s); for (let i = d; i--;) x[i] /= s; };
  const head = () => { for (let j = V; j--;) { let s = hb[j]; for (let i = 0; i < d; i++) s += z[i] * H[i * V + j]; logits[j] = s; } return logits; };
  const push = (tok) => { if (!(tok >= 0 && tok < V)) throw new Error('token'); const last = hist.pop(); last.set(E.subarray(tok * d, tok * d + d)); hist.unshift(last); filled = Math.min(S, filled + 1); recent.copyWithin(1, 0); recent[0] = tok; };
  let step, bytes;
  if (kind === 'attn') {
    const F1 = p('F1'), f1 = p('f1'), F2 = p('F2'), f2 = p('f2'), slope = Math.exp(P.alibi.v[0]), ha = cfg.ha, win = Number.isFinite(cfg.window) ? cfg.window : Infinity;
    let cap = 16, KC = new A(cap * d), VC = new A(cap * d), len = 0, head0 = 0;   // a ring once the window is reached
    const a = new A(d), u = new A(ha);
    step = (tok, want) => {
      push(tok); mix(K, k); mix(Vp, v); mix(Q, q);
      if (len < win) {
        if (len === cap) { cap = Math.min(cap * 2, win === Infinity ? cap * 2 : Math.max(win, 1)); const k2 = new A(cap * d), v2 = new A(cap * d); k2.set(KC); v2.set(VC); KC = k2; VC = v2; }
        KC.set(k, len * d); VC.set(v, len * d); len++;
      } else { KC.set(k, head0 * d); VC.set(v, head0 * d); head0 = (head0 + 1) % len; }
      st.n++;
      if (!want) return null;
      const sc = new A(len), r = 1 / Math.sqrt(d); let mx = -Infinity;
      // slot t's distance back from the newest token (the cache is a ring once its window is full), for the ALiBi bias
      const newest = (head0 + len - 1) % len;
      for (let t = len; t--;) { let s = 0; for (let i = 0; i < d; i++) s += q[i] * KC[t * d + i]; sc[t] = s * r - slope * ((newest - t + len) % len); mx = Math.max(mx, sc[t]); }
      let tot = 0; for (let t = 0; t < len; t++) { sc[t] = Math.exp(sc[t] - mx); tot += sc[t]; }
      a.fill(0); for (let t = 0; t < len; t++) { const w = sc[t] / tot; for (let i = d; i--;) a[i] += w * VC[t * d + i]; }
      for (let j = ha; j--;) { let s = f1[j]; for (let i = 0; i < d; i++) s += a[i] * F1[i * ha + j]; u[j] = Math.tanh(s); }
      for (let j = d; j--;) { let s = f2[j]; for (let i = 0; i < ha; i++) s += u[i] * F2[i * d + j]; z[j] = a[j] + s + hist[0][j]; }
      return head();
    };
    bytes = () => (KC.length + VC.length + S * d) * B;
    st.cached = () => len;
  } else {
    const M1 = p('W1'), M2 = p('W2'), S1 = new A(d * h), S2 = new A(h * d);
    if (from) { M1.set(from.M1); M2.set(from.M2); S1.set(from.S1); S2.set(from.S2); }
    const act = new A(h), pr = new A(d), dp = new A(d), dh = new A(h);
    const G = {}; for (const g of ['eta', 'alpha', 'beta']) G[g] = { w: Array.from({ length: S }, (_, s) => p('G_' + g + s)), b: P['g_' + g].v[0] };
    const gate = (g) => { let s = G[g].b; for (let t = 0; t < filled; t++) { const x = hist[t], w = G[g].w[t]; for (let i = 0; i < d; i++) s += x[i] * w[i]; } return 1 / (1 + Math.exp(-s)); };
    // read(x, out): out = tanh(x·M1)·M2, leaving tanh(x·M1) in act
    const read = (x, out) => {
      for (let j = h; j--;) { let s = 0; for (let i = 0; i < d; i++) s += x[i] * M1[i * h + j]; act[j] = Math.tanh(s); }
      for (let j = d; j--;) { let s = 0; for (let i = 0; i < h; i++) s += act[i] * M2[i * d + j]; out[j] = s; }
    };
    step = (tok, want) => {
      push(tok); mix(K, k); mix(Vp, v); mix(Q, q); unit(k); unit(q);
      if (kind === 'ttt') {
        const eta = cfg.etaMax * gate('eta'), keep = 1 - cfg.alphaMax * gate('alpha'), beta = gate('beta');
        read(k, pr); let loss = 0;
        for (let j = 0; j < d; j++) { const e = pr[j] - v[j]; loss += e * e; dp[j] = 2 * e; }
        for (let i = h; i--;) { let s = 0; for (let j = 0; j < d; j++) s += M2[i * d + j] * dp[j]; dh[i] = s * (1 - act[i] * act[i]); }
        // the gradient step on the fast weights, with momentum and forgetting: S ← βS − η∇, M ← (1−α)M + S
        for (let i = h; i--;) for (let j = 0; j < d; j++) { const x = i * d + j; S2[x] = beta * S2[x] - eta * act[i] * dp[j]; M2[x] = keep * M2[x] + S2[x]; }
        for (let i = d; i--;) for (let j = 0; j < h; j++) { const x = i * h + j; S1[x] = beta * S1[x] - eta * k[i] * dh[j]; M1[x] = keep * M1[x] + S1[x]; }
        st.loss = loss; st.eta = eta; st.alpha = 1 - keep; st.beta = beta;
      }
      st.n++;
      if (!want) return null;
      read(q, pr); for (let j = d; j--;) z[j] = pr[j] + hist[0][j];
      return head();
    };
    bytes = () => (M1.length + M2.length + (kind === 'ttt' ? S1.length + S2.length : 0) + S * d) * B;
    st.cached = () => 0;
    st.fast = () => ({ M1, M2, S1, S2 });
    // snapshot() → a copy of everything the layer has learned while reading: the fast weights, their momentum, the last S tokens
    st.snapshot = () => { const hs = new A(S * d); for (let s = 0; s < S; s++) hs.set(hist[s], s * d); return { M1: A.from(M1), M2: A.from(M2), S1: A.from(S1), S2: A.from(S2), hist: hs, filled, recent: Int32Array.from(recent) }; };
  }
  st.step = (tok, want) => { try { return step(tok, want); } catch { return null; } };
  st.bytes = bytes;
  return st;
}
// the first of the largest (a later value must be strictly larger to take over)
const argmax = (x) => x.reduce((b, v, i, a) => (v > a[b] ? i : b), 0);
// runSeq(model, seq, opt) → { right, n, loss }: the sequence through a fresh runner, scored at its targets
function runSeqRaw(model, seq, opt = {}) {
  const r = runnerRaw(model, opt), want = new Map(seq.targets);
  let right = 0, loss = 0;
  for (const [t, tok] of seq.ids.entries()) {
    const lg = r.step(tok, want.has(t));
    if (!lg) continue;
    const tg = want.get(t); if (argmax(lg) === tg) right++;
    let mx = -Infinity; for (const x of lg) mx = Math.max(mx, x);
    let s = 0; for (const x of lg) s += Math.exp(x - mx);
    loss += Math.log(s) + mx - lg[tg];
  }
  return { right, n: seq.targets.length, loss: loss / seq.targets.length, bytes: r.bytes() };
}
// stateBytes(model, n) → the bytes of state after n tokens, worked out from the shapes (Float32): the claim T1 is about this
function stateBytesRaw(model, n) {
  const { kind, cfg } = model, { d, h, S } = cfg;
  if (kind === 'attn') return 4 * (2 * d * Math.min(n, Number.isFinite(cfg.window) ? cfg.window : n) + S * d);
  return 4 * ((kind === 'ttt' ? 4 : 2) * d * h + S * d);
}

const safe = (fn) => (...a) => { try { return fn(...a); } catch { return null; } };
const runner = safe(runnerRaw);
const runSeq = safe(runSeqRaw);
const stateBytes = safe(stateBytesRaw);
const top = safe(argmax);
return { runner, runSeq, stateBytes, top };
})();

// vendor/organs/femto-cube/featurize.mjs, inlined byte for byte (imports read the scopes above; export removed)
const FC_FEAT = (() => {
// featurize.mjs — vertex 0. Turns a text into a SET of hashed feature buckets (binary features, no model, no float).
// One featurizer for training (tools/) and for inference (the page), so the two can never drift: same file, same hash.
// Pure and total: never throws, no I/O. Hashing trick: FNV-1a (32 bit) mod D.
const isObj = (x) => typeof x === 'object' && x !== null && !Array.isArray(x);

/** fnv1a(s) → uint32 */
function fnv1a(s) {
  let h = 0x811c9dc5;
  const str = String(s);
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** buckets(features, D) → sorted unique bucket indices in [0, D); [] when D is not a positive integer */
function buckets(features, D) {
  if (!Number.isInteger(D) || D < 1) return [];
  return [...new Set(features.map((f) => fnv1a(f) % D))].sort((a, b) => a - b);
}

/** words(text) → up to 64 lower-case alphanumeric tokens */
function words(text) {
  return (String(text).toLowerCase().match(/[a-z0-9]+/g) || []).slice(0, 64);
}

/** charGrams(word) → the character 3-grams and 4-grams of '^word$' (ROUND 4: lets a misspelt, inflected or compound word share features with its relatives); [] for words of 3 letters or fewer */
function charGrams(word) {
  const out = [];
  if (word.length <= 3) return out;
  const x = '^' + word + '$';
  for (let n = 3; n <= 4; n++) for (let k = 0; k + n <= x.length; k++) out.push('c:' + x.slice(k, k + n));
  return out;
}

/** textFeatures(text, D) → buckets of: first word, every word, 4-letter prefixes of long words, adjacent word pairs, and (round 4) character 3/4-grams of words longer than 3 letters */
function textFeatures(text, D) {
  const w = words(subjectOf(text));
  const f = [];
  if (w.length) f.push('f:' + w[0]);
  for (let i = 0; i < w.length; i++) {
    f.push('w:' + w[i]);
    if (w[i].length > 4) f.push('p:' + w[i].slice(0, 4));
    f.push(...charGrams(w[i]));
    if (i > 0) f.push('b:' + w[i - 1] + '_' + w[i]);
  }
  return buckets(f, D);
}

// ---------------- ROUND 6: other VIEWS of the same text, so that members of a fold do not all read the same bag of words ----------------
/** orderFeatures(text, D) → buckets of WORD ORDER: the first three words with their position, the last two counted from the end, positional bigrams for the
 *  first words, every word trigram and skip-trigram (first and third word), and the length of the text in words (capped at 12) */
function orderFeatures(text, D) {
  const w = words(subjectOf(text)), f = [];
  for (let i = 0; i < w.length; i++) {
    if (i < 3) f.push('p' + i + ':' + w[i]);
    if (i >= w.length - 2) f.push('e' + (w.length - 1 - i) + ':' + w[i]);
    if (i > 0 && i < 4) f.push('b' + i + ':' + w[i - 1] + '_' + w[i]);
    if (i > 1) f.push('t:' + w[i - 2] + '_' + w[i - 1] + '_' + w[i], 's:' + w[i - 2] + '_*_' + w[i]);
  }
  f.push('n:' + Math.min(w.length, 12));
  return buckets(f, D);
}

/** charFeatures(text, D) → buckets of the character 3/4-grams of every word longer than three letters and nothing else (no whole words): robust to spelling and inflection */
function charFeatures(text, D) {
  return buckets(words(subjectOf(text)).flatMap((x) => charGrams(x)).concat(['x']), D);
}

/** surfaceFeatures(text, D) → buckets of how the text LOOKS: a capital first letter, a digit, a bracket, its length in 15-character steps (capped at 8),
 *  how many of . : ; , ! ? it holds, and the last two letters of every word and the first word */
function surfaceFeatures(text, D) {
  const s = subjectOf(text), f = ['cap:' + /^[A-Z]/.test(s), 'dig:' + /[0-9]/.test(s), 'par:' + /[(]/.test(s), 'len:' + Math.min(Math.floor(s.length / 15), 8), 'pun:' + (s.match(/[.:;,!?]/g) || []).length];
  const w = words(s);
  for (const x of w) f.push('suf:' + x.slice(-2));
  if (w.length) f.push('f:' + w[0]);
  return buckets(f, D);
}

// ---------------- ROUND 8: a record holds SEVERAL INDEPENDENT OBSERVATIONS of one item ----------------
// A commit is not only its subject: it also touched files, it may carry a body, and a person or a bot wrote it. The record packs them into one line:
//   subject ␟ files: A src/a.ts, M test/a.test.ts ␟ body: ... ␟ by: bot|human
// (a plain string with no separator is a record with a subject only). The older views read the subject; the views below read the other observations.
const SEP = ' \u241f ';
const seg = (text, key) => { const p = String(text).split(SEP).find((x) => x.startsWith(key + ': ')); return p === undefined ? '' : p.slice(key.length + 2); };
/** subjectOf(text) → the first segment of a record (the whole text when it has no separator) */
function subjectOf(text) { return String(text).split(SEP)[0]; }
/** filesOf(text) → up to 12 [status, path] pairs of a record's "files:" segment ([] when absent or "(none)") */
function filesOf(text) {
  return seg(text, 'files').split(', ').map((x) => x.trim()).filter((x) => /^[AMD] \S/.test(x)).slice(0, 12).map((x) => [x[0], x.slice(2)]);
}

/** pathFeatures(text, D) → buckets of WHICH files a change touched: each status, directory name, file name, extension and top-level directory; a marker when none are known */
function pathFeatures(text, D) {
  const fl = filesOf(text), f = [];
  if (fl.length === 0) f.push('nofiles');
  for (const [st, p] of fl) {
    const parts = p.toLowerCase().split('/'), base = parts[parts.length - 1], ext = base.includes('.') ? base.slice(base.lastIndexOf('.') + 1) : '';
    f.push('st:' + st, 'b:' + base, 'x:' + ext, 'sx:' + st + ext, 't:' + parts[0]);
    for (const d of parts.slice(0, -1)) for (const t of d.match(/[a-z0-9]+/g) || []) f.push('d:' + t);
    for (const t of base.match(/[a-z0-9]+/g) || []) f.push('n:' + t);
  }
  return buckets(f, D);
}

const DOC = /(^|\/)(docs?|documentation)\/|\.(md|mdx|rst|txt)$|(^|\/)(readme|changelog|license)/i, TST = /(^|\/)(tests?|__tests__|spec|e2e|fixtures?)\/|\.(test|spec)\.|_test\./i, CI = /(^|\/)(\.github|\.circleci|\.gitlab|\.husky|scripts)\/|(^|\/)(dockerfile|makefile)|\.ya?ml$/i, LOCK = /(lock\.ya?ml|lock\.json|\.lock)$/i, PKG = /(^|\/)package\.json$/i, TYP = /\.d\.ts$/i;
/** shapeFeatures(text, D) → buckets of the SHAPE of a change: how many files (in log2 steps), which kinds (docs, tests, ci/config, lock files, package.json, types, source), what share of them, which statuses, how deep */
function shapeFeatures(text, D) {
  const fl = filesOf(text), n = fl.length, f = ['n:' + Math.min(Math.floor(Math.log2(n + 1)), 4)];
  const kinds = { doc: 0, test: 0, ci: 0, lock: 0, pkg: 0, typ: 0 };
  let depth = 0;
  for (const [st, p] of fl) {
    if (DOC.test(p)) kinds.doc++; if (TST.test(p)) kinds.test++; if (CI.test(p)) kinds.ci++; if (LOCK.test(p)) kinds.lock++; if (PKG.test(p)) kinds.pkg++; if (TYP.test(p)) kinds.typ++;
    depth = Math.max(depth, p.split('/').length);
    f.push('s:' + st);
  }
  for (const [k, v] of Object.entries(kinds)) { f.push(k + ':' + (v === 0 ? 'none' : v === n ? 'all' : 'some')); if (n > 0) f.push(k + 'q:' + Math.floor((4 * v) / n)); }
  f.push('depth:' + Math.min(depth, 5), 'only:' + [...new Set(fl.map((x) => x[0]))].sort().join(''));
  return buckets(f, D);
}

/** bodyFeatures(text, D) → buckets of the words of the commit BODY (the part of the message after the subject), or a marker when there is none */
function bodyFeatures(text, D) {
  const b = seg(text, 'body'), w = b === '(none)' || b === '' ? [] : words(b);
  return buckets(w.length ? w.map((x) => 'w:' + x).concat(['has']) : ['none'], D);
}

/** authorFeatures(text, D) → buckets of WHO wrote the change: a bot, a person, or not known */
function authorFeatures(text, D) {
  const a = seg(text, 'by');
  return buckets(['by:' + (a === 'bot' || a === 'human' ? a : 'unknown')], D);
}

/** unionFeatures(text, D) → ONE bag of every observation: the subject words and the four views above, each in its own fifth of the D buckets (what a single femto reading the whole record would see) */
function unionFeatures(text, D) {
  const d = Math.floor(D / 5);
  return [textFeatures, pathFeatures, shapeFeatures, bodyFeatures, authorFeatures].flatMap((fn, j) => fn(text, d).map((i) => i + j * d));
}

// ---------------- ROUND 9: the observations round 8 could not have, and the FILES observation split into its own sub-cube ----------------
// A round-9 record adds three segments: "labels: a, b" (the pull request's labels), "issue: ..." (the titles of the issues it closes) and "diff: [path] + line ¦ - line (+n -m) ‖ ..."
// (the changed lines of at most three files). Views 11-18 are the eight sub-views of the files a change touched — the vertices of the files sub-cube (a vertex that is itself a cube).
const DIFFPART = /^\[([^\]]*)\] (.*?) \(\+(\d+) -(\d+)\)$/;
/** diffOf(text) → [{ path, lines: ['+ x', '- y'], add, del }] from a record's "diff:" segment ([] when absent or "(none)") */
function diffOf(text) {
  return seg(text, 'diff').split(' \u2016 ').map((p) => DIFFPART.exec(p.trim())).filter(Boolean).slice(0, 3).map((m) => ({ path: m[1], lines: m[2].split(' \u00a6 ').filter((l) => /^[+-] /.test(l)), add: +m[3], del: +m[4] }));
}
const lg = (n) => Math.min(Math.floor(Math.log2(n + 1)), 6);
/** diffFeatures(text, D) → buckets of the DIFF CONTENT: the words of the added lines and of the removed lines (marked apart), what kind of line changed (a comment, a test call,
 *  an import or export, a version number, a string), how many lines each way (log2 steps) and the extension of each diffed file; a marker when there is no diff */
function diffFeatures(text, D) {
  const parts = diffOf(text), f = [];
  if (parts.length === 0) f.push('nodiff');
  for (const p of parts) {
    const base = p.path.toLowerCase().split('/').pop();
    f.push('x:' + (base.includes('.') ? base.slice(base.lastIndexOf('.') + 1) : ''), 'na:' + lg(p.add), 'nd:' + lg(p.del), 'nb:' + (p.add > 0) + (p.del > 0));
    for (const l of p.lines) {
      const sg = l[0], body = l.slice(2);
      for (const w of words(body).slice(0, 12)) f.push(sg + w);
      if (/^(\/\/|#|\*|\/\*|<\!--)/.test(body)) f.push(sg + 'K:comment');
      if (/\b(it|test|describe|expect|assert)\s*[.(]/.test(body)) f.push(sg + 'K:testcall');
      if (/^(import|export|require|from)\b/.test(body)) f.push(sg + 'K:module');
      if (/\d+\.\d+\.\d+/.test(body)) f.push(sg + 'K:version');
      if (/^["'`]/.test(body) || /:\s*["'`]/.test(body)) f.push(sg + 'K:string');
    }
  }
  return buckets(f, D);
}

/** forgeFeatures(text, D) → buckets of what the FORGE says: the pull request's label names and their words, and the words of the closed issues' titles; markers when there are none */
function forgeFeatures(text, D) {
  const lab = seg(text, 'labels'), iss = seg(text, 'issue'), f = [];
  const ls = lab === '' || lab === '(none)' ? [] : lab.split(', ').filter(Boolean).slice(0, 8);
  if (ls.length === 0) f.push('nolabel');
  for (const l of ls) { f.push('L:' + l.toLowerCase()); for (const w of words(l)) f.push('l:' + w); }
  const iw = iss === '' || iss === '(none)' ? [] : words(iss).slice(0, 24);
  if (iw.length === 0) f.push('noissue');
  for (const w of iw) f.push('i:' + w);
  return buckets(f, D);
}

// the eight sub-views of the files observation (the files sub-cube). Each reads the same "files:" segment and sees one independent aspect of it. They read the paths without the
// " (+N more)" note a long list ends with (round 8's views read it as part of the last path; they are left as they were).
const files9 = (text) => filesOf(text).map(([st, p]) => [st, p.replace(/ \(\+\d+ more\)$/, '')]);
const parts1 = (p) => p.toLowerCase().split('/');
const extOf = (p) => { const b = parts1(p).pop(); return b.includes('.') ? b.slice(b.lastIndexOf('.') + 1) : ''; };
const kindsOf = (fl) => { const k = { doc: 0, test: 0, ci: 0, lock: 0, pkg: 0, typ: 0, cfg: 0, ex: 0 }; for (const [, p] of fl) { if (DOC.test(p)) k.doc++; if (TST.test(p)) k.test++; if (CI.test(p)) k.ci++; if (LOCK.test(p)) k.lock++; if (PKG.test(p)) k.pkg++; if (TYP.test(p)) k.typ++; if (CFG.test(p)) k.cfg++; if (EXM.test(p)) k.ex++; } return k; };
const CFG = /(^|\/)(tsconfig[^/]*\.json|\.?eslint[^/]*|\.prettier[^/]*|biome\.json|[^/]*\.config\.[cm]?[jt]s|\.editorconfig|\.npmrc|\.nvmrc|renovate\.json|turbo\.json|nx\.json|lerna\.json|pnpm-workspace\.yaml)$/i;
const EXM = /(^|\/)(examples?|playground|demos?|benchmarks?|bench|sandbox|apps\/docs?)\//i;
const share = (v, n) => (v === 0 ? 'none' : v === n ? 'all' : 'some');
/** filesPathFeatures — the words of every directory and file name (no status, no extension) */
function filesPathFeatures(text, D) { const fl = files9(text), f = fl.length ? [] : ['nofiles']; for (const [, p] of fl) for (const d of parts1(p)) for (const t of d.match(/[a-z0-9]+/g) || []) f.push('w:' + t); return buckets(f, D); }
/** filesExtFeatures — the extensions, alone and with the status */
function filesExtFeatures(text, D) { const fl = files9(text), f = fl.length ? [] : ['nofiles']; for (const [st, p] of fl) f.push('x:' + extOf(p), 'sx:' + st + extOf(p)); return buckets(f, D); }
/** filesTopFeatures — the top-level directory and the first two levels (in a monorepo: the package) */
function filesTopFeatures(text, D) { const fl = files9(text), f = fl.length ? [] : ['nofiles']; for (const [, p] of fl) { const q = parts1(p); f.push('t:' + (q.length > 1 ? q[0] : '.'), 't2:' + q.slice(0, Math.min(2, q.length - 1)).join('/')); } return buckets(f, D); }
/** filesCountFeatures — how many files were added, modified and deleted (log2 steps), which statuses occur, and whether the list was cut */
function filesCountFeatures(text, D) { const fl = files9(text), c = { A: 0, M: 0, D: 0 }; for (const [st] of fl) c[st]++; return buckets(['n:' + lg(fl.length), 'nA:' + lg(c.A), 'nM:' + lg(c.M), 'nD:' + lg(c.D), 'only:' + Object.keys(c).filter((k) => c[k]).join(''), 'more:' + /\(\+\d+ more\)/.test(seg(text, 'files'))], D); }
/** filesTestFeatures — the split between test files and the rest: none / some / all, and the test share in quarters */
function filesTestFeatures(text, D) { const fl = files9(text), n = fl.length, k = kindsOf(fl); return buckets(['test:' + share(k.test, n), 'src:' + share(n - k.test - k.doc, n), 'tq:' + (n ? Math.floor((4 * k.test) / n) : -1)], D); }
/** filesMaintFeatures — lock files, package.json, CI, tool configuration and type declarations touched: none / some / all */
function filesMaintFeatures(text, D) { const fl = files9(text), n = fl.length, k = kindsOf(fl); return buckets(['lock', 'pkg', 'ci', 'cfg', 'typ'].map((x) => x + ':' + share(k[x], n)), D); }
/** filesDocFeatures — documentation and example/playground/benchmark files touched: none / some / all, and the docs share in quarters */
function filesDocFeatures(text, D) { const fl = files9(text), n = fl.length, k = kindsOf(fl); return buckets(['doc:' + share(k.doc, n), 'ex:' + share(k.ex, n), 'dq:' + (n ? Math.floor((4 * k.doc) / n) : -1)], D); }
/** filesNameFeatures — the file names themselves (with and without the status) and how deep they sit */
function filesNameFeatures(text, D) { const fl = files9(text), f = fl.length ? [] : ['nofiles']; for (const [st, p] of fl) { const q = parts1(p); f.push('b:' + q[q.length - 1], 'sb:' + st + q[q.length - 1], 'dp:' + Math.min(q.length, 6)); } return buckets(f, D); }
const FILES_SUBVIEWS = Object.freeze([11, 12, 13, 14, 15, 16, 17, 18]);
/** filesFlatFeatures(text, D) → the eight files sub-views in ONE bag, each in its own eighth of the buckets (the flat files vertex the sub-cube is measured against) */
function filesFlatFeatures(text, D) {
  const d = Math.floor(D / 8);
  return [filesPathFeatures, filesExtFeatures, filesTopFeatures, filesCountFeatures, filesTestFeatures, filesMaintFeatures, filesDocFeatures, filesNameFeatures].flatMap((fn, j) => fn(text, d).map((i) => i + j * d));
}
/** allFeatures(text, D) → EVERY observation of a round-9 record in one bag, each in its own sixth: subject words, the flat files view, body, author, forge, diff (the single femto) */
function allFeatures(text, D) {
  const d = Math.floor(D / 6);
  return [textFeatures, filesFlatFeatures, bodyFeatures, authorFeatures, forgeFeatures, diffFeatures].flatMap((fn, j) => fn(text, d).map((i) => i + j * d));
}

const VIEWS = [textFeatures, orderFeatures, charFeatures, surfaceFeatures, pathFeatures, shapeFeatures, bodyFeatures, authorFeatures, unionFeatures, diffFeatures, forgeFeatures,
  filesPathFeatures, filesExtFeatures, filesTopFeatures, filesCountFeatures, filesTestFeatures, filesMaintFeatures, filesDocFeatures, filesNameFeatures, filesFlatFeatures, allFeatures];
const N_VIEWS = VIEWS.length;
/** the views a member can read: 0 subject words, 1 subject order, 2 subject characters, 3 subject surface, 4 files touched, 5 shape of the change, 6 body, 7 author, 8 all of round 8's in one bag,
 *  9 diff content, 10 forge (labels + issues), 11-18 the files sub-views (paths, extensions, top dirs, counts, test split, maintenance, docs, names), 19 the files sub-views in one bag, 20 every round-9 observation in one bag */
function viewFeatures(view, text, D) {
  return Number.isInteger(view) && view >= 0 && view < VIEWS.length ? VIEWS[view](text, D) : [];
}

/** shape(s) → a character-class skeleton: upper→A, lower→a, digit→9 (a zero that opens a number stays 0), runs of A/a/9 collapse, other chars stay */
function shape(s) {
  const str = String(s).slice(0, 40);
  let out = '';
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    const c = /[A-Z]/.test(ch) ? 'A' : /[a-z]/.test(ch) ? 'a' : ch === '0' && !/[0-9]/.test(str[i - 1] || '') ? '0' : /[0-9]/.test(ch) ? '9' : ch;
    out += (c === 'A' || c === 'a' || c === '9') && out.endsWith(c) ? '' : c;
  }
  return out;
}

const typeOf = (v) => (v === null ? 'null' : Array.isArray(v) ? 'array' : typeof v);
const SHAPED = new Set(['name', 'version']);
const EACH = new Set(['scripts', 'dependencies', 'devDependencies']);

/** configFeatures(text, D) → buckets of structural tokens of a JSON config: parse failure, missing keys, key/type pairs,
 *  character-class shapes of name and version, the value of "type", and the value types inside scripts and dependencies */
function configFeatures(text, D) {
  let m;
  try { m = JSON.parse(text); } catch { return buckets(['PARSEFAIL'], D); }
  if (!isObj(m)) return buckets(['NOTOBJ'], D);
  const f = ['OK'];
  for (const k of ['name', 'version']) if (!(k in m)) f.push('miss:' + k);
  for (const [k, v] of Object.entries(m).slice(0, 40)) {
    f.push('k:' + k, 't:' + k + ':' + typeOf(v));
    if (typeof v === 'string' && SHAPED.has(k)) f.push('s:' + k + ':' + shape(v), 'l:' + k + ':' + (v.length === 0 ? '0' : v.length > 214 ? 'long' : 'ok'));
    if (k === 'type' && typeof v === 'string') f.push('v:type:' + v);
    if (EACH.has(k) && isObj(v)) for (const x of Object.values(v).slice(0, 30)) f.push('e:' + k + ':' + typeOf(x));
  }
  return buckets(f, D);
}
return { fnv1a, buckets, words, charGrams, textFeatures, orderFeatures, charFeatures, surfaceFeatures, SEP, subjectOf, filesOf, pathFeatures, shapeFeatures, bodyFeatures, authorFeatures, unionFeatures, diffOf, diffFeatures, forgeFeatures, filesPathFeatures, filesExtFeatures, filesTopFeatures, filesCountFeatures, filesTestFeatures, filesMaintFeatures, filesDocFeatures, filesNameFeatures, FILES_SUBVIEWS, filesFlatFeatures, allFeatures, N_VIEWS, viewFeatures, shape, configFeatures };
})();

// vendor/organs/femto-cube/bpe.mjs, inlined byte for byte (imports read the scopes above; export removed)
const FC_BPE = (() => {
// bpe.mjs — ROUND 9. The byte-level BPE tokenizer of vertex 7 (RoBERTa's: GPT-2 byte-to-unicode table, GPT-2 pre-tokenizer pattern, merges by rank), in plain JS, so that the
// browser and the scoring run feed vertex 7 EXACTLY the token ids it was trained on (checked id for id against the Hugging Face tokenizer, test/bpe.test.mjs). No I/O, no model:
// it is given the vocabulary (token -> id) and the merges text. Pure and total: never throws.
const PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const BOS = 0, PAD = 1, EOS = 2, UNK = 3;

/** byteTable() → the 256-entry byte -> printable unicode character table of GPT-2 */
function byteTable() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const t = new Array(256);
  for (const b of bs) t[b] = String.fromCharCode(b);
  let n = 0;
  for (let b = 0; b < 256; b++) if (t[b] === undefined) t[b] = String.fromCharCode(256 + n++);
  return t;
}

/** makeTokenizer(vocab, mergesText) → { encode(text, maxlen) → ids } | null. vocab: { token: id }; mergesText: the merges.txt lines "a b" (line i has rank i) */
function makeTokenizer(vocab, mergesText) {
  if (!vocab || typeof vocab !== 'object' || typeof mergesText !== 'string') return null;
  // the merges in rank order (line i has rank i; RoBERTa's "#version" header is a harmless rank-0 entry no pair of real tokens can equal)
  const merges = mergesText.split('\n').map((l) => l.trimEnd().split(' ')), rank = new Map(merges.map((m, i) => [m.join(' '), i]));
  const table = byteTable(), enc = new TextEncoder(), cache = new Map();
  const bpe = (word) => {
    if (cache.has(word)) return cache.get(word);
    let parts = [...word];
    for (;;) {
      const found = []; // the ranks of every adjacent pair that is a merge
      for (let i = 0; i + 1 < parts.length; i++) { const r = rank.get(parts[i] + ' ' + parts[i + 1]); if (r !== undefined) found.push(r); }
      if (found.length === 0) break;
      const [a, b] = merges[Math.min(...found)], next = []; // the best-ranked merge, applied to every occurrence at once
      for (let i = 0; i < parts.length; i++) {
        if (parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++; } else next.push(parts[i]);
      }
      parts = next;
    }
    const ids = parts.map((p) => (Object.hasOwn(vocab, p) ? vocab[p] : UNK));
    cache.set(word, ids);
    return ids;
  };
  return {
    /** encode(text, maxlen) → [BOS, ...tokens (at most maxlen - 2), EOS] */
    encode(text, maxlen) {
      const ids = [];
      for (const m of String(text).matchAll(PAT)) ids.push(...bpe(Array.from(enc.encode(m[0]), (b) => table[b]).join('')));
      const cap = Number.isInteger(maxlen) && maxlen >= 2 ? maxlen - 2 : ids.length;
      return [BOS, ...ids.slice(0, cap), EOS];
    },
  };
}
return { BOS, byteTable, makeTokenizer };
})();

// vendor/organs/femto-cube/femto.mjs, inlined byte for byte (imports read the scopes above; export removed)
const FC_FEMTO = (() => {
const { viewFeatures, N_VIEWS } = FC_FEAT;
// femto.mjs — a FEMTO: a kilobyte expert. Two formats, one door (pack / unpack / predict dispatch on the model):
//   FMT1  an int8 softmax regression over hashed features.           Size = 11 + K + K*D bytes (K labels, D buckets).
//   FMT7  (ROUND 9) the OPEN cube: an FMT6-style cube in which a vertex may itself be a CUBE of nodes (Thomas Frumkin's hypercube fold); see below.
//   FMT6  (ROUND 8) a CUBE of members that each read an INDEPENDENT observation, trained jointly into one shared latent and combined there by an entropy-surface rule; see below.
//   FMT5  (ROUND 7) a STITCH: members that read different views are carried by ONE orthogonal map each into a shared latent, combined THERE, then decoded; see below.
//   FMT4  (ROUND 6) an entropy-gated ROUTER over members that read different views of the text; see below.
//   FMT3  (ROUND 5) a FOLD of FMT1/FMT2 members composed by product (nesting) or by vote (the baseline); see below.
//   FMT2  (ROUND 4) the same features into ONE HIDDEN LAYER of H ReLU units, then a softmax over K labels. int8 at rest, one scale per layer.
//         Size = 17 + H + D*H + K + K*H bytes. The hidden layer lets two features act together (a flat model can only add them up).
// No float math at rest, no GPU, no library: runs in a browser tab or on a microcontroller. Pure and total: never throws.
const MAGIC = Object.freeze([0x46, 0x4d, 0x54, 0x31]); // "FMT1"
const HEADER = 11;

const finitePos = (x) => typeof x === 'number' && Number.isFinite(x) && x > 0;
const shapeOk = (K, D) => Number.isInteger(K) && Number.isInteger(D) && K >= 2 && K <= 255 && D >= 1 && D <= 65535;

/** quantize(wFloat, bFloat, K, D) → { K, D, scale, bias:Int8Array, w:Int8Array } | null. One shared scale = max|value| / 127. */
function quantize(wf, bf, K, D) {
  if (!shapeOk(K, D) || !wf || !bf || wf.length !== K * D || bf.length !== K) return null;
  let mx = 0;
  for (const v of wf) mx = Math.max(mx, Math.abs(v));
  for (const v of bf) mx = Math.max(mx, Math.abs(v));
  if (!Number.isFinite(mx)) return null;
  const scale = mx === 0 ? 1 : mx / 127;
  return { K, D, scale: Math.fround(scale), bias: Int8Array.from(bf, (v) => Math.round(v / scale)), w: Int8Array.from(wf, (v) => Math.round(v / scale)) };
}

/** pack(model) → Uint8Array | null   (a model with an H is a hidden-layer FMT2 model) */
function pack(m) {
  if (m && m.open !== undefined) return packOpen(m);
  if (m && m.nodes !== undefined) return packCube(m);
  if (m && m.faces !== undefined) return packStitch(m);
  if (m && m.views !== undefined) return packRouter(m);
  if (m && m.members !== undefined) return packFold(m);
  if (m && m.H !== undefined) return pack2(m);
  if (!m || !shapeOk(m.K, m.D) || !finitePos(m.scale) || !m.bias || !m.w || m.bias.length !== m.K || m.w.length !== m.K * m.D) return null;
  const out = new Uint8Array(HEADER + m.K + m.K * m.D);
  const dv = new DataView(out.buffer);
  out.set(MAGIC, 0);
  out[4] = m.K;
  dv.setUint16(5, m.D, true);
  dv.setFloat32(7, m.scale, true);
  out.set(Uint8Array.from(m.bias, (v) => v & 0xff), HEADER);
  out.set(Uint8Array.from(m.w, (v) => v & 0xff), HEADER + m.K);
  return out;
}

/** unpack(bytes) → model | null (wrong magic, wrong length, bad scale all refuse) */
function unpack(bytes) {
  if (bytes instanceof Uint8Array && bytes[3] === MAGIC7[3]) return unpackOpen(bytes); // "FMT7": an open cube
  if (bytes instanceof Uint8Array && bytes[3] === MAGIC6[3]) return unpackCube(bytes); // "FMT6": a cube
  if (bytes instanceof Uint8Array && bytes[3] === MAGIC5[3]) return unpackStitch(bytes); // "FMT5": a stitch
  if (bytes instanceof Uint8Array && bytes[3] === MAGIC4[3]) return unpackRouter(bytes); // "FMT4": a router
  if (bytes instanceof Uint8Array && bytes[3] === MAGIC3[3]) return unpackFold(bytes); // "FMT3": a fold
  if (bytes instanceof Uint8Array && bytes[3] === MAGIC2[3]) return unpack2(bytes); // "FMT2": the hidden-layer format
  // one length test covers every short input: a missing byte makes the expected length NaN
  if (!(bytes instanceof Uint8Array) || bytes.length !== HEADER + bytes[4] + bytes[4] * (bytes[5] | (bytes[6] << 8))) return null;
  for (let i = 0; i < 4; i++) if (bytes[i] !== MAGIC[i]) return null;
  const K = bytes[4];
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const D = dv.getUint16(5, true);
  const scale = dv.getFloat32(7, true);
  if (K < 2 || D < 1 || !finitePos(scale)) return null;
  return { K, D, scale, bias: Int8Array.from(bytes.subarray(HEADER, HEADER + K)), w: Int8Array.from(bytes.subarray(HEADER + K)) };
}

/** predict(model, idxs) → { probs, top, p, margin } | null.  idxs = active feature buckets; out-of-range buckets are ignored. */
function predict(m, idxs, text) {
  if (!m || !Array.isArray(idxs)) return null;
  const probs = m.open !== undefined ? openProbs(m, text) : m.nodes !== undefined ? cubeProbs(m, text) : m.faces !== undefined ? stitchProbs(m, text) : m.views !== undefined ? routerProbs(m, text) : m.members !== undefined ? foldProbs(m, idxs) : memberProbs(m, idxs);
  if (!probs) return null;
  const top = probs.indexOf(Math.max(...probs));
  const second = Math.max(...probs.filter((_, k) => k !== top));
  return { probs, top, p: probs[top], margin: probs[top] - second };
}

// one femto's softmax (FMT1 flat or FMT2 hidden layer), or null for a broken hidden model
function memberProbs(m, idxs) {
  const { K, D } = m;
  const z = m.H !== undefined ? hiddenLogits(m, idxs) : Array.from({ length: K }, (_, k) => {
    let s = m.bias[k];
    for (const i of idxs) if (Number.isInteger(i) && i >= 0 && i < D) s += m.w[k * D + i];
    return s * m.scale;
  });
  if (!z) return null;
  const mx = Math.max(...z);
  const e = z.map((v) => Math.exp(v - mx));
  const tot = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / tot);
}

// ---------------- FMT2: one hidden layer (round 4) ----------------
const MAGIC2 = Object.freeze([0x46, 0x4d, 0x54, 0x32]); // "FMT2"
const HEADER2 = 17; // magic 4, K u8, D u16, H u16, s1 f32, s2 f32
const shape2Ok = (K, D, H) => shapeOk(K, D) && Number.isInteger(H) && H >= 1 && H <= 65535;

/** quantizeHidden({ w1, b1, w2, b2 }, K, D, H) → model | null. w1 is feature-major (D*H: bucket i, unit j at i*H+j), w2 is K*H (label k, unit j at k*H+j).
 *  One shared scale per layer = max|value| / 127. */
function quantizeHidden(f, K, D, H) {
  if (!f || !shape2Ok(K, D, H) || !f.w1 || !f.b1 || !f.w2 || !f.b2 || f.w1.length !== D * H || f.b1.length !== H || f.w2.length !== K * H || f.b2.length !== K) return null;
  const sc = (...arrs) => {
    let mx = 0;
    for (const a of arrs) for (const v of a) mx = Math.max(mx, Math.abs(v));
    return Number.isFinite(mx) ? (mx === 0 ? 1 : mx / 127) : NaN;
  };
  const s1 = sc(f.w1, f.b1), s2 = sc(f.w2, f.b2);
  if (!Number.isFinite(s1) || !Number.isFinite(s2)) return null;
  const q = (a, s) => Int8Array.from(a, (v) => Math.round(v / s));
  return { K, D, H, s1: Math.fround(s1), s2: Math.fround(s2), b1: q(f.b1, s1), w1: q(f.w1, s1), b2: q(f.b2, s2), w2: q(f.w2, s2) };
}

function pack2(m) {
  if (!shape2Ok(m.K, m.D, m.H) || !finitePos(m.s1) || !finitePos(m.s2) || !m.b1 || !m.w1 || !m.b2 || !m.w2) return null;
  if (m.b1.length !== m.H || m.w1.length !== m.D * m.H || m.b2.length !== m.K || m.w2.length !== m.K * m.H) return null;
  const out = new Uint8Array(HEADER2 + m.H + m.D * m.H + m.K + m.K * m.H);
  const dv = new DataView(out.buffer);
  out.set(MAGIC2, 0);
  out[4] = m.K;
  dv.setUint16(5, m.D, true);
  dv.setUint16(7, m.H, true);
  dv.setFloat32(9, m.s1, true);
  dv.setFloat32(13, m.s2, true);
  let o = HEADER2;
  for (const a of [m.b1, m.w1, m.b2, m.w2]) { out.set(Uint8Array.from(a, (v) => v & 0xff), o); o += a.length; }
  return out;
}

function unpack2(bytes) {
  const head = new Uint8Array(HEADER2); // a copy, zero-padded: a short input reads as zeros and is refused below, it never throws
  head.set(bytes.subarray(0, HEADER2));
  for (let i = 0; i < 4; i++) if (head[i] !== MAGIC2[i]) return null;
  const dv = new DataView(head.buffer);
  const K = head[4], D = dv.getUint16(5, true), H = dv.getUint16(7, true), s1 = dv.getFloat32(9, true), s2 = dv.getFloat32(13, true);
  if (!shape2Ok(K, D, H) || !finitePos(s1) || !finitePos(s2) || bytes.length !== HEADER2 + H + D * H + K + K * H) return null;
  let o = HEADER2;
  const take = (n) => { const a = Int8Array.from(bytes.subarray(o, o + n)); o += n; return a; };
  return { K, D, H, s1, s2, b1: take(H), w1: take(D * H), b2: take(K), w2: take(K * H) };
}

// the hidden layer: a[j] = s1 * (b1[j] + sum of w1 over the active buckets), h = ReLU(a), z[k] = s2 * (b2[k] + sum_j w2[k][j] * h[j])
function hiddenLogits(m, idxs) {
  const { K, D, H, s1, s2, b1, w1, b2, w2 } = m;
  if (!shape2Ok(K, D, H) || !finitePos(s1) || !finitePos(s2) || !b1 || !w1 || !b2 || !w2 || b1.length !== H || w1.length !== D * H || b2.length !== K || w2.length !== K * H) return null;
  const a = Array.from(b1);
  for (const i of idxs) if (Number.isInteger(i) && i >= 0) w1.subarray(i * H, (i + 1) * H).forEach((v, j) => { a[j] += v; }); // a bucket past the end selects an empty slice: inert
  const h = a.map((v) => Math.max(0, v * s1));
  return Array.from({ length: K }, (_, k) => {
    let s = b2[k];
    for (let j = 0; j < H; j++) s += w2[k * H + j] * h[j];
    return s * s2;
  });
}

// ---------------- FMT3: a FOLD of members (round 5) ----------------
// Several femtos composed STRUCTURALLY, not just added up. All members read the same hashed buckets (same D). Two ways to compose:
//   product (mode 0): each label is a list of 1..4 factors (member, class) and its score is the PRODUCT of those members' probabilities, normalised
//                     over the labels. A label can be "stack python AND shape cli", or "group 0 AND the group-0 specialist's class 2": nesting.
//   vote    (mode 1): every member answers the same K labels and the answers are averaged. This is the baseline a fold has to beat.
// A member is an FMT1 or FMT2 femto, never another fold. Layout: "FMT3", mode u8, K u8, M u8, then M x [len u32 LE, member bytes], then (product only)
// for each label: nf u8, then nf x [member u8, class u8].
const MAGIC3 = Object.freeze([0x46, 0x4d, 0x54, 0x33]); // "FMT3"
const FOLD_PRODUCT = 0;
const FOLD_VOTE = 1;
const isMember = (x) => !!x && typeof x === 'object' && x.members === undefined && shapeOk(x.K, x.D);

function foldOk(m) {
  if (!m || !shapeOk(m.K, 1) || (m.mode !== FOLD_PRODUCT && m.mode !== FOLD_VOTE)) return false;
  if (!Array.isArray(m.members) || m.members.length < 1 || m.members.length > 255 || !m.members.every(isMember)) return false;
  if (!m.members.every((x) => x.D === m.members[0].D) || m.D !== m.members[0].D) return false;
  if (m.mode === FOLD_VOTE) return m.members.every((x) => x.K === m.K);
  if (!Array.isArray(m.terms) || m.terms.length !== m.K) return false;
  return m.terms.every((t) => Array.isArray(t) && t.length >= 1 && t.length <= 4 && t.every((f) => Array.isArray(f) && f.length === 2 && Number.isInteger(f[0]) && f[0] >= 0 && f[0] < m.members.length && Number.isInteger(f[1]) && f[1] >= 0 && f[1] < m.members[f[0]].K));
}

function packFold(m) {
  if (!foldOk(m)) return null;
  const parts = [Uint8Array.from([...MAGIC3, m.mode, m.K, m.members.length])];
  for (const x of m.members) {
    const b = pack(x);
    if (!b) return null;
    const len = new Uint8Array(4);
    new DataView(len.buffer).setUint32(0, b.length, true);
    parts.push(len, b);
  }
  if (m.mode === FOLD_PRODUCT) for (const t of m.terms) parts.push(Uint8Array.from([t.length, ...t.flat()]));
  const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function unpackFold(bytes) {
  const head = new Uint8Array(7); // a zero-padded copy: a short input reads as zeros and is refused below, it never throws
  head.set(bytes.subarray(0, 7));
  for (let i = 0; i < 4; i++) if (head[i] !== MAGIC3[i]) return null;
  const mode = head[4], K = head[5], M = head[6];
  let o = 7;
  const members = [];
  for (let j = 0; j < M; j++) {
    const hdr = new Uint8Array(4);
    hdr.set(bytes.subarray(o, o + 4));
    const len = new DataView(hdr.buffer).getUint32(0, true);
    o += 4;
    if (len > bytes.length - o) return null;
    const x = unpack(bytes.subarray(o, o + len));
    if (!isMember(x)) return null;
    members.push(x);
    o += len;
  }
  const terms = [];
  if (mode === FOLD_PRODUCT) {
    for (let k = 0; k < K; k++) {
      const nf = bytes[o++]; // a missing or out-of-range count is refused by foldOk below
      if (o + 2 * nf > bytes.length) return null;
      terms.push(Array.from({ length: nf }, (_, f) => [bytes[o + 2 * f], bytes[o + 2 * f + 1]]));
      o += 2 * nf;
    }
  }
  const m = { K, D: members.length ? members[0].D : 0, mode, members, terms };
  return o === bytes.length && foldOk(m) ? m : null;
}

// the composed answer: probabilities over the K labels, or null when a member is broken
function foldProbs(m, idxs) {
  if (!foldOk(m)) return null;
  const ps = m.members.map((x) => predict(x, idxs));
  if (ps.some((p) => p === null)) return null;
  if (m.mode === FOLD_VOTE) return Array.from({ length: m.K }, (_, k) => ps.reduce((a, p) => a + p.probs[k], 0) / ps.length);
  const raw = m.terms.map((t) => t.reduce((a, [mi, ci]) => a * ps[mi].probs[ci], 1));
  const tot = raw.reduce((a, b) => a + b, 0);
  return tot > 0 ? raw.map((v) => v / tot) : null;
}

// ---------------- FMT4: an entropy-gated ROUTER over members that read DIFFERENT views of the text (round 6) ----------------
// Members are FMT1/FMT2 femtos, each reading its own view of the same text (0 words, 1 order, 2 characters, 3 surface; see featurize.mjs viewFeatures), so that
// rearranging them can add information a bag of words does not hold. The router does not vote: it reads the ENTROPY SURFACE over the members, one normalised
// entropy per member (0 = certain, 1 = no idea). While the surface is flat (the members' entropies differ by less than the model's coast threshold) it COASTS: the most certain member
// answers alone and nothing is combined. When the gradient steepens it acts: a log-linear pool in which each member counts by (1 - entropy)^2.
// (The estate's reading of Gary W. Floyd's Guided Entropy Principle — act on a steepening gradient, otherwise coast — not an implementation of his work.)
// The coasting threshold is part of the model (percent, u8), so it is data in the file, not a constant hidden in the code.
// Layout: "FMT4", K u8, M u8, coast u8 (percent), then M x [view u8, len u32 LE, member bytes].
const MAGIC4 = Object.freeze([0x46, 0x4d, 0x54, 0x34]); // "FMT4"
const LOG_FLOOR = 1e-9;

function routerOk(m) {
  if (!shapeOk(m.K, 1) || !Array.isArray(m.members) || m.members.length < 1 || m.members.length > 255 || !m.members.every(isMember)) return false;
  if (!m.members.every((x) => x.K === m.K) || m.D !== m.members[0].D) return false;
  if (!(typeof m.coast === 'number' && m.coast >= 0 && m.coast <= 1)) return false;
  return Array.isArray(m.views) && m.views.length === m.members.length && m.views.every((v) => Number.isInteger(v) && v >= 0 && v <= 3);
}

function packRouter(m) {
  if (!routerOk(m) || Math.round(m.coast * 100) / 100 !== m.coast) return null; // the threshold is stored as a whole percent
  const parts = [Uint8Array.from([...MAGIC4, m.K, m.members.length, Math.round(m.coast * 100)])];
  for (let j = 0; j < m.members.length; j++) {
    const b = pack(m.members[j]);
    if (!b) return null;
    const hdr = new Uint8Array(5);
    hdr[0] = m.views[j];
    new DataView(hdr.buffer).setUint32(1, b.length, true);
    parts.push(hdr, b);
  }
  const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function unpackRouter(bytes) {
  const head = new Uint8Array(7); // a zero-padded copy: a short input reads as zeros and is refused below, it never throws
  head.set(bytes.subarray(0, 7));
  for (let i = 0; i < 4; i++) if (head[i] !== MAGIC4[i]) return null;
  const K = head[4], M = head[5], coast = head[6] / 100;
  let o = 7;
  const members = [], views = [];
  for (let j = 0; j < M; j++) {
    const hdr = new Uint8Array(5);
    hdr.set(bytes.subarray(o, o + 5));
    const len = new DataView(hdr.buffer).getUint32(1, true);
    o += 5;
    if (len > bytes.length - o) return null;
    const x = unpack(bytes.subarray(o, o + len));
    if (!isMember(x)) return null;
    views.push(hdr[0]);
    members.push(x);
    o += len;
  }
  const m = { K, D: members.length ? members[0].D : 0, coast, views, members };
  return o === bytes.length && routerOk(m) ? m : null;
}

const entropyOf = (p) => -p.reduce((a, x) => a + (x > 0 ? x * Math.log(x) : 0), 0) / Math.log(p.length);

// the routed answer: probabilities over the K labels, or null (a broken model, a member that cannot answer, a text that is not a string)
function routerProbs(m, text) {
  if (!routerOk(m) || typeof text !== 'string') return null;
  const ps = m.members.map((x, j) => predict(x, viewFeatures(m.views[j], text, x.D)));
  if (ps.some((p) => p === null)) return null;
  const H = ps.map((p) => entropyOf(p.probs));
  const low = Math.min(...H);
  if (Math.max(...H) - low < m.coast) return ps[H.indexOf(low)].probs; // a flat surface: coast, the most certain member answers alone
  const w = H.map((h) => (1 - h) ** 2), z = w.reduce((a, b) => a + b, 0);
  const score = ps[0].probs.map((_, k) => ps.reduce((a, p, j) => a + (w[j] / z) * Math.log(p.probs[k] + LOG_FLOOR), 0)); // z > 0: the surface is steep, so some member is not at entropy 1
  const mx = Math.max(...score), e = score.map((v) => Math.exp(v - mx)), tot = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / tot);
}

// ---------------- FMT5: a STITCH of members in a SHARED LATENT (round 7) ----------------
// Round 7 tests one mechanism from outside the estate: Balestriero & LeCun, "Proving and Improving the Platonic Representation Hypothesis with JEPAs"
// (Brown / NYU / AMI Labs, 2026) — models trained SEPARATELY on good views of the same thing converge to the same representation up to ONE rotation, so
// they combine by a learned rotation into a shared latent, not by a vote or a concatenation in the output lane. This is the estate's small reading of that, not their
// result: each member (an FMT2 femto) reads its own view of the text (see featurize.mjs viewFeatures); its HIDDEN PRE-ACTIVATION vector (H numbers, before the ReLU)
// is its latent; ONE orthogonal H x H map per member (stored as float32, checked to be orthogonal when loaded) carries that latent into the shared space; the shared latent
// is the MEAN of the carried latents; one shared head (an FMT1 femto over the H shared units, after a ReLU) decodes it. The members' own heads are not used.
// Mode 1 (VOTE) is the control: the SAME members, the SAME views, but the answers are averaged in the output lane (the "commit lane") and the maps and head are unused.
// Layout: "FMT5", mode u8, K u8, M u8, H u8, then M x [view u8, len u32 LE, member bytes (FMT2), H*H float32 LE (row-major: carried[k] = sum_q R[k*H+q] * a[q])],
// then [len u32 LE, head bytes (FMT1, K labels over D = H)].
const MAGIC5 = Object.freeze([0x46, 0x4d, 0x54, 0x35]); // "FMT5"
const STITCH_ROTATE = 0;
const STITCH_VOTE = 1;
const ORTHO_TOL = 2 ** -10; // how far from orthogonal (R^T R = I) a stored map may be (about 0.001, a power of two so a test can sit exactly on it): float32 rounding is ~1e-7, so this refuses anything that is not a rotation or a reflection
const isHidden = (x) => isMember(x) && x.H !== undefined;

// is R (H*H numbers) an orthogonal map? NaN and Infinity fail the comparison, so they are refused here too
function orthoOk(R, H) {
  if (!R || R.length !== H * H) return false;
  for (let p = 0; p < H; p++) for (let q = 0; q < H; q++) {
    let s = 0;
    for (let k = 0; k < H; k++) s += R[k * H + p] * R[k * H + q];
    if (!(Math.abs(s - (p === q ? 1 : 0)) <= ORTHO_TOL)) return false;
  }
  return true;
}

function stitchOk(m) {
  if (!m || (m.mode !== STITCH_ROTATE && m.mode !== STITCH_VOTE) || !shapeOk(m.K, 1)) return false;
  if (!Array.isArray(m.members) || m.members.length < 1 || m.members.length > 255 || !m.members.every(isHidden)) return false;
  const H = m.members[0].H;
  if (H > 255 || m.H !== H || m.D !== m.members[0].D || !m.members.every((x) => x.D === m.D && x.H === H && x.K === m.K)) return false;
  if (!Array.isArray(m.faces) || m.faces.length !== m.members.length || !m.faces.every((v) => Number.isInteger(v) && v >= 0 && v <= 3)) return false;
  if (!Array.isArray(m.rots) || m.rots.length !== m.members.length || !m.rots.every((R) => orthoOk(R, H))) return false;
  const h = m.head;
  return isMember(h) && h.H === undefined && h.K === m.K && h.D === H && finitePos(h.scale) && !!h.bias && !!h.w && h.bias.length === h.K && h.w.length === h.K * H;
}

// a member's latent: its hidden pre-activation s1 * (b1 + sum of w1 over the active buckets), or null for a broken member
function latentOf(m, idxs) {
  const { K, D, H, s1, b1, w1 } = m;
  if (!shape2Ok(K, D, H) || !finitePos(s1) || !b1 || !w1 || b1.length !== H || w1.length !== D * H) return null;
  return Array.from(b1, (b, j) => idxs.reduce((s, i) => s + w1[i * H + j], b) * s1); // the buckets come from viewFeatures, always in [0, D)
}

function packStitch(m) {
  if (!stitchOk(m)) return null;
  const H = m.H;
  const parts = [Uint8Array.from([...MAGIC5, m.mode, m.K, m.members.length, H])];
  for (let j = 0; j < m.members.length; j++) {
    const b = pack(m.members[j]);
    if (!b) return null;
    const hdr = new Uint8Array(5), rot = new Uint8Array(4 * H * H);
    hdr[0] = m.faces[j];
    new DataView(hdr.buffer).setUint32(1, b.length, true);
    const dv = new DataView(rot.buffer);
    for (let i = 0; i < H * H; i++) dv.setFloat32(4 * i, m.rots[j][i], true);
    parts.push(hdr, b, rot);
  }
  const hb = pack(m.head);
  if (!hb) return null;
  const len = new Uint8Array(4);
  new DataView(len.buffer).setUint32(0, hb.length, true);
  parts.push(len, hb);
  const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function unpackStitch(bytes) {
  const head = new Uint8Array(8); // a zero-padded copy: a short input reads as zeros and is refused below, it never throws
  head.set(bytes.subarray(0, 8));
  for (let i = 0; i < 4; i++) if (head[i] !== MAGIC5[i]) return null;
  const mode = head[4], K = head[5], M = head[6], H = head[7];
  let o = 8;
  const members = [], faces = [], rots = [];
  for (let j = 0; j < M; j++) {
    const hdr = new Uint8Array(5);
    hdr.set(bytes.subarray(o, o + 5));
    const len = new DataView(hdr.buffer).getUint32(1, true);
    o += 5;
    const x = unpack(bytes.subarray(o, o + len)); // a length that overshoots the file leaves o past the end, refused by the last test below
    if (!isHidden(x)) return null;
    o += len;
    const rb = new Uint8Array(4 * H * H); // a zero-padded copy, so a short file reads zeros here and is refused below instead of throwing
    rb.set(bytes.subarray(o, o + 4 * H * H));
    const dv = new DataView(rb.buffer);
    rots.push(Float32Array.from({ length: H * H }, (_, i) => dv.getFloat32(4 * i, true)));
    o += 4 * H * H;
    faces.push(hdr[0]);
    members.push(x);
  }
  const lh = new Uint8Array(4);
  lh.set(bytes.subarray(o, o + 4));
  const hlen = new DataView(lh.buffer).getUint32(0, true);
  o += 4;
  const hd = unpack(bytes.subarray(o, o + hlen));
  o += hlen;
  const m = { mode, K, D: members.length ? members[0].D : 0, H, faces, members, rots, head: hd };
  return o === bytes.length && stitchOk(m) ? m : null;
}

// the stitched answer: probabilities over the K labels, or null (a broken model, a member that cannot answer, a text that is not a string)
function stitchProbs(m, text) {
  if (!stitchOk(m) || typeof text !== 'string') return null;
  const M = m.members.length, H = m.H;
  if (m.mode === STITCH_VOTE) { // the control: average the members' own answers in the output lane
    const ps = m.members.map((x, j) => predict(x, viewFeatures(m.faces[j], text, x.D)));
    if (ps.some((p) => p === null)) return null;
    return Array.from({ length: m.K }, (_, k) => ps.reduce((a, p) => a + p.probs[k], 0) / M);
  }
  const as = m.members.map((x, j) => latentOf(x, viewFeatures(m.faces[j], text, m.D)));
  if (as.some((a) => a === null)) return null;
  const u = Array.from({ length: H }, (_, k) => as.reduce((s, a, j) => s + a.reduce((t, v, q) => t + m.rots[j][k * H + q] * v, 0), 0) / M); // the mean of the carried latents
  const h = u.map((v) => Math.max(0, v)), hd = m.head;
  const z = Array.from({ length: m.K }, (_, k) => {
    let s = hd.bias[k];
    for (let q = 0; q < H; q++) s += hd.w[k * H + q] * h[q];
    return s * hd.scale;
  });
  const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), tot = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / tot);
}

// ---------------- FMT6: a CUBE of members in a shared latent (round 8) ----------------
// Round 7 combined separately trained members that all read the same string, and the combine added nothing over a vote. Its named cause: the views were not independent.
// Round 8 changes the substrate. The members (nodes) of a cube read INDEPENDENT observations of one item (see featurize.mjs: the subject, the files touched, the shape of the
// change, the body, the author) and are TRAINED TOGETHER, JEPA-style, so their latents land in one space by construction (Balestriero & LeCun, "Proving and Improving the Platonic
// Representation Hypothesis with JEPAs", Brown / NYU / AMI Labs, 2026: separately trained models on good views converge up to a rotation, and combine in a shared latent, not in the output lane).
// A node's LATENT is its hidden pre-activation vector (H numbers). ONE shared head decodes any latent after a ReLU. Three ways to combine (mode):
//   0 MEAN  the mean of the (optionally rotated) latents, then the head: the flat combine.
//   1 GEP   the entropy-surface combine: each node's latent is decoded alone, the entropy of that answer is its place on the surface, and the gradient at a node is how far its entropy
//           sits from its neighbours' (the 3 cube neighbours when topo = 1 and there are 8 nodes: vertex v touches v^1, v^2, v^4; every other node when topo = 0). While the steepest gradient
//           stays under the coasting threshold the surface is flat and the centre COASTS: the plain mean, no intervention. When it steepens the centre intervenes: node weights
//           softmax(-beta * entropy - gamma * gradient), so an uncertain node, or one the surface disagrees about, counts for less. beta, gamma and coast are data in the file.
//           (The estate's reading of Gary W. Floyd's Guided Entropy Principle, Lumiea Systems Research Division — ThunderStruck Service, LLC: act on a steepening gradient, otherwise coast. Not an
//           implementation of his work. The cube — eight vertices, a coordinator at the centre, neighbours across edges — is Thomas Frumkin's Konomi topology.)
//   2 VOTE  the control: every node decodes through its OWN head and the answers are averaged in the output lane.
// Layout: "FMT6", mode u8, K u8, M u8, H u8, topo u8, beta u8 (x1/8), gamma u8 (x1/8), coast u8 (percent), rotated u8 (0/1), then M x [view u8, D u16 LE, s1 f32, b1 int8 x H, w1 int8 x D*H,
// then, in VOTE mode, own head: s2 f32, b2 int8 x K, w2 int8 x K*H; then, when rotated, H*H float32 (a map checked to be orthogonal, as in FMT5)], then (not VOTE) [len u32 LE, head bytes (FMT1, K labels over D = H)].
const MAGIC6 = Object.freeze([0x46, 0x4d, 0x54, 0x36]); // "FMT6"
const CUBE_MEAN = 0;
const CUBE_GEP = 1;
const CUBE_VOTE = 2;
const ownOk = (o, H, K) => !!o && finitePos(o.s2) && !!o.b2 && !!o.w2 && o.b2.length === K && o.w2.length === K * H;
const nodeOk = (n, H, K, vote) => !!n && Number.isInteger(n.view) && n.view >= 0 && n.view <= 8 && Number.isInteger(n.D) && n.D >= 1 && n.D <= 65535 && finitePos(n.s1) && !!n.b1 && !!n.w1 && n.b1.length === H && n.w1.length === n.D * H && (vote ? ownOk(n.own, H, K) : n.own === undefined);
const eighths = (x) => typeof x === 'number' && Number.isInteger(x * 8) && x >= 0 && x <= 255 / 8;

function cubeOk(m) {
  if (!m || (m.mode !== CUBE_MEAN && m.mode !== CUBE_GEP && m.mode !== CUBE_VOTE) || !shapeOk(m.K, 1) || !Number.isInteger(m.H) || m.H < 1 || m.H > 255) return false;
  if (!Array.isArray(m.nodes) || m.nodes.length < 1 || m.nodes.length > 255 || (m.topo !== 0 && m.topo !== 1) || (m.topo === 1 && m.nodes.length !== 8)) return false;
  const vote = m.mode === CUBE_VOTE;
  if (!m.nodes.every((n) => nodeOk(n, m.H, m.K, vote)) || !eighths(m.beta) || !eighths(m.gamma)) return false;
  if (!(typeof m.coast === 'number' && m.coast >= 0 && m.coast <= 1 && Math.round(m.coast * 100) / 100 === m.coast)) return false;
  if (vote) return m.rots === undefined && m.head === undefined;
  if (m.rots !== undefined && !(Array.isArray(m.rots) && m.rots.length === m.nodes.length && m.rots.every((R) => orthoOk(R, m.H)))) return false;
  const h = m.head;
  return isMember(h) && h.H === undefined && h.K === m.K && h.D === m.H && finitePos(h.scale) && !!h.bias && !!h.w && h.bias.length === h.K && h.w.length === h.K * h.D;
}

function packCube(m) {
  if (!cubeOk(m)) return null;
  const H = m.H, vote = m.mode === CUBE_VOTE, parts = [Uint8Array.from([...MAGIC6, m.mode, m.K, m.nodes.length, H, m.topo, m.beta * 8, m.gamma * 8, Math.round(m.coast * 100), m.rots === undefined ? 0 : 1])];
  const f32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setFloat32(0, v, true); return b; };
  const i8 = (a) => Uint8Array.from(a, (v) => v & 0xff);
  m.nodes.forEach((n, j) => {
    const hd = new Uint8Array(3); hd[0] = n.view; new DataView(hd.buffer).setUint16(1, n.D, true);
    parts.push(hd, f32(n.s1), i8(n.b1), i8(n.w1));
    if (vote) parts.push(f32(n.own.s2), i8(n.own.b2), i8(n.own.w2));
    if (m.rots !== undefined) for (const v of m.rots[j]) parts.push(f32(v));
  });
  if (!vote) {
    const hb = pack(m.head);
    if (!hb) return null;
    const len = new Uint8Array(4); new DataView(len.buffer).setUint32(0, hb.length, true);
    parts.push(len, hb);
  }
  const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function unpackCube(bytes) {
  const head = new Uint8Array(13); // a zero-padded copy: a short input reads as zeros and is refused below, it never throws
  head.set(bytes.subarray(0, 13));
  for (let i = 0; i < 4; i++) if (head[i] !== MAGIC6[i]) return null;
  const mode = head[4], K = head[5], M = head[6], H = head[7], vote = mode === CUBE_VOTE;
  let o = 13;
  const pad = (n) => { const a = new Uint8Array(n); a.set(bytes.subarray(o, o + n)); o += n; return a; }; // n bytes from here on, zero-padded when the file ends early
  const take = (n) => { const a = Int8Array.from(bytes.subarray(o, o + n)); o += n; return a; }; // a short array when the file ends early: refused by cubeOk
  const nodes = [], rots = [];
  for (let j = 0; j < M; j++) {
    const hd = pad(7), dv = new DataView(hd.buffer), D = dv.getUint16(1, true), n = { view: hd[0], D, s1: dv.getFloat32(3, true), b1: take(H), w1: take(D * H) };
    if (head[8] ? false : false) return null;
    if (vote) { const sb = pad(4); n.own = { s2: new DataView(sb.buffer).getFloat32(0, true), b2: take(K), w2: take(K * H) }; }
    nodes.push(n);
    if (head[12]) { const rb = pad(4 * H * H), rv = new DataView(rb.buffer); rots.push(Float32Array.from({ length: H * H }, (_, i) => rv.getFloat32(4 * i, true))); }
  }
  const m = { mode, K, H, topo: head[8], beta: head[9] / 8, gamma: head[10] / 8, coast: head[11] / 100, nodes };
  if (head[12]) m.rots = rots;
  if (!vote) {
    const hlen = new DataView(pad(4).buffer).getUint32(0, true), hb = bytes.subarray(o, o + hlen);
    o += hlen;
    m.head = unpack(hb);
  }
  return o === bytes.length && cubeOk(m) ? m : null;
}

// the cube's answer: probabilities over the K labels, or null (a broken model, a text that is not a string)
function cubeProbs(m, text) {
  if (!cubeOk(m) || typeof text !== 'string') return null;
  const H = m.H, M = m.nodes.length, soft = (z) => { const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
  const relu = (a) => a.map((v) => Math.max(0, v));
  const lat = m.nodes.map((n) => { const idx = viewFeatures(n.view, text, n.D); return Array.from(n.b1, (b, j) => idx.reduce((s, i) => s + n.w1[i * H + j], b) * n.s1); });
  if (m.mode === CUBE_VOTE) {
    const ps = m.nodes.map((n, j) => { const h = relu(lat[j]); return soft(Array.from({ length: m.K }, (_, k) => h.reduce((s, v, q) => s + n.own.w2[k * H + q] * v, n.own.b2[k]) * n.own.s2)); });
    return Array.from({ length: m.K }, (_, k) => ps.reduce((a, p) => a + p[k], 0) / M);
  }
  const hd = m.head, car = m.rots === undefined ? lat : lat.map((a, j) => Array.from({ length: H }, (_, k) => a.reduce((s, v, q) => s + m.rots[j][k * H + q] * v, 0)));
  const decode = (h) => soft(Array.from({ length: m.K }, (_, k) => h.reduce((s, v, q) => s + hd.w[k * H + q] * v, hd.bias[k]) * hd.scale));
  let w = new Array(M).fill(1 / M);
  if (m.mode === CUBE_GEP) {
    const E = car.map((a) => entropyOf(decode(relu(a))));
    const g = E.map((e, j) => { const nb = m.topo === 1 ? [j ^ 1, j ^ 2, j ^ 4] : E.map((_, n) => n).filter((n) => n !== j); return nb.length ? nb.reduce((s, n) => s + Math.abs(e - E[n]), 0) / nb.length : 0; });
    if (Math.max(...g) >= m.coast) w = soft(E.map((e, j) => -m.beta * e - m.gamma * g[j])); // the surface is steep: the centre intervenes; flat: it coasts on the plain mean
  }
  return decode(relu(Array.from({ length: H }, (_, k) => car.reduce((s, a, j) => s + w[j] * a[k], 0))));
}

// ---------------- FMT7: the OPEN cube — a vertex may itself be a cube (round 9) ----------------
// Round 8's cube had eight vertices that were each one node. Thomas Frumkin's Konomi design folds further: every vertex is itself a cube. FMT7 is an FMT6-style cube (one shared head,
// MEAN or GEP combine, cube or all-pairs topology) whose vertices are either a LEAF (a node reading one view, as in FMT6) or a SUB-CUBE of leaves. A sub-cube's latent is the combine of
// its leaves' latents by the same rule as the top (its own entropy surface; the cube topology when it has 8 leaves and topo = 1), and the top combines the vertices' latents. One level of
// the fold: a sub-cube's nodes are leaves. (The estate's reading of Gary W. Floyd's Guided Entropy Principle for the combine, as in FMT6; not an implementation of his work.)
// The cube is OPEN because the model does not have to answer everything: src/coordinator.mjs reads the entropy of its answer and hands a decision across the face to vertex 7 when it is high.
// Layout: "FMT7", mode u8 (0 MEAN, 1 GEP), K u8, H u8, topo u8, beta u8 (x1/8), gamma u8 (x1/8), coast u8 (percent), M u8, then M vertices, each: S u8 (0 = one leaf follows; S > 0 = a
// sub-cube of S leaves follows); a leaf = view u8, D u16 LE, s1 f32, b1 int8 x H, w1 int8 x D*H; then len u32 LE and the head (FMT1, K labels over D = H).
const MAGIC7 = Object.freeze([0x46, 0x4d, 0x54, 0x37]); // "FMT7"
const leaf7Ok = (n, H) => !!n && n.nodes === undefined && Number.isInteger(n.view) && n.view >= 0 && n.view < N_VIEWS && Number.isInteger(n.D) && n.D >= 1 && n.D <= 65535 && finitePos(n.s1) && !!n.b1 && !!n.w1 && n.b1.length === H && n.w1.length === n.D * H;
const vert7Ok = (v, H) => leaf7Ok(v, H) || (!!v && Array.isArray(v.nodes) && v.nodes.length >= 1 && v.nodes.length <= 255 && v.nodes.every((n) => leaf7Ok(n, H)));
function openOk(m) {
  // K and H are pinned by the head (an FMT1 head over K labels and D = H units, with K >= 2 and D >= 1) and by every leaf (H biases); only the header's one byte needs H <= 255 here
  if (m.open !== 1 || (m.mode !== CUBE_MEAN && m.mode !== CUBE_GEP) || m.H > 255 || (m.topo !== 0 && m.topo !== 1)) return false;
  if (!eighths(m.beta) || !eighths(m.gamma) || !(typeof m.coast === 'number' && m.coast >= 0 && m.coast <= 1 && Math.round(m.coast * 100) / 100 === m.coast)) return false;
  if (!Array.isArray(m.nodes) || m.nodes.length < 1 || m.nodes.length > 255 || !m.nodes.every((v) => vert7Ok(v, m.H))) return false;
  const h = m.head;
  return isMember(h) && h.H === undefined && h.K === m.K && h.D === m.H && finitePos(h.scale) && !!h.bias && !!h.w && h.bias.length === h.K && h.w.length === h.K * h.D;
}

function packOpen(m) {
  if (!openOk(m)) return null;
  const parts = [Uint8Array.from([...MAGIC7, m.mode, m.K, m.H, m.topo, m.beta * 8, m.gamma * 8, Math.round(m.coast * 100), m.nodes.length])];
  const leaf = (n) => { const hd = new Uint8Array(7), dv = new DataView(hd.buffer); hd[0] = n.view; dv.setUint16(1, n.D, true); dv.setFloat32(3, n.s1, true); parts.push(hd, Uint8Array.from(n.b1, (v) => v & 0xff), Uint8Array.from(n.w1, (v) => v & 0xff)); };
  for (const v of m.nodes) {
    if (v.nodes === undefined) { parts.push(Uint8Array.of(0)); leaf(v); } else { parts.push(Uint8Array.of(v.nodes.length)); v.nodes.forEach(leaf); }
  }
  const hb = pack(m.head), len = new Uint8Array(4); // openOk has checked the head: it packs
  new DataView(len.buffer).setUint32(0, hb.length, true);
  parts.push(len, hb);
  const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function unpackOpen(bytes) {
  const hd = new Uint8Array(12); // a zero-padded copy: a short input reads as zeros and is refused below, it never throws
  hd.set(bytes.subarray(0, 12));
  for (let i = 0; i < 4; i++) if (hd[i] !== MAGIC7[i]) return null;
  const H = hd[6];
  let o = 12;
  const pad = (n) => { const a = new Uint8Array(n); a.set(bytes.subarray(o, o + n)); o += n; return a; }; // n bytes from here on, zero-padded when the file ends early
  const take = (n) => { const a = Int8Array.from(bytes.subarray(o, o + n)); o += n; return a; }; // a short array when the file ends early: refused by openOk
  const leaf = () => { const h = pad(7), dv = new DataView(h.buffer), D = dv.getUint16(1, true); return { view: h[0], D, s1: dv.getFloat32(3, true), b1: take(H), w1: take(D * H) }; };
  const nodes = Array.from({ length: hd[11] }, () => { const S = pad(1)[0]; return S === 0 ? leaf() : { nodes: Array.from({ length: S }, leaf) }; });
  const hlen = new DataView(pad(4).buffer).getUint32(0, true), head = unpack(bytes.subarray(o, o + hlen));
  o += hlen;
  const m = { open: 1, mode: hd[4], K: hd[5], H, topo: hd[7], beta: hd[8] / 8, gamma: hd[9] / 8, coast: hd[10] / 100, nodes, head };
  return o === bytes.length && openOk(m) ? m : null;
}

// the open cube's answer: probabilities over the K labels, or null (a broken model, a text that is not a string)
function openProbs(m, text) {
  if (!openOk(m) || typeof text !== 'string') return null;
  const H = m.H, K = m.K, hd = m.head, soft = (z) => { const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
  const relu = (a) => a.map((v) => Math.max(0, v));
  const decode = (h) => soft(Array.from({ length: K }, (_, k) => h.reduce((s, v, q) => s + hd.w[k * H + q] * v, hd.bias[k]) * hd.scale));
  const lat = (n) => { const idx = viewFeatures(n.view, text, n.D); return Array.from(n.b1, (b, j) => idx.reduce((s, i) => s + n.w1[i * H + j], b) * n.s1); };
  const combine = (ls) => { // the centre of a (sub-)cube: the plain mean while the entropy surface is flat, the GEP weights when it steepens
    let w = ls.map(() => 1 / ls.length);
    if (m.mode === CUBE_GEP) {
      const E = ls.map((a) => entropyOf(decode(relu(a))));
      const g = E.map((e, j) => { const nb = m.topo === 1 && ls.length === 8 ? [j ^ 1, j ^ 2, j ^ 4] : E.map((_, n) => n).filter((n) => n !== j); return nb.reduce((s, n) => s + Math.abs(e - E[n]), 0) / nb.length; }); // one node alone: 0/0, and a NaN gradient never steepens, so it coasts
      if (Math.max(...g) >= m.coast) w = soft(E.map((e, j) => -m.beta * e - m.gamma * g[j]));
    }
    return Array.from({ length: H }, (_, k) => ls.reduce((s, a, j) => s + w[j] * a[k], 0));
  };
  return decode(relu(combine(m.nodes.map((v) => (v.nodes === undefined ? lat(v) : combine(v.nodes.map(lat)))))));
}
return { MAGIC, HEADER, quantize, pack, unpack, predict, MAGIC2, HEADER2, quantizeHidden, MAGIC3, FOLD_PRODUCT, FOLD_VOTE, MAGIC4, MAGIC5, STITCH_ROTATE, STITCH_VOTE, ORTHO_TOL, MAGIC6, CUBE_MEAN, CUBE_GEP, CUBE_VOTE, MAGIC7 };
})();

// vendor/organs/femto-cube/coordinator.mjs, inlined byte for byte (imports read the scopes above; export removed)
const FC_COORD = (() => {
// coordinator.mjs — ROUND 9. The CENTRAL COORDINATOR of the open cube: it decides, decision by decision, whether the femtos settle it or whether it is handed across the
// face to VERTEX 7 (a bigger sovereign model on the user's own machine). Thomas Frumkin's Konomi design: eight vertices and one central coordinator; cubes interlock across a FACE.
// The rule is the estate's reading of Gary W. Floyd's Guided Entropy Principle (entropy is the measurement AND the control signal; regulate, do not hardcode) and of his BES layer
// (an online rolling-entropy baseline, no training) — Lumiea Systems Research Division, ThunderStruck Service LLC. Not an implementation of his work.
//   the measurement   the normalised entropy of the femto's answer (0 = certain, 1 = no idea);
//   the baseline      per incoming stream (one repository's records, in time order; one user's own records) a running mean and spread of that entropy over the stream's own
//                     UNLABELED records — the last W of them, forgetting older ones — started from a prior that is only a starting point;
//   the hand-off      a record goes across the face when its entropy sits above its own stream's baseline + k * spread, read BEFORE the record is folded in.
// No label is ever read here. k, W and the prior are data (out/coordinator.json), fixed before the seal. Pure and total: never throws.
const { predict } = FC_FEMTO;
const { textFeatures } = FC_FEAT;

/** entropy(p) → the normalised Shannon entropy of a distribution in [0, 1]; NaN when p is not a distribution over at least two labels */
function entropy(p) {
  if (!Array.isArray(p) || p.length < 2 || !p.every((x) => typeof x === 'number' && x >= 0 && x <= 1)) return NaN;
  return -p.reduce((a, x) => a + (x > 0 ? x * Math.log(x) : 0), 0) / Math.log(p.length);
}

/** surprise(model, text) → the normalised entropy of a femto's answer to text; NaN when it cannot answer */
function surprise(model, text) {
  const r = predict(model, textFeatures(String(text), model && model.D), String(text));
  return r ? entropy(r.probs) : NaN;
}

/** baseline(prior) → the starting state { n, mean, v } from a prior { mean, sd, n } (n = how many observations the prior counts as); a bad prior starts empty */
function baseline(prior) {
  const p = prior && typeof prior === 'object' ? prior : {};
  const ok = [p.mean, p.sd, p.n].every((x) => typeof x === 'number' && Number.isFinite(x) && x >= 0);
  return ok ? { n: p.n, mean: p.mean, v: p.sd * p.sd } : { n: 0, mean: 0, v: 0 };
}

/** observe(state, h, W) → the state after one more entropy h: running mean and variance over about the last W observations (exponential forgetting once n reaches W); a NaN h is ignored */
function observe(s, h, W) {
  if (!Number.isFinite(h)) return s;
  const n = Math.min(s.n + 1, W), d = h - s.mean, mean = s.mean + d / n;
  return { n, mean, v: s.v + (d * (h - mean) - s.v) / n };
}

/** threshold(state, k) → baseline + k * spread */
const threshold = (s, k) => s.mean + k * Math.sqrt(Math.max(s.v, 0));

/** stream(hs, cfg) → one entry per entropy of a stream in time order: { h, thr, route }. cfg = { prior, k, W }. route: h is above the threshold of the baseline of the records
 *  BEFORE it (a NaN h — a femto that could not answer — always routes). The baseline then folds h in. Labeled or not, every record of the stream feeds the baseline; no label is read. */
function stream(hs, cfg) {
  const c = cfg && typeof cfg === 'object' ? cfg : {};
  let s = baseline(c.prior);
  const out = [];
  for (const h of Array.isArray(hs) ? hs : []) {
    const thr = threshold(s, c.k);
    out.push({ h, thr, route: !(h <= thr) });
    s = observe(s, h, c.W);
  }
  return out;
}

/** fixed(hs, tau) → the same shape as stream, with one constant threshold (the hardcoded rule the regulated one is measured against) */
const fixed = (hs, tau) => (Array.isArray(hs) ? hs : []).map((h) => ({ h, thr: tau, route: !(h <= tau) }));

/** settle(accepted, route) → who settles a decision: the femtos only when the centre gate accepted their answer AND the coordinator did not hand it across; otherwise vertex 7 */
const settle = (accepted, route) => (accepted === true && route === false ? 'femto' : 'vertex7');
return { entropy, surprise, baseline, observe, threshold, stream, fixed, settle };
})();

// vendor/organs/world-engine/kernel.mjs, inlined byte for byte (imports read the scopes above; export removed)
const WE_KERNEL = (() => {
// platonic-stitch kernel — the pure math of the rotation-stitch. No DOM, no network, no model: arrays in, numbers out.
// The live page inlines THIS file byte-for-byte (scripts/build.mjs + test/page.test.mjs prove it), so the code the
// mutation gate attacks is the code that runs in your browser. Never throws on garbage input: bad input → safe value.
//
// Idea (Balestriero & LeCun, 2026): two encoders trained separately on genuine "good views" of the same scenes agree
// up to ONE rotation. So: centre + PCA each encoder's space on its own unlabeled texts, then learn ONE orthogonal map
// from a handful of anchor pairs (orthogonal Procrustes) and use it to carry encoder B's vectors into encoder A's space.

// A power of two on purpose: exact in floating point, so a vector of norm exactly EPS can be built (and tested) exactly.
const EPS = 2 ** -40;
const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
const vecOk = (v) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length > 0 && Array.prototype.every.call(v, isNum);
const matOk = (M) => Array.isArray(M) && M.length > 0 && M.every(vecOk) && M.every((r) => r.length === M[0].length);
const sameShape = (A, B) => matOk(A) && matOk(B) && A.length === B.length && A[0].length === B[0].length;

function dot(a, b) {
  if (!vecOk(a) || !vecOk(b) || a.length !== b.length) return 0;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
function norm(a) { return Math.sqrt(dot(a, a)); }
function normalize(a) {
  if (!vecOk(a)) return [];
  const n = norm(a);
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = n < EPS ? 0 : a[i] / n;
  return out;
}
function cosine(a, b) {
  const na = norm(a), nb = norm(b);
  if (na < EPS || nb < EPS) return 0;
  return dot(a, b) / (na * nb);
}

function transpose(M) {
  if (!matOk(M)) return [];
  const r = M.length, c = M[0].length, T = [];
  for (let j = 0; j < c; j++) { const row = new Array(r); for (let i = 0; i < r; i++) row[i] = M[i][j]; T.push(row); }
  return T;
}
function matmul(A, B) {
  if (!matOk(A) || !matOk(B) || A[0].length !== B.length) return [];
  const n = A.length, m = B[0].length, p = B.length, C = [];
  for (let i = 0; i < n; i++) {
    const row = new Array(m).fill(0);
    for (let k = 0; k < p; k++) { const a = A[i][k]; if (a === 0) continue; const Bk = B[k]; for (let j = 0; j < m; j++) row[j] += a * Bk[j]; }
    C.push(row);
  }
  return C;
}
function identity(k) {
  const n = Number.isInteger(k) && k >= 1 && k <= 512 ? k : 0;
  const I = [];
  for (let i = 0; i < n; i++) { const r = new Array(n).fill(0); r[i] = 1; I.push(r); }
  return I;
}
function colMean(X) {
  if (!matOk(X)) return [];
  const d = X[0].length, mu = new Array(d).fill(0);
  for (const r of X) for (let j = 0; j < d; j++) mu[j] += r[j];
  for (let j = 0; j < d; j++) mu[j] /= X.length;
  return mu;
}
function subRow(X, mu) {
  if (!matOk(X) || !vecOk(mu) || mu.length !== X[0].length) return [];
  return X.map((r) => r.map((v, j) => v - mu[j]));
}

// Symmetric eigendecomposition by cyclic Jacobi. S: n×n symmetric. Returns eigenvalues descending + eigenvectors as ROWS.
function symEig(S, maxSweeps = 60) {
  if (!matOk(S) || S.length !== S[0].length || S.length > 512) return { values: [], vectors: [], sweeps: 0 };
  const n = S.length;
  const A = S.map((r) => Array.from(r));
  const V = identity(n);
  let sweeps = 0;
  for (; sweeps < maxSweeps; sweeps++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j][j] - A[i][i]);
  return { values: order.map((i) => A[i][i]), vectors: order.map((i) => V.map((row) => row[i])), sweeps };
}

// PCA fitted on UNLABELED rows (no pairing used). Gram trick: eigen of the n×n Gram matrix, so d=384 costs nothing.
// Returns { mean, components (k×d, orthonormal rows), variance }.
function pcaFit(X, k) {
  if (!matOk(X) || !Number.isInteger(k) || k < 1) return { mean: [], components: [], variance: [] };
  const n = X.length, d = X[0].length;
  const mean = colMean(X), Xc = subRow(X, mean);
  const kk = Math.min(k, n - 1, d);
  if (kk < 1) return { mean, components: [], variance: [] };
  const G = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (j < i ? 0 : dot(Xc[i], Xc[j]))));
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) G[i][j] = G[j][i];
  const { values, vectors } = symEig(G);
  const components = [], variance = [];
  for (let r = 0; r < kk; r++) {
    if (!(values[r] > EPS)) break;
    const comp = new Array(d).fill(0);
    for (let i = 0; i < n; i++) { const w = vectors[r][i]; for (let j = 0; j < d; j++) comp[j] += w * Xc[i][j]; }
    components.push(normalize(comp));
    variance.push(values[r] / n);
  }
  return { mean, components, variance };
}
function pcaProject(p, X) {
  if (!p || !matOk(X) || !matOk(p.components) || !vecOk(p.mean) || p.mean.length !== X[0].length || p.components[0].length !== X[0].length) return [];
  return X.map((r) => p.components.map((c) => { let s = 0; for (let j = 0; j < c.length; j++) s += c[j] * (r[j] - p.mean[j]); return s; }));
}

// Orthogonal Procrustes. X (n×k, source = encoder B), Y (n×k, target = encoder A). Finds the orthogonal Q minimising
// ||X Q − Y||_F: SVD of M = XᵀY = U Σ Vᵀ, Q = U Vᵀ. With fewer anchors than dimensions M is rank-deficient; we then
// return the partial isometry Σ uᵢvᵢᵀ over the directions the anchors actually reveal (rank r ≤ n) — Q is exactly
// orthogonal on that span and zero elsewhere. We never invent directions we have no evidence for.
function procrustes(X, Y, rankTol = 1e-6) {
  if (!sameShape(X, Y)) return { Q: [], rank: 0 };
  const k = X[0].length;
  const M = matmul(transpose(X), Y);
  const MtM = matmul(transpose(M), M);
  const { values, vectors } = symEig(MtM);
  const smax = Math.sqrt(Math.max(values[0] || 0, 0));
  const Q = Array.from({ length: k }, () => new Array(k).fill(0));
  let rank = 0;
  for (let r = 0; r < k; r++) {
    const s = Math.sqrt(Math.max(values[r] || 0, 0));
    if (!(s > rankTol * Math.max(smax, 1e-300)) || s < 1e-12) break;
    const v = vectors[r];
    const u = new Array(k).fill(0);
    for (let i = 0; i < k; i++) { let a = 0; for (let j = 0; j < k; j++) a += M[i][j] * v[j]; u[i] = a / s; }
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) Q[i][j] += u[i] * v[j];
    rank++;
  }
  return { Q, rank };
}
function applyRotation(X, Q) { return matmul(X, Q); }

// Rotation-invariant structural similarity of two point clouds (same n rows, paired). Linear CKA ∈ [0,1].
function linearCKA(X, Y) {
  // no guard: subRow/matmul return [] on bad or mismatched input, so num = 0 or den = 0 and the answer is 0
  const Xc = subRow(X, colMean(X)), Yc = subRow(Y, colMean(Y));
  const fro2 = (M) => { let s = 0; for (const r of M) for (const v of r) s += v * v; return s; };
  const num = fro2(matmul(transpose(Yc), Xc));
  const den = Math.sqrt(fro2(matmul(transpose(Xc), Xc)) * fro2(matmul(transpose(Yc), Yc)));
  return den < EPS ? 0 : num / den;
}

// Retrieval score of Q-vectors (queries, n×k) against T-vectors (targets, n×k): query i's true target is row i.
function retrievalScore(Qv, T) {
  const z = { top1: 0, top5: 0, mrr: 0, matchCos: 0, randCos: 0, margin: 0, n: 0 };
  if (!sameShape(Qv, T)) return z;
  const n = Qv.length, Qn = Qv.map(normalize), Tn = T.map(normalize);
  let t1 = 0, t5 = 0, rr = 0, mc = 0, rc = 0, rcN = 0;
  for (let i = 0; i < n; i++) {
    const sims = Tn.map((t) => dot(Qn[i], t));
    const own = sims[i];
    let rank = 1;
    for (let j = 0; j < n; j++) if (j !== i && sims[j] > own) rank++;
    if (rank === 1) t1++;
    if (rank <= 5) t5++;
    rr += 1 / rank;
    mc += own;
    for (let j = 0; j < n; j++) if (j !== i) { rc += sims[j]; rcN++; }
  }
  const matchCos = mc / n, randCos = rcN ? rc / rcN : 0;
  return { top1: t1 / n, top5: t5 / n, mrr: rr / n, matchCos, randCos, margin: matchCos - randCos, n };
}

function nearest(query, targets, topK = 5) {
  if (!vecOk(query) || !matOk(targets) || targets[0].length !== query.length || !Number.isInteger(topK) || topK < 1) return [];
  const q = normalize(query);
  return targets.map((t, i) => ({ i, score: dot(q, normalize(t)) })).sort((a, b) => b.score - a.score || a.i - b.i).slice(0, topK);
}

// ---- the stitch: PCA each space on its own unlabeled rows, then ONE rotation from anchor pairs --------------------
// makeSpace: the part that needs NO pairs at all — each encoder's own centre + principal axes from its own unlabeled rows.
function makeSpace(o) {
  const { poolA, poolB, k } = o && typeof o === 'object' ? o : {};
  const bad = { ok: false, k: 0, pcaA: null, pcaB: null };
  const pcaA = pcaFit(poolA, k), pcaB = pcaFit(poolB, k);
  const kk = Math.min(pcaA.components.length, pcaB.components.length);
  if (kk < 1) return bad;
  const cut = (P) => ({ mean: P.mean, components: P.components.slice(0, kk), variance: P.variance.slice(0, kk) });
  return { ok: true, k: kk, pcaA: cut(pcaA), pcaB: cut(pcaB) };
}
// fitRotation: the part that needs the pairs — ONE orthogonal Q from anchor pairs (rows of A and B raw embeddings).
function fitRotation(space, anchorsA, anchorsB) {
  const bad = { ok: false, k: 0, rank: 0, Q: [], pcaA: null, pcaB: null };
  if (!space || !space.ok) return bad;
  const { Q, rank } = procrustes(pcaProject(space.pcaB, anchorsB), pcaProject(space.pcaA, anchorsA));   // bad/mismatched anchors → Q = []
  if (!Q.length) return bad;
  return { ok: true, k: space.k, rank, Q, pcaA: space.pcaA, pcaB: space.pcaB };
}
function fitStitch(o) { const { poolA, poolB, anchorsA, anchorsB, k } = o && typeof o === 'object' ? o : {}; return fitRotation(makeSpace({ poolA, poolB, k }), anchorsA, anchorsB); }
const toA = (m, rowsA) => (m && m.ok ? pcaProject(m.pcaA, rowsA) : []);
const toBrotated = (m, rowsB) => (m && m.ok ? applyRotation(pcaProject(m.pcaB, rowsB), m.Q) : []);
const toBunrotated = (m, rowsB) => (m && m.ok ? pcaProject(m.pcaB, rowsB) : []);

// alignment before/after on held-out paired rows (testA[i] and testB[i] are two views of scene i).
function alignReport(m, testA, testB) {
  const z = { before: retrievalScore([], []), after: retrievalScore([], []), cka: 0 };
  if (!m || !m.ok) return z;
  const tA = toA(m, testA), bU = toBunrotated(m, testB), bR = toBrotated(m, testB);
  return { before: retrievalScore(bU, tA), after: retrievalScore(bR, tA), cka: linearCKA(bU, tA) };
}

// ---- views -------------------------------------------------------------------------------------------------
function mulberry32(seed) {
  let a = (Number.isFinite(seed) ? seed : 1) >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function sampleIdx(n, m, rng) {
  if (!Number.isInteger(n) || n > 1e6 || !Number.isInteger(m) || m < 0 || typeof rng !== 'function') return [];
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  return idx.slice(0, Math.min(m, n));
}
// BAD view #1 — prefix → continuation of ONE text (what next-token prediction does: parts of a single document).
function splitView(text) {
  const w = typeof text === 'string' ? text.trim().split(/\s+/).filter(Boolean) : [];
  if (w.length < 2) return [w.join(' '), w.join(' ')];
  const h = Math.ceil(w.length / 2);
  return [w.slice(0, h).join(' '), w.slice(h).join(' ')];
}
// BAD view #2 — a corruption of the SAME single observation (word dropout + local shuffle): not a second observation.
function corruptView(text, rng) {
  const w = typeof text === 'string' ? text.trim().split(/\s+/).filter(Boolean) : [];
  if (w.length < 2 || typeof rng !== 'function') return w.join(' ');
  const keep = w.filter(() => rng() > 0.4);
  const out = keep.length >= 2 ? keep : w.slice(0, 2);
  for (let i = out.length - 1; i > 0; i--) { const j = Math.max(0, i - 1 - Math.floor(rng() * 2)); [out[i], out[j]] = [out[j], out[i]]; }
  return out.join(' ');
}

// The curve: for each anchor count n, average over `reps` random draws of n scenes from the pool.
// data = { poolA, poolB, testA, testB, anchorsByMode: { good:{A,B}, split:{A,B}, corrupt:{A,B} } }  (rows indexed by pool scene)
function curve(data, counts, opts) {
  const o = opts && typeof opts === 'object' ? opts : {};
  const k = o.k === undefined ? 24 : o.k, reps = o.reps === undefined ? 8 : o.reps, seed = o.seed === undefined ? 7 : o.seed;
  const modes = Array.isArray(o.modes) ? o.modes : ['good', 'split', 'corrupt'];
  const out = {};
  if (!data || !Array.isArray(counts)) return out;
  const space = makeSpace({ poolA: data.poolA, poolB: data.poolB, k });
  const tA = toA(space, data.testA), tB = pcaProject(space.pcaB, data.testB);
  if (!space.ok || !tA.length || !tB.length) return out;
  for (const mode of modes) {
    const a = data.anchorsByMode && data.anchorsByMode[mode];
    const pa = a ? pcaProject(space.pcaA, a.A) : [], pb = a ? pcaProject(space.pcaB, a.B) : [];
    if (!pa.length || pa.length !== pb.length) continue;
    out[mode] = counts.map((n) => {
      const vals = [];
      for (let r = 0; r < Math.max(1, reps); r++) {
        const rng = mulberry32(seed * 1000 + r * 31 + n);
        const idx = sampleIdx(pa.length, n, rng);
        if (!idx.length) continue;
        const { Q } = procrustes(idx.map((i) => pb[i]), idx.map((i) => pa[i]));
        vals.push(retrievalScore(applyRotation(tB, Q), tA));
      }
      const mean = (f) => vals.length ? vals.reduce((s, v) => s + f(v), 0) / vals.length : 0;
      const sd = (f) => { if (vals.length < 2) return 0; const mu = mean(f); return Math.sqrt(vals.reduce((s, v) => s + (f(v) - mu) ** 2, 0) / (vals.length - 1)); };
      return { n, top1: mean((v) => v.top1), top1sd: sd((v) => v.top1), mrr: mean((v) => v.mrr), margin: mean((v) => v.margin), reps: vals.length };
    });
  }
  return out;
}
// Smallest anchor count whose mean top-1 reaches `level` (null if the curve never gets there).
function anchorsToReach(points, level) {
  if (!Array.isArray(points) || !isNum(level)) return null;
  const hit = points.filter((p) => p && isNum(p.n) && isNum(p.top1) && p.top1 >= level).sort((a, b) => a.n - b.n)[0];
  return hit ? hit.n : null;
}
return { dot, norm, normalize, cosine, transpose, matmul, identity, colMean, subRow, symEig, pcaFit, pcaProject, procrustes, applyRotation, linearCKA, retrievalScore, nearest, makeSpace, fitRotation, fitStitch, toA, toBrotated, toBunrotated, alignReport, mulberry32, sampleIdx, splitView, corruptView, curve, anchorsToReach };
})();

// vendor/organs/world-engine/nn.mjs, inlined byte for byte (imports read the scopes above; export removed)
const WE_NN = (() => {
// nn.mjs — a small neural-network engine with HAND-WRITTEN backprop, so the exact same training code runs in Node (CPU) and in the
// browser (CPU worker, or WebGPU for the matrix multiplies). Everything heavy goes through ONE primitive, gemm(); a backend supplies
// it: cpuBackend below, or a WebGPU backend in the page. Float32 throughout. Pure: no DOM, no I/O.
const { mulberry32 } = WE_KERNEL;

// C (M×N) = op(A) (M×K) · op(B) (K×N); with tA, A is stored K×M; with tB, B is stored N×K. Row-major Float32Arrays.
function gemmCPU(A, B, M, K, N, tA = false, tB = false) {
  const C = new Float32Array(M * N);
  if (!tA && !tB) {
    for (let i = 0; i < M; i++) { const ci = i * N; for (let k = 0; k < K; k++) { const a = A[i * K + k]; if (a === 0) continue; const bk = k * N; for (let j = 0; j < N; j++) C[ci + j] += a * B[bk + j]; } }
  } else if (tA && !tB) {
    for (let k = 0; k < K; k++) { const bk = k * N, ak = k * M; for (let i = 0; i < M; i++) { const a = A[ak + i]; if (a === 0) continue; const ci = i * N; for (let j = 0; j < N; j++) C[ci + j] += a * B[bk + j]; } }
  } else if (!tA && tB) {
    for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) { let s = 0; const ai = i * K, bj = j * K; for (let k = 0; k < K; k++) s += A[ai + k] * B[bj + k]; C[i * N + j] = s; }
  } else {
    for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) { let s = 0; const bj = j * K; for (let k = 0; k < K; k++) s += A[k * M + i] * B[bj + k]; C[i * N + j] = s; }
  }
  return C;
}
const cpuBackend = { name: 'cpu', async gemm(A, B, M, K, N, tA, tB) { return gemmCPU(A, B, M, K, N, tA, tB); } };

function randn(rng) { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }
function initLinear(rng, nIn, nOut) {
  const W = new Float32Array(nIn * nOut), s = Math.sqrt(2 / nIn);
  for (let i = 0; i < W.length; i++) W[i] = randn(rng) * s;
  return { nIn, nOut, W, b: new Float32Array(nOut), gW: new Float32Array(nIn * nOut), gb: new Float32Array(nOut) };
}
async function linearForward(be, L, x, B) {
  const y = await be.gemm(x, L.W, B, L.nIn, L.nOut, false, false);
  for (let i = 0; i < B; i++) for (let j = 0; j < L.nOut; j++) y[i * L.nOut + j] += L.b[j];
  return y;
}
// accumulates into L.gW / L.gb; returns dX when wanted
async function linearBackward(be, L, x, dy, B, wantDx = true) {
  const gW = await be.gemm(x, dy, L.nIn, B, L.nOut, true, false);
  for (let i = 0; i < gW.length; i++) L.gW[i] += gW[i];
  for (let i = 0; i < B; i++) for (let j = 0; j < L.nOut; j++) L.gb[j] += dy[i * L.nOut + j];
  return wantDx ? be.gemm(dy, L.W, B, L.nOut, L.nIn, false, true) : null;
}
function relu(x) { const y = new Float32Array(x.length); for (let i = 0; i < x.length; i++) y[i] = x[i] > 0 ? x[i] : 0; return y; }
function reluBackward(dy, pre) { const dx = new Float32Array(dy.length); for (let i = 0; i < dy.length; i++) dx[i] = pre[i] > 0 ? dy[i] : 0; return dx; }

// MLP = list of Linear layers with ReLU after every layer except (optionally) the last.
function makeMLP(rng, dims, lastRelu) { return { layers: dims.slice(1).map((d, i) => initLinear(rng, dims[i], d)), lastRelu: !!lastRelu }; }
async function mlpForward(be, mlp, x, B) {
  const ins = [], pres = []; let cur = x;
  for (let i = 0; i < mlp.layers.length; i++) {
    ins.push(cur); const pre = await linearForward(be, mlp.layers[i], cur, B); pres.push(pre);
    cur = i < mlp.layers.length - 1 || mlp.lastRelu ? relu(pre) : pre;
  }
  return { out: cur, ins, pres };
}
async function mlpBackward(be, mlp, cache, dOut, B, wantDx = true) {
  let d = dOut;
  for (let i = mlp.layers.length - 1; i >= 0; i--) {
    if (i < mlp.layers.length - 1 || mlp.lastRelu) d = reluBackward(d, cache.pres[i]);
    d = await linearBackward(be, mlp.layers[i], cache.ins[i], d, B, i > 0 || wantDx);
  }
  return d;
}

// Token embedding table (V × d): ids (B × L, Int32Array) → B × (L·d)
function makeEmbedding(rng, V, d) { const E = new Float32Array(V * d); for (let i = 0; i < E.length; i++) E[i] = randn(rng) * 0.3; return { V, d, E, gE: new Float32Array(V * d) }; }
function embedLookup(emb, ids, B, L) {
  const X = new Float32Array(B * L * emb.d);
  for (let i = 0; i < B * L; i++) { const t = ids[i], o = i * emb.d, s = t * emb.d; for (let j = 0; j < emb.d; j++) X[o + j] = emb.E[s + j]; }
  return X;
}
function embedBackward(emb, ids, dX, B, L) {
  for (let i = 0; i < B * L; i++) { const t = ids[i], o = i * emb.d, s = t * emb.d; for (let j = 0; j < emb.d; j++) emb.gE[s + j] += dX[o + j]; }
}

// An encoder = [embedding] + backbone MLP (→ feature h) + projector MLP (→ embedding z of dimension k).
// kind 'image': input is a Float32Array (B × inDim). kind 'text': input is ids (B × seqLen).
function makeEncoder(spec, seed) {
  const rng = mulberry32(seed), s = { feat: 64, hidden: 128, projHidden: 64, k: 32, embDim: 12, ...spec };
  const enc = { spec: s };
  if (s.kind === 'text') { enc.emb = makeEmbedding(rng, s.vocab, s.embDim); enc.inDim = s.seqLen * s.embDim; } else enc.inDim = s.inDim;
  enc.backbone = makeMLP(rng, [enc.inDim, s.hidden, s.feat], true);
  enc.proj = makeMLP(rng, [s.feat, s.projHidden, s.k], false);
  return enc;
}
function encoderInput(enc, x, B) { return enc.spec.kind === 'text' ? embedLookup(enc.emb, x, B, enc.spec.seqLen) : x; }
async function encoderForward(be, enc, x, B, withProj = true) {
  const inp = encoderInput(enc, x, B), bb = await mlpForward(be, enc.backbone, inp, B);
  if (!withProj) return { h: bb.out, bb };
  const pj = await mlpForward(be, enc.proj, bb.out, B);
  return { h: bb.out, z: pj.out, bb, pj };
}
// dz: gradient wrt z (B×k); dh: optional extra gradient wrt the feature h (e.g. from a next-token head)
async function encoderBackward(be, enc, x, cache, dz, dh, B) {
  let dFeat = dh || null;
  if (dz) { const d = await mlpBackward(be, enc.proj, cache.pj, dz, B, true); if (dFeat) for (let i = 0; i < d.length; i++) dFeat[i] += d[i]; else dFeat = d; }
  const dIn = await mlpBackward(be, enc.backbone, cache.bb, dFeat, B, enc.spec.kind === 'text');
  if (enc.spec.kind === 'text') embedBackward(enc.emb, x, dIn, B, enc.spec.seqLen);
}
function encoderParams(enc) {
  const ps = [];
  for (const m of [enc.backbone, enc.proj]) for (const L of m.layers) { ps.push({ w: L.W, g: L.gW, decay: true }); ps.push({ w: L.b, g: L.gb, decay: false }); }
  if (enc.emb) ps.push({ w: enc.emb.E, g: enc.emb.gE, decay: false });
  if (enc.head) { ps.push({ w: enc.head.W, g: enc.head.gW, decay: true }); ps.push({ w: enc.head.b, g: enc.head.gb, decay: false }); }
  return ps;
}
function zeroGrads(params) { for (const p of params) p.g.fill(0); }

// AdamW with global-norm gradient clipping. State lives on the params list (m, v) so a run is resumable and deterministic.
function adamStep(params, step, opt) {
  const o = { lr: 1e-3, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.05, clip: 1, ...opt };
  let n2 = 0; for (const p of params) for (let i = 0; i < p.g.length; i++) n2 += p.g[i] * p.g[i];
  const scale = o.clip > 0 && Math.sqrt(n2) > o.clip ? o.clip / Math.sqrt(n2) : 1;
  const c1 = 1 - Math.pow(o.b1, step), c2 = 1 - Math.pow(o.b2, step);
  for (const p of params) {
    if (!p.m) { p.m = new Float32Array(p.w.length); p.v = new Float32Array(p.w.length); }
    for (let i = 0; i < p.w.length; i++) {
      const g = p.g[i] * scale;
      p.m[i] = o.b1 * p.m[i] + (1 - o.b1) * g; p.v[i] = o.b2 * p.v[i] + (1 - o.b2) * g * g;
      if (p.decay) p.w[i] -= o.lr * o.wd * p.w[i];
      p.w[i] -= o.lr * (p.m[i] / c1) / (Math.sqrt(p.v[i] / c2) + o.eps);
    }
  }
  return Math.sqrt(n2);
}
// cosine learning-rate schedule with linear warm-up
function lrAt(step, total, base, warm = 50) {
  if (!(total > 0) || !(base > 0)) return 0;
  if (step < warm) return base * (step + 1) / warm;
  const p = Math.min(1, (step - warm) / Math.max(1, total - warm));
  return base * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * p)));
}

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const adamStepSafe = safe(adamStep);
const embedLookupSafe = safe(embedLookup);
const encoderBackwardSafe = safe(encoderBackward);
const encoderForwardSafe = safe(encoderForward);
const encoderInputSafe = safe(encoderInput);
const encoderParamsSafe = safe(encoderParams);
const linearBackwardSafe = safe(linearBackward);
const linearForwardSafe = safe(linearForward);
const makeEncoderSafe = safe(makeEncoder);
const makeMLPSafe = safe(makeMLP);
const mlpBackwardSafe = safe(mlpBackward);
const mlpForwardSafe = safe(mlpForward);
const randnSafe = safe(randn);
const reluSafe = safe(relu);
const reluBackwardSafe = safe(reluBackward);
const zeroGradsSafe = safe(zeroGrads);
return { gemmCPU, cpuBackend, initLinear, makeEmbedding, embedBackward, lrAt, adamStep: adamStepSafe, embedLookup: embedLookupSafe, encoderBackward: encoderBackwardSafe, encoderForward: encoderForwardSafe, encoderInput: encoderInputSafe, encoderParams: encoderParamsSafe, linearBackward: linearBackwardSafe, linearForward: linearForwardSafe, makeEncoder: makeEncoderSafe, makeMLP: makeMLPSafe, mlpBackward: mlpBackwardSafe, mlpForward: mlpForwardSafe, randn: randnSafe, relu: reluSafe, reluBackward: reluBackwardSafe, zeroGrads: zeroGradsSafe };
})();

// vendor/organs/world-engine/world.mjs, inlined byte for byte (imports read the scopes above; export removed)
const WE_WORLD = (() => {
// world.mjs — the DYNAMIC world. Forked from platonic-stitch's static world (one scene, two renderings, each with its own
// nuisance) and carried across time: an agent in a grid world acts, and the world answers with the next state.
//   state s_t  --action a_t-->  state s_{t+1}        every state rendered two ways: a small RGB image and a text caption
// Physics: walls stop everything (collision); a LIGHT box (mass 1) slides when pushed until it hits something (momentum);
// a HEAVY box (mass 2) moves one cell, and only when the agent already has momentum in that direction (a run-up); the
// agent can GRAB a light box next to it and DROP it again. Pure: seeded rng in, arrays out; no DOM, no canvas.
//
// A world is a map: { W, H, walls: Uint8Array(W·H), mass: [1|2 per box], start: state, names: { agent, light, heavy } }.
// A state is an Int16Array: [ax, ay, heading, carry, x0, y0, x1, y1, ...]; heading 0..3 = N S W E (the way it moved last
// step: its momentum), 4 = at rest; carry = index of the box it holds, or −1; a held box sits at (−1, −1).
const { mulberry32 } = WE_KERNEL;

const ACTIONS = ['north', 'south', 'west', 'east', 'grab', 'drop'];
const N_ACTIONS = 6;
const REST = 4;
const CELL = 2;
const MAX_SIDE = 10;
const MAX_BOXES = 4;
const DX = [0, 0, -1, 1], DY = [-1, 1, 0, 0];
const HEADING_WORDS = ['north', 'south', 'west', 'east'];

const inside = (m, x, y) => x >= 0 && y >= 0 && x < m.W && y < m.H;
const nBoxes = (s) => (s.length - 4) >> 1;
const boxAt = (s, x, y) => { for (let b = 0; b < nBoxes(s); b++) if (s[4 + 2 * b] === x && s[5 + 2 * b] === y) return b; return -1; };
const free = (m, s, x, y) => inside(m, x, y) && m.walls[y * m.W + x] === 0 && boxAt(s, x, y) < 0 && !(s[0] === x && s[1] === y);

// ---- the physics ---------------------------------------------------------------------------------------------------
// One step of the world: s, a → s'. Never mutates s.
function step(m, s, a) {
  const n = Int16Array.from(s);
  if (a >= 0 && a < 4) {
    const tx = s[0] + DX[a], ty = s[1] + DY[a];
    if (!inside(m, tx, ty) || m.walls[ty * m.W + tx]) { n[2] = REST; return n; }          // collision: the agent stops dead
    const b = boxAt(s, tx, ty);
    if (b >= 0) {
      if (m.mass[b] >= 2) {                                                               // heavy: needs a run-up, moves one cell
        const bx = tx + DX[a], by = ty + DY[a];
        if (s[2] !== a || !free(m, s, bx, by)) { n[2] = REST; return n; }
        n[4 + 2 * b] = bx; n[5 + 2 * b] = by;
      } else {                                                                            // light: slides until it hits something
        let bx = tx, by = ty;
        while (free(m, s, bx + DX[a], by + DY[a])) { bx += DX[a]; by += DY[a]; }
        if (bx === tx && by === ty) { n[2] = REST; return n; }
        n[4 + 2 * b] = bx; n[5 + 2 * b] = by;
      }
    }
    n[0] = tx; n[1] = ty; n[2] = a;
    return n;
  }
  if (a === 4) {                                                                          // grab: a light box next to the agent
    n[2] = REST;
    if (s[3] >= 0) return n;
    const order = s[2] < 4 ? [s[2], 0, 1, 2, 3] : [0, 1, 2, 3];
    for (const d of order) { const b = boxAt(s, s[0] + DX[d], s[1] + DY[d]); if (b >= 0 && m.mass[b] < 2) { n[3] = b; n[4 + 2 * b] = -1; n[5 + 2 * b] = -1; return n; } }
    return n;
  }
  if (a === 5) {                                                                          // drop: in front if it can, else any free side
    n[2] = REST;
    if (s[3] < 0) return n;
    const order = s[2] < 4 ? [s[2], 0, 1, 2, 3] : [0, 1, 2, 3];
    for (const d of order) { const x = s[0] + DX[d], y = s[1] + DY[d]; if (free(m, s, x, y)) { n[4 + 2 * s[3]] = x; n[5 + 2 * s[3]] = y; n[3] = -1; return n; } }
    return n;
  }
  return n;
}

// ---- worlds ----------------------------------------------------------------------------------------------------------
const DEFAULT_NAMES = { agent: ['robot', 'rover', 'agent'], light: ['crate', 'box', 'parcel'], heavy: ['boulder', 'rock', 'stone'] };
// parseMap(text, names?) → a world, or { error }. '#' wall · '.' floor · 'A' agent · 'c' light box · 'B' heavy box.
function parseMap(text, names) {
  if (typeof text !== 'string') return { error: 'the map must be text' };
  const rows = text.split(/\r?\n/).map((r) => r.trim()).filter((r) => r.length);
  if (rows.length < 4 || rows.length > MAX_SIDE) return { error: `the map needs 4 to ${MAX_SIDE} rows` };
  const W = rows[0].length, H = rows.length;
  if (W < 4 || W > MAX_SIDE || rows.some((r) => r.length !== W)) return { error: `every row needs the same width, 4 to ${MAX_SIDE} cells` };
  const walls = new Uint8Array(W * H), boxes = [];
  let agent = null;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const ch = rows[y][x];
    if (ch === '#') walls[y * W + x] = 1;
    else if (ch === 'A') { if (agent) return { error: 'only one agent (A)' }; agent = [x, y]; }
    else if (ch === 'c' || ch === 'B') boxes.push([x, y, ch === 'B' ? 2 : 1]);
    else if (ch !== '.') return { error: `unknown cell "${ch}" — use # . A c B` };
  }
  if (!agent) return { error: 'the map needs an agent (A)' };
  if (boxes.length > MAX_BOXES) return { error: `at most ${MAX_BOXES} boxes` };
  const open = W * H - walls.reduce((a, v) => a + v, 0);
  if (open < boxes.length + 6) return { error: 'the map needs more open floor' };
  const start = new Int16Array(4 + 2 * boxes.length);
  start[0] = agent[0]; start[1] = agent[1]; start[2] = REST; start[3] = -1;
  boxes.forEach((b, i) => { start[4 + 2 * i] = b[0]; start[5 + 2 * i] = b[1]; });
  return { W, H, walls, mass: boxes.map((b) => b[2]), start, names: cleanNames(names) };
}
// names: { agent: [...], light: [...], heavy: [...] } — the user's own words for the things in their world (1-6 each).
function cleanNames(names) {
  const out = {};
  for (const k of ['agent', 'light', 'heavy']) {
    const given = names && Array.isArray(names[k]) ? names[k] : [];
    const ws = [...new Set(given.map((w) => String(w).toLowerCase().replace(/[^a-z]/g, '')).filter((w) => w.length >= 2 && w.length <= 16))].slice(0, 6);
    out[k] = ws.length ? ws : DEFAULT_NAMES[k].slice();
  }
  return out;
}
// "agent: robot, rover\nlight: crate\nheavy: boulder" → names
function parseNames(text) {
  const out = {};
  for (const line of typeof text === 'string' ? text.split(/\r?\n/) : []) {
    const m = line.match(/^\s*(agent|light|heavy)\s*[:=]\s*(.+)$/i);
    if (m) out[m[1].toLowerCase()] = m[2].split(/[,;/|]+/).map((w) => w.trim());
  }
  return cleanNames(out);
}
const WORLDS = {
  warehouse: { title: 'Warehouse', map: '########\n#A..c..#\n#.##.#.#\n#..B...#\n#.#..#.#\n#..c...#\n#....#.#\n########', names: { agent: ['robot', 'rover', 'bot'], light: ['crate', 'box', 'parcel'], heavy: ['pallet', 'drum', 'block'] } },
  rooms: { title: 'Two rooms', map: '########\n#A..#..#\n#.c.#..#\n#...B..#\n#.###.##\n#..c...#\n#......#\n########', names: { agent: ['robot', 'rover', 'agent'], light: ['crate', 'box', 'parcel'], heavy: ['boulder', 'rock', 'stone'] } },
  garden: { title: 'Garden', map: '########\n#A.....#\n#.#.##.#\n#.#c.#.#\n#...B..#\n#.##.#c#\n#......#\n########', names: { agent: ['gardener', 'keeper', 'worker'], light: ['pot', 'basket', 'tub'], heavy: ['stone', 'log', 'urn'] } },
};
function loadWorld(key) { const w = WORLDS[key] || WORLDS.warehouse; return parseMap(w.map, w.names); }

// A random state of world m: the agent and the boxes on free floor, a random heading, sometimes holding a light box.
function randomState(m, rng) {
  const s = new Int16Array(m.start.length).fill(-1), open = [];
  for (let i = 0; i < m.W * m.H; i++) if (!m.walls[i]) open.push(i);
  for (let i = open.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [open[i], open[j]] = [open[j], open[i]]; }
  s[0] = open[0] % m.W; s[1] = Math.floor(open[0] / m.W); s[2] = Math.floor(rng() * 5); s[3] = -1;
  const lights = m.mass.map((w, b) => (w < 2 ? b : -1)).filter((b) => b >= 0);
  const held = lights.length && rng() < 0.2 ? lights[Math.floor(rng() * lights.length)] : -1;
  for (let b = 0; b < m.mass.length; b++) { if (b === held) continue; s[4 + 2 * b] = open[1 + b] % m.W; s[5 + 2 * b] = Math.floor(open[1 + b] / m.W); }
  s[3] = held;
  return s;
}
// reseat(m, s, rng) → s with the agent moved to a random free cell and a random heading, the boxes (and what it holds)
// unchanged: another moment in the same room. Experience arrives like this — the agent moves all the time, the room rarely.
function reseat(m, s, rng) {
  const n = Int16Array.from(s), open = [];
  for (let i = 0; i < m.W * m.H; i++) { const x = i % m.W, y = (i - x) / m.W; if (!m.walls[i] && boxAt(s, x, y) < 0) open.push(i); }
  if (!open.length) return n;
  const c = open[Math.floor(rng() * open.length)];
  n[0] = c % m.W; n[1] = Math.floor(c / m.W); n[2] = Math.floor(rng() * 5);
  return n;
}
// rehouse(m, s, rng) → s with the agent kept exactly where and how it is (cell, heading, what it holds) and every box on the floor
// put somewhere else at random: the same moment for the agent, another room around it. The dual of reseat (round 2, W4).
function rehouse(m, s, rng) {
  const n = Int16Array.from(s), open = [];
  for (let i = 0; i < m.W * m.H; i++) { const x = i % m.W, y = (i - x) / m.W; if (!m.walls[i] && !(x === s[0] && y === s[1])) open.push(i); }
  for (let i = open.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [open[i], open[j]] = [open[j], open[i]]; }
  let k = 0;
  for (let b = 0; b < m.mass.length; b++) { if (b === s[3] || k >= open.length) continue; n[4 + 2 * b] = open[k] % m.W; n[5 + 2 * b] = Math.floor(open[k] / m.W); k++; }
  return n;
}
// The exploring policy that makes the training data: keep going the same way half the time (that is what builds momentum),
// otherwise a fresh move; grab and drop now and then.
function randomAction(rng, prev) {
  const r = rng(), keep = prev >= 0 && prev < 4 ? 0.45 : 0;
  if (r < keep) return prev;
  if (r < keep + 0.1) return 4 + Math.floor(rng() * 2);
  return Math.floor(rng() * 4);
}
// chain(m, rng, len, from?, how?) → { states: [s0..s_len], actions: [a0..a_len-1] }: one stretch of experience from a random state,
// or, given `from`, from another moment in the same room as `from` — or, with how === 'agent', the same agent in another room.
function chain(m, rng, len, from, how) {
  const states = [from ? (how === 'agent' ? rehouse(m, from, rng) : reseat(m, from, rng)) : randomState(m, rng)], actions = [];
  let prev = -1;
  for (let t = 0; t < len; t++) { const a = randomAction(rng, prev); actions.push(a); states.push(step(m, states[t], a)); prev = a; }
  return { states, actions };
}

// ---- the image view --------------------------------------------------------------------------------------------------
const imgDim = (m) => m.W * CELL * m.H * CELL * 3;
const RGB = { floor: [0.16, 0.2, 0.24], wall: [0.55, 0.58, 0.62], light: [0.98, 0.8, 0.2], heavy: [0.75, 0.28, 0.2], agent: [0.25, 0.85, 0.95] };
function gauss(rng) { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }
// One render of s with its own nuisance: floor level, global brightness, a colour drift per material, sensor noise.
// look = { bg, gain, drift: {material: [r,g,b]}, noise } — pass one to render several states under the same light (a video).
function makeLook(rng) {
  const drift = {};
  for (const k of Object.keys(RGB)) drift[k] = [0, 1, 2].map(() => (rng() - 0.5) * 0.14);
  return { bg: (rng() - 0.5) * 0.16, gain: 0.85 + 0.3 * rng(), drift, noise: 0.03 };
}
function renderImage(m, s, rng, look) {
  const L = look || makeLook(rng), PW = m.W * CELL, PH = m.H * CELL, px = new Float32Array(PW * PH * 3);
  const col = (k, i) => Math.min(1, Math.max(0, (RGB[k][i] + L.drift[k][i] + (k === 'floor' ? L.bg : 0)) * L.gain));
  const paint = (x, y, k, dx = 0, dy = 0, w = CELL, h = CELL, scale = 1) => {
    for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) { const o = ((y * CELL + dy + yy) * PW + x * CELL + dx + xx) * 3; for (let i = 0; i < 3; i++) px[o + i] = col(k, i) * scale; }
  };
  for (let y = 0; y < m.H; y++) for (let x = 0; x < m.W; x++) paint(x, y, m.walls[y * m.W + x] ? 'wall' : 'floor');
  for (let b = 0; b < nBoxes(s); b++) if (s[4 + 2 * b] >= 0) paint(s[4 + 2 * b], s[5 + 2 * b], m.mass[b] >= 2 ? 'heavy' : 'light');
  // the agent: its 2×2 cell lit brighter on the side it is moving to (momentum), even when at rest; a held box shows in one corner
  paint(s[0], s[1], 'agent', 0, 0, CELL, CELL, 0.6);
  if (s[2] < 4) { const h = s[2]; paint(s[0], s[1], 'agent', h === 3 ? 1 : 0, h === 1 ? 1 : 0, h < 2 ? 2 : 1, h < 2 ? 1 : 2, 1); }
  if (s[3] >= 0) paint(s[0], s[1], 'light', 1, 1, 1, 1);
  if (L.noise > 0) for (let i = 0; i < px.length; i++) px[i] = Math.min(1, Math.max(0, px[i] + gauss(rng) * L.noise));
  return px;
}

// ---- the text view ---------------------------------------------------------------------------------------------------
const SPECIAL = ['[PAD]', '[EOS]', '[M]'];
const PAD = 0, EOS = 1, MASK = 2;
const MAX_LEN = 48;
const NUM = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
const pick = (arr, rng) => arr[Math.floor(rng() * arr.length)];
// One caption of s, with its own phrasing nuisance: the user's synonyms, the order of the clauses, "row r column c" said
// either way round and in digits or words, and the agent's motion said three ways.
function captionWords(m, s, rng) {
  const nm = m.names, num = (v) => (rng() < 0.5 ? String(v + 1) : NUM[v + 1]);
  const at = (x, y) => (rng() < 0.5 ? ['at', 'row', num(y), 'column', num(x)] : ['at', 'column', num(x), 'row', num(y)]);
  const motion = s[2] < 4 ? [pick(['moving', 'heading', 'going'], rng), HEADING_WORDS[s[2]]] : pick([['at', 'rest'], ['standing', 'still'], ['not', 'moving']], rng);
  const agent = ['the', pick(nm.agent, rng), 'is', ...at(s[0], s[1]), ...motion];
  if (s[3] >= 0) agent.push(pick(['carrying', 'holding'], rng), 'a', pick(nm.light, rng));
  const clauses = [agent];
  for (let b = 0; b < nBoxes(s); b++) if (s[4 + 2 * b] >= 0) clauses.push(['a', pick(m.mass[b] >= 2 ? nm.heavy : nm.light, rng), ...at(s[4 + 2 * b], s[5 + 2 * b])]);
  for (let i = clauses.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [clauses[i], clauses[j]] = [clauses[j], clauses[i]]; }
  return clauses.flatMap((c, i) => (i ? ['and', ...c] : c));
}
// the vocabulary of world m: fixed words, numbers, and the user's names
function vocabOf(m) {
  const words = new Set(['the', 'is', 'at', 'row', 'column', 'and', 'a', 'moving', 'heading', 'going', 'rest', 'standing', 'still', 'not', 'carrying', 'holding', ...HEADING_WORDS, ...NUM.slice(1)]);
  for (let i = 1; i <= MAX_SIDE; i++) words.add(String(i));
  for (const k of ['agent', 'light', 'heavy']) for (const w of (m && m.names && m.names[k]) || []) words.add(w);
  return [...SPECIAL, ...[...words].sort()];
}
function captionTokens(m, s, rng, vocab) {
  const V = vocab || vocabOf(m), id = new Map(V.map((w, i) => [w, i])), ws = captionWords(m, s, rng).slice(0, MAX_LEN - 1);
  const out = new Int32Array(MAX_LEN).fill(PAD);
  ws.forEach((w, i) => { out[i] = id.has(w) ? id.get(w) : MASK; });
  out[ws.length] = EOS;
  return out;
}
function decodeTokens(ids, vocab) {
  if (!ids || typeof ids.length !== 'number' || !Array.isArray(vocab)) return '';
  const out = [];
  for (const id of Array.from(ids)) { if (id === EOS) break; const w = vocab[id]; if (w === undefined || id === PAD) continue; out.push(w); }
  return out.join(' ');
}
// Read a caption back into the state it describes (or null): every caption must name its state exactly.
function parseCaption(m, text) {
  if (!m || !m.names || typeof text !== 'string') return null;
  const ws = text.toLowerCase().split(/\s+/).filter(Boolean), val = (w) => (/^\d+$/.test(w) ? Number(w) - 1 : NUM.indexOf(w) - 1);
  const s = new Int16Array(m.start.length).fill(-1); s[2] = REST;
  const used = new Set(), clauses = []; let cur = [];
  for (const w of ws) { if (w === 'and') { clauses.push(cur); cur = []; } else cur.push(w); }
  clauses.push(cur);
  for (const c of clauses) {
    const r = c.indexOf('row'), k = c.indexOf('column');
    if (r < 0 || k < 0) return null;
    const x = val(c[k + 1]), y = val(c[r + 1]);
    if (!(x >= 0 && y >= 0)) return null;
    if (m.names.agent.includes(c[1])) {
      s[0] = x; s[1] = y;
      const h = HEADING_WORDS.findIndex((w) => c.includes(w)); s[2] = h >= 0 ? h : REST;
      if (c.includes('carrying') || c.includes('holding')) { const b = m.mass.findIndex((w, i) => w < 2 && !used.has(i)); if (b < 0) return null; used.add(b); s[3] = b; }
    } else {
      const heavy = m.names.heavy.includes(c[1]), b = m.mass.findIndex((w, i) => (heavy ? w >= 2 : w < 2) && !used.has(i));
      if (b < 0) return null;
      used.add(b); s[4 + 2 * b] = x; s[5 + 2 * b] = y;
    }
  }
  return s;
}
// Two states are the same world-state when the agent, its momentum, what it holds and the box layout agree (boxes of one
// mass are interchangeable: two identical crates swapped is the same picture and the same sentence).
function sameState(m, a, b) {
  if (!m || !a || !b || a.length !== b.length || a[0] !== b[0] || a[1] !== b[1] || a[2] !== b[2]) return false;
  const key = (s) => m.mass.map((w, i) => (s[3] === i ? `${w}:held` : `${w}:${s[4 + 2 * i]},${s[5 + 2 * i]}`)).sort().join('|');
  return key(a) === key(b);
}

// ---- planning helpers --------------------------------------------------------------------------------------------------
// The goal of a planning episode is a STATE: the world as it is now with the agent standing on the goal cell.
function goalState(s, gx, gy) { const g = Int16Array.from(s); g[0] = gx; g[1] = gy; g[2] = REST; return g; }
// Shortest walk (moves only, boxes as obstacles) from the agent to (gx, gy); −1 when there is none.
function walkDistance(m, s, gx, gy) {
  if (!inside(m, gx, gy)) return -1;
  const seen = new Int16Array(m.W * m.H).fill(-1), q = [s[1] * m.W + s[0]];
  seen[q[0]] = 0;
  for (let h = 0; h < q.length; h++) {
    const c = q[h], x = c % m.W, y = (c - x) / m.W;
    if (x === gx && y === gy) return seen[c];
    for (let d = 0; d < 4; d++) { const nx = x + DX[d], ny = y + DY[d]; if (inside(m, nx, ny) && !m.walls[ny * m.W + nx] && boxAt(s, nx, ny) < 0 && seen[ny * m.W + nx] < 0) { seen[ny * m.W + nx] = seen[c] + 1; q.push(ny * m.W + nx); } }
  }
  return -1;
}
// A planning episode: a random start, and a goal cell the agent can walk to in [minD, maxD] moves — around walls and boxes
// (a wall or a box cell is never reached by the walk, so it is never a goal). 400 tries, then none.
function episode(m, rng, minD = 3, maxD = 9) {
  for (let tries = 0; tries < 400; tries++) {
    const s = randomState(m, rng); s[2] = REST;
    const gx = Math.floor(rng() * m.W), gy = Math.floor(rng() * m.H);
    const d = walkDistance(m, s, gx, gy);
    if (d >= minD && d <= maxD) return { start: s, gx, gy, dist: d };
  }
  return null;
}
const seeded = (seed) => mulberry32(seed);

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const stepSafe = safe(step);
const randomStateSafe = safe(randomState);
const randomActionSafe = safe(randomAction);
const reseatSafe = safe(reseat);
const rehouseSafe = safe(rehouse);
const chainSafe = safe(chain);
const makeLookSafe = safe(makeLook);
const renderImageSafe = safe(renderImage);
const captionWordsSafe = safe(captionWords);
const captionTokensSafe = safe(captionTokens);
const goalStateSafe = safe(goalState);
const walkDistanceSafe = safe(walkDistance);
const episodeSafe = safe(episode);
const gaussSafe = safe(gauss);
return { ACTIONS, N_ACTIONS, REST, CELL, MAX_SIDE, MAX_BOXES, parseMap, cleanNames, parseNames, WORLDS, loadWorld, imgDim, SPECIAL, PAD, MAX_LEN, vocabOf, decodeTokens, parseCaption, sameState, seeded, step: stepSafe, randomState: randomStateSafe, randomAction: randomActionSafe, reseat: reseatSafe, rehouse: rehouseSafe, chain: chainSafe, makeLook: makeLookSafe, renderImage: renderImageSafe, captionWords: captionWordsSafe, captionTokens: captionTokensSafe, goalState: goalStateSafe, walkDistance: walkDistanceSafe, episode: episodeSafe, gauss: gaussSafe };
})();

// vendor/organs/world-engine/jepa.mjs, inlined byte for byte (imports read the scopes above; export removed)
const WE_JEPA = (() => {
// jepa.mjs — the objectives. LeJEPA (the objective the experiments of Balestriero & LeCun, arXiv 2610.39302, train with):
// invariance of the V view embeddings of an item to their mean + SIGReg, the sketched isotropic-Gaussian regulariser
// (Epps–Pulley characteristic-function test on random 1-D slices). Plus the next-token loss with a tied softmax head, which the
// paper shows is a JEPA with bad views and the log-partition as its anti-collapse term (their Proposition 4). Every function
// returns the loss AND its analytic gradient with respect to the embeddings, so training needs no autodiff.
// Z layout: view-major — row v·B + b is view v of item b; k columns.
const { randn } = WE_NN;

const len = (x) => (x && typeof x.length === 'number' ? x.length : -1);

// Quadrature for the Epps–Pulley integral ∫ |φ_N(t) − e^{−t²/2}|² e^{−t²/2} dt over t ∈ [−tMax, tMax] with nKnots (odd) trapezoid knots.
// The integrand is even in t and vanishes at t = 0, so only the positive knots are kept, with doubled weight: identical value, half the work.
function epGrid(nKnots = 17, tMax = 5) {
  const t = [], w = [], dt = (2 * tMax) / (nKnots - 1), mid = (nKnots - 1) / 2;
  for (let j = mid + 1; j < nKnots; j++) { const tj = -tMax + j * dt; t.push(tj); w.push(2 * (j === nKnots - 1 ? dt / 2 : dt) * Math.exp(-tj * tj / 2)); }
  return { t, w, phi0: t.map((x) => Math.exp(-x * x / 2)) };
}
// Epps–Pulley statistic of N scalars p against N(0,1), and its gradient wrt each p_n.
function epStat(p, grid) {
  const N = Math.max(0, len(p)), { t, w, phi0 } = grid, grad = new Float64Array(N);
  if (N === 0) return { stat: 0, grad };
  let stat = 0;
  const cs = new Float64Array(N), sn = new Float64Array(N);
  for (let j = 0; j < t.length; j++) {
    let C = 0, S = 0;
    for (let n = 0; n < N; n++) { const a = t[j] * p[n]; cs[n] = Math.cos(a); sn[n] = Math.sin(a); C += cs[n]; S += sn[n]; }
    C /= N; S /= N;
    stat += N * w[j] * ((C - phi0[j]) * (C - phi0[j]) + S * S);
    const k1 = -2 * w[j] * t[j] * (C - phi0[j]), k2 = 2 * w[j] * t[j] * S;
    for (let n = 0; n < N; n++) grad[n] += k1 * sn[n] + k2 * cs[n];
  }
  return { stat, grad };
}
// SIGReg: mean over views and over random unit slices of the Epps–Pulley statistic. dirs: S×k unit rows (pass your own for tests).
function sliceDirs(rng, S, k) {
  const D = new Float64Array(S * k);
  for (let s = 0; s < S; s++) { let n = 0; for (let j = 0; j < k; j++) { D[s * k + j] = randn(rng); n += D[s * k + j] ** 2; } n = Math.sqrt(n) || 1; for (let j = 0; j < k; j++) D[s * k + j] /= n; }
  return D;
}
function sigreg(Z, B, V, k, dirs, grid) {
  const S = len(dirs) / k, grad = new Float32Array(Math.max(0, len(Z)));
  if (!(len(Z) > 0) || len(Z) !== B * V * k) return { loss: 0, grad };
  let loss = 0;
  const p = new Float64Array(B);
  for (let v = 0; v < V; v++) for (let s = 0; s < S; s++) {
    for (let b = 0; b < B; b++) { let a = 0; const o = (v * B + b) * k; for (let j = 0; j < k; j++) a += Z[o + j] * dirs[s * k + j]; p[b] = a; }
    const { stat, grad: g } = epStat(p, grid);
    loss += stat / (V * S);
    for (let b = 0; b < B; b++) { const o = (v * B + b) * k, c = g[b] / (V * S); for (let j = 0; j < k; j++) grad[o + j] += c * dirs[s * k + j]; }
  }
  return { loss, grad };
}
// Invariance to the mean of the views: mean over (item, view, dim) of (z − mean_v z)².
function invariance(Z, B, V, k) {
  const grad = new Float32Array(Math.max(0, len(Z)));
  if (!(len(Z) > 0) || len(Z) !== B * V * k) return { loss: 0, grad };
  let loss = 0; const n = B * V * k;
  for (let b = 0; b < B; b++) for (let j = 0; j < k; j++) {
    let mu = 0; for (let v = 0; v < V; v++) mu += Z[(v * B + b) * k + j]; mu /= V;
    for (let v = 0; v < V; v++) { const d = Z[(v * B + b) * k + j] - mu; loss += d * d / n; grad[(v * B + b) * k + j] = 2 * d / n; }
  }
  return { loss, grad };
}
function lejepa(Z, B, V, k, { lambda = 0.02, rng, slices = 64, grid } = {}) {
  const inv = invariance(Z, B, V, k), dirs = sliceDirs(rng, slices, k), sg = sigreg(Z, B, V, k, dirs, grid || epGrid());
  const grad = new Float32Array(Z.length);
  for (let i = 0; i < grad.length; i++) grad[i] = (1 - lambda) * inv.grad[i] + lambda * sg.grad[i];
  return { loss: (1 - lambda) * inv.loss + lambda * sg.loss, inv: inv.loss, sig: sg.loss, grad };
}
// Next-token cross-entropy: logits (B×V), targets (B). Returns mean loss and dlogits.
function softmaxCE(logits, targets, B, V) {
  if (!(len(logits) > 0) || len(logits) !== B * V || len(targets) !== B) return { loss: 0, dlogits: new Float32Array(0) };
  const dl = new Float32Array(B * V);
  let loss = 0;
  for (let b = 0; b < B; b++) {
    let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[b * V + v] > mx) mx = logits[b * V + v];
    let z = 0; for (let v = 0; v < V; v++) z += Math.exp(logits[b * V + v] - mx);
    const lz = Math.log(z) + mx;
    loss += (lz - logits[b * V + targets[b]]) / B;
    for (let v = 0; v < V; v++) dl[b * V + v] = (Math.exp(logits[b * V + v] - lz) - (v === targets[b] ? 1 : 0)) / B;
  }
  return { loss, dlogits: dl };
}

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const epGridSafe = safe(epGrid);
const epStatSafe = safe(epStat);
const lejepaSafe = safe(lejepa);
return { sliceDirs, sigreg, invariance, softmaxCE, epGrid: epGridSafe, epStat: epStatSafe, lejepa: lejepaSafe };
})();

// vendor/organs/world-engine/predictor.mjs, inlined byte for byte (imports read the scopes above; export removed)
const WE_PRED = (() => {
// predictor.mjs — the WORLD MODEL. An encoder E (platonic-stitch's gated encoder, unchanged) turns an observation of the
// world into a latent z; an action-conditioned predictor P(z_t, a_t) → ẑ_{t+1} says what the world will look like, in latent
// space, after the action — without drawing a single pixel. Trained with the same LeJEPA + SIGReg machinery: the
// prediction is one more VIEW of the next state, held to the next state's encoded views by the invariance term, with
// SIGReg keeping the whole space from collapsing. Two steps are unrolled (P(P(z_t, a_t), a_{t+1}) is a view of s_{t+2}), so
// what the planner chains is what was trained.
// The baseline is a PIXEL world model: the same residual-MLP form, predicting the next 16×16 frame itself (MSE). Its
// planner has to draw every imagined step.
// Pure: the backend `be` supplies gemm (CPU here, WebGPU in the page); nothing here touches a DOM or a file.
const { mulberry32 } = WE_KERNEL;
const { makeEncoder, encoderForward, encoderBackward, encoderParams, makeMLP, mlpForward, mlpBackward, adamStep, zeroGrads, lrAt, makeEmbedding, embedLookup, embedBackward } = WE_NN;
const { lejepa, epGrid } = WE_JEPA;
const { chain, randomState, renderImage, captionTokens, makeLook, imgDim, vocabOf, MAX_LEN, MAX_BOXES, N_ACTIONS, CELL, PAD, EOS } = WE_WORLD;

const DEFAULTS = { hidden: 256, feat: 64, projHidden: 64, k: 32, embDim: 12, predHidden: 128, pixHidden: 256, standardize: true, patch: true, patchDim: 8, group: 8, mix: 0, cross: 0, clauses: false, clauseLen: 16, clauseHidden: 64, clauseDim: 32 };
// A camera frame is standardised before the encoder sees it (zero mean, unit spread per frame), as an image pipeline does: the
// light level and contrast of the room are nuisance, the layout is the signal.
function standardize(px) {
  const n = px.length; let mu = 0; for (let i = 0; i < n; i++) mu += px[i]; mu /= n;
  let v = 0; for (let i = 0; i < n; i++) v += (px[i] - mu) ** 2; const sd = Math.sqrt(v / n) || 1;
  const out = new Float32Array(n); for (let i = 0; i < n; i++) out[i] = (px[i] - mu) / sd;
  return out;
}

// The image encoder sees the frame as a grid of CELLS (each 2×2 pixels × RGB = 12 numbers), embedded by ONE small layer
// shared by every cell — what a word embedding is to a sentence — and the backbone reads the cell codes in place. So "an agent
// is here" is learned once and recognised in all 64 places. patchify: row-major pixels → cell-major rows.
function patchify(px, W, H) {
  const out = new Float32Array(px.length), PW = W * CELL;
  let o = 0;
  for (let cy = 0; cy < H; cy++) for (let cx = 0; cx < W; cx++) for (let dy = 0; dy < CELL; dy++) for (let dx = 0; dx < CELL; dx++) for (let ch = 0; ch < 3; ch++) out[o++] = px[((cy * CELL + dy) * PW + cx * CELL + dx) * 3 + ch];
  return out;
}
function makePatchEncoder(spec, seed) {
  const rng = mulberry32(seed), C = spec.W * spec.H, cellDim = CELL * CELL * 3;
  return { spec, C, cellDim, patch: makeMLP(rng, [cellDim, spec.patchDim], true), backbone: makeMLP(rng, [C * spec.patchDim, spec.hidden, spec.feat], true), proj: makeMLP(rng, [spec.feat, spec.projHidden, spec.k], false) };
}
// THE CLAUSE READER (round 2, W4). A caption is a few clauses ("the robot is at row 5 column two moving east", "a crate at column
// three row 6") in any order, each said many ways. A flat network over 48 fixed token slots cannot tie "column three" to "the
// robot" when the phrase moves; round 1's text model carried neither the agent's cell nor the boxes (linear read-out R² ≈ 0).
// So the text encoder reads as the image encoder does: ONE small network shared by every clause (what the cell layer is to
// the image) turns a clause into a code of what is where, and the codes are SUMMED, so clause order cannot matter and the
// number of boxes still shows. clausify: token rows → C clauses × CL tokens (PAD-filled) and which clauses are there.
function clausify(ids, andId, n, L, C, CL) {
  const T = new Int32Array(n * C * CL).fill(PAD), on = new Uint8Array(n * C);
  for (let b = 0; b < n; b++) {
    let c = 0, t = 0;
    for (let i = 0; i < L; i++) {
      const w = ids[b * L + i];
      if (w === PAD || w === EOS) break;
      if (w === andId) { if (t > 0) { c++; t = 0; } if (c >= C) break; continue; }
      if (t < CL) T[(b * C + c) * CL + t] = w;
      t++; on[b * C + c] = 1;
    }
  }
  return { T, on };
}
function makeClauseEncoder(spec, seed) {
  const rng = mulberry32(seed);
  return { spec, emb: makeEmbedding(rng, spec.vocab, spec.embDim), clause: makeMLP(rng, [spec.clauseLen * spec.embDim, spec.clauseHidden, spec.clauseDim], true),
    backbone: makeMLP(rng, [spec.clauseDim, spec.hidden, spec.feat], true), proj: makeMLP(rng, [spec.feat, spec.projHidden, spec.k], false) };
}
async function clauseFwd(be, enc, X, n) {
  const sp = enc.spec, C = sp.clauses, CL = sp.clauseLen, cd = sp.clauseDim, { T, on } = clausify(X, sp.and, n, sp.seqLen, C, CL);
  const cf = await mlpForward(be, enc.clause, embedLookup(enc.emb, T, n * C, CL), n * C), pool = new Float32Array(n * cd);
  for (let r = 0; r < n * C; r++) if (on[r]) { const b = Math.floor(r / C); for (let j = 0; j < cd; j++) pool[b * cd + j] += cf.out[r * cd + j]; }
  const bb = await mlpForward(be, enc.backbone, pool, n), pj = await mlpForward(be, enc.proj, bb.out, n);
  return { h: bb.out, z: pj.out, T, on, cf, bb, pj };
}
async function clauseBwd(be, enc, cache, dz, n) {
  const sp = enc.spec, C = sp.clauses, CL = sp.clauseLen, cd = sp.clauseDim;
  const dH = await mlpBackward(be, enc.proj, cache.pj, dz, n, true), dPool = await mlpBackward(be, enc.backbone, cache.bb, dH, n, true), dC = new Float32Array(n * C * cd);
  for (let r = 0; r < n * C; r++) if (cache.on[r]) { const b = Math.floor(r / C); dC.set(dPool.subarray(b * cd, (b + 1) * cd), r * cd); }
  const dE = await mlpBackward(be, enc.clause, cache.cf, dC, n * C, true);
  embedBackward(enc.emb, cache.T, dE, n * C, CL);
}
// one interface over both encoder kinds: nn.mjs's (image MLP, text embedding + MLP) and the cell encoder above
async function encFwd(be, enc, X, n) {
  if (enc.spec.kind === 'clauses') return clauseFwd(be, enc, X, n);
  if (enc.spec.kind !== 'patch') return encoderForward(be, enc, X, n, true);
  const P = await mlpForward(be, enc.patch, X, n * enc.C), bb = await mlpForward(be, enc.backbone, P.out, n), pj = await mlpForward(be, enc.proj, bb.out, n);
  return { h: bb.out, z: pj.out, P, bb, pj };
}
async function encBwd(be, enc, X, cache, dz, n) {
  if (enc.spec.kind === 'clauses') return clauseBwd(be, enc, cache, dz, n);
  if (enc.spec.kind !== 'patch') return encoderBackward(be, enc, X, cache, dz, null, n);
  const dH = await mlpBackward(be, enc.proj, cache.pj, dz, n, true), dP = await mlpBackward(be, enc.backbone, cache.bb, dH, n, true);
  await mlpBackward(be, enc.patch, cache.P, dP, n * enc.C, false);
  return null;
}
function encParams(enc) {
  if (enc.spec.kind === 'clauses') return [...[enc.clause, enc.backbone, enc.proj].flatMap(mlpParams), { w: enc.emb.E, g: enc.emb.gE, decay: false }];
  return enc.spec.kind === 'patch' ? [enc.patch, enc.backbone, enc.proj].flatMap(mlpParams) : encoderParams(enc);
}
function buildEncoder(spec, seed) { return spec && spec.kind === 'patch' ? makePatchEncoder(spec, seed) : spec && spec.kind === 'clauses' ? makeClauseEncoder(spec, seed) : makeEncoder(spec, seed); }

// ---- the models ------------------------------------------------------------------------------------------------------
function mlpParams(mlp) { const ps = []; for (const L of mlp.layers) { ps.push({ w: L.W, g: L.gW, decay: true }); ps.push({ w: L.b, g: L.gb, decay: false }); } return ps; }
// newWorldModel(world, 'image' | 'text', seed, cfg) → { modality, enc, pred, k, vocab }
function newWorldModel(m, modality, seed, cfg) {
  const c = { ...DEFAULTS, ...(cfg || {}) }, vocab = vocabOf(m);
  const spec = modality === 'text'
    ? c.clauses ? { kind: 'clauses', vocab: vocab.length, seqLen: MAX_LEN, embDim: c.embDim, clauseLen: c.clauseLen, clauses: 1 + MAX_BOXES, and: vocab.indexOf('and'), clauseHidden: c.clauseHidden, clauseDim: c.clauseDim, hidden: c.hidden, feat: c.feat, projHidden: c.projHidden, k: c.k }
      : { kind: 'text', vocab: vocab.length, seqLen: MAX_LEN, embDim: c.embDim, hidden: c.hidden, feat: c.feat, projHidden: c.projHidden, k: c.k }
    : c.patch ? { kind: 'patch', W: m.W, H: m.H, patchDim: c.patchDim, hidden: c.hidden, feat: c.feat, projHidden: c.projHidden, k: c.k }
      : { kind: 'image', inDim: imgDim(m), hidden: c.hidden, feat: c.feat, projHidden: c.projHidden, k: c.k };
  const enc = buildEncoder(spec, seed);
  const pred = makeMLP(mulberry32(seed * 977 + 5), [c.k + N_ACTIONS, c.predHidden, c.predHidden, c.k], false);
  return { modality: modality === 'text' ? 'text' : 'image', enc, pred, k: c.k, vocab: modality === 'text' ? vocab : null, std: modality !== 'text' && c.standardize !== false, group: c.group, mix: c.mix, cross: c.cross };
}
function newPixelModel(m, seed, cfg) {
  const c = { ...DEFAULTS, ...(cfg || {}) }, D = imgDim(m);
  return { modality: 'pixel', D, pred: makeMLP(mulberry32(seed * 131 + 7), [D + N_ACTIONS, c.pixHidden, D], false) };
}
// [z | one-hot(a)] rows
function withActions(Z, actions, B, k) {
  const X = new Float32Array(B * (k + N_ACTIONS));
  for (let b = 0; b < B; b++) { X.set(Z.subarray(b * k, (b + 1) * k), b * (k + N_ACTIONS)); const a = actions[b]; if (a >= 0 && a < N_ACTIONS) X[b * (k + N_ACTIONS) + k + a] = 1; }
  return X;
}
// one imagined step: ẑ = z + P([z, a]) (residual: "nothing happens" is the easy default, change is what is learned)
async function predict(be, mlp, Z, actions, B, k) {
  const X = withActions(Z, actions, B, k), f = await mlpForward(be, mlp, X, B), out = new Float32Array(B * k);
  for (let i = 0; i < B * k; i++) out[i] = Z[i] + f.out[i];
  return { out, f, B, k };
}
async function predictBackward(be, mlp, cache, dOut) {
  const { B, k } = cache, dX = await mlpBackward(be, mlp, cache.f, dOut, B, true), dZ = new Float32Array(B * k), w = k + N_ACTIONS;
  for (let b = 0; b < B; b++) for (let j = 0; j < k; j++) dZ[b * k + j] = dOut[b * k + j] + dX[b * w + j];
  return dZ;
}

// ---- data: stretches of experience, each state observed twice (two good views) ------------------------------------------
// rows are view-major per time: block (t, v) holds rows [(2t + v)·B, (2t + v + 1)·B)
// what an image encoder is shown of a frame: standardised (if the model does), and in cells (if its encoder reads cells)
function prep(m, model, px) { const a = model.std ? standardize(px) : px; return model.enc && model.enc.spec.kind === 'patch' ? patchify(a, m.W, m.H) : a; }
function transitionBatch(m, model, B, rng) {
  const modality = model.modality, vocab = model.vocab, per = Math.max(1, model.group || 1);
  // `group` stretches share one room layout (boxes where they are, the agent somewhere else in it): within a batch the agent is
  // then what differs, so the encoder must see it to keep the batch spread (SIGReg). `mix` (round 2): that share of the batch
  // is instead one stretch per fresh room. `cross` (round 2): that share is grouped the OTHER way — `group` stretches share one
  // AGENT (cell, heading, load) in rooms that differ — so within those groups only the boxes differ, and the encoder must see them.
  const fresh = Math.max(0, Math.min(B, Math.round(B * (model.mix > 0 ? model.mix : 0)))), cross = Math.max(0, Math.min(B - fresh, Math.round(B * (model.cross > 0 ? model.cross : 0)))), rooms = B - fresh - cross;
  let room = null;
  const chains = Array.from({ length: B }, (_, b) => {
    if (per === 1 || b >= B - fresh) return chain(m, rng, 2);
    if (b < rooms) { if (b % per === 0) room = randomState(m, rng); return chain(m, rng, 2, room); }
    if ((b - rooms) % per === 0) room = randomState(m, rng);
    return chain(m, rng, 2, room, 'agent');
  }), a0 = new Int32Array(B), a1 = new Int32Array(B);
  chains.forEach((c, b) => { a0[b] = c.actions[0]; a1[b] = c.actions[1]; });
  const dim = modality === 'text' ? MAX_LEN : imgDim(m), X = modality === 'text' ? new Int32Array(6 * B * dim) : new Float32Array(6 * B * dim);
  for (let t = 0; t < 3; t++) for (let v = 0; v < 2; v++) for (let b = 0; b < B; b++) {
    const s = chains[b].states[t], row = modality === 'text' ? captionTokens(m, s, rng, vocab) : prep(m, model, renderImage(m, s, rng));
    X.set(row, ((2 * t + v) * B + b) * dim);
  }
  return { X, a0, a1, chains };
}

// ---- training ----------------------------------------------------------------------------------------------------------
// SLOWNESS: one step of the world is a short way in latent space (β · mean ‖z̄_t − z̄_{t+1}‖² over consecutive states, z̄ the
// mean of a state's two views). SIGReg keeps the space spread, so distance in z comes to track steps in the world: what the
// planner's cost needs. Adds its gradient into dz; returns its value.
function slowness(blk, dz, n, beta) {
  let slow = 0;
  if (!(beta > 0)) return 0;
  for (let t = 0; t < 2; t++) {
    const a1v = blk(t, 0), a2v = blk(t, 1), b1v = blk(t + 1, 0), b2v = blk(t + 1, 1);
    for (let i = 0; i < n; i++) {
      const d = 0.5 * (a1v[i] + a2v[i]) - 0.5 * (b1v[i] + b2v[i]), g = beta * d / n;
      slow += beta * d * d / (2 * n);
      dz[(2 * t) * n + i] += 0.5 * g; dz[(2 * t + 1) * n + i] += 0.5 * g; dz[(2 * t + 2) * n + i] -= 0.5 * g; dz[(2 * t + 3) * n + i] -= 0.5 * g;
    }
  }
  return slow;
}
// One step of the latent world model. Returns { loss, inv, sig } of the three LeJEPA terms (now, next, next-but-one).
async function latentStep(be, model, m, rng, opt) {
  const B = opt.batch, k = model.k, enc = model.enc, grid = opt.grid;
  const { X, a0, a1 } = transitionBatch(m, model, B, rng);
  const f = await encFwd(be, enc, X, 6 * B), z = f.z, blk = (t, v) => z.subarray((2 * t + v) * B * k, (2 * t + v + 1) * B * k);
  const zbar = new Float32Array(B * k); const z00 = blk(0, 0), z01 = blk(0, 1);
  for (let i = 0; i < B * k; i++) zbar[i] = 0.5 * (z00[i] + z01[i]);
  const p1 = await predict(be, model.pred, zbar, a0, B, k), p2 = await predict(be, model.pred, p1.out, a1, B, k);
  const stack = (a, b, c) => { const o = new Float32Array((c ? 3 : 2) * B * k); o.set(a, 0); o.set(b, B * k); if (c) o.set(c, 2 * B * k); return o; };
  const o = { lambda: opt.lambda, rng, slices: opt.slices, grid }, stage = opt.stage || 'joint';
  // stage 'encoder': the encoder alone (good views + slowness + SIGReg on every time step); stage 'predictor': the encoder is
  // frozen and only the predictor learns, its imagined view held to the frozen views of the next state; 'joint': both at once
  if (stage === 'encoder') {
    const Ls = [0, 1, 2].map((t) => lejepa(stack(blk(t, 0), blk(t, 1)), B, 2, k, o)), dz = new Float32Array(6 * B * k), n = B * k;
    Ls.forEach((L, t) => dz.set(L.grad, 2 * t * n));
    const slow = slowness(blk, dz, n, opt.slow);
    await encBwd(be, enc, X, f, dz, 6 * B);
    return { loss: Ls.reduce((a, L) => a + L.loss, 0) / 3 + slow, inv: Ls.reduce((a, L) => a + L.inv, 0) / 3, sig: Ls.reduce((a, L) => a + L.sig, 0) / 3, slow };
  }
  const L0 = lejepa(stack(blk(0, 0), blk(0, 1)), B, 2, k, o), L1 = lejepa(stack(blk(1, 0), blk(1, 1), p1.out), B, 3, k, o), L2 = lejepa(stack(blk(2, 0), blk(2, 1), p2.out), B, 3, k, o);
  const dz = new Float32Array(6 * B * k), n = B * k;
  dz.set(L0.grad, 0);
  dz.set(L1.grad.subarray(0, 2 * n), 2 * n); dz.set(L2.grad.subarray(0, 2 * n), 4 * n);
  const slow = stage === 'predictor' ? 0 : slowness(blk, dz, n, opt.slow);
  const dP2 = L2.grad.slice(2 * n), dP1 = L1.grad.slice(2 * n);
  const back2 = await predictBackward(be, model.pred, p2, dP2);
  for (let i = 0; i < n; i++) dP1[i] += back2[i];
  const dzbar = await predictBackward(be, model.pred, p1, dP1);
  if (stage === 'predictor') return { loss: (L1.inv + L2.inv) / 2, inv: (L1.inv + L2.inv) / 2, sig: (L1.sig + L2.sig) / 2, slow: 0 };
  for (let i = 0; i < n; i++) { dz[i] += 0.5 * dzbar[i]; dz[n + i] += 0.5 * dzbar[i]; }
  await encBwd(be, enc, X, f, dz, 6 * B);
  return { loss: (L0.loss + L1.loss + L2.loss) / 3 + slow, inv: (L1.inv + L2.inv) / 2, sig: (L0.sig + L1.sig + L2.sig) / 3, slow };
}
// One step of the pixel world model: next frame and the one after, under one light (a video), mean squared error.
async function pixelStep(be, model, m, rng, opt) {
  const B = opt.batch, D = model.D, x = [0, 1, 2].map(() => new Float32Array(B * D)), a0 = new Int32Array(B), a1 = new Int32Array(B);
  for (let b = 0; b < B; b++) {
    const c = chain(m, rng, 2), look = makeLook(rng);
    a0[b] = c.actions[0]; a1[b] = c.actions[1];
    for (let t = 0; t < 3; t++) x[t].set(renderImage(m, c.states[t], rng, look), b * D);
  }
  const p1 = await predict(be, model.pred, x[0], a0, B, D), p2 = await predict(be, model.pred, p1.out, a1, B, D);
  const d1 = new Float32Array(B * D), d2 = new Float32Array(B * D), nn = B * D;
  let loss = 0;
  for (let i = 0; i < nn; i++) { const e1 = p1.out[i] - x[1][i], e2 = p2.out[i] - x[2][i]; loss += (e1 * e1 + e2 * e2) / (2 * nn); d1[i] = e1 / nn; d2[i] = e2 / nn; }
  const back2 = await predictBackward(be, model.pred, p2, d2);
  for (let i = 0; i < nn; i++) d1[i] += back2[i];
  await predictBackward(be, model.pred, p1, d1);
  return { loss, inv: loss, sig: 0 };
}
// train(be, model, world, cfg, hooks) — cfg: { steps, batch, lr, lambda, slices, seed }. hooks.onStep(step, info) may return
// false to stop early (the page's Stop button). Deterministic given the seed.
async function train(be, model, m, cfg, hooks) {
  const c = { steps: 1500, batch: 32, lr: 1e-3, lambda: 0.02, slices: 32, seed: 1, slow: 0, ...(cfg || {}) }, h = hooks || {};
  const rng = mulberry32(c.seed * 7919 + 13), grid = epGrid();
  // c.encoderFirst ∈ [0, 1): that share of the steps trains the encoder alone, the rest trains the predictor on the frozen encoder
  const pixel = model.modality === 'pixel', split = pixel ? 0 : Math.floor(Math.max(0, Math.min(0.95, c.encoderFirst || 0)) * c.steps);
  const encPs = pixel ? [] : encParams(model.enc), predPs = mlpParams(model.pred);
  const log = [];
  for (let s = 1; s <= c.steps; s++) {
    const stage = pixel ? 'pixel' : split === 0 ? 'joint' : s <= split ? 'encoder' : 'predictor';
    const params = stage === 'encoder' ? encPs : stage === 'predictor' || stage === 'pixel' ? predPs : [...encPs, ...predPs];
    const local = stage === 'encoder' ? s : stage === 'predictor' ? s - split : s, total = stage === 'encoder' ? split : stage === 'predictor' ? c.steps - split : c.steps;
    zeroGrads(params);
    const info = pixel ? await pixelStep(be, model, m, rng, c) : await latentStep(be, model, m, rng, { ...c, grid, stage });
    adamStep(params, local, { lr: lrAt(local - 1, total, c.lr), wd: 0.05, clip: 1 });
    if (s % 25 === 0 || s === 1) log.push({ step: s, loss: info.loss, inv: info.inv, sig: info.sig, slow: info.slow || 0 });
    if (h.onStep && (await h.onStep(s, info)) === false) break;
  }
  return log;
}

// ---- reading the model ---------------------------------------------------------------------------------------------------
// encode(be, model, X, n) → { z: n×k, h: n×feat }
async function encode(be, model, X, n) {
  const f = await encFwd(be, model.enc, X, n);
  return { z: f.z, h: f.h };
}
function observe(m, model, s, rng, look) { return model.modality === 'text' ? captionTokens(m, s, rng, model.vocab) : prep(m, model, renderImage(m, s, rng, look)); }
// A fixed set of held-out transitions for a seed: each s_t and s_{t+1} observed twice, fresh views.
function heldOut(m, seed, n) {
  const rng = mulberry32(seed), items = [];
  for (let i = 0; i < n; i++) { const c = chain(m, rng, 1); items.push({ s0: c.states[0], a: c.actions[0], s1: c.states[1], r: rng() * 1e9 >>> 0 }); }
  return items;
}
// How well does the predictor know what an action does? Mean squared error per latent dimension on held-out transitions,
// against two baselines that need no learning: COPY (nothing changes, ẑ = z_t) and a RANDOM predictor (same form, untrained),
// and against itself with the actions SHUFFLED (does it use the action at all?).
async function predictionError(be, model, m, items, seed) {
  const n = items.length, k = model.k, rng = mulberry32(seed || 7), dim = model.modality === 'text' ? MAX_LEN : imgDim(m);
  const mk = () => (model.modality === 'text' ? new Int32Array(2 * n * dim) : new Float32Array(2 * n * dim));
  const X0 = mk(), X1 = mk();
  items.forEach((it, i) => { for (let v = 0; v < 2; v++) { X0.set(observe(m, model, it.s0, rng), (v * n + i) * dim); X1.set(observe(m, model, it.s1, rng), (v * n + i) * dim); } });
  const z0 = (await encode(be, model, X0, 2 * n)).z, z1 = (await encode(be, model, X1, 2 * n)).z, zt = new Float32Array(n * k), zn = new Float32Array(n * k);
  for (let i = 0; i < n * k; i++) { zt[i] = 0.5 * (z0[i] + z0[n * k + i]); zn[i] = 0.5 * (z1[i] + z1[n * k + i]); }
  const acts = Int32Array.from(items.map((it) => it.a)), shuffled = Int32Array.from(acts);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]; }
  const mse = (P) => { let s = 0; for (let i = 0; i < n * k; i++) s += (P[i] - zn[i]) ** 2; return s / (n * k); };
  const trained = mse((await predict(be, model.pred, zt, acts, n, k)).out);
  const random = mse((await predict(be, makeMLP(mulberry32((seed || 7) * 31 + 3), [k + N_ACTIONS, model.pred.layers[0].nOut, model.pred.layers[0].nOut, k], false), zt, acts, n, k)).out);
  const shuffledErr = mse((await predict(be, model.pred, zt, shuffled, n, k)).out);
  let varSum = 0; for (let j = 0; j < k; j++) { let mu = 0; for (let i = 0; i < n; i++) mu += zn[i * k + j]; mu /= n; for (let i = 0; i < n; i++) varSum += (zn[i * k + j] - mu) ** 2 / n; }
  return { trained, copy: mse(zt), random, shuffled: shuffledErr, variance: varSum / k, n };
}
// the same for the pixel model, in pixels (one light per transition, as it was trained)
async function pixelError(be, model, m, items, seed) {
  const n = items.length, D = model.D, rng = mulberry32(seed || 7), x0 = new Float32Array(n * D), x1 = new Float32Array(n * D);
  items.forEach((it, i) => { const look = makeLook(rng); x0.set(renderImage(m, it.s0, rng, look), i * D); x1.set(renderImage(m, it.s1, rng, look), i * D); });
  const acts = Int32Array.from(items.map((it) => it.a)), P = (await predict(be, model.pred, x0, acts, n, D)).out;
  let a = 0, b = 0; for (let i = 0; i < n * D; i++) { a += (P[i] - x1[i]) ** 2; b += (x0[i] - x1[i]) ** 2; }
  return { trained: a / (n * D), copy: b / (n * D), n };
}

// ---- save / load: the trained world model as plain JSON (float32 weights as base64) ----------------------------------------
const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function bytesToB64(u8) {
  let out = '';
  for (let i = 0; i < u8.length; i += 3) {
    const a = u8[i], b = i + 1 < u8.length ? u8[i + 1] : 0, c = i + 2 < u8.length ? u8[i + 2] : 0, n = (a << 16) | (b << 8) | c;
    out += B64[(n >> 18) & 63] + B64[(n >> 12) & 63] + (i + 1 < u8.length ? B64[(n >> 6) & 63] : '=') + (i + 2 < u8.length ? B64[n & 63] : '=');
  }
  return out;
}
function b64ToF32(s) {
  const str = typeof s === 'string' ? s.replace(/=+$/, '') : '', u = new Uint8Array(Math.floor(str.length * 3 / 4));
  let o = 0, buf = 0, bits = 0;
  for (let i = 0; i < str.length; i++) { const v = B64.indexOf(str[i]); if (v < 0) return new Float32Array(0); buf = ((buf << 6) | v) & 0xffffff; bits += 6; if (bits >= 8) { bits -= 8; u[o++] = (buf >> bits) & 255; } }
  const f = new Float32Array(o >> 2); new Uint8Array(f.buffer).set(u.subarray(0, f.length * 4)); return f;
}
const f32 = (a) => bytesToB64(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
const worldJSON = (m) => ({ W: m.W, H: m.H, walls: Array.from(m.walls), mass: Array.from(m.mass), start: Array.from(m.start), names: m.names });
function worldFromJSON(j) {
  if (!j || !Number.isInteger(j.W) || !Number.isInteger(j.H) || !Array.isArray(j.walls) || j.walls.length !== j.W * j.H || !Array.isArray(j.mass) || !Array.isArray(j.start) || j.start.length !== 4 + 2 * j.mass.length) return null;
  return { W: j.W, H: j.H, walls: Uint8Array.from(j.walls), mass: j.mass.slice(), start: Int16Array.from(j.start), names: j.names };
}
// bundle = the world, the encoder, the predictor, the planner settings and (optionally) the pixel baseline: everything needed
// to plan offline, on any machine, with the same kernels.
function toBundle(m, model, planner, extra) {
  const b = { format: 'world-engine-bundle/1', world: worldJSON(m), modality: model.modality, k: model.k, vocab: model.vocab, spec: model.enc.spec,
    std: !!model.std, encoder: encParams(model.enc).map((p) => f32(p.w)), predictor: { dims: [model.pred.layers[0].nIn, ...model.pred.layers.map((L) => L.nOut)], weights: mlpParams(model.pred).map((p) => f32(p.w)) },
    planner: planner || null };
  return extra ? { ...b, ...extra } : b;
}
function fromBundle(b) {
  // anything malformed past the format line fails below: no encoder from the spec, a weight list of the wrong length or shape
  if (!b || b.format !== 'world-engine-bundle/1') return null;
  const m = worldFromJSON(b.world); if (!m) return null;
  const enc = buildEncoder(b.spec, 1), pred = makeMLP(mulberry32(1), b.predictor.dims, false);
  const load = (ps, ws) => { if (ps.length !== ws.length) return false; for (let i = 0; i < ps.length; i++) { const w = b64ToF32(ws[i]); if (w.length !== ps[i].w.length) return false; ps[i].w.set(w); } return true; };
  if (!enc || !load(encParams(enc), b.encoder) || !load(mlpParams(pred), b.predictor.weights)) return null;
  return { world: m, model: { modality: b.modality === 'text' ? 'text' : 'image', enc, pred, k: b.k, vocab: b.vocab || null, std: !!b.std }, planner: b.planner };
}
function pixelToJSON(model) { return { D: model.D, dims: [model.pred.layers[0].nIn, ...model.pred.layers.map((L) => L.nOut)], weights: mlpParams(model.pred).map((p) => f32(p.w)) }; }
function pixelFromJSON(j) {
  if (!Array.isArray(j.dims)) return null;
  const pred = makeMLP(mulberry32(1), j.dims, false), ps = mlpParams(pred);
  if (ps.length !== j.weights.length) return null;
  for (let i = 0; i < ps.length; i++) { const w = b64ToF32(j.weights[i]); if (w.length !== ps[i].w.length) return null; ps[i].w.set(w); }
  return { modality: 'pixel', D: j.D, pred };
}

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const mlpParamsSafe = safe(mlpParams);
const standardizeSafe = safe(standardize);
const clausifySafe = safe(clausify);
const makeClauseEncoderSafe = safe(makeClauseEncoder);
const patchifySafe = safe(patchify);
const makePatchEncoderSafe = safe(makePatchEncoder);
const encFwdSafe = safe(encFwd);
const encBwdSafe = safe(encBwd);
const encParamsSafe = safe(encParams);
const buildEncoderSafe = safe(buildEncoder);
const prepSafe = safe(prep);
const newWorldModelSafe = safe(newWorldModel);
const newPixelModelSafe = safe(newPixelModel);
const withActionsSafe = safe(withActions);
const predictSafe = safe(predict);
const predictBackwardSafe = safe(predictBackward);
const transitionBatchSafe = safe(transitionBatch);
const latentStepSafe = safe(latentStep);
const slownessSafe = safe(slowness);
const pixelStepSafe = safe(pixelStep);
const trainSafe = safe(train);
const encodeSafe = safe(encode);
const observeSafe = safe(observe);
const heldOutSafe = safe(heldOut);
const predictionErrorSafe = safe(predictionError);
const pixelErrorSafe = safe(pixelError);
const bytesToB64Safe = safe(bytesToB64);
const toBundleSafe = safe(toBundle);
const fromBundleSafe = safe(fromBundle);
const pixelToJSONSafe = safe(pixelToJSON);
const pixelFromJSONSafe = safe(pixelFromJSON);
return { DEFAULTS, b64ToF32, worldFromJSON, standardize: standardizeSafe, clausify: clausifySafe, makeClauseEncoder: makeClauseEncoderSafe, patchify: patchifySafe, makePatchEncoder: makePatchEncoderSafe, encFwd: encFwdSafe, encBwd: encBwdSafe, encParams: encParamsSafe, buildEncoder: buildEncoderSafe, prep: prepSafe, mlpParams: mlpParamsSafe, newWorldModel: newWorldModelSafe, newPixelModel: newPixelModelSafe, withActions: withActionsSafe, predict: predictSafe, predictBackward: predictBackwardSafe, transitionBatch: transitionBatchSafe, latentStep: latentStepSafe, slowness: slownessSafe, pixelStep: pixelStepSafe, train: trainSafe, encode: encodeSafe, observe: observeSafe, heldOut: heldOutSafe, predictionError: predictionErrorSafe, pixelError: pixelErrorSafe, bytesToB64: bytesToB64Safe, toBundle: toBundleSafe, fromBundle: fromBundleSafe, pixelToJSON: pixelToJSONSafe, pixelFromJSON: pixelFromJSONSafe };
})();

// vendor/organs/world-engine/planner.mjs, inlined byte for byte (imports read the scopes above; export removed)
const WE_PLAN = (() => {
// planner.mjs — LATENT MODEL-PREDICTIVE CONTROL. To choose its next move the agent imagines: it samples whole sequences of
// actions, rolls every one forward INSIDE its world model, scores where each imagined future ends up against the goal, and
// refits its sampling distribution on the best (the Cross-Entropy Method). It takes the first action of the best plan,
// looks again, and plans again (receding horizon). The latent planner imagines in the 32-number latent space; the pixel
// planner, the baseline, has to imagine — draw — every whole frame. Same sampler, same budget, same goal.
// Pure: `be` supplies gemm; the page can run the same rollouts in one WebGPU kernel (page/rollout-gpu.js) and checks that
// it agrees with this file before trusting it.
const { mulberry32 } = WE_KERNEL;
const { mlpForward } = WE_NN;
const { step, renderImage, goalState, makeLook, N_ACTIONS } = WE_WORLD;
const { encode, observe, withActions } = WE_PRED;

const PLAN = { N: 256, H: 8, iters: 3, elites: 24, alpha: 0.75, early: 0.02 };

// THE SAMPLER'S DICE are a counter hash (PCG), not a stream: the draw for (plan key, CEM round, sequence n, step h) is the same
// number wherever it is computed, so the GPU planner (page/cem-gpu.js) and this file draw the SAME sequences and the page can
// check one against the other draw for draw. 24-bit uniforms in [0, 1), exact in f32.
const pcg = (v0) => { const v = (Math.imul(v0 >>> 0, 747796405) + 2891336453) >>> 0; const w = Math.imul(((v >>> ((v >>> 28) + 4)) ^ v) >>> 0, 277803737) >>> 0; return ((w >>> 22) ^ w) >>> 0; };
function hashU(key, it, n, h) { return (pcg((pcg((pcg((pcg(h) + n) >>> 0) + it) >>> 0) ^ key) >>> 0) >>> 8) / 16777216; }
// sampleKeyed(probs H×nA (f32), N, H, nA, key, it) → Int32Array N×H: one categorical draw per step, walked in f32 as the GPU walks it
function sampleKeyed(probs, N, H, nA, key, it) {
  const seqs = new Int32Array(N * H), f = Math.fround;
  for (let n = 0; n < N; n++) for (let h = 0; h < H; h++) {
    let u = hashU(key, it, n, h), a = 0;
    while (a < nA - 1 && u >= f(probs[h * nA + a])) { u = f(u - f(probs[h * nA + a])); a++; }
    seqs[n * H + h] = a;
  }
  return seqs;
}
// sample(probs H×nA, N, rng) → Int32Array N×H of actions, one categorical draw per step
function sample(probs, N, H, nA, rng) {
  const seqs = new Int32Array(N * H);
  for (let n = 0; n < N; n++) for (let h = 0; h < H; h++) {
    let u = rng(), a = 0;
    while (a < nA - 1 && u >= probs[h * nA + a]) { u -= probs[h * nA + a]; a++; }
    seqs[n * H + h] = a;
  }
  return seqs;
}
// refit(probs, seqs, costs) → new probs: the action frequencies of the elite sequences, smoothed into the old distribution
// Worked in f32 (alpha/E and 1 − alpha rounded once), as the GPU works it.
function refit(probs, seqs, costs, N, H, nA, elites, alpha) {
  const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => costs[a] - costs[b] || a - b).slice(0, Math.max(1, Math.min(N, elites)));
  const f = Math.fround, inv = f(alpha / order.length), keep = f(1 - alpha), out = new Float32Array(H * nA);
  for (let h = 0; h < H; h++) {
    const cnt = new Float64Array(nA);
    for (const i of order) cnt[seqs[i * H + h]] += 1;
    for (let a = 0; a < nA; a++) out[h * nA + a] = f(f(cnt[a] * inv) + f(keep * f(probs[h * nA + a])));
  }
  return { probs: out, best: order[0] };
}
function planKey(o) { if (Number.isInteger(o.key)) return o.key >>> 0; const rng = o.rng || mulberry32(o.seed || 1); return Math.floor(rng() * 4294967296) >>> 0; }
// cem(rollout, opts) → { seq, cost, probs, history }. rollout(seqs, N, H) → costs (lower is better). The plan's dice key is
// opts.key, or one draw from opts.rng / opts.seed.
async function cem(rollout, opts) {
  const o = { ...PLAN, ...(opts || {}) }, nA = N_ACTIONS, key = planKey(o);
  let probs = new Float32Array(o.H * nA).fill(1 / nA), best = { cost: Infinity, seq: new Int32Array(o.H) };
  const history = [];
  for (let it = 0; it < o.iters; it++) {
    const seqs = sampleKeyed(probs, o.N, o.H, nA, key, it), costs = await rollout(seqs, o.N, o.H);
    const r = refit(probs, seqs, costs, o.N, o.H, nA, o.elites, o.alpha);
    probs = r.probs;
    if (costs[r.best] < best.cost) best = { cost: costs[r.best], seq: seqs.slice(r.best * o.H, (r.best + 1) * o.H) };
    history.push({ iter: it, best: costs[r.best], mean: costs.reduce((a, c) => a + c, 0) / o.N });
  }
  return { seq: best.seq, cost: best.cost, probs, history };
}

// The rollouts. Every one of the N sequences is pushed through the predictor step by step, all N at once (one gemm per layer
// per step). The cost of a sequence is how close its imagined future comes to the goal, at the step it comes closest, plus a
// small charge per step so that sooner beats later.
async function residualStep(be, mlp, X, acts, N, d) {
  const f = await mlpForward(be, mlp, withActions(X, acts, N, d), N), out = new Float32Array(N * d);
  for (let i = 0; i < N * d; i++) out[i] = X[i] + f.out[i];
  return out;
}
async function rolloutCosts(be, mlp, start, goal, seqs, N, H, d, early, keep) {
  let X = new Float32Array(N * d);
  for (let n = 0; n < N; n++) X.set(start, n * d);
  const costs = new Float32Array(N).fill(Infinity), acts = new Int32Array(N), path = keep ? [] : null;
  for (let h = 0; h < H; h++) {
    for (let n = 0; n < N; n++) acts[n] = seqs[n * H + h];
    X = await residualStep(be, mlp, X, acts, N, d);
    if (path) path.push(X);
    for (let n = 0; n < N; n++) { let s = 0; for (let j = 0; j < d; j++) { const e = X[n * d + j] - goal[j]; s += e * e; } const c = s / d + early * (h + 1); if (c < costs[n]) costs[n] = c; }
  }
  return keep ? { costs, path } : costs;
}
// plan(be, model, startVec, goalVec, opts) → the CEM result over the model's own space (latent z, or pixels for the baseline)
async function plan(be, model, start, goal, opts) {
  const o = { ...PLAN, ...(opts || {}) }, d = start.length;
  // o.whole(start, goal, key): a planner that runs the WHOLE CEM itself (the page's GPU planner) — same dice, same answer shape
  if (typeof o.whole === 'function') return o.whole(start, goal, planKey(o));
  const rollout = o.rollout || ((seqs, N, H) => rolloutCosts(be, model.pred, start, goal, seqs, N, H, d, o.early, false));
  return cem(rollout, o);
}
// what the planner is given: the latent model sees z of one camera frame (and z of the goal frame); the pixel model sees the frames
async function views(be, model, m, s, goal, rng, look) {
  if (model.modality === 'pixel') return { start: renderImage(m, s, rng, look), goal: renderImage(m, goal, rng, look) };
  const a = observe(m, model, s, rng, look), b = observe(m, model, goal, rng, look), dim = a.length;
  const X = a instanceof Int32Array ? new Int32Array(2 * dim) : new Float32Array(2 * dim);
  X.set(a, 0); X.set(b, dim);
  const z = (await encode(be, model, X, 2)).z;
  return { start: z.slice(0, model.k), goal: z.slice(model.k, 2 * model.k) };
}
// One MPC episode: look, plan, take the first action, repeat, until the agent stands on the goal cell or the step budget is
// spent. One camera light for the whole episode (a video), fresh sensor noise every frame. → { success, steps, path, ms }
async function runEpisode(be, model, m, ep, opts) {
  const o = { budget: 24, ...PLAN, ...(opts || {}) }, rng = mulberry32(o.seed || 1), look = makeLook(rng);
  let s = Int16Array.from(ep.start);
  const g = goalState(ep.start, ep.gx, ep.gy), path = [[s[0], s[1]]], times = [];
  for (let t = 0; t < o.budget; t++) {
    if (s[0] === ep.gx && s[1] === ep.gy) return { success: true, steps: t, path, ms: times };
    const v = await views(be, model, m, s, g, rng, look), t0 = o.clock ? o.clock() : 0;
    const r = await plan(be, model, v.start, v.goal, { ...o, rng });
    if (o.clock) times.push(o.clock() - t0);
    s = step(m, s, r.seq[0]);
    path.push([s[0], s[1]]);
  }
  return { success: s[0] === ep.gx && s[1] === ep.gy, steps: o.budget, path, ms: times };
}

// ---- seeing what it imagines: a linear read-out from latent z to the agent's (x, y), fitted by ridge regression ------------
// Used only to DRAW the imagined futures on the grid; the planner never reads it.
function fitProbe(Z, targets, n, k, lambda) {
  const d = k + 1, A = Array.from({ length: d }, () => new Float64Array(d)), Bm = Array.from({ length: d }, () => new Float64Array(2));
  for (let i = 0; i < n; i++) {
    const r = [...Z.subarray(i * k, (i + 1) * k), 1];
    for (let a = 0; a < d; a++) { for (let b = 0; b < d; b++) A[a][b] += r[a] * r[b]; Bm[a][0] += r[a] * targets[2 * i]; Bm[a][1] += r[a] * targets[2 * i + 1]; }
  }
  for (let a = 0; a < k; a++) A[a][a] += lambda;
  for (let c = 0; c < d; c++) {                                   // Gauss–Jordan with partial pivoting
    let p = c; for (let r = c + 1; r < d; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [Bm[c], Bm[p]] = [Bm[p], Bm[c]];
    const v = A[c][c]; if (Math.abs(v) < 1e-12) return null;
    for (let j = 0; j < d; j++) A[c][j] /= v; Bm[c][0] /= v; Bm[c][1] /= v;
    for (let r = 0; r < d; r++) if (r !== c) { const f = A[r][c]; if (f === 0) continue; for (let j = 0; j < d; j++) A[r][j] -= f * A[c][j]; Bm[r][0] -= f * Bm[c][0]; Bm[r][1] -= f * Bm[c][1]; }
  }
  return { k, W: Float32Array.from(Bm.flatMap((r) => [r[0], r[1]])) };
}
function readProbe(p, z) { const k = p.k; let x = p.W[2 * k], y = p.W[2 * k + 1]; for (let j = 0; j < k; j++) { x += z[j] * p.W[2 * j]; y += z[j] * p.W[2 * j + 1]; } return [x, y]; }

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const sampleSafe = safe(sample);
const sampleKeyedSafe = safe(sampleKeyed);
const hashUSafe = safe(hashU);
const planKeySafe = safe(planKey);
const refitSafe = safe(refit);
const cemSafe = safe(cem);
const residualStepSafe = safe(residualStep);
const rolloutCostsSafe = safe(rolloutCosts);
const planSafe = safe(plan);
const viewsSafe = safe(views);
const runEpisodeSafe = safe(runEpisode);
const fitProbeSafe = safe(fitProbe);
const readProbeSafe = safe(readProbe);
return { PLAN, sample: sampleSafe, sampleKeyed: sampleKeyedSafe, hashU: hashUSafe, planKey: planKeySafe, refit: refitSafe, cem: cemSafe, residualStep: residualStepSafe, rolloutCosts: rolloutCostsSafe, plan: planSafe, views: viewsSafe, runEpisode: runEpisodeSafe, fitProbe: fitProbeSafe, readProbe: readProbeSafe };
})();

// vendor/organs/platonic-stitch/kernel.mjs, inlined byte for byte (imports read the scopes above; export removed)
const PS_KERNEL = (() => {
// platonic-stitch kernel — the pure math of the rotation-stitch. No DOM, no network, no model: arrays in, numbers out.
// The live page inlines THIS file byte-for-byte (scripts/build.mjs + test/page.test.mjs prove it), so the code the
// mutation gate attacks is the code that runs in your browser. Never throws on garbage input: bad input → safe value.
//
// Idea (Balestriero & LeCun, 2026): two encoders trained separately on genuine "good views" of the same scenes agree
// up to ONE rotation. So: centre + PCA each encoder's space on its own unlabeled texts, then learn ONE orthogonal map
// from a handful of anchor pairs (orthogonal Procrustes) and use it to carry encoder B's vectors into encoder A's space.

// A power of two on purpose: exact in floating point, so a vector of norm exactly EPS can be built (and tested) exactly.
const EPS = 2 ** -40;
const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
const vecOk = (v) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length > 0 && Array.prototype.every.call(v, isNum);
const matOk = (M) => Array.isArray(M) && M.length > 0 && M.every(vecOk) && M.every((r) => r.length === M[0].length);
const sameShape = (A, B) => matOk(A) && matOk(B) && A.length === B.length && A[0].length === B[0].length;

function dot(a, b) {
  if (!vecOk(a) || !vecOk(b) || a.length !== b.length) return 0;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
function norm(a) { return Math.sqrt(dot(a, a)); }
function normalize(a) {
  if (!vecOk(a)) return [];
  const n = norm(a);
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = n < EPS ? 0 : a[i] / n;
  return out;
}
function cosine(a, b) {
  const na = norm(a), nb = norm(b);
  if (na < EPS || nb < EPS) return 0;
  return dot(a, b) / (na * nb);
}

function transpose(M) {
  if (!matOk(M)) return [];
  const r = M.length, c = M[0].length, T = [];
  for (let j = 0; j < c; j++) { const row = new Array(r); for (let i = 0; i < r; i++) row[i] = M[i][j]; T.push(row); }
  return T;
}
function matmul(A, B) {
  if (!matOk(A) || !matOk(B) || A[0].length !== B.length) return [];
  const n = A.length, m = B[0].length, p = B.length, C = [];
  for (let i = 0; i < n; i++) {
    const row = new Array(m).fill(0);
    for (let k = 0; k < p; k++) { const a = A[i][k]; if (a === 0) continue; const Bk = B[k]; for (let j = 0; j < m; j++) row[j] += a * Bk[j]; }
    C.push(row);
  }
  return C;
}
function identity(k) {
  const n = Number.isInteger(k) && k >= 1 && k <= 512 ? k : 0;
  const I = [];
  for (let i = 0; i < n; i++) { const r = new Array(n).fill(0); r[i] = 1; I.push(r); }
  return I;
}
function colMean(X) {
  if (!matOk(X)) return [];
  const d = X[0].length, mu = new Array(d).fill(0);
  for (const r of X) for (let j = 0; j < d; j++) mu[j] += r[j];
  for (let j = 0; j < d; j++) mu[j] /= X.length;
  return mu;
}
function subRow(X, mu) {
  if (!matOk(X) || !vecOk(mu) || mu.length !== X[0].length) return [];
  return X.map((r) => r.map((v, j) => v - mu[j]));
}

// Symmetric eigendecomposition by cyclic Jacobi. S: n×n symmetric. Returns eigenvalues descending + eigenvectors as ROWS.
function symEig(S, maxSweeps = 60) {
  if (!matOk(S) || S.length !== S[0].length || S.length > 512) return { values: [], vectors: [], sweeps: 0 };
  const n = S.length;
  const A = S.map((r) => Array.from(r));
  const V = identity(n);
  let sweeps = 0;
  for (; sweeps < maxSweeps; sweeps++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j][j] - A[i][i]);
  return { values: order.map((i) => A[i][i]), vectors: order.map((i) => V.map((row) => row[i])), sweeps };
}

// PCA fitted on UNLABELED rows (no pairing used). Gram trick: eigen of the n×n Gram matrix, so d=384 costs nothing.
// Returns { mean, components (k×d, orthonormal rows), variance }.
function pcaFit(X, k) {
  if (!matOk(X) || !Number.isInteger(k) || k < 1) return { mean: [], components: [], variance: [] };
  const n = X.length, d = X[0].length;
  const mean = colMean(X), Xc = subRow(X, mean);
  const kk = Math.min(k, n - 1, d);
  if (kk < 1) return { mean, components: [], variance: [] };
  const G = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (j < i ? 0 : dot(Xc[i], Xc[j]))));
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) G[i][j] = G[j][i];
  const { values, vectors } = symEig(G);
  const components = [], variance = [];
  for (let r = 0; r < kk; r++) {
    if (!(values[r] > EPS)) break;
    const comp = new Array(d).fill(0);
    for (let i = 0; i < n; i++) { const w = vectors[r][i]; for (let j = 0; j < d; j++) comp[j] += w * Xc[i][j]; }
    components.push(normalize(comp));
    variance.push(values[r] / n);
  }
  return { mean, components, variance };
}
function pcaProject(p, X) {
  if (!p || !matOk(X) || !matOk(p.components) || !vecOk(p.mean) || p.mean.length !== X[0].length || p.components[0].length !== X[0].length) return [];
  return X.map((r) => p.components.map((c) => { let s = 0; for (let j = 0; j < c.length; j++) s += c[j] * (r[j] - p.mean[j]); return s; }));
}

// Orthogonal Procrustes. X (n×k, source = encoder B), Y (n×k, target = encoder A). Finds the orthogonal Q minimising
// ||X Q − Y||_F: SVD of M = XᵀY = U Σ Vᵀ, Q = U Vᵀ. With fewer anchors than dimensions M is rank-deficient; we then
// return the partial isometry Σ uᵢvᵢᵀ over the directions the anchors actually reveal (rank r ≤ n) — Q is exactly
// orthogonal on that span and zero elsewhere. We never invent directions we have no evidence for.
function procrustes(X, Y, rankTol = 1e-6) {
  if (!sameShape(X, Y)) return { Q: [], rank: 0 };
  const k = X[0].length;
  const M = matmul(transpose(X), Y);
  const MtM = matmul(transpose(M), M);
  const { values, vectors } = symEig(MtM);
  const smax = Math.sqrt(Math.max(values[0] || 0, 0));
  const Q = Array.from({ length: k }, () => new Array(k).fill(0));
  let rank = 0;
  for (let r = 0; r < k; r++) {
    const s = Math.sqrt(Math.max(values[r] || 0, 0));
    if (!(s > rankTol * Math.max(smax, 1e-300)) || s < 1e-12) break;
    const v = vectors[r];
    const u = new Array(k).fill(0);
    for (let i = 0; i < k; i++) { let a = 0; for (let j = 0; j < k; j++) a += M[i][j] * v[j]; u[i] = a / s; }
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) Q[i][j] += u[i] * v[j];
    rank++;
  }
  return { Q, rank };
}
function applyRotation(X, Q) { return matmul(X, Q); }

// Rotation-invariant structural similarity of two point clouds (same n rows, paired). Linear CKA ∈ [0,1].
function linearCKA(X, Y) {
  // no guard: subRow/matmul return [] on bad or mismatched input, so num = 0 or den = 0 and the answer is 0
  const Xc = subRow(X, colMean(X)), Yc = subRow(Y, colMean(Y));
  const fro2 = (M) => { let s = 0; for (const r of M) for (const v of r) s += v * v; return s; };
  const num = fro2(matmul(transpose(Yc), Xc));
  const den = Math.sqrt(fro2(matmul(transpose(Xc), Xc)) * fro2(matmul(transpose(Yc), Yc)));
  return den < EPS ? 0 : num / den;
}

// Retrieval score of Q-vectors (queries, n×k) against T-vectors (targets, n×k): query i's true target is row i.
function retrievalScore(Qv, T) {
  const z = { top1: 0, top5: 0, mrr: 0, matchCos: 0, randCos: 0, margin: 0, n: 0 };
  if (!sameShape(Qv, T)) return z;
  const n = Qv.length, Qn = Qv.map(normalize), Tn = T.map(normalize);
  let t1 = 0, t5 = 0, rr = 0, mc = 0, rc = 0, rcN = 0;
  for (let i = 0; i < n; i++) {
    const sims = Tn.map((t) => dot(Qn[i], t));
    const own = sims[i];
    let rank = 1;
    for (let j = 0; j < n; j++) if (j !== i && sims[j] > own) rank++;
    if (rank === 1) t1++;
    if (rank <= 5) t5++;
    rr += 1 / rank;
    mc += own;
    for (let j = 0; j < n; j++) if (j !== i) { rc += sims[j]; rcN++; }
  }
  const matchCos = mc / n, randCos = rcN ? rc / rcN : 0;
  return { top1: t1 / n, top5: t5 / n, mrr: rr / n, matchCos, randCos, margin: matchCos - randCos, n };
}

function nearest(query, targets, topK = 5) {
  if (!vecOk(query) || !matOk(targets) || targets[0].length !== query.length || !Number.isInteger(topK) || topK < 1) return [];
  const q = normalize(query);
  return targets.map((t, i) => ({ i, score: dot(q, normalize(t)) })).sort((a, b) => b.score - a.score || a.i - b.i).slice(0, topK);
}

// ---- the stitch: PCA each space on its own unlabeled rows, then ONE rotation from anchor pairs --------------------
// makeSpace: the part that needs NO pairs at all — each encoder's own centre + principal axes from its own unlabeled rows.
function makeSpace(o) {
  const { poolA, poolB, k } = o && typeof o === 'object' ? o : {};
  const bad = { ok: false, k: 0, pcaA: null, pcaB: null };
  const pcaA = pcaFit(poolA, k), pcaB = pcaFit(poolB, k);
  const kk = Math.min(pcaA.components.length, pcaB.components.length);
  if (kk < 1) return bad;
  const cut = (P) => ({ mean: P.mean, components: P.components.slice(0, kk), variance: P.variance.slice(0, kk) });
  return { ok: true, k: kk, pcaA: cut(pcaA), pcaB: cut(pcaB) };
}
// fitRotation: the part that needs the pairs — ONE orthogonal Q from anchor pairs (rows of A and B raw embeddings).
function fitRotation(space, anchorsA, anchorsB) {
  const bad = { ok: false, k: 0, rank: 0, Q: [], pcaA: null, pcaB: null };
  if (!space || !space.ok) return bad;
  const { Q, rank } = procrustes(pcaProject(space.pcaB, anchorsB), pcaProject(space.pcaA, anchorsA));   // bad/mismatched anchors → Q = []
  if (!Q.length) return bad;
  return { ok: true, k: space.k, rank, Q, pcaA: space.pcaA, pcaB: space.pcaB };
}
function fitStitch(o) { const { poolA, poolB, anchorsA, anchorsB, k } = o && typeof o === 'object' ? o : {}; return fitRotation(makeSpace({ poolA, poolB, k }), anchorsA, anchorsB); }
const toA = (m, rowsA) => (m && m.ok ? pcaProject(m.pcaA, rowsA) : []);
const toBrotated = (m, rowsB) => (m && m.ok ? applyRotation(pcaProject(m.pcaB, rowsB), m.Q) : []);
const toBunrotated = (m, rowsB) => (m && m.ok ? pcaProject(m.pcaB, rowsB) : []);

// alignment before/after on held-out paired rows (testA[i] and testB[i] are two views of scene i).
function alignReport(m, testA, testB) {
  const z = { before: retrievalScore([], []), after: retrievalScore([], []), cka: 0 };
  if (!m || !m.ok) return z;
  const tA = toA(m, testA), bU = toBunrotated(m, testB), bR = toBrotated(m, testB);
  return { before: retrievalScore(bU, tA), after: retrievalScore(bR, tA), cka: linearCKA(bU, tA) };
}

// ---- views -------------------------------------------------------------------------------------------------
function mulberry32(seed) {
  let a = (Number.isFinite(seed) ? seed : 1) >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function sampleIdx(n, m, rng) {
  if (!Number.isInteger(n) || n > 1e6 || !Number.isInteger(m) || m < 0 || typeof rng !== 'function') return [];
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  return idx.slice(0, Math.min(m, n));
}
// BAD view #1 — prefix → continuation of ONE text (what next-token prediction does: parts of a single document).
function splitView(text) {
  const w = typeof text === 'string' ? text.trim().split(/\s+/).filter(Boolean) : [];
  if (w.length < 2) return [w.join(' '), w.join(' ')];
  const h = Math.ceil(w.length / 2);
  return [w.slice(0, h).join(' '), w.slice(h).join(' ')];
}
// BAD view #2 — a corruption of the SAME single observation (word dropout + local shuffle): not a second observation.
function corruptView(text, rng) {
  const w = typeof text === 'string' ? text.trim().split(/\s+/).filter(Boolean) : [];
  if (w.length < 2 || typeof rng !== 'function') return w.join(' ');
  const keep = w.filter(() => rng() > 0.4);
  const out = keep.length >= 2 ? keep : w.slice(0, 2);
  for (let i = out.length - 1; i > 0; i--) { const j = Math.max(0, i - 1 - Math.floor(rng() * 2)); [out[i], out[j]] = [out[j], out[i]]; }
  return out.join(' ');
}

// The curve: for each anchor count n, average over `reps` random draws of n scenes from the pool.
// data = { poolA, poolB, testA, testB, anchorsByMode: { good:{A,B}, split:{A,B}, corrupt:{A,B} } }  (rows indexed by pool scene)
function curve(data, counts, opts) {
  const o = opts && typeof opts === 'object' ? opts : {};
  const k = o.k === undefined ? 24 : o.k, reps = o.reps === undefined ? 8 : o.reps, seed = o.seed === undefined ? 7 : o.seed;
  const modes = Array.isArray(o.modes) ? o.modes : ['good', 'split', 'corrupt'];
  const out = {};
  if (!data || !Array.isArray(counts)) return out;
  const space = makeSpace({ poolA: data.poolA, poolB: data.poolB, k });
  const tA = toA(space, data.testA), tB = pcaProject(space.pcaB, data.testB);
  if (!space.ok || !tA.length || !tB.length) return out;
  for (const mode of modes) {
    const a = data.anchorsByMode && data.anchorsByMode[mode];
    const pa = a ? pcaProject(space.pcaA, a.A) : [], pb = a ? pcaProject(space.pcaB, a.B) : [];
    if (!pa.length || pa.length !== pb.length) continue;
    out[mode] = counts.map((n) => {
      const vals = [];
      for (let r = 0; r < Math.max(1, reps); r++) {
        const rng = mulberry32(seed * 1000 + r * 31 + n);
        const idx = sampleIdx(pa.length, n, rng);
        if (!idx.length) continue;
        const { Q } = procrustes(idx.map((i) => pb[i]), idx.map((i) => pa[i]));
        vals.push(retrievalScore(applyRotation(tB, Q), tA));
      }
      const mean = (f) => vals.length ? vals.reduce((s, v) => s + f(v), 0) / vals.length : 0;
      const sd = (f) => { if (vals.length < 2) return 0; const mu = mean(f); return Math.sqrt(vals.reduce((s, v) => s + (f(v) - mu) ** 2, 0) / (vals.length - 1)); };
      return { n, top1: mean((v) => v.top1), top1sd: sd((v) => v.top1), mrr: mean((v) => v.mrr), margin: mean((v) => v.margin), reps: vals.length };
    });
  }
  return out;
}
// Smallest anchor count whose mean top-1 reaches `level` (null if the curve never gets there).
function anchorsToReach(points, level) {
  if (!Array.isArray(points) || !isNum(level)) return null;
  const hit = points.filter((p) => p && isNum(p.n) && isNum(p.top1) && p.top1 >= level).sort((a, b) => a.n - b.n)[0];
  return hit ? hit.n : null;
}
return { dot, norm, normalize, cosine, transpose, matmul, identity, colMean, subRow, symEig, pcaFit, pcaProject, procrustes, applyRotation, linearCKA, retrievalScore, nearest, makeSpace, fitRotation, fitStitch, toA, toBrotated, toBunrotated, alignReport, mulberry32, sampleIdx, splitView, corruptView, curve, anchorsToReach };
})();

// vendor/organs/platonic-stitch/world.mjs, inlined byte for byte (imports read the scopes above; export removed)
const PS_WORLD = (() => {
// world.mjs — the procedural WORLD the JEPAs are trained on: finite scene states z, rendered two ways (a 16×16 RGB image and a
// text caption), each rendering carrying a NUISANCE of its own modality (camera shift, jitter, hue, background, noise for images;
// words, clause order, filler for captions) drawn independently of the state. This is the finite world of Balestriero & LeCun
// (arXiv 2610.39302, Section 2.3): every state has many observations, so "two observations of one scene" is well defined.
// Pure: seeded rng in, arrays out; no DOM, no canvas (the page paints the very same pixel arrays).
const { mulberry32, sampleIdx } = PS_KERNEL;

const SHAPES = ['circle', 'square', 'triangle', 'cross', 'diamond', 'ring'];
const COLOURS = ['red', 'green', 'blue', 'yellow', 'purple'];
const REL = ['horizontal', 'vertical'];
const N_TYPES = SHAPES.length * COLOURS.length;          // 30 object types
const N_STATES = 2 * N_TYPES * N_TYPES;                  // orientation × first object × second object = 1800
const IMG = 16;
const IMG_DIM = IMG * IMG * 3;
const MAX_LEN = 20;

const BASE_RGB = [[1, 0.1, 0.1], [0.1, 0.8, 0.15], [0.15, 0.25, 1], [1, 0.9, 0.1], [0.7, 0.1, 0.85]];

// ---- states -------------------------------------------------------------------------------------------------------
function stateOf(orient, t1, t2) { return (orient * N_TYPES + t1) * N_TYPES + t2; }
function decodeState(s) {
  const v = Number.isInteger(s) && s >= 0 && s < N_STATES ? s : 0;
  const t2 = v % N_TYPES, r = (v - t2) / N_TYPES, t1 = r % N_TYPES, orient = (r - t1) / N_TYPES;
  return { orient, a: { shape: Math.floor(t1 / COLOURS.length), colour: t1 % COLOURS.length }, b: { shape: Math.floor(t2 / COLOURS.length), colour: t2 % COLOURS.length } };
}
// Deterministic split of the 1800 states into train / val / test by a seed: the test states are NEVER trained on.
function splitStates(seed, nVal = 300, nTest = 300) {
  const idx = sampleIdx(N_STATES, N_STATES, mulberry32(seed));
  return { test: idx.slice(0, nTest), val: idx.slice(nTest, nTest + nVal), train: idx.slice(nTest + nVal) };
}
function attributes(s) { const d = decodeState(s); return [d.orient, d.a.shape, d.a.colour, d.b.shape, d.b.colour]; }

// ---- images -------------------------------------------------------------------------------------------------------
function shapeContains(shape, dx, dy, r) {
  const ax = Math.abs(dx), ay = Math.abs(dy);
  switch (shape) {
    case 0: return dx * dx + dy * dy <= r * r;                                  // circle
    case 1: return ax <= r * 0.85 && ay <= r * 0.85;                            // square
    case 2: return dy >= -r && dy <= r && ax <= (dy + r) * 0.5;                 // triangle (apex up)
    case 3: return (ax <= r * 0.3 && ay <= r) || (ay <= r * 0.3 && ax <= r);    // cross
    case 4: return ax + ay <= r * 1.1;                                          // diamond
    default: { const d2 = dx * dx + dy * dy; return d2 <= r * r && d2 >= (r * 0.55) * (r * 0.55); } // ring
  }
}
// One render of state s with its own nuisance: global camera shift, object size, hue drift, background level, noise.
function renderImage(s, rng) {
  const d = decodeState(s), bg = 0.05 + 0.3 * rng(), shiftX = Math.floor(rng() * 3) - 1, shiftY = Math.floor(rng() * 3) - 1;
  const spots = d.orient === 0 ? [[4, 8, d.a], [11, 8, d.b]] : [[8, 4, d.a], [8, 11, d.b]];
  const objs = spots.map(([cx0, cy0, o]) => ({ cx: cx0 + shiftX, cy: cy0 + shiftY, r: 3.3 + 0.7 * rng(), shape: o.shape, col: BASE_RGB[o.colour].map((v) => Math.min(1, Math.max(0, v + (rng() - 0.5) * 0.16))) }));
  const px = new Float32Array(IMG_DIM).fill(bg);
  px.forEach((_, i) => {
    const p = Math.floor(i / 3), x = p % IMG, y = Math.floor(p / IMG);
    for (const o of objs) if (shapeContains(o.shape, x - o.cx, y - o.cy, o.r)) px[i] = o.col[i % 3];
  });
  return px.map((v) => Math.min(1, Math.max(0, v + gauss(rng) * 0.02)));
}
function gauss(rng) { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }
// BAD image view: a corruption of ONE render (shift, cutout, noise). Two such corruptions share the render's whole nuisance.
function corruptImage(px, rng) {
  if (!px || px.length !== IMG_DIM) return new Float32Array(IMG_DIM);
  const mean = px.reduce((a, v) => a + v, 0) / IMG_DIM, dx = Math.floor(rng() * 5) - 2, dy = Math.floor(rng() * 5) - 2;
  const cut = rng() < 0.5 ? { x: Math.floor(rng() * (IMG - 4)), y: Math.floor(rng() * (IMG - 4)) } : null;
  const moved = Float32Array.from({ length: IMG_DIM }, (_, i) => {
    const p = Math.floor(i / 3), x = p % IMG, y = Math.floor(p / IMG), sx = x - dx, sy = y - dy;
    if (cut && x >= cut.x && x < cut.x + 5 && y >= cut.y && y < cut.y + 5) return mean;
    return sx >= 0 && sx < IMG && sy >= 0 && sy < IMG ? px[(sy * IMG + sx) * 3 + (i % 3)] : mean;
  });
  return moved.map((v) => Math.min(1, Math.max(0, v + gauss(rng) * 0.02)));
}

// ---- captions -----------------------------------------------------------------------------------------------------
const SHAPE_WORDS = [['circle', 'disc', 'round'], ['square', 'box', 'block'], ['triangle', 'wedge', 'pyramid'], ['cross', 'plus', 'crossbar'], ['diamond', 'rhombus', 'lozenge'], ['ring', 'loop', 'band']];
const COLOUR_WORDS = [['red', 'crimson', 'scarlet'], ['green', 'emerald', 'lime'], ['blue', 'azure', 'navy'], ['yellow', 'golden', 'amber'], ['purple', 'violet', 'plum']];
const LEFT = [['left', 'of'], ['to', 'the', 'left', 'of'], ['beside', 'on', 'the', 'left', 'of']];
const RIGHT = [['right', 'of'], ['to', 'the', 'right', 'of'], ['beside', 'on', 'the', 'right', 'of']];
const ABOVE = [['above'], ['over'], ['on', 'top', 'of']];
const BELOW = [['below'], ['under'], ['beneath']];
const OPENERS = [[], ['in', 'the', 'picture'], ['here'], ['in', 'the', 'scene']];
const VERBS = ['is', 'sits', 'lies'];
const SPECIAL = ['[PAD]', '[EOS]', '[M]'];
const WORDS = new Set(['the', 'is', 'to', 'on', 'of', 'in']);
for (const g of [...SHAPE_WORDS, ...COLOUR_WORDS, LEFT, RIGHT, ABOVE, BELOW, OPENERS]) for (const w of g.flat ? g.flat() : g) WORDS.add(w);
for (const v of VERBS) WORDS.add(v);
const VOCAB = [...SPECIAL, ...[...WORDS].sort()];
const V = VOCAB.length;
const ID = new Map(VOCAB.map((w, i) => [w, i]));
const PAD = 0, EOS = 1, MASK = 2;
const pick = (arr, rng) => arr[Math.floor(rng() * arr.length)];
// One caption of state s, with its own phrasing nuisance (synonyms, clause order — the pair can be said either way round —, opener, verb).
function captionTokens(s, rng) {
  const d = decodeState(s);
  let first = d.a, second = d.b;
  const horiz = d.orient === 0;
  let rel = horiz ? pick(LEFT, rng) : pick(ABOVE, rng);
  if (rng() < 0.5) { [first, second] = [second, first]; rel = horiz ? pick(RIGHT, rng) : pick(BELOW, rng); }   // "B is right of A" says the same thing
  const obj = (o) => ['the', pick(COLOUR_WORDS[o.colour], rng), pick(SHAPE_WORDS[o.shape], rng)];
  const words = [...pick(OPENERS, rng), ...obj(first), pick(VERBS, rng), ...rel, ...obj(second)];
  const ids = [...words.map((w) => ID.get(w)), EOS];
  return Int32Array.from({ length: MAX_LEN }, (_, i) => ids[i] ?? PAD);
}
function decodeTokens(ids) {
  if (!ids || typeof ids.length !== 'number') return '';
  const out = [];
  for (const id of Array.from(ids)) { const w = VOCAB[id]; if (w === undefined || id === PAD) continue; if (id === EOS) break; out.push(w); }
  return out.join(' ');
}
function captionLength(ids) { let n = 0; while (n < ids.length && ids[n] !== EOS && ids[n] !== PAD) n++; return n; }
// A token row of MAX_LEN: ids from `from` up to `to`, then [EOS], then [PAD].
const row = (ids, from, to) => Int32Array.from({ length: MAX_LEN }, (_, i) => (from + i < to ? ids[from + i] : from + i === to ? EOS : PAD));
// BAD text view 1: a corruption of ONE caption — a random contiguous span kept, ~15 % of the kept tokens masked.
function maskedSpan(ids, rng) {
  const n = captionLength(ids);
  if (n < 2) return row(ids, 0, n);
  const len = Math.max(Math.min(6, n), Math.ceil(n * (0.6 + 0.4 * rng()))), start = Math.floor(rng() * (n - len + 1));
  return Int32Array.from({ length: MAX_LEN }, (_, i) => (i < len ? (rng() < 0.15 ? MASK : ids[start + i]) : i === len ? EOS : PAD));
}
// BAD text view 2 (next-token style): a prefix and its continuation, both within one caption.
function prefixContinuation(ids, rng) {
  const n = captionLength(ids), cut = Math.min(n - 1, Math.max(1, 2 + Math.floor(rng() * Math.max(1, n - 3))));
  return [row(ids, 0, cut), row(ids, cut, n)];
}
// The prefix a causal model sees before predicting token t (everything after t is [PAD]).
function prefixOf(ids, t) { return Int32Array.from({ length: MAX_LEN }, (_, i) => (i < t ? ids[i] ?? PAD : PAD)); }

// ---- own-data text (the product path): tokenise a user's descriptions with a vocabulary built from their own corpus ------
function tokenizeWords(text) { return typeof text === 'string' ? (text.toLowerCase().match(/[a-z0-9']+/g) || []) : []; }
function buildVocab(texts, maxWords = 400) {
  const count = new Map();
  for (const t of Array.isArray(texts) ? texts : []) for (const w of tokenizeWords(t)) count.set(w, (count.get(w) || 0) + 1);
  const words = [...count.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, maxWords).map((e) => e[0]);
  return [...SPECIAL, ...words];
}
function encodeText(text, vocab, maxLen = MAX_LEN) {
  const map = new Map((Array.isArray(vocab) ? vocab : []).map((w, i) => [w, i])), out = new Int32Array(maxLen).fill(PAD);
  const ws = tokenizeWords(text).slice(0, maxLen - 1);
  ws.forEach((w, i) => { out[i] = map.has(w) ? map.get(w) : MASK; });          // unknown word → [M]
  out[ws.length] = EOS;
  return out;
}

// Read a caption back into the state it describes (or -1). Used to check that every caption really names its scene, and by the page
// to score a retrieved caption against the scene it was retrieved for.
function parseCaption(ids) {
  const words = decodeTokens(ids).split(' ');
  const colourOf = new Map(), shapeOf = new Map();
  COLOUR_WORDS.forEach((g, i) => g.forEach((w) => colourOf.set(w, i)));
  SHAPE_WORDS.forEach((g, i) => g.forEach((w) => shapeOf.set(w, i)));
  const objs = []; let rel = null;
  words.forEach((w, i) => {
    if (colourOf.has(w) && shapeOf.has(words[i + 1])) objs.push({ colour: colourOf.get(w), shape: shapeOf.get(words[i + 1]) });
    else if (w === 'left') rel = 'LEFT'; else if (w === 'right') rel = 'RIGHT';
    else if (w === 'above' || w === 'over' || w === 'top') rel = 'ABOVE'; else if (w === 'below' || w === 'under' || w === 'beneath') rel = 'BELOW';
  });
  if (objs.length !== 2 || !rel) return -1;
  const swap = rel === 'RIGHT' || rel === 'BELOW', [x, y] = swap ? [objs[1], objs[0]] : objs;
  const t = (o) => o.shape * COLOURS.length + o.colour;
  return stateOf(rel === 'LEFT' || rel === 'RIGHT' ? 0 : 1, t(x), t(y));
}

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const captionLengthSafe = safe(captionLength);
const captionTokensSafe = safe(captionTokens);
const gaussSafe = safe(gauss);
const maskedSpanSafe = safe(maskedSpan);
const prefixContinuationSafe = safe(prefixContinuation);
const renderImageSafe = safe(renderImage);
const stateOfSafe = safe(stateOf);
return { SHAPES, COLOURS, REL, N_TYPES, N_STATES, IMG, IMG_DIM, MAX_LEN, decodeState, splitStates, attributes, shapeContains, corruptImage, SPECIAL, VOCAB, V, PAD, decodeTokens, prefixOf, tokenizeWords, buildVocab, encodeText, parseCaption, captionLength: captionLengthSafe, captionTokens: captionTokensSafe, gauss: gaussSafe, maskedSpan: maskedSpanSafe, prefixContinuation: prefixContinuationSafe, renderImage: renderImageSafe, stateOf: stateOfSafe };
})();

// vendor/organs/platonic-stitch/align.mjs, inlined byte for byte (imports read the scopes above; export removed)
const PS_ALIGN = (() => {
// align.mjs — how aligned are two separately trained encoders? Measured the way Balestriero & LeCun (arXiv 2610.39302) measure it:
//  · mutual k-NN (Huh et al.): overlap of each item's k nearest neighbours in the two spaces — fits nothing, needs no rotation;
//  · ONE orthogonal rotation fitted on validation pairs (Procrustes), then retrieval R@1/R@5 on held-out test pairs;
//  · the Procrustes residual of whitened embeddings, E‖Q a − b‖² / (2k): 0 = identical up to one rotation, 1 = unrelated (their Theorem 3 scale).
// plus the two showcases that follow from "one rotation": a retrieval captioner and a pair-free rotation.
const { dot, normalize, subRow, colMean, matmul, transpose, pcaFit, pcaProject, procrustes, retrievalScore, symEig } = PS_KERNEL;
const { attributes } = PS_WORLD;

// squared distance; index of the smallest (sign −1) or largest (sign +1) finite value, the first winning a tie, 0 when none is finite
const sqDist = (a, b) => a.reduce((s, v, t) => s + (v - b[t]) ** 2, 0);
const argBest = (xs, sign) => { const f = xs.filter(Number.isFinite); return Math.max(0, xs.indexOf(f.length ? (sign < 0 ? Math.min(...f) : Math.max(...f)) : NaN)); };
const len = (x) => (x && typeof x.length === 'number' ? x.length : -1);
const rows = (flat, n, d) => Array.from({ length: n }, (_, i) => Array.from(flat.subarray ? flat.subarray(i * d, (i + 1) * d) : flat.slice(i * d, (i + 1) * d)));

// k nearest neighbours (cosine), excluding the item itself; returns an array of index arrays.
function knnSets(X, k) {
  const out = [];
  if (!Array.isArray(X) || !(X.length > 1) || !Number.isInteger(k) || k < 1) return out;
  const U = X.map(normalize);
  U.forEach((u, i) => {
    const sims = U.map((v, j) => [dot(u, v), j]).filter((s) => s[1] !== i);
    sims.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    out.push(sims.slice(0, k).map((s) => s[1]));
  });
  return out;
}
function mutualKNN(A, B, k = 10) {
  if (!Array.isArray(A) || !Array.isArray(B) || A.length !== B.length || A.length < 2) return 0;
  const a = knnSets(A, k), b = knnSets(B, k);
  if (!a.length) return 0;
  let tot = 0;
  for (let i = 0; i < a.length; i++) { const s = new Set(b[i]); let c = 0; for (const j of a[i]) if (s.has(j)) c++; tot += c / a[i].length; }
  return tot / a.length;
}
// PCA-whiten to k dims using statistics of the FIT rows: centred, projected, each axis scaled to unit variance.
// PCA through the d×d covariance when there are more rows than dimensions. kernel.pcaFit takes the n×n Gram route, the smaller problem only
// while n is below d (a few anchors on wide sentence encoders); with 300 rows of 64 features that is a 300×300 eigenproblem, seconds per fit
// instead of milliseconds. Anything else (wide data, ragged rows, non-finite numbers, a bad k) goes to pcaFit unchanged.
function covPca(X, k) {
  const n = Array.isArray(X) && Array.isArray(X[0]) ? X.length : 0, d = n ? X[0].length : 0;
  if (!(n > d) || !Number.isInteger(k) || !(k > 0)) return pcaFit(X, k);
  const mean = colMean(X), Xc = subRow(X, mean), { values, vectors } = symEig(matmul(transpose(Xc), Xc)), keep = values.slice(0, k).filter((v) => v > 2 ** -40);
  return { mean, components: keep.map((_, r) => normalize(vectors[r])), variance: keep.map((v) => v / n) };
}
function whitener(X, k) {
  const p = covPca(X, k), sd = p.variance.map((v) => Math.sqrt(v));
  return { pca: p, sd, apply: (Y) => pcaProject(p, Y).map((r) => r.map((v, j) => v / sd[j])) };
}
// Fit whitening + ONE rotation on (fitA, fitB) pairs, evaluate on (testA, testB). Inputs are flat Float32Arrays n×dA / n×dB.
function rotationReport(fitA, fitB, testA, testB, dA, dB, k = 32) {
  const z = { k: 0, residualFit: 1, residual: 1, r1: 0, r5: 0, mrr: 0, mutual: 0, Q: [] };
  const nF = len(fitA) / dA, nT = len(testA) / dA;
  if (!(nF > 1 && nT > 1) || len(fitB) / dB !== nF || len(testB) / dB !== nT) return z;
  const FA = rows(fitA, nF, dA), FB = rows(fitB, nF, dB), TA = rows(testA, nT, dA), TB = rows(testB, nT, dB);
  const wa = whitener(FA, k), wb = whitener(FB, k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return z;
  const cut = (w, Y) => w.apply(Y).map((r) => r.slice(0, kk));
  const fa = cut(wa, FA), fb = cut(wb, FB), ta = cut(wa, TA), tb = cut(wb, TB);
  const { Q } = procrustes(fb, fa);                                  // B → A
  if (!Q.length) return z;
  const res = (X, Y) => { const R = matmul(X, Q); let s = 0; for (let i = 0; i < R.length; i++) for (let j = 0; j < kk; j++) s += (R[i][j] - Y[i][j]) ** 2; return s / R.length / (2 * kk); };
  const ret = retrievalScore(matmul(tb, Q), ta);
  return { k: kk, residualFit: res(fb, fa), residual: res(tb, ta), r1: ret.top1, r5: ret.top5, mrr: ret.mrr, mutual: mutualKNN(TA, TB, 10), Q };
}
const featRows = rows;

// ---- showcase 1: a captioner made of ONE rotation. Image features → whitened → rotate → nearest caption among text-only embeddings. ----
// fit* are used only to fit whitening and the rotation (n pairs); the pool is text-only (captions of the test states).
function retrievalCaptioner(imgFit, txtFit, imgTest, txtPool, dI, dT, k, poolStates, testStates, nPairs) {
  const none = { exact: 0, attr: 0, hits: [] };
  if (![imgFit, txtFit, imgTest, txtPool, poolStates, testStates].every((x) => len(x) > 0) || !(dI > 0 && dT > 0)) return none;
  const nF = Math.min(nPairs || Infinity, imgFit.length / dI), I = rows(imgFit, imgFit.length / dI, dI).slice(0, nF), T = rows(txtFit, txtFit.length / dT, dT).slice(0, nF);
  const wi = whitener(I, k), wt = whitener(T, k), kk = Math.min(wi.sd.length, wt.sd.length);
  if (kk < 1 || nF < 2) return { exact: 0, attr: 0, hits: [] };
  const cut = (w, Y) => w.apply(Y).map((r) => r.slice(0, kk));
  const { Q } = procrustes(cut(wi, I), cut(wt, T));
  if (!Q.length) return { exact: 0, attr: 0, hits: [] };
  const q = matmul(cut(wi, rows(imgTest, imgTest.length / dI, dI)), Q), pool = cut(wt, rows(txtPool, txtPool.length / dT, dT)), U = pool.map(normalize);
  let exact = 0, attr = 0; const hits = [];
  for (let i = 0; i < q.length; i++) {
    const u = normalize(q[i]), bj = argBest(U.map((v) => dot(u, v)), 1);
    const a = attributes(testStates[i]), b = attributes(poolStates[bj]); let m = 0; for (let t = 0; t < a.length; t++) if (a[t] === b[t]) m++;
    attr += m / a.length; if (testStates[i] === poolStates[bj]) exact++;
    hits.push(bj);
  }
  return { exact: exact / q.length, attr: attr / q.length, hits };
}

// ---- showcase 2: a pair-free rotation. No pair is used: whiten each side, match points by their neighbourhood geometry (sorted
// distances to the nearest neighbours — invariant to rotation), then alternate Procrustes ⇄ nearest-neighbour matching. -------------
function pairFreeRotation(XA, XB, { iters = 25, sig = 12, restarts = 1 } = {}) {
  const fail = { Q: [], match: [] };
  if (!Array.isArray(XA) || !Array.isArray(XB) || XA.length !== XB.length || XA.length < 4) return fail;
  const n = XA.length;
  const signature = (X) => X.map((x, i) => X.filter((_, j) => j !== i).map((y) => Math.sqrt(sqDist(x, y))).sort((a, b) => a - b).slice(0, sig));
  const sa = signature(XA), sb = signature(XB);
  let match = sb.map((r) => argBest(sa.map((q) => sqDist(r, q)), -1));   // B point i ↔ A point match[i]
  let Q = [];
  for (const _ of Array.from({ length: Math.min(1000, Math.max(0, Math.ceil(Number(iters)) || 0)) })) {
    const P = procrustes(XB, match.map((j) => XA[j]));
    if (!P.Q.length) return fail;
    Q = P.Q;
    match = matmul(XB, Q).map((r) => argBest(XA.map((a) => sqDist(r, a)), -1));
  }
  void restarts;
  return { Q, match };
}

// The rotation needs pairs only to fix its frame (Balestriero & LeCun Proposition 2; Li, arXiv 2611.16182 §4): fit the ONE rotation on
// the first n validation pairs, for each n, and score it on the test pairs. Whitening comes from all validation rows (it needs no pairs).
function pairCurve(valA, valB, testA, testB, dA, dB, k, counts) {
  const nV = len(valA) / dA, nT = len(testA) / dA, out = [];
  if (!(nV > 1 && nT > 1) || len(valB) / dB !== nV || len(testB) / dB !== nT || !Array.isArray(counts)) return out;
  const VA = rows(valA, nV, dA), VB = rows(valB, nV, dB), TA = rows(testA, nT, dA), TB = rows(testB, nT, dB);
  const wa = whitener(VA, k), wb = whitener(VB, k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return out;
  const cut = (w, Y) => w.apply(Y).map((r) => r.slice(0, kk)), fa = cut(wa, VA), fb = cut(wb, VB), ta = cut(wa, TA), tb = cut(wb, TB);
  for (const n of counts) {
    if (!Number.isInteger(n) || n < 1 || n > nV) continue;
    const { Q } = procrustes(fb.slice(0, n), fa.slice(0, n));
    if (!Q.length) continue;
    const R = matmul(tb, Q); let s = 0; for (let i = 0; i < R.length; i++) for (let j = 0; j < kk; j++) s += (R[i][j] - ta[i][j]) ** 2;
    const ret = retrievalScore(R, ta);
    out.push({ n, residual: s / R.length / (2 * kk), r1: ret.top1, r5: ret.top5 });
  }
  return out;
}
// Pair-free score: whiten both clouds with their own (unpaired) statistics, find the rotation from geometry alone, then read off
// how often the rotated B-cloud's nearest A point is the true partner (the pairing is used ONLY here, to score, never to fit).
function pairFreeScore(valA, valB, testA, testB, dA, dB, k, opts) {
  const z = { r1: 0, r5: 0, residual: 1, k: 0 }, nV = len(valA) / dA, nT = len(testA) / dA;
  if (!(nV > 1 && nT > 4) || len(valB) / dB !== nV || len(testB) / dB !== nT) return z;
  const wa = whitener(rows(valA, nV, dA), k), wb = whitener(rows(valB, nV, dB), k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return z;
  const ta = wa.apply(rows(testA, nT, dA)).map((r) => r.slice(0, kk)), tb = wb.apply(rows(testB, nT, dB)).map((r) => r.slice(0, kk));
  const { Q } = pairFreeRotation(ta, tb, opts);
  if (!Q.length) return z;
  const R = matmul(tb, Q), ret = retrievalScore(R, ta); let s = 0; for (let i = 0; i < R.length; i++) for (let j = 0; j < kk; j++) s += (R[i][j] - ta[i][j]) ** 2;
  return { r1: ret.top1, r5: ret.top5, residual: s / R.length / (2 * kk), k: kk };
}
return { knnSets, mutualKNN, covPca, whitener, rotationReport, featRows, retrievalCaptioner, pairFreeRotation, pairCurve, pairFreeScore };
})();

// vendor/organs/emergent-language/tongue.mjs, inlined byte for byte (imports read the scopes above; export removed)
const EL_TONGUE = (() => {
// tongue.mjs — the LIVE, kernel-backed logic the product runs in the browser (sovereign PWA, offline).
// Self-contained (no imports) so it runs in any browser AND is mutation-gated like every other kernel.
// A customer brings a vocabulary (dimensions + values); this grows a private KONOMI dot-cell tongue,
// encodes/decodes meanings as dot-cube clusters, measures compression in Thomas's dot-field bits, and
// exports a reader/writer the customer's own agents run. The cube form matches src/cube2.mjs.
// Pure. No I/O.

// ── dot-cell: a 2x3 grid over six rings ◊β/ƒκ/Ωψ; value 0..63, R0 high bit (32). ───────────────
const RINGS = ['◊', 'β', 'ƒ', 'κ', 'Ω', 'ψ'];
function dotBits(value) {
  const out = [];
  for (let r = 0; r < 6; r++) out.push((value >> (5 - r)) & 1);
  return out;
}
function dotRows(value) {
  const b = dotBits(value);
  return [[b[0], b[1]], [b[2], b[3]], [b[4], b[5]]];
}

// ── grow a systematic tongue over a normalized vocabulary {name,values} ────────────────────────
// Each value gets a distinct dot-cell (1..61); 62,63 reserved as orientation markers. Signs are
// assigned systematically (round 1 showed two models converge on exactly this kind of ordinal code);
// the proof that two models grow it independently is on the page. Nestings fold the commonest value
// pairs in the loaded meanings — BOTH rows (object = dims 0,1; movement = dims 2,3).
// Signs and nestings take cells 1..61 (62 and 63 are the orientation markers, reserved by cube2).
// A vocabulary needs <= 61 signs + nestings; beyond that is out of one cube's range (block-chaining
// is the next step). Nesting picks the first NEST_CAP DISTINCT value-pairs seen per row (deterministic).
const CELL_MIN = 1, CELL_MAX = 61, NEST_CAP = 8;
function nestKey(a, b) { return a + '\u0001' + b; }

function growTongue(dims, meanings) {
  const signs = {}; let cell = CELL_MIN;
  for (const d of dims) {
    signs[d.name] = {};
    for (const v of d.values) { signs[d.name][v] = cell; cell = cell + 1; }
  }
  const nests = {};
  const rows = [[0, 1], [2, 3]];
  for (const [ai, bi] of rows) {
    if (ai >= dims.length) continue;        // row absent (b = a+1, so ai>=len implies bi>=len too)
    const dA = dims[ai].name;
    const dB = bi < dims.length ? dims[bi].name : null;
    if (dB === null) continue;              // a half-row (3-dim vocab) is not nestable
    let made = 0;
    for (const m of meanings) {
      if (made >= NEST_CAP) break;
      const k = nestKey(m[dA], m[dB]);
      if (nests[k]) continue;              // already nested this exact pair
      nests[k] = { cell, dims: [dA, dB], values: [m[dA], m[dB]] };
      cell = cell + 1; made = made + 1;
    }
  }
  return { signs, nests };
}

// cube = 4 attribute faces [U,F,D,L] with both-row nesting; markers on [B,R] when oriented.
const ATTR = ['U', 'F', 'D', 'L']; const ROWS = [[0, 1], [2, 3]];
function encodeCube(table, dims, meaning) {
  const cells = {}; // face -> cell int (only transmitted faces)
  for (const [ai, bi] of ROWS) {
    if (ai >= dims.length) continue;
    const dA = dims[ai].name;
    const dB = bi < dims.length ? dims[bi].name : null;
    const nest = dB === null ? undefined : table.nests[nestKey(meaning[dA], meaning[dB])];
    if (nest) { cells[ATTR[ai]] = nest.cell; continue; }
    cells[ATTR[ai]] = table.signs[dA][meaning[dA]];
    if (dB !== null) cells[ATTR[bi]] = table.signs[dB][meaning[dB]];
  }
  return cells;
}
function decodeCube(table, dims, cells) {
  const out = {};
  const byNestCell = {}; for (const k in table.nests) byNestCell[table.nests[k].cell] = table.nests[k];
  const valOf = (dim, c) => { const s = table.signs[dim]; for (const v in s) if (s[v] === c) return v; return null; };
  for (const [ai, bi] of ROWS) {
    if (ai >= dims.length) continue;
    const dA = dims[ai].name, dB = bi < dims.length ? dims[bi].name : null;
    const ca = cells[ATTR[ai]];
    const nest = byNestCell[ca];
    if (nest) { out[dA] = nest.values[0]; if (dB) out[dB] = nest.values[1]; }
    else { out[dA] = valOf(dA, ca); if (dB) out[dB] = valOf(dB, cells[ATTR[bi]]); }
  }
  return out;
}
function transmittedCount(cells) { return Object.keys(cells).length; }

/** English bytes (x8 bits) vs dot-field bits (6 per transmitted cell). */
function bitRatio(dims, meanings, table) {
  let eng = 0, cube = 0;
  for (const m of meanings) {
    eng += new TextEncoder().encode(dims.map((d) => m[d.name]).join(' ')).length * 8;
    cube += transmittedCount(encodeCube(table, dims, m)) * 6;
  }
  return cube > 0 ? eng / cube : 0;
}

/** Export a JS reader/writer the customer's agents run (no model needed to use the tongue). */
function exportJS(table, dims) {
  const names = dims.map((d) => d.name);
  return `// konomi-tongue.js — private agent tongue (generated). Encode/decode dot-cube messages.\n`
    + `export const TABLE = ${JSON.stringify(table)};\n`
    + `export const DIMS = ${JSON.stringify(names)};\n`
    + `const ROWS=[[0,1],[2,3]], ATTR=['U','F','D','L'];\n`
    + `function nk(a,b){return a+'\\u0001'+b;}\n`
    + `export function encode(m){const c={};for(const[ai,bi]of ROWS){if(ai>=DIMS.length)continue;const dA=DIMS[ai],dB=bi<DIMS.length?DIMS[bi]:null;const k=dB?nk(m[dA],m[dB]):null;if(k&&TABLE.nests[k]){c[ATTR[ai]]=TABLE.nests[k].cell;continue;}c[ATTR[ai]]=TABLE.signs[dA][m[dA]];if(dB)c[ATTR[bi]]=TABLE.signs[dB][m[dB]];}return c;}\n`
    + `export function decode(c){const o={},bn={};for(const k in TABLE.nests)bn[TABLE.nests[k].cell]=TABLE.nests[k];const vf=(d,x)=>{const s=TABLE.signs[d];for(const v in s)if(s[v]===x)return v;return null;};for(const[ai,bi]of ROWS){if(ai>=DIMS.length)continue;const dA=DIMS[ai],dB=bi<DIMS.length?DIMS[bi]:null;const n=bn[c[ATTR[ai]]];if(n){o[dA]=n.values[0];if(dB)o[dB]=n.values[1];}else{o[dA]=vf(dA,c[ATTR[ai]]);if(dB)o[dB]=vf(dB,c[ATTR[bi]]);}}return o;}\n`;
}
/** The codebook as readable text (cell = value per dimension, plus nestings). */
function codebookText(table, dims) {
  const lines = dims.map((d) => `${d.name}: ${Object.entries(table.signs[d.name]).map(([v, c]) => `${c}=${v}`).join('  ')}`);
  const nests = Object.values(table.nests).map((n) => `${n.cell}=${n.dims[0]}:${n.values[0]}+${n.dims[1]}:${n.values[1]}`);
  if (nests.length) lines.push('nestings: ' + nests.join('  '));
  return lines.join('\n');
}

/** The reader PROMPT for one cube — the exact format used to TRAIN a small model to read the tongue. */
function cubeReadPrompt(table, dims, meaning) {
  const c = encodeCube(table, dims, meaning), names = dims.map((d) => d.name), parts = [];
  for (const [ai, bi] of ROWS) {
    if (ai >= dims.length) continue;
    const dB = names[bi] ?? null;  // names[bi] is undefined past the vocabulary -> null (no comparison to mutate)
    const a = c[ATTR[ai]], b = dB ? c[ATTR[bi]] : undefined;
    if (dB && b === undefined) parts.push(`${names[ai]}+${dB}(nested)=${a}`);
    else { parts.push(`${names[ai]}=${a}`); if (dB) parts.push(`${dB}=${b}`); }
  }
  const vals = dims.map((d) => `${d.name} in [${d.values.join(', ')}]`).join('; ');
  const keys = names.map((n) => `"${n}":".."`).join(',');
  return `Translate the cube code to meaning words using the codebook. ${vals}.\nCodebook:\n${codebookText(table, dims)}\nCube: ${parts.join('  ')}\nReply ONLY JSON {${keys}}`;
}

/** The TRAINSET (chat pairs: cube prompt -> meaning) a customer trains a LoRA adapter on, for THEIR
 *  own vocabulary, on their own machine. The adapter is not shipped; the recipe to make it is. */
function exportTrainset(table, dims, meanings) {
  const names = dims.map((d) => d.name);
  return meanings.map((m) => JSON.stringify({ messages: [
    { role: 'user', content: cubeReadPrompt(table, dims, m) },
    { role: 'assistant', content: JSON.stringify(Object.fromEntries(names.map((n) => [n, m[n]]))) },
  ] })).join('\n') + '\n';
}

/** The LoRA recipe: everything (but the weights) a customer needs to train the adapter themselves. */
function exportRecipe(dims) {
  return JSON.stringify({
    base_model: 'Qwen/Qwen2.5-3B-Instruct', method: 'LoRA', r: 16, lora_alpha: 32, lora_dropout: 0.05,
    target_modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    epochs: 8, learning_rate: 2e-4, dims: dims.map((d) => d.name),
    how: 'Train a LoRA adapter on trainset.jsonl with the above config, then your own small local model loads the adapter to READ this tongue. The deterministic reader (konomi-tongue.js / .py) needs no model at all.',
  }, null, 2);
}

/** Export a Python reader/writer. */
function exportPy(table, dims) {
  const names = dims.map((d) => d.name);
  return `# konomi_tongue.py - private agent tongue (generated).\nimport json\n`
    + `TABLE = json.loads(r'''${JSON.stringify(table)}''')\n`
    + `DIMS = ${JSON.stringify(names)}\nROWS=[[0,1],[2,3]]; ATTR=['U','F','D','L']\n`
    + `def _nk(a,b): return a+'\\u0001'+b\n`
    + `def encode(m):\n c={}\n for ai,bi in ROWS:\n  if ai>=len(DIMS): continue\n  dA=DIMS[ai]; dB=DIMS[bi] if bi<len(DIMS) else None\n  k=_nk(m[dA],m[dB]) if dB else None\n  if k and k in TABLE['nests']: c[ATTR[ai]]=TABLE['nests'][k]['cell']; continue\n  c[ATTR[ai]]=TABLE['signs'][dA][m[dA]]\n  if dB: c[ATTR[bi]]=TABLE['signs'][dB][m[dB]]\n return c\n`
    + `def decode(c):\n o={}; bn={TABLE['nests'][k]['cell']:TABLE['nests'][k] for k in TABLE['nests']}\n def vf(d,x):\n  for v,cc in TABLE['signs'][d].items():\n   if cc==x: return v\n  return None\n for ai,bi in ROWS:\n  if ai>=len(DIMS): continue\n  dA=DIMS[ai]; dB=DIMS[bi] if bi<len(DIMS) else None\n  n=bn.get(c.get(ATTR[ai]))\n  if n: o[dA]=n['values'][0];\n  if n and dB: o[dB]=n['values'][1]\n  if not n:\n   o[dA]=vf(dA,c.get(ATTR[ai]))\n   if dB: o[dB]=vf(dB,c.get(ATTR[bi]))\n return o\n`;
}
return { RINGS, dotBits, dotRows, CELL_MIN, growTongue, encodeCube, decodeCube, transmittedCount, bitRatio, exportJS, codebookText, cubeReadPrompt, exportTrainset, exportRecipe, exportPy };
})();

// vendor/light/sha256.mjs, inlined byte for byte (imports read the scopes above; export removed)
const SHA = (() => {
// light/sha256.mjs — SHA-256 (FIPS 180-4), pure and synchronous, so a dictionary's id and a vault entry's hash are the
// same bytes in Node and in a browser tab. Total: anything that is not a Uint8Array is hashed as no bytes.
//   sha256(bytes) → Uint8Array(32)      hex(bytes) → lowercase hex
const K = new Uint32Array([0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
  0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
  0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb,
  0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f,
  0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);
const rotr = (x, n) => (x >>> n) | (x << (32 - n));

function sha256(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(0);
  const l = bytes.length, blocks = Math.floor((l + 8) / 64) + 1, buf = new Uint8Array(blocks * 64);
  buf.set(bytes); buf[l] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(buf.length - 8, Math.floor(l / 0x20000000)); dv.setUint32(buf.length - 4, (l * 8) >>> 0);
  const H = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const w = new Uint32Array(64);
  for (let o = 0; o < buf.length; o += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(o + i * 4);
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3), s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) | 0;
    }
    let a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
    for (let i = 0; i < 64; i++) {
      const t1 = (h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
      const t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
  }
  const out = new Uint8Array(32), ov = new DataView(out.buffer);
  for (let i = 0; i < 8; i++) ov.setUint32(i * 4, H[i]);
  return out;
}
const hex = (u8) => Array.from(u8 instanceof Uint8Array ? u8 : [], (b) => b.toString(16).padStart(2, '0')).join('');
return { sha256, hex };
})();

// src/codec.mjs, inlined byte for byte (imports read the scopes above; export removed)
const CODEC = (() => {
// codec.mjs — typed arrays to base64 and back, exact (the bytes of the array, nothing rounded), for the bundle and the carried state.
// btoa/atob are in every browser and in Node 16+. Pure and total: a bad input yields null.
const CH = 0x2000;
/** enc(typed) → base64 of the array's bytes */
function enc(a) {
  if (!ArrayBuffer.isView(a)) return null;
  const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < u.length; i += CH) s += String.fromCharCode.apply(null, u.subarray(i, i + CH));
  return btoa(s);
}
/** dec(str, Type) → a new typed array of Type from base64 (null when the text is not base64 or not a whole number of elements) */
function dec(str, Type) {
  if (typeof str !== 'string' || !Type || !Type.BYTES_PER_ELEMENT) return null;
  let s;
  try { s = atob(str); } catch { return null; }
  if (s.length % Type.BYTES_PER_ELEMENT !== 0) return null;
  const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Type(u.buffer);
}
return { enc, dec };
})();

// src/text.mjs, inlined byte for byte (imports read the scopes above; export removed)
const TEXT = (() => {
// text.mjs — the user's own material, read into items and topics. Pure: strings in, plain objects out. Never throws.
//   A topic starts at a line  "# Name" / "## Name" / "== Name ==" / "Topic: Name" / "### FILE name"  (the page puts one
//   "### FILE name" line before each dropped file). An item is one paragraph (a block between blank lines) inside a topic.
//   The reading form of an item is what the memory reads: one line, single spaces.
const MIN_ITEM = 24;       // a paragraph shorter than this is a heading or a fragment, not an item
const MAX_ITEM = 1200;     // a longer paragraph is cut here (the memory reads a turn at a time)

/** hash32(s) → FNV-1a, uint32 */
function hash32(s) {
  let h = 0x811c9dc5;
  const t = String(s);
  for (let i = 0; i < t.length; i++) { h ^= t.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return h >>> 0;
}

/** reading(text) → the item as the memory reads it: whitespace collapsed to single spaces, trimmed, cut at MAX_ITEM */
function reading(text) {
  return String(text ?? '').replace(/\s+/g, ' ').trim().slice(0, MAX_ITEM);
}

const HEAD = [/^#{1,3}\s*FILE\s+(.+)$/i, /^#{1,3}\s+(.+)$/, /^==+\s*(.+?)\s*==+$/, /^Topic:\s*(.+)$/i];
/** headingOf(line) → the topic name a line starts, or null */
function headingOf(line) {
  const l = String(line ?? '').trim();
  for (const re of HEAD) { const m = l.match(re); if (m && m[1].trim()) return m[1].trim().slice(0, 60); }
  return null;
}

/** parseCorpus(text) → { topics: [name], items: [{ id, topic, text }], skipped } — topic is an index into topics.
 *  A paragraph before any heading goes to the topic "notes". A topic with no item is dropped. */
function parseCorpus(text) {
  const names = [], items = [];
  let cur = null, buf = [], skipped = 0;
  const topicIndex = (name) => { let i = names.indexOf(name); if (i < 0) { names.push(name); i = names.length - 1; } return i; };
  const flush = () => {
    const t = reading(buf.join(' '));
    buf = [];
    if (!t) return;
    if (t.length < MIN_ITEM) { skipped++; return; }
    if (cur === null) cur = topicIndex('notes');
    items.push({ id: items.length, topic: cur, text: t });
  };
  for (const raw of String(text ?? '').replace(/\r\n?/g, '\n').split('\n')) {
    const h = headingOf(raw);
    if (h !== null) { flush(); cur = topicIndex(h); continue; }
    if (raw.trim() === '') { flush(); continue; }
    buf.push(raw.trim());
  }
  flush();
  const used = [...new Set(items.map((x) => x.topic))].sort((a, b) => a - b), remap = new Map(used.map((t, i) => [t, i]));
  return { topics: used.map((t) => names[t]), items: items.map((x, i) => ({ id: i, topic: remap.get(x.topic), text: x.text })), skipped };
}

/** holdout(items, seed, every) → { read, held } — an item is held out when hash32(seed:id) % every === 0, so the same
 *  corpus always splits the same way and every topic keeps most of its items */
function holdout(items, seed, every) {
  const read = [], held = [];
  for (const it of items) (hash32(`${seed}:${it.id}`) % every === 0 ? held : read).push(it);
  return { read, held };
}

/** byTopic(items, K) → K arrays, the items of each topic in order */
function byTopic(items, K) {
  const out = Array.from({ length: K }, () => []);
  for (const it of items) if (it.topic >= 0 && it.topic < K) out[it.topic].push(it);
  return out;
}

/** chunks(items, size) → the items cut into turns of about `size` characters (a turn never splits an item) */
function chunks(items, size) {
  const out = [];
  let cur = [], n = 0;
  for (const it of items) {
    cur.push(it); n += it.text.length + 1;
    if (n >= size) { out.push(cur); cur = []; n = 0; }
  }
  if (cur.length) out.push(cur);
  return out;
}

/** shuffled(xs, rng) → a copy in a seeded order (Fisher–Yates; rng() in [0, 1)) */
function shuffled(xs, rng) {
  const a = xs.slice();
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
return { MIN_ITEM, MAX_ITEM, hash32, reading, headingOf, parseCorpus, holdout, byTopic, chunks, shuffled };
})();

// src/tiny.mjs, inlined byte for byte (imports read the scopes above; export removed)
const TINY = (() => {
// tiny.mjs — the router's two nodes, grown from the user's own items. Both answer "which topic does this belong to" and both
// are femto-cube kernels at the bottom: textFeatures hashes a text to buckets, femto.predict reads a packed int8 model.
//   the tiny node  one int8 softmax regression (FMT1) — a few kilobytes — trained online: each item the mind reads is one more
//                  AdaGrad pass (fitRows is femto-cube's tools/fit-lib.mjs fit(), made incremental: the accumulators live in the state)
//   the big node   a hidden-layer femto (FMT2) plus the nearest read items (cosine over the same buckets), averaged — about forty
//                  times the bytes and the arithmetic, built on demand from everything read so far
// Pure and total: a bad input yields null, never an exception.
const { textFeatures } = FC_FEAT;
const { quantize, quantizeHidden, pack, predict } = FC_FEMTO;
const { entropy } = FC_COORD;

const D = 2048;
const H = 64;
const LR = 0.25, CLIP = 8, L2 = 2e-6;
const HLR = 0.04, HCLIP1 = 3, HCLIP2 = 4, HL2 = 2e-6, HINIT = 0.05, HEPOCHS = 14;

/** lcg(seed) → a generator in [0, 1) */
function lcg(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }

/** feats(text) → the active buckets of a text */
const feats = (text) => textFeatures(String(text ?? ''), D);

/** newTiny(K) → an untrained tiny node for K topics (null unless 2 ≤ K ≤ 255) */
function newTiny(K) {
  if (!Number.isInteger(K) || K < 2 || K > 255) return null;
  return { K, D, W: new Float64Array(K * D), G: new Float64Array(K * D).fill(1e-8), b: new Float64Array(K), Gb: new Float64Array(K).fill(1e-8), seen: 0 };
}

/** fitRows(st, rows, epochs, seed) → st, after `epochs` shuffled AdaGrad passes over rows [{ idx, y }] (idx: buckets, y: topic) */
function fitRows(st, rows, epochs, seed) {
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
const rowsOf = (items) => (Array.isArray(items) ? items : []).map((it) => ({ idx: feats(it.text), y: it.topic }));

/** tinyModel(st) → the packed femto (int8, FMT1) of a tiny node, and its bytes */
function tinyModel(st) {
  const m = st && quantize(st.W, st.b, st.K, st.D);
  return m ? { model: m, bytes: pack(m) } : null;
}

/** answer(model, text) → { probs, top, p, margin, h } — the femto's answer and its normalised entropy h in [0, 1] */
function answer(model, text) {
  const r = predict(model, feats(text), String(text ?? ''));
  return r ? { ...r, h: entropy(r.probs) } : null;
}

// ---- the big node ---------------------------------------------------------------------------------------------------------

/** fitHidden(rows, K, seed) → the hidden-layer femto (FMT2: D buckets → H ReLU units → K topics), per-example AdaGrad as in femto-cube */
function fitHidden(rows, K, seed) {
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
function neighbours(read, text, k) {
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
function vote(read, text, K, k) {
  const p = new Float64Array(K).fill(0), nn = neighbours(read, text, k);
  if (!nn.length) return Array.from(p, () => 1 / K);
  let tot = 0;
  for (const { item, sim } of nn) { p[item.topic] += sim; tot += sim; }
  return Array.from(p, (v) => v / tot);
}

/** fromProbs(probs) → { probs, top, p, margin, h } for a distribution over topics (null for an empty one) */
function fromProbs(probs) {
  if (!Array.isArray(probs) || probs.length < 2) return null;
  const top = probs.indexOf(Math.max(...probs)), second = Math.max(...probs.filter((_, i) => i !== top));
  return { probs, top, p: probs[top], margin: probs[top] - second, h: entropy(probs) };
}

/** blend(a, b) → the answer whose distribution is the mean of two answers' (null when either is missing or they are not the same length) */
function blend(a, b) {
  if (!a || !b || !a.probs || !b.probs || a.probs.length !== b.probs.length) return null;
  return fromProbs(a.probs.map((x, i) => (x + b.probs[i]) / 2));
}

/** bigAnswer(bigModel, read, text, K) → { probs, top, p, margin, h } — the hidden femto and the nearest-items vote, averaged */
function bigAnswer(bigModel, read, text, K) {
  const a = bigModel ? answer(bigModel, text) : null, v = vote(read, text, K, 7);
  return fromProbs(a ? a.probs.map((x, i) => (x + v[i]) / 2) : v);
}
return { D, H, lcg, feats, newTiny, fitRows, rowsOf, tinyModel, answer, fitHidden, neighbours, vote, fromProbs, blend, bigAnswer };
})();

// src/v7.mjs, inlined byte for byte (imports read the scopes above; export removed)
const V7 = (() => {
// v7.mjs — the reader the router hands its unsure questions to: femto-cube's vertex 7 (one roberta-large, int8), read as a text ENCODER.
//   The vertex-7 file has two heads (commit type, project scaffold) and no output for what it understood of a text. Its encoder, though, is a
//   large model that knows English the user's notes do not teach. This kernel takes the model's own bytes, appends one protobuf field that
//   exposes the hidden state of one layer as a graph output (a repeated message field's later copy is merged into the first, so the model's
//   weights are untouched byte for byte), pools that state into one vector per text, and reads a question by the notes it is nearest to in
//   that space. Everything here is pure arithmetic over given arrays: the browser (page/v7.js) and the sealed run (scripts/v7-embed.mjs) run
//   the model, this file works on what comes out.
//     withOutput(modelBytes, name)    the model bytes with a graph output added
//     pool(data, T, D)                the mean of T token states of D numbers
//     quant(v) / dequant(q)           one vector as int8 and a scale
//     fitReader(vecs, ys, K) / readerAnswer(rd, v, k)    the notes' vectors, centred and scaled; a question's vote among its k nearest notes
// Total: a bad input yields null, never an exception.
const OUT = '/enc/encoder/layer.3/output/LayerNorm/Add_1_output_0';   // chosen on the development books, before the seal
const DIM = 1024;
const NEIGHBOURS = 7;
const MAXLEN = 64;

const varint = (n) => { const o = []; for (;;) { const b = n & 0x7f; n = Math.floor(n / 128); if (n) o.push(b | 0x80); else { o.push(b); return o; } } };
const field = (tag, bytes) => [tag, ...varint(bytes.length), ...bytes];

/** tail(name) → the bytes of a ModelProto holding only a graph with one more output called `name` (float tensor) */
function tail(name) {
  if (typeof name !== 'string' || !name.length || name.length > 200) return null;
  const nm = Array.from(new TextEncoder().encode(name));
  const info = field(0x62, [...field(0x0a, nm), ...field(0x12, field(0x0a, [0x08, 0x01]))]);   // GraphProto.output: ValueInfoProto{ name, type: tensor float }
  return Uint8Array.from(field(0x3a, info));                                                    // ModelProto.graph
}

/** withOutput(bytes, name) → the model bytes with the tail appended, a new array (the input is left alone), or null */
function withOutput(bytes, name) {
  const t = tail(name);
  if (!t || !(bytes instanceof Uint8Array) || !bytes.length) return null;
  const out = new Uint8Array(bytes.length + t.length); out.set(bytes, 0); out.set(t, bytes.length);
  return out;
}

/** pool(data, T, D) → the mean over T tokens of D-wide states laid out token after token, as Float32Array(D); null when data is too short */
function pool(data, T, D = DIM) {
  if (!data || !Number.isInteger(T) || T < 1 || !Number.isInteger(D) || D < 1 || data.length < T * D) return null;
  const m = new Float32Array(D);
  for (let t = 0; t < T; t++) for (let j = 0; j < D; j++) m[j] += data[t * D + j];
  for (let j = 0; j < D; j++) m[j] /= T;
  return m;
}

/** quant(v) → { q: Int8Array, s } with v ≈ q × s (s = the largest absolute value / 127), or null */
function quant(v) {
  if (!v || !v.length) return null;
  let mx = 0; for (let i = 0; i < v.length; i++) { const a = Math.abs(v[i]); if (!Number.isFinite(a)) return null; if (a > mx) mx = a; }
  const s = mx > 0 ? mx / 127 : 1, q = new Int8Array(v.length);
  for (let i = 0; i < v.length; i++) q[i] = Math.round(v[i] / s);
  return { q, s };
}
/** dequant({ q, s }) → Float32Array */
function dequant(x) {
  if (!x || !x.q || !(x.s > 0)) return null;
  const v = new Float32Array(x.q.length); for (let i = 0; i < v.length; i++) v[i] = x.q[i] * x.s;
  return v;
}

const unit = (v) => { let s = 1e-9; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; s = Math.sqrt(s); const o = new Float32Array(v.length); for (let i = 0; i < v.length; i++) o[i] = v[i] / s; return o; };

/** fitReader(vecs, ys, K) → the reader over the notes' vectors (quantised { q, s } each): the mean and spread of each dimension, and every note as a
 *  unit vector of its standardised self; null unless there are notes and every label is a topic below K */
function fitReader(vecs, ys, K) {
  if (!Array.isArray(vecs) || !Array.isArray(ys) || vecs.length !== ys.length || !vecs.length || !Number.isInteger(K) || K < 2) return null;
  const V = vecs.map(dequant); if (V.some((v) => !v) || V.some((v) => v.length !== V[0].length) || ys.some((y) => !Number.isInteger(y) || y < 0 || y >= K)) return null;
  const n = V.length, D = V[0].length, mu = new Float64Array(D), sd = new Float64Array(D);
  for (const v of V) for (let j = 0; j < D; j++) mu[j] += v[j] / n;
  for (const v of V) for (let j = 0; j < D; j++) sd[j] += (v[j] - mu[j]) ** 2 / n;
  for (let j = 0; j < D; j++) sd[j] = Math.sqrt(sd[j]) + 1e-6;
  const rd = { K, D, mu, sd, ys: Int32Array.from(ys), X: V.map((v) => unit(v.map((x, j) => (x - mu[j]) / sd[j]))) };
  return rd;
}

/** readerAnswer(rd, qv, k) → a distribution over K topics: the k nearest notes by cosine (standardised), each voting its similarity (below zero counts nothing); uniform when none is positive */
function readerAnswer(rd, qv, k = NEIGHBOURS) {
  const v = qv && qv.q ? dequant(qv) : qv;
  if (!rd || !v || v.length !== rd.D) return null;
  const x = unit(v.map((a, j) => (a - rd.mu[j]) / rd.sd[j])), sims = [];
  for (let i = 0; i < rd.X.length; i++) { let s = 0; const w = rd.X[i]; for (let j = 0; j < rd.D; j++) s += w[j] * x[j]; sims.push([s, i]); }
  sims.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const p = new Array(rd.K).fill(0); let tot = 0;
  for (const [s, i] of sims.slice(0, k)) { const w = Math.max(0, s); p[rd.ys[i]] += w; tot += w; }
  return tot > 0 ? p.map((a) => a / tot) : p.map(() => 1 / rd.K);
}

/** opsOf(tokens) → the multiply-adds of reading a text of `tokens` tokens through the first 3 layers of a roberta-large: 12·d² per token per layer, and the attention's T·d */
function opsOf(tokens, layers = 3, d = DIM) {
  const T = Math.max(0, Math.floor(tokens) || 0);
  return layers * (12 * d * d * T + 2 * T * T * d);
}
return { OUT, DIM, NEIGHBOURS, MAXLEN, tail, withOutput, pool, quant, dequant, fitReader, readerAnswer, opsOf };
})();

// src/recall.mjs, inlined byte for byte (imports read the scopes above; export removed)
const RECALL = (() => {
// recall.mjs — the weave's grounded recall: the user's own notes, searched, and an answer that is a real passage of them or an honest "I don't
// have that". The retrieve → ground → quote-or-refuse turn of kar-grounded-chat's kernel (grounded.mjs: terms, BM25, coverage, rank, the quote
// and refusal checks), ported here as pure functions with no model: the weave has no text generator, so its answer is EXTRACTIVE: the sentence
// of the best note that covers the question, in quotation marks, with the note named. Whatever it quotes is checked by the same quotesGrounded
// that checks a language model's answer in kar-grounded-chat.
//   index = buildIndex(items)          once over the user's notes
//   recall(index, items, topics, q)    → { refused, answer, quote, source, sources, missing, coverage }
// Pure and total: hostile input (non-strings, getters, non-arrays) never throws.
const STOP = new Set(('a an and are as at be but by do does did for from had has have how i if in into is it its me my of on or our so that the their them then there these they this to us was we were what when where which who why will with you your about can could would should tell said say any all not no yes ok read been being more most some than too very just also like get got let lets one two').split(/\s+/));
const uniq = (a) => [...new Set(a)];
const str = (x) => { try { return typeof x === 'string' ? x : x == null ? '' : String(x); } catch { return ''; } };
const arr = (x) => (Array.isArray(x) ? x : []);
const prop = (o, k) => { try { return o == null ? undefined : o[k]; } catch { return undefined; } };
const norm = (s) => str(s).toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();

const REFUSAL = "I don't have that in my memory.";
const MIN_COVERAGE = 0.75;  // fixed on the development books, before the seal

/** terms(text) → the content words of a text, lower-cased, plural s dropped, stop words and one or two letter fragments dropped */
function terms(text) {
  const out = [];
  for (let w of str(text).toLowerCase().match(/[a-z0-9]+/g) || []) {
    if (w.length > 3 && w.endsWith('s') && !w.endsWith('ss')) w = w.slice(0, -1);
    if (w.length < 3 && !/^\d+$/.test(w)) continue;
    if (STOP.has(w)) continue;
    out.push(w);
  }
  return out;
}

/** buildIndex(docs) → a BM25 index over [{ text }] */
function buildIndex(docs) {
  const list = arr(docs), post = new Map(), len = new Array(list.length);
  let total = 0;
  list.forEach((d, i) => {
    const t = terms(prop(d, 'text')); len[i] = t.length; total += t.length;
    const tf = new Map(); for (const w of t) tf.set(w, (tf.get(w) || 0) + 1);
    for (const [w, c] of tf) { if (!post.has(w)) post.set(w, []); post.get(w).push([i, c]); }
  });
  return { n: list.length, post, len, avg: total / (list.length || 1) };
}

/** search(index, query, n) → [{ i, score }] the n best documents by BM25 */
function search(index, query, n = 20, { k1 = 1.2, b = 0.75 } = {}) {
  if (!index || !(index.post instanceof Map)) return [];
  const sc = new Map();
  for (const w of uniq(terms(query))) {
    const p = index.post.get(w); if (!p) continue;
    const idf = Math.log(1 + (index.n - p.length + 0.5) / (p.length + 0.5));
    for (const [i, c] of p) sc.set(i, (sc.get(i) || 0) + (idf * c) / (c + k1 * (1 - b + (b * index.len[i]) / index.avg)));
  }
  return [...sc.entries()].sort((x, y) => y[1] - x[1] || x[0] - y[0]).slice(0, n).map(([i, score]) => ({ i, score }));
}

/** coverage(question, text) → the share of the question's distinct content terms that the text contains, 0..1 */
function coverage(question, text) {
  const q = uniq(terms(question)); if (!q.length) return 0;
  const have = new Set(terms(text));
  return q.filter((w) => have.has(w)).length / q.length;
}

/** missingTerms(question, chunks) → the question's terms that appear in none of the chunks: what the memory cannot support */
function missingTerms(question, chunks) {
  const have = new Set(); for (const c of arr(chunks)) for (const w of terms(prop(c, 'text'))) have.add(w);
  return uniq(terms(question)).filter((w) => !have.has(w));
}

/** sentences(text) → the sentences of a text, whitespace collapsed (a sentence ends at . ! ? and the space after it) */
function sentences(text) {
  return str(text).replace(/\s+/g, ' ').trim().split(/(?<=[.!?])\s+/).filter((s) => s.length > 0);
}

/** bestQuote(text, question, max) → the stretch of the note that answers the question: the sentence (or two together) holding the most of the
 *  question's terms, whole words, verbatim, at most max characters */
function bestQuote(text, question, max = 320) {
  const q = new Set(terms(question)), ss = sentences(text);
  if (!ss.length) return '';
  const hit = (s) => new Set(terms(s).filter((w) => q.has(w))).size;
  let bi = 0, bh = -1;
  ss.forEach((s, i) => { const h = hit(s); if (h > bh) { bh = h; bi = i; } });
  let out = ss[bi];
  if (out.length < max / 2 && bi + 1 < ss.length && out.length + 1 + ss[bi + 1].length <= max) out = out + ' ' + ss[bi + 1];
  if (out.length > max) {
    const low = out.toLowerCase(); let pos = -1;
    for (const w of q) { const i = low.indexOf(w); if (i !== -1 && (pos === -1 || i < pos)) pos = i; }
    let a = Math.max(0, pos - Math.floor(max / 4));
    if (a > 0) { const sp = out.indexOf(' ', a); if (sp !== -1) a = sp + 1; }
    let z = Math.min(out.length, a + max);
    if (z < out.length) { const sp = out.lastIndexOf(' ', z); if (sp > a) z = sp; }
    out = out.slice(a, z);
  }
  return out.replace(/["“”]/g, "'");
}

/** isRefusal(answer) → whether the answer says it does not have it */
function isRefusal(answer) { return /\bi (do not|don't|dont) have (that|this|it|anything)\b[^.]*\bmemory\b/i.test(str(answer)); }

/** quotesIn(answer) → the segments the answer puts in quotation marks, three words or longer */
function quotesIn(answer) {
  const out = [];
  for (const m of str(answer).matchAll(/["“”]([^"“”\n]{1,400}?)["“”]/g)) if (norm(m[1]).split(' ').length >= 3) out.push(m[1]);
  return out;
}

/** quotesGrounded(answer, chunks, question) → { ok, ungrounded }: every quotation in the answer must be verbatim in a chunk (or be the question's own words, or the refusal) */
function quotesGrounded(answer, chunks, question) {
  const hay = norm(arr(chunks).map((c) => str(prop(c, 'text'))).join(' ')), qn = norm(question), allow = [norm(REFUSAL), norm(REFUSAL.replace("don't", 'do not'))];
  const bad = quotesIn(answer).filter((q) => { const n = norm(q); return !(hay.includes(n) || qn.includes(n) || allow.some((a) => a.includes(n))); });
  return { ok: bad.length === 0, ungrounded: bad };
}

/** citesSource(answer, chunks) → whether the answer names a source: a tag [M1], or a source name of six letters or more */
function citesSource(answer, chunks) {
  const a = str(answer), an = norm(a);
  if (/\[M\d+\]/.test(a)) return true;
  return arr(chunks).some((c) => str(prop(c, 'source')).split(' · ').some((part) => { const s = norm(part); return s.length >= 6 && an.includes(s); }));
}

/** rank(question, cands, { n, minCoverage }) → the candidates [{ text, source, id, pos }] covering at least minCoverage of the question, most covering first (ties: the retriever's order), at most n, no duplicate text */
function rank(question, cands, { n = 3, minCoverage = MIN_COVERAGE } = {}) {
  const seen = new Set(), out = [];
  arr(cands).forEach((c, pos) => {
    const text = prop(c, 'text');
    if (typeof text !== 'string' || !text.trim()) return;
    const key = text.replace(/\s+/g, ' ').trim().slice(0, 200);
    if (seen.has(key)) return; seen.add(key);
    const cov = coverage(question, text);
    if (cov >= minCoverage) out.push({ text, source: prop(c, 'source'), id: prop(c, 'id'), topic: prop(c, 'topic'), coverage: cov, pos });
  });
  out.sort((a, b) => b.coverage - a.coverage || a.pos - b.pos);
  return out.slice(0, Math.max(0, Number(n) || 0));
}

/** recall(index, items, topics, question, opts) → the turn: retrieve (BM25 over the notes), rank by how much of the question each note covers, then either
 *  quote the best note and name it, or refuse. items[i] is the note the index's document i was built from. */
function recall(index, items, topics, question, { n = 3, minCoverage = MIN_COVERAGE, pool = 20 } = {}) {
  const its = arr(items), q = str(question);
  const hits = search(index, q, pool).map(({ i }) => its[i]).filter((it) => it && typeof prop(it, 'text') === 'string');
  const name = (it) => str(arr(topics)[prop(it, 'topic')]) || 'your notes';
  const cands = hits.map((it) => ({ text: it.text, id: it.id, topic: it.topic, source: `${name(it)} · note ${it.id}` }));
  const top = rank(q, cands, { n, minCoverage });
  const missing = missingTerms(q, top);
  if (!top.length) {
    const near = hits[0];
    const nearest = near ? ` The nearest note is ${name(near)} (note ${near.id}), which holds ${Math.round(100 * coverage(q, near.text))}% of the words you used.` : '';
    return { refused: true, answer: REFUSAL + nearest, quote: null, source: null, sources: [], missing: uniq(terms(q)), coverage: near ? coverage(q, near.text) : 0 };
  }
  const b = top[0], quote = bestQuote(b.text, q), also = top.slice(1).map((x) => x.source);
  const answer = `From your notes, ${b.source}: "${quote}"` + (also.length ? ` Also in: ${also.join('; ')}.` : '');
  return { refused: false, answer, quote, source: { id: b.id, topic: b.topic, name: name(b), label: b.source }, sources: top.map((x) => ({ id: x.id, topic: x.topic, coverage: x.coverage })), missing, coverage: b.coverage };
}

/** verdict(res, items, question) → the check on a recall turn: refused, cited, quotesOk, and whether the quote sits verbatim inside the note it names */
function verdict(res, items, question) {
  const its = arr(items), r = res || {}, chunks = arr(r.sources).map((s) => { const it = its.find((x) => x && x.id === s.id); return { text: it ? it.text : '', source: `${str(r.source && r.source.name)} · note ${s.id}` }; });
  const g = quotesGrounded(r.answer, chunks, question), named = r.source ? its.find((x) => x && x.id === r.source.id) : null;
  return { refused: isRefusal(r.answer), cited: citesSource(r.answer, chunks), quotesOk: g.ok, ungrounded: g.ungrounded, inNamedNote: !!(named && r.quote && norm(named.text).includes(norm(r.quote))) };
}
return { REFUSAL, MIN_COVERAGE, terms, buildIndex, search, coverage, missingTerms, sentences, bestQuote, isRefusal, quotesIn, quotesGrounded, citesSource, rank, recall, verdict };
})();

// src/fastmem.mjs, inlined byte for byte (imports read the scopes above; export removed)
const FASTMEM = (() => {
// fastmem.mjs — the same memory layer as live-weights' gated kernel (vendor/organs/live-weights/fused.mjs), worked out faster. Two changes, no change
// of arithmetic:
//   1 the projections of the last S characters (k, v, q and the three gates) depend only on WHICH character sits in which slot, never on the fast
//     weights, so they are looked up in tables built once per model (E·K_s, E·V_s, E·Q_s, E·G_s for every character and slot) instead of worked
//     out from scratch every step: about half of every step's multiply-adds
//   2 the loops run along the rows the fast weights are stored in (the gated kernel strides down columns), so every pass reads memory in order
// It is held to the gated kernel: agree(model) runs both over the same characters and compares every logit and the whole carried state; the page
// does that when it loads and runs the gated kernel instead if they differ by more than TOL. A runner has the gated runner's surface:
//   step(token, want) → logits | null, snapshot() → { M1, M2, S1, S2, hist, filled, recent }
// Pure: no DOM, no I/O. Total: a bad model or token yields null, never an exception.
const { runner: gated } = LW_FUSED;

const TOL = 1e-3;   // the largest difference of a logit (or a carried number) from the gated kernel that the page accepts

/** tables(model) → the per-character projections for a ttt/frozen model: PK, PV, PQ [S][V*d], PG [3][S][V]; null for any other model */
function tables(model) {
  const { kind, cfg, P } = model || {};
  if (!cfg || (kind !== 'ttt' && kind !== 'frozen')) return null;
  // the parameters as the gated kernel reads them (Float32): a model saved and loaded again gives the same tables to the bit
  const { d, S, V } = cfg, f32 = (k) => Float32Array.from(P[k].v), E = f32('E'), out = { PK: [], PV: [], PQ: [], PG: [[], [], []] };
  const proj = (W) => { const o = new Float32Array(V * d); for (let tok = 0; tok < V; tok++) for (let i = 0; i < d; i++) { const x = E[tok * d + i]; if (x !== 0) for (let j = 0; j < d; j++) o[tok * d + j] += x * W[i * d + j]; } return o; };
  for (let s = 0; s < S; s++) { out.PK.push(proj(f32('K' + s))); out.PV.push(proj(f32('V' + s))); out.PQ.push(proj(f32('Q' + s))); }
  ['eta', 'alpha', 'beta'].forEach((g, gi) => { for (let s = 0; s < S; s++) { const w = f32('G_' + g + s), o = new Float32Array(V); for (let tok = 0; tok < V; tok++) { let a = 0; for (let i = 0; i < d; i++) a += E[tok * d + i] * w[i]; o[tok] = a; } out.PG[gi].push(o); } });
  return out;
}
const cache = new WeakMap();
// keyed by the model's parameters, which a frozen copy of the model shares: the tables are built once however many runners read from them
const tablesOf = (model) => { const P = model && model.P; if (!P || (model.kind !== 'ttt' && model.kind !== 'frozen')) return null; let t = cache.get(P); if (!t) { t = tables(model); if (t) cache.set(P, t); } return t; };

/** fastRunner(model, opt) → the runner, or null for a model the tables do not cover. opt.from: a snapshot to continue from. */
function fastRunner(model, opt = {}) {
  try {
    const T = tablesOf(model);
    if (!T) return null;
    const { kind, cfg, P } = model, { d, h, S, V } = cfg, ttt = kind === 'ttt', from = opt.from || null;
    const E = Float32Array.from(P.E.v), Hh = Float32Array.from(P.H.v), hb = Float32Array.from(P.hb.v);
    const M1 = Float32Array.from(P.W1.v), M2 = Float32Array.from(P.W2.v), S1 = new Float32Array(d * h), S2 = new Float32Array(h * d);
    const hist = Array.from({ length: S }, () => new Float32Array(d)), recent = new Int32Array(S).fill(-1);
    let filled = 0;
    if (from) { M1.set(from.M1); M2.set(from.M2); S1.set(from.S1); S2.set(from.S2); for (let s = 0; s < S; s++) hist[s].set(from.hist.subarray(s * d, s * d + d)); filled = from.filled; if (from.recent) recent.set(from.recent); }
    const gb = ['eta', 'alpha', 'beta'].map((g) => P['g_' + g].v[0]);
    const k = new Float64Array(d), v = new Float64Array(d), q = new Float64Array(d), pr = new Float64Array(d), dp = new Float64Array(d), act = new Float64Array(h), dh = new Float64Array(h), z = new Float64Array(d), logits = new Float32Array(V);
    // the slot s holds character recent[s]; a slot whose character is not known (a snapshot made without it) is projected from its stored embedding
    const slow = (W, s, out) => { const x = hist[s]; for (let i = 0; i < d; i++) { const xi = x[i]; for (let j = 0; j < d; j++) out[j] += xi * W[i * d + j]; } };
    const slowG = (name, s) => { const w = P[name].v, x = hist[s]; let a = 0; for (let i = 0; i < d; i++) a += x[i] * w[i]; return a; };
    const mix = (tab, name, out) => {
      out.fill(0);
      for (let s = 0; s < filled; s++) { const tok = recent[s]; if (tok >= 0) { const o = tok * d, p = tab[s]; for (let j = 0; j < d; j++) out[j] += p[o + j]; } else slow(P[name + s].v, s, out); }
    };
    const gate = (gi, name) => { let a = gb[gi]; for (let s = 0; s < filled; s++) a += recent[s] >= 0 ? T.PG[gi][s][recent[s]] : slowG(name + s, s); return 1 / (1 + Math.exp(-a)); };
    const unit = (x) => { let s = 1e-6; for (let i = 0; i < d; i++) s += x[i] * x[i]; s = Math.sqrt(s); for (let i = 0; i < d; i++) x[i] /= s; };
    // out = tanh(x·M1)·M2, leaving tanh(x·M1) in the first of the two vectors
    const readM1 = (x, into) => { into.fill(0); for (let i = 0; i < d; i++) { const xi = x[i], o = i * h; for (let j = 0; j < h; j++) into[j] += xi * M1[o + j]; } for (let j = 0; j < h; j++) into[j] = Math.tanh(into[j]); };
    const readM2 = (a, out) => { out.fill(0); for (let i = 0; i < h; i++) { const ai = a[i], o = i * d; for (let j = 0; j < d; j++) out[j] += ai * M2[o + j]; } };
    const act2 = new Float64Array(h);
    let n = 0;
    const step = (tok, want) => {
      if (!(Number.isInteger(tok) && tok >= 0 && tok < V)) throw new Error('token');
      const last = hist.pop(); last.set(E.subarray(tok * d, tok * d + d)); hist.unshift(last); filled = Math.min(S, filled + 1); recent.copyWithin(1, 0); recent[0] = tok;
      mix(T.PQ, 'Q', q); unit(q);
      if (ttt) {
        mix(T.PK, 'K', k); mix(T.PV, 'V', v); unit(k);
        const eta = cfg.etaMax * gate(0, 'G_eta'), keep = 1 - cfg.alphaMax * gate(1, 'G_alpha'), beta = gate(2, 'G_beta');
        readM1(k, act); readM2(act, pr);
        for (let j = 0; j < d; j++) dp[j] = 2 * (pr[j] - v[j]);
        // one pass over M2: the gradient reaching each hidden unit (from the weights as they were), then the momentum step and the forgetting
        for (let i = 0; i < h; i++) {
          const a = eta * act[i], o = i * d; let g = 0;
          for (let j = 0; j < d; j++) { const x = o + j, old = M2[x]; g += old * dp[j]; const sv = beta * S2[x] - a * dp[j]; S2[x] = sv; M2[x] = keep * old + sv; }
          dh[i] = g * (1 - act[i] * act[i]);
        }
        // one pass over M1: the same step, and the read of the question's vector through the new weights
        act2.fill(0);
        for (let i = 0; i < d; i++) {
          const a = eta * k[i], qi = q[i], o = i * h;
          for (let j = 0; j < h; j++) { const x = o + j, sv = beta * S1[x] - a * dh[j]; S1[x] = sv; const nm = keep * M1[x] + sv; M1[x] = nm; act2[j] += qi * nm; }
        }
        n++;
        if (!want) return null;
        for (let j = 0; j < h; j++) act2[j] = Math.tanh(act2[j]);
        readM2(act2, pr);
      } else {
        n++;
        if (!want) return null;
        readM1(q, act2); readM2(act2, pr);
      }
      const h0 = hist[0]; for (let j = 0; j < d; j++) z[j] = pr[j] + h0[j];
      for (let j = 0; j < V; j++) logits[j] = hb[j];
      for (let i = 0; i < d; i++) { const zi = z[i], o = i * V; for (let j = 0; j < V; j++) logits[j] += zi * Hh[o + j]; }
      return logits;
    };
    const snapshot = () => { const hs = new Float32Array(S * d); for (let s = 0; s < S; s++) hs.set(hist[s], s * d); return { M1: Float32Array.from(M1), M2: Float32Array.from(M2), S1: Float32Array.from(S1), S2: Float32Array.from(S2), hist: hs, filled, recent: Int32Array.from(recent) }; };
    return { kind, step: (tok, want) => { try { return step(tok, want); } catch { return null; } }, snapshot, count: () => n };
  } catch { return null; }
}

/** engineOf(name) → the runner function for an engine name: 'fast' (this file) or 'gated' (the vendored kernel) */
const engineOf = (name) => (name === 'gated' ? gated : (model, opt) => fastRunner(model, opt) || gated(model, opt));

/** agree(model, ids, tol) → { ok, logit, state }: the gated kernel and the fast runner read the same characters (ids, scored after each) and the largest difference of any logit and of any carried number is compared with tol (TOL) */
function agree(model, ids, tol = TOL) {
  try {
    const a = gated(model, { f32: true }), b = fastRunner(model, {});
    if (!a || !b || !Array.isArray(ids) && !ArrayBuffer.isView(ids)) return { ok: false, logit: Infinity, state: Infinity };
    let logit = 0;
    for (let t = 0; t < ids.length; t++) {
      const x = a.step(ids[t], true), y = b.step(ids[t], true);
      if (!x || !y) return { ok: false, logit: Infinity, state: Infinity };
      for (let j = 0; j < x.length; j++) logit = Math.max(logit, Math.abs(x[j] - y[j]));
    }
    const sa = a.snapshot(), sb = b.snapshot();
    let state = 0;
    for (const f of ['M1', 'M2', 'S1', 'S2', 'hist']) for (let i = 0; i < sa[f].length; i++) state = Math.max(state, Math.abs(sa[f][i] - sb[f][i]));
    return { ok: logit <= tol && state <= tol && sa.filled === sb.filled, logit, state };
  } catch { return { ok: false, logit: Infinity, state: Infinity }; }
}
return { TOL, tables, fastRunner, engineOf, agree };
})();

// src/gpucheck.mjs, inlined byte for byte (imports read the scopes above; export removed)
const GPUCHECK = (() => {
// gpucheck.mjs — the memory on the GPU, held to the memory on the CPU. The page runs the fast-weight layer's reading on WebGPU (live-weights' kernel,
// vendored, with its fast weights in storage buffers, not workgroup memory: the weave's layer is 4 × 64 × 128 numbers, 128 KB) and, on every load,
// reads the same characters on the CPU and compares them. This file is the comparison and the choice, pure arithmetic over what the two paths gave:
//   tokens(text)             the characters of a text as the memory reads them (the same ids memory.mjs reads)
//   compare(cpu, gpu, tol)   { ok, loss, state }: the largest difference of any character's loss and of any number of the carried state
//   choose(check, ms)        which engine the memory reads with: the GPU only if it agrees AND is faster
// Pure and total: a bad input is "not ok", never an exception.
const { encode } = LW_TASKS;
const { reading } = TEXT;

const TOL = 2e-3;   // the largest difference the page accepts between the GPU's numbers and the CPU's (both are 32-bit float; they sum in a different order)

/** tokens(text) → the ids the memory reads for a note: its reading form and a newline */
const tokens = (text) => encode(reading(text) + '\n');

const num = (x) => typeof x === 'number' && Number.isFinite(x);
/** compare(cpu, gpu, tol) → { ok, loss, state }. cpu and gpu: { loss: per-character losses (nats), state: { M1, M2, S1, S2 } }. */
function compare(cpu, gpu, tol = TOL) {
  const bad = { ok: false, loss: Infinity, state: Infinity };
  if (!cpu || !gpu || !cpu.loss || !gpu.loss || cpu.loss.length !== gpu.loss.length || !cpu.loss.length || !cpu.state || !gpu.state) return bad;
  let loss = 0, state = 0;
  for (let i = 0; i < cpu.loss.length; i++) { const d = Math.abs(cpu.loss[i] - gpu.loss[i]); if (!num(d)) return bad; if (d > loss) loss = d; }
  for (const f of ['M1', 'M2', 'S1', 'S2']) {
    const a = cpu.state[f], b = gpu.state[f];
    if (!a || !b || a.length !== b.length) return bad;
    for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (!num(d)) return bad; if (d > state) state = d; }
  }
  return { ok: loss <= tol && state <= tol, loss, state };
}

/** choose(check, ms) → 'gpu' or 'cpu': the GPU when the comparison passed and the GPU read the test text in less time than the CPU did; ms: { cpu, gpu } */
function choose(check, ms) {
  return check && check.ok && ms && num(ms.cpu) && num(ms.gpu) && ms.gpu < ms.cpu ? 'gpu' : 'cpu';
}
return { TOL, tokens, compare, choose };
})();

// src/memory.mjs, inlined byte for byte (imports read the scopes above; export removed)
const MEMORY = (() => {
// memory.mjs — the weave's memory: live-weights' test-time-training layer (fused.mjs, the gated kernel) read through the weave's
// own turn discipline. A memory is one fast state (the layer's rewritten weights, their momentum, the last few characters) that is
// carried from turn to turn: reading a turn rewrites it; asking about a text reads a COPY and leaves it as it was.
// Pure and total: a bad input yields null, never an exception.
const { engineOf } = FASTMEM;
const { encode } = LW_TASKS;
const { reading } = TEXT;
const { enc, dec } = CODEC;

/** newMemory(model, engine) → an empty memory over a live-weights text model (kind 'ttt'), or null. engine: 'fast' (fastmem.mjs, the default) or
 *  'gated' (the vendored kernel itself); the page holds the fast one to the gated one when it loads and falls back to it if they differ. */
function newMemory(model, engine = 'fast') {
  return model && model.kind === 'ttt' && model.cfg ? { model, snap: null, chars: 0, turns: 0, engine: engine === 'gated' ? 'gated' : 'fast' } : null;
}

// the cross-entropy, in nats, of target tg under logits lg
function ce(lg, tg) {
  let mx = -Infinity; for (const x of lg) if (x > mx) mx = x;
  let s = 0; for (const x of lg) s += Math.exp(x - mx);
  return Math.log(s) + mx - lg[tg];
}
const BITS = Math.LN2;

// walk(r, ids) → { nats, n, right } over the next-character targets of ids, the runner r advancing as it goes
function walk(r, ids) {
  let nats = 0, right = 0;
  const n = ids.length - 1;
  for (let t = 0; t < n; t++) {
    const lg = r.step(ids[t], true);
    nats += ce(lg, ids[t + 1]);
    let b = 0; for (let j = 1; j < lg.length; j++) if (lg[j] > lg[b]) b = j;
    if (b === ids[t + 1]) right++;
  }
  r.step(ids[n], false);
  return { nats, n, right };
}
const form = (text) => encode(reading(text) + '\n');

/** read(mem, text) → { bits, n, right } and the memory now carries what it read: bits per character over the turn (each character is
 *  scored BEFORE the layer learns from it), right = characters predicted exactly. Null for an empty text. */
function read(mem, text) {
  const ids = form(text);
  if (!mem || !ids || ids.length < 2) return null;
  const r = engineOf(mem.engine)(mem.model, { f32: true, from: mem.snap || undefined });
  if (!r) return null;
  const w = walk(r, ids);
  mem.snap = r.snapshot(); mem.chars += ids.length; mem.turns += 1;
  return { bits: w.nats / w.n / BITS, n: w.n, right: w.right };
}

/** probe(mem, text, mode) → { bits, n, right } for a text read from a copy of the memory, which stays as it was.
 *  mode 'carried': from the memory's state · 'fresh': the same layer starting from its trained weights, reading only this text ·
 *  'frozen': the same weights with the inner step off */
function probe(mem, text, mode) {
  const ids = form(text);
  if (!mem || !ids || ids.length < 2 || !['carried', 'fresh', 'frozen'].includes(mode)) return null;
  const r = engineOf(mem.engine)({ ...mem.model, kind: mode === 'frozen' ? 'frozen' : 'ttt' }, { f32: true, from: mode === 'carried' ? mem.snap || undefined : undefined });
  if (!r) return null;
  const w = walk(r, ids);
  return { bits: w.nats / w.n / BITS, n: w.n, right: w.right };
}

/** familiarity(mem, text) → how much the memory helps with this text: (fresh − carried) / fresh bits per character, 0 for an empty
 *  memory; positive when what the memory holds makes the text easier than reading it cold */
function familiarity(mem, text) {
  if (!mem || !mem.snap) return 0;
  const a = probe(mem, text, 'carried'), b = probe(mem, text, 'fresh');
  return a && b ? (b.bits - a.bits) / b.bits : 0;
}


/** toJSON(mem) → the carried state as plain JSON (Float32 as base64: exact), without the model */
function toJSON(mem) {
  if (!mem) return null;
  const s = mem.snap;
  return { chars: mem.chars, turns: mem.turns, snap: s && { M1: enc(s.M1), M2: enc(s.M2), S1: enc(s.S1), S2: enc(s.S2), hist: enc(s.hist), filled: s.filled, recent: [...s.recent] } };
}

/** fromJSON(model, j) → the memory over `model` carrying the state j, or null */
function fromJSON(model, j, engine = 'fast') {
  const mem = newMemory(model, engine);
  if (!mem || !j || typeof j !== 'object') return null;
  mem.chars = j.chars | 0; mem.turns = j.turns | 0;
  const s = j.snap;
  if (s) {
    if (!Array.isArray(s.recent)) return null;
    const F = (x) => dec(x, Float32Array), { d, h, S } = model.cfg;
    mem.snap = { M1: F(s.M1), M2: F(s.M2), S1: F(s.S1), S2: F(s.S2), hist: F(s.hist), filled: s.filled, recent: Int32Array.from(s.recent) };
    if (![mem.snap.M1, mem.snap.M2, mem.snap.S1, mem.snap.S2, mem.snap.hist].every(Boolean) || mem.snap.M1.length !== d * h || mem.snap.M2.length !== h * d || mem.snap.S1.length !== d * h || mem.snap.S2.length !== h * d || mem.snap.hist.length !== S * d) return null;
  }
  return mem;
}
return { newMemory, read, probe, familiarity, toJSON, fromJSON };
})();

// src/plan.mjs, inlined byte for byte (imports read the scopes above; export removed)
const PLAN = (() => {
// plan.mjs — the planner: world-engine's latent model-predictive control (planner.cem: sample whole action sequences, roll each forward
// inside a learned world model, score where it ends against the goal, refit on the best) over a world that is the mind itself.
//   the state z (2G+2 numbers, each in [-1, 1]):  z[0..G-1] how READY the mind is for each group of the user's topics (the tiny node's
//                                                 probability of the right topic on that group's probe notes, above chance, 0 to 1),
//                                                 z[G..2G-1] how FAMILIAR the memory is with the group (memory.familiarity, scaled),
//                                                 z[2G] the reading spent, z[2G+1] 1 once the answer is given
//   the actions (world-engine has six):  0..G-1 READ the next unread notes of group g into the memory · 5 ANSWER
// The world model is world-engine's residual MLP (z' = z + f(z, a)), trained on what really happened when the mind practised on its own
// notes. The goal is "familiar with what this question is about, little reading spent, answered". Pure arithmetic over given
// arrays; the memory and the notes are the caller's.
const { makeMLP, mlpForward, mlpBackward, adamStep, lrAt, zeroGrads } = WE_NN;
const { cpuBackend } = WE_NN;
const { plan, PLAN } = WE_PLAN;
const { mulberry32 } = WE_KERNEL;
const { enc, dec } = CODEC;

const G = 5;
const ANSWER = 5;
const K = 2 * G + 2;
const FAM_SCALE = 8;
const TARGET = 0.8;
const SPENT = 2 * G;
const DONE = 2 * G + 1;

/** scaleFam(f) → a familiarity as a state number: f × FAM_SCALE clipped to [-1, 1] */
const scaleFam = (f) => Math.max(-1, Math.min(1, f * FAM_SCALE));

/** startState(ready, fams) → z for G readinesses and G familiarities (scaled), nothing spent, not answered */
function startState(ready, fams) {
  const z = new Float32Array(K);
  for (let g = 0; g < G; g++) { z[g] = Math.max(0, Math.min(1, ready[g] || 0)); z[G + g] = scaleFam(fams[g] || 0); }
  return z;
}

/** goalFor(z0, rel, nGroups) → the goal state for a question whose relevance to each group is rel: ready for the groups it is about
 *  (TARGET for the most relevant group, in proportion for the others), every other state number where it is now, nothing spent, answered */
function goalFor(z0, rel, nGroups) {
  const g = Float32Array.from(z0);
  const top = Math.max(1e-9, ...Array.from(rel).slice(0, nGroups));
  for (let i = 0; i < nGroups; i++) g[i] = Math.max(z0[i], TARGET * Math.min(1, rel[i] / top));
  g[SPENT] = 0; g[DONE] = 1;
  return g;
}

/** newWorld(seed) → an untrained world model: an MLP (K + 6 → 64 → 64 → K) */
const newWorld = (seed) => ({ pred: makeMLP(mulberry32(seed), [K + 6, 64, 64, K], false), steps: 0 });

/** trainWorld(world, logs, steps, seed) → world after `steps` AdamW steps on logs [{ z, a, z1 }] (z1 the state after action a) */
async function trainWorld(world, logs, steps, seed) {
  if (!world || !Array.isArray(logs) || !logs.length) return null;
  const be = cpuBackend, rng = mulberry32(seed), params = [];
  for (const L of world.pred.layers) { params.push({ w: L.W, g: L.gW, decay: true }, { w: L.b, g: L.gb, decay: false }); }
  let loss = 0;
  for (let s = 0; s < steps; s++) {
    const B = Math.min(64, logs.length), X = new Float32Array(B * (K + 6)), Y = new Float32Array(B * K);
    for (let b = 0; b < B; b++) {
      const e = logs[Math.floor(rng() * logs.length)];
      X.set(e.z, b * (K + 6)); X[b * (K + 6) + K + e.a] = 1;
      for (let j = 0; j < K; j++) Y[b * K + j] = e.z1[j] - e.z[j];
    }
    zeroGrads(params);
    const f = await mlpForward(be, world.pred, X, B), d = new Float32Array(B * K);
    loss = 0;
    for (let i = 0; i < B * K; i++) { const e = f.out[i] - Y[i]; loss += e * e; d[i] = (2 * e) / (B * K); }
    await mlpBackward(be, world.pred, f, d, B, false);
    adamStep(params, world.steps + s + 1, { lr: lrAt(s, steps, 2e-3, 20), clip: 1, wd: 1e-4 });
  }
  world.steps += steps;
  return { world, loss: loss / (64 * K) };
}

/** imagine(world, z, a) → z after action a, as the model expects it */
async function imagine(world, z, a) {
  const X = new Float32Array(K + 6); X.set(z); X[K + a] = 1;
  const f = await mlpForward(cpuBackend, world.pred, X, 1);
  return Float32Array.from(z, (v, j) => v + f.out[j]);
}

/** choose(world, z0, goal, key) → { seq, cost }: world-engine's cross-entropy planner over this world; seq is H actions, the first is the move */
async function choose(world, z0, goal, key) {
  const r = await plan(cpuBackend, { pred: world.pred }, z0, goal, { key, ...PLAN, N: 128, H: 5, iters: 3, elites: 16, early: 0.004 });
  return r && { seq: Array.from(r.seq), cost: r.cost };
}

/** toJSON / fromJSON — the world model's weights, exact */
function toJSON(world) {
  return world && { steps: world.steps, layers: world.pred.layers.map((L) => ({ nIn: L.nIn, nOut: L.nOut, W: enc(L.W), b: enc(L.b) })) };
}
function fromJSON(j) {
  if (!j || !Array.isArray(j.layers)) return null;
  const world = newWorld(1);
  world.steps = j.steps | 0;
  if (j.layers.length !== world.pred.layers.length) return null;
  for (let i = 0; i < j.layers.length; i++) {
    const L = world.pred.layers[i], W = dec(j.layers[i].W, Float32Array), b = dec(j.layers[i].b, Float32Array);
    if (!W || !b || W.length !== L.W.length || b.length !== L.b.length) return null;
    L.W.set(W); L.b.set(b);
  }
  return world;
}
return { G, ANSWER, K, FAM_SCALE, TARGET, SPENT, DONE, scaleFam, startState, goalFor, newWorld, trainWorld, imagine, choose, toJSON, fromJSON };
})();

// src/mind.mjs, inlined byte for byte (imports read the scopes above; export removed)
const MIND = (() => {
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
const { newMemory, read: memRead, probe, familiarity } = MEMORY;
const { newTiny, fitRows, rowsOf, tinyModel, answer, fitHidden, bigAnswer, blend, fromProbs, vote, neighbours, feats, D, H } = TINY;
const { fitReader, readerAnswer, opsOf } = V7;
const { buildIndex, recall } = RECALL;
const { baseline, observe, threshold } = FC_COORD;
const { G, ANSWER, K: ZK, SPENT, DONE, startState, goalFor, newWorld, trainWorld, choose, imagine } = PLAN;
const { lcg } = TINY;
const { normalize, cosine } = PS_KERNEL;

const READ_CHARS = 1000;
const SPENT_SCALE = 5000;
const PROBE_CHARS = 220;
const MAX_STEPS = 5;
const COORD = { prior: { mean: 0.45, sd: 0.2, n: 5 }, k: 0, W: 50 };   // fixed on the development books, before the seal

/** groupTopics(items, K, nGroups, seed) → groupOf[topic] — each topic in one of at most nGroups groups of like topics (identity when K ≤ nGroups).
 *  A topic is the unit vector of its notes' bucket counts; the centres are chosen farthest first, then eight rounds of k-means by cosine. */
function groupTopics(items, K, nGroups, seed) {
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
function newMind({ model, topics, items, seed = 1, engine = 'fast' }) {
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
function cold(mind) {
  return { ...mind, mem: newMemory(mind.mem.model, mind.mem.engine), readIds: [], spent: 0, tiny: newTiny(mind.K), big: null, coord: baseline(COORD.prior), asked: 0, escalated: 0, v7: mind.v7 ? { vecs: mind.v7.vecs, qs: mind.v7.qs, rd: null, rdN: 0 } : null };
}

const unread = (mind, g) => { const done = new Set(mind.readIds); return mind.items.filter((it) => mind.groupOf[it.topic] === g && !done.has(it.id)); };
const readItemsOf = (mind) => { const done = new Set(mind.readIds); return mind.items.filter((it) => done.has(it.id)); };

/** nextChunk(mind, g) → the next unread notes of group g, about READ_CHARS characters (none when the group is read) */
function nextChunk(mind, g) {
  const out = []; let n = 0;
  for (const it of unread(mind, g)) { out.push(it); n += it.text.length; if (n >= READ_CHARS) break; }
  return out;
}

/** learn(mind) → the tiny node trains on everything read so far (two AdaGrad passes) and the big node is dropped, to be built again on demand */
function learn(mind) {
  fitRows(mind.tiny, rowsOf(readItemsOf(mind)), 2, mind.seed + mind.readIds.length);
  mind.big = null; if (mind.v7) mind.v7.rd = null;
  return mind;
}

/** readItems(mind, items, learn) → the memory reads each item in turn and, when learn, the tiny node trains on everything read so far */
function readItems(mind, items, doLearn = true) {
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
async function readItemsWith(mind, items, doLearn, reader) {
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
function readAll(mind) {
  const done = new Set(mind.readIds);
  return readItems(mind, mind.items.filter((it) => !done.has(it.id)), true);
}

// ---- the state the planner looks at -------------------------------------------------------------------------------------------
function freshBits(mind, p) {
  if (!mind.shared.fresh.has(p.id)) mind.shared.fresh.set(p.id, probe(mind.mem, p.text, 'fresh').bits);
  return mind.shared.fresh.get(p.id);
}
/** fams(mind) → the memory's familiarity with each group: the mean of (fresh − carried) / fresh over the group's probes */
function fams(mind) {
  if (mind.noFam) return Array.from({ length: G }, () => 0);   // the ablation: the planner is not shown the memory's familiarity
  return Array.from({ length: G }, (_, g) => {
    const ps = g < mind.nGroups ? mind.probes[g] : [];
    if (!ps.length || !mind.mem.snap) return 0;
    let s = 0; for (const p of ps) { const f = freshBits(mind, p); s += (f - probe(mind.mem, p.text, 'carried').bits) / f; }
    return s / ps.length;
  });
}
/** ready(mind) → how ready the mind is for each group: the tiny node's probability of the right topic on the group's probe notes, above chance */
function ready(mind) {
  const tm = mind.readIds.length ? tinyModel(mind.tiny) : null;
  return Array.from({ length: G }, (_, g) => {
    const ps = g < mind.nGroups ? mind.probes[g] : [];
    if (!ps.length || !tm) return 0;
    let s = 0; for (const p of ps) s += answer(tm.model, p.text).probs[p.topic];
    return Math.max(0, (s / ps.length - 1 / mind.K) / (1 - 1 / mind.K));
  });
}
/** stateOf(mind) → z: readiness and familiarity of each group, the reading spent, answered = 0 */
function stateOf(mind) {
  const z = startState(ready(mind), fams(mind));
  z[SPENT] = Math.min(1, mind.spent / SPENT_SCALE);
  return z;
}

/** relevance(mind, text) → how much each group is what the question is about: the nearest notes of the whole backlog (read or not), by group */
function relevance(mind, text) {
  const p = vote(mind.items, text, mind.K, 9), rel = new Float64Array(G);
  p.forEach((v, t) => { rel[mind.groupOf[t]] += v; });
  return rel;
}

// ---- practise: the mind reads its own notes in random orders and watches what its memory does ----------------------------------
/** practise(mind, { episodes, steps, seed }) → { logs, loss } and mind.world trained on what happened */
async function practise(mind, { episodes = 60, steps = 400, seed = 5, progress } = {}) {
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
async function decide(mind, question, key) {
  const z0 = stateOf(mind), rel = relevance(mind, question), goal = goalFor(z0, rel, mind.nGroups), c = await choose(mind.world, z0, goal, key);
  return { z0, rel, goal, seq: c.seq, cost: c.cost, action: c.seq[0] };
}

// ---- ask: the tiny node, the entropy gate, the big node -----------------------------------------------------------------------
/** ops(mind, text) → multiply-adds the two nodes spend on a text */
function ops(mind, text) {
  const nb = feats(text).length, nread = mind.readIds.length, q = mind.v7 && mind.v7.qs.get(text);
  const own = nb * H + H * mind.K + nread * nb;
  return { tiny: nb * mind.K + mind.K, big: own + (q ? opsOf(q.T || Math.ceil(String(text).length / 4)) : 0) };
}

// ---- vertex 7: the reader the router escalates to ---------------------------------------------------------------------------------
/** attachV7(mind, vecs) → the mind holds vertex 7's vectors for notes: vecs is a Map of note id → { q: Int8Array, s } (a note's reading by vertex 7) */
function attachV7(mind, vecs) {
  if (!mind || !(vecs instanceof Map)) return null;
  mind.v7 = mind.v7 || { vecs: new Map(), qs: new Map(), rd: null, rdN: 0 };
  for (const [id, v] of vecs) mind.v7.vecs.set(id, v);
  mind.v7.rd = null;
  return mind;
}
/** setQuestionV7(mind, text, v) → vertex 7's reading of a question, kept so that asking is exact and a saved mind answers the same */
function setQuestionV7(mind, text, v) {
  if (!mind || !mind.v7 || !v || !v.q) return null;
  mind.v7.qs.set(String(text), v);
  return mind;
}
/** v7Ready(mind) → how many of the notes the mind has read vertex 7 has read too */
function v7Ready(mind) {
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
function ask(mind, text, { force } = {}) {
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
async function respond(mind, question, { key = 1, onStep, decideFn = decide } = {}) {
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
function recallIndex(mind) {
  if (!mind.rx || mind.rx.n !== mind.items.length) mind.rx = buildIndex(mind.items);
  return mind.rx;
}
/** turn(mind, question, opts) → the whole turn: the planner reads what it needs, the question is filed (tiny node, escalated to vertex 7 when unsure), the
 *  notes are searched and the best one quoted and named (or the mind says it does not have it), and the memory then READS the question and the note it
 *  recalled, so the next turn starts from a memory that has this one in it. */
async function turn(mind, question, opts = {}) {
  const r = await respond(mind, question, opts), g = recall(recallIndex(mind), mind.items, mind.topics, question, opts.recall);
  const note = g.source ? mind.items.find((x) => x.id === g.source.id) : null, wrote = [];
  for (const t of [question, note && note.text]) if (t) { const x = memRead(mind.mem, t); if (x) wrote.push({ chars: x.n, bits: x.bits }); }
  return { ...r, recall: g, wrote };
}
return { READ_CHARS, SPENT_SCALE, PROBE_CHARS, MAX_STEPS, COORD, groupTopics, newMind, cold, nextChunk, learn, readItems, readItemsWith, readAll, fams, ready, stateOf, relevance, practise, decide, ops, attachV7, setQuestionV7, v7Ready, ask, respond, recallIndex, turn, imagine, ZK };
})();

// src/peer.mjs, inlined byte for byte (imports read the scopes above; export removed)
const PEER = (() => {
// peer.mjs — the weave talks to a second node. Two things are wired here and nothing else:
//   ALIGNMENT (platonic-stitch)  node A and node B each grow their own hidden-layer femto from their own notes, over their own view of the text.
//                                Their hidden vectors are PCA-whitened and joined by ONE orthogonal rotation fitted on a handful of
//                                notes both hold (orthogonal Procrustes). Through it B's vector reads in A's space and the other way.
//   TONGUE (emergent-language)   what the nodes say to each other is a meaning tuple over a small vocabulary; the tongue grows a dot-cube
//                                code for it from the traffic itself (the commonest pairs get a single nested cell) and every message
//                                travels as 1-byte cells.
// Pure and total: a bad input yields null, never an exception.
const { orderFeatures, charFeatures } = FC_FEAT;
const { matmul, transpose, procrustes, pcaProject, normalize, cosine, retrievalScore } = PS_KERNEL;
const { whitener } = PS_ALIGN;
const { growTongue, encodeCube, decodeCube, bitRatio } = EL_TONGUE;
const { fitHidden, feats, D, H } = TINY;

// ---- the nodes ----------------------------------------------------------------------------------------------------------------
/** viewB(text) → node B reads the order of words and the characters, not the bag of words node A reads */
function viewB(text) {
  return [...new Set([...orderFeatures(String(text ?? ''), D), ...charFeatures(String(text ?? ''), D)])].sort((a, b) => a - b);
}
/** hidden(model, idx) → the H hidden activations (ReLU) of a hidden-layer femto for the active buckets idx */
function hidden(model, idx) {
  if (!model || model.H !== H) return null;
  const a = new Float64Array(H);
  for (let j = 0; j < H; j++) a[j] = model.b1[j];
  for (const i of idx) if (i >= 0 && i < model.D) for (let j = 0; j < H; j++) a[j] += model.w1[i * H + j];
  for (let j = 0; j < H; j++) a[j] = Math.max(0, a[j] * model.s1);
  return a;
}
/** makeNode(items, K, seed, view) → a node: a hidden-layer femto over `view` (text → buckets), grown from items { text, topic } */
function makeNode(items, K, seed, view) {
  const rows = items.map((it) => ({ idx: view(it.text), y: it.topic })), m = fitHidden(rows, K, seed);
  return m && { model: m.model, view, K };
}
/** vec(node, text) → the node's hidden vector of a text */
const vec = (node, text) => hidden(node.model, node.view(text));

// ---- the stitch ---------------------------------------------------------------------------------------------------------------
const cut = (w, Y, kk) => pcaProject(w.pca, Y).map((r) => r.slice(0, kk).map((v, j) => v / w.sd[j]));
/** stitch(vecsA, vecsB, k) → { wa, wb, Q, k }: whitening for each node and ONE rotation Q taking B's whitened space onto A's, fitted on the paired anchor vectors */
function stitch(vecsA, vecsB, k) {
  if (!Array.isArray(vecsA) || vecsA.length !== vecsB.length || vecsA.length < 4) return null;
  const wa = whitener(vecsA.map((v) => Array.from(v)), k), wb = whitener(vecsB.map((v) => Array.from(v)), k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return null;
  const fa = cut(wa, vecsA.map((v) => Array.from(v)), kk), fb = cut(wb, vecsB.map((v) => Array.from(v)), kk), { Q } = procrustes(fb, fa);
  if (!Q.length) return null;
  return { wa: { pca: wa.pca, sd: wa.sd }, wb: { pca: wb.pca, sd: wb.sd }, Q, k: kk };
}
/** inA(st, vA) / bToA(st, vB) → a vector of node A / node B in A's space (B's through the rotation) */
const inA = (st, v) => cut(st.wa, [Array.from(v)], st.k)[0];
const bToA = (st, v) => matmul(cut(st.wb, [Array.from(v)], st.k), st.Q)[0];
/** inB(st, vB) / aToB(st, vA) → a vector of node B / node A in B's space (A's through the rotation turned back) */
const inB = (st, v) => cut(st.wb, [Array.from(v)], st.k)[0];
const aToB = (st, v) => matmul(cut(st.wa, [Array.from(v)], st.k), transpose(st.Q))[0];

/** centroids(vectors, labels, K) → the mean unit vector of each topic (null for a topic with no vector) */
function centroids(vectors, labels, K) {
  const c = Array.from({ length: K }, () => null);
  vectors.forEach((v, i) => { const u = normalize(v), t = labels[i]; c[t] = c[t] ? c[t].map((x, j) => x + u[j]) : u.slice(); });
  return c.map((x) => (x ? normalize(x) : null));
}
/** classify(cents, v) → { topic, sim } by cosine to the nearest centroid */
function classify(cents, v) {
  let b = -1, bs = -Infinity;
  cents.forEach((c, t) => { if (!c) return; const s = cosine(v, c); if (s > bs) { bs = s; b = t; } });
  return { topic: b, sim: bs };
}
/** retrieval(qs, pool) → { top1, top5 } of query i finding pool row i (kernel.retrievalScore) */
const retrieval = (qs, pool) => retrievalScore(qs, pool);

// ---- the tongue ---------------------------------------------------------------------------------------------------------------
const INTENTS = ['ask', 'answer', 'read', 'hold', 'ack'];
const SURE = ['unsure', 'maybe', 'likely', 'certain'];
const COST = ['tiny', 'small', 'large', 'huge'];
const MAX_TOPICS = 24;
/** vocab(K) → the four dimensions a message is made of: intent, topic (t0…), sure, cost — null past MAX_TOPICS topics */
function vocab(K) {
  if (!Number.isInteger(K) || K < 2 || K > MAX_TOPICS) return null;
  return [{ name: 'intent', values: INTENTS }, { name: 'topic', values: Array.from({ length: K }, (_, i) => 't' + i) }, { name: 'sure', values: SURE }, { name: 'cost', values: COST }];
}
/** sureOf(p) → the word for a probability */
const sureOf = (p) => (p < 0.4 ? 'unsure' : p < 0.6 ? 'maybe' : p < 0.85 ? 'likely' : 'certain');
/** costOf(ops) → the word for multiply-adds spent */
const costOf = (ops) => (ops < 2000 ? 'tiny' : ops < 20000 ? 'small' : ops < 200000 ? 'large' : 'huge');
/** msg(intent, topic, p, ops) → a meaning tuple */
const msg = (intent, topic, p, ops) => ({ intent, topic: 't' + topic, sure: sureOf(p), cost: costOf(ops) });

/** grow(dims, traffic) → the tongue's table, grown from traffic (meanings, commonest pair first so the commonest pairs earn the nested cells) */
function grow(dims, traffic) {
  if (!dims || !Array.isArray(traffic) || !traffic.length) return null;
  const count = new Map();
  for (const m of traffic) { const k = m[dims[0].name] + '|' + m[dims[1].name]; count.set(k, (count.get(k) || 0) + 1); }
  const order = traffic.map((m, i) => [m, i]).sort((a, b) => count.get(b[0][dims[0].name] + '|' + b[0][dims[1].name]) - count.get(a[0][dims[0].name] + '|' + a[0][dims[1].name]) || a[1] - b[1]).map((x) => x[0]);
  return growTongue(dims, order);
}
const FACE = ['U', 'F', 'D', 'L'];
/** pack(cells) → bytes: one byte per transmitted cell, face tag in the top two bits, the cell in the low six */
function pack(cells) {
  const out = [];
  FACE.forEach((f, i) => { if (cells[f] !== undefined) out.push((i << 6) | cells[f]); });
  return Uint8Array.from(out);
}
/** unpack(bytes) → cells */
function unpack(bytes) {
  const cells = {};
  for (const b of bytes) cells[FACE[b >> 6]] = b & 63;
  return cells;
}
/** send(table, dims, meaning) → the message as bytes · receive(table, dims, bytes) → the meaning */
const send = (table, dims, meaning) => pack(encodeCube(table, dims, meaning));
const receive = (table, dims, bytes) => decodeCube(table, dims, unpack(bytes));
/** ratio(dims, traffic, table) → how many times fewer bits than the same meanings written in words */
const ratio = (dims, traffic, table) => bitRatio(dims, traffic, table);
return { viewB, hidden, makeNode, vec, stitch, inA, bToA, inB, aToB, centroids, classify, retrieval, INTENTS, SURE, COST, MAX_TOPICS, vocab, sureOf, costOf, msg, grow, pack, unpack, send, receive, ratio };
})();

// src/bundle.mjs, inlined byte for byte (imports read the scopes above; export removed)
const BUNDLE = (() => {
// bundle.mjs — the whole mind as one file, and back. Everything that makes the mind this mind is in it: the notes, which have been read, the
// memory's carried fast weights, the tiny node's weights and their AdaGrad state, the big node, the coordinator's baseline, the planner's
// world model, the tongue's table, the second node. Float arrays travel as their exact bytes, so a mind loaded from a bundle answers,
// reads and plans exactly as the one that was saved. The bundle carries its own SHA-256; a changed byte is refused on load.
// Pure and total: a bad bundle yields null, never an exception.
const TTT = LW_TTT;
const { unpack } = FC_FEMTO;
const { sha256, hex } = SHA;
const { enc, dec } = CODEC;
const { newMind, attachV7, setQuestionV7 } = MIND;
const { toJSON: memToJSON, fromJSON: memFromJSON } = MEMORY;
const { toJSON: worldToJSON, fromJSON: worldFromJSON } = PLAN;

const FORMAT = 'the-weave/1';
const digest = (o) => hex(sha256(new TextEncoder().encode(JSON.stringify(o))));

/** toBundle(mind, extras) → the bundle (plain JSON). extras: { tongue, peer } — plain JSON from peer.mjs, carried as they are. */
function toBundle(mind, extras = {}) {
  if (!mind) return null;
  const t = mind.tiny, body = {
    format: FORMAT, seed: mind.seed, topics: mind.topics, items: mind.items.map((it) => ({ id: it.id, topic: it.topic, text: it.text })),
    model: TTT.toJSON(mind.mem.model), memory: memToJSON(mind.mem), readIds: mind.readIds.slice(), spent: mind.spent,
    tiny: { K: t.K, D: t.D, seen: t.seen, W: enc(t.W), G: enc(t.G), b: enc(t.b), Gb: enc(t.Gb) },
    big: mind.big && { bytes: enc(mind.big.bytes) }, coord: { ...mind.coord }, asked: mind.asked, escalated: mind.escalated,
    world: mind.world && worldToJSON(mind.world), tongue: extras.tongue || null, peer: extras.peer || null,
  };
  // vertex 7's readings (int8 and a scale per note, per question): only when the mind has them, so a mind without vertex 7 keeps the bytes it always had
  if (mind.v7) body.v7 = { notes: [...mind.v7.vecs].map(([id, v]) => [id, v.s, enc(v.q)]), questions: [...mind.v7.qs].map(([text, v]) => [text, v.s, v.T || 0, enc(v.q)]) };
  return { ...body, sha256: digest(body) };
}

/** fromBundle(b) → { mind, tongue, peer } or null when the bundle is not whole (wrong format, a byte changed, a shape that does not fit) */
function fromBundle(b) {
  try { return load(b); } catch { return null; }
}
function load(b) {
  if (!b) return null;
  if (b.format !== FORMAT) return null;
  const { sha256: want, ...body } = b;
  if (digest(body) !== want) return null;   // a missing or changed hash is a changed bundle
  const model = TTT.fromJSON(b.model);
  if (!model) return null;
  const mind = newMind({ model, topics: b.topics, items: b.items.map((it) => ({ ...it })), seed: b.seed });
  if (!mind) return null;
  const t = b.tiny, W = dec(t.W, Float64Array), G = dec(t.G, Float64Array), bb = dec(t.b, Float64Array), Gb = dec(t.Gb, Float64Array);
  if (!W) return null;
  if (!G) return null;
  if (!bb) return null;
  if (!Gb) return null;
  if (t.K !== mind.K) return null;
  if (W.length !== t.K * t.D) return null;
  if (G.length !== W.length) return null;
  if (bb.length !== t.K) return null;
  if (Gb.length !== t.K) return null;
  mind.tiny = { K: t.K, D: t.D, seen: t.seen, W, G, b: bb, Gb };
  mind.mem = memFromJSON(model, b.memory);
  if (!mind.mem) return null;
  mind.readIds = b.readIds.slice(); mind.spent = b.spent; mind.coord = { ...b.coord }; mind.asked = b.asked; mind.escalated = b.escalated;
  if (b.big) { const bytes = dec(b.big.bytes, Uint8Array), m = bytes && unpack(bytes); if (!m) return null; mind.big = { model: m, bytes }; }
  if (b.world) { mind.world = worldFromJSON(b.world); if (!mind.world) return null; }
  if (b.v7) {
    const vecs = new Map();
    for (const [id, sc, q] of b.v7.notes) { const a = dec(q, Int8Array); if (!a || !(sc > 0)) return null; vecs.set(id, { q: a, s: sc }); }
    attachV7(mind, vecs);
    for (const [text, sc, T, q] of b.v7.questions) { const a = dec(q, Int8Array); if (!a || !(sc > 0)) return null; setQuestionV7(mind, text, { q: a, s: sc, T }); }
  }
  return { mind, tongue: b.tongue, peer: b.peer };
}
return { FORMAT, toBundle, fromBundle };
})();

// the command line of the offline runner (everything above it is the kernels, inlined)
import { readFileSync, writeFileSync } from 'node:fs';
const args = process.argv.slice(2), flag = (k) => args.includes(k), val = (k) => { const i = args.indexOf(k); return i < 0 ? null : args[i + 1]; };
const file = args.find((x) => !x.startsWith('--') && x !== val('--ask') && x !== val('--read') && x !== val('--export') && x !== val('--force') && x !== val('--respond') && x !== val('--recall'));
if (!file) { console.error('usage: node weave-runner.mjs mind.json [--ask "text" [--force tiny|big]] [--respond "text"] [--recall "question"] [--read notes.txt] [--export out.json] [--json]'); process.exit(2); }
const loaded = BUNDLE.fromBundle(JSON.parse(readFileSync(file, 'utf8')));
if (!loaded) { console.error('that file is not a whole weave mind (wrong format, or a byte changed)'); process.exit(1); }
const mind = loaded.mind, J = flag('--json'), say = (o, human) => console.log(J ? JSON.stringify(o) : human);
if (val('--read')) {
  const fresh = TEXT.parseCorpus(readFileSync(val('--read'), 'utf8')), top = new Map(mind.topics.map((t, i) => [t, i])), add = [];
  for (const it of fresh.items) { const t = top.get(fresh.topics[it.topic]); if (t !== undefined) add.push({ id: mind.items.length + add.length, topic: t, text: it.text }); }
  for (const it of add) { it.idx = TINY.feats(it.text); }
  mind.items.push(...add);
  const r = MIND.readItems(mind, add, true);
  say({ read: add.length, bits: r.bits }, `read ${add.length} notes into the mind (${r.bits.toFixed(3)} bits per character)`);
}
if (val('--ask')) {
  const o = MIND.ask(mind, val('--ask'), val('--force') ? { force: val('--force') } : {});
  if (!o) say(null, 'the mind has read nothing yet'); else say({ topic: o.topic, p: o.p, h: o.h, escalated: o.escalated }, `${mind.topics[o.topic]} · ${(100 * o.p).toFixed(0)}% sure · ${o.escalated ? 'the big node answered' : 'the tiny node answered'}`);
}
if (val('--recall')) {
  const g = RECALL.recall(MIND.recallIndex(mind), mind.items, mind.topics, val('--recall'));
  say({ refused: g.refused, answer: g.answer, source: g.source }, g.answer);
}
if (val('--respond')) {
  const r = await MIND.respond(mind, val('--respond'), {});
  say(r, `${r.trace.map((t) => t.action).join(' → ')} → ${r.answer ? mind.topics[r.answer.topic] : 'no answer'}`);
}
if (val('--export')) writeFileSync(val('--export'), JSON.stringify(BUNDLE.toBundle(mind, { tongue: loaded.tongue, peer: loaded.peer })));
