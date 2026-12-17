// tape.mjs — reverse-mode automatic differentiation that can differentiate its own gradients (double backprop).
// Every node is a row-major matrix (r × c) of Float64. Every op's backward rule is written in these same ops, so when a
// gradient is taken with { create: true } the gradient is itself recorded on the tape and can be differentiated again.
// That is what a test-time-training layer needs: its forward pass takes a gradient step on its own fast weights, and the
// outer loop has to backpropagate THROUGH that step (second derivatives of tanh, products of the inputs, and all).
// Pure: no DOM, no I/O. Malformed input at the exported edge yields null, never an exception.
import { gemm } from './nn.mjs';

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
export const leaf = safe(leafRaw);
export const fill = safe(fillRaw);
export const add = safe(addRaw);
export const sub = safe(subRaw);
export const mul = safe(mulRaw);
export const div = safe(divRaw);
export const matmul = safe(matmulRaw);
export const tanh = safe(tanhRaw);
export const sigmoid = safe(sigmoidRaw);
export const exp = safe(expRaw);
export const log = safe(logRaw);
export const sqrt = safe(sqrtRaw);
export const rows = safe(rowsRaw);
export const scatter = safe(scatterRaw);
export const sumTo = safe(sumToRaw);
export const expand = safe(expandRaw);
export const sum = safe(sumRaw);
export const stack = safe(stackRaw);
export const sliceRows = safe(sliceRowsRaw);
export const padRows = safe(padRowsRaw);
export const grad = safe(gradRaw);
export const noGrad = safe(noGradRaw);
export default { leaf, fill, add, sub, mul, div, matmul, tanh, sigmoid, exp, log, sqrt, rows, scatter, sumTo, expand, sum, stack, sliceRows, padRows, grad, noGrad };
