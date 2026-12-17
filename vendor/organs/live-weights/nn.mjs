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
export function lrAt(step, total, rate, warm = 50) {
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
export const gemm = safe(gemmRaw);
export const adamStep = safe(adamStepRaw);
export const rng32 = safe(rng32Raw);
export const randn = safe(randnRaw);
