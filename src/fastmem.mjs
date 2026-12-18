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
import { runner as gated } from '../vendor/organs/live-weights/fused.mjs';

export const TOL = 1e-3;   // the largest difference of a logit (or a carried number) from the gated kernel that the page accepts

/** tables(model) → the per-character projections for a ttt/frozen model: PK, PV, PQ [S][V*d], PG [3][S][V]; null for any other model */
export function tables(model) {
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
export function fastRunner(model, opt = {}) {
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
export const engineOf = (name) => (name === 'gated' ? gated : (model, opt) => fastRunner(model, opt) || gated(model, opt));

/** agree(model, ids, tol) → { ok, logit, state }: the gated kernel and the fast runner read the same characters (ids, scored after each) and the largest difference of any logit and of any carried number is compared with tol (TOL) */
export function agree(model, ids, tol = TOL) {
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
