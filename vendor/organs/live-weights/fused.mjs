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
export const runner = safe(runnerRaw);
export const runSeq = safe(runSeqRaw);
export const stateBytes = safe(stateBytesRaw);
export const top = safe(argmax);
