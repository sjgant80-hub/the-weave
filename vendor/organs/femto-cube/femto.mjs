import { viewFeatures, N_VIEWS } from './featurize.mjs';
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
export const MAGIC = Object.freeze([0x46, 0x4d, 0x54, 0x31]); // "FMT1"
export const HEADER = 11;

const finitePos = (x) => typeof x === 'number' && Number.isFinite(x) && x > 0;
const shapeOk = (K, D) => Number.isInteger(K) && Number.isInteger(D) && K >= 2 && K <= 255 && D >= 1 && D <= 65535;

/** quantize(wFloat, bFloat, K, D) → { K, D, scale, bias:Int8Array, w:Int8Array } | null. One shared scale = max|value| / 127. */
export function quantize(wf, bf, K, D) {
  if (!shapeOk(K, D) || !wf || !bf || wf.length !== K * D || bf.length !== K) return null;
  let mx = 0;
  for (const v of wf) mx = Math.max(mx, Math.abs(v));
  for (const v of bf) mx = Math.max(mx, Math.abs(v));
  if (!Number.isFinite(mx)) return null;
  const scale = mx === 0 ? 1 : mx / 127;
  return { K, D, scale: Math.fround(scale), bias: Int8Array.from(bf, (v) => Math.round(v / scale)), w: Int8Array.from(wf, (v) => Math.round(v / scale)) };
}

/** pack(model) → Uint8Array | null   (a model with an H is a hidden-layer FMT2 model) */
export function pack(m) {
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
export function unpack(bytes) {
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
export function predict(m, idxs, text) {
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
export const MAGIC2 = Object.freeze([0x46, 0x4d, 0x54, 0x32]); // "FMT2"
export const HEADER2 = 17; // magic 4, K u8, D u16, H u16, s1 f32, s2 f32
const shape2Ok = (K, D, H) => shapeOk(K, D) && Number.isInteger(H) && H >= 1 && H <= 65535;

/** quantizeHidden({ w1, b1, w2, b2 }, K, D, H) → model | null. w1 is feature-major (D*H: bucket i, unit j at i*H+j), w2 is K*H (label k, unit j at k*H+j).
 *  One shared scale per layer = max|value| / 127. */
export function quantizeHidden(f, K, D, H) {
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
export const MAGIC3 = Object.freeze([0x46, 0x4d, 0x54, 0x33]); // "FMT3"
export const FOLD_PRODUCT = 0;
export const FOLD_VOTE = 1;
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
export const MAGIC4 = Object.freeze([0x46, 0x4d, 0x54, 0x34]); // "FMT4"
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
export const MAGIC5 = Object.freeze([0x46, 0x4d, 0x54, 0x35]); // "FMT5"
export const STITCH_ROTATE = 0;
export const STITCH_VOTE = 1;
export const ORTHO_TOL = 2 ** -10; // how far from orthogonal (R^T R = I) a stored map may be (about 0.001, a power of two so a test can sit exactly on it): float32 rounding is ~1e-7, so this refuses anything that is not a rotation or a reflection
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
export const MAGIC6 = Object.freeze([0x46, 0x4d, 0x54, 0x36]); // "FMT6"
export const CUBE_MEAN = 0;
export const CUBE_GEP = 1;
export const CUBE_VOTE = 2;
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
export const MAGIC7 = Object.freeze([0x46, 0x4d, 0x54, 0x37]); // "FMT7"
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
