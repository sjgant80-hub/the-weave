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
export const OUT = '/enc/encoder/layer.3/output/LayerNorm/Add_1_output_0';   // chosen on the development books, before the seal
export const DIM = 1024;
export const NEIGHBOURS = 7;
export const MAXLEN = 64;

const varint = (n) => { const o = []; for (;;) { const b = n & 0x7f; n = Math.floor(n / 128); if (n) o.push(b | 0x80); else { o.push(b); return o; } } };
const field = (tag, bytes) => [tag, ...varint(bytes.length), ...bytes];

/** tail(name) → the bytes of a ModelProto holding only a graph with one more output called `name` (float tensor) */
export function tail(name) {
  if (typeof name !== 'string' || !name.length || name.length > 200) return null;
  const nm = Array.from(new TextEncoder().encode(name));
  const info = field(0x62, [...field(0x0a, nm), ...field(0x12, field(0x0a, [0x08, 0x01]))]);   // GraphProto.output: ValueInfoProto{ name, type: tensor float }
  return Uint8Array.from(field(0x3a, info));                                                    // ModelProto.graph
}

/** withOutput(bytes, name) → the model bytes with the tail appended, a new array (the input is left alone), or null */
export function withOutput(bytes, name) {
  const t = tail(name);
  if (!t || !(bytes instanceof Uint8Array) || !bytes.length) return null;
  const out = new Uint8Array(bytes.length + t.length); out.set(bytes, 0); out.set(t, bytes.length);
  return out;
}

/** pool(data, T, D) → the mean over T tokens of D-wide states laid out token after token, as Float32Array(D); null when data is too short */
export function pool(data, T, D = DIM) {
  if (!data || !Number.isInteger(T) || T < 1 || !Number.isInteger(D) || D < 1 || data.length < T * D) return null;
  const m = new Float32Array(D);
  for (let t = 0; t < T; t++) for (let j = 0; j < D; j++) m[j] += data[t * D + j];
  for (let j = 0; j < D; j++) m[j] /= T;
  return m;
}

/** quant(v) → { q: Int8Array, s } with v ≈ q × s (s = the largest absolute value / 127), or null */
export function quant(v) {
  if (!v || !v.length) return null;
  let mx = 0; for (let i = 0; i < v.length; i++) { const a = Math.abs(v[i]); if (!Number.isFinite(a)) return null; if (a > mx) mx = a; }
  const s = mx > 0 ? mx / 127 : 1, q = new Int8Array(v.length);
  for (let i = 0; i < v.length; i++) q[i] = Math.round(v[i] / s);
  return { q, s };
}
/** dequant({ q, s }) → Float32Array */
export function dequant(x) {
  if (!x || !x.q || !(x.s > 0)) return null;
  const v = new Float32Array(x.q.length); for (let i = 0; i < v.length; i++) v[i] = x.q[i] * x.s;
  return v;
}

const unit = (v) => { let s = 1e-9; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; s = Math.sqrt(s); const o = new Float32Array(v.length); for (let i = 0; i < v.length; i++) o[i] = v[i] / s; return o; };

/** fitReader(vecs, ys, K) → the reader over the notes' vectors (quantised { q, s } each): the mean and spread of each dimension, and every note as a
 *  unit vector of its standardised self; null unless there are notes and every label is a topic below K */
export function fitReader(vecs, ys, K) {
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
export function readerAnswer(rd, qv, k = NEIGHBOURS) {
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
export function opsOf(tokens, layers = 3, d = DIM) {
  const T = Math.max(0, Math.floor(tokens) || 0);
  return layers * (12 * d * d * T + 2 * T * T * d);
}
