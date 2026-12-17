// tasks.mjs — the token streams the models are trained and judged on, each from a seed so every stream can be re-made.
//   needle   a haystack of filler words with one or more key→value pairs hidden in it; at the end, "? key" asks for its value
//   rules    a stream of pairs a→R(a) under a rule R drawn fresh for every stream; partway through, R is replaced by a new rule
//            in which every symbol's answer changes. The model must pick the rule up from the stream itself.
//   text     characters: any text, as the model reads it (printable ASCII, newline, and one "other" symbol)
// Pure: no DOM, no I/O. Malformed input at the exported edge yields null.
import { rng32 } from './nn.mjs';

export const NEEDLE = { NF: 32, NK: 16, NV: 16 };
const nd = NEEDLE;
export const NEEDLE_V = nd.NF + nd.NK + nd.NV + 1;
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

export const RULES = { NA: 8 };
export const RULES_V = 2 * RULES.NA;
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
export const TEXT_V = 97;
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
export const needle = safe(needleRaw);
export const rules = safe(rulesRaw);
export const encode = safe(encodeRaw);
export const decode = safe(decodeRaw);
export const textSeq = safe(textSeqRaw);
