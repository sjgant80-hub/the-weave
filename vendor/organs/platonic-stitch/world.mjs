// world.mjs — the procedural WORLD the JEPAs are trained on: finite scene states z, rendered two ways (a 16×16 RGB image and a
// text caption), each rendering carrying a NUISANCE of its own modality (camera shift, jitter, hue, background, noise for images;
// words, clause order, filler for captions) drawn independently of the state. This is the finite world of Balestriero & LeCun
// (arXiv 2610.39302, Section 2.3): every state has many observations, so "two observations of one scene" is well defined.
// Pure: seeded rng in, arrays out; no DOM, no canvas (the page paints the very same pixel arrays).
import { mulberry32, sampleIdx } from './kernel.mjs';

export const SHAPES = ['circle', 'square', 'triangle', 'cross', 'diamond', 'ring'];
export const COLOURS = ['red', 'green', 'blue', 'yellow', 'purple'];
export const REL = ['horizontal', 'vertical'];
export const N_TYPES = SHAPES.length * COLOURS.length;          // 30 object types
export const N_STATES = 2 * N_TYPES * N_TYPES;                  // orientation × first object × second object = 1800
export const IMG = 16;
export const IMG_DIM = IMG * IMG * 3;
export const MAX_LEN = 20;

const BASE_RGB = [[1, 0.1, 0.1], [0.1, 0.8, 0.15], [0.15, 0.25, 1], [1, 0.9, 0.1], [0.7, 0.1, 0.85]];

// ---- states -------------------------------------------------------------------------------------------------------
function stateOf(orient, t1, t2) { return (orient * N_TYPES + t1) * N_TYPES + t2; }
export function decodeState(s) {
  const v = Number.isInteger(s) && s >= 0 && s < N_STATES ? s : 0;
  const t2 = v % N_TYPES, r = (v - t2) / N_TYPES, t1 = r % N_TYPES, orient = (r - t1) / N_TYPES;
  return { orient, a: { shape: Math.floor(t1 / COLOURS.length), colour: t1 % COLOURS.length }, b: { shape: Math.floor(t2 / COLOURS.length), colour: t2 % COLOURS.length } };
}
// Deterministic split of the 1800 states into train / val / test by a seed: the test states are NEVER trained on.
export function splitStates(seed, nVal = 300, nTest = 300) {
  const idx = sampleIdx(N_STATES, N_STATES, mulberry32(seed));
  return { test: idx.slice(0, nTest), val: idx.slice(nTest, nTest + nVal), train: idx.slice(nTest + nVal) };
}
export function attributes(s) { const d = decodeState(s); return [d.orient, d.a.shape, d.a.colour, d.b.shape, d.b.colour]; }

// ---- images -------------------------------------------------------------------------------------------------------
export function shapeContains(shape, dx, dy, r) {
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
export function corruptImage(px, rng) {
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
export const SPECIAL = ['[PAD]', '[EOS]', '[M]'];
const WORDS = new Set(['the', 'is', 'to', 'on', 'of', 'in']);
for (const g of [...SHAPE_WORDS, ...COLOUR_WORDS, LEFT, RIGHT, ABOVE, BELOW, OPENERS]) for (const w of g.flat ? g.flat() : g) WORDS.add(w);
for (const v of VERBS) WORDS.add(v);
export const VOCAB = [...SPECIAL, ...[...WORDS].sort()];
export const V = VOCAB.length;
const ID = new Map(VOCAB.map((w, i) => [w, i]));
export const PAD = 0, EOS = 1, MASK = 2;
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
export function decodeTokens(ids) {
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
export function prefixOf(ids, t) { return Int32Array.from({ length: MAX_LEN }, (_, i) => (i < t ? ids[i] ?? PAD : PAD)); }

// ---- own-data text (the product path): tokenise a user's descriptions with a vocabulary built from their own corpus ------
export function tokenizeWords(text) { return typeof text === 'string' ? (text.toLowerCase().match(/[a-z0-9']+/g) || []) : []; }
export function buildVocab(texts, maxWords = 400) {
  const count = new Map();
  for (const t of Array.isArray(texts) ? texts : []) for (const w of tokenizeWords(t)) count.set(w, (count.get(w) || 0) + 1);
  const words = [...count.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, maxWords).map((e) => e[0]);
  return [...SPECIAL, ...words];
}
export function encodeText(text, vocab, maxLen = MAX_LEN) {
  const map = new Map((Array.isArray(vocab) ? vocab : []).map((w, i) => [w, i])), out = new Int32Array(maxLen).fill(PAD);
  const ws = tokenizeWords(text).slice(0, maxLen - 1);
  ws.forEach((w, i) => { out[i] = map.has(w) ? map.get(w) : MASK; });          // unknown word → [M]
  out[ws.length] = EOS;
  return out;
}

// Read a caption back into the state it describes (or -1). Used to check that every caption really names its scene, and by the page
// to score a retrieved caption against the scene it was retrieved for.
export function parseCaption(ids) {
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
export { captionLengthSafe as captionLength, captionTokensSafe as captionTokens, gaussSafe as gauss, maskedSpanSafe as maskedSpan, prefixContinuationSafe as prefixContinuation, renderImageSafe as renderImage, stateOfSafe as stateOf };
