// memory.mjs — the weave's memory: live-weights' test-time-training layer (fused.mjs, the gated kernel) read through the weave's
// own turn discipline. A memory is one fast state (the layer's rewritten weights, their momentum, the last few characters) that is
// carried from turn to turn: reading a turn rewrites it; asking about a text reads a COPY and leaves it as it was.
// Pure and total: a bad input yields null, never an exception.
import { engineOf } from './fastmem.mjs';
import { encode } from '../vendor/organs/live-weights/tasks.mjs';
import { reading } from './text.mjs';
import { enc, dec } from './codec.mjs';

/** newMemory(model, engine) → an empty memory over a live-weights text model (kind 'ttt'), or null. engine: 'fast' (fastmem.mjs, the default) or
 *  'gated' (the vendored kernel itself); the page holds the fast one to the gated one when it loads and falls back to it if they differ. */
export function newMemory(model, engine = 'fast') {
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
export function read(mem, text) {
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
export function probe(mem, text, mode) {
  const ids = form(text);
  if (!mem || !ids || ids.length < 2 || !['carried', 'fresh', 'frozen'].includes(mode)) return null;
  const r = engineOf(mem.engine)({ ...mem.model, kind: mode === 'frozen' ? 'frozen' : 'ttt' }, { f32: true, from: mode === 'carried' ? mem.snap || undefined : undefined });
  if (!r) return null;
  const w = walk(r, ids);
  return { bits: w.nats / w.n / BITS, n: w.n, right: w.right };
}

/** familiarity(mem, text) → how much the memory helps with this text: (fresh − carried) / fresh bits per character, 0 for an empty
 *  memory; positive when what the memory holds makes the text easier than reading it cold */
export function familiarity(mem, text) {
  if (!mem || !mem.snap) return 0;
  const a = probe(mem, text, 'carried'), b = probe(mem, text, 'fresh');
  return a && b ? (b.bits - a.bits) / b.bits : 0;
}


/** toJSON(mem) → the carried state as plain JSON (Float32 as base64: exact), without the model */
export function toJSON(mem) {
  if (!mem) return null;
  const s = mem.snap;
  return { chars: mem.chars, turns: mem.turns, snap: s && { M1: enc(s.M1), M2: enc(s.M2), S1: enc(s.S1), S2: enc(s.S2), hist: enc(s.hist), filled: s.filled, recent: [...s.recent] } };
}

/** fromJSON(model, j) → the memory over `model` carrying the state j, or null */
export function fromJSON(model, j, engine = 'fast') {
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
