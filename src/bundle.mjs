// bundle.mjs — the whole mind as one file, and back. Everything that makes the mind this mind is in it: the notes, which have been read, the
// memory's carried fast weights, the tiny node's weights and their AdaGrad state, the big node, the coordinator's baseline, the planner's
// world model, the tongue's table, the second node. Float arrays travel as their exact bytes, so a mind loaded from a bundle answers,
// reads and plans exactly as the one that was saved. The bundle carries its own SHA-256; a changed byte is refused on load.
// Pure and total: a bad bundle yields null, never an exception.
import TTT from '../vendor/organs/live-weights/ttt.mjs';
import { unpack } from '../vendor/organs/femto-cube/femto.mjs';
import { sha256, hex } from '../vendor/light/sha256.mjs';
import { enc, dec } from './codec.mjs';
import { newMind, attachV7, setQuestionV7 } from './mind.mjs';
import { toJSON as memToJSON, fromJSON as memFromJSON } from './memory.mjs';
import { toJSON as worldToJSON, fromJSON as worldFromJSON } from './plan.mjs';

export const FORMAT = 'the-weave/1';
const digest = (o) => hex(sha256(new TextEncoder().encode(JSON.stringify(o))));

/** toBundle(mind, extras) → the bundle (plain JSON). extras: { tongue, peer } — plain JSON from peer.mjs, carried as they are. */
export function toBundle(mind, extras = {}) {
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
export function fromBundle(b) {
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
