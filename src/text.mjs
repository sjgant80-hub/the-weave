// text.mjs — the user's own material, read into items and topics. Pure: strings in, plain objects out. Never throws.
//   A topic starts at a line  "# Name" / "## Name" / "== Name ==" / "Topic: Name" / "### FILE name"  (the page puts one
//   "### FILE name" line before each dropped file). An item is one paragraph (a block between blank lines) inside a topic.
//   The reading form of an item is what the memory reads: one line, single spaces.
export const MIN_ITEM = 24;       // a paragraph shorter than this is a heading or a fragment, not an item
export const MAX_ITEM = 1200;     // a longer paragraph is cut here (the memory reads a turn at a time)

/** hash32(s) → FNV-1a, uint32 */
export function hash32(s) {
  let h = 0x811c9dc5;
  const t = String(s);
  for (let i = 0; i < t.length; i++) { h ^= t.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return h >>> 0;
}

/** reading(text) → the item as the memory reads it: whitespace collapsed to single spaces, trimmed, cut at MAX_ITEM */
export function reading(text) {
  return String(text ?? '').replace(/\s+/g, ' ').trim().slice(0, MAX_ITEM);
}

const HEAD = [/^#{1,3}\s*FILE\s+(.+)$/i, /^#{1,3}\s+(.+)$/, /^==+\s*(.+?)\s*==+$/, /^Topic:\s*(.+)$/i];
/** headingOf(line) → the topic name a line starts, or null */
export function headingOf(line) {
  const l = String(line ?? '').trim();
  for (const re of HEAD) { const m = l.match(re); if (m && m[1].trim()) return m[1].trim().slice(0, 60); }
  return null;
}

/** parseCorpus(text) → { topics: [name], items: [{ id, topic, text }], skipped } — topic is an index into topics.
 *  A paragraph before any heading goes to the topic "notes". A topic with no item is dropped. */
export function parseCorpus(text) {
  const names = [], items = [];
  let cur = null, buf = [], skipped = 0;
  const topicIndex = (name) => { let i = names.indexOf(name); if (i < 0) { names.push(name); i = names.length - 1; } return i; };
  const flush = () => {
    const t = reading(buf.join(' '));
    buf = [];
    if (!t) return;
    if (t.length < MIN_ITEM) { skipped++; return; }
    if (cur === null) cur = topicIndex('notes');
    items.push({ id: items.length, topic: cur, text: t });
  };
  for (const raw of String(text ?? '').replace(/\r\n?/g, '\n').split('\n')) {
    const h = headingOf(raw);
    if (h !== null) { flush(); cur = topicIndex(h); continue; }
    if (raw.trim() === '') { flush(); continue; }
    buf.push(raw.trim());
  }
  flush();
  const used = [...new Set(items.map((x) => x.topic))].sort((a, b) => a - b), remap = new Map(used.map((t, i) => [t, i]));
  return { topics: used.map((t) => names[t]), items: items.map((x, i) => ({ id: i, topic: remap.get(x.topic), text: x.text })), skipped };
}

/** holdout(items, seed, every) → { read, held } — an item is held out when hash32(seed:id) % every === 0, so the same
 *  corpus always splits the same way and every topic keeps most of its items */
export function holdout(items, seed, every) {
  const read = [], held = [];
  for (const it of items) (hash32(`${seed}:${it.id}`) % every === 0 ? held : read).push(it);
  return { read, held };
}

/** byTopic(items, K) → K arrays, the items of each topic in order */
export function byTopic(items, K) {
  const out = Array.from({ length: K }, () => []);
  for (const it of items) if (it.topic >= 0 && it.topic < K) out[it.topic].push(it);
  return out;
}

/** chunks(items, size) → the items cut into turns of about `size` characters (a turn never splits an item) */
export function chunks(items, size) {
  const out = [];
  let cur = [], n = 0;
  for (const it of items) {
    cur.push(it); n += it.text.length + 1;
    if (n >= size) { out.push(cur); cur = []; n = 0; }
  }
  if (cur.length) out.push(cur);
  return out;
}

/** shuffled(xs, rng) → a copy in a seeded order (Fisher–Yates; rng() in [0, 1)) */
export function shuffled(xs, rng) {
  const a = xs.slice();
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
