// bpe.mjs — ROUND 9. The byte-level BPE tokenizer of vertex 7 (RoBERTa's: GPT-2 byte-to-unicode table, GPT-2 pre-tokenizer pattern, merges by rank), in plain JS, so that the
// browser and the scoring run feed vertex 7 EXACTLY the token ids it was trained on (checked id for id against the Hugging Face tokenizer, test/bpe.test.mjs). No I/O, no model:
// it is given the vocabulary (token -> id) and the merges text. Pure and total: never throws.
const PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
export const BOS = 0, PAD = 1, EOS = 2, UNK = 3;

/** byteTable() → the 256-entry byte -> printable unicode character table of GPT-2 */
export function byteTable() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const t = new Array(256);
  for (const b of bs) t[b] = String.fromCharCode(b);
  let n = 0;
  for (let b = 0; b < 256; b++) if (t[b] === undefined) t[b] = String.fromCharCode(256 + n++);
  return t;
}

/** makeTokenizer(vocab, mergesText) → { encode(text, maxlen) → ids } | null. vocab: { token: id }; mergesText: the merges.txt lines "a b" (line i has rank i) */
export function makeTokenizer(vocab, mergesText) {
  if (!vocab || typeof vocab !== 'object' || typeof mergesText !== 'string') return null;
  // the merges in rank order (line i has rank i; RoBERTa's "#version" header is a harmless rank-0 entry no pair of real tokens can equal)
  const merges = mergesText.split('\n').map((l) => l.trimEnd().split(' ')), rank = new Map(merges.map((m, i) => [m.join(' '), i]));
  const table = byteTable(), enc = new TextEncoder(), cache = new Map();
  const bpe = (word) => {
    if (cache.has(word)) return cache.get(word);
    let parts = [...word];
    for (;;) {
      const found = []; // the ranks of every adjacent pair that is a merge
      for (let i = 0; i + 1 < parts.length; i++) { const r = rank.get(parts[i] + ' ' + parts[i + 1]); if (r !== undefined) found.push(r); }
      if (found.length === 0) break;
      const [a, b] = merges[Math.min(...found)], next = []; // the best-ranked merge, applied to every occurrence at once
      for (let i = 0; i < parts.length; i++) {
        if (parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++; } else next.push(parts[i]);
      }
      parts = next;
    }
    const ids = parts.map((p) => (Object.hasOwn(vocab, p) ? vocab[p] : UNK));
    cache.set(word, ids);
    return ids;
  };
  return {
    /** encode(text, maxlen) → [BOS, ...tokens (at most maxlen - 2), EOS] */
    encode(text, maxlen) {
      const ids = [];
      for (const m of String(text).matchAll(PAT)) ids.push(...bpe(Array.from(enc.encode(m[0]), (b) => table[b]).join('')));
      const cap = Number.isInteger(maxlen) && maxlen >= 2 ? maxlen - 2 : ids.length;
      return [BOS, ...ids.slice(0, cap), EOS];
    },
  };
}
