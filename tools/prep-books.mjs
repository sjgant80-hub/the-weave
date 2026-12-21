// prep-books.mjs — the public-domain books, cleaned the way the weave reads text, and split by book so no book is in two bins.
//   bin 'train'  (pg hash 0..7)  trains the memory model        bin 'dev' (8) tunes the build        bin 'seal' (9) is touched only by the sealed run
// Reading form: one line per paragraph. Hard-wrapped lines are joined with a space, a blank line becomes one newline.
// Usage: node tools/prep-books.mjs <booksDir> <outDir> [--r4]
import { readFileSync, readdirSync, writeFileSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
export const binOf = (pg) => { const n = Number(String(pg).replace(/\D/g, '')); return ((Math.imul(n, 2654435761) >>> 0) % 10) < 8 ? 'train' : ((Math.imul(n, 2654435761) >>> 0) % 10) === 8 ? 'dev' : 'seal'; };
export function body(raw) {
  const s = raw.replace(/\r\n/g, '\n'), a = s.search(/\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n/), b = s.search(/\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG/);
  const from = a < 0 ? 0 : s.indexOf('\n', a) + 1, to = b < 0 ? s.length : b;
  return s.slice(from, to);
}
export function paragraphs(text) {
  return text.split(/\n\s*\n/).map((p) => p.replace(/\s+/g, ' ').trim()).filter((p) => p.length >= 40);
}
if (process.argv[1] && process.argv[1].endsWith('prep-books.mjs')) {
  const [dir, out] = process.argv.slice(2); mkdirSync(out, { recursive: true });
  // round 4: eight books of the train bin (at least 250 paragraphs, first by SHA-256 of 'r4:' + the book) are held OUT of training, so that the retrained memory model has a
  // fresh sealed set: the bin 'r4'. `node tools/prep-books.mjs <dir> <out> --r4` writes it; without --r4 the bins are round 3's.
  const R4 = process.argv.includes('--r4'), r4set = new Set(), dropped = new Set();
  const files = readdirSync(dir).filter((x) => /^pg\d+\.txt$/.test(x)).sort();
  if (R4) {
    const cands = [];
    for (const f of files) { if (binOf(f) !== 'train') continue; const raw = readFileSync(`${dir}/${f}`, 'utf8'); if (paragraphs(body(raw)).length >= 250) cands.push([createHash('sha256').update('r4:' + f.replace('.txt', '')).digest('hex'), f]); }
    cands.sort((x, y) => (x[0] < y[0] ? -1 : 1));
    // two books with one title (an edition twice) must not be two topics, and a twin left in training would not be fresh: the first of a title is held out, its twins are dropped
    const norm = (f) => { const raw = readFileSync(`${dir}/${f}`, 'utf8'); return ((raw.match(/Title:\s*([^\n]+)/) || [, f])[1].trim().toLowerCase().replace(/[^a-z0-9]+/g, ' ').slice(0, 30)); };
    const taken = new Set();
    for (const [, f] of cands) { if (r4set.size >= 8) break; const t = norm(f); if (taken.has(t)) continue; taken.add(t); r4set.add(f); }
    for (const f of files) if (!r4set.has(f) && taken.has(norm(f))) dropped.add(f);
  }
  const index = { train: [], dev: [], seal: [], ...(R4 ? { r4: [] } : {}) }, bufs = { train: [], dev: [], seal: [], ...(R4 ? { r4: [] } : {}) };
  for (const f of files) {
    const raw = readFileSync(`${dir}/${f}`, 'utf8'), title = (raw.match(/Title:\s*([^\n]+)/) || [, f])[1].trim();
    const paras = paragraphs(body(raw)); if (paras.length < 30 || dropped.has(f)) continue;
    const text = paras.join('\n') + '\n';
    const bin = r4set.has(f) ? 'r4' : binOf(f), b = Buffer.from(text.split('').map((c) => { const k = c.charCodeAt(0); return k >= 32 && k <= 126 ? k - 32 : k === 10 ? 95 : 96; }));
    index[bin].push({ pg: f.replace('.txt', ''), title, chars: b.length, paragraphs: paras.length, at: bufs[bin].reduce((a, x) => a + x.length, 0) });
    bufs[bin].push(b);
  }
  for (const k of Object.keys(bufs)) { writeFileSync(`${out}/${k}.u8`, Buffer.concat(bufs[k])); }
  writeFileSync(`${out}/index.json`, JSON.stringify(index));
  for (const k of Object.keys(index)) console.log(k, index[k].length, 'books', index[k].reduce((a, x) => a + x.chars, 0), 'chars');
}
