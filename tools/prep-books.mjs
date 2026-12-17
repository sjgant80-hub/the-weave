// prep-books.mjs — the public-domain books, cleaned the way the weave reads text, and split by book so no book is in two bins.
//   bin 'train'  (pg hash 0..7)  trains the memory model        bin 'dev' (8) tunes the build        bin 'seal' (9) is touched only by the sealed run
// Reading form: one line per paragraph. Hard-wrapped lines are joined with a space, a blank line becomes one newline.
// Usage: node tools/prep-books.mjs <booksDir> <outDir>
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
  const index = { train: [], dev: [], seal: [] }, bufs = { train: [], dev: [], seal: [] };
  for (const f of readdirSync(dir).filter((x) => /^pg\d+\.txt$/.test(x)).sort()) {
    const raw = readFileSync(`${dir}/${f}`, 'utf8'), title = (raw.match(/Title:\s*([^\n]+)/) || [, f])[1].trim();
    const paras = paragraphs(body(raw)); if (paras.length < 30) continue;
    const text = paras.join('\n') + '\n';
    const bin = binOf(f), b = Buffer.from(text.split('').map((c) => { const k = c.charCodeAt(0); return k >= 32 && k <= 126 ? k - 32 : k === 10 ? 95 : 96; }));
    index[bin].push({ pg: f.replace('.txt', ''), title, chars: b.length, paragraphs: paras.length, at: bufs[bin].reduce((a, x) => a + x.length, 0) });
    bufs[bin].push(b);
  }
  for (const k of Object.keys(bufs)) { writeFileSync(`${out}/${k}.u8`, Buffer.concat(bufs[k])); }
  writeFileSync(`${out}/index.json`, JSON.stringify(index));
  for (const k of Object.keys(index)) console.log(k, index[k].length, 'books', index[k].reduce((a, x) => a + x.chars, 0), 'chars');
}
