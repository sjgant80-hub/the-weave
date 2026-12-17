// corpus.mjs — a test corpus from the public-domain books: a few books as topics, a seeded sample of paragraphs from each, written the
// way a person would hand it over ("### FILE <title>" then paragraphs). Used by the development runs and the sealed run, never by the page.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { body, paragraphs, binOf } from './prep-books.mjs';
import { rng32 } from '../vendor/organs/live-weights/nn.mjs';
const sha = (s) => createHash('sha256').update(s).digest();
export const BOOKS = process.env.WEAVE_BOOKS || `${process.env.HOME || process.env.USERPROFILE}/.si-didy/patterns/sources/books/txt`;
// pickBooks(index, bin, seed, n, minParas): the books of a bin with at least minParas paragraphs, ordered by sha256(seed:pg), the first n
export function pickBooks(index, bin, seed, n, minParas) {
  return index[bin].filter((b) => b.paragraphs >= minParas).map((b) => ({ b, k: sha(`${seed}:${b.pg}`).toString('hex') })).sort((x, y) => (x.k < y.k ? -1 : 1)).slice(0, n).map((x) => x.b);
}
export function bookParagraphs(pg) {
  if (binOf(pg) === undefined) throw new Error('pg');
  return paragraphs(body(readFileSync(`${BOOKS}/${pg}.txt`, 'utf8')));
}
// sample(pg, n, seed, lo, hi): n paragraphs of length lo..hi in a seeded order, ids stable
export function sample(pg, n, seed, lo = 150, hi = 700) {
  const ok = bookParagraphs(pg).filter((p) => p.length >= lo && p.length <= hi), r = rng32(seed), a = ok.map((p, i) => [p, i]);
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a.slice(0, n).map(([p]) => p);
}
export function corpusText(books, perBook, seed) {
  return books.map((b, i) => `### FILE ${b.title.replace(/[#\n]/g, ' ').slice(0, 50)}\n\n${sample(b.pg, perBook, seed + i).join('\n\n')}\n`).join('\n');
}
