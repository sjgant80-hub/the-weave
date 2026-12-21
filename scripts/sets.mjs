// sets.mjs — the corpora the runs read. Each set is a handful of public-domain books written the way a person hands notes over, a third held out as the
// questions. A set also names the books that are NOT in it (claim U8 asks questions of those: the loaded notes have no answer to them).
//   fresh  the round-3 sealed set: the six books of the `seal` bin that round 1 and 2 never loaded and no development run read
//   r1     rounds 1 and 2's sealed set (eight books of the `seal` bin): the frozen secondary check
//   r4     round 4's primary: eight train-bin books held out of the retrained memory model's training, so the model under test has never seen them
//   dev    the `dev` bin: every choice made this round (layer, tokens, quote threshold, bars) was made on these books
import { readFileSync } from 'node:fs';
import { pickBooks, corpusText } from '../tools/corpus.mjs';
import { parseCorpus, holdout } from '../src/text.mjs';
const index = JSON.parse(readFileSync(new URL('../data/books-index.json', import.meta.url), 'utf8'));
const titled = (bs) => bs.map((b) => ({ ...b, title: `${b.title.slice(0, 40)} ${b.pg}` }));
const byPg = (bin, pgs) => titled(index[bin].filter((b) => pgs.includes(b.pg)).sort((x, y) => (x.pg < y.pg ? -1 : 1)));
const FRESH = ['pg1579', 'pg24527', 'pg41519', 'pg42055', 'pg67017', 'pg991'];
export const SETS = {
  fresh: { seed: 'weave-fresh', books: () => byPg('seal', FRESH), other: () => titled(pickBooks(index, 'seal', 'weave-seal', 8, 250)) },
  r1: { seed: 'weave-seal', books: () => titled(pickBooks(index, 'seal', 'weave-seal', 8, 250)), other: () => byPg('seal', FRESH) },
  // round 4: eight books held OUT of the retrained memory model's training (tools/prep-books.mjs --r4): fresh for the model this round tests
  r4: { seed: 'weave-r4', books: () => titled(pickBooks(index, 'r4', 'weave-r4', 8, 250)), other: () => titled(pickBooks(index, 'seal', 'weave-seal', 8, 250)) },
  dev: { seed: 'weave-dev', books: () => titled(pickBooks(index, 'dev', 'weave-dev', 8, 250)), other: () => titled(pickBooks(index, 'dev', 'weave-dev', 16, 250).slice(8, 16)) },
};
export const PER_BOOK = 80, CORPUS_SEED = 11, HOLD_EVERY = 3;
/** loadSet(name) → { books, corpus, topics, items, backlog, held, other: { topics, items } } */
export function loadSet(name) {
  const s = SETS[name]; if (!s) throw new Error(`no such set: ${name}`);
  const books = s.books(), corpus = corpusText(books, PER_BOOK, CORPUS_SEED), { topics, items } = parseCorpus(corpus), { read: backlog, held } = holdout(items, 'weave', HOLD_EVERY);
  const ob = s.other(), other = parseCorpus(corpusText(ob, PER_BOOK, CORPUS_SEED));
  return { name, seed: s.seed, books, corpus, topics, items, backlog, held, other: { books: ob, topics: other.topics, items: other.items } };
}
