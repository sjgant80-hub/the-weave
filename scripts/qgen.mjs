// qgen.mjs — the questions of claim U8, made from notes by a fixed rule (no model, no choice): a question is four of the content words of one
// sentence of a note, picked by hash order, asked as "Tell me about a, b, c, d." The note it came from is its answer. A question made from a note
// that is NOT in the loaded notes has no answer there, and must be refused.
import { terms, sentences } from '../src/recall.mjs';
import { hash32 } from '../src/text.mjs';
/** makeQuestion(note, seed, nTerms) → { text, id, terms } or null when no sentence of the note has enough distinct content words */
export function makeQuestion(note, seed, nTerms = 4) {
  let best = null;
  for (const s of sentences(note.text)) {
    const seen = new Set(), words = [];
    for (const w of s.match(/[A-Za-z]+/g) || []) { const t = terms(w); if (t.length === 1 && !seen.has(t[0])) { seen.add(t[0]); words.push(w.toLowerCase()); } }
    if (words.length >= nTerms + 1 && (!best || words.length > best.length)) best = words;
  }
  if (!best) return null;
  const pick = best.map((w) => [hash32(`${seed}:${note.id}:${w}`), w]).sort((a, b) => a[0] - b[0]).slice(0, nTerms).map((x) => x[1]);
  return { text: `Tell me about ${pick.join(', ')}.`, id: note.id, terms: pick };
}
