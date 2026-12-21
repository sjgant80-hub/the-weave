// make-ref.mjs — the sealed browser reference for vertex 7 (claim U5V): the vectors the page's own vertex-7 worker made, in a real browser, for the first three topics of the
// sample notes (a heading and ten notes each), from one session of scripts/u5v-session.js.
//   node scripts/make-ref.mjs data/v7-browser-ref-session.json     → data/v7-browser-ref.json
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { enc } from '../src/codec.mjs';
const sess = JSON.parse(readFileSync(process.argv[2], 'utf8')), man = JSON.parse(readFileSync('C:/Users/sjgan/femto-cube-vertex7/manifest.json', 'utf8'));
if (!sess.ok || !Array.isArray(sess.vecs) || sess.vecs.length < 30) throw new Error('not a whole session');
const notes = sess.vecs.map((v) => ({ id: v.id, topic: v.topic, text: v.text, s: v.s, q: enc(Int8Array.from(v.q)) }));
const ref = { v: 'the-weave-v7-browser-ref/1', what: "vertex 7's layer-3 readings of thirty notes, made by the page's own worker (onnxruntime-web wasm, one thread) in a real browser", model: man.sha256, ua: sess.ua || null, at: sess.at, notes };
writeFileSync('data/v7-browser-ref.json', JSON.stringify(ref) + '\n');
console.log('data/v7-browser-ref.json', notes.length, 'notes', createHash('sha256').update(JSON.stringify(ref)).digest('hex').slice(0, 12));
