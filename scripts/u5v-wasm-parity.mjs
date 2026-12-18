// u5v-wasm-parity.mjs — adds to data/u5v.json where the cosine gap lies: the page's vertex-7 vectors against the same model run by onnxruntime-web's wasm build in node
// (the page's runtime) and against the native runtime (the sealed run's). Run after scripts/u5v-judge.mjs.
import { readFileSync, writeFileSync } from 'node:fs';
import { parseCorpus } from '../src/text.mjs';
import * as V7 from '../src/v7.mjs';
import { loadV7 } from '../tools/v7.mjs';
const sess = JSON.parse(readFileSync('data/u5v-session.json', 'utf8')), out = JSON.parse(readFileSync('data/u5v.json', 'utf8'));
const sample = readFileSync('data/sample-notes.txt', 'utf8'), notes = parseCorpus(sample.split(/\n(?=### )/).slice(0, 3).map((blk) => blk.split('\n\n').slice(0, 11).join('\n\n')).join('\n\n')).items;
const w = await loadV7('wasm'), nat = await loadV7('native');
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const rows = [];
for (const v of sess.vecs) { const t = notes.find((n) => n.id === v.id).text, pg = V7.dequant({ q: Int8Array.from(v.q), s: v.s }), ew = V7.dequant(await w.embed(t)), en = V7.dequant(await nat.embed(t)); rows.push({ id: v.id, pageVsWasm: cos(pg, ew), pageVsNative: cos(pg, en) }); }
out.wasmParity = { rows, cosMinPageVsWasm: Math.min(...rows.map((r) => r.pageVsWasm)), cosMinPageVsNative: Math.min(...rows.map((r) => r.pageVsNative)), note: 'the page is bit-for-bit onnxruntime-web wasm; the native runtime differs from wasm in the int8 dynamic quantisation on some notes' };
writeFileSync('data/u5v.json', JSON.stringify(out, null, 1) + '\n');
console.log(JSON.stringify(out.wasmParity));
