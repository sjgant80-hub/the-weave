// v7-embed.mjs — vertex 7's reading of every note of a sealed set, written once and held by SHA-256 so the sealed run is exact.
//   node scripts/v7-embed.mjs --set fresh|r1|dev|r4 [--runtime wasm|native] [--limit N] [--shard i/n]
// --shard i/n embeds every n-th note starting at i into data/v7-<set>-wasm.s<i>.json; `--merge n` joins the n shard files into data/v7-<set>-wasm.json.
// Writes data/v7-<set>.json: { model, runtime, maxlen, layer, notes: { <sha256 of the note text first 16 hex>: [scale, tokens, base64 int8] } }.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { SETS, loadSet } from './sets.mjs';
import { loadV7 } from '../tools/v7.mjs';
import { OUT, MAXLEN } from '../src/v7.mjs';
import { enc } from '../src/codec.mjs';
const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i < 0 ? d : a[i + 1]; };
const SET = opt('--set', 'fresh'), RUNTIME = opt('--runtime', 'wasm'), LIMIT = Number(opt('--limit', 0)), SHARD = opt('--shard', ''), [SI, SN] = SHARD ? SHARD.split('/').map(Number) : [0, 1];
const BASE_FILE = `data/v7-${SET}${RUNTIME === 'wasm' ? '-wasm' : ''}.json`, FILE = SHARD ? BASE_FILE.replace('.json', `.s${SI}.json`) : BASE_FILE;
export const keyOf = (text) => createHash('sha256').update(text).digest('hex').slice(0, 16);
if (a.includes('--merge')) {
  const n = Number(opt('--merge', 1)), all = { v: 'the-weave-v7/1', set: SET, runtime: RUNTIME, notes: {} };
  for (let i = 0; i < n; i++) { const j = JSON.parse(readFileSync(BASE_FILE.replace('.json', `.s${i}.json`), 'utf8')); Object.assign(all, { model: j.model, maxlen: j.maxlen, layer: j.layer }); Object.assign(all.notes, j.notes); }
  writeFileSync(BASE_FILE, JSON.stringify(all)); console.log(`${BASE_FILE}: ${Object.keys(all.notes).length} notes`); process.exit(0);
}
const { items: allItems } = loadSet(SET), items = allItems.filter((_, i) => i % SN === SI), v7 = await loadV7(RUNTIME), t0 = Date.now();
const out = existsSync(FILE) ? JSON.parse(readFileSync(FILE, 'utf8')) : { v: 'the-weave-v7/1', set: SET, model: v7.modelSha256, runtime: RUNTIME, maxlen: MAXLEN, layer: OUT, notes: {} };
let n = 0;
for (const it of LIMIT ? items.slice(0, LIMIT) : items) {
  const k = keyOf(it.text); if (out.notes[k]) continue;
  const e = await v7.embed(it.text); out.notes[k] = [e.s, e.T, enc(e.q)];
  if (++n % 25 === 0) { console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s] ${n} embedded`); writeFileSync(FILE, JSON.stringify(out)); }
}
writeFileSync(FILE, JSON.stringify(out));
console.log(`${FILE}: ${Object.keys(out.notes).length} notes, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
