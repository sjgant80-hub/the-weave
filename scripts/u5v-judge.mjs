// u5v-judge.mjs — makes data/u5v.json (claim U5V) from what the browser saw.
//   node scripts/u5v-judge.mjs <session.json>
// session.json  window.__u5v from scripts/u5v-session.js, taken from the LIVE page after the sealed run: the vectors its vertex-7 worker made for the thirty reference notes, the page's own
//               counters, and the worker's own record of every fetch it made (address and method) and its resource timeline
// It holds the page's vectors to the SEALED BROWSER REFERENCE (data/v7-browser-ref.json, made by a browser before the sealed run and frozen in SEAL.json) by cosine, holds the vectors the
// sealed run uses (the same model on the same wasm runtime, run in node: tools/v7.mjs 'wasm') to it too, and checks the requests.
import { readFileSync, writeFileSync } from 'node:fs';
import * as V7 from '../src/v7.mjs';
import { dec } from '../src/codec.mjs';
import { loadV7 } from '../tools/v7.mjs';
const sess = JSON.parse(readFileSync(process.argv[2], 'utf8')), ref = JSON.parse(readFileSync('data/v7-browser-ref.json', 'utf8'));
const seen = new Set(), reqs = [];
for (const r of [...(sess.net.fetches || []), ...(sess.net.entries || []).map((e) => ({ url: e.url, method: 'GET' }))]) { const k = String(r.url || '') + ' ' + String(r.method || 'GET').toUpperCase(); if (!seen.has(k)) { seen.add(k); reqs.push({ url: String(r.url || ''), method: String(r.method || 'GET').toUpperCase() }); } }
const SITE = 'https://sjgant80-hub.github.io/', BASE = SITE + 'femto-cube-vertex7/', origin = SITE.replace(/\/$/, '');
const v7req = reqs.filter((r) => r.url.startsWith(BASE));
const user = new Set(); for (const t of [...ref.notes.map((n) => n.text), ...(sess.questions || [])]) for (const w of t.match(/[A-Za-z]{8,}/g) || []) user.add(w.toLowerCase());
const leaks = reqs.filter((r) => { const u = decodeURIComponent(r.url).toLowerCase(); return r.url.includes('?') || [...user].some((w) => u.includes(w)); });
const R = new Map(ref.notes.map((n) => [n.id, V7.dequant({ q: dec(n.q, Int8Array), s: n.s })])), page = new Map(sess.vecs.map((x) => [x.id, V7.dequant({ q: Int8Array.from(x.q), s: x.s })]));
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const ids = [...R.keys()], pageCos = ids.map((id) => (page.has(id) ? cos(page.get(id), R.get(id)) : 0));
// the sealed run's vectors: the same notes through tools/v7.mjs on the wasm runtime
const w = await loadV7('wasm'), run = new Map();
for (const n of ref.notes) run.set(n.id, V7.dequant(await w.embed(n.text)));
const runCos = ids.map((id) => cos(run.get(id), R.get(id)));
// the same question to the same reader: each note read against the others' reference vectors, from the page's vector and from the reference's own
const q8 = (m) => (id) => V7.quant(m.get(id)), topic = new Map(ref.notes.map((n) => [n.id, n.topic])), K = Math.max(...ref.notes.map((n) => n.topic)) + 1;
let same = 0;
for (const id of ids) { const rest = ids.filter((j) => j !== id), rd = V7.fitReader(rest.map(q8(R)), rest.map((j) => topic.get(j)), K), top = (m) => { const p = V7.readerAnswer(rd, q8(m)(id)); return p.indexOf(Math.max(...p)); }; if (top(page) === top(R)) same++; }
const out = { requests: v7req.length, nonGet: reqs.filter((r) => r.method !== 'GET').length, offSite: reqs.filter((r) => !r.url.startsWith(origin) && !/^(data|blob):/.test(r.url)).length, userTextInUrls: leaks.length,
  afterLoadCalls: sess.pageNetAfterLoad || 0, cosMin: Math.min(...pageCos), cosMean: pageCos.reduce((a, b) => a + b, 0) / pageCos.length, runVsRef: Math.min(...runCos), runVsRefMean: runCos.reduce((a, b) => a + b, 0) / runCos.length,
  sameTop: same / ids.length, notesCompared: ids.length, reference: { at: ref.at, ua: ref.ua }, files: [...new Set(v7req.map((r) => r.url.slice(BASE.length)))], loadMs: sess.loadMs, status: sess.status, answers: sess.answers, ua: sess.ua || null, at: new Date().toISOString() };
writeFileSync('data/u5v.json', JSON.stringify(out, null, 1) + '\n');
console.log(JSON.stringify({ ...out, answers: undefined, files: out.files.length }));
