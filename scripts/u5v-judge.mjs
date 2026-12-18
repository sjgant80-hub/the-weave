// u5v-judge.mjs — makes data/u5v.json (claim U5V) from what the browser saw.
//   node scripts/u5v-judge.mjs <session.json> [network.json]
// session.json  window.__u5v from scripts/u5v-session.js: the vectors the page's wasm vertex 7 made for the notes it read, the page's own counters, and the vertex-7
//               worker's own record of every fetch it made (with its method) and its resource timeline
// network.json  optional: the browser tool's log of the main thread's requests (a list of { url, method })
// It holds the browser's vectors to the sealed run's (the same model run natively) by cosine, and checks the requests.
import { readFileSync, writeFileSync } from 'node:fs';
import * as V7 from '../src/v7.mjs';
import { loadV7 } from '../tools/v7.mjs';
const [sessFile, netFile] = process.argv.slice(2), sess = JSON.parse(readFileSync(sessFile, 'utf8')), net = netFile ? JSON.parse(readFileSync(netFile, 'utf8')) : [];
const seen = new Set(), reqs = [];
for (const r of [...(sess.net.fetches || []), ...(sess.net.entries || []).map((e) => ({ url: e.url, method: 'GET' })), ...(Array.isArray(net) ? net : net.requests || [])]) { const k = String(r.url || '') + ' ' + String(r.method || 'GET').toUpperCase(); if (!seen.has(k)) { seen.add(k); reqs.push({ url: String(r.url || ''), method: String(r.method || 'GET').toUpperCase() }); } }
const SITE = 'https://sjgant80-hub.github.io/', BASE = SITE + 'femto-cube-vertex7/', origin = SITE.replace(/\/$/, '');
const v7req = reqs.filter((r) => r.url.startsWith(BASE));
const notes = sess.vecs.map((x) => ({ id: x.id, text: x.text, topic: x.topic }));   // the notes the page's vertex 7 read, as the page sent them (the sample's first three topics)
const user = new Set(); for (const t of [...notes.map((n) => n.text), ...(sess.questions || [])]) for (const w of t.match(/[A-Za-z]{8,}/g) || []) user.add(w.toLowerCase());
const leaks = reqs.filter((r) => { const u = decodeURIComponent(r.url).toLowerCase(); return r.url.includes('?') || [...user].some((w) => u.includes(w)); });
// the vectors: the page's (wasm) against this machine's (native) for the same notes
const v = await loadV7('native'), page = new Map(sess.vecs.map((x) => [x.id, V7.dequant({ q: Int8Array.from(x.q), s: x.s })])), nat = new Map();
let n = 0; for (const it of notes) { if (!page.has(it.id)) continue; const e = await v.embed(it.text); nat.set(it.id, V7.dequant(e)); n++; }
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const cs = [...nat.keys()].map((id) => cos(page.get(id), nat.get(id))), cosMin = Math.min(...cs);
const ids = [...nat.keys()], topic = new Map(notes.map((x) => [x.id, x.topic])), K = Math.max(...notes.map((x) => x.topic)) + 1, q8 = (m) => (id) => V7.quant(m.get(id));
let same = 0, tot = 0;
for (const [k, id] of ids.entries()) {
  if (k % 8 !== 0) continue;
  const rest = ids.filter((j) => j !== id), top = (m) => { const rd = V7.fitReader(rest.map(q8(m)), rest.map((j) => topic.get(j)), K), p = V7.readerAnswer(rd, q8(m)(id)); return p.indexOf(Math.max(...p)); };
  tot++; if (top(page) === top(nat)) same++;
}
const out = { requests: v7req.length, nonGet: reqs.filter((r) => r.method !== 'GET').length, offSite: reqs.filter((r) => !r.url.startsWith(origin) && !/^(data|blob):/.test(r.url)).length, userTextInUrls: leaks.length,
  afterLoadCalls: sess.pageNetAfterLoad || 0, cosMin, cosMean: cs.reduce((a, b) => a + b, 0) / cs.length, sameTop: tot ? same / tot : 0, notesCompared: n, topsCompared: tot, bytes: null,
  files: [...new Set(v7req.map((r) => r.url.slice(BASE.length)))], loadMs: sess.loadMs, status: sess.status, answers: sess.answers, at: new Date().toISOString() };
writeFileSync('data/u5v.json', JSON.stringify(out, null, 1) + '\n');
console.log(JSON.stringify({ ...out, answers: undefined, files: out.files.length }));
