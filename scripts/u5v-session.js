// u5v-session.js — the measurement behind claim U5V. Paste it into the console of the live page (or send it with a browser tool). It indexes and reads the
// sample notes, presses "Load vertex 7", waits until vertex 7 has read the notes, asks two questions (one the tiny node is unsure of) and counts. The network
// log itself is read from the browser (the requests of the page and its workers), and scripts/u5v-judge.mjs makes data/u5v.json from that log and the vectors
// this script returns (window.__u5v.vecs: each note's id, scale and int8 reading), held to the sealed run's native vectors by cosine.
(async () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms)), $ = (id) => document.getElementById(id), B = window.__build;
  const until = async (f, secs) => { for (let i = 0; i < secs * 2; i++) { if (f()) return true; await sleep(500); } return false; };
  const t0 = Date.now();
  $('useSample').click(); await sleep(200);
  // a smaller pile than the sample, so that vertex 7 reads it in minutes on one thread: three topics, ten notes each (the first notes of the sample's first three topics)
  { const parts = $('notes').value.split(/\n(?=### )/).slice(0, 3).map((blk) => { const lines = blk.split('\n\n'); return lines.slice(0, 11).join('\n\n'); }); $('notes').value = parts.join('\n\n'); }
  $('bIndex').click(); await until(() => !$('bRead').disabled, 60);
  $('bRead').click(); await sleep(1500); await until(() => !$('bAsk').disabled, 1500);
  const net0 = B.S.net, res0 = performance.getEntriesByType('resource').length, t1 = Date.now();
  try { await caches.delete('the-weave-vertex7-r3'); } catch { /* none */ }   // the model comes over the network, not from an earlier visit's cache
  $('bV7').click(); await sleep(2000);
  const ok = await until(() => /has read your notes|did not load/.test($('v7s').textContent), 3600);
  const loadMs = Date.now() - t1, status = $('v7s').textContent;
  const afterNet = B.S.net, resAfter = performance.getEntriesByType('resource').length;
  const qs = ['The coral polyps build the atoll and the reef grows slowly on the subsiding foundation of the lagoon.', 'A note about the elevation of raised beaches and the strata of the Cordillera in South America.'], answers = [];
  for (const q of qs) { $('q').value = q; const a0 = B.S.net, tq = Date.now(); $('bRecall').click(); await sleep(800); await until(() => !$('bRecall').disabled, 120); answers.push({ ms: Date.now() - tq, netDuring: B.S.net - a0, status: $('status').textContent.slice(0, 160), recall: $('recall').innerText.slice(0, 200) }); }
  const dump = await B.call('v7dump'), net = await B.v7call('net');
  window.__u5v = { ok, status, loadMs, readyMs: Date.now() - t0, pageNetCalls: B.S.net - net0, pageNetAfterLoad: B.S.net - afterNet, resourceEntries: resAfter - res0, answers, vecs: dump, at: new Date().toISOString() };
  return { ok, status, loadMs, answers, notes: dump.length };
})();
