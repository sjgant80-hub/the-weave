// u5v-session.js — the measurement behind claim U5V (and the browser-produced reference vertex-7 vectors). Send it to the live page with a browser tool.
// It indexes and reads the first three topics of the sample (a heading and ten notes each), presses "Load vertex 7", waits until vertex 7 has read the notes, asks
// three questions and counts. The vertex-7 worker keeps its own record of every fetch (window.__build.v7call('net')). Options in window.__u5vOpts:
//   fresh      delete vertex 7's cache first, so the model comes over the network (default true)
//   collector  an address on this machine (scripts/collect.mjs) that receives the whole record as one POST when the session is over, AFTER every count is taken
// scripts/u5v-judge.mjs makes data/u5v.json from the record; the same vectors, taken once, are the sealed browser reference (data/v7-browser-ref.json).
(async () => {
  const O = window.__u5vOpts || {}, sleep = (ms) => new Promise((r) => setTimeout(r, ms)), $ = (id) => document.getElementById(id), B = window.__build;
  const until = async (f, secs) => { for (let i = 0; i < secs * 2; i++) { if (f()) return true; await sleep(500); } return false; };
  const t0 = Date.now();
  $('useSample').click(); await sleep(200);
  { const parts = $('notes').value.split(/\n(?=### )/).slice(0, 3).map((blk) => blk.split('\n\n').slice(0, 11).join('\n\n')); $('notes').value = parts.join('\n\n'); }
  $('bIndex').click(); await until(() => !$('bRead').disabled, 60);
  $('bRead').click(); await sleep(1500); await until(() => !$('bAsk').disabled, 1500);
  const net0 = B.S.net, res0 = performance.getEntriesByType('resource').length, t1 = Date.now();
  if (O.fresh !== false) { try { await caches.delete('the-weave-vertex7-r3'); } catch { /* none */ } }
  $('bV7').click(); await sleep(2000);
  const ok = await until(() => /has read your notes|did not load/.test($('v7s').textContent), 3600);
  const loadMs = Date.now() - t1, status = $('v7s').textContent, afterNet = B.S.net, resAfter = performance.getEntriesByType('resource').length;
  const qs = ['Tell me about the Peninsula of Malacca, Pinang and Dr. Ward.', 'The coral polyps build the atoll and the reef grows slowly on the subsiding foundation of the lagoon.', 'A note about the elevation of raised beaches and the strata of the Cordillera in South America.'], answers = [];
  if (ok && /has read/.test(status)) for (const q of qs) { $('q').value = q; const a0 = B.S.net, tq = Date.now(); $('bRecall').click(); await sleep(800); await until(() => !$('bRecall').disabled, 180); answers.push({ ms: Date.now() - tq, netDuring: B.S.net - a0, status: $('status').textContent.slice(0, 160), route: $('route').innerText.slice(0, 200) }); }
  const dump = await B.call('v7dump'), net = await B.v7call('net');
  window.__u5v = { ok, status, loadMs, readyMs: Date.now() - t0, pageNetCalls: B.S.net - net0, pageNetAfterLoad: B.S.net - afterNet, resourceEntries: resAfter - res0, answers, vecs: dump, net, questions: qs, ua: navigator.userAgent, at: new Date().toISOString() };
  if (O.collector) { try { await fetch(O.collector, { method: 'POST', body: JSON.stringify(window.__u5v) }); window.__u5vSent = true; } catch (e) { window.__u5vSent = String(e); } }
  return { ok, status, loadMs, answers: answers.length, notes: dump.length };
})();
