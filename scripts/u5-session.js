// u5-session.js — the measurement behind claim U5. Paste it into the console of the live page (or send it with a browser tool): it drives a
// full session through the page's own controls and reports how many network calls the page made. The page counts every fetch, XMLHttpRequest,
// WebSocket, EventSource and sendBeacon from the moment it is ready (window.__build.S.net, S.log), and the mind's worker has those doors
// shut; this script also reads the browser's own resource timeline. At the end it makes one call on purpose (after the count is taken) to
// show the counter would have seen it. Vertex 7 is not loaded (its button is not pressed): U5 is the page with that door shut, as it loads. The result is data/u5.json.
(async () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms)), $ = (id) => document.getElementById(id), B = window.__build;
  const until = async (f, secs) => { for (let i = 0; i < secs * 2; i++) { if (f()) return true; await sleep(500); } return false; };
  const actions = [], t0 = Date.now(), res0 = performance.getEntriesByType('resource').length, net0 = B.S.net;
  const act = async (name, fn) => { await fn(); actions.push(name); };
  await act('sample', async () => { $('useSample').click(); await sleep(200); });
  await act('index', async () => { $('bIndex').click(); await until(() => !$('bRead').disabled, 60); });
  await act('read', async () => { $('bRead').click(); await sleep(1500); await until(() => !$('bAsk').disabled, 1500); });
  await act('practise', async () => { $('bPractise').click(); await sleep(1500); await until(() => !$('bPlan').disabled, 1500); });
  await act('ask', async () => { $('q').value = 'The coral polyps build the atoll and the reef grows slowly on the subsiding foundation of the lagoon.'; $('bAsk').click(); await until(() => /sure/.test($('answer').innerText), 60); });
  await act('recall', async () => { $('q').value = 'Tell me about the coral polyps, the atoll and the lagoon.'; $('bRecall').click(); await until(() => /Quoted|does not have/.test($('status').textContent), 120); });
  await act('recall, nothing in the notes', async () => { $('q').value = 'Tell me about the quarterly invoice reconciliation procedure.'; $('bRecall').click(); await until(() => /does not have|Quoted/.test($('status').textContent), 120); });
  await act('peer connect', async () => { $('bPeer').click(); await sleep(1500); await until(() => /Ask the second node/.test($('bPeer').textContent), 300); });
  await act('peer ask', async () => { $('bPeer').click(); await until(() => /tongue/.test($('route').innerText), 120); });
  let bundle = null;
  await act('export', async () => { bundle = await B.call('export'); });
  await act('load', async () => { await B.call('load', { text: bundle }); });
  await act('forget', async () => { $('bCold').click(); await until(() => /forgotten/.test($('status').textContent), 60); });
  await act('plan', async () => { $('q').value = 'A note about the elevation of raised beaches and the strata of the Cordillera in South America.'; $('bPlan').click(); await sleep(1500); await until(() => /Planned and answered/.test($('status').textContent), 600); });
  const out = { calls: B.S.net - net0, actions: actions.length, steps: actions, log: B.S.log || [], resources: performance.getEntriesByType('resource').length - res0, seconds: Math.round((Date.now() - t0) / 1000), bundleBytes: bundle.length, url: location.href, ua: navigator.userAgent, at: new Date().toISOString() };
  const before = B.S.net; try { await fetch('./canary-' + Date.now()); } catch { /* the page may 404 it; only the counter matters */ }
  out.canaryDetected = B.S.net === before + 1;
  window.__u5 = out; return out;
})();
