// app.js — the page. The kernels above it are this build's gated code, inlined byte for byte; the house kit draws. The mind itself runs in a
// worker built from the same kernels (SOURCES), so what answers you is the code the seal froze. Every sealed number below is worked out here
// from data/run.json by src/claims.mjs. With no run, it says "sealing now".
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const SEALING = '<span class="tag gd">sealing now</span>';
const S = { run: DATA.run ? { ...DATA.run, u5: DATA.u5 || null, u10: DATA.u10 || null, u5v: DATA.u5v || null } : null, v7: { state: 'off', ready: 0 }, engine: null, verdicts: [], crystal: null, info: null, traces: [], curve: [], connected: false, net: 0, armed: false };
const fmt = (n) => Number(n).toLocaleString('en-GB');
const pct = (x) => `${(100 * x).toFixed(0)}%`;

// ---- the sealed numbers --------------------------------------------------------------------------------------------------------------
function render() {
  S.verdicts = CLAIMS.verdicts(S.run);
  const rc = CLAIMS.receipts(S.run);
  $('receipts').innerHTML = rc.length ? rc.map((r) => `<div class="stat reveal"><div class="n"><span class="was">${esc(r.was)}</span><span class="arrow">→</span><span class="now">${esc(r.now)}</span></div><div class="lab">${esc(r.label)}</div><a class="src" href="data/run.json">receipt: the recorded run ↗</a></div>`).join('') : `<div class="stat reveal"><div class="n"><span class="wait">—</span></div><div class="lab">The sealed run. ${SEALING}</div></div>`;
  $('claimStack').innerHTML = S.verdicts.map((v) => `<div class="srow ${v.pass === false ? 'red' : v.pass === null ? 'gold' : ''}"><div class="d">${v.id}</div><div class="nm"><b>${esc(v.name)}</b><span>${esc(v.bar)}</span></div><div class="rs">${v.pass === null ? SEALING : `<span class="tag ${v.pass ? 'pass' : 'rd'}">${v.pass ? 'pass' : 'red, kept'}</span> ${esc(v.result)}`}</div></div>`).join('');
  const n = (p) => S.verdicts.filter((v) => v.pass === p).length;
  $('facet').innerHTML = S.run ? `${n(true)} claims passed · ${n(false)} failed and kept · point at a face` : 'Sealing now · the gold faces are its claims';
  if (S.crystal) S.crystal.setFaces(Array.from({ length: 32 }, (_, i) => (S.verdicts[i] ? (S.verdicts[i].pass === true ? 1 : S.verdicts[i].pass === false ? 3 : 2) : 0)));
}
// the named next cause of each claim that can be red: said once, shown beside the red
const CAUSES = {
  U1R: 'The training windows reward every character equally; nothing rewards recalling a word that an earlier turn held. The next round trains on windows that repeat words from the prefix and scores those characters.',
  U2: DATA.diag ? `Round 1's big node learned from the same notes as the tiny node: where the tiny node is wrong it was wrong ${pct(DATA.diag.bigWrongGivenTinyWrong)} of the time (${pct(DATA.diag.bigWrongGivenTinyRight)} where the tiny node is right). Round 3 hands the unsure question to vertex 7, a bigger reader that knows English the notes do not teach.${S.run && S.run.u2 && S.run.u2.diag && S.run.u2.diag.blend ? ` On this set the blended node is wrong ${pct(S.run.u2.diag.blend.wrongGivenTinyWrong)} of the time where the tiny node is wrong (the in-tab big node alone: ${pct(S.run.u2.diag.old.wrongGivenTinyWrong)}).` : ''}` : 'The big node learned from the same notes as the tiny node, so where one is wrong the other often is too.',
  U1: 'The memory\'s gain over a reset layer is under 1% and appears after the first turn.',
  U3: 'The planner\'s plan rests on how ready the tiny node is for each group; see the ablation under the trace.',
  U8: 'See the numbers beside the claim: the question terms the notes lack are what the refusal looks at, and a question made of common words found in one of your notes is answered from it.',
  U9: 'The bar is on this machine in one run; the page measures its own turn and shows it under every answer.',
  U10: 'The GPU path needs a browser with WebGPU; where it is missing the page reads on the CPU and says so.',
  U5V: 'The page runs vertex 7 on onnxruntime-web (one wasm thread) and its vectors are, note for note, what that runtime gives in node (cosine 1). The sealed run\'s vectors were made by onnxruntime-node, whose int8 arithmetic rounds differently on some notes: the worst of the five notes compared is 0.99898 against the bar\'s 0.999, and the reader gives the same answer on all five. Every other check of the claim passed: only GET requests, only for vertex 7\'s files on this site, none of your text in an address, no call afterwards. Next: seal vertex 7\'s readings with the wasm runtime the page runs.',
};
const bind = (k, v) => { for (const e of document.querySelectorAll(`[data-bind="${k}"]`)) e.innerHTML = v; };
function extras() {
  const r = S.run, u2 = r && r.u2, u3 = r && r.u3;
  bind('tinyBytes', u2 ? `${fmt(u2.tinyBytes)} bytes` : 'a few kilobytes'); bind('bigBytes', u2 ? `${fmt(u2.bigBytes)} bytes` : 'about 130 kilobytes');
  bind('escShare', u2 ? pct(u2.escalated / u2.n) : 'minority'); bind('readShare', u3 ? `${(100 * u3.meanSpent / u3.readAllChars).toFixed(1)}%` : 'a small part');
  const u5v = r && r.u5v; bind('v7Door', u5v ? `Vertex 7 is downloaded only when you press its button. Measured in a real browser: ${u5v.requests} requests, every one a GET for one of vertex 7's files on this site, none carrying any of your text in its address, and no network call at all after it had loaded and read the notes (U5V).` : 'Vertex 7 is downloaded only when you press its button.');
  const u10 = r && r.u10; bind('gpuNote', u10 ? `On the ${u10.adapterInfo ? u10.adapterInfo.vendor + ' ' + u10.adapterInfo.architecture : 'GPU'} of the measuring machine, ${u10.texts} texts read on WebGPU and on the gated CPU kernel agreed to ${u10.maxLoss.toExponential(1)} in every character's loss and ${u10.maxState.toExponential(1)} in the carried memory, and a GPU made to disagree put the CPU back. Speed: a note took ${u10.gpuMs.toFixed(0)} ms on the GPU, ${u10.cpuMs.toFixed(0)} ms on the fast CPU kernel and ${u10.gatedMs.toFixed(0)} ms on the gated kernel: here the two are level, so the page reads on whichever of them is faster at load.` : 'Not measured yet.');
  const u9 = r && r.u9; bind('readSpeedup', u9 ? `${(u9.readRate / u9.baselineReadRate).toFixed(1)}×` : 'several times'); bind('turnTime', u9 ? `${u9.median.toFixed(2)} s (median; the round-2 turn took ${u9.baselineMedian.toFixed(2)} s)` : 'a second or two');
  bind('opsShare', u2 ? pct(u2.opsGate / u2.opsBig) : 'a fraction'); bind('netFull', S.run && S.run.u5 ? `${S.run.u5.calls} (measured over ${S.run.u5.actions} actions on the live page)` : 'no');
  bind('netCalls', S.run && S.run.u5 ? String(S.run.u5.calls) : 'no');
  const names = (r && r.corpus && r.corpus.topics) || [];
  $('traceBox').innerHTML = u3 ? `<div class="tablewrap"><table class="t"><thead><tr><th>question</th><th>its group</th><th>plan from an empty memory</th><th>after its group is read</th><th>characters read</th><th>filed right</th></tr></thead><tbody>${u3.per.slice(0, 6).map((x) => `<tr><td>#${x.i + 1}</td><td>${x.group}</td><td>${x.coldFirst === 5 ? 'ANSWER' : 'READ ' + x.coldFirst} → ${x.coldPlan.map((a) => (a === 5 ? 'ANSWER' : 'READ ' + a)).join(', ')}</td><td>${x.warmFirst === 5 ? 'ANSWER at once' : 'READ ' + x.warmFirst}</td><td>${fmt(x.spent)}</td><td>${x.planned ? 'yes' : 'no'}</td></tr>`).join('')}</tbody></table></div><p>${names.length} topics in the sealed corpus; the planner read ${(100 * u3.meanSpent / u3.readAllChars).toFixed(1)}% of the notes on average and filed ${pct(u3.plannedAcc)} right, against ${pct(u3.randomAcc)} for reading at random and ${pct(u3.readAllAcc)} for reading everything.</p>${u3.blindAcc === undefined ? '' : `<p><b>The memory's own familiarity, hidden.</b> With the planner shown only how ready the tiny node is (the memory's familiarity set to zero, in practice and in planning) it filed ${pct(u3.blindAcc)} right and read ${fmt(Math.round(u3.blindSpent))} characters, against ${pct(u3.plannedAcc)} and ${fmt(Math.round(u3.meanSpent))} with it. ${Math.abs(u3.blindAcc - u3.plannedAcc) < 0.02 && Math.abs(u3.blindSpent - u3.meanSpent) < 0.03 * u3.meanSpent ? 'The plan rests on readiness, which comes from reading: the fast-weight memory is read and carried, and the planner can see it, but it did not change a choice at this scale.' : 'The memory\'s state moved the plan.'}</p>`}` : 'Sealing now.';
  const fz = DATA.frozen && DATA.frozen.u2, a1 = DATA.diag;
  $('frozenBox').innerHTML = fz ? `<p><b>The frozen secondary check: round 1's own books, notes and split.</b> The same eight books and the same ${fz.n} held-out questions that round 1's U2 failed on. Tiny node ${pct(fz.tinyAcc)}; the big node as round 1 had it ${pct(fz.arms.oldBigAcc)}; vertex 7's vote alone ${fz.arms.v7Acc == null ? 'n/a' : pct(fz.arms.v7Acc)}; the node as it escalates now (the blend) ${pct(fz.bigAcc)}. The gate with the blend gets ${pct(fz.gateAcc)} right, ${(100 * (fz.gateAcc - fz.randomAcc)).toFixed(1)} points above escalating at random${a1 ? ` (round 1: ${(100 * a1.gateWithBig.margin).toFixed(1)}, bar 3.1)` : ''}. Where the tiny node is wrong the blend is wrong ${fz.diag ? pct(fz.diag.blend.wrongGivenTinyWrong) : '?'} of the time (round 1's big node: ${fz.diag ? pct(fz.diag.old.wrongGivenTinyWrong) : '?'}).${DATA.frozen.u8 ? ` Grounded recall on the same notes: answered ${pct(DATA.frozen.u8.answered)}, naming the right note ${pct(DATA.frozen.u8.namesSource)}, refusing ${pct(DATA.frozen.u8.refused)} of the questions its notes do not hold.` : ''}</p>` : '';
  const reds = S.verdicts.filter((v) => v.pass === false);
  $('limitBox').innerHTML = !S.run ? SEALING : reds.length ? `<p><b>${reds.length} claim${reds.length > 1 ? 's' : ''} failed in the sealed run and ${reds.length > 1 ? 'are' : 'is'} kept in red:</b></p><ul class="plain">${reds.map((v) => `<li><b>${v.id} ${esc(v.name)}.</b> ${esc(v.result)}<br><i>Named next cause:</i> ${esc(CAUSES[v.id] || '')}</li>`).join('')}</ul>` : '<p>Every claim passed in the sealed run. The limits below still stand.</p>';
  const calc = () => {
    const m = +$('cMonthly').value || 0, p = +$('cPrice').value || 0, share = u2 ? u2.escalated / u2.n : 1, now = m * p, then = m * p * share;
    $('cOut').innerHTML = u2 ? `Today: <b>${fmt(Math.round(now))}</b> a month. With the gate, only <b>${pct(share)}</b> of questions reach the big model: <b>${fmt(Math.round(then))}</b>. Saving: <b>${fmt(Math.round(now - then))}</b> a month.` : 'Sealing now.';
  };
  calc(); $('cMonthly').addEventListener('input', calc); $('cPrice').addEventListener('input', calc);
}
function rejudge() {
  const again = CLAIMS.verdicts(S.run);
  $('rejudgeOut').innerHTML = S.run ? `<span class="pass">Judged again here.</span> ${again.map((v) => `${v.id} ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL' : 'pending'}`).join(', ')}` : 'There is no recorded run yet, so there is nothing to judge.';
}

// ---- the sovereign audit: every door to the network is counted from the moment the page is ready ----------------------------------------
function armAudit() {
  S.armed = true; S.net = 0;
  const hit = (what) => { S.net++; $('net').textContent = `network calls since load: ${S.net}`; $('net').className = 'badge red'; S.log = (S.log || []).concat(what); };
  const w = window;
  if (w.fetch) { const f = w.fetch.bind(w); w.fetch = (...a) => { hit('fetch ' + String(a[0] && a[0].url || a[0]).slice(0, 80)); return f(...a); }; }
  if (w.XMLHttpRequest) { const o = w.XMLHttpRequest.prototype.open; w.XMLHttpRequest.prototype.open = function (...a) { hit('xhr ' + String(a[1]).slice(0, 80)); return o.apply(this, a); }; }
  if (w.WebSocket) { const W = w.WebSocket; w.WebSocket = function (...a) { hit('websocket'); return new W(...a); }; w.WebSocket.prototype = W.prototype; }
  if (w.EventSource) { const E = w.EventSource; w.EventSource = function (...a) { hit('eventsource'); return new E(...a); }; }
  if (w.navigator && w.navigator.sendBeacon) { const b = w.navigator.sendBeacon.bind(w.navigator); w.navigator.sendBeacon = (...a) => { hit('beacon'); return b(...a); }; }
  if (typeof PerformanceObserver === 'function') { try { new PerformanceObserver((l) => { for (const e of l.getEntries()) if (!/^blob:|^data:/.test(e.name)) hit('resource ' + e.name.slice(0, 80)); }).observe({ type: 'resource', buffered: false }); } catch { /* not supported */ } }
}

// ---- the mind's worker -------------------------------------------------------------------------------------------------------------
let worker = null, rid = 0;
const pending = new Map();
function startWorker() {
  if (typeof Worker !== 'function' || typeof Blob !== 'function') return false;
  const src = SOURCES + '\n' + GPU_SRC + '\n' + WORKER_CODE;
  worker = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.progress) return onProgress(m.progress);
    if (m.net !== undefined) { S.net += 1; $('net').textContent = `network calls since load: ${S.net}`; $('net').className = 'badge red'; return; }
    const p = pending.get(m.id); if (!p) return; pending.delete(m.id);
    m.ok ? p.res(m.result) : p.rej(new Error(m.error));
  };
  return true;
}
const call = (cmd, args) => new Promise((res, rej) => { const id = ++rid; pending.set(id, { res, rej }); worker.postMessage({ id, cmd, args }); });

// ---- the glass ------------------------------------------------------------------------------------------------------------------------
const say = (t) => { $('status').textContent = t; };
const bar = (x) => { $('prog').style.width = `${Math.max(0, Math.min(100, 100 * x))}%`; };
function drawMem() {
  const c = $('memChart'); if (!c || !c.getContext) return;
  const g = c.getContext('2d'); if (!g) return;
  const W = c.width, H = c.height, pts = S.curve;
  g.clearRect(0, 0, W, H);
  if (!pts.length) { g.fillStyle = '#6b7a88'; g.font = '13px monospace'; g.fillText('Read your notes to see the memory work.', 14, H / 2); return; }
  const all = pts.flatMap((p) => [p.carried, p.frozen]).filter((x) => x != null), lo = Math.min(...all) - 0.1, hi = Math.max(...all) + 0.1;
  const X = (i) => 20 + (W - 36) * (pts.length === 1 ? 0.5 : i / (pts.length - 1)), Y = (v) => H - 18 - (H - 34) * (v - lo) / (hi - lo);
  for (const [k, col, dash] of [['frozen', '#6b7a88', [5, 4]], ['carried', '#49e8c8', []]]) {
    g.beginPath(); g.setLineDash(dash); g.strokeStyle = col; g.lineWidth = 2;
    pts.forEach((p, i) => { if (p[k] == null) return; i === 0 ? g.moveTo(X(i), Y(p[k])) : g.lineTo(X(i), Y(p[k])); }); g.stroke();
  }
  g.setLineDash([]); g.fillStyle = '#9fb0bf'; g.font = '11px monospace'; g.fillText(`${hi.toFixed(2)}`, 2, 12); g.fillText(`${lo.toFixed(2)}`, 2, H - 4);
}
function onProgress(p) {
  if (p.kind === 'read') { S.curve.push({ carried: p.carried, frozen: p.frozen }); drawMem(); bar(p.turn / p.of); say(`Reading turn ${p.turn} of ${p.of}: ${fmt(p.chars)} characters in memory.`); }
  if (p.kind === 'practise') { bar(p.episode / p.of); say(`Practising: episode ${p.episode} of ${p.of}. The mind reads its own notes in random orders and watches what its memory does.`); }
  if (p.kind === 'plan') { drawPlan(p.z, p.rel, p.step, p.plan); }
}
const groupName = (g) => (S.info ? S.info.topics.filter((_, t) => S.info.groups[t] === g).map((t) => t.name.replace(/\s*\(.*$/, '')).join(' + ') : `group ${g}`);
function drawPlan(z, rel, step, plan) {
  const G = 5, n = S.info ? S.info.nGroups : G;
  let h = '';
  for (let g = 0; g < n; g++) h += `<div class="pr"><span class="gn" title="${esc(groupName(g))}">${esc(groupName(g)).slice(0, 26)}</span><span class="b"><i class="rd" style="width:${Math.round(100 * z[g])}%"></i><i class="fm" style="width:${Math.round(50 * (z[G + g] + 1))}%"></i></span><span class="rv">${Math.round(100 * rel[g])}%</span></div>`;
  h += `<div class="pl">now: <b>${esc(step)}</b> · imagined plan: ${plan.map((a) => (a >= 5 ? 'ANSWER' : 'READ ' + a)).join(' → ')}</div><div class="lg"><i class="rd"></i> ready <i class="fm"></i> memory familiar · % = how much the question is about this group</div>`;
  $('planBars').innerHTML = h;
}
function renderAnswer(o, extra) {
  const lean = o.notes.map((n) => `<li><b>${esc(n.topic.replace(/\s*\(.*$/, ''))}</b> ${esc(n.text)}…</li>`).join('');
  $('answer').innerHTML = `<div class="big">${esc(o.topic.replace(/\s*\(.*$/, ''))}</div><div class="mini">${pct(o.p)} sure · ${o.escalated ? 'the tiny node was unsure, so the big node answered' : 'the tiny node answered alone'}${extra || ''}</div><ul class="notes">${lean}</ul>`;
  const t = o.tiny, b = o.big;
  $('route').innerHTML = `<div class="rt"><span class="nd">tiny</span> <b>${esc(t.topic.replace(/\s*\(.*$/, ''))}</b> ${pct(t.p)} · entropy ${t.h.toFixed(2)} vs gate ${o.thr.toFixed(2)} → ${o.escalated ? '<span class="tag rd">escalate</span>' : '<span class="tag pass">settled</span>'}</div>${b ? `<div class="rt"><span class="nd big">big</span> <b>${esc(b.topic.replace(/\s*\(.*$/, ''))}</b> ${pct(b.p)}</div>` : ''}`;
  $('meters').innerHTML = `asked <b>${o.asked}</b> · escalated <b>${o.escalatedCount}</b> (${o.asked ? pct(o.escalatedCount / o.asked) : '0%'})<br>tiny node: ${fmt(o.ops.tiny)} multiply-adds · big node: ${fmt(o.ops.big)}<br>gate: baseline ${o.coord.mean.toFixed(2)} ± ${o.coord.sd.toFixed(2)}`;
}
async function guarded(label, fn) {
  try { return await fn(); } catch (e) { say(`${label}: ${e.message}`); return null; } finally { bar(0); }
}
function enable(ids, on) { for (const id of ids) $(id).disabled = !on; }
function showEngine(e) {
  if (!e) return; S.engine = e;
  const g = e.gpu || {}, cpu = e.engine === 'fast' ? 'the fast kernel' : 'the gated kernel';
  $('engine').textContent = g.on ? `memory: WebGPU · agrees with the CPU kernel to ${Math.max(g.loss, g.state).toExponential(0)} · ${(g.cpuMs / g.gpuMs).toFixed(1)}× faster here` : `memory: ${cpu} on the CPU${g.why ? ' · GPU: ' + g.why : ''}`;
  $('engine').className = g.on ? 'badge on' : 'badge';
}
async function doIndex() {
  const text = $('notes').value;
  if (!text.trim()) { say('Paste some notes first, or press “Use the sample notes”.'); return; }
  S.curve = []; drawMem(); S.connected = false; $('bPeer').textContent = 'Connect a second node';
  const r = await guarded('Index', () => call('init', { model: DATA.model, text }));
  if (!r) return;
  if (r.error) { say(r.error); return; }
  S.info = r; showEngine(r.engine);
  say(`Indexed ${fmt(r.items)} notes in ${r.topics.length} topics (${r.topics.map((t) => `${t.name.replace(/\s*\(.*$/, '')} ${t.count}`).join(' · ')}). Now press Read all.`);
  enable(['bRead'], true); enable(['bPractise', 'bAsk', 'bRecall', 'bV7', 'bPlan', 'bPeer', 'bExport'], false);
}
async function doRead() {
  enable(['bRead', 'bIndex'], false);
  const r = await guarded('Read', () => call('read'));
  enable(['bIndex'], true);
  if (!r) { enable(['bRead'], true); return; }
  S.info = r;
  say(`Read ${fmt(r.read)} notes (${fmt(r.chars)} characters). The memory carries what it read; the tiny node is trained. Ask something, or press Practise so the planner can plan.`);
  enable(['bRead'], true); enable(['bPractise', 'bAsk', 'bRecall', 'bV7', 'bExport', 'bPeer', 'bCold'], true);
}
async function doPractise() {
  enable(['bPractise'], false);
  const r = await guarded('Practise', () => call('practise', { episodes: 40 }));
  enable(['bPractise'], true);
  if (!r) return;
  S.info = r;
  say(`Practised: ${r.logs} real transitions logged, the world model fits them to ${r.loss.toExponential(1)} error. Now “Plan, then ask” plans what to read first.`);
  enable(['bPlan', 'bCold'], true);
}
async function doAsk() {
  const text = $('q').value.trim(); if (!text) { say('Type a note to file.'); return; }
  const o = await guarded('Ask', () => call('ask', { text }));
  if (!o) return;
  if (o.error) { say(o.error); return; }
  S.last = { text, notes: o.notes }; $('bByok').disabled = false;
  renderAnswer(o);
}
async function doPlan() {
  const text = $('q').value.trim(); if (!text) { say('Type a note to file.'); return; }
  enable(['bPlan', 'bAsk'], false); say('Planning: the planner looks at the memory, imagines the notes to read, reads them, and looks again.');
  const r = await guarded('Plan', () => call('respond', { text }));
  enable(['bPlan', 'bAsk'], true); if (r && S.info) enable(['bExport', 'bPeer'], true);
  if (!r) return;
  S.traces.push(r.trace);
  const steps = r.trace.map((t) => t.action).join(' → ');
  if (r.answer) renderAnswer(r.answer, ` · plan: ${esc(steps)} · ${fmt(r.spent)} characters read in all`);
  else $('answer').innerHTML = `<div class="big">no answer yet</div><div class="mini">The plan was ${esc(steps)}, but nothing had been read to answer from.</div>`;
  say(`Planned and answered: ${steps}.`);
}
// ---- the grounded turn: the notes quoted and named, or an honest "I don't have that" --------------------------------------------------------------------
function renderRecall(r) {
  const g = r.recall, o = r.answer, ms = r.ms;
  if (g.refused) $('recall').innerHTML = `<div class="card none"><div class="src">not in your notes</div><blockquote>${esc(g.answer.split('. The nearest')[0])}</blockquote><div class="meta">${g.answer.includes('The nearest') ? esc('The nearest' + g.answer.split('. The nearest')[1]) : ''}<br>It does not guess. The memory wrote your question, and nothing else, into itself.</div></div>`;
  else $('recall').innerHTML = `<div class="card"><div class="src">${esc(g.source.label)}</div><blockquote>${esc(g.quote)}</blockquote><div class="meta">word for word from your note · covers ${pct(g.coverage)} of what you asked${g.sources.length > 1 ? ` · also in ${g.sources.slice(1).map((x) => 'note ' + x.id).join(', ')}` : ''}<br>The memory then read your question and this note: ${r.wrote.map((w) => fmt(w.chars) + ' characters').join(' + ')}.</div></div>`;
  $('meters').innerHTML = `turn: <b>${(ms / 1000).toFixed(2)} s</b> · asked <b>${o ? o.asked : 0}</b> · escalated <b>${o ? o.escalatedCount : 0}</b>${r.v7 ? ' · <b>vertex 7 read this one</b>' : ''}<br>${o ? `tiny node: ${fmt(o.ops.tiny)} multiply-adds · big node: ${fmt(o.ops.big)}` : ''}`;
}
async function v7ForQuestion(text) {
  if (S.v7.state !== 'ready') return;
  const w = await call('v7want', { text });
  if (!w || !w.would) return;
  say('The tiny node is unsure of this one: vertex 7 is reading your question…');
  const [vec] = await v7call('embed', { texts: [text] });
  await call('v7q', { text, vec: { q: vec.q, s: vec.s, T: vec.T } });
}
async function doRecall() {
  const text = $('q').value.trim(); if (!text) { say('Ask something about your notes.'); return; }
  enable(['bRecall', 'bPlan', 'bAsk'], false); say('Looking through your notes…');
  await guarded('Ask', () => v7ForQuestion(text));
  const r = await guarded('Ask', () => call('turn', { text }));
  enable(['bRecall', 'bPlan', 'bAsk'], true); if (r && S.info) enable(['bExport', 'bPeer'], true);
  if (!r) return;
  if (r.error) { say(r.error); return; }
  S.traces.push(r.trace); S.last = r.answer ? { text, notes: r.answer.notes } : S.last; $('bByok').disabled = !S.last;
  renderRecall(r);
  if (r.answer) { renderAnswer(r.answer, r.trace.length ? ` · plan: ${esc(r.trace.map((t) => t.action).join(' → '))}` : ''); $('meters').innerHTML = `turn: <b>${(r.ms / 1000).toFixed(2)} s</b> · asked <b>${r.answer.asked}</b> · escalated <b>${r.answer.escalatedCount}</b>${r.v7 ? ' · <b>vertex 7 read this one</b>' : ''}<br>tiny node: ${fmt(r.answer.ops.tiny)} multiply-adds · big node: ${fmt(r.answer.ops.big)}`; }
  say(r.recall.refused ? 'It does not have that in your notes, and it says so.' : `Quoted ${r.recall.source.label}, in ${(r.ms / 1000).toFixed(2)} s.`);
}

// ---- vertex 7: a bigger reader the page loads on request, from this site only ------------------------------------------------------------------------
let v7w = null, v7id = 0; const v7pending = new Map();
function v7start() {
  if (v7w) return true;
  if (typeof Worker !== 'function' || typeof Blob !== 'function') return false;
  v7w = new Worker(URL.createObjectURL(new Blob([V7_SOURCES + '\n' + V7_WORKER], { type: 'text/javascript' })), { type: 'module' });
  v7w.onmessage = (e) => { const m = e.data; if (m.progress) return onV7Progress(m.progress); const p = v7pending.get(m.id); if (!p) return; v7pending.delete(m.id); m.ok ? p.res(m.result) : p.rej(new Error(m.error)); };
  return true;
}
const v7call = (cmd, args) => new Promise((res, rej) => { if (!v7start()) return rej(new Error('this browser cannot run vertex 7')); const id = ++v7id; v7pending.set(id, { res, rej }); v7w.postMessage({ id, cmd, args }); });
function onV7Progress(p) {
  if (p.kind === 'v7load') { $('v7prog').style.width = `${(100 * p.done).toFixed(1)}%`; $('v7s').textContent = `Downloading vertex 7 from this site: ${(100 * p.done).toFixed(0)}% of 358 MB. Your notes are not sent.`; }
  if (p.kind === 'v7embed') { $('v7prog').style.width = `${(100 * p.done / p.of).toFixed(1)}%`; $('v7s').textContent = `Vertex 7 is reading your notes: ${p.done} of ${p.of}.`; }
}
async function doV7() {
  if (!S.info || !S.info.read) { say('Index and read your notes first; vertex 7 then reads them too.'); return; }
  $('bV7').disabled = true; S.v7.state = 'loading';
  try {
    $('v7s').textContent = 'Starting vertex 7…';
    await v7call('load', { base: new URL('../femto-cube-vertex7/', location.href).href });
    const need = await call('v7need');
    for (let i = 0; i < need.length; i += 8) {
      const part = need.slice(i, i + 8), vecs = await v7call('embed', { texts: part.map((x) => x.text) });
      await call('v7notes', { vecs: vecs.map((v, k) => ({ id: part[k].id, q: v.q, s: v.s })) });
      $('v7prog').style.width = `${(100 * Math.min(need.length, i + 8) / need.length).toFixed(1)}%`; $('v7s').textContent = `Vertex 7 is reading your notes: ${Math.min(need.length, i + 8)} of ${need.length}.`;
    }
    S.v7.state = 'ready'; $('v7s').textContent = 'Vertex 7 is loaded and has read your notes. When the tiny node is unsure, it reads the question and the big node answers with it.'; $('v7prog').style.width = '100%';
  } catch (e) { S.v7.state = 'off'; $('v7s').textContent = `Vertex 7 did not load: ${e.message}`; $('bV7').disabled = false; }
}
async function doByok() {
  const url = $('kUrl').value.trim().replace(/\/$/, ''), key = $('kKey').value, model = $('kModel').value.trim(), L = S.last;
  if (!L) { $('byokOut').textContent = 'Ask the mind first; this sends that note and its nearest notes.'; return; }
  if (!/^https:\/\//.test(url) || !key || !model) { $('byokOut').textContent = 'Give an https address, a model and a key.'; return; }
  $('byokOut').textContent = `Sending one note and three nearest notes to ${new URL(url).host} …`;
  try {
    const r = await fetch(`${url}/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json', authorization: `Bearer ${key}` }, body: JSON.stringify({ model, messages: [{ role: 'system', content: `File the note under exactly one of these topics: ${S.info.topics.map((t) => t.name).join('; ')}. Reply with the topic and one sentence.` }, { role: 'user', content: `Note: ${L.text}\n\nNearest notes:\n${L.notes.map((n) => `[${n.topic}] ${n.text}`).join('\n')}` }] }) });
    const j = await r.json();
    $('byokOut').textContent = (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || `The address answered with an error: ${r.status}.`;
  } catch (e) { $('byokOut').textContent = `That did not go through: ${e.message}.`; }
}
async function doCold() {
  const r = await guarded('Forget', () => call('cold'));
  if (!r) return;
  S.info = r; S.curve = []; drawMem(); S.connected = false; $('bPeer').textContent = 'Connect a second node';
  say('The mind has forgotten everything it read (the planner keeps what it learned from practising). Press “Plan, then ask” and watch it decide what to read first.');
  enable(['bAsk', 'bRecall', 'bV7', 'bPeer', 'bExport'], false); enable(['bRead'], true);
}
async function doPeer() {
  if (!S.connected) {
    $('bPeer').disabled = true; say('Growing a second node on its own view of the notes and joining it to the first with one rotation…');
    const r = await guarded('Second node', () => call('peer'));
    $('bPeer').disabled = false;
    if (!r) return;
    if (r.error) { say(r.error); return; }
    S.connected = true; $('bPeer').textContent = 'Ask the second node';
    say(`Second node connected: ${r.anchors} shared notes, one rotation in ${r.k} dimensions, a tongue of ${r.cells} signs with ${r.nests} nested cells. Ask it something.`);
    return;
  }
  const text = $('q').value.trim(); if (!text) { say('Type a note to file.'); return; }
  const r = await guarded('Second node', () => call('peerAsk', { text }));
  if (!r) return;
  if (r.error) { say(r.error); return; }
  $('answer').innerHTML = `<div class="big">${esc(r.topic.replace(/\s*\(.*$/, ''))}</div><div class="mini">the second node answered, from your note's vector turned by one rotation into its own space (similarity ${r.sim.toFixed(2)}); this mind alone says ${esc((r.mine || '?').replace(/\s*\(.*$/, ''))}</div>`;
  $('route').innerHTML = `<div class="rt"><span class="nd">tongue →</span> ${r.up.bytes} bytes <code>${esc(r.up.hex)}</code> read as ${esc(r.up.read)}</div><div class="rt"><span class="nd big">← tongue</span> ${r.down.bytes} bytes <code>${esc(r.down.hex)}</code> read as ${esc(r.down.read)}</div><div class="rt">the same ask in words: ${r.english} bytes · in the tongue: ${r.up.bytes}</div>`;
}

// ---- export, load, the offline runner ------------------------------------------------------------------------------------------------
function download(name, text, type) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500); }
async function doExport() {
  const text = await guarded('Export', () => call('export'));
  if (!text) return;
  download('weave-mind.json', text, 'application/json');
  say(`Exported the whole mind: ${fmt(text.length)} bytes. Your notes, the memory's carried weights, the tiny and big nodes, the world model and the tongue, with a SHA-256 over all of it. Run it offline with the runner.`);
}
async function doLoad(file) {
  const text = await file.text();
  const r = await guarded('Load', () => call('load', { text }));
  if (!r) return;
  if (r.error) { say(r.error); return; }
  S.info = r; S.connected = false; $('bPeer').textContent = 'Connect a second node';
  say(`Loaded ${file.name}: ${r.items} notes, ${r.read} read, ${fmt(r.chars)} characters carried in memory${r.hasWorld ? ', a trained planner' : ''}. It continues exactly where it stopped.`);
  enable(['bRead', 'bAsk', 'bRecall', 'bExport', 'bPeer'], true); enable(['bPractise', 'bCold'], true); enable(['bPlan'], r.hasWorld); enable(['bV7'], r.read > 0);
}
function runnerText() { return RUNNER_HEAD + '\n' + SOURCES + '\n\n' + RUNNER_TAIL; }

// ---- start ---------------------------------------------------------------------------------------------------------------------------
const ready = (async () => {
  render(); drawMem(); extras();
  if (S.run && $('crystal')) S.crystal = CRYSTAL.mount($('crystal'), { energy: 0.9 });
  if (S.crystal) { render(); S.crystal.onHover((i) => { const v = S.verdicts[i]; if (v) $('facet').innerHTML = `<b>${v.id} ${esc(v.name)}</b> · ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL, kept' : 'sealing'} · ${esc(v.result)}`; }); }
  $('rejudge').addEventListener('click', rejudge);
  if (startWorker()) {
    $('bIndex').addEventListener('click', doIndex); $('bRead').addEventListener('click', doRead); $('bPractise').addEventListener('click', doPractise);
    $('bRecall').addEventListener('click', doRecall); $('bV7').addEventListener('click', doV7); $('bAsk').addEventListener('click', doAsk); $('bPlan').addEventListener('click', doPlan); $('bPeer').addEventListener('click', doPeer); $('bCold').addEventListener('click', doCold); $('bByok').addEventListener('click', doByok); $('bExport').addEventListener('click', doExport);
    $('useSample').addEventListener('click', () => { $('notes').value = DATA.sample; say('The sample notes are in. Press Index.'); });
    $('noteFile').addEventListener('change', async (e) => { const parts = []; for (const f of e.target.files) parts.push(`### FILE ${f.name.replace(/\.[^.]+$/, '')}\n\n${await f.text()}`); $('notes').value = parts.join('\n\n'); say(`${e.target.files.length} file(s) loaded, one topic each. Press Index.`); });
    $('loadMind').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) doLoad(f); });
    $('bRunner').addEventListener('click', () => { download('weave-runner.mjs', runnerText(), 'text/javascript'); say('Saved the offline runner: node weave-runner.mjs weave-mind.json --ask "a note to file". No packages, no network.'); });
    $('notes').addEventListener('dragover', (e) => e.preventDefault());
    $('notes').addEventListener('drop', async (e) => { e.preventDefault(); const parts = []; for (const f of e.dataTransfer.files) parts.push(`### FILE ${f.name.replace(/\.[^.]+$/, '')}\n\n${await f.text()}`); if (parts.length) $('notes').value = parts.join('\n\n'); });
  } else { say('This browser cannot run the mind: it needs Web Workers.'); }
  if ('serviceWorker' in navigator && location.protocol.startsWith('http')) { try { await navigator.serviceWorker.register('sw.js'); } catch { /* offline use is optional */ } }
  HOUSE.reveal(document); HOUSE.light(document);
  // the page's own typefaces are part of loading it: every face is fetched before the audit starts counting, so a call after that is a call
  if (document.fonts && document.fonts.load) { try { await Promise.all([...document.fonts].map((f) => f.load().catch(() => null))); await document.fonts.ready; } catch { /* no font API */ } }
  armAudit();
})();
window.__build = { ready, S, render, rejudge, call, v7call, runnerText, doIndex, doRead, doPractise, doAsk, doPlan, doPeer, doExport };
