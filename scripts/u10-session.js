// u10-session.js — the measurement behind claim U10. Paste it into the console of the live page (or send it with a browser tool): it indexes the sample notes,
// then asks the mind's worker to read five texts on WebGPU and on the gated CPU kernel and compare every character's loss and the whole carried state, and
// to make the GPU disagree on purpose and show the page falls back to the CPU. The result is data/u10.json.
(async () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms)), $ = (id) => document.getElementById(id), B = window.__build;
  const until = async (f, secs) => { for (let i = 0; i < secs * 2; i++) { if (f()) return true; await sleep(500); } return false; };
  $('useSample').click(); await sleep(200); $('bIndex').click(); await until(() => !$('bRead').disabled, 60);
  const src = document.getElementById('notes').value.split(/\n{2,}/).filter((p) => p.length > 400 && !p.startsWith('###')), pick = [src[3], src[40], src[90], src[130], src[200]].filter(Boolean).map((t) => t.slice(0, 1400));
  const r = await B.call('gpuTest', { texts: pick });
  const info = B.S.engine || null;
  const cpuMs = r.rows ? r.rows.map((x) => x.fastMs).sort((a, b) => a - b)[Math.floor(r.rows.length / 2)] : null, gpuMs = r.rows ? r.rows.map((x) => x.gpuMs).sort((a, b) => a - b)[Math.floor(r.rows.length / 2)] : null, gatedMs = r.rows ? r.rows.map((x) => x.gatedMs).sort((a, b) => a - b)[Math.floor(r.rows.length / 2)] : null;
  const ad = navigator.gpu ? await navigator.gpu.requestAdapter() : null;
  const out = { ...r, cpuMs, gpuMs, gatedMs, adapterInfo: ad && ad.info ? { vendor: ad.info.vendor, architecture: ad.info.architecture } : null, at: new Date().toISOString(), ua: navigator.userAgent.slice(0, 120) };
  window.__u10 = out; return out;
})();
