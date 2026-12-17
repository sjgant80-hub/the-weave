// client-walk.mjs — the simulated prospective-client walkthrough. Buyer personas open the live page cold, read what a visitor reads (the
// text of the page, with every closed section opened), and report every gap. The reader is a language model running on this machine, so
// nothing about the page leaves it. The record is data/client-walk.json: each persona's gaps, and what was fixed because of them.
//   node scripts/client-walk.mjs <url|file> [--model <ollama model>] [--out data/client-walk.json]
import { readFileSync, writeFileSync } from 'node:fs';
const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i < 0 ? d : a[i + 1]; };
const src = a.find((x) => !x.startsWith('--') && x !== opt('--model') && x !== opt('--out'));
const html = /^https?:/.test(src) ? await (await fetch(src)).text() : readFileSync(src, 'utf8');
const body = html.slice(html.indexOf('<body>'), html.indexOf('<script type="module">'));
const text = body.replace(/<script[\s\S]*?<\/script>/g, ' ').replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<(br|\/p|\/li|\/tr|\/h\d|\/div|\/summary)[^>]*>/g, '\n').replace(/<[^>]+>/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/[ \t]+/g, ' ').replace(/\n\s*\n+/g, '\n').trim();
const PERSONAS = [
  ['CEO', 'a chief executive who decides whether the company buys this. You care about what it does for the business, the risk, and whether the claims are believable.'],
  ['CFO', 'a finance chief. You want to know what it costs, what it saves, and how the saving is worked out. You distrust numbers with no source.'],
  ['COO', 'an operations chief. You want to know how a team would use it on Monday, how long it takes to roll out, and who supports it.'],
  ['CTO / CISO', 'a technology and security chief. You want to know where data goes, what it runs on, how it is deployed and what it cannot do.'],
  ['Support lead', 'a support team lead with thousands of tickets sorted under topics. You want to know whether you can use it on your own tickets today, step by step.'],
  ['Skeptic', 'an engineer who reads every claim looking for the one that is not backed by a number or a limit. You want the honest weak points.'],
];
const model = opt('--model', 'qwen2.5:7b'), out = [];
// a model on a laptop CPU can take many minutes to start answering a long page: plain http, no header timeout
import { request } from 'node:http';
const ask = (body) => new Promise((res, rej) => { const q = request({ host: '127.0.0.1', port: 11434, path: '/api/generate', method: 'POST', headers: { 'content-type': 'application/json' }, timeout: 0 }, (r) => { let t = ''; r.on('data', (d) => (t += d)); r.on('end', () => { try { res(JSON.parse(t)); } catch (e) { rej(e); } }); }); q.on('error', rej); q.end(body); });
for (const [role, who] of PERSONAS) {
  const prompt = `You are ${who} You have just opened a web page cold. Below is everything on it, every section opened.\n\n----- PAGE -----\n${text.slice(0, 20000)}\n----- END -----\n\nAnswer as that person, in plain words. Reply with ONLY a JSON object: {"what_it_is": "one sentence in your own words", "understood": true or false, "would_try_it": true or false, "gaps": ["each question you still have that the page does not answer"], "confusing": ["each part you could not follow"], "unsupported_claims": ["each claim with no number or evidence behind it"]}. Be specific. Empty lists are allowed only if you really have none.`;
  const j = await ask(JSON.stringify({ model, prompt, stream: false, format: 'json', options: { temperature: 0.2, num_ctx: 12288 } }));
  let rep; try { rep = JSON.parse(j.response); } catch { rep = { error: 'the reply was not JSON', raw: String(j.response).slice(0, 400) }; }
  out.push({ role, ...rep }); console.log(role, JSON.stringify(rep).slice(0, 600));
}
writeFileSync(opt('--out', 'data/client-walk.json'), JSON.stringify({ v: 'the-weave-client-walk/1', at: new Date().toISOString(), page: /^https?:/.test(src) ? src : 'file', words: text.split(/\s+/).length, reader: 'a language model running on this machine', personas: out }, null, 1) + '\n');
