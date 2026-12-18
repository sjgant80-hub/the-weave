// baseline.mjs — writes witness.baseline.json from the survivors of the mutation gate (.wj/<kernel>.json, from tools/wit2.sh) and
// the reasons in tools/baseline-rules.json. A survivor with no reason stops it: nothing is baselined without one.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
const rules = JSON.parse(readFileSync(new URL('baseline-rules.json', import.meta.url), 'utf8')), out = [], missing = [];
for (const k of ['codec', 'text', 'tiny', 'memory', 'plan', 'mind', 'peer', 'bundle', 'claims', 'v7', 'recall', 'fastmem', 'gpucheck']) {
  const f = `.wj/${k}.json`; if (!existsSync(f)) { missing.push(`${k}: no gate record`); continue; }
  const s = readFileSync(f, 'utf8'), j = JSON.parse(s.slice(s.indexOf('{'), s.lastIndexOf('}') + 1));
  if (j.baselineFailed) { missing.push(`${k}: the unmutated suite failed`); continue; }
  for (const m of j.survived) {
    const r = rules.find((x) => x.source === `${k}.mjs` && x.mutation === m.mutation && m.snippet.includes(x.match.slice(0, Math.min(x.match.length, 60))));
    if (!r) missing.push(`${k}.mjs:${m.line} ${m.mutation} | ${m.snippet}`); else out.push({ source: `${k}.mjs`, line: m.line, mutation: m.mutation, snippet: m.snippet, reason: r.reason });
  }
}
if (missing.length) { console.error('no reason for:\n' + missing.join('\n')); process.exit(1); }
writeFileSync('witness.baseline.json', JSON.stringify(out, null, 1) + '\n');
console.log(`witness.baseline.json: ${out.length} reviewed-equivalent mutants`);
