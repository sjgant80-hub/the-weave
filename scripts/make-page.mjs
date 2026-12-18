// make-page.mjs — build index.html in two steps.
//   1 build()   page/template.html with every kernel inlined byte for byte in its own scope (its import lines rewritten
//               to read the scopes before it, its "export " keywords and default-export line dropped), then the page script
//   2 bake()    run that same page script here, over a stand-in for the page, and write what it renders (every number,
//               receipt and row from the recorded run) into the HTML. So the page reads the same with scripts off,
//               and nothing ships as a bare placeholder: a value no run has measured reads "not measured yet".
// In the browser the script renders again from the same data. test/page.test.mjs checks index.html is this build exactly.
//   node scripts/make-page.mjs
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

// [namespace, file] in dependency order; each module may import only from the ones above it
export const KERNELS = [
  // the house kit (the crystal and the motion), as vendored
  ['CRYSTAL', 'vendor/house/crystal.js'], ['HOUSE', 'vendor/house/house.js'],
  // the five organs' gated kernels, byte for byte (vendor/organs/SOURCE.json pins every file)
  ['LW_NN', 'vendor/organs/live-weights/nn.mjs'], ['LW_TAPE', 'vendor/organs/live-weights/tape.mjs'], ['LW_TTT', 'vendor/organs/live-weights/ttt.mjs'],
  ['LW_TASKS', 'vendor/organs/live-weights/tasks.mjs'], ['LW_FUSED', 'vendor/organs/live-weights/fused.mjs'],
  ['FC_FEAT', 'vendor/organs/femto-cube/featurize.mjs'], ['FC_BPE', 'vendor/organs/femto-cube/bpe.mjs'], ['FC_FEMTO', 'vendor/organs/femto-cube/femto.mjs'], ['FC_COORD', 'vendor/organs/femto-cube/coordinator.mjs'],
  ['WE_KERNEL', 'vendor/organs/world-engine/kernel.mjs'], ['WE_NN', 'vendor/organs/world-engine/nn.mjs'], ['WE_WORLD', 'vendor/organs/world-engine/world.mjs'],
  ['WE_JEPA', 'vendor/organs/world-engine/jepa.mjs'], ['WE_PRED', 'vendor/organs/world-engine/predictor.mjs'], ['WE_PLAN', 'vendor/organs/world-engine/planner.mjs'],
  ['PS_KERNEL', 'vendor/organs/platonic-stitch/kernel.mjs'], ['PS_WORLD', 'vendor/organs/platonic-stitch/world.mjs'], ['PS_ALIGN', 'vendor/organs/platonic-stitch/align.mjs'],
  ['EL_TONGUE', 'vendor/organs/emergent-language/tongue.mjs'], ['SHA', 'vendor/light/sha256.mjs'],
  // this repository's own kernels
  ['CODEC', 'src/codec.mjs'], ['TEXT', 'src/text.mjs'], ['TINY', 'src/tiny.mjs'], ['V7', 'src/v7.mjs'], ['RECALL', 'src/recall.mjs'], ['FASTMEM', 'src/fastmem.mjs'], ['GPUCHECK', 'src/gpucheck.mjs'], ['MEMORY', 'src/memory.mjs'], ['PLAN', 'src/plan.mjs'], ['MIND', 'src/mind.mjs'],
  ['PEER', 'src/peer.mjs'], ['BUNDLE', 'src/bundle.mjs'], ['CLAIMS', 'src/claims.mjs'],
];
// the kernels a worker and the offline runner need, as source text (everything but the house kit and the claims judge)
export const PORTABLE = KERNELS.map(([ns]) => ns).filter((ns) => !['CRYSTAL', 'HOUSE', 'CLAIMS'].includes(ns));
// what bake() writes into the page: these ids, and every data-bind
export const BAKED = ['facet', 'receipts', 'claimStack', 'traceBox', 'limitBox', 'cOut'];
const LF = (s) => s.split('\r\n').join('\n');
// the namespace of the kernel a module imports: its path, worked out from the importing file, found in KERNELS
const norm = (p) => { const out = []; for (const x of p.split('/')) { if (x === '..') out.pop(); else if (x !== '.' && x !== '') out.push(x); } return out.join('/'); };
const nsOf = (spec, from) => {
  const path = norm(`${from.split('/').slice(0, -1).join('/')}/${spec}`);
  const hit = KERNELS.find(([, f]) => f === path);
  if (!hit) throw new Error(`${from}: cannot inline the import of ${spec}`);
  return hit[0];
};
// rewrite(line, from) → the import line as a read of an earlier scope, or null when the line is not an import
export function rewrite(line, from) {
  let m = line.match(/^import\s+\{([^}]*)\}\s+from\s+'([^']+)';\s*$/);
  if (m) return `const { ${m[1].split(',').map((s) => s.trim()).filter(Boolean).map((s) => s.replace(/^(\w+)\s+as\s+(\w+)$/, '$1: $2')).join(', ')} } = ${nsOf(m[2], from)};`;
  m = line.match(/^import\s+(\w+)\s+from\s+'([^']+)';\s*$/);
  // a kernel imported under its own scope name needs no line: the scope above is already in reach under that name
  if (m) return m[1] === nsOf(m[2], from) ? `// ${m[1]}: the scope above, under the same name` : `const ${m[1]} = ${nsOf(m[2], from)};`;
  return null;
}
// body(src, file) → the module as page code, and the names it exports
export function body(src, file) {
  const text = LF(src);
  const names = [...text.matchAll(/^export (?:async )?(?:function|const|let|class) (\w+)/gm)].map((m) => m[1]);
  // export { a as b, c } lists: the names they publish, and the lines are dropped
  for (const m of text.matchAll(/^export \{([^}]*)\};?[ \t]*$/gm)) for (const part of m[1].split(',').map((x) => x.trim()).filter(Boolean)) { const [from, , to] = part.split(/\s+/); names.push(to ? `${to}: ${from}` : from); }
  const code = text.split('\n').filter((l) => !l.startsWith('export default ') && !/^export \{[^}]*\};?[ \t]*$/.test(l)).map((l) => rewrite(l, file) ?? l).join('\n').replace(/^export /gm, '').trim();
  return { code, names };
}
export const scopeAll = (read) => KERNELS.map(([ns, file]) => {
  const b = body(read(file), file), names = b.names;
  // femto-cube's comment test holds the regex /<!--/: inside an inline script that must read <\!-- (the same regex, one escape added)
  const code = b.code.replace(/<!--/g, '<\\!--');
  if (/<\/script/i.test(code)) throw new Error(`${file} holds a sequence that would end an inline script`);
  return [ns, `// ${file}, inlined byte for byte (imports read the scopes above; export removed)\nconst ${ns} = (() => {\n${code}\nreturn { ${names.join(', ')} };\n})();`];
});
export function build(root = '.') {
  const read = (p) => LF(readFileSync(`${root}/${p}`, 'utf8'));
  const scoped = scopeAll(read);
  const kernels = scoped.map(([, c]) => c).join('\n\n');
  const portable = scoped.filter(([ns]) => PORTABLE.includes(ns)).map(([, c]) => c).join('\n\n');
  const json = (o) => JSON.stringify(o).replace(/</g, '\\u003c').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');
  const opt = (p) => { try { return JSON.parse(read(p)); } catch { return null; } };
  const data = { run: opt('data/run.json'), model: opt('data/models/weave-text.json'), sample: read('data/sample-notes.txt'), organs: opt('vendor/organs/SOURCE.json'), gates: opt('data/gates.json'), u5: opt('data/u5.json'), u10: opt('data/u10.json'), u5v: opt('data/u5v.json'), frozen: opt('data/run-frozen.json'), seal: opt('SEAL.json'), diag: opt('data/diagnose-u2.json') };
  return read('page/template.html').replace('/*HOUSE_CSS*/', () => read('vendor/house/house.css').trim()).replace('/*PAGE_CSS*/', () => read('page/style.css').trim())
    .replace('/*EXPLAINERS*/', () => read('page/explainers.html').trim()).replace('/*KERNELS*/', () => kernels)
    .replace('/*SOURCES*/', () => `// the portable kernels as text, for the mind's worker and the offline runner\nconst SOURCES = ${json(portable)};\nconst V7_SOURCES = ${json(scoped.filter(([ns]) => ['FC_BPE', 'V7'].includes(ns)).map(([, c]) => c).join('\n\n'))};\nconst V7_WORKER = ${json(read('page/v7worker.js'))};\nconst GPU_SRC = ${json(read('vendor/organs/live-weights/gpu.js'))};\nconst RUNNER_TAIL = ${json(read('page/runner-tail.mjs'))};\nconst RUNNER_HEAD = ${json(runnerHead())};\nconst WORKER_CODE = ${json(read('page/worker.js'))};`)
    .replace('/*DATA*/', () => json(data)).replace('/*APP*/', () => read('page/app.js').trim());
}
export const runnerHead = () => `#!/usr/bin/env node\n// weave-runner.mjs — the weave's mind, offline: the five organs' kernels and the wiring, in one file. No packages, no network.\n//   node weave-runner.mjs mind.json --ask "a note to file" [--force tiny|big] [--json]\n//   node weave-runner.mjs mind.json --read more-notes.txt --export mind2.json\n// Powered by the Konomi architecture, created by Thomas Frumkin.\n// DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.`;
// runnerFile(root) → the offline runner: the portable kernels and the command line, one file, no packages, no network
export function runnerFile(root = '.') {
  const read = (p) => LF(readFileSync(`${root}/${p}`, 'utf8'));
  return `${runnerHead()}\n${scopeAll(read).filter(([ns]) => PORTABLE.includes(ns)).map(([, c]) => c).join('\n\n')}\n\n${read('page/runner-tail.mjs')}`;
}

const escText = (s) => String(s ?? '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
let runs = 0;
// bake(html, root) → the html with what the page script renders written into it
export async function bake(html, root = '.') {
  const made = new Map(), binds = new Map();
  const initial = {};
  for (const m of html.matchAll(/<input[^>]*\sid="([^"]+)"[^>]*>/g)) initial[m[1]] = (m[0].match(/\svalue="([^"]*)"/) || [, ''])[1];
  for (const m of html.matchAll(/<select[^>]*\sid="([^"]+)"[^>]*>\s*<option value="([^"]*)"/g)) initial[m[1]] = m[2];
  for (const m of html.matchAll(/<textarea[^>]*\sid="([^"]+)"[^>]*>([^<]*)<\/textarea>/g)) initial[m[1]] = m[2];
  const stub = (key, into) => {
    if (into.has(key)) return into.get(key);
    const e = { id: key, _html: null, value: initial[key] ?? '', style: {}, dataset: {}, disabled: false, addEventListener() {}, click() {}, querySelector() { return stub(`${key}/child`, new Map()); } };
    Object.defineProperty(e, 'innerHTML', { get() { return e._html ?? ''; }, set(v) { e._html = String(v); } });
    Object.defineProperty(e, 'textContent', { get() { return e._html ?? ''; }, set(v) { e._html = escText(v); } });
    into.set(key, e);
    return e;
  };
  const doc = {
    documentElement: { dataset: {} }, getElementById: (id) => stub(id, made), addEventListener() {}, createElement: () => stub('created', new Map()),
    querySelectorAll: (sel) => { const m = sel.match(/^\[data-bind="([^"]+)"\]$/); return m ? [stub(m[1], binds)] : []; },
  };
  const g = globalThis, keep = { document: g.document, window: g.window, fetch: g.fetch, ls: Object.getOwnPropertyDescriptor(g, 'localStorage') };
  const local = { getItem: () => null, setItem() {}, removeItem() {} };
  g.document = doc; g.window = g;
  try { Object.defineProperty(g, 'localStorage', { value: local, configurable: true, writable: true }); } catch { /* the script guards every use */ }
  g.fetch = async (p) => { try { const text = readFileSync(`${root}/${p}`, 'utf8'); return { ok: true, json: async () => JSON.parse(text), text: async () => text }; } catch { return { ok: false, json: async () => null, text: async () => '' }; } };
  try {
    const code = html.slice(html.indexOf('<script type="module">') + 22, html.lastIndexOf('</script>'));
    await import('data:text/javascript;base64,' + Buffer.from(`${code}\n// bake ${++runs}`).toString('base64'));
    await g.__build.ready;
  } finally {
    g.document = keep.document; g.window = keep.window; g.fetch = keep.fetch;
    try { if (keep.ls) Object.defineProperty(g, 'localStorage', keep.ls); else delete g.localStorage; } catch { /* leave it */ }
  }
  let out = html;
  const put = (attr, key, value) => {
    const re = new RegExp(`(<([a-z0-9]+)\\b[^>]*\\s${attr}="${key.replace(/[.$]/g, '\\$&')}"[^>]*>)[^<]*(</\\2>)`, 'g');
    let n = 0;
    out = out.replace(re, (m, open, tag, close) => { n++; return open + value + close; });
    if (n === 0) throw new Error(`bake: no plain-text element on the page for ${attr}="${key}"`);
  };
  for (const id of BAKED) { const e = made.get(id); if (!e || e._html === null) throw new Error(`bake: the script rendered nothing into #${id}`); put('id', id, e._html); }
  for (const [key, e] of binds) if (e._html !== null) put('data-bind', key, e._html);
  return out;
}
export async function page(root = '.') { return bake(build(root), root); }

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  mkdirSync('dist', { recursive: true });
  writeFileSync('dist/weave-runner.mjs', runnerFile());
  writeFileSync('index.html', await page());
  console.log('index.html built and baked; dist/weave-runner.mjs written');
}
