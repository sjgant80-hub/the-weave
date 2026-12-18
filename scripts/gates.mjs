// gates.mjs (the-weave) — run the witness mutation gate on every gated file and record the result in data/gates.json.
//   node scripts/gates.mjs --witness <path to witness.mjs> [--check] [--only <file>]
// --check (CI): every gate must be CLEAN and match the committed counts, or this exits 1. Nothing is exempted:
// a file listed under "nothing to mutate" is listed with its reason, and is never counted as a pass.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';

export const GATED = [
  ['src/claims.mjs', ['test/claims.test.mjs']],
  ['src/codec.mjs', ['test/codec.test.mjs']],
  ['src/text.mjs', ['test/text.test.mjs']],
  // tiny's tests take a second; one mutant of it allocates without end (about a gigabyte a second), so it is given 8 s, not 120: on a hosted runner
  // the 120 s timeout is never reached, the runner is taken down first
  ['src/tiny.mjs', ['test/tiny.test.mjs'], 8000],
  ['src/memory.mjs', ['test/memory.test.mjs']],
  ['src/plan.mjs', ['test/plan.test.mjs']],
  ['src/mind.mjs', ['test/mind.test.mjs']],
  ['src/peer.mjs', ['test/peer.test.mjs']],
  ['src/bundle.mjs', ['test/bundle.test.mjs']],
  ['src/v7.mjs', ['test/v7.test.mjs']],
  ['src/recall.mjs', ['test/recall.test.mjs']],
  ['src/fastmem.mjs', ['test/fastmem.test.mjs']],
  ['src/gpucheck.mjs', ['test/gpucheck.test.mjs']],
  ['genome/cell.mjs', ['test/genome.test.mjs']],
];
export const NOTHING_TO_MUTATE = {
  'genome/io.mjs, judge.mjs, lane.mjs, health.mjs, tombstone.mjs': "the estate genome's hook template, byte for byte; gated in estate-genome",
  'vendor/house/**': 'the house kit and its ship gate, byte for byte; gated in house-standard',
  'vendor/light/**': 'LIGHT (pinned by SHA-256 in vendor/light/SOURCE.json, held by test/light.test.mjs) and its store shim, byte for byte; the shim is mutation-gated in house-standard, the codec in konomium-vault',
  'vendor/organs/**': "the five organs' gated kernels, byte for byte: pinned by SHA-256 in vendor/organs/SOURCE.json and held by test/organs.test.mjs; each is mutation-gated in its own repository (live-weights, femto-cube, world-engine, platonic-stitch, emergent-language); live-weights' gpu.js (the WebGPU kernel in WGSL) and femto-cube's bpe.mjs are pinned the same way, and gpu.js is, as in its own repository, not mutation-gated: claim U10 holds it to the gated CPU kernel on every load",
  'page/app.js, page/worker.js, page/runner-tail.mjs, scripts/*.mjs': 'the page glue (drawing, the worker\'s message plumbing, the command line, the build and the sealed run): not kernels; the page test builds the page and runs its script, the sealed run exercises every kernel it calls, and the offline runner is held to the in-page answers by claim U4',
};

const args = process.argv.slice(2);
const opt = (k) => { const i = args.indexOf(k); return i < 0 ? null : args[i + 1]; };
const witness = opt('--witness'), only = opt('--only'), checkMode = args.includes('--check');
// --list: the gated files as JSON, so CI can gate each in a job of its own (one job for all would run for hours)
if (args.includes('--list')) { console.log(JSON.stringify(GATED.map(([f]) => f))); process.exit(0); }
// --record: the committed record lists exactly the gated files, each CLEAN, and its totals are theirs
if (args.includes('--record')) {
  const g = existsSync('data/gates.json') ? JSON.parse(readFileSync('data/gates.json', 'utf8')) : { files: {} }, rows = Object.values(g.files || {});
  const same = JSON.stringify(Object.keys(g.files || {}).sort()) === JSON.stringify(GATED.map(([f]) => f).sort());
  const ok = same && g.clean === true && rows.every((f) => f.clean === true) && g.total === rows.reduce((a, f) => a + f.total, 0) && g.killed === rows.reduce((a, f) => a + f.killed, 0);
  console.log(ok ? `the gate record lists all ${rows.length} gated files, each CLEAN: ${g.killed}/${g.total}` : 'the gate record is incomplete, not clean, or its totals are not its files\'');
  process.exit(ok ? 0 : 1);
}
if (!witness || !existsSync(witness)) { console.error('usage: node scripts/gates.mjs --witness <witness.mjs> [--check] [--only <file>]'); process.exit(2); }

const committed = existsSync('data/gates.json') ? JSON.parse(readFileSync('data/gates.json', 'utf8')) : { files: {} };
// a file that is no longer gated (renamed or removed) is dropped from the record, never kept as a pass or a fail
const files = Object.fromEntries(Object.entries(committed.files).filter(([f]) => GATED.some(([g]) => g === f)));
let bad = 0;
for (const [file, tests, ms] of GATED) {
  if (only && only !== file) continue;
  const r = spawnSync(process.execPath, [witness, 'mutate', file, '--cap', '100000', '--timeout', String(ms || 120000), '--test', 'node', '--test', ...tests], { encoding: 'utf8', maxBuffer: 64 << 20 });
  const out = r.stdout || '';
  let j = null;
  try { j = JSON.parse(out.slice(out.indexOf('{'), out.lastIndexOf('}') + 1)); } catch { j = null; }
  const got = j ? { total: j.total, killed: j.killed, ignored: (j.ignored || []).length, clean: j.clean === true } : { total: 0, killed: 0, ignored: 0, clean: false };
  const was = committed.files[file];
  const drift = checkMode && (!was || was.total !== got.total || was.killed !== got.killed || (was.ignored || 0) !== got.ignored);
  if (!got.clean || drift) bad++;
  console.log(`${got.clean ? 'CLEAN' : 'NOT CLEAN'} ${got.killed}/${got.total}  ${file}${drift ? '  (differs from data/gates.json)' : ''}`);
  if (j && !got.clean) for (const s of j.survived || []) console.log('  survivor: ' + JSON.stringify(s).slice(0, 200));
  files[file] = got;
}
if (!checkMode) {
  const total = Object.values(files).reduce((a, f) => a + f.total, 0), killed = Object.values(files).reduce((a, f) => a + f.killed, 0);
  writeFileSync('data/gates.json', JSON.stringify({ witness: 'v0.6', total, killed, clean: Object.values(files).every((f) => f.clean), files, nothingToMutate: NOTHING_TO_MUTATE }, null, 1) + '\n');
}
process.exit(bad ? 1 : 0);
