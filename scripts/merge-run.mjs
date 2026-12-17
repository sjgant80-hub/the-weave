// merge-run.mjs — the two rounds as one record, data/run.json. U1, U1R, U2, U6 and U7 are round 1's measurements (CLAIMS.md, "Round 2"):
// the run script's two defects touched only U3 and U4, which are round 2's. Round 1's U3 and U4 are kept in the record as `round1`.
//   node scripts/merge-run.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
const sha = (f) => createHash('sha256').update(readFileSync(f)).digest('hex').slice(0, 16);
const r1 = JSON.parse(readFileSync('data/run-r1.json', 'utf8')), r2 = JSON.parse(readFileSync('data/run-r2.json', 'utf8'));
const run = { ...r1, v: 'the-weave-run/2', u3: r2.u3, u4: r2.u4, rounds: { u1: 1, u2: 1, u3: 2, u4: 2, u6: 1, u7: 1 }, round1: { u3: { ...r1.u3, per: undefined }, u4: r1.u4 }, files: { 'data/run-r1.json': sha('data/run-r1.json'), 'data/run-r2.json': sha('data/run-r2.json') }, seconds: r1.seconds + r2.seconds, at: r2.at };
writeFileSync('data/run.json', JSON.stringify(run));
console.log('data/run.json: round 1 for U1 U2 U6 U7, round 2 for U3 U4');
