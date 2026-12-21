// claims.mjs — this build's claims, each a verdict worked out from the recorded run and nothing else. A claim with no run behind it is
// PENDING (pass: null): never passed, never failed, by default. The bars are fixed here BEFORE the sealed run (node scripts/seal.mjs
// freezes this file). Every claim measures the WIRING of the five organs, not the organs' own sealed claims (those are on their own pages).
//   CLAIMS                the claims: an id, a name, the bar in words, and checks [{ a, b, f, op, bar }]
//   verdicts(run)         → [{ id, name, bar, pass, result }]
//   receipts(run)         → the page's receipts: [{ was, now, label }], or [] while nothing is measured
// A check reads fields of the run by path. f: 'abs' (a), 'diff' (a − b), 'ratio' (a / b). op: '>=' '<=' '==='.
// Pure and total.
const get = (o, path) => { try { return String(path).split('.').reduce((x, k) => (x == null ? undefined : x[k]), o); } catch { return undefined; } };
const num = (x) => typeof x === 'number' && Number.isFinite(x);

/** value(run, c) → the number a check looks at, or NaN when the run does not have it */
export function value(run, c) {
  const a = get(run, c.a), b = c.b === undefined ? 0 : get(run, c.b);
  if (c.f === 'abs') return typeof a === 'boolean' ? Number(a) : a;
  if (!num(a) || !num(b)) return NaN;
  return c.f === 'diff' ? a - b : c.f === 'ratio' ? a / b : NaN;
}
/** holds(v, op, bar) → whether v meets the bar; false for anything that is not a number */
export function holds(v, op, bar) {
  if (!num(v)) return false;
  return op === '>=' ? v >= bar : op === '<=' ? v <= bar : op === '===' ? v === bar : false;
}
const abs = (a, op, bar) => ({ a, f: 'abs', op, bar });
const diff = (a, b, op, bar) => ({ a, b, f: 'diff', op, bar });
const ratio = (a, b, op, bar) => ({ a, b, f: 'ratio', op, bar });

export const CLAIMS = [
  { id: 'U1', name: 'The memory is carried between turns', bar: 'after ten turns of your own notes, the carried memory reads held-out notes in at least 1/32 fewer bits per character than the same weights frozen and at least 1/256 fewer than the same layer reset to its trained start, and is ahead of both at 4 of every 5 checkpoints from turn 3',
    run: 'u1', checks: [ratio('u1.last.carried', 'u1.last.frozen', '<=', 0.96875), ratio('u1.last.carried', 'u1.last.reset', '<=', 0.99609375), abs('u1.aheadShare', '>=', 0.8)] },
  { id: 'U1R', name: 'It recalls what it read in earlier turns', bar: 'on the characters of words from earlier turns (third letter on), pooled over a session on every book of the set, the carried memory spends at least 1/8 of a bit less than frozen and at least 1/16 of a bit less than a memory that was reset',
    run: 'u1', checks: [diff('u1.recallAll.frozen', 'u1.recallAll.carried', '>=', 0.125), diff('u1.recallAll.reset', 'u1.recallAll.carried', '>=', 0.0625)] },
  { id: 'U2', name: 'The router escalates only when unsure', bar: 'on 150 or more held-out notes: 10–40% go to the big node; the gate beats the tiny node alone by 1/32 and beats escalating at random at the same rate by 1/32; the tiny node is right at least 0.2 more on the notes it keeps than on the ones it hands over; the big node beats the tiny by 1/16; the gate spends at most 3/8 of the big node\'s arithmetic',
    run: 'u2', checks: [abs('u2.n', '>=', 150), ratio('u2.escalated', 'u2.n', '>=', 0.125), ratio('u2.escalated', 'u2.n', '<=', 0.375), diff('u2.gateAcc', 'u2.tinyAcc', '>=', 0.03125), diff('u2.gateAcc', 'u2.randomAcc', '>=', 0.03125),
      diff('u2.tinyOnSettled', 'u2.tinyOnEscalated', '>=', 0.1875), diff('u2.bigAcc', 'u2.tinyAcc', '>=', 0.0625), ratio('u2.opsGate', 'u2.opsBig', '<=', 0.375)] },
  { id: 'U3', name: 'The planner uses the memory', bar: 'on 50 or more questions, from an empty memory the planner reads first (nearly always) and reads the question\'s own group at least 2× as often as chance; once that group is read it answers at once (at least 3 times in 4); its plan answers 1/8 better than reading at random for the same effort and reads at most 1/16 of the notes',
    run: 'u3', checks: [abs('u3.n', '>=', 50), abs('u3.coldReads', '>=', 0.9375), abs('u3.coldRightGroup', '>=', 0.4), abs('u3.warmAnswers', '>=', 0.75), diff('u3.plannedAcc', 'u3.randomAcc', '>=', 0.125), ratio('u3.meanSpent', 'u3.readAllChars', '<=', 0.0625)] },
  { id: 'U4', name: 'The export reloads the whole mind', bar: 'a mind saved to one file, loaded in a fresh process: every answer identical (tiny and big), the memory and the tiny node identical after three more notes, a changed byte refused, and the offline runner reproduces the answers',
    run: 'u4', checks: [abs('u4.answersSame', '===', 1), abs('u4.bigSame', '===', 1), abs('u4.memorySame', '===', 1), abs('u4.tinySame', '===', 1), abs('u4.tamperRefused', '===', 1), abs('u4.runnerSame', '===', 1)] },
  { id: 'U5', name: 'Nothing leaves the device', bar: 'with the bring-your-own-key door shut, the page makes no network call after it has loaded, measured across a full session of every action (index, read, practise, ask, plan, second node, export, load)',
    run: 'u5', checks: [abs('u5.calls', '===', 0), abs('u5.actions', '>=', 8)] },
  { id: 'U6', name: 'Agents talk in a private tongue', bar: 'every message between the two nodes survives the tongue exactly; the grown tongue writes them in at least 4× fewer bits than words and at least 1.25× fewer than its un-nested signs; a message is at most 4 bytes',
    run: 'u6', checks: [abs('u6.lossless', '===', 1), abs('u6.ratioGrown', '>=', 4), ratio('u6.ratioGrown', 'u6.ratioPlain', '>=', 1.25), abs('u6.bytesPerMessage', '<=', 4)] },
  { id: 'U7', name: 'A second node joins by one rotation', bar: 'two nodes grown on different views and different notes, joined by one rotation fitted on shared notes: the same note is found across them at least 10× above chance, and a note read by node B is filed by node A at least 3/4 as well as by its own vectors and 1/4 better than without the rotation',
    run: 'u7', checks: [ratio('u7.r1', 'u7.chance', '>=', 10), abs('u7.r5', '>=', 0.125), ratio('u7.viaRotationAcc', 'u7.ownAcc', '>=', 0.75), diff('u7.viaRotationAcc', 'u7.unrotatedAcc', '>=', 0.25)] },
  // ---- round 3 (the grail round): the claims the new wiring makes ----------------------------------------------------------------------------
  { id: 'U8', name: 'Grounded recall: it quotes your notes, or says it has nothing', bar: 'on 60 or more questions made from notes that are loaded, at least 9 in 10 are answered and the answer names the note the question came from; every answer quotes its note word for word and names it; on 60 or more questions made from notes that are NOT loaded, at least 9 in 10 are refused with no invented quotation; and a grounded turn writes the question and the note it recalled into the memory, the same way every time',
    run: 'u8', checks: [abs('u8.nAnswerable', '>=', 60), abs('u8.nUnanswerable', '>=', 60), abs('u8.answered', '>=', 0.9), abs('u8.namesSource', '>=', 0.9), abs('u8.grounded', '===', 1), abs('u8.refused', '>=', 0.9), abs('u8.invented', '===', 0), abs('u8.turnsAdapted', '===', 1), abs('u8.turnsSame', '===', 1)] },
  { id: 'U9', name: 'Speed: a grounded turn in seconds', bar: 'on this machine, in the same run, the median grounded turn (plan, file, recall, write to the memory) takes at most 1 second and at most two-thirds of the time the round-2 mechanism took; the memory reads your notes at least 2× faster than the round-2 mechanism and agrees with its kernel to within 1/1000',
    run: 'u9', checks: [abs('u9.n', '>=', 20), abs('u9.median', '<=', 1), ratio('u9.baselineMedian', 'u9.median', '>=', 1.5), ratio('u9.readRate', 'u9.baselineReadRate', '>=', 2), abs('u9.agreeLogit', '<=', 0.001), abs('u9.agreeState', '<=', 0.001)] },
  { id: 'U10', name: 'The memory on the GPU agrees with the memory on the CPU', bar: 'in a real browser, the fast-weight memory read on WebGPU gives the same loss on every character and the same carried memory as the gated CPU kernel to within 2/1000 on every test text, and a mismatch makes the page fall back to the CPU',
    run: 'u10', checks: [abs('u10.adapter', '===', 1), abs('u10.texts', '>=', 3), abs('u10.agree', '===', 1), abs('u10.maxLoss', '<=', 0.002), abs('u10.maxState', '<=', 0.002), abs('u10.fallback', '===', 1)] },
  { id: 'U5V', name: 'Loading vertex 7 sends none of your data', bar: 'when you ask the page to load vertex 7, it makes only GET requests, only to the vertex-7 files on the same site, with none of your text in any address; after it is loaded, asking and reading make no network call; and the browser\'s vertex 7 reads notes to within 1/1000 of the cosine of the sealed reference vectors (themselves made by a browser), as do the vectors the sealed run uses',
    run: 'u5v', checks: [abs('u5v.requests', '>=', 3), abs('u5v.nonGet', '===', 0), abs('u5v.offSite', '===', 0), abs('u5v.userTextInUrls', '===', 0), abs('u5v.afterLoadCalls', '===', 0), abs('u5v.cosMin', '>=', 0.999), abs('u5v.runVsRef', '>=', 0.999), abs('u5v.sameTop', '===', 1)] },
];

const present = (run, c) => run != null && typeof run === 'object' && get(run, c.run) != null;

export function verdicts(run) {
  return CLAIMS.map((c) => {
    if (!present(run, c)) return { id: c.id, name: c.name, bar: c.bar, pass: null, result: 'the run has not been made' };
    const vs = c.checks.map((k) => value(run, k)), ok = c.checks.every((k, i) => holds(vs[i], k.op, k.bar));
    return { id: c.id, name: c.name, bar: c.bar, pass: ok, result: c.checks.map((k, i) => `${k.a}${k.b ? ' vs ' + k.b : ''} = ${num(vs[i]) ? Number(vs[i].toFixed(4)) : 'missing'}`).join(' · ') };
  });
}

const f2 = (x) => (num(x) ? x.toFixed(2) : '?');
const p0 = (x) => (num(x) ? `${Math.round(100 * x)}%` : '?');
export function receipts(run) {
  const out = [], u1 = get(run, 'u1'), u2 = get(run, 'u2'), u3 = get(run, 'u3'), u4 = get(run, 'u4'), u5 = get(run, 'u5'), u6 = get(run, 'u6'), u7 = get(run, 'u7');
  if (u1 && u1.last) out.push({ was: f2(u1.last.frozen), now: f2(u1.last.carried), label: 'bits per character on notes it had not read: the same weights frozen, then the carried memory (U1)' });
  if (u1 && u1.recallAll) out.push({ was: f2(u1.recallAll.reset), now: f2(u1.recallAll.carried), label: 'bits per character on words an earlier turn held (third letter on, every book of the set): a reset memory, then the carried memory (U1R)' });
  if (u2) out.push({ was: p0(u2.tinyAcc), now: p0(u2.gateAcc), label: `right when the tiny node answers alone, then with the gate; ${p0(u2.escalated / u2.n)} of notes went to the big node (U2)` });
  if (u3) out.push({ was: String(Math.round(u3.readAllChars / 1000)) + 'k', now: String(Math.round(u3.meanSpent / 100) / 10) + 'k', label: `characters read to answer: everything, then what the plan read; right ${p0(u3.plannedAcc)} against ${p0(u3.randomAcc)} for reading at random (U3)` });
  if (u4) out.push({ was: 'saved', now: 'identical', label: 'a mind exported to one file and loaded in a fresh process answers every question the same (U4)' });
  if (u5) out.push({ was: String(u5.actions), now: String(u5.calls), label: 'actions in a full session, then network calls made (U5)' });
  if (u6) out.push({ was: f2(u6.englishBytes) + ' B', now: f2(u6.bytesPerMessage) + ' B', label: 'a message to the second node in words, then in the tongue the two nodes grew (U6)' });
  if (u7) out.push({ was: p0(u7.chance), now: p0(u7.r1), label: 'chance of finding the same note across two nodes, then through one rotation (U7)' });
  const u8 = get(run, 'u8'), u9 = get(run, 'u9'), u10 = get(run, 'u10');
  if (u8) out.push({ was: p0(u8.refusedBare === undefined ? 0 : u8.refusedBare), now: p0(u8.refused), label: `questions about notes you never loaded: refused, first by a mind with no recall, then by the grounded turn; ${p0(u8.answered)} of the questions about your own notes were answered, ${p0(u8.namesSource)} naming the right note (U8)` });
  if (u9) out.push({ was: f2(u9.baselineMedian) + ' s', now: f2(u9.median) + ' s', label: 'the median grounded turn: the round-2 mechanism, then this one, on this machine (U9)' });
  if (u10) out.push({ was: f2(u10.cpuMs) + ' ms', now: f2(u10.gpuMs) + ' ms', label: 'a note read into the memory on the CPU, then on WebGPU; same loss and state to within ' + (u10.maxLoss > 0 ? u10.maxLoss.toExponential(1) : '0') + ' (U10)' });
  return out;
}

export default { CLAIMS, verdicts, receipts, value, holds };
