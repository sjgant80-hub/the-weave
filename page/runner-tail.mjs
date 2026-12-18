// the command line of the offline runner (everything above it is the kernels, inlined)
import { readFileSync, writeFileSync } from 'node:fs';
const args = process.argv.slice(2), flag = (k) => args.includes(k), val = (k) => { const i = args.indexOf(k); return i < 0 ? null : args[i + 1]; };
const file = args.find((x) => !x.startsWith('--') && x !== val('--ask') && x !== val('--read') && x !== val('--export') && x !== val('--force') && x !== val('--respond') && x !== val('--recall'));
if (!file) { console.error('usage: node weave-runner.mjs mind.json [--ask "text" [--force tiny|big]] [--respond "text"] [--recall "question"] [--read notes.txt] [--export out.json] [--json]'); process.exit(2); }
const loaded = BUNDLE.fromBundle(JSON.parse(readFileSync(file, 'utf8')));
if (!loaded) { console.error('that file is not a whole weave mind (wrong format, or a byte changed)'); process.exit(1); }
const mind = loaded.mind, J = flag('--json'), say = (o, human) => console.log(J ? JSON.stringify(o) : human);
if (val('--read')) {
  const fresh = TEXT.parseCorpus(readFileSync(val('--read'), 'utf8')), top = new Map(mind.topics.map((t, i) => [t, i])), add = [];
  for (const it of fresh.items) { const t = top.get(fresh.topics[it.topic]); if (t !== undefined) add.push({ id: mind.items.length + add.length, topic: t, text: it.text }); }
  for (const it of add) { it.idx = TINY.feats(it.text); }
  mind.items.push(...add);
  const r = MIND.readItems(mind, add, true);
  say({ read: add.length, bits: r.bits }, `read ${add.length} notes into the mind (${r.bits.toFixed(3)} bits per character)`);
}
if (val('--ask')) {
  const o = MIND.ask(mind, val('--ask'), val('--force') ? { force: val('--force') } : {});
  if (!o) say(null, 'the mind has read nothing yet'); else say({ topic: o.topic, p: o.p, h: o.h, escalated: o.escalated }, `${mind.topics[o.topic]} · ${(100 * o.p).toFixed(0)}% sure · ${o.escalated ? 'the big node answered' : 'the tiny node answered'}`);
}
if (val('--recall')) {
  const g = RECALL.recall(MIND.recallIndex(mind), mind.items, mind.topics, val('--recall'));
  say({ refused: g.refused, answer: g.answer, source: g.source }, g.answer);
}
if (val('--respond')) {
  const r = await MIND.respond(mind, val('--respond'), {});
  say(r, `${r.trace.map((t) => t.action).join(' → ')} → ${r.answer ? mind.topics[r.answer.topic] : 'no answer'}`);
}
if (val('--export')) writeFileSync(val('--export'), JSON.stringify(BUNDLE.toBundle(mind, { tongue: loaded.tongue, peer: loaded.peer })));
