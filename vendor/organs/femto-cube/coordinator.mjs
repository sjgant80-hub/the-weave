// coordinator.mjs — ROUND 9. The CENTRAL COORDINATOR of the open cube: it decides, decision by decision, whether the femtos settle it or whether it is handed across the
// face to VERTEX 7 (a bigger sovereign model on the user's own machine). Thomas Frumkin's Konomi design: eight vertices and one central coordinator; cubes interlock across a FACE.
// The rule is the estate's reading of Gary W. Floyd's Guided Entropy Principle (entropy is the measurement AND the control signal; regulate, do not hardcode) and of his BES layer
// (an online rolling-entropy baseline, no training) — Lumiea Systems Research Division, ThunderStruck Service LLC. Not an implementation of his work.
//   the measurement   the normalised entropy of the femto's answer (0 = certain, 1 = no idea);
//   the baseline      per incoming stream (one repository's records, in time order; one user's own records) a running mean and spread of that entropy over the stream's own
//                     UNLABELED records — the last W of them, forgetting older ones — started from a prior that is only a starting point;
//   the hand-off      a record goes across the face when its entropy sits above its own stream's baseline + k * spread, read BEFORE the record is folded in.
// No label is ever read here. k, W and the prior are data (out/coordinator.json), fixed before the seal. Pure and total: never throws.
import { predict } from './femto.mjs';
import { textFeatures } from './featurize.mjs';

/** entropy(p) → the normalised Shannon entropy of a distribution in [0, 1]; NaN when p is not a distribution over at least two labels */
export function entropy(p) {
  if (!Array.isArray(p) || p.length < 2 || !p.every((x) => typeof x === 'number' && x >= 0 && x <= 1)) return NaN;
  return -p.reduce((a, x) => a + (x > 0 ? x * Math.log(x) : 0), 0) / Math.log(p.length);
}

/** surprise(model, text) → the normalised entropy of a femto's answer to text; NaN when it cannot answer */
export function surprise(model, text) {
  const r = predict(model, textFeatures(String(text), model && model.D), String(text));
  return r ? entropy(r.probs) : NaN;
}

/** baseline(prior) → the starting state { n, mean, v } from a prior { mean, sd, n } (n = how many observations the prior counts as); a bad prior starts empty */
export function baseline(prior) {
  const p = prior && typeof prior === 'object' ? prior : {};
  const ok = [p.mean, p.sd, p.n].every((x) => typeof x === 'number' && Number.isFinite(x) && x >= 0);
  return ok ? { n: p.n, mean: p.mean, v: p.sd * p.sd } : { n: 0, mean: 0, v: 0 };
}

/** observe(state, h, W) → the state after one more entropy h: running mean and variance over about the last W observations (exponential forgetting once n reaches W); a NaN h is ignored */
export function observe(s, h, W) {
  if (!Number.isFinite(h)) return s;
  const n = Math.min(s.n + 1, W), d = h - s.mean, mean = s.mean + d / n;
  return { n, mean, v: s.v + (d * (h - mean) - s.v) / n };
}

/** threshold(state, k) → baseline + k * spread */
export const threshold = (s, k) => s.mean + k * Math.sqrt(Math.max(s.v, 0));

/** stream(hs, cfg) → one entry per entropy of a stream in time order: { h, thr, route }. cfg = { prior, k, W }. route: h is above the threshold of the baseline of the records
 *  BEFORE it (a NaN h — a femto that could not answer — always routes). The baseline then folds h in. Labeled or not, every record of the stream feeds the baseline; no label is read. */
export function stream(hs, cfg) {
  const c = cfg && typeof cfg === 'object' ? cfg : {};
  let s = baseline(c.prior);
  const out = [];
  for (const h of Array.isArray(hs) ? hs : []) {
    const thr = threshold(s, c.k);
    out.push({ h, thr, route: !(h <= thr) });
    s = observe(s, h, c.W);
  }
  return out;
}

/** fixed(hs, tau) → the same shape as stream, with one constant threshold (the hardcoded rule the regulated one is measured against) */
export const fixed = (hs, tau) => (Array.isArray(hs) ? hs : []).map((h) => ({ h, thr: tau, route: !(h <= tau) }));

/** settle(accepted, route) → who settles a decision: the femtos only when the centre gate accepted their answer AND the coordinator did not hand it across; otherwise vertex 7 */
export const settle = (accepted, route) => (accepted === true && route === false ? 'femto' : 'vertex7');
