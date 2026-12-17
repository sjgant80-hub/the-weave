// plan.mjs — the planner: world-engine's latent model-predictive control (planner.cem: sample whole action sequences, roll each forward
// inside a learned world model, score where it ends against the goal, refit on the best) over a world that is the mind itself.
//   the state z (2G+2 numbers, each in [-1, 1]):  z[0..G-1] how READY the mind is for each group of the user's topics (the tiny node's
//                                                 probability of the right topic on that group's probe notes, above chance, 0 to 1),
//                                                 z[G..2G-1] how FAMILIAR the memory is with the group (memory.familiarity, scaled),
//                                                 z[2G] the reading spent, z[2G+1] 1 once the answer is given
//   the actions (world-engine has six):  0..G-1 READ the next unread notes of group g into the memory · 5 ANSWER
// The world model is world-engine's residual MLP (z' = z + f(z, a)), trained on what really happened when the mind practised on its own
// notes. The goal is "familiar with what this question is about, little reading spent, answered". Pure arithmetic over given
// arrays; the memory and the notes are the caller's.
import { makeMLP, mlpForward, mlpBackward, adamStep, lrAt, zeroGrads } from '../vendor/organs/world-engine/nn.mjs';
import { cpuBackend } from '../vendor/organs/world-engine/nn.mjs';
import { plan, PLAN } from '../vendor/organs/world-engine/planner.mjs';
import { mulberry32 } from '../vendor/organs/world-engine/kernel.mjs';
import { enc, dec } from './codec.mjs';

export const G = 5;
export const ANSWER = 5;
export const K = 2 * G + 2;
export const FAM_SCALE = 8;
export const TARGET = 0.8;
export const SPENT = 2 * G;
export const DONE = 2 * G + 1;

/** scaleFam(f) → a familiarity as a state number: f × FAM_SCALE clipped to [-1, 1] */
export const scaleFam = (f) => Math.max(-1, Math.min(1, f * FAM_SCALE));

/** startState(ready, fams) → z for G readinesses and G familiarities (scaled), nothing spent, not answered */
export function startState(ready, fams) {
  const z = new Float32Array(K);
  for (let g = 0; g < G; g++) { z[g] = Math.max(0, Math.min(1, ready[g] || 0)); z[G + g] = scaleFam(fams[g] || 0); }
  return z;
}

/** goalFor(z0, rel, nGroups) → the goal state for a question whose relevance to each group is rel: ready for the groups it is about
 *  (TARGET for the most relevant group, in proportion for the others), every other state number where it is now, nothing spent, answered */
export function goalFor(z0, rel, nGroups) {
  const g = Float32Array.from(z0);
  const top = Math.max(1e-9, ...Array.from(rel).slice(0, nGroups));
  for (let i = 0; i < nGroups; i++) g[i] = Math.max(z0[i], TARGET * Math.min(1, rel[i] / top));
  g[SPENT] = 0; g[DONE] = 1;
  return g;
}

/** newWorld(seed) → an untrained world model: an MLP (K + 6 → 64 → 64 → K) */
export const newWorld = (seed) => ({ pred: makeMLP(mulberry32(seed), [K + 6, 64, 64, K], false), steps: 0 });

/** trainWorld(world, logs, steps, seed) → world after `steps` AdamW steps on logs [{ z, a, z1 }] (z1 the state after action a) */
export async function trainWorld(world, logs, steps, seed) {
  if (!world || !Array.isArray(logs) || !logs.length) return null;
  const be = cpuBackend, rng = mulberry32(seed), params = [];
  for (const L of world.pred.layers) { params.push({ w: L.W, g: L.gW, decay: true }, { w: L.b, g: L.gb, decay: false }); }
  let loss = 0;
  for (let s = 0; s < steps; s++) {
    const B = Math.min(64, logs.length), X = new Float32Array(B * (K + 6)), Y = new Float32Array(B * K);
    for (let b = 0; b < B; b++) {
      const e = logs[Math.floor(rng() * logs.length)];
      X.set(e.z, b * (K + 6)); X[b * (K + 6) + K + e.a] = 1;
      for (let j = 0; j < K; j++) Y[b * K + j] = e.z1[j] - e.z[j];
    }
    zeroGrads(params);
    const f = await mlpForward(be, world.pred, X, B), d = new Float32Array(B * K);
    loss = 0;
    for (let i = 0; i < B * K; i++) { const e = f.out[i] - Y[i]; loss += e * e; d[i] = (2 * e) / (B * K); }
    await mlpBackward(be, world.pred, f, d, B, false);
    adamStep(params, world.steps + s + 1, { lr: lrAt(s, steps, 2e-3, 20), clip: 1, wd: 1e-4 });
  }
  world.steps += steps;
  return { world, loss: loss / (64 * K) };
}

/** imagine(world, z, a) → z after action a, as the model expects it */
export async function imagine(world, z, a) {
  const X = new Float32Array(K + 6); X.set(z); X[K + a] = 1;
  const f = await mlpForward(cpuBackend, world.pred, X, 1);
  return Float32Array.from(z, (v, j) => v + f.out[j]);
}

/** choose(world, z0, goal, key) → { seq, cost }: world-engine's cross-entropy planner over this world; seq is H actions, the first is the move */
export async function choose(world, z0, goal, key) {
  const r = await plan(cpuBackend, { pred: world.pred }, z0, goal, { key, ...PLAN, N: 128, H: 5, iters: 3, elites: 16, early: 0.004 });
  return r && { seq: Array.from(r.seq), cost: r.cost };
}

/** toJSON / fromJSON — the world model's weights, exact */
export function toJSON(world) {
  return world && { steps: world.steps, layers: world.pred.layers.map((L) => ({ nIn: L.nIn, nOut: L.nOut, W: enc(L.W), b: enc(L.b) })) };
}
export function fromJSON(j) {
  if (!j || !Array.isArray(j.layers)) return null;
  const world = newWorld(1);
  world.steps = j.steps | 0;
  if (j.layers.length !== world.pred.layers.length) return null;
  for (let i = 0; i < j.layers.length; i++) {
    const L = world.pred.layers[i], W = dec(j.layers[i].W, Float32Array), b = dec(j.layers[i].b, Float32Array);
    if (!W || !b || W.length !== L.W.length || b.length !== L.b.length) return null;
    L.W.set(W); L.b.set(b);
  }
  return world;
}
