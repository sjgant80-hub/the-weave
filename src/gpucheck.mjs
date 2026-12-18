// gpucheck.mjs — the memory on the GPU, held to the memory on the CPU. The page runs the fast-weight layer's reading on WebGPU (live-weights' kernel,
// vendored, with its fast weights in storage buffers, not workgroup memory: the weave's layer is 4 × 64 × 128 numbers, 128 KB) and, on every load,
// reads the same characters on the CPU and compares them. This file is the comparison and the choice, pure arithmetic over what the two paths gave:
//   tokens(text)             the characters of a text as the memory reads them (the same ids memory.mjs reads)
//   compare(cpu, gpu, tol)   { ok, loss, state }: the largest difference of any character's loss and of any number of the carried state
//   choose(check, ms)        which engine the memory reads with: the GPU only if it agrees AND is faster
// Pure and total: a bad input is "not ok", never an exception.
import { encode } from '../vendor/organs/live-weights/tasks.mjs';
import { reading } from './text.mjs';

export const TOL = 2e-3;   // the largest difference the page accepts between the GPU's numbers and the CPU's (both are 32-bit float; they sum in a different order)

/** tokens(text) → the ids the memory reads for a note: its reading form and a newline */
export const tokens = (text) => encode(reading(text) + '\n');

const num = (x) => typeof x === 'number' && Number.isFinite(x);
/** compare(cpu, gpu, tol) → { ok, loss, state }. cpu and gpu: { loss: per-character losses (nats), state: { M1, M2, S1, S2 } }. */
export function compare(cpu, gpu, tol = TOL) {
  const bad = { ok: false, loss: Infinity, state: Infinity };
  if (!cpu || !gpu || !cpu.loss || !gpu.loss || cpu.loss.length !== gpu.loss.length || !cpu.loss.length || !cpu.state || !gpu.state) return bad;
  let loss = 0, state = 0;
  for (let i = 0; i < cpu.loss.length; i++) { const d = Math.abs(cpu.loss[i] - gpu.loss[i]); if (!num(d)) return bad; if (d > loss) loss = d; }
  for (const f of ['M1', 'M2', 'S1', 'S2']) {
    const a = cpu.state[f], b = gpu.state[f];
    if (!a || !b || a.length !== b.length) return bad;
    for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (!num(d)) return bad; if (d > state) state = d; }
  }
  return { ok: loss <= tol && state <= tol, loss, state };
}

/** choose(check, ms) → 'gpu' or 'cpu': the GPU when the comparison passed and the GPU read the test text in less time than the CPU did; ms: { cpu, gpu } */
export function choose(check, ms) {
  return check && check.ok && ms && num(ms.cpu) && num(ms.gpu) && ms.gpu < ms.cpu ? 'gpu' : 'cpu';
}
