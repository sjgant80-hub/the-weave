// gpu.js — the TTT layer on WebGPU. A chunk of tokens is three dispatches:
//   prep  one thread per token: embed it and the S tokens before it, mix them into k, v, q (k and q to unit length) and
//         the three gates. None of this depends on the fast weights, so every token of the chunk runs at once.
//   scan  one workgroup, token after token: the inner loop. The fast weights M1, M2 live in workgroup memory for the whole
//         chunk; for each token: the forward of M on k, the loss ‖M(k)−v‖², its gradient, the momentum step S ← βS − η∇,
//         the forgetting M ← (1−α)M + S, then the read M(q). Only this part is sequential.
//   head  one thread per token: z = M(q) + the embedding, the logits, the loss on the next token, the answer.
// It is the arithmetic of src/fused.mjs (the gated kernel) in WGSL. On start the page holds it to that kernel token by
// token, and runs the gated kernel instead if they disagree.
const NONE = 0xffffffff;
function tttWGSL(cfg, shared) {
  const { d: D, h: H, S, V } = cfg, DH = D * H, ST = 3 * D + 3, PFX = S - 1, WG = Math.max(64, Math.ceil(Math.max(D, H) / 32) * 32);
  const m1 = (i) => (shared ? `M1w[${i}]` : `St[${i}]`), m2 = (i) => (shared ? `M2w[${i}]` : `St[${DH}u + ${i}]`);
  const common = `
struct Dims { n: u32, ttt: u32, p0: u32, p1: u32, etaMax: f32, alphaMax: f32, f0: f32, f1: f32 };
@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<storage, read> O: array<u32>;
@group(0) @binding(2) var<storage, read_write> St: array<f32>;
@group(0) @binding(3) var<storage, read> Tok: array<u32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
@group(0) @binding(5) var<uniform> Dm: Dims;
@group(0) @binding(6) var<storage, read_write> Pre: array<f32>;
@group(0) @binding(7) var<storage, read_write> Z: array<f32>;
fn th(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
fn sg(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
const D: u32 = ${D}u; const H: u32 = ${H}u; const S: u32 = ${S}u; const V: u32 = ${V}u; const ST: u32 = ${ST}u; const PFX: u32 = ${PFX}u; const WG: u32 = ${WG}u;`;
  const prep = `${common}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= Dm.n) { return; }
  var x: array<array<f32, ${D}>, ${S}>; var fl: u32 = 0u;
  for (var s: u32 = 0u; s < S; s = s + 1u) { let tok = Tok[i + PFX - s]; if (tok == ${NONE}u) { break; } for (var j: u32 = 0u; j < D; j = j + 1u) { x[s][j] = P[O[0] + tok * D + j]; } fl = s + 1u; }
  var k: array<f32, ${D}>; var v: array<f32, ${D}>; var q: array<f32, ${D}>;
  for (var j: u32 = 0u; j < D; j = j + 1u) {
    var a = 0.0; var b = 0.0; var c = 0.0;
    for (var s: u32 = 0u; s < fl; s = s + 1u) { let ko = O[1u + s]; let vo = O[1u + S + s]; let qo = O[1u + 2u * S + s]; for (var r: u32 = 0u; r < D; r = r + 1u) { let xv = x[s][r]; a = a + xv * P[ko + r * D + j]; b = b + xv * P[vo + r * D + j]; c = c + xv * P[qo + r * D + j]; } }
    k[j] = a; v[j] = b; q[j] = c;
  }
  var nk = 1e-6; var nq = 1e-6; for (var j: u32 = 0u; j < D; j = j + 1u) { nk = nk + k[j] * k[j]; nq = nq + q[j] * q[j]; }
  nk = sqrt(nk); nq = sqrt(nq);
  let o = i * ST;
  for (var j: u32 = 0u; j < D; j = j + 1u) { Pre[o + j] = k[j] / nk; Pre[o + D + j] = v[j]; Pre[o + 2u * D + j] = q[j] / nq; }
  for (var g: u32 = 0u; g < 3u; g = g + 1u) {
    var a = P[O[1u + 6u * S + g]];
    for (var s: u32 = 0u; s < fl; s = s + 1u) { let go = O[1u + 3u * S + g * S + s]; for (var r: u32 = 0u; r < D; r = r + 1u) { a = a + x[s][r] * P[go + r]; } }
    Pre[o + 3u * D + g] = sg(a);
  }
}`;
  const scan = `${common}
${shared ? `var<workgroup> M1w: array<f32, ${DH}>; var<workgroup> M2w: array<f32, ${DH}>;` : ''}
var<workgroup> kk: array<f32, ${D}>; var<workgroup> vv: array<f32, ${D}>; var<workgroup> qq: array<f32, ${D}>; var<workgroup> gg: array<f32, 3>;
var<workgroup> act: array<f32, ${H}>; var<workgroup> dp: array<f32, ${D}>; var<workgroup> e2: array<f32, ${D}>; var<workgroup> dh: array<f32, ${H}>;
@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x; let s1 = 2u * ${DH}u; let s2 = 3u * ${DH}u;
  ${shared ? `for (var x: u32 = t; x < ${DH}u; x = x + WG) { M1w[x] = St[x]; M2w[x] = St[${DH}u + x]; }` : ''}
  workgroupBarrier();
  for (var n: u32 = 0u; n < Dm.n; n = n + 1u) {
    let o = n * ST;
    if (t < D) { kk[t] = Pre[o + t]; vv[t] = Pre[o + D + t]; qq[t] = Pre[o + 2u * D + t]; }
    if (t < 3u) { gg[t] = Pre[o + 3u * D + t]; }
    workgroupBarrier();
    if (Dm.ttt == 1u) {
      let eta = Dm.etaMax * gg[0]; let keep = 1.0 - Dm.alphaMax * gg[1]; let beta = gg[2];
      if (t < H) { var a = 0.0; for (var i: u32 = 0u; i < D; i = i + 1u) { a = a + kk[i] * ${m1('i * H + t')}; } act[t] = th(a); }
      workgroupBarrier();
      if (t < D) { var a = 0.0; for (var i: u32 = 0u; i < H; i = i + 1u) { a = a + act[i] * ${m2('i * D + t')}; } let e = a - vv[t]; e2[t] = e * e; dp[t] = 2.0 * e; }
      workgroupBarrier();
      if (t < H) { var a = 0.0; for (var j: u32 = 0u; j < D; j = j + 1u) { a = a + ${m2('t * D + j')} * dp[j]; } dh[t] = a * (1.0 - act[t] * act[t]); }
      if (t == 0u) { var l = 0.0; for (var j: u32 = 0u; j < D; j = j + 1u) { l = l + e2[j]; } Out[6u * n + 2u] = l; Out[6u * n + 3u] = eta; Out[6u * n + 4u] = Dm.alphaMax * gg[1]; Out[6u * n + 5u] = beta; }
      workgroupBarrier();
      for (var x: u32 = t; x < ${DH}u; x = x + WG) { let i = x / D; let j = x % D; let sv = beta * St[s2 + x] - eta * act[i] * dp[j]; St[s2 + x] = sv; ${m2('x')} = keep * ${m2('x')} + sv; }
      for (var x: u32 = t; x < ${DH}u; x = x + WG) { let i = x / H; let j = x % H; let sv = beta * St[s1 + x] - eta * kk[i] * dh[j]; St[s1 + x] = sv; ${m1('x')} = keep * ${m1('x')} + sv; }
      ${shared ? 'workgroupBarrier();' : 'storageBarrier(); workgroupBarrier();'}
    } else if (t == 0u) { Out[6u * n + 2u] = 0.0; Out[6u * n + 3u] = 0.0; Out[6u * n + 4u] = 0.0; Out[6u * n + 5u] = 0.0; }
    if (t < H) { var a = 0.0; for (var i: u32 = 0u; i < D; i = i + 1u) { a = a + qq[i] * ${m1('i * H + t')}; } act[t] = th(a); }
    workgroupBarrier();
    if (t < D) { var a = 0.0; for (var i: u32 = 0u; i < H; i = i + 1u) { a = a + act[i] * ${m2('i * D + t')}; } Z[n * D + t] = a; }
  }
  workgroupBarrier();
  ${shared ? `for (var x: u32 = t; x < ${DH}u; x = x + WG) { St[x] = M1w[x]; St[${DH}u + x] = M2w[x]; }` : ''}
}`;
  const head = `${common}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x; if (n >= Dm.n) { return; }
  let tok = Tok[n + PFX]; let ho = O[1u + 6u * S + 3u]; let bo = O[1u + 6u * S + 4u];
  var z: array<f32, ${D}>; for (var i: u32 = 0u; i < D; i = i + 1u) { z[i] = Z[n * D + i] + P[O[0] + tok * D + i]; }
  let last = n + 1u == Dm.n; let nxt = Tok[Dm.n + PFX + n];
  var mx = -3.0e38; var best = 0u; var se = 0.0; var at = 0.0;
  for (var j: u32 = 0u; j < V; j = j + 1u) { var a = P[bo + j]; for (var i: u32 = 0u; i < D; i = i + 1u) { a = a + z[i] * P[ho + i * V + j]; } if (last) { Out[6u * Dm.n + j] = a; } if (a > mx) { se = se * exp(mx - a) + 1.0; mx = a; best = j; } else { se = se + exp(a - mx); } if (j == nxt) { at = a; } }
  if (nxt < V) { Out[6u * n] = log(se) + mx - at; Out[6u * n + 1u] = select(0.0, 1.0, best == nxt); } else { Out[6u * n] = -1.0; Out[6u * n + 1u] = f32(best); }
}`;
  return { prep, scan, head, WG };
}
// the parameter order the kernels read (their offsets table): E, K*, V*, Q*, G_eta*, G_alpha*, G_beta*, g_eta, g_alpha, g_beta, H, hb
function packModel(model) {
  const { cfg, P } = model, S = cfg.S, names = ['E'];
  for (const p of ['K', 'V', 'Q']) for (let s = 0; s < S; s++) names.push(p + s);
  for (const g of ['eta', 'alpha', 'beta']) for (let s = 0; s < S; s++) names.push('G_' + g + s);
  names.push('g_eta', 'g_alpha', 'g_beta', 'H', 'hb');
  const offs = [], flat = new Float32Array(names.reduce((a, n) => a + P[n].v.length, 0));
  let o = 0; for (const n of names) { offs.push(o); flat.set(P[n].v, o); o += P[n].v.length; }
  return { flat, offs: Uint32Array.from(offs) };
}
let GPU_DEVICE = null;
async function gpuDevice() {
  if (GPU_DEVICE) return GPU_DEVICE;
  const ad = await navigator.gpu.requestAdapter(); if (!ad) throw new Error('no GPU adapter');
  const lim = ad.limits.maxComputeWorkgroupStorageSize || 16384;
  GPU_DEVICE = { device: await ad.requestDevice({ requiredLimits: { maxComputeWorkgroupStorageSize: lim } }), lim };
  return GPU_DEVICE;
}
async function makeGpuTTT(model, opt = {}) {
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, why: 'this browser has no WebGPU' };
  const { cfg } = model, { d, h, S, V } = cfg, DH = d * h, ST = 3 * d + 3, PFX = S - 1;
  if (d > 256 || h > 256) return { ok: false, why: 'the model is wider than the kernel' };
  let dev;
  try { dev = await gpuDevice(); } catch { return { ok: false, why: 'no GPU device' }; }
  const device = dev.device, shared = opt.shared ?? (2 * DH + 4 * d + 2 * h + 3) * 4 <= dev.lim, W = tttWGSL(cfg, shared), U = GPUBufferUsage;
  const pipes = {};
  for (const k of ['prep', 'scan', 'head']) {
    const mod = device.createShaderModule({ code: W[k] }), info = await mod.getCompilationInfo();
    if (info.messages.some((m) => m.type === 'error')) return { ok: false, why: `the ${k} kernel did not compile` };
    pipes[k] = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
  }
  const { flat, offs } = packModel(model), maxN = opt.chunk || 2048;
  const buf = (size, usage, data) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage }); if (data) device.queue.writeBuffer(b, 0, data); return b; };
  const bP = buf(flat.byteLength, U.STORAGE | U.COPY_DST, flat), bO = buf(offs.byteLength, U.STORAGE | U.COPY_DST, offs), bS = buf(4 * DH * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
  const bD = buf(32, U.UNIFORM | U.COPY_DST), bT = buf((2 * maxN + PFX) * 4, U.STORAGE | U.COPY_DST), bPre = buf(maxN * ST * 4, U.STORAGE), bZ = buf(maxN * d * 4, U.STORAGE);
  const outBytes = (6 * maxN + V) * 4, bOut = buf(outBytes, U.STORAGE | U.COPY_SRC), bR = buf(outBytes, U.MAP_READ | U.COPY_DST), bSR = buf(4 * DH * 4, U.MAP_READ | U.COPY_DST);
  const all = [bP, bO, bS, bT, bOut, bD, bPre, bZ];
  // each pipeline binds only what its own shader reads (an 'auto' layout drops the rest)
  const binds = Object.fromEntries(Object.entries(pipes).map(([k, p]) => {
    const used = { prep: [0, 1, 3, 5, 6], scan: [2, 4, 5, 6, 7], head: [0, 1, 3, 4, 5, 7] }[k];
    return [k, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: used.map((i) => ({ binding: i, resource: { buffer: all[i] } })) })];
  }));
  let tail = new Uint32Array(S).fill(NONE), seen = 0, busy = false;   // tail: the last S tokens read, oldest first
  const reset = () => { const s = new Float32Array(4 * DH); s.set(Float32Array.from(model.P.W1.v), 0); s.set(Float32Array.from(model.P.W2.v), DH); device.queue.writeBuffer(bS, 0, s); tail.fill(NONE); seen = 0; };
  reset();
  const dims = new ArrayBuffer(32), du = new Uint32Array(dims), df = new Float32Array(dims);
  // run(tokens, nexts) → { out: per token [loss on the next token, right, inner loss, η, α, β], logits: the last token's }.
  // nexts[i] is the token after tokens[i], or −1 when it is not known yet.
  const run = async (tokens, nexts) => {
    if (busy) throw new Error('busy'); busy = true;
    try {
      const n = tokens.length, tk = new Uint32Array(PFX + 2 * n);
      if (PFX) tk.set(tail.subarray(S - PFX), 0);
      for (let i = 0; i < n; i++) { tk[PFX + i] = tokens[i]; tk[PFX + n + i] = nexts && nexts[i] >= 0 ? nexts[i] : NONE; }
      device.queue.writeBuffer(bT, 0, tk);
      du.set([n, model.kind === 'ttt' ? 1 : 0, 0, 0]); df[4] = cfg.etaMax; df[5] = cfg.alphaMax; device.queue.writeBuffer(bD, 0, dims);
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipes.prep); pass.setBindGroup(0, binds.prep); pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.setPipeline(pipes.scan); pass.setBindGroup(0, binds.scan); pass.dispatchWorkgroups(1);
      pass.setPipeline(pipes.head); pass.setBindGroup(0, binds.head); pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.end();
      const bytes = (6 * n + V) * 4; enc.copyBufferToBuffer(bOut, 0, bR, 0, bytes); device.queue.submit([enc.finish()]);
      await bR.mapAsync(GPUMapMode.READ, 0, bytes); const o = new Float32Array(bR.getMappedRange(0, bytes).slice(0)); bR.unmap();
      const joined = Uint32Array.from([...tail, ...tokens.slice(-S)]); tail = joined.slice(joined.length - S);
      seen += n;
      return { out: o.subarray(0, 6 * n), logits: o.subarray(6 * n, 6 * n + V), n };
    } finally { busy = false; }
  };
  // the fast state in the gated kernel's snapshot shape (so the export and the CPU runner read it as their own)
  const readState = async () => {
    const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(bS, 0, bSR, 0, 4 * DH * 4); device.queue.submit([enc.finish()]);
    await bSR.mapAsync(GPUMapMode.READ); const s = new Float32Array(bSR.getMappedRange().slice(0)); bSR.unmap();
    const rec = Int32Array.from({ length: S }, (_, i) => (tail[S - 1 - i] === NONE ? -1 : tail[S - 1 - i])), hist = new Float32Array(S * d), E = model.P.E.v;
    for (let i = 0; i < S; i++) if (rec[i] >= 0) for (let j = 0; j < d; j++) hist[i * d + j] = E[rec[i] * d + j];
    return { M1: s.subarray(0, DH), M2: s.subarray(DH, 2 * DH), S1: s.subarray(2 * DH, 3 * DH), S2: s.subarray(3 * DH, 4 * DH), hist, filled: Math.min(S, seen), recent: rec };
  };
  const writeState = (st) => {
    const s = new Float32Array(4 * DH); s.set(st.M1, 0); s.set(st.M2, DH); s.set(st.S1, 2 * DH); s.set(st.S2, 3 * DH); device.queue.writeBuffer(bS, 0, s);
    const rec = st.recent || new Int32Array(S).fill(-1); seen = st.filled || 0;
    tail = Uint32Array.from({ length: S }, (_, i) => (rec[S - 1 - i] >= 0 ? rec[S - 1 - i] : NONE));
  };
  return { ok: true, run, reset, readState, writeState, maxN, device, shared, bytes: (4 * DH + S * d) * 4 };
}
