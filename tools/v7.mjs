// tools/v7.mjs — vertex 7 as the sealed run runs it: the vertex-7 repo's own int8 model, the model's bytes with the layer's output exposed
// (src/v7.mjs), run one text at a time (int8 dynamic quantisation scales each run's activations, so a batch would shift the answers).
//   runtime 'wasm'   onnxruntime-web's wasm build with ONE thread: what the page runs (GitHub Pages sends no cross-origin isolation headers)
//   runtime 'native' onnxruntime-node on this machine's cores: the same model and the same arithmetic, many times faster; the sealed run uses it, and the
//                    browser session (claim U5V) holds the page's wasm vectors to these (cosine)
// Used by scripts/v7-embed.mjs. Not a kernel: it reads files and runs a model.
import { readFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import { OUT, DIM, MAXLEN, withOutput, pool, quant } from '../src/v7.mjs';
import { makeTokenizer } from '../vendor/organs/femto-cube/bpe.mjs';

export const V7 = process.env.WEAVE_V7 || 'C:/Users/sjgan/femto-cube-vertex7';
export async function loadV7(runtime = 'native') {
  const man = JSON.parse(readFileSync(`${V7}/manifest.json`, 'utf8'));
  const parts = man.parts.map((p) => readFileSync(`${V7}/${p}`)), model = new Uint8Array(Buffer.concat(parts));
  const sha = createHash('sha256').update(model).digest('hex');
  if (model.length !== man.bytes || sha !== man.sha256) throw new Error('vertex 7 did not arrive whole');
  let ort, session;
  if (runtime === 'wasm') {
    ort = await import(pathToFileURL(`${V7}/ort/ort.wasm.min.mjs`).href);
    ort.env.wasm.wasmPaths = pathToFileURL(`${V7}/ort/`).href; ort.env.wasm.numThreads = 1;
    session = await ort.InferenceSession.create(withOutput(model, OUT), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  } else {
    ort = createRequire('C:/Users/sjgan/fc-ort/')('onnxruntime-node');
    session = await ort.InferenceSession.create(withOutput(model, OUT), { intraOpNumThreads: Number(process.env.WEAVE_THREADS || 8), graphOptimizationLevel: 'all' });
  }
  const tok = makeTokenizer(JSON.parse(readFileSync(`${V7}/tok/vocab.json`, 'utf8')), readFileSync(`${V7}/tok/merges.txt`, 'utf8'));
  const t = (a) => new ort.Tensor('int64', BigInt64Array.from(a, (v) => BigInt(v)), [1, a.length]);
  // embed(text) → { q: Int8Array, s, T }: the layer's mean state over the text's tokens, as int8 and a scale; T the token count
  const embed = async (text) => {
    const ids = tok.encode(String(text), MAXLEN), out = await session.run({ input_ids: t(ids), attention_mask: t(ids.map(() => 1)) }, [OUT]);
    // onnxruntime-node hands a single requested output back under the first graph output's name: the value is the one asked for
    const o = out[OUT] || Object.values(out)[0], v = quant(pool(o.data, ids.length, DIM));
    return { ...v, T: ids.length };
  };
  return { embed, modelSha256: sha, runtime };
}
