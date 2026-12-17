**Live: https://sjgant80-hub.github.io/the-weave/**

# The Weave

One sovereign mind in your browser, built from five live, sealed products. Load your own notes: it remembers what it
reads, answers cheap and asks a bigger node only when unsure, plans before it acts, and talks to a second node in a
private tongue. Nothing leaves your device. Export the whole trained mind as one file and run it offline.

| | the sealed run, on books nothing was trained on |
| --- | --- |
| **U1 · memory** | sealing now |
| **U2 · router** | sealing now |
| **U3 · planner** | sealing now |
| **U4 · export** | sealing now |
| **U5 · sovereign** | sealing now |
| **U6 · tongue** | sealing now |
| **U7 · alignment** | sealing now |

The claims were registered in [CLAIMS.md](CLAIMS.md) and frozen in [SEAL.json](SEAL.json) before the run. The verdicts
and the numbers are on the live page, worked out in your browser from [data/run.json](data/run.json).

## The five organs

| Organ | Its job in the mind | Status |
| --- | --- | --- |
| [live-weights](https://sjgant80-hub.github.io/live-weights/) | memory: a layer that rewrites its own weights as it reads | fused (U1, U3) |
| [femto-cube](https://sjgant80-hub.github.io/femto-cube/) | router: a kilobyte node answers, a bigger one only when unsure | fused (U2) |
| [world-engine](https://sjgant80-hub.github.io/world-engine/) | planner: imagine futures in a world model, pick the best | fused (U3) |
| [emergent-language](https://sjgant80-hub.github.io/emergent-language/) | tongue: a compact private code two nodes grow | fused (U6) |
| [platonic-stitch](https://sjgant80-hub.github.io/platonic-stitch/) | alignment: two encoders joined by one rotation | fused (U7) |

Left out on purpose: live-weights' WebGPU kernel (this memory's fast weights are 128 KB, the kernel's workgroup memory holds 32 KB, so
the memory reads on the gated CPU kernel), and femto-cube's downloaded vertex 7 and WebLLM (the page downloads nothing after it loads). An
optional bring-your-own-key box was added after the seal; it is shut until filled in, and U5 was measured with it shut, on the final page.

```
node --test test/*.test.mjs                 # every kernel's tests, the page build, the house standard
node scripts/make-page.mjs                  # build index.html and dist/weave-runner.mjs
node scripts/seal.mjs                       # freeze kernels, claims, corpus tools and the model before the sealed run
node scripts/sealed-run.mjs                 # the sealed run → data/run.json
node dist/weave-runner.mjs mind.json --ask "a note to file"      # the offline runner: no packages, no network
```

<details><summary>How it is built</summary>

- `vendor/organs/`: the five organs' gated kernels, byte for byte, pinned by SHA-256 in `SOURCE.json`.
- `src/`: the wiring, each file a mutation-gated kernel: `text` (notes and topics), `tiny` (the router's two nodes),
  `memory` (the carried state), `plan` (the world model and the planner), `mind` (the whole mind), `peer` (the second
  node, the rotation, the tongue), `bundle` (the export), `claims` (the judge), `codec`.
- `page/`: the single-file page; the mind runs in a worker built from the same kernels.
- `tools/train_memory.py`: the memory model's outer loop on a GPU (public-domain books only);
  `data/training/HISTORY.md` is every round and its named cause.

Built from [the house standard](https://github.com/sjgant80-hub/house-standard).

</details>

MIT licence (holder Simon Gant). Built by Kar. Supplied by [AI Native Solutions](https://www.ai-nativesolutions.com).

Powered by the Konomi architecture, created by Thomas Frumkin.

DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
