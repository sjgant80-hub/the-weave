**Live: https://sjgant80-hub.github.io/the-weave/**

# The Weave

One private mind in your browser that **learns you and remembers you**. Load your own notes: it quotes the one that answers
your question, word for word, and names it, or says your notes do not hold it. It learns your material as it reads (test-time
training), hands the questions it is unsure of to a bigger reader (femto-cube's vertex 7, loaded on request), plans before it
acts, talks to a second node in a private tongue, and exports the whole trained mind as one file that reloads offline.
Nothing leaves your device.

| the sealed run, on a fresh set of books nothing was trained on | verdict |
| --- | --- |
| **U1 · The memory is carried between turns** | pass |
| **U1R · It recalls what it read in earlier turns** | **red, kept** |
| **U2 · The router escalates only when unsure** | pass |
| **U3 · The planner uses the memory** | pass |
| **U4 · The export reloads the whole mind** | pass |
| **U5 · Nothing leaves the device** | pass |
| **U6 · Agents talk in a private tongue** | pass |
| **U7 · A second node joins by one rotation** | pass |
| **U8 · Grounded recall: it quotes your notes, or says it has nothing** | pass |
| **U9 · Speed: a grounded turn in seconds** | pass |
| **U10 · The memory on the GPU agrees with the memory on the CPU** | pass |
| **U5V · Loading vertex 7 sends none of your data** | **red, kept** |

The numbers behind each verdict are on the live page and in [data/run.json](data/run.json), [data/u5.json](data/u5.json), [data/u10.json](data/u10.json) and [data/u5v.json](data/u5v.json). The frozen secondary check on round 1's own set is [data/run-frozen.json](data/run-frozen.json).

The claims were registered in [CLAIMS.md](CLAIMS.md) and frozen in [SEAL.json](SEAL.json) before the run. The verdicts
and the numbers are on the live page, worked out in your browser from [data/run.json](data/run.json).

## The organs

| Organ | Its job in the mind | Status |
| --- | --- | --- |
| [live-weights](https://sjgant80-hub.github.io/live-weights/) | memory: a layer that rewrites its own weights as it reads; on WebGPU when the GPU agrees with the CPU kernel and is faster | fused (U1, U3, U10) |
| [femto-cube](https://sjgant80-hub.github.io/femto-cube/) | router: a kilobyte node answers; the unsure go to **vertex 7**, its bigger reader | fused (U2, U5V) |
| [world-engine](https://sjgant80-hub.github.io/world-engine/) | planner: imagine futures in a world model, pick the best | fused (U3) |
| [emergent-language](https://sjgant80-hub.github.io/emergent-language/) | tongue: a compact private code two nodes grow | fused (U6) |
| [platonic-stitch](https://sjgant80-hub.github.io/platonic-stitch/) | alignment: two encoders joined by one rotation | fused (U7) |
| grounded recall (kar-grounded-chat's kernel, ported) | quote the note which answers, or say the notes do not hold it | fused (U8) |

Round 3 changes: vertex 7's third layer, read as an encoder, is the reader the unsure question is handed to (the fix for round 1's red U2: the in-tab big
node was wrong where the tiny node was wrong; vertex 7 is a different reader); the answer to a question is the user's own sentence, quoted; the memory
reads on a faster kernel and, where the browser has WebGPU and it agrees with the CPU kernel, on the GPU. What is partial is listed in CLAIMS.md ("What was shrunk").

```
node --test test/*.test.mjs                 # every kernel's tests, the page build, the house standard
node scripts/make-page.mjs                  # build index.html and dist/weave-runner.mjs
node scripts/seal.mjs                       # freeze kernels, claims, corpus tools and the model before the sealed run
node scripts/v7-embed.mjs --set fresh      # vertex 7's reading of every note of a set (held by SHA-256 in the seal)
node scripts/sealed-run.mjs --set fresh     # the sealed run → data/run.json
node dist/weave-runner.mjs mind.json --ask "a note to file"      # the offline runner: no packages, no network
```

<details><summary>How it is built</summary>

- `vendor/organs/`: the five organs' gated kernels, byte for byte, pinned by SHA-256 in `SOURCE.json`.
- `src/`: the wiring, each file a mutation-gated kernel: `text` (notes and topics), `tiny` (the router's two nodes),
  `v7` (vertex 7 as an encoder, and the reader), `recall` (grounded recall), `fastmem` (the memory arithmetic, held to the gated kernel), `gpucheck`
  (the GPU held to the CPU), `memory` (the carried state), `plan` (the world model and the planner), `mind` (the whole mind), `peer` (the second
  node, the rotation, the tongue), `bundle` (the export), `claims` (the judge), `codec`.
- `page/`: the single-file page; the mind runs in a worker built from the same kernels.
- `tools/train_memory.py`: the memory model's outer loop on a GPU (public-domain books only);
  `data/training/HISTORY.md` is every round and its named cause.

Built from [the house standard](https://github.com/sjgant80-hub/house-standard).

</details>

MIT licence (holder Simon Gant). Built by Kar. Supplied by [AI Native Solutions](https://www.ai-nativesolutions.com).

Powered by the Konomi architecture, created by Thomas Frumkin.

DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
