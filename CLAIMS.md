# The Weave: the claims, registered before the sealed run

This file is committed, with the seal (`SEAL.json`), before the sealed run is made. The verdicts are worked out by
`src/claims.mjs` from the recorded run (`data/run.json`), and the bars in that file are the bars below. A claim that
fails stays on the page, failed, in red. No bar is moved after the run.

The weave fuses five organs, each already live and sealed on its own page. These claims measure the **wiring**: whether
the organs, put together, do the job the whole mind is for. They do not re-prove what each organ's own page proves.

## What is measured, and on what

- **The corpus.** Eight public-domain books from the `seal` bin, chosen by SHA-256 order of the book number and a fixed
  seed from the books with at least 250 paragraphs; 80 paragraphs each (150–700 characters), written as one heading per
  book. A third of the notes (by hash of the note number) are held out and are the questions; the rest are the backlog.
  The `seal` bin (books whose number hashes to 9 of 10) was not used to train the memory model and was not used in
  development: development ran on the `dev` bin (hash 8) with the same code (`--bin dev`).
- **The models.** The memory is the live-weights layer (a gradient step on its own hidden network for every character):
  64 wide, 128 hidden, six characters of history, trained on a GPU on the `train` bin only (`data/training/HISTORY.md`).
  Nothing else in the mind is trained on anything but your own notes.
- **The constants fixed on the development books, before the seal:** the gate (prior 0.45 ± 0.2, k = 0, window 50),
  1,000 characters per read, 40 practice episodes, 5 groups of topics.

## The claims

**U1 · The memory is carried between turns.** A session of ten turns (two notes a turn) of one book; after each turn, twelve
held-out notes of the same book are read from a copy of the memory (the memory itself is left alone). Bar: after turn ten
the carried memory reads them in at least 1/32 fewer bits per character than the same weights frozen (inner step off) and
at least 1/256 fewer than the same layer reset to its trained start; and it is ahead of both at four of every five
checkpoints from turn three.

**U1R · It recalls what it read in earlier turns.** The same session, scored only on the characters of words (six letters or
more) that earlier turns contained, from the third letter of the word on. Bar: the carried memory spends at least 1/8 of a
bit per character less than frozen and at least 1/16 of a bit less than a reset memory.

**U2 · The router escalates only when unsure.** All the backlog is read; the held-out notes (150 or more) are the questions.
The tiny node answers; the coordinator reads its entropy against its own rolling baseline; only the unsure go to the big node.
Bar: 10–40% are escalated; the gate beats the tiny node alone by 1/32 and beats escalating at random at the same rate by
1/32 (mean of 200 draws); the tiny node is right at least 0.1875 more often on the notes it keeps than on the ones it
hands over; the big node beats the tiny by 1/16; the gate spends at most 3/8 of the big node's arithmetic.

**U3 · The planner uses the memory.** 50 or more held-out questions, each asked of a mind that has read nothing. After
practising (the mind reads its own notes in random orders and logs what that does to its state), the planner decides what
to read before answering. Bar: from the empty memory it reads first on at least 15 of 16 questions and its first read is
the question's own group on at least 0.4 (chance 0.2); once that group has been read in full it answers at once on at
least 3 in 4; its answers are right 1/8 more often than reading at random for the same number of characters; it reads at
most 1/16 of the notes.

**U4 · The export reloads the whole mind.** The full mind is saved to one file and loaded in a fresh object. Bar: every
answer (30 questions through the tiny node, 10 through the big node) is identical to the last bit; after three more
notes the memory and the tiny node are still identical; a changed byte is refused; and the offline runner, a separate
process with no packages, gives the same answers.

**U5 · Nothing leaves the device.** In a real browser session of every action (index, read, practise, ask, plan, connect
the second node, ask it, export, load), with the bring-your-own-key door shut (this version has none), the page makes no
network call after it has loaded: every `fetch`, `XMLHttpRequest`, `WebSocket`, `EventSource` and `sendBeacon` is counted,
the page's resource timeline is watched, and the mind's worker has those doors shut. Bar: zero calls, over at least eight
actions.

**U6 · Agents talk in a private tongue.** The two nodes' real messages about the held-out notes (an ask and an answer for
each) are written in the tongue grown from the first hundred of them. Bar: every message survives exactly; the tongue is
at least 4× fewer bits than the words, at least 1.25× fewer than the same tongue with no nested cells; a message is at
most four bytes.

**U7 · A second node joins by one rotation.** Two nodes grown on different views of the text (one reads the bag of words,
one the order of words and characters) and different notes, whitened and joined by one orthogonal rotation fitted on 120
notes both hold. Bar: the same held-out note is found across the two at least ten times above chance and 12.5% of the time
within five; a note read by node B is filed by node A at least 3/4 as well as by its own vectors and 0.25 better than
without the rotation.

## Also measured, not a claim

**The planner with the memory's familiarity hidden.** The planner sees two things about each group of topics: how ready the
tiny node is (its probability of the right topic on the group's probe notes) and how familiar the memory is (how much
the carried fast weights help on those probes). The run repeats U3 with the familiarity numbers set to zero in practice
and in planning (`blindAcc`, `blindSpent`) and reports both next to U3. No bar: it says how much of the plan rests on the
memory's own state rather than on what the tiny node learned from reading.

## Round 2 (made after round 1's run, before round 2's)

Round 1's run is kept as `data/run-r1.json` (its seal as `data/SEAL-r1.json`). It was made with these claims, these bars and
these kernels. Reading the record afterwards, two defects in the run script (not in the kernels, not in the bars) showed:

- **U3's questions were the first 60 held-out notes by number.** Notes are numbered by topic, so all 60 came from the first
  topics and the planner's "read the question's own group" was nearly always group 0. The 60 questions now stand evenly over
  all the held-out notes.
- **U4's tamper check altered text that is not in the bundle** (a held-out note, not a backlog note), so it changed nothing
  and the unchanged bundle was rightly accepted. It now alters a note that is in the bundle.

Round 2 re-makes U3 and U4 only, with the script as fixed and everything else byte for byte: the claims, the bars, the kernels,
the corpus and the models (SEAL.json is re-made, and differs from `data/SEAL-r1.json` only in `scripts/sealed-run.mjs` and
this file). U1, U1R, U2, U6 and U7 are taken from round 1: their runs are unaffected by either defect. Both rounds' numbers
are on the page.

## Round 3: the grail round (made after round 2's run, before round 3's)

Rounds 1 and 2 are kept (`data/run-r1.json`, `data/run-r2.json`, `data/SEAL-r1.json`, `data/SEAL-r2.json`, the merged `data/run-merged-r2.json`).
Round 1's one red that had a named cause was **U2**: the router escalated, but the big node was wrong where the tiny node was wrong (47% against 14%),
and a big node reading another view did no better (49%). Round 1 named the fix: a reader that knows something the notes do not. Round 3 changes the
**topology**: the unsure question now goes across a face to **vertex 7** (femto-cube's int8 roberta-large, a different reader), and four things ride on the same path.

**What changed, in the kernels.**
- `src/v7.mjs` (new): vertex 7 read as an encoder. The vertex-7 file ships two heads (commit type, project scaffold) and no output for what it understood of a
  text, so one protobuf field is appended to the model's bytes (a later copy of the repeated `graph` field is merged into the first) that exposes the hidden state
  of its **third layer** as a graph output; the weights are untouched, byte for byte. The state is averaged over the first **64 tokens** of the text, kept as int8
  and a scale, and a question is read by the read notes nearest to it in that space (7 neighbours, cosine over centred, scaled vectors). Layer 3 and 64 tokens were
  chosen on the `dev` books by accuracy and cost, before the seal (layers 1 to 11 and 64 to 288 tokens were tried; layer 3 at 64 tokens reads a note about four times
  faster than layer 5 at 288 and answers as well).
- `src/mind.mjs`: when the gate escalates and vertex 7 has read the question, the big node's answer is the **blend** (the mean of the distributions) of the in-tab
  big femto and vertex 7's vote. With no reading of the question the big node is round 2's, unchanged.
- `src/recall.mjs` (new): grounded recall, the retrieve, ground, quote-or-refuse turn of kar-grounded-chat's kernel (terms, BM25, coverage, rank, the quotation and
  refusal checks) ported as pure functions. The weave has no text generator, so the answer is **extractive**: the sentence of the best note that covers the question,
  in quotation marks, with the note named; if no note covers 3 in 4 of the question's words, the answer is the refusal. `mind.turn` runs the planner, files the
  question, recalls, and then **writes the question and the note it quoted into the TTT memory**.
- `src/fastmem.mjs` (new): the same memory arithmetic as the gated live-weights kernel, worked out faster (the projections of the last characters looked up in tables;
  every pass in the order the weights are stored). Held to the gated kernel on every load; a difference over 1/1000 puts the gated kernel back.
- `src/gpucheck.mjs` (new) and the vendored `vendor/organs/live-weights/gpu.js`: the memory read on WebGPU with the fast weights in storage buffers (live-weights' kernel,
  which holds the 128 KB this memory needs there), compared with the gated CPU kernel on every load, used only if it agrees to 2/1000 and is faster.

**The corpus.** The primary set is **fresh**: six books of the `seal` bin that rounds 1 and 2 never loaded and no development run read (Lysis; Fragments of Science;
Thought-Culture; Your Mind and How to Use It; First Notions of Logic; the Theological-Political Treatise), 80 notes each (the shortest has 69), 469 notes, 315 loaded
and 154 held out as questions. (The `seal` bin holds 18 books; round 1 took eight of them and only six of the other ten are long enough.) Round 1's and 2's set stays as
a **frozen secondary check**: the same books, notes and split, with U2 and U8 run again. Everything chosen this round (the layer, the token count, the 3-in-4 coverage,
the speed bars) was chosen on the `dev` books.

**The claims.** U1 to U7 keep their wording and their bars, and U2's bar is not moved: it is the same eight checks. They are re-measured on the fresh set (U1R is
re-measured too; it was red and the memory model is not retrained this round, see below). New:

- **U8 · Grounded recall.** On 60 or more questions made from notes that are loaded (four of the content words of one sentence of a note, by hash order, asked as
  "Tell me about a, b, c, d."), at least 9 in 10 are answered and name the note the question came from, and every answer quotes its note word for word and names it. On
  60 or more questions made the same way from notes that are NOT loaded (the other set's books), at least 9 in 10 are refused and nothing invented is quoted. A grounded
  turn writes the question and the note it recalled into the memory, and does so the same way every time (two minds, ten turns, identical answers and identical memory).
- **U9 · Speed.** On this machine, in the same run, the median grounded turn takes at most **1 second** and at most two-thirds of the time round 2's turn took (the baseline,
  measured in the same run: the vendored kernel and the planner and filing alone); the memory reads at least 2× faster than the vendored kernel and agrees with it
  to 1/1000. The bar was set from the baseline measured on the dev books (round 2's turn 1.45 s median; this build's 0.80 s).
- **U10 · The memory on the GPU agrees with the CPU.** In a real browser, WebGPU gives the same loss on every character and the same carried memory as the gated kernel to
  2/1000 on five texts, and a GPU made to disagree puts the CPU back. Measured on the live page.
- **U5V · Loading vertex 7 sends none of your data.** In the browser's own network log: only GET requests, only for vertex 7's files on the same site, no text of the user's
  in any address; no call after it is loaded; and the browser's vertex-7 readings are within 1/1000 of cosine of the sealed run's. U5 is unchanged and is measured with
  vertex 7 not loaded.

**What was shrunk, and what is partial** (the page says the same):
- Vertex 7's two heads are not used and its encoder is cut to its third layer and 64 tokens. That is a choice of cost (a full read is minutes a note in a browser).
- In the browser vertex 7 runs on one wasm thread (GitHub Pages cannot send the headers threads need). The sealed run's vectors come from the same model run natively;
  U5V holds the browser's vectors to them. Reading a few hundred notes takes minutes in the browser.
- The GPU reads notes into the memory. The planner's probes and the recall stay on the CPU.
- The answer is extractive: no text generator, on purpose.
- **U1R is not fixed.** Its named cause (the training windows reward every character equally) needs the memory model retrained on windows that repeat prefix terms: a GPU
  round of its own. It is re-measured and shown, red or not.
- The WebGPU kernel (`gpu.js`) is vendored byte for byte and, like the original, not mutation-gated.

## Round 4: the training round (made after round 3's run, before round 4's)

Round 3 left two reds. **U1R** (the carried memory beats a reset one by under 0.02 bits on words an earlier turn held; bar 1/16): its named cause is that the training
windows reward every character equally, so a repeated prefix term earns the carried state nothing extra. **U5V** (the page's vertex-7 vectors against the sealed run's native
vectors: cosine 0.99898, bar 0.999): its named cause is that the sealed vectors were made by another runtime than the page's. Round 4 fixes exactly those two.

**Substrate: training.** (1) The memory model is retrained on a GPU (`tools/train_memory.py`, a rented RTX A4500, about $0.6 in all) from round 2's weights, with a loss that
weights the characters of words the prefix held (six letters or more, from the third letter on) 13 times a character of anything else (`--lam 12`), on windows chosen, nine in
ten, for how many such characters they hold (`--rich 0.9`), 1,500 steps. The model that is sealed is that arm, chosen on the dev books by the most U1R among the arms that keep
U1 (`data/training/HISTORY.md` holds every arm); a control arm with the same start, data and steps and round 2's loss is in the record. (2) Vertex 7's readings the sealed run
uses are made by the wasm runtime the page runs (`scripts/v7-embed.mjs`, one thread), and a **browser reference** is frozen first: `data/v7-browser-ref.json`, thirty notes read
by the page's own worker in a real browser. The live page is held to it after the run.

**The fresh set.** The primary set is `r4`: eight books of the train bin held OUT of the retraining (`tools/prep-books.mjs --r4`; no twin edition of them left in training).
The retrained model never read them in this round; the round-2 weights it starts from did, once, among the 52 million characters of that run, and U1R measures a layer that
recalls what the prefix held, which a book read in training does not supply. Round 3's set, which no model was ever trained on, is run beside it. The eight books: pg40236 (Franklin), pg2739 (Darwin's letters), pg57634 (James), pg53791 (Plato's works), pg75915 (Freud on wit), pg5683 (Kant),
pg1735 (Plato's Sophist), pg67332 (Freud). 610 notes, 407 loaded and 203 held out. Round 3's set (`fresh`) and round 1's are secondary checks only.

**The claims.** Bars and wording of U1 to U9, U10 and U5 are unchanged. Registered changes, before the run:
- **U1R** is judged on the characters pooled over a session on every book of the set (ten turns of two notes, twelve probes, per book: `u1.recallAll`), not on book 0 alone.
  The bars are the same numbers: carried at least 1/8 of a bit under frozen and at least 1/16 of a bit under reset. Book 0's own number is kept (`u1.recall`).
- **U5V** gains one check: the vectors the sealed run uses are within 0.999 cosine of the browser reference (`u5v.runVsRef`), and the page's own session (taken on the live page
  after the run) is held to the same reference (`u5v.cosMin`). The other checks of the claim are as they were.
- U1 is re-measured with the new model and must still pass; so must every claim that reads the memory.

**What round 4 does not change.** The memory's size (d = 64, h = 128, S = 6) and the kernels are round 2's. If U1R is red at the end of this round, its next cause names itself
from the numbers, and the next round changes a different substrate (the layer's size or history).

## What is not claimed

One sealed run is one sealed run. It says nothing about other inputs. The memory model reads characters: it remembers
style and recent words, and it does not write or reason. The weave does not claim to beat any large model on any task;
the claim is that a small mind that runs on your machine files your own notes, spends its big node on the questions that
need it, and carries a receipt for each part.

## What was shrunk in round 1 (round 3 puts back the first three; its own list is above)

- WebGPU: live-weights' WebGPU kernel holds its fast weights in one workgroup's memory (at most 32 KB); this memory is
  wider (64 × 128 × 4 arrays is 128 KB), so it reads on the gated CPU kernel. The page says so.
- Vertex 7, femto-cube's downloaded roberta-large: not loaded. The big node is built in the tab.
- Bring-your-own-key and WebLLM: not in this version.
- The planner's actions are "read the next notes of group g" (up to five groups) and "answer".
