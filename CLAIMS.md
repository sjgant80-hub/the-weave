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

## What is not claimed

One sealed run is one sealed run. It says nothing about other inputs. The memory model reads characters: it remembers
style and recent words, and it does not write or reason. The weave does not claim to beat any large model on any task;
the claim is that a small mind that runs on your machine files your own notes, spends its big node on the questions that
need it, and carries a receipt for each part.

## What was shrunk, and why

- WebGPU: live-weights' WebGPU kernel holds its fast weights in one workgroup's memory (at most 32 KB); this memory is
  wider (64 × 128 × 4 arrays is 128 KB), so it reads on the gated CPU kernel. The page says so.
- Vertex 7, femto-cube's downloaded roberta-large: not loaded. The big node is built in the tab.
- Bring-your-own-key and WebLLM: not in this version.
- The planner's actions are "read the next notes of group g" (up to five groups) and "answer".
