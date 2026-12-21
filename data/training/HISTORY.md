# How the weave's memory model was trained, round by round

The memory is the live-weights layer (a gradient step on its own hidden network for every character). Its slow weights
were trained here on a GPU with `tools/train_memory.py`, on public-domain books only (the `train` bin: books whose
number hashes to 0 to 7 of 10; 52 million characters drawn from 238 books). Development read the `dev` bin (hash 8);
the sealed run reads the `seal` bin (hash 9) and no model saw it. Each training window starts from the fast state left
by a prefix of the same book (read with the current weights, outer gradient truncated at the window), so the layer is
trained for what the weave asks of it: a state carried between turns.

Scores are bits per character on held-out windows of dev books after a 1,536-character prefix, three ways: **carried**
(the state the prefix left), **reset** (the layer starting from its trained weights, reading only the window), and
**frozen** (the same weights with the inner step off).

## Round 1 · start from live-weights' text model (32 wide, 64 hidden, 3 characters of history)
1,000 steps, batch 48, prefixes up to 4,096. Dev score at step 1,000: carried 3.052, reset 2.970, frozen 3.430.
Named cause of the miss: carrying cost 2.7% against resetting. The 32 × 64 fast weights (4,096 numbers per array) were
full of stale writes after a few thousand characters and the layer had no way to unlearn them. Substrate changed for round 2.
Not used.

## Round 2 · from scratch, 64 wide, 128 hidden, 6 characters of history (the model this build ships)
Topology change (a fast state four times the size, a longer key window) and a longer prefix (up to 6,144). 1,250 of a
planned 2,500 steps (cosine schedule not finished; stopped when the next 250 steps were buying 0.04 bits).

| step | carried | reset | frozen |
| --- | --- | --- | --- |
| 250 | 3.149 | 3.195 | 5.232 |
| 500 | 3.033 | 3.071 | 4.836 |
| 750 | 2.969 | 2.986 | 4.683 |
| 1,000 | 2.931 | 2.942 | 4.621 |
| 1,250 | 2.885 | 2.903 | 4.628 |

Carrying now beats resetting (by 0.6% at step 1,250), and both beat frozen by 37%: the layer does its work through its
inner step. The weave's claims U1 and U1R are measured on these weights. Log: `train-weave-text-r2.log`.

Named next cause (recall of earlier words): the carried state beats a reset one by under 1% and does not help on words
from earlier turns. The training windows reward every character equally; nothing rewards recalling a term the prefix
contained. Round 3 would pick windows that repeat prefix terms and score those characters.

GPU: one rented RTX 3090, about an hour and a half, about $0.3.

## Round 3 (the weave's fourth experiment round) · retrain for U1R: a loss that scores repeated prefix terms
Named cause (rounds 2 and 3): the training windows reward every character equally, so a word the prefix held earns the carried state nothing extra: on the sealed
sets the carried memory beat a reset one by under 0.02 bits on those characters (bar 1/16).
Substrate changed: TRAINING. `tools/train_memory.py` gained `--lam` (the weight of a character of a word of six letters or more that the prefix held, from the third
letter on, over the weight of any other character), `--rich` (the share of windows chosen, best of `--tries`, for how many such characters they hold) and an
evaluation of the U1R measure itself on dev windows (a 5,000-character prefix, then a note-sized window). Eight books of the train bin were held out (bin `r4`,
`tools/prep-books.mjs --r4`; a book's twin editions dropped), so the retraining never reads the books it is sealed on (the round-2 weights it starts from did read them once). Initial weights: the round-2 model
(d = 64, h = 128, S = 6). Dev books only for every choice.

Dev, through the sealed run's own U1 session (ten turns of two notes on book 0; the U1R characters pooled over a session on each of the eight dev books, 3,120 characters),
after each arm; start (round 2's model) pooled reset minus carried about 0.02:

| arm | loss | steps | dev U1R pooled | U1 (carried / reset, book 0; bar 0.9961) |
| --- | --- | --- | --- | --- |
| B (control) | round-2 loss and windows | 1,500 | (0.012 in training's own eval) | |
| A | lam 4, rich 0.7 | 1,500 | 0.043 | 0.9942 |
| **C** | **lam 12, rich 0.9** | **1,500** | **0.049** | **0.9954** |
| C2 | C, 1,500 more steps | 1,500 | 0.048 | 0.9964 (fails U1) |
| E | lam 24, rich 1.0 | 1,500 | 0.053 | 1.0002 (fails U1) |

(Arms D, E and C2 were started with the first copy of the script on the pod, which had `--lam` and `--rich` but not yet `--longp` and `--grow-*`: D, E, C2 ran without
them; D is C again at another seed and batch.) The control, with the same start, data and steps, gains nothing: the loss, not the extra steps, moves the number. A heavier loss
buys more U1R and costs U1 (the carried state stops beating a reset one on ordinary text), so the model of this round is **arm C**: the most U1R of the arms that keep U1.
Nothing reaches the bar on dev (1/16 = 0.0625): the substrate this round changes is the loss, and the loss alone gets to about 0.05.
GPU: one rented RTX A4500 (community cloud, 0.19 an hour) for about three hours in all.
