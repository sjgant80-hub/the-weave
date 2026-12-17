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
