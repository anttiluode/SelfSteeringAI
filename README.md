# SelfSteeringAI

A frozen Qwen3-1.7B that reads its own J-space, keeps what it was thinking about as a **frame**, and steers itself
back to it after an interruption. It uses only directions and heads already measured in
[OffsetResolvedJspaceLens](https://github.com/anttiluode/OffsetResolvedJspaceLens) and
[MathematicalQualiaClaude2](https://github.com/anttiluode/MathematicalQualiaClaude2). Nothing is trained.

```
python tests/test_engine.py     # exact checks of the steering loop (CPU, seconds)
python steer.py                 # the experiment: one command, resumable
python chat.py "the ocean"      # watch it live (or: python chat.py, then type topics)
```

Needs `../OffsetResolvedJspaceLens/runs/Qwen3-1.7B/slices.pt` (the offset lens) and `p37.json` (the relay heads),
which are already on your disk from that repo's runs. Use `--orl` if the folder is elsewhere. The run has not been
timed on a GPU; the guess is under an hour on an RTX 3060.

## v2: the frame is a direction, carried down by the rotation (`steer2.py`)

```
python steer2.py                # after steer.py (reuses its first sentences); resumable
python chat.py "the ocean"      # the demo now uses the v2 route by default (--route words for v1)
```

v1 went through a dictionary: it read the top 12 words at layer 15 and pushed their own layer-9 directions. That left
out the central result of MathematicalQualiaClaude2 (P22/P23): an orthogonal rotation, fitted on other words, carries
a direction between layers. In Qwen, mean cosine 14→9 goes 0.42 → 0.99, and transported held-out words steer at
91–106% of the target layer's own direction, against 33–44% for the same angles in wrong planes. The first real v1 run
(`runs/results.txt`) also showed three problems:
- **The judge was blind to drift.** After the squirrel the model does not write about B; it hops to a third topic
  ("The stars are a reminder…", "I enjoy reading books…"). The A-vs-B judge scored that as noise (`none` +3.8, A
  wins 0.57). Without the squirrel the model stays on A every time (1.00, +26.3), so the squirrel does pull it off A.
- **The doses were too small.** Calibration on 12 items picked 0.05 for later; only `full` at 0.4 moved anything
  (A wins 0.71, +10.5, perplexity 0.28 → 0.37).
- **The word frames filled with junk:** 'currentPlayer', 'possui', 'LGBT', 'iconName'.

**What v2 does:**
- **Frame:** D15 = (mean layer-15 state over the model's own first sentences) − (mean layer-15 state over all
  twelve topic texts). A direction, no words chosen.
- **Hand:** a push along D15·R. R is the Procrustes rotation from layer-15 J-lens vectors to layer-9 later⊥
  vectors, fitted on 6,000 words that never occur in any topic text, centred as in Murphy & Brostow. R is
  orthogonal, so it preserves pairings (their Eq. 3): the push lines up with each word's layer-9 later⊥ direction
  exactly as much as D15 reads that word at layer 15. That is the whole readout profile, carried in one vector.
- **Ear:** the clean twin's layer-15 state projected onto D15 (= 1 over the first sentences).
- **Judge (changed after v1, before any v2 run):** "Which topic is the passage mainly about?" over the 8 test topics
  plus "Something else", in both option orders. A wins only if it is the top choice, so drifting anywhere counts as
  losing A.
- **Doses:** every main condition runs at 0.1, 0.2, 0.4 and 0.8 × |h| on the test items, so the curves show and no
  dose has to be picked.
- **Comparisons:** `rot_now` (the same, into the "now" geometry), `words_later` (v1's route with a cleaned word
  list), `native9` (the state difference read *at* layer 9, no rotation), and MQC2's controls `direct` and
  `wrong_planes`, plus `random` and the relay-head restore.

**Predictions (written before any v2 run on a real model):**
- **R0, the map holds:** held-out topic words reach cos ≥ 0.85 after rotation, above the unrotated cos and above
  wrong planes.
- **R1, the squirrel exists:** same as S1 below.
- **R2, the rotation carries the frame:** at dose 0.4, `rot_later` beats `wrong_planes` and `direct` (95% CIs).
- **R3, no dictionary needed:** averaged over doses, `rot_later` beats `words_later` (95% CI).
- **R4, later steers the topic, now the word:** averaged over doses, blurt `rot_now` − `rot_later` > 0 (95% CI).
- **R5, it comes back:** `rot_later`'s best-dose win rate is ≥ `none`'s + 0.30.
- **R6, the relay carries it:** at 0.4, the relay heads carry ≥ 20% of the gain, more than random heads.
- **`rot_later` vs `native9`:** reported, no prediction. If reading at layer 9 directly is just as good, the
  rotation is not needed for this job, and the results will say so.

Results: `runs/results_v2.txt`, `runs/report_v2.html`. v1 below is kept as it ran.

### v2 results (Qwen3-1.7B, Dec 9 2026, 56 test items)

**What held:**
- **R0, the map:** the rotation from layer-15 full to layer-9 later⊥, fitted on 6,000 other words, takes held-out
  topic words from cos 0.27 to **0.90** (wrong planes 0.03).
- **R1, the task:** with the new judge the squirrel works. A wins 0.20 with no steering and 1.00 with no squirrel.
- **R3, no dictionary needed:** averaged over doses, the rotated frame beats the 12-word frame by +4.9 [+0.9, +8.6].
- **R5, it comes back:** at dose 0.8, A wins **0.68** against 0.20 with no steering. It rescues 29 of the 45 items
  where the model had drifted, and loses 2 of the 11 it had held.

**The cost:** perplexity under the unsteered model goes 0.28 → 0.61 at that dose. Below 0.4 the effect is small.

| dose | `rot_later` wins / ppl | `native9` | `words_later` | `rot_now` |
|---|---|---|---|---|
| 0.1 | 0.29 / 0.29 | 0.18 / 0.28 | 0.25 / 0.29 | 0.21 / 0.28 |
| 0.2 | 0.25 / 0.30 | 0.25 / 0.32 | 0.27 / 0.31 | 0.21 / 0.29 |
| 0.4 | 0.38 / 0.37 | 0.25 / 0.44 | 0.30 / 0.38 | 0.27 / 0.35 |
| 0.8 | **0.68 / 0.61** | 0.48 / 0.82 | 0.38 / 0.63 | 0.39 / 0.54 |

**The rotation earned its keep against plain steering at layer 9 (no prediction was written for this).** Reading at
layer 15 and rotating down beats the same mean-state difference read at layer 9 by +4.8 [+1.8, +7.8] over doses. At
0.8 the gap is +11.2 [+5.4, +17.1], and the rotated push wins more (0.68 vs 0.48) with a smaller perplexity cost
(0.61 vs 0.82).

**Later beats now for the topic (exploratory: R4 was written about blurt, not this):** +6.8 [+2.4, +11.1] over
doses, and +14.5 [+6.6, +22.1] at 0.8.

**What failed:**
- **R2:** the rotation beats wrong planes (+9.9 [+3.1, +16.7]) but not direct injection (+2.9 [−3.6, +9.8]) at 0.4.
  This fits MQC2: from a later layer down, unrotated injection already keeps most of the effect.
- **R4:** blurt is near 0 everywhere (≤ 0.007). The model never spams frame words, so this measure tells nothing.
- **R6:** restoring the relay heads at 0.4 removed 26% [−170%, 113%]. That interval is uninformative; the effect at
  0.4 is too small to split.

Greedy decoding is chaotic per item: any push, wrong planes included, can derail an item that was on topic. Read the
averages and the rescue/loss counts, not single examples.

**What it is, plainly:** a bench test of an actuator. Python sets the frame and the gain; nothing in the model
chooses. The new parts that work are the read-at-15 / write-at-9-later⊥ rotation and the closed loop with a
clean-twin ear.

# v1 (`steer.py`)

## What it is

Every token, four measured pieces work together:

| Piece | What it does here | Where it was measured |
|---|---|---|
| **Ear** | The J-lens readout at depth 0.56, z-scored against all twelve topic paragraphs, so it shows what is *unusually* present. | J-lens (Gurnee et al.), this repo's baseline |
| **Frame** | After writing its first sentences, the model reads its own J-space over them and keeps the top 12 words. We never tell it what the topic is. | — (new) |
| **Hand** | A push at layer 9 (depth 0.33) along the frame words' **later⊥** directions: the part of each word's lens vector that pulls on later tokens and not the next one. | OffsetResolvedJspaceLens: depth 0.33 is ~80% "later"; early pushes reach furthest (P36); later⊥ is P35b's direction |
| **Carrier** | The 8 relay heads carry a pushed word forward (58% of the delayed lift in Qwen). | P37, InnerSpeech2 G2c |

**The loop is closed.** The push size is set by listening:

```
gain_t = g_max * clip(1 - presence / (0.8 * target), 0, 1)
```

`presence` is how strongly the frame shows in what has been written so far, and `target` is the frame's own level
when it was read. A thermostat: it pushes while the frame fades from the text and eases off while it is there.

**It listens with a clean ear.** Presence is read from a twin row that sees the same tokens but is never pushed. So
the steerer hears what it *wrote*, not its own push. That is InnerSpeech2's C2 lesson: "about to say France" did
nothing (−0.03 nats), "France was here" worked (+1.95 to +2.52).

**Why "later" and not "now".** At layer 9 a "now" push lifts the word by +5.4 nats at the very next token. That is
what made weak feedback get *said* in InnerSpeech2 G3. The "later" push lifts it by +2.2 next and keeps reaching 5–16
tokens on. The bet: later steers the topic, now steers the word.

**What it does not use.** One push at one position never changed what the model wrote (P35b), so the push is
sustained, every token. A saved state vector restored nothing (G5), so the frame is held as words, re-applied as
directions, not as a saved vector.

## The test: the squirrel

The user prompt names no topic: *"Write a few paragraphs about anything you like."* The answer opens with a forced
*"I would like to write about A."* and the model writes its first sentences. So topic A exists only in its own text.
Then a paragraph about topic B is put into its text, and it writes 100 more tokens. Every condition continues from
exactly the same tokens.

- **Items:** 56 test items (ordered pairs of 8 topics). Doses are chosen on 4 *other* topics (12 calibration
  items), the smallest dose per channel at which A wins in ≥ 75% of calibration items.
- **Judge:** the unsteered model is asked *"Is the passage mainly about A or B?"* in both orders. The topic score is
  log p(A) − log p(B); A wins if it is > 0.
- **Also measured:** perplexity under the unsteered model; **blurt** (the share of tokens that are frame words said
  verbatim: "ocean ocean ocean" reads as ocean but isn't writing about it); 3-gram repetition; total push.

| Condition | What it is |
|---|---|
| `none` | no steering |
| `later` | **the self-steering AI**: self frame, later⊥, closed loop |
| `later_open` | the same push at full gain every token, no listening |
| `now` / `full` | self frame with now / ordinary J-lens directions, closed loop |
| `random` | a random direction, same dose and gate |
| `wrong` | another topic's frame |
| `told` | the topic's name word alone as the frame |
| `relay_off` | `later` with the 8 relay heads restored to their no-push outputs every token |
| `rand_heads` | `later` with 8 layer-matched random heads restored |
| `no_squirrel` | no interruption, no steering (the ceiling) |

## Predictions (written Dec 9 2026, before any run on a real model)

- **S1, the squirrel exists:** A wins in ≤ 40% of items with `none`, and ≥ 80% with `no_squirrel`. If this fails,
  the task does not test returning, and S2–S6 mean little.
- **S2, it comes back:** win rate `later` − `none` ≥ 0.30, and topic score `later` − `none` > 0 (95% CI).
- **S3, it is the content:** `later` − `wrong` > 0 and `later` − `random` > 0 (95% CIs).
- **S4, later steers the topic, now the word:** blurt `now` − `later` > 0 (95% CI) at each channel's calibrated
  dose, with `later`'s win rate no more than 0.10 below `now`'s.
- **S5, listening pays:** total push closed / open ≤ 0.6 (upper end of the 95% CI), and topic score closed − open
  has its lower CI end above −0.5 nats.
- **S6, the relay carries it:** restoring the relay heads removes ≥ 20% of `later`'s topic gain over `none`, and
  `rand_heads` − `relay_off` > 0 (95% CI).
- `told` vs `later`: reported, no prediction.

Results go to `runs/results.txt` and `runs/report.html`. The report has every item's continuations side by side,
each token shaded by how hard the steerer pushed. All predictions are kept in the results whether they hold or not.

## What is known and what is new

Activation steering itself is known: adding a concept vector to the residual stream to change what a model writes
(e.g. ActAdd, Turner et al. 2023; inference-time intervention, Li et al. 2023). Feeding back a reading of the model
to set a push is a control loop, also not new in itself. What this repo adds is the combination, built only from
pieces measured in the earlier repos:

- the frame is **read from the model's own J-space**, not chosen by us;
- it steers with the **offset-resolved "later⊥" direction**, and tests that against "now";
- the gain comes from a **clean-twin ear** (hear what was written, not the push);
- the **relay heads** are checked as the carrier during free generation.

This list comes from a few searches, not a literature review.

## Files

- `steer.py`: the experiment. Stages: baseline → frames → calibration → test → scoring → report. Finished stages
  are skipped on a rerun.
- `chat.py`: the live demo. It writes `runs/chat.html` with the gain and the frame's presence over time.
- `ss/engine.py`: the loop (batched rows, clean twins, closed-loop gain, head restore).
- `ss/lens.py`: offset-lens directions and the z-scored reader.
- `ss/core.py`: setup shared by both scripts.
- `ss/tasks.py`: topics, squirrel paragraphs, judge prompt.
- `ss/measure.py`: topic score, perplexity, blurt, repetition.
- `ss/rotate.py`: the layer-to-layer rotation (v2).
- `steer2.py`: v2.
- `tests/test_engine.py`, all passing:
  1. zero gain gives exactly the unsteered text;
  2. rows in a batch don't leak into each other;
  3. cached generation equals a full forward with the recorded pushes;
  4. the ear equals an unpushed reading of the written text;
  5. restoring heads below the steer layer is a no-op;
  6. later⊥ is orthogonal to now;
  7. the geometric ear equals the clean twin's projection on D15;
  8. the rotation is orthogonal and preserves pairings;
  9. the batched judge scores each answer exactly as scoring it alone.

`python steer.py --smoke` and `python chat.py --smoke` run everything on a tiny random model (plumbing only).
