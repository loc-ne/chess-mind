# What did not work

Most experiments in this project failed. They are listed here because knowing this saved us from trying them twice, and it may save someone else from trying them once.

Unless noted otherwise, results are changes in top-1 (percentage points) on 100,000 paired validation positions, for a small network trained from scratch on 4 million positions. The ± is a 95% interval for the choice of validation positions only. **It does not include variation between seeds**, which can be larger.

## Extending the final architecture

Each was added on top of the ladder and the cone.

| Idea | Change |
|---|---:|
| Two more replies and two more follow-ups per node | +0.06 ± 0.19 |
| Cone with twice the depth of processing | +0.12 ± 0.20 |
| Cone that learns its proposals from Leela's policy | +0.15 ± 0.20 |
| Separate experts per type of *move* | −0.15 ± 0.17 |
| Triangle updates between moves, as in protein folding | +0.07 ± 0.22 |
| Extra loss for choosing the right piece | −0.05 ± 0.20 |
| Experts that share a learning direction before splitting | 0.00 ± 0.20 |
| Separate experts for empty squares by who controls them | +0.02 ± 0.22 |
| Cone four plies deep (without the ladder) | +0.08 ± 0.19 |
| Re-reading the whole board at the leaves (without the ladder) | +0.11 ± 0.20 |

Full-size network, first 2,500 steps:

| Idea | Result |
|---|---|
| Six layers instead of ten, two ladder rounds | 1.6 times faster, but its lead shrank from +1.1 to +0.2 and training was stopped: 52.03 against 52.90 |
| Separate attention weights per piece type on top of everything | 52.05 against 51.99, for 94M more parameters |

## Wins that faded

These helped at 4 million positions and were gone at 20 million. They make learning start faster, not end better.

| Idea | 4M positions (seeds) | 20M positions |
|---|---|---:|
| Batch 1,024 instead of 2,048 | +0.52, +0.57 | 0.00 ± 0.22 |
| Twice the Muon learning rate | +0.72, +0.36 | +0.22 ± 0.22 |
| Normalisation after each block | +0.59, +0.19, +0.10 | −0.10 ± 0.22 |

The first exact-rule features behaved the same way: a lead of 4 points in the first 500 steps shrank to a tenth of a point by step 5,000. It lasted longer once the features fed the ladder and the cones instead of only the input. That is why the rules are wired into the calculation in the final design.

## Lucky seeds

| Idea | Seed 1 | Seed 2 |
|---|---:|---:|
| Loss that only compares the leading moves | +0.45 | −0.06 |
| Higher learning rate for attention gains | +0.29 | −0.03 |
| Sixteen attention heads in the small network | +0.55 | −3.51, diverged |
| Attention weights per square type, before the stability fix | +0.95 | −1.31, diverged |

## Rescuing a finished network

We spent several days trying to push the finished 31M network past 64% without retraining.

| Idea | Change |
|---|---|
| Training on quiet moves it gets wrong | quiet moves +1.3, captures and checks **−5.8**, overall −0.5 |
| The same, 400,000 positions for four epochs | **−3.7** |
| Fine-tuning on "subtle" positions (an earlier version) | top-1 60.0 → 57.9, −35 ± 41 Elo |
| Dropping all auxiliary losses | +0.02 ± 0.09 |
| Two more layers, a head comparing moves, distillation from a stronger network, weight averaging | within noise |
| Attaching typed FFNs to the trained network | −0.09 ± 0.11 |

Once trained, it was close to saturated. The structure has to be there from the first step.

## Simplifications that hurt

Removing parts is a test too. On the small network with typed FFNs:

| Removed | Change |
|---|---:|
| Position-dependent attention maps | −1.35 ± 0.23 |
| Attention gates, value residual and threat circuit | −0.64 ± 0.22 |
| Future board, next moves, concepts and mirror losses | −0.55 ± 0.23, −0.13 ± 0.22 |
| Bellman consistency and move-ranking losses | −0.40 ± 0.22 |

## Earlier generations

| Idea | Result |
|---|---|
| Latent-space search instead of searching the real board | lost by 301 ± 75 Elo at equal time |
| Second pass of the reasoning module at every node | −92 ± 21 Elo at equal time |
| Training the value head to rank sibling moves | no gain; the softmax version simply shrank all scores |
| One more epoch on the same Stockfish labels | top-1 +1.9 points, Elo +3.5 ± 30 |

The last line is worth remembering when reading any top-1 number, including ours.
