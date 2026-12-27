# Training

## Data

[`build_dataset.py`](../scripts/build_dataset.py) streams the public self-play games of Leela Chess Zero (test80 and test91, record formats V6 and V7). It keeps up to 20 positions per game with at least 100 search visits, drops Chess960 games and duplicate positions within a shard, and corrects game results for later blunders. The current run uses the test91 archive.

Each position becomes a fixed 474-byte record: the board, seven previous boards, Leela's search policy (top 24 moves), search value, corrected game result, the next four moves and the boards 8, 16 and 32 plies later. Format: [`t80.py`](../chessmind/t80.py).

We looked for a trend in label quality over twelve months of games by re-evaluating 500 positions per month with Stockfish. There was none, so all months are used.

## Recipe

| | |
|---|---|
| Batch | 2,048 positions, bf16 |
| Optimiser | Muon for hidden matrices (5e-3), AdamW for everything else (5e-4) |
| Schedule | 5% warm-up, constant, then `1 - sqrt` decay over the last 20% down to 1% |
| Averaging | EMA 0.999, used for validation, play and as teacher |
| Value target | 0.9 x search value + 0.1 x game result |
| Policy target | Leela's visit distribution, not sharpened |

**The policy weight rises from 1 to 4 while the learning rate falls.** On the small network this was worth +0.32 ± 0.19 and +0.40 ± 0.18 points of top-1 on two seeds, at no cost in speed and a slightly worse value loss. It is untested at full scale.

**Self-supervision.** The EMA network provides three targets that no dataset contains: what the opponent would do after a null move, the value of the position after the best few moves (one-ply Bellman consistency), and agreement between a position and its mirror image. They need extra forward passes, so they run every second step with twice the weight.

## Stability

Early runs from scratch diverged on about half of the seeds, and gradient clipping did not help. The cause was a single module: the network that generates position-dependent attention maps. Its gradient grew twentyfold some hundred steps before everything else followed. Normalising its input and output removed the problem without a measurable loss of strength.

As a second line of defence, a step with a non-finite gradient changes nothing. The check runs on the GPU as part of the optimiser, and the CPU learns the verdict one step later, so safety costs no synchronisation.

## Speed

The network is heavier than a plain transformer and has chess logic in the loop, so the training step needed as much care as the model.

| Change | Effect |
|---|---|
| Legal moves, exchanges, child positions and mirrored boards are prepared by five CPU workers, ten batches ahead | the GPU never waits for chess |
| Main batch, mirrored subset and child positions share one forward pass | fewer, larger kernels |
| Tokens sorted by type, one contiguous block per expert | ten FFNs at the price of about one |
| No GPU-to-CPU reads in the loop: losses, clipping and the gradient check stay on the device | no stalls |
| Exact rule features computed once per position and shared by all consumers | |
| Self-supervised passes every second step | +13% |
| `torch.compile` per block, with dynamic batch and move-list sizes | no recompilation |

Measured training speed, all losses on:

| Network | GPU | Positions per second |
|---|---|---:|
| v5, first version | H100 | 1,566 |
| v5, tuned | H100 | 7,617 |
| ChessMind without rules | H100 | 5,422 |
| ChessMind, first version | MI300X | about 3,900 |
| ChessMind, tuned | MI300X | 4,700 to 5,000 |

On the MI300X everything runs on stock PyTorch for ROCm, with no custom kernels. Two practical notes: the first compilation takes about 15 minutes, and speed should be measured after a few hundred steps, since the first hundred underestimate it by up to a quarter.

## Reproducing

| Config | What | Positions |
|---|---|---:|
| [`base.toml`](../configs/base.toml) | the run described in the README | 184M |
| [`ablation.toml`](../configs/ablation.toml) | the ablation figure, with `--ablation` | 10M |
| [`mini.toml`](../configs/mini.toml) | small network for quick experiments | 4M |

The data order is a function of the seed. An interrupted run continues with the same batches, the same random choices and the same schedule; [`test_training.py`](../tests/test_training.py) checks that the final weights are identical to those of an uninterrupted run. Everything is logged to `runs/<name>/log.jsonl`.

The ablation runs were made with the research code that this repository was distilled from. The two were compared on the same weights and batch: losses agree to 2e-6, gradients to 1e-6 and outputs to 1e-6.
