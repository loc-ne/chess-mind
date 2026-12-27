<div align="center">

# ChessMind

**Learning to look ahead in a single forward pass**

[![tests](https://github.com/loc-ne/chess-mind/actions/workflows/tests.yml/badge.svg)](https://github.com/loc-ne/chess-mind/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![pytorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c)
![hardware](https://img.shields.io/badge/trained%20on-AMD%20MI300X%20%C2%B7%20NVIDIA%20H100-444)
[![license](https://img.shields.io/badge/license-GPL--3.0-green)](LICENSE)

[The idea](#the-idea) · [Results](#results) · [The journey](#the-journey) · [Quick start](#quick-start) · [Architecture](docs/architecture.md) · [Training](docs/training.md) · [What did not work](docs/negative-results.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/lookahead-dark.svg">
  <img alt="From one position the network imagines 12 moves, 4 replies to each and 3 follow-ups to each reply, then folds the values back into its policy and value" src="docs/img/lookahead-light.svg" width="100%">
</picture>

Chess engines are strong because they search: they play a move, look at the reply, look at the answer to the reply, millions of times. ChessMind asks how much of that can happen **inside** the network. It builds a small tree of moves, replies and follow-ups during one forward pass, evaluates the leaves in latent space and folds the values back to the root. No search, no second call.

- **Look-ahead as architecture.** A reply ladder and a look-ahead cone run minimax-shaped attention over 204 imagined moves per position.
- **Exact rules next to learned intuition.** 106 hand-written chess concepts (exchanges, pins, outposts, king danger, squeezes) are computed on the GPU in closed form and fed to the network. Attention finds the squares that matter; the rules do the counting it is bad at.
- **One feed-forward network per kind of square.** 185M parameters, but each token only passes through its own expert.
- **Every number here was measured,** including [the ideas that failed](docs/negative-results.md).

## The idea

A transformer that looks at a chessboard once has to answer two different questions: *which moves are worth considering?* and *what happens after them?* It is good at the first. We found that the second is where it loses: 86% of the gap between our previous network and Leela's much stronger BT4 network is in **quiet moves**, where nothing is captured and the point only appears a few plies later.

So the network gets the structure of the calculation, not just more layers.

```mermaid
flowchart LR
    IN["Position<br/>+ 7 previous boards"] --> T1["Trunk, layers 1-5<br/>typed FFNs"]
    R["Exact chess rules<br/>(GPU, no parameters)"] --> T1
    T1 --> MC["Look-ahead cone<br/>8 x 4 x 2"]
    MC -->|written back to the squares| T2["Trunk, layers 6-10"]
    T2 --> L["Reply ladder<br/>all moves x 32 replies"]
    R --> L
    L --> C["Look-ahead cone<br/>12 x 4 x 3"]
    C --> P["Policy"]
    T2 --> V["Win / draw / loss"]
```

| Component | What it does | Code |
|---|---|---|
| **Typed FFN** | Ten feed-forward networks, one per piece type and side, empty squares and register tokens. A knight and an empty square no longer share the same weights. | [`layers.py`](chessmind/layers.py) |
| **Reply ladder** | Picks the 32 strongest replies on the board, then alternates: replies look at our moves, our moves look at the replies. Replies made impossible by a move are masked out by the rules. | [`ladder.py`](chessmind/ladder.py) |
| **Look-ahead cone** | For 12 candidate moves, 4 replies each and 3 follow-ups each, updates only the squares that changed and passes values up with a soft minimum and a soft maximum. | [`cone.py`](chessmind/cone.py) |
| **Mid-trunk cone** | The same tree halfway through the trunk, so the second half can think about what it saw. | [`mid_cone.py`](chessmind/mid_cone.py) |
| **Exact rules** | Static exchange evaluation, attack counts, two-step reach, pawn structure, king hunts, squeezes. Zero-initialised: at step 0 the network behaves as if they were not there. | [`rules/`](chessmind/rules) |

The full description is in [docs/architecture.md](docs/architecture.md).

## Results

All numbers are **top-1 from a single look**: how often the network's favourite move, without any search, is the move that Leela's own search liked best on held-out games.

### Each idea earns its place

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/ablation-dark.svg">
  <img alt="Top-1 after 10 million positions: typed FFN 54.32, plus cone 55.10, plus ladder 55.42, plus mid-trunk cone 55.68, plus exact rules 56.32" src="docs/img/ablation-light.svg" width="760">
</picture>

Same data in the same order, same learning rate, 5,000 steps each. One seed per row, so differences of a few tenths are indicative rather than conclusive.

### The previous generation, trained to the end

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/scaling-dark.svg">
  <img alt="Top-1 rises from 60.02 to 61.34 to 64.05 as the v5 network sees 115, 171 and 471 million positions; its Elo against Leela T1-256x10 rises from -118 to -23 to +4" src="docs/img/scaling-light.svg" width="800">
</picture>

| Network | Parameters | Positions seen | Top-1 | Policy CE | WDL CE | Raw Elo vs. Leela T1-256x10 |
|---|---:|---:|---:|---:|---:|---:|
| v5 | 31.6M | 115M | 60.02 | 1.758 | 0.571 | −118 ± 28 |
| v5, second run | 31.6M | 171M | 61.34 | 1.743 | 0.567 | −23 ± 27 |
| v5, third run | 31.6M | 471M | 64.05 | 1.696 | 0.561 | +4 ± 28 ¹ |
| **ChessMind (this repository)** | 184.8M | 184M | **65.91** | **1.606** ² | **0.558** | not measured |

¹ 400 games without search on either side, measured shortly before the end of that run.
² Policy cross-entropy favours ChessMind: v5 was trained on sharpened labels, ChessMind on the raw ones. Top-1 is the fair comparison.

The final architecture was trained from scratch on 184 million positions in 11 hours on a single AMD MI300X:

| Positions seen | v5, first run | ChessMind | Difference |
|---:|---:|---:|---:|
| 10M | 52.55 | 55.60 | +3.05 |
| 20M | 55.24 | 58.96 | +3.72 |
| 102M | 58.52 | 63.05 | +4.53 |
| 143M, learning rate still at its peak | | 63.58 | |
| 184M, end | | **65.91** | |

It ends 1.86 points above the best v5 after seeing 39% as many positions. ChessMind has about six times the parameters of v5, so this compares learning per position, not per parameter.

**Where it does not win.** On 2,400 puzzles built around a sacrifice, looking once, ChessMind finds the first move 43.4% of the time and the best v5 45.7% (difference −2.3 ± 1.5). On 2,400 other tactical puzzles they are level at 73.6%.

**What this does not show yet.** Playing strength: the final network has not been matched against v5 on the board, and it is slower per position. For scale, Leela's BT4 network, of similar size and trained on far more data, reaches roughly 72–73% on this measure.

## The journey

ChessMind went from its first commit to this architecture in three weeks of December 2026, on rented GPUs, one experiment at a time. It is told here in full because most of what we learned came from the parts that did not work.

| When | Generation | The bet | What the measurements said |
|---|---|---|---|
| Dec 7 | **v3.0** | Teach a language model to see a chessboard | Board encoder + projector into Qwen3-8B |
| Dec 8–11 | **v3.1 → v4.1** | Imagine the future in latent space | Boards predicted exactly six plies ahead 99.6% of the time; ≈2620 Elo ³ |
| Dec 11–13 | **v4.1 + real search** | Search the real board instead | +301 ± 75 Elo at equal time; 2965 → 3077 ³ |
| Dec 13–15 | **The Leela lesson** | Plug someone else's network into our search | A network half our size won 7, drew 2, lost 0 |
| Dec 15–17 | **v5** | Forty ideas on paper, twenty-four in one network | 60.0% top-1 after 4.7 hours on one H100 |
| Dec 18–25 | **v5 at scale** | More positions, better search | 64.05% top-1, level with Leela T1-256x10 without search |
| Dec 25–28 | **ChessMind** | Put the calculation inside the network | 65.91% top-1 from 184M positions |

³ Stockfish 16 `UCI_Elo` scale at one second per move, ± 52 to 77. Useful for comparing our versions with each other, not a FIDE rating.

### 1 · A language model that sees the board (v3.0)

The first commit was not a chess engine. A small vision transformer read the position, a projector turned its 65 tokens into the embedding space of Qwen3-8B, and 80,000 question-and-answer pairs taught the two to talk to each other. The project kept its 1,858-move action space from that version; it is still in use. The next day, work moved to the player itself.

### 2 · Dreaming in latent space (v3.1, v4.1)

A world model: encode the position, then predict the *next* latent state for any move, and the one after that, without ever touching a real board again. Trained on millions of Stockfish-labelled positions, it worked remarkably well as a simulator. After six imagined plies, all 64 squares were still exactly right 99.6% of the time.

As a player it reached roughly 2620. Knowing where the pieces are is not the same as knowing who is better.

### 3 · Back to the real board

We gave the same network an ordinary PUCT search on the real board and matched it against its own latent search at equal thinking time: 74 wins, 22 draws, 4 losses. The dream was accurate and still not worth its cost. With a recurrent reasoning module, a win/draw/loss head and a search rewritten in Rust, this generation climbed to 3077 and started playing on Lichess.

Several clever additions were built and measured here. Modules that re-score the root moves by reading the finished search tree cut the error of the chosen move by a quarter. Training the value head to rank sibling moves gained nothing. Running the reasoning module twice at every node lost 92 Elo, because it cost more time than it was worth.

### 4 · Humbled by Leela

To find out what was holding us back, we loaded a distilled Leela network of about 20M parameters, half the size of ours, into *our own* search. It won 7 games, drew 2 and lost none. The search was fine. The network was the problem, and more precisely its policy: it did not see good moves.

That ended the Stockfish-label era. From here on, ChessMind learned from the public self-play games of Leela Chess Zero.

### 5 · Forty ideas on paper, twenty-four in the network (v5)

Before writing v5 we listed forty architecture ideas, checked each against the literature, and kept twenty-four: attention biased by the real attack graph, a circuit that reads the opponent's threats and feeds them back, move tokens that carry exact exchange values, heads that predict the board 8, 16 and 32 plies ahead, one-ply Bellman consistency, mirror consistency.

The training step was tuned from 1,566 to 7,617 positions per second on an H100. 115 million positions later, 4.7 hours in total, the 31M-parameter network agreed with Leela's search 60.0% of the time. A wrong lesson from this phase was useful too: fine-tuning on "subtle" positions *lost* two points of top-1.

### 6 · Scaling, and hitting the wall

Two more runs, the last one on an AMD MI300X, took v5 to 471 million positions and 64.05%. Without search it now drew level with the network that had humbled us: 132 wins, 141 draws, 127 losses. With search, each generation beat the last (+63 ± 32, then +44 ± 15 Elo), and tuning the search itself added more.

Then it stopped. Continuing the best network on new data moved nothing. Neither did extra layers, distillation from a stronger network, filtering for hard positions or removing auxiliary losses. So we stopped training and started asking why.

### 7 · Why does it still miss moves?

Three measurements changed the direction of the project.

1. **It is not noise.** Seven independently trained small networks were all wrong on the *same* 35.6% of positions. Averaging them helped by 1.3 points. The errors are shared blind spots.
2. **It is quiet moves.** 86% of the gap to Leela's BT4 lies in moves that capture nothing and threaten nothing yet.
3. **It is judging what comes after.** Showing a small network the position after each candidate move helped by 0.7 points when it judged those positions itself, and by **12.2 points** when a stronger network judged them. Looking ahead pays off exactly as much as the look-ahead can be trusted.

The conclusion was to give the network both halves: a place to calculate (the ladder and the cones) and facts it can rely on while calculating (the exact rules). On a small network the ladder and cone together added 2.2 ± 0.2 points, more than any other change we tried on it.

### 8 · All in

The four ideas were combined, the 106 rule concepts were checked one by one against `python-chess`, and the training step was rebuilt so that the GPU never waits for chess logic. The resulting network, the one in this repository, finished training on December 28 at 65.91%.

The complete code and history of every earlier generation is preserved on the [`archive/v1-v5-research`](https://github.com/loc-ne/chess-mind/tree/archive/v1-v5-research) branch.

## Quick start

Python 3.11+, a Rust toolchain ([rustup.rs](https://rustup.rs)) and [PyTorch](https://pytorch.org/get-started/locally/) for your hardware (CUDA, ROCm or CPU).

```bash
git clone https://github.com/loc-ne/chess-mind.git && cd chess-mind
pip install -e ".[dev]"      # also compiles the Rust move generator
pytest                       # about a minute on a laptop CPU
```

**Get data.** Leela's self-play games are public. This downloads and packs them:

```bash
python scripts/build_dataset.py --out data --shards 20      # 10M positions, about 5 GB
```

**Train.** The small configuration fits a single consumer GPU, `base` is the model above:

```bash
python -m chessmind.train --config configs/mini.toml --data data --val data/val.npy --name mini
python -m chessmind.train --config configs/base.toml --data data --val data/val.npy --name base
python -m chessmind.train --config configs/mini.toml --ablation no_rules ... # transformer | typed_ffn | no_rules | full
```

Runs can be interrupted at any time; the same command continues them on the data they would have seen.

**Evaluate and play.**

```bash
python -m chessmind.evaluate --checkpoint runs/mini/ckpt_best_infer.pt --data data/val.npy
chessmind-uci runs/mini/ckpt_best_infer.pt      # a UCI engine for any chess GUI; "go nodes 1" = no search
```

```python
import chess
from chessmind.search import Player

player = Player.from_checkpoint("runs/mini/ckpt_best_infer.pt")
print(player.best_move(chess.Board()))  # one look
print(player.search(chess.Board(), nodes=800))  # PUCT on top
```

No pretrained weights are published yet.

## Repository

```
chessmind/
  model.py        the network                    train.py      training loop
  layers.py       trunk, attention bias, FFNs    pipeline.py   CPU preparation, merged forward pass
  ladder.py       reply ladder                   losses.py     all training signals
  cone.py         look-ahead cone                optim.py      Muon + AdamW
  mid_cone.py     the cone inside the trunk      search.py     compact batched PUCT
  rules/          106 exact chess concepts       uci.py        UCI engine
rust/             move generation, exchanges and attack graph, parallel over the batch
configs/          the exact settings of the runs above
results/          the numbers and training curves behind every figure
tests/            rules against python-chess, exact resume, equivalence of the fast paths
docs/             architecture · training · negative results
```

## Limitations

- The final network is a single run, and all ablations use a single seed.
- Its playing strength has not been measured.
- Top-1 agreement with Leela is a proxy. It treats an equally good alternative as an error, and it is not playing strength.
- The network trades speed for foresight. Versions close to the final one played at 0.5 to 0.7 times the speed of v5 in our tests, so it has to win back more with better judgement than it gives up in searched nodes. The final version has not been timed against v5 yet.
- The search included here is a readable reference. The faster Rust search used for the Elo matches of v5 lives on the archive branch.

## Acknowledgements

ChessMind learns from the [Leela Chess Zero](https://lczero.org) project's self-play games, published under the Open Database License, and measures itself against its networks. The attention bias builds on [Chessformer](https://arxiv.org/abs/2409.12272). The question of how far chess goes without search was asked before us, at a much larger scale, in [Grandmaster-Level Chess Without Search](https://arxiv.org/abs/2402.04494). Move generation uses [shakmaty](https://github.com/niklasf/shakmaty) and [python-chess](https://github.com/niklasf/python-chess); early versions learned from [Stockfish](https://stockfishchess.org) evaluations.

## Citation

```bibtex
@software{chessmind2026,
  title  = {ChessMind: Learning to Look Ahead in a Single Forward Pass},
  author = {loc-ne},
  year   = {2026},
  url    = {https://github.com/loc-ne/chess-mind}
}
```

Released under the [GPL-3.0](LICENSE) license.
