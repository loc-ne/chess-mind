# Architecture

One forward pass maps a position and its seven predecessors to a policy over 1,858 moves and a win/draw/loss estimate. Sizes below are those of the `base` configuration (184.8M parameters, 182.2M without the training-only heads). Every component can be switched off in [`config.py`](../chessmind/config.py).

## Input

The board is always seen from the side to move. It becomes 72 tokens of width 512:

- **64 squares:** the piece now, plus the pieces and repetition flags of the last seven positions. History is dropped for 15% of training positions, so the network also works from a bare FEN.
- **1 rule token:** castling rights, en passant, history length.
- **7 register tokens** for whatever the network wants to keep that belongs to no square.

A compiled Rust extension delivers the legal moves with 31 exact features each (captures, checks, promotion, static exchange evaluation) and seven bitboards per square: attacks and defences of both sides, x-rays, pins and check rays.

## Trunk

Ten pre-norm transformer layers with 16 heads.

- **Attention bias.** Each head adds four terms to its logits: fixed geometry (rank, file, diagonal, knight distance), a learned 64 x 64 basis, a position-dependent mixture of basis maps in the spirit of Chessformer and smolgen, and the real attack graph of the position.
- **Gates and value residual.** Each head has an input-dependent output gate and mixes in the values of the first layer.
- **Threat circuit.** After layer 5 the network predicts what the opponent would play if we passed. The prediction is fed back to the squares through a gate that starts at zero.

### Typed feed-forward networks

Every token goes through one of ten feed-forward networks, chosen by what stands on the square: empty, own piece by type, opposing piece by type, or register. Routing is given by the rules of chess, so there is no router to train and no load balancing.

During training the tokens of a batch are sorted by type and each expert runs on one contiguous block. During play, fixed-capacity groups keep tensor shapes constant for the compiler. Both paths give the same result to 1e-6, which [`test_model.py`](../tests/test_model.py) checks.

## Looking ahead

Let `V` be the value of the position, `D(a)` the effect of our move, `D(b)` the effect of a reply and `D(a,b)` their interaction. Two-ply minimax asks for

```
score(a) = min over b of  V + D(a) + D(b) + D(a,b)
```

### Reply ladder

[`ladder.py`](../chessmind/ladder.py) evaluates this for **all** our legal moves against the 32 strongest replies.

1. Score every attack and pawn push the opponent has on the current board and keep the best 32.
2. Alternate three times: replies attend to our moves, then our moves attend to the replies.
3. The attention logit from `a` to `b` is `D(b) + D(a,b)`: a low-rank product plus five geometric facts, such as "the reply recaptures on the square I moved to".
4. A reply is masked out when our move captured the piece that would play it or blocks its path. A learned "no reply worth mentioning" is always available.

### Cone

[`cone.py`](../chessmind/cone.py) goes one ply deeper on a narrower tree: 12 moves `A`, 4 replies `B` to each, 3 follow-ups `C` to each reply, which makes 204 nodes per position.

- **Legality by bitboard.** Occupancy after `A` and after `A, B` is updated with 64-bit masks, and each level only proposes moves that are possible on that board.
- **No board copies.** The board is summarised once. For each node only the squares that changed are patched when they are read, which keeps the cost far below evaluating 204 boards.
- **Folding back.** Values travel up with a soft maximum over our follow-ups and a soft minimum over the opponent's replies. Features travel up with attention, siblings compare notes, and the whole exchange runs twice.
- **Supervision from real games.** The moves actually played next teach the proposal scores of `B` and `C`.

### Cone inside the trunk

[`mid_cone.py`](../chessmind/mid_cone.py) runs an 8 x 4 x 2 cone after layer 5 and writes the result back to the source and destination squares of each move. Early in training this module trails, and it overtakes after about 2,500 steps. It gives the second half of the trunk a calculation to think about instead of only a position.

## Exact chess rules

A softmax average is good at finding *which* squares matter and bad at *counting* them: "attacked twice, defended once" needs a sum. [`rules/`](../chessmind/rules) computes 106 concepts in closed form on the GPU, with no parameters and no extra forward pass.

| Group | Examples | Where it enters |
|---|---|---|
| Per square | attackers and defenders by piece type, exchange outcome, overloaded defenders, x-rays, weak colour complexes, safe squares reachable in two moves | input, and again inside the trunk |
| Per move: exchanges | what the move wins, risks, defends, gives up or makes possible | move tokens, ladder, both cones |
| Per move: plans | outposts, prophylaxis, open files, king shield, pawn storms, better squares for the worst piece | move tokens |
| Per move: squeeze | how many safe squares each opposing piece has left | move tokens |
| Per move: king hunt | flight squares, mating nets, batteries, coordination | move tokens |
| Pawns | passed, backward, isolated, doubled, levers, chains; a small separate stream mixes them | trunk |
| Training only | how squeezed each side will be, who will control each square and what the pawn structure will be 8, 16 and 32 plies later | auxiliary heads |

Features are scaled by standard deviations measured on 494,258 moves, stored in [`feature_stats.json`](../chessmind/rules/feature_stats.json). Before that, some were 157 times larger than others and the rare ones were drowned out. Each group enters through a projection that starts at zero.

The same functions describe the *opponent's* replies: flip the board, reuse the code.

## Heads

| Head | Used for |
|---|---|
| Policy | bilinear source-destination score plus a residual from the move tokens |
| Win / draw / loss | value |
| Value per move | initial `Q` for unexplored moves, one-ply consistency |
| Threat map | part of the trunk (see above) |
| Categorical value, soft policy, moves left | training signals |
| Future board, next moves, chess concepts, practice heads | training only, removed for play |

The losses and their schedules are described in [training.md](training.md).
