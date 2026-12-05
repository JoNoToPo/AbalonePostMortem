# Training the NNUE

This trains a small neural network to replace the hand-written evaluation (Jonathan's heuristic) in the
C++ engine. The engine generates the training data by playing itself, PyTorch trains the network, and the
engine loads the result with `--nnue`. Then you play the new engine against the old one to see whether it's
stronger, and repeat.

```
   gendata (engine plays itself, scores positions)  ──►  data/*.bin
   train.py (PyTorch)                                ──►  nets/roundN.bin
   selfplay --nnue nets/roundN.bin  (vs heuristic)   ──►  is it stronger?
   gendata --nnue nets/roundN.bin  (better data)     ──►  next round
```

## The network

```
inputs (per side's point of view)   122  = 61 cells × {my marble, opponent marble}
first layer (shared)                122 → H (default 128), clipped ReLU
   ...computed for both sides, then joined: [side to move, other side] = 2H
second layer                         2H → 32, clipped ReLU
output                               32 → 1  = score for the side to move
```

White's point of view rotates the board 180°, so "my marbles at the bottom" looks the same for both
colours. The first layer is the expensive one, but a move changes at most 5 cells, so the engine updates it
by adding and subtracting a few weight rows instead of recomputing it (the "efficiently updatable" part).

The output is in the same units as the search scores (the heuristic × 1000), so the rest of the search
doesn't change.

## 1. Setup (once)

Build the engine (see the main README) and create a Python environment with PyTorch. A CPU build is
enough: the network is tiny.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch numpy --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

## 2. Generate data

```powershell
mkdir data
build\abalone gendata --weights weights/standard_heuristic.json --depth 4 --games 20000 --out data/round1.bin
```

- **What it does:** plays games of the engine against itself on all three layouts. Each game starts with
  0–8 random moves so the games differ. Every position it searches is written with the search score and,
  once the game ends, the result (win, draw or loss for the side to move).
- **What it skips:** positions where the best move pushes a marble off (the network should learn quiet
  positions; the quiescence search handles captures) and forced wins or losses.
- **Size:** about 100 positions per game, 24 bytes each. 20,000 games ≈ 2 million positions ≈ 50 MB.
- **Speed** on a 16-core laptop with 14 threads: depth 3 ≈ 900 positions/s, depth 4 ≈ 400/s, depth 5 ≈ 110/s.
  So 2 million positions at depth 4 take about 1.5 hours. Deeper is better data but slower; depth 4 is a good
  first round.
- **Stopping and resuming:** it appends to `--out`, so you can stop it (Ctrl+C) and start it again with a
  different `--seed`. A record cut off by Ctrl+C is ignored by the trainer.

Options: `--threads T` (default: cores − 2), `--depth D`, `--games N`, `--random-plies N`,
`--move-limit L` (default 150), `--layout standard|belgian|german|all`, `--starts layout|random`, `--seed S`,
`--minutes M` (stop starting new games after M minutes). `--games` still applies with `--minutes` and
defaults to 1000, so for a time limit alone give a large `--games` too, e.g. `--minutes 95 --games 1000000`.

**Random starts.** `--starts random` begins every game from a random position instead of a layout's start.
Each colour's 14 marbles grow as one or two clusters, like the Belgian Daisy: half the time the two colours
start on opposite sides, and half the time a colour gets a second cluster on the opposite side from its first.
This shows the network shapes that the three fixed layouts never reach. Round 4 used it:

```powershell
build\abalone gendata --nnue nets/round3.bin --depth 4 --starts random --random-plies 4 --minutes 240 --games 1000000 --out data/round4.bin
```

## 3. Train

```powershell
.venv\Scripts\python nnue/train.py data/round1.bin --out nets/round1.bin
```

It prints the loss per epoch and saves the best network (lowest validation loss) as `nets/round1.bin` for
the engine and `nets/round1.pt` for PyTorch. On CPU it's fast: about 1 second per epoch per 140,000
positions, so roughly 15 seconds per epoch for 2 million.

What to look for in the output:

- **`fitted score scale K`**: how search scores map to winning chances. The cross-entropy next to it should
  be clearly below 0.693; if it isn't, the scores don't predict the results and the data is bad.
- **Validation loss** should fall for the first few epochs and then flatten. If it rises while the training
  loss keeps falling, the network is memorising: generate more data or use fewer `--epochs`.
- **`correlation with search score`** at the end: 0.9 or more means the network learned the evaluation well.
- **`symmetry: score spread`** at the end: how much the score of one position changes across its 12
  orientations (see below). Lower is better; 0 would be perfectly symmetric.

**Symmetry augmentation.** The board has 12 symmetries (6 rotations, each with or without a mirror flip),
and a position is exactly as good in any of them. The network doesn't know that by itself, because every
cell has its own weights, and the training data comes from layouts that always face the same way. So by
default the trainer shows each position in a random one of its 12 orientations every time it's used, with
the same score and result. The engine is unchanged. Before this, round 3's scores moved by about 140 on
average between orientations of the same position (typical scores are about 700); a short test run on
200,000 positions brought that from 121 without augmentation to 48 with it. `--no-augment` turns it off.

Options: `--hidden H` (default 128, max 512), `--epochs` (12), `--lr` (0.002), `--batch` (8192),
`--lam` (0.75: how much to trust the search score versus the game result), `--init nets/x.pt` to continue
training an existing network, `--no-augment`.

Check that the engine loads it and that its incremental updates are right:

```powershell
build\abalone nnuecheck --nnue nets/round1.bin
```

## 4. Test it against the heuristic

```powershell
build\abalone selfplay --nnue nets/round1.bin --weights weights/standard_heuristic.json --layout standard --time 0.2 --games 200 --threads 14
```

Engine 1 uses the network; engine 2 uses the heuristic with the `--weights` file. Each layout has its own
tuned weights, so test one layout at a time with its matching weight file (`belgian_heuristic.json` with
`--layout belgian`, and so on); with `--layout all` the heuristic would play every layout with one file. Games come in pairs with the same random opening
and the colours swapped, and it prints the score and an Elo estimate with a 95% interval, e.g.
`engine1 score 61.5%  Elo +81  (95% interval +35 to +130)`. With 200 games the interval is roughly ±50 Elo,
so only clear differences show up; play more games to measure small ones.

`--depth N` instead of `--time` compares at equal depth, which is quicker but ignores that one evaluation
may be slower. `--nnue2` and `--weights2` set engine 2, so you can also play one network against another.

**Round 1 result.** 95 minutes of data at depth 4 (`--minutes 95`, 15,946 games, 1.66 million positions),
then 12 epochs of training (about 2.5 minutes; fitted K = 596, correlation with the search score 0.965).
Against the heuristic with each layout's own weights, 140 games per layout at 0.2 s per move:

| layout | network wins | heuristic wins | draws | score | Elo (95% interval) |
|---|---|---|---|---|---|
| standard | 125 | 8 | 7 | 91.8% | +419 (+340 to +549) |
| belgian | 125 | 14 | 1 | 89.6% | +375 (+297 to +499) |
| german | 126 | 12 | 2 | 90.7% | +396 (+315 to +527) |

The network searches about two-thirds as many positions per second as the heuristic (1.0–1.5M vs 2.0M per
second), and still wins by a wide margin.

## 5. Next rounds

Generate new data with the network, then train on old and new data together, starting from the last network:

```powershell
build\abalone gendata --nnue nets/round1.bin --depth 4 --games 20000 --out data/round2.bin
.venv\Scripts\python nnue/train.py data/round1.bin data/round2.bin --out nets/round2.bin --init nets/round1.pt
build\abalone selfplay --nnue nets/round2.bin --nnue2 nets/round1.bin --layout all --time 0.2 --games 200 --threads 14
```

Keep a round only if it beats the previous one. Two or three rounds is typical; after that, more data and
deeper data (depth 5) matter more than more rounds.

**Round 2 result.** 95 minutes of data at depth 4 with `--nnue nets/round1.bin` (14,550 games, 1.57 million
positions), then 12 epochs on round 1's and round 2's data together (3.2 million positions), starting from
`nets/round1.pt` (correlation with the search score 0.971). Against round 1, 140 games per layout at 0.2 s
per move:

| layout | round 2 wins | round 1 wins | draws | score | Elo (95% interval) |
|---|---|---|---|---|---|
| standard | 127 | 3 | 10 | 94.3% | +487 (+405 to +631) |
| belgian | 126 | 10 | 4 | 91.4% | +411 (+330 to +545) |
| german | 121 | 17 | 2 | 87.1% | +332 (+260 to +439) |

**Round 3 result.** Data at depth 4 with `--nnue nets/round2.bin` (9,831 games, 1.11 million positions), then 12
epochs starting from `nets/round2.pt`. Two versions were trained. The one without round 1's data, which the old
heuristic had scored, was clearly stronger, so from here on leave the oldest data out. Against round 2, 140 games
per layout at 0.2 s per move:

| layout | trained on rounds 2+3 (kept) | trained on rounds 1+2+3 |
|---|---|---|
| standard | +168 (+119 to +225) | +116 (+72 to +164) |
| belgian | +301 (+232 to +398) | +116 (+59 to +180) |
| german | +327 (+256 to +428) | +141 (+84 to +207) |

**Round 4 result.** Data at depth 4 with `--nnue nets/round3.bin --starts random --random-plies 4` (14,000
games, 1.52 million positions in 108 minutes), then 12 epochs with symmetry augmentation starting from
`nets/round3.pt`. Two versions again, and leaving round 1's data out won again: the network trained on rounds
2+3+4 beat the one trained on rounds 1+2+3+4 by +68 Elo (+40 to +96) over 400 games. Against round 3, 140 games
per layout at 0.2 s per move:

| layout | round 4 wins | round 3 wins | draws | score | Elo (95% interval) |
|---|---|---|---|---|---|
| standard | 45 | 8 | 87 | 63.2% | +94 (+60 to +129) |
| belgian | 94 | 42 | 4 | 68.6% | +136 (+78 to +202) |
| german | 95 | 35 | 10 | 71.4% | +159 (+102 to +226) |

Overall +129 Elo (+99 to +160) over 420 games.

Round 4 is the browser game's default network. The rounds 1+2+3+4 version is kept as `nets/round4a.bin`.

## 6. Use the network

Any engine command takes `--nnue`:

```powershell
build\abalone go --nnue nets/round2.bin --time 5 < position.txt
build\abalone bench --nnue nets/round2.bin
```

The browser game loads the networks in `docs/nets/`, and each AI side can use any of them.
To add a newer network, copy it there, add it to `NETS` in `docs/worker.js` with a free slot (raise
`NET_SLOTS` in `src/wasm.cpp` and rebuild with `make web` if none is free), and add an option to the AI
menus in `docs/index.html` and to `ENGINE_NAMES`, `STRENGTH`,
`SCORE_SCALE` and `MARBLE` in `docs/app.js` (`tools/marble_value.py` measures the last one). The Python bridge (`python/cpp_ai.py`) still uses the heuristic.

## Formats

**Training record** (`gendata` output), 24 bytes, little-endian:

| field | type | meaning |
|---|---|---|
| black | u64 | bit i = black marble on cell i |
| white | u64 | bit i = white marble on cell i |
| score | i32 | search score for the side to move (heuristic × 1000) |
| turn | u16 | turn number, 1 = first move |
| stm | u8 | side to move: 0 black, 1 white |
| result | i8 | game result for the side to move: 1 win, 0 draw, −1 loss |

Cells are numbered 0–60 row by row from row I (top) to row A, left to right, the same order as the board
squares in `src/board.h`.

**Network file** (`train.py` output), little-endian: `"ABNN"`, then u32 version (1), inputs (122), H,
second layer size (32), then float32 arrays `W1[122][H]`, `b1[H]`, `W2[32][2H]`, `b2[32]`, `w3[32]`, `b3`.
The output layer is already multiplied by K, so the engine's output is in search units.
