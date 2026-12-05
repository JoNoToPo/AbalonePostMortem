# Abalone post-mortem: C++ bitboard engine

A C++ rewrite of the AI from the [Abalone term project](https://github.com/JoNoToPo/Ai_Term_Project_Abalone).
It uses the same rules, the same move notation and the same heuristic (Jonathan's, with the per-map weight
files), but stores the board as bitboards and searches about 600 times faster.

## Play in the browser

**[Play it here](https://jonotopo.github.io/AbalonePostMortem/)**, or run it locally as described below.

`docs/` is a static web page that runs the engine in the browser, compiled to WebAssembly. Nothing runs on a
server. Click 1 to 3 of your marbles in a line, then click one of the arrows that appear around them. Hovering
an arrow previews the move. Right-click or press Escape to clear the selection.

- **Options:** standard, Belgian Daisy and German Daisy layouts; play as black, white or both sides; AI time
  per move; move limit; undo.
- **Dark mode:** follows the system setting until you choose with the button at the top of the panel.
- **Last move:** every marble it moved has a ring and an arrow, pushed marbles included. Dashed circles mark the
  cells it left empty, and a marble pushed off the board is shown just outside the edge.
- **Typed moves:** type or paste a move in the engine's notation (`i C3 1`, `s C3 C5 11`) under the board to play
  another AI against this one. The reply is shown there in the same notation.
- **AI:** each AI side uses a trained neural network (round 4, the default, or the earlier rounds 1 to 3, all in
  `docs/nets/`) or the hand-written heuristic. If a network file can't be loaded, that
  choice falls back to the heuristic.
- **Evaluation:** a bar beside the board and a graph of the game show who is winning, as judged by the AI that
  is playing (the stronger one in an exhibition match, round 4 when two people play). The number is in
  marbles: +1 means black is as much better as having one more marble, all else being equal; −1 means white is.
  The bar's fill is the chance of winning. Each position gets a 0.3 s search in a separate worker, so it
  doesn't slow the game.
- **Exhibition match:** choose "Neither" under "You play" and pick an engine for each side, e.g. round 4
  against round 3, then watch them play. Pause and Resume stop and restart the match between moves.
- **Rules:** same as the engine: six pushed off wins, the move limit, and a draw on the 3rd repetition.
- **Speed:** the AI runs in a Web Worker, so the page stays responsive while it thinks. In Node on the test
  machine the WebAssembly build searched about 1.5 million positions/s, roughly 75–100% of the native build
  (whose timings were noisy at the time).

**Run it locally.** Browsers won't load WebAssembly from a `file://` page, so serve the folder:

```sh
python -m http.server 8000 --directory docs     # then open http://localhost:8000
```

**Host it.** On GitHub: Settings → Pages → Deploy from a branch → `main`, folder `/docs`.

**Rebuild the engine** (`docs/engine.js` and `docs/engine.wasm`) after changing `src/`. Needs
[Emscripten](https://emscripten.org/docs/getting_started/downloads.html):

```sh
source /path/to/emsdk/emsdk_env.sh   # PowerShell: /path/to/emsdk/emsdk_env.ps1
make web                             # Windows: mingw32-make web
```

`docs/weights/` holds copies of the weight files; copy them again if `weights/` changes.

## Progress

![Elo of each version of the AI over time](docs/elo.svg)

Ratings come from games on the standard layout at about 1 second per move, with Grandmaster Gus (level 8) on
[playabalone.com](https://www.playabalone.com/en/play/computer.html) set to 700. To add a version, play it
against earlier ones with `tools/tournament.py --out elo/games.jsonl`, add it to `elo/versions.json`, and run
`python tools/elo_chart.py`.

More thinking time adds little on this layout: at 10 seconds per move, round 3 won 5, drew 32 and lost none against
itself at 1 second (about +47 Elo, 95% interval +9 to +86).

## Results

All numbers are from one Windows machine (g++ 14.2, `-O3 -march=native`).

| | Python (`ai.py`) | C++ (this repo) |
|---|---|---|
| Search speed | ~6,000 positions/s | ~3.7 million positions/s |
| Depth reached in 5 s, standard opening | 4 | 9 |
| Move generation (perft, standard, depth 5) | — | 283 million leaf positions in 1.0 s |

**C++ against Python, same weights, 1 second per move, 80-move limit:**

| Map | C++ wins | Python wins | How the games ended |
|---|---|---|---|
| Standard | 2 | 0 | six pushed off (55 and 74 moves) |
| Belgian Daisy | 2 | 0 | six pushed off (60 and 65 moves) |
| German Daisy | 2 | 0 | six pushed off (53 and 56 moves) |

The C++ engine averaged depth 6.5–7.2 per move in those games. Six games is a small sample, but every one
was decided by pushing off six marbles rather than on the move limit.

## Correctness

`tools/compare_python.py` checks the engine against the Python project:

- **Moves:** the legal moves and the board each one produces, on 300 random boards and 300 positions
  reached by random play from the three layouts (about 34,000 moves). No differences.
- **Perft** from all three layouts to depth 3: identical node counts
  (standard 44 / 1,936 / 98,912; German 80 / 6,244 / 493,480; Belgian 52 / 2,692 / 149,322).
- **Evaluation:** the eight features and the final score for all three weight files at turns 1, 20 and 80.
  Largest difference 5e-13.

The Python side of the comparison is `board.state_space_generation` and `JonathanHeuristic` from the
`search-fixes` branch of the term project, which includes the move-generation and phase-selection fixes.

## Build

Needs a C++20 compiler with 128-bit integers (g++ or clang++).

```sh
mingw32-make        # Windows with MSYS2
make                # Linux / macOS
```

This produces `build/abalone.exe` (or `build/abalone`).

## Usage

Positions use the Python project's format: side to move, then the marbles, e.g.
`b I5w,I6w,I7w,...,C5b`. The two-line `.input` format also works.

```sh
# Best move for a position; extra stdin lines are earlier game positions (for repetition).
echo "b I5w,I6w,..." | build/abalone go --weights weights/standard_heuristic.json --time 5 --turn 1 --move-limit 80

build/abalone perft standard 5
build/abalone bench --weights weights/standard_heuristic.json --time 5
build/abalone selfplay --weights weights/belgian_heuristic.json --layout belgian --time 1 --games 4 --threads 4
# Grandmaster Gus (grandMaster.py, ported to C++) as engine 2, against the neural network
build/abalone selfplay --nnue docs/nets/round3.bin --eval2 gus --layout standard --time 1 --games 2 --threads 2
build/abalone gendata --weights weights/standard_heuristic.json --depth 4 --games 100 --out data/test.bin
echo "b I5w,..." | build/abalone moves                                  # legal moves
echo "b I5w,..." | build/abalone eval --weights weights/german_heuristic.json --turn 20
```

### Using it from the Python game

`python/cpp_ai.py` has a `CppAI` class with the same `search(board, max_depth, turn, ...)` signature as
`ai.AI`, so it can be passed to `Player(ai=...)` in `game.py`:

```python
import sys; sys.path.insert(0, r"C:\path\to\AbalonePostMortem\python")
from cpp_ai import CppAI
ai = CppAI("weights/standard_heuristic.json", time_limit=5, move_limit=80)
```

With a time limit it searches as deep as the time allows and ignores `max_depth`. It passes every position
it has seen to the engine, so the 3-fold repetition rule works.

`tools/match_vs_python.py <standard|german|belgian>` plays it against the Python AI.

## How it works

**Board.** The 61 cells sit inside a padded 11×11 grid with one ring of off-board cells, one 128-bit integer
per colour. Row and column are the Python project's axial coordinates, so square = `(r+1)*11 + (c+1)`. Every
hex direction is a fixed shift (±1, ±10, ±11), and a marble pushed into the padding ring is off the board.

**Move generation** works on whole bitboards at once. For each direction, `own & shift(own, d)` marks the
front of every 2-marble line, and one more AND gives 3-marble lines. Shifting those fronts one step and
masking with the empty, opponent and off-board sets gives every inline move and push. Sidesteps use the same
trick along the three axes. Making a move is a few XORs: an inline move only removes the back marble and adds
one in front.

**Search.** Iterative deepening negamax with alpha-beta, principal-variation search, a transposition table
keyed by board, side to move and turn number, move ordering (table move, captures, pushes, two killer moves,
history), late-move reductions, and a capture-only quiescence search. It applies the game's move limit and
scores a 3rd repetition as a draw, so it avoids repeating when ahead and seeks a repetition when behind.

**Evaluation** is a line-for-line port of `jonathan_heuristic.py`: material, captures, centre distance,
cohesion, push threats and edge marbles, with start, mid and end-game weights.

## NNUE evaluation

The engine can evaluate with a small neural network (NNUE, as in Stockfish) instead of the hand-written
heuristic. The engine generates its own training data by self-play, a PyTorch script trains the network, and
any engine command takes `--nnue net.bin`. **[nnue/README.md](nnue/README.md) has the step-by-step
instructions.**

- **Network:** 122 inputs (61 cells × my marble / opponent marble) → 128 → 32 → 1. The first layer is updated
  incrementally as moves are made: a move changes at most 5 cells.
- **Speed:** about two-thirds of the heuristic's positions per second (1.0–1.5M vs 2.0M).
- **Results:** four rounds of training so far, each clearly stronger than the one before. On the standard layout at
  0.2 s per move, round 1 beat the heuristic by 419 Elo, round 2 beat round 1 by 487, round 3 beat round 2 by 168
  and round 4 beat round 3 by 94 (+129 over all three layouts).
- **Checks:** the C++ output matches PyTorch to within 0.001, and `abalone nnuecheck` confirms the incremental
  updates match full recomputation.
- **Random starts:** `gendata --starts random` plays from random Belgian-Daisy-style positions (clusters of
  each colour, sometimes split across opposite sides) so the network sees more than the three layouts.
- **Symmetry:** the trainer shows each position in a random one of the board's 12 rotations and reflections,
  so the network learns that they're all worth the same.

The trained networks are in `docs/nets/`, and the browser game uses them; the Python bridge still uses the heuristic.

## Layout

```
src/board.*     bitboards, move generation, notation, positions
src/eval.*      Jonathan heuristic port and weight loading
src/gus.*       Grandmaster Gus heuristic port (--eval gus)
src/nnue.*      NNUE network: loading, incremental updates, forward pass
src/search.*    alpha-beta search
src/main.cpp    command-line interface
src/wasm.cpp    WebAssembly entry points for the browser game
docs/           the browser game (index.html, app.js, worker.js, built engine.js/.wasm) and the Elo chart
docs/nets/      the trained networks, rounds 1 to 4
elo/            rating games and the versions on the Elo chart
python/cpp_ai.py           drop-in AI for the Python game
tools/compare_python.py    correctness checks against the Python project
tools/match_vs_python.py   C++ vs Python games
tools/tournament.py        rating games between any of the AIs
tools/elo.py               Elo ratings from those games
tools/elo_chart.py         draws the Elo chart
tools/marble_value.py      what one marble is worth to each evaluation
tools/py_server.py         runs the original Python AI for tournament.py
tools/mbw_server.py        runs newmbewb/abalone-ai for tournament.py
nnue/train.py   PyTorch trainer for the NNUE (instructions in nnue/README.md)
weights/        the three per-map weight files from the term project
```
