# Abalone post-mortem: C++ bitboard engine

A C++ rewrite of the AI from the [Abalone term project](https://github.com/JoNoToPo/Ai_Term_Project_Abalone).
It uses the same rules, the same move notation and the same heuristic (Jonathan's, with the per-map weight
files), but stores the board as bitboards and searches about 600 times faster.

## Play in the browser

`docs/` is a static web page that runs the engine in the browser, compiled to WebAssembly. Nothing runs on a
server. Click 1 to 3 of your marbles in a line, then click one of the arrows that appear around them. Hovering
an arrow previews the move. Right-click or press Escape to clear the selection.

- **Options:** standard, Belgian Daisy and German Daisy layouts; play as black, white, both sides or watch AI
  vs AI; AI time per move; move limit; undo.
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
build/abalone selfplay --weights weights/belgian_heuristic.json --layout belgian --time 1 --games 4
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

## Would an NNUE evaluation be better?

Probably much better, but most of the work is in training, not inference.

The current evaluation is a weighted sum of 8 hand-made features. Even well tuned, it can't express things
like "this group is about to be pushed off in two moves" unless someone writes a feature for it. An NNUE
(efficiently updatable neural network, as in Stockfish) learns those patterns from data.

Abalone suits NNUE well:

- **Small input.** 61 cells × 2 colours = 122 on/off inputs (or 244 with one set per side to move).
  Chess NNUE uses about 40,000.
- **Cheap updates.** A move changes at most 5 cells, so the first layer can be updated by adding or
  subtracting a few weight columns instead of being recomputed. That's the "efficiently updatable" part.
- **Speed.** A 122→256→32→1 network costs roughly the same as the current evaluation per position once
  updates are incremental, so search depth would stay about the same.

What it would take:

1. **Data.** Several million positions, each labelled with this engine's search score at a fixed depth, the
   final game result, or a blend. Self-play with this engine can produce that overnight.
2. **Training.** A small PyTorch script, then export the weights quantized to 16-bit integers.
3. **Inference.** An accumulator kept per search ply, updated in `make_move`, plus a forward pass in the
   evaluation.
4. **Testing.** A few hundred games against the current engine at equal time to measure the gain.

The engine is set up for this: the evaluation is one function, and `selfplay` already plays engine-vs-engine
games.

## Layout

```
src/board.*     bitboards, move generation, notation, positions
src/eval.*      Jonathan heuristic port and weight loading
src/search.*    alpha-beta search
src/main.cpp    command-line interface
src/wasm.cpp    WebAssembly entry points for the browser game
docs/           the browser game (index.html, app.js, worker.js, built engine.js/.wasm)
python/cpp_ai.py           drop-in AI for the Python game
tools/compare_python.py    correctness checks against the Python project
tools/match_vs_python.py   C++ vs Python games
weights/        the three per-map weight files from the term project
```
