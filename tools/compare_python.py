"""Checks the C++ engine against the Python project.

Compares, on random positions:
  * the set of legal moves and the board each move produces
  * the eight heuristic features and the final score (all weight files, several turn numbers)
and perft node counts from the three starting layouts.

Usage:
    python tools/compare_python.py [--python-project ../Ai_Term_Project_Abalone] [--positions 300]
"""
import argparse
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EXE = os.path.join(REPO, "build", "abalone.exe" if os.name == "nt" else "abalone")


def to_text(board_dict, turn):
    from board import KEY_LETTER
    cells = sorted(f"{KEY_LETTER[r]}{c + 1}{col}" for (r, c), col in board_dict.items())
    return f"{turn} " + ",".join(cells)


def cell_set(text):
    return frozenset(t for t in text.split(" ", 1)[1].split(",") if t) if " " in text else frozenset()


def move_text(m):
    return f"i {m[1]} {m[2]}" if m[0] == "i" else f"s {m[1]} {m[2]} {m[3]}"


def run(args, stdin_text):
    out = subprocess.run([EXE] + args, input=stdin_text, capture_output=True, text=True, check=True)
    return out.stdout


def random_positions(n, seed):
    from board import Board
    rng = random.Random(seed)
    cells = [(r, c) for r in range(9) for c in range(9) if Board.is_within_board((r, c))]
    positions = []
    for _ in range(n):
        k = rng.randint(10, 28)
        d = {p: rng.choice("wb") for p in rng.sample(cells, k)}
        positions.append((d, rng.choice("wb")))
    return positions


def played_positions(n, seed):
    """Positions reached by random play from the real starting layouts."""
    from board import Board, InitialBoardLayout, OPPOSITE_COLOR
    rng = random.Random(seed)
    layouts = [InitialBoardLayout.STANDARD, InitialBoardLayout.GERMAN_DAISY, InitialBoardLayout.BELGIAN_DAISY]
    out = []
    while len(out) < n:
        b = Board()
        b.init_set_board(rng.choice(layouts))
        for _ in range(rng.randint(1, 60)):
            moves = b.generate_valid_move_notation()
            if not moves:
                break
            b.set_board(b.apply_move(rng.choice(moves)))
            b.set_turn_color(OPPOSITE_COLOR[b.get_turn_color()])
        out.append((dict(b.get_board()), b.get_turn_color()))
    return out


def check_moves(positions):
    from board import Board
    text = "\n".join(to_text(d, t) for d, t in positions) + "\n"
    blocks = run(["moves"], text).split("end\n")
    bad = 0
    total = 0
    for (d, t), block in zip(positions, blocks):
        b = Board()
        b.set_board(dict(d))
        b.set_turn_color(t)
        py = {}
        for m, nb in b.state_space_generation():
            py[move_text(m)] = cell_set(to_text(nb, "w" if t == "b" else "b"))
        cpp = {}
        for line in block.strip().splitlines()[1:]:
            mv, pos = line.split(" | ")
            cpp[mv] = cell_set(pos)
        total += len(py)
        if py != cpp:
            bad += 1
            if bad <= 3:
                print("  MISMATCH", to_text(d, t))
                print("    only python:", sorted(set(py) - set(cpp))[:5])
                print("    only c++:   ", sorted(set(cpp) - set(py))[:5])
                print("    different boards:", [m for m in py if m in cpp and py[m] != cpp[m]][:5])
    return bad, total


def check_eval(positions, weight_files, turns):
    from board import Board
    from jonathan_heuristic import JonathanHeuristic
    worst = 0.0
    for wf in weight_files:
        h = JonathanHeuristic(wf)
        for turn in turns:
            text = "\n".join(to_text(d, t) for d, t in positions) + "\n"
            lines = run(["eval", "--weights", wf, "--turn", str(turn)], text).splitlines()
            for i, (d, t) in enumerate(positions):
                feats = [float(x) for x in lines[2 * i].split()[1:]]
                score = float(lines[2 * i + 1].split()[1])
                py_feats = h.get_features(d)
                py_score = h.calculate(d, turn)
                diff = max([abs(a - b) for a, b in zip(feats, py_feats)] + [abs(score - py_score)])
                worst = max(worst, diff)
    return worst


def py_perft(b, depth):
    from board import OPPOSITE_COLOR
    if depth == 0:
        return 1
    total = 0
    color = b.get_turn_color()
    saved = b.get_board()
    for _, nb in list(b.state_space_generation()):
        b.set_board(nb)
        b.set_turn_color(OPPOSITE_COLOR[color])
        total += py_perft(b, depth - 1)
        b.set_board(saved)
        b.set_turn_color(color)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-project", default=os.path.join(os.path.dirname(REPO), "Ai_Term_Project_Abalone"))
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--perft-depth", type=int, default=3)
    args = ap.parse_args()

    proj = os.path.abspath(args.python_project)
    sys.path.insert(0, proj)
    os.chdir(proj)  # the Python board loads Standard.input etc. from here
    from board import Board, InitialBoardLayout

    ok = True
    rand = random_positions(args.positions, 1)
    played = played_positions(args.positions, 2)

    for label, positions in (("random boards", rand), ("positions from play", played)):
        bad, total = check_moves(positions)
        print(f"moves, {label}: {len(positions)} positions, {total} moves, {bad} positions differ")
        ok &= bad == 0

    weights = [w for w in ("standard_heuristic.json", "belgian_heuristic.json", "german_heuristic.json")
               if os.path.exists(w)]
    worst = check_eval(played[:150] + rand[:150], weights, [1, 20, 80])
    print(f"eval: {len(weights)} weight files x 3 turn numbers, largest difference {worst:.2e}")
    ok &= worst < 1e-9

    for name, layout in (("standard", InitialBoardLayout.STANDARD), ("german", InitialBoardLayout.GERMAN_DAISY),
                         ("belgian", InitialBoardLayout.BELGIAN_DAISY)):
        b = Board()
        b.init_set_board(layout)
        cpp = [int(line.split()[2]) for line in run(["perft", name, str(args.perft_depth)], "").splitlines()]
        t0 = time.time()
        py = [py_perft(b, d) for d in range(1, args.perft_depth + 1)]
        print(f"perft {name}: c++ {cpp}  python {py}  ({time.time() - t0:.1f}s in python)")
        ok &= cpp == py

    print("ALL MATCH" if ok else "DIFFERENCES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
