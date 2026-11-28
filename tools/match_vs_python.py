"""Plays the C++ engine against the Python project's AI, same weights and same time per move.

Usage:
    python tools/match_vs_python.py <standard|german|belgian> [--time 1] [--games 2] [--move-limit 80]
        [--python-project ../Ai_Term_Project_Abalone]
"""
import argparse
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
from cpp_ai import CppAI  # noqa: E402

WEIGHTS = {"standard": "standard_heuristic.json", "german": "german_heuristic.json",
           "belgian": "belgian_heuristic.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", choices=WEIGHTS)
    ap.add_argument("--time", type=float, default=1.0)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--move-limit", type=int, default=80)
    ap.add_argument("--python-project", default=os.path.join(os.path.dirname(REPO), "Ai_Term_Project_Abalone"))
    args = ap.parse_args()

    proj = os.path.abspath(args.python_project)
    sys.path.insert(0, proj)
    os.chdir(proj)
    from ai import AI, zobrist_hash
    from board import Board, InitialBoardLayout, OPPOSITE_COLOR
    from jonathan_heuristic import JonathanHeuristic

    layouts = {"standard": InitialBoardLayout.STANDARD, "german": InitialBoardLayout.GERMAN_DAISY,
               "belgian": InitialBoardLayout.BELGIAN_DAISY}
    wfile = os.path.join(REPO, "weights", WEIGHTS[args.layout])
    score = Counter()
    for g in range(args.games):
        cpp_color = "b" if g % 2 == 0 else "w"
        cpp = CppAI(wfile, time_limit=args.time, move_limit=args.move_limit)
        py = AI(JonathanHeuristic(wfile), args.time, args.move_limit)
        b = Board()
        b.init_set_board(layouts[args.layout])
        history = [(dict(b.get_board()), b.get_turn_color())]
        depths = {"cpp": [], "py": []}
        result = "move limit"
        turn = 1
        t0 = time.time()
        while True:
            w, bl = b.white_count, b.black_count
            if w <= 8 or bl <= 8:
                result = "six pushed off"
                break
            if turn > args.move_limit:
                break
            counts = Counter(zobrist_hash(x, c) for x, c in history)
            if counts[zobrist_hash(b.get_board(), b.get_turn_color())] >= 3:
                result = "repetition"
                break
            if b.get_turn_color() == cpp_color:
                mv, nb = cpp.search(b, 64, turn)
                depths["cpp"].append(int(cpp.last_info.split()[2]) if cpp.last_info else 0)
            else:
                mv, nb = py.search(b, 64, turn, position_counts=counts)
            if mv is None:
                result = "no moves"
                break
            b.set_board(nb)
            b.set_turn_color(OPPOSITE_COLOR[b.get_turn_color()])
            history.append((dict(b.get_board()), b.get_turn_color()))
            turn += 1
        w, bl = b.white_count, b.black_count
        cpp_left, py_left = (bl, w) if cpp_color == "b" else (w, bl)
        winner = "draw" if result == "repetition" or cpp_left == py_left else ("cpp" if cpp_left > py_left else "python")
        score[winner] += 1
        avg = sum(depths["cpp"]) / max(1, len(depths["cpp"]))
        print(f"{args.layout} game {g + 1}: c++ plays {'black' if cpp_color == 'b' else 'white'}, {result} after "
              f"{turn - 1} moves, marbles c++ {cpp_left} python {py_left} -> {winner}  "
              f"(c++ avg depth {avg:.1f}, {time.time() - t0:.0f}s)", flush=True)
    print(f"RESULT {args.layout}: c++ {score['cpp']}  python {score['python']}  draws {score['draw']}", flush=True)


if __name__ == "__main__":
    main()
