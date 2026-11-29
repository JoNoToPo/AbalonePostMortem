"""Games between the Python project's AIs and the C++ engine, for Elo estimates.

    python tools/tournament.py --project C:/path/to/Ai_Term_Project_Abalone --time 1 \
        --match py-jon:py-gus:40 --match py-jon:cpp-jon:20 --out results.jsonl

Engines:
    py-jon    Python search (ai.AI) with JonathanHeuristic(standard_heuristic.json)
    py-gus    Python search with GusHeuristic (grandMaster.py)
    cpp-jon   C++ engine with weights/standard_heuristic.json
    cpp-gus   C++ engine with --eval gus
    cpp-nnue  C++ engine with nets/round1.bin
    web-gus   Gus as playabalone.com plays it: the website's weight rule, full-width depth 3
              (no quiescence search, no reductions, no time limit)

The Python AIs search with max depth 5 and the time limit, as in game.py. Games come in
pairs with the same random opening (4 random moves) and the colours swapped, and end on
six pushed off, the 3rd repetition (draw), no legal move, or the move limit (more marbles
wins). One JSON line per game is appended to --out.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "abalone.exe" if os.name == "nt" else "abalone")
ROWS = "IHGFEDCBA"


def position_text(board_dict, color):
    return color + " " + ",".join(f"{ROWS[r]}{c + 1}{v}" for (r, c), v in sorted(board_dict.items()))


class CppPlayer:
    def __init__(self, args, time_limit, move_limit):
        self.args = args
        self.time = time_limit
        self.move_limit = move_limit

    def move(self, board, turn, history):
        cmd = [EXE, "go", *self.args, "--time", str(self.time), "--turn", str(turn),
               "--move-limit", str(self.move_limit), "--hash", "32"]
        lines = [position_text(board.get_board(), board.get_turn_color())]
        lines += [position_text(b, c) for b, c in history[:-1]]
        out = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            if line.startswith("bestmove"):
                p = line.split()[1:]
                if p[0] == "i":
                    return ("i", p[1], int(p[2]))
                if p[0] == "s":
                    return ("s", p[1], p[2], int(p[3]))
        return None


class PyPlayer:
    def __init__(self, heuristic, time_limit, move_limit):
        from ai import AI
        self.ai = AI(heuristic, time_limit, move_limit)

    def move(self, board, turn, history):
        from ai import zobrist_hash
        counts = Counter(zobrist_hash(b, c) for b, c in history)
        notation, _ = self.ai.search(board, 5, turn, position_counts=counts)
        return notation


def make_player(name, time_limit, move_limit):
    if name == "py-jon":
        from jonathan_heuristic import JonathanHeuristic
        return PyPlayer(JonathanHeuristic("standard_heuristic.json"), time_limit, move_limit)
    if name == "py-gus":
        from grandMaster import GusHeuristic
        return PyPlayer(GusHeuristic(), time_limit, move_limit)
    args = {"cpp-jon": ["--weights", os.path.join(ROOT, "weights", "standard_heuristic.json")],
            "cpp-gus": ["--eval", "gus"],
            "cpp-nnue": ["--nnue", os.path.join(ROOT, "nets", "round1.bin")],
            "web-gus": ["--eval", "gus-web", "--plain", "--depth", "3"]}[name]
    return CppPlayer(args, 600 if name == "web-gus" else time_limit, move_limit)


def play(task):
    black_name, white_name, seed, time_limit, move_limit, project = task
    os.chdir(project)
    sys.path.insert(0, project)
    from board import Board, InitialBoardLayout

    board = Board()
    board.set_turn_color("b")
    board.init_set_board(InitialBoardLayout.STANDARD)
    random.seed(seed)
    for _ in range(4):
        board.random_move()
        board.set_turn_color("w" if board.get_turn_color() == "b" else "b")
    players = {"b": make_player(black_name, time_limit, move_limit),
               "w": make_player(white_name, time_limit, move_limit)}
    history = [(dict(board.get_board()), board.get_turn_color())]
    winner, reason = None, None
    turn = 1
    while True:
        b, w = board.black_count, board.white_count
        if b <= 8 or w <= 8:
            winner, reason = ("w" if b <= 8 else "b"), "six pushed off"
            break
        if Counter((tuple(sorted(x.items())), c) for x, c in history)[
                (tuple(sorted(board.get_board().items())), board.get_turn_color())] >= 3:
            winner, reason = "draw", "repetition"
            break
        if turn > move_limit:
            winner, reason = ("b" if b > w else "w" if w > b else "draw"), "move limit"
            break
        side = board.get_turn_color()
        move = players[side].move(board, turn, history)
        if move is None or not board.is_valid_move(move):
            winner, reason = ("w" if side == "b" else "b"), "no legal move" if move is None else f"illegal {move}"
            break
        board.set_board(board.apply_move(move))
        board.set_turn_color("w" if side == "b" else "b")
        history.append((dict(board.get_board()), board.get_turn_color()))
        turn += 1
    return {"black": black_name, "white": white_name, "seed": seed, "winner": winner, "reason": reason,
            "moves": turn - 1, "black_left": board.black_count, "white_left": board.white_count}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="the Python project's folder")
    ap.add_argument("--match", action="append", required=True, help="a:b:games")
    ap.add_argument("--time", type=float, default=1.0)
    ap.add_argument("--move-limit", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tasks = []
    for k, m in enumerate(a.match):
        x, y, n = m.split(":")
        for g in range(int(n)):
            seed = a.seed * 100003 + k * 1000 + g // 2  # both games of a pair share the opening
            black, white = (x, y) if g % 2 == 0 else (y, x)
            tasks.append((black, white, seed, a.time, a.move_limit, os.path.abspath(a.project)))
    with mp.Pool(a.workers) as pool, open(a.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(pool.imap_unordered(play, tasks), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{i}/{len(tasks)} {r['black']} (b) vs {r['white']} (w): {r['winner']} by {r['reason']} "
                  f"after {r['moves']} moves", flush=True)


if __name__ == "__main__":
    main()
