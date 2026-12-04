"""Games between the Python project's AIs and the C++ engine, for Elo estimates.

    python tools/tournament.py --project C:/path/to/Ai_Term_Project_Abalone --time 1 \
        --match py-jon:py-gus:40 --match py-jon:cpp-jon:20 --out results.jsonl

Engines:
    py-jon    Python search (ai.AI) with JonathanHeuristic(standard_heuristic.json)
    py-gus    Python search with GusHeuristic (grandMaster.py)
    cpp-jon   C++ engine with weights/standard_heuristic.json
    cpp-gus   C++ engine with --eval gus
    cpp-nnue  C++ engine with nets/round1.bin
    cpp-nnue2 C++ engine with nets/round2.bin (and so on for later rounds: cpp-nnue3, ...)
    py-april  the Python project's original AI, before the search fixes (needs --april, see
              tools/py_server.py)
    web-gus   playabalone.com level 8 (Grandmaster Gus): the website's evaluation, full-width
              depth 3 (no quiescence search, no reductions, no time limit)
    web5      playabalone.com level 5 (Brainy Blair): its evaluation, depth 1
    web1      playabalone.com level 1 (Rookie Riley): its evaluation, depth 1, and a random move
              15% of the time
    mbw       newmbewb/abalone-ai Generation 2: MCTS with a policy and value network, width 3,
              --mbw-rounds evaluations per move (no time limit; needs --mbw-repo and a
              --mbw-python with TensorFlow and tf_keras, see tools/mbw_server.py)

Add @seconds to give a player its own time per move, e.g. cpp-nnue3@10.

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
        for attempt in range(2):  # one retry if the engine crashes, reported on stderr
            proc = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True)
            if proc.returncode == 0:
                break
            print(f"engine exited with {proc.returncode} (attempt {attempt + 1}): {' '.join(cmd)}\n"
                  f"{lines[0]}", file=sys.stderr, flush=True)
        proc.check_returncode()
        out = proc.stdout
        for line in out.splitlines():
            if line.startswith("bestmove"):
                p = line.split()[1:]
                if p[0] == "i":
                    return ("i", p[1], int(p[2]))
                if p[0] == "s":
                    return ("s", p[1], p[2], int(p[3]))
        return None


class MbwPlayer:
    def __init__(self):
        cmd = [os.environ["MBW_PYTHON"], "-I", os.path.join(ROOT, "tools", "mbw_server.py"),
               "--repo", os.environ["MBW_REPO"], "--rounds", os.environ.get("MBW_ROUNDS", "3000")]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.proc.stdout.readline().strip() == "ready"

    def move(self, board, turn, history):
        req = {"board": [[r, c, v] for (r, c), v in board.get_board().items()], "turn": board.get_turn_color()}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        after = {(r, c): v for r, c, v in json.loads(self.proc.stdout.readline())["board"]}
        for m in board.generate_valid_move_notation():  # the move of ours that gives the same board
            if board.apply_move(m) == after:
                return m
        return None

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


class AprilPlayer:
    def __init__(self, time_limit):
        cmd = [sys.executable, os.path.join(ROOT, "tools", "py_server.py"), os.environ["APRIL"], str(time_limit)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.proc.stdout.readline().strip() == "ready"

    def move(self, board, turn, history):
        req = {"board": [[r, c, v] for (r, c), v in board.get_board().items()], "turn": board.get_turn_color(),
               "number": turn}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        m = json.loads(self.proc.stdout.readline())
        return tuple(m) if m else None

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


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
    if "@" in name:
        name, time_limit = name.split("@")[0], float(name.split("@")[1])
    if name == "py-jon":
        from jonathan_heuristic import JonathanHeuristic
        return PyPlayer(JonathanHeuristic("standard_heuristic.json"), time_limit, move_limit)
    if name == "py-gus":
        from grandMaster import GusHeuristic
        return PyPlayer(GusHeuristic(), time_limit, move_limit)
    if name == "mbw":
        return MbwPlayer()
    if name == "py-april":
        return AprilPlayer(time_limit)
    if name.startswith("cpp-nnue"):
        net = os.path.join(ROOT, "nets", f"round{name[len('cpp-nnue'):] or 1}.bin")
        return CppPlayer(["--nnue", net], time_limit, move_limit)
    args = {"cpp-jon": ["--weights", os.path.join(ROOT, "weights", "standard_heuristic.json")],
            "cpp-gus": ["--eval", "gus"],
            "web-gus": ["--eval", "web8", "--plain", "--depth", "3"],
            "web5": ["--eval", "web5", "--plain", "--depth", "1"],
            "web1": ["--eval", "web1", "--plain", "--depth", "1", "--random-move", "0.15"]}[name]
    return CppPlayer(args, 600 if name.startswith("web") else time_limit, move_limit)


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
    for p in players.values():
        if hasattr(p, "close"):
            p.close()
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
    ap.add_argument("--mbw-repo", help="a checkout of newmbewb/abalone-ai")
    ap.add_argument("--mbw-python", help="a Python with tensorflow and tf_keras")
    ap.add_argument("--mbw-rounds", type=int, default=3000)
    ap.add_argument("--april", help="the Python project's files as of April 2026")
    a = ap.parse_args()
    if a.april:
        os.environ["APRIL"] = os.path.abspath(a.april)
    if a.mbw_repo:
        os.environ.update(MBW_REPO=os.path.abspath(a.mbw_repo), MBW_PYTHON=a.mbw_python or sys.executable,
                          MBW_ROUNDS=str(a.mbw_rounds))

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
