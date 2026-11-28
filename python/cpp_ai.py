"""Drop-in replacement for the Python project's ai.AI that runs the C++ engine.

    import sys; sys.path.insert(0, r"C:\\path\\to\\AbalonePostMortem\\python")
    from cpp_ai import CppAI
    ai = CppAI("standard_heuristic.json", time_limit=5, move_limit=80)
    notation, new_board = ai.search(board, 5, turn)

search() has the same signature and return value as ai.AI.search, so it can be
plugged into game.py's Player(ai=...). When a time limit is set, the engine
searches as deep as the time allows and ignores max_depth (otherwise game.py's
fixed depth of 5 would throw away most of the speedup).

The engine runs as a short-lived process per move. It is told every position this
object has seen (the ones it was asked to move from and the ones its moves
produced), which covers the whole game, so it can apply the 3-fold repetition rule.
"""
import os
import subprocess

_ROWS = "IHGFEDCBA"  # row index 0 is I, 8 is A (same as board.py's KEY_LETTER)
_DEFAULT_EXE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build",
                            "abalone.exe" if os.name == "nt" else "abalone")


def position_text(board_dict, turn_color):
    cells = ",".join(f"{_ROWS[r]}{c + 1}{color}" for (r, c), color in sorted(board_dict.items()))
    return f"{turn_color} {cells}"


def parse_move(text):
    parts = text.split()
    if parts[0] == "i":
        return "i", parts[1], int(parts[2])
    if parts[0] == "s":
        return "s", parts[1], parts[2], int(parts[3])
    return None


class CppAI:
    def __init__(self, weights_file, time_limit=None, move_limit=None, depth=None, exe=None, hash_mb=64):
        self._weights = os.path.abspath(weights_file)
        self._time_limit = time_limit
        self._move_limit = move_limit
        self._depth = depth
        self._exe = exe or _DEFAULT_EXE
        self._hash_mb = hash_mb
        self._heuristic = None  # game.py checks this attribute's type for its timing printout
        self._seen = []
        self.last_info = ""

    def reset(self):
        """Forget the game history (call between games if the object is reused)."""
        self._seen = []

    def search(self, brd, max_depth, turn, trans_table=None, position_counts=None):
        current = position_text(brd.get_board(), brd.get_turn_color())
        self._seen.append(current)

        args = [self._exe, "go", "--weights", self._weights, "--turn", str(turn), "--hash", str(self._hash_mb)]
        if isinstance(self._time_limit, (int, float)) and self._time_limit > 0:
            args += ["--time", str(self._time_limit)]
            if self._depth:
                args += ["--depth", str(self._depth)]
        else:
            args += ["--depth", str(self._depth or max_depth)]
        if isinstance(self._move_limit, (int, float)):
            args += ["--move-limit", str(int(self._move_limit))]

        stdin = "\n".join([current] + self._seen[:-1]) + "\n"
        out = subprocess.run(args, input=stdin, capture_output=True, text=True, check=True).stdout
        notation = None
        for line in out.splitlines():
            if line.startswith("info"):
                self.last_info = line
            elif line.startswith("bestmove"):
                notation = parse_move(line[len("bestmove "):])
        if notation is None:
            return None, None

        new_board = brd.apply_move(notation)
        next_color = "w" if brd.get_turn_color() == "b" else "b"
        self._seen.append(position_text(new_board, next_color))
        return notation, new_board
