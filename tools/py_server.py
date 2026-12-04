"""Runs the Python project's original AI (April 2026, before the search fixes) as a move server
for tournament.py. It needs its own process because its modules share names with the current ones.

    git -C Ai_Term_Project_Abalone archive 95197bd | tar -x -C april
    python tools/py_server.py april 1.0

Reads one JSON line per move, {"board": [[r, c, "b"|"w"], ...], "turn": "b"|"w", "number": 12}, and
answers with the move notation. Searches as that version's game.py did: max depth 5, time limit.
"""
import json
import os
import sys


def main():
    os.chdir(sys.argv[1])
    sys.path.insert(0, os.getcwd())
    from ai import AI
    from board import Board
    from jonathan_heuristic import JonathanHeuristic

    ai = AI(JonathanHeuristic("standard_heuristic.json"), float(sys.argv[2]))
    print("ready", flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        board = Board()
        board.set_board({(r, c): v for r, c, v in req["board"]})
        board.set_turn_color(req["turn"])
        notation, _ = ai.search(board, 5, req["number"])
        print(json.dumps(notation), flush=True)


if __name__ == "__main__":
    main()
