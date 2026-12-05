"""What one marble is worth to each evaluation, in search units (MARBLE in docs/app.js).

    .venv/Scripts/python tools/marble_value.py data/round2.bin

Takes positions with equal marble counts that each evaluation scores as roughly level, removes
one marble, and reports how much the score changes against the side that lost it. "any" removes
every marble in turn; "edge" only those on the edge, which are the ones that get pushed off.
"""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "abalone.exe" if os.name == "nt" else "abalone")
ROWS = "IHGFEDCBA"
CELLS = [(r, c) for r in range(9) for c in range(9) if 4 <= r + c <= 12]
NAMES = [f"{ROWS[r]}{c + 1}" for r, c in CELLS]
EDGE = {i for i, (r, c) in enumerate(CELLS) if max(abs(r - 4), abs(c - 4), abs(r + c - 8)) == 4}
DTYPE = np.dtype([("b", "<u8"), ("w", "<u8"), ("score", "<i4"), ("turn", "<u2"), ("stm", "u1"), ("res", "i1")])
ENGINES = {f"heuristic ({n})": ["--weights", os.path.join(ROOT, "weights", f"{n}_heuristic.json")]
           for n in ("standard", "belgian", "german")}
ENGINES.update({n: ["--nnue", os.path.join(ROOT, "nets", f"{n}.bin")] for n in ("round1", "round2", "round3", "round4")})


def evaluate(args, positions):
    """Scores from black's point of view. positions: (black cells, white cells, side to move)."""
    text = "\n".join(s + " " + ",".join([NAMES[i] + "b" for i in b] + [NAMES[i] + "w" for i in w])
                     for b, w, s in positions)
    out = subprocess.run([EXE, "eval", *args], input=text + "\n", capture_output=True, text=True, check=True).stdout
    if "--nnue" in args:
        v = [float(line.split()[1]) for line in out.splitlines() if line.startswith("nnue")]
        v = [x if p[2] == "b" else -x for x, p in zip(v, positions)]  # printed for the side to move
    else:
        v = [-1000 * float(line.split()[1]) for line in out.splitlines() if line.startswith("score")]  # white's view
    assert len(v) == len(positions)
    return np.array(v)


def main():
    raw = open(sys.argv[1], "rb").read()
    data = np.frombuffer(raw[:len(raw) // 24 * 24], DTYPE)
    rng = np.random.default_rng(1)
    base = []
    for d in data[rng.choice(len(data), 12000, replace=False)]:
        b = [i for i in range(61) if int(d["b"]) >> i & 1]
        w = [i for i in range(61) if int(d["w"]) >> i & 1]
        if len(b) == len(w):
            base.append((b, w, "w" if d["stm"] else "b"))
    for name, args in ENGINES.items():
        level = [p for p, v in zip(base, evaluate(args, base)) if abs(v) < 250][:1500]
        start = evaluate(args, level)
        changed, owner, edge = [], [], []
        for k, (b, w, s) in enumerate(level):
            for i in b:
                changed.append(([x for x in b if x != i], w, s)), owner.append((k, -1)), edge.append(i in EDGE)
            for i in w:
                changed.append((b, [x for x in w if x != i], s)), owner.append((k, 1)), edge.append(i in EDGE)
        new = evaluate(args, changed)
        gain = np.array([(v - start[k]) * sign for v, (k, sign) in zip(new, owner)])
        edge = np.array(edge)
        print(f"{name:21s} {len(level):5d} positions   any: mean {gain.mean():6.0f} median {np.median(gain):6.0f}"
              f"   edge: mean {gain[edge].mean():6.0f} median {np.median(gain[edge]):6.0f}")


if __name__ == "__main__":
    main()
