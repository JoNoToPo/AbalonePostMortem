"""Elo ratings from tournament.py results (maximum likelihood, bootstrap 95% intervals).

    python tools/elo.py data/elo_games.jsonl --anchor py-jon
    python tools/elo.py data/a.jsonl data/b.jsonl --anchor web-gus --anchor-elo 700 --exclude old-name

Each pairing also gets one virtual draw, so a 100% score gives a large but finite gap
instead of an infinite one. Ratings are relative to --anchor, which is rated --anchor-elo (0).
"""
import argparse
import json
import math
import random
from collections import defaultdict


def fit(games, players, anchor, iters=3000, lr=20.0):
    r = {p: 0.0 for p in players}
    pairs = defaultdict(lambda: [0.0, 0])  # (a, b) -> [a's score, games]
    for a, b, s in games:
        pairs[(a, b)][0] += s
        pairs[(a, b)][1] += 1
    for (a, b) in list(pairs):  # one virtual draw per pairing
        pairs[(a, b)][0] += 0.5
        pairs[(a, b)][1] += 1
    for _ in range(iters):
        grad = {p: 0.0 for p in players}
        for (a, b), (s, n) in pairs.items():
            e = 1 / (1 + 10 ** ((r[b] - r[a]) / 400))
            grad[a] += s - n * e
            grad[b] -= s - n * e
        for p in players:
            r[p] += lr * grad[p] / max(1, sum(n for (x, y), (_, n) in pairs.items() if p in (x, y))) * 4
        shift = r[anchor]
        for p in players:
            r[p] -= shift
    return r


def load(paths, exclude=()):
    """[(black, white, black's score)] from tournament.py result files."""
    games = []
    for path in paths:
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            g = json.loads(line)
            if g["black"] in exclude or g["white"] in exclude:
                continue
            games.append((g["black"], g["white"], {"b": 1.0, "w": 0.0, "draw": 0.5}[g["winner"]]))
    return games


def rate(games, anchor, anchor_elo=0, boot=300):
    """{player: (Elo, low, high)} with bootstrap 95% intervals."""
    players = sorted({p for g in games for p in g[:2]})
    r = fit(games, players, anchor)
    rng = random.Random(1)
    boots = defaultdict(list)
    for _ in range(boot):
        rb = fit([games[rng.randrange(len(games))] for _ in games], players, anchor, iters=1500)
        for p in players:
            boots[p].append(rb[p])
    out = {}
    for p in players:
        b = sorted(boots[p])
        out[p] = tuple(x + anchor_elo for x in (r[p], b[int(0.025 * boot)], b[int(0.975 * boot) - 1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--anchor", default="py-jon")
    ap.add_argument("--anchor-elo", type=float, default=0)
    ap.add_argument("--exclude", action="append", default=[], help="leave out games with this player")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()

    games = load(a.results, a.exclude)
    table = defaultdict(lambda: [0, 0, 0])  # (a, b) sorted -> a wins, b wins, draws
    for b, w, s in games:
        x, y = sorted((b, w))
        sx = s if x == b else 1 - s
        table[(x, y)][0 if sx == 1 else 1 if sx == 0 else 2] += 1
    print("results (first player's wins - losses - draws):")
    for (x, y), (wx, wy, d) in sorted(table.items()):
        print(f"  {x:9s} vs {y:9s}  {wx:3d} - {wy:3d} - {d:3d}   score {100 * (wx + d / 2) / (wx + wy + d):5.1f}%")

    print(f"\nElo with {a.anchor} = {a.anchor_elo:.0f} (95% bootstrap interval):")
    for p, (r, lo, hi) in sorted(rate(games, a.anchor, a.anchor_elo, a.boot).items(), key=lambda x: -x[1][0]):
        print(f"  {p:9s} {r:6.0f}   ({lo:.0f} to {hi:.0f})")


if __name__ == "__main__":
    main()
