"""Elo ratings from tournament.py results (maximum likelihood, bootstrap 95% intervals).

    python tools/elo.py data/elo_games.jsonl --anchor py-jon
    python tools/elo.py data/a.jsonl data/b.jsonl --anchor web5 --anchor-elo 500 --exclude old-name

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--anchor", default="py-jon")
    ap.add_argument("--anchor-elo", type=float, default=0)
    ap.add_argument("--exclude", action="append", default=[], help="leave out games with this player")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()

    games = []
    table = defaultdict(lambda: [0, 0, 0])  # (a, b) sorted -> a wins, b wins, draws
    lines = [line for path in a.results for line in open(path, encoding="utf-8") if line.strip()]
    for line in lines:
        g = json.loads(line)
        b, w = g["black"], g["white"]
        if b in a.exclude or w in a.exclude:
            continue
        s = 0.5 if g["winner"] == "draw" else 1.0 if g["winner"] == "b" else 0.0
        games.append((b, w, s))
        x, y = sorted((b, w))
        sx = s if x == b else 1 - s
        table[(x, y)][0 if sx == 1 else 1 if sx == 0 else 2] += 1
    players = sorted({p for g in games for p in g[:2]})

    print("results (first player's wins - losses - draws):")
    for (x, y), (wx, wy, d) in sorted(table.items()):
        print(f"  {x:9s} vs {y:9s}  {wx:3d} - {wy:3d} - {d:3d}   score {100 * (wx + d / 2) / (wx + wy + d):5.1f}%")

    r = fit(games, players, a.anchor)
    rng = random.Random(1)
    boots = defaultdict(list)
    for _ in range(a.boot):
        sample = [games[rng.randrange(len(games))] for _ in games]
        rb = fit(sample, players, a.anchor, iters=1500)
        for p in players:
            boots[p].append(rb[p])
    print(f"\nElo with {a.anchor} = {a.anchor_elo:.0f} (95% bootstrap interval):")
    for p in sorted(players, key=lambda p: -r[p]):
        lo, hi = sorted(boots[p])[int(0.025 * a.boot)], sorted(boots[p])[int(0.975 * a.boot) - 1]
        x = a.anchor_elo
        print(f"  {p:9s} {r[p] + x:6.0f}   ({lo + x:.0f} to {hi + x:.0f})")


if __name__ == "__main__":
    main()
