"""Trains the Abalone NNUE on data from `abalone gendata` and exports it for the engine.

    python nnue/train.py data/round1.bin --out nets/round1.bin
    python nnue/train.py data/*.bin --out nets/round2.bin --init nets/round1.pt   # continue from a checkpoint

Writes <out> (the engine's binary format) and <out without .bin>.pt (a PyTorch checkpoint).
See nnue/README.md for the whole procedure.

Network (must match src/nnue.h):
    122 inputs per perspective: "my marble on cell i" (0-60) and "opponent marble on cell i" (61-121),
    with white's perspective rotated 180 degrees (cell i -> 60 - i).
    L1: 122 -> H, shared by both perspectives, clipped ReLU (clamp to 0..1)
    L2: [side to move's H, other side's H] -> 32, clipped ReLU
    L3: 32 -> 1, a score for the side to move

Loss: the network's output, divided by a scale K and squashed with a sigmoid, is fitted to
    lambda * sigmoid(search_score / K) + (1 - lambda) * game_result   (result: 1 win, 0.5 draw, 0 loss)
K is estimated from the data: it is the scale at which sigmoid(search_score / K) best predicts the
game results. The exported output layer is multiplied by K, so the engine gets scores in search units.
"""
import argparse
import glob
import math
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn

NUM_CELLS = 61
INPUTS = 2 * NUM_CELLS
H2 = 32
RECORD = np.dtype([("black", "<u8"), ("white", "<u8"), ("score", "<i4"), ("turn", "<u2"),
                   ("stm", "u1"), ("result", "i1")])
assert RECORD.itemsize == 24


class Net(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        self.l1 = nn.Linear(INPUTS, hidden)
        self.l2 = nn.Linear(2 * hidden, H2)
        self.l3 = nn.Linear(H2, 1)

    def forward(self, own, other):
        a = torch.clamp(self.l1(own), 0, 1)
        b = torch.clamp(self.l1(other), 0, 1)
        h = torch.clamp(self.l2(torch.cat([a, b], dim=1)), 0, 1)
        return self.l3(h).squeeze(1)  # in units of K


_SHIFTS = torch.arange(NUM_CELLS, dtype=torch.int64)


def unpack(bits):
    """int64 tensor [B] of 61-bit cell masks -> float tensor [B, 61]."""
    return ((bits.unsqueeze(1) >> _SHIFTS) & 1).float()


def features(black, white, stm):
    """Inputs for the side to move's perspective and the other side's, each [B, 122]."""
    b, w = unpack(black), unpack(white)
    persp_black = torch.cat([b, w], dim=1)                                  # black: own = black, no rotation
    persp_white = torch.cat([w.flip(1), b.flip(1)], dim=1)                  # white: own = white, rotated
    is_white = (stm == 1).unsqueeze(1)
    own = torch.where(is_white, persp_white, persp_black)
    other = torch.where(is_white, persp_black, persp_white)
    return own, other


def load(paths):
    files = []
    for p in paths:
        files.extend(sorted(glob.glob(p)) or [p])
    arrays = []
    for f in files:
        size = os.path.getsize(f)
        if size % RECORD.itemsize:
            print(f"warning: {f} has a partial record at the end (the generator was stopped mid-write); ignoring it")
        arrays.append(np.fromfile(f, dtype=RECORD, count=size // RECORD.itemsize))
        print(f"{f}: {len(arrays[-1]):,} positions")
    data = np.concatenate(arrays)
    return data


def fit_scale(score, result):
    """K such that sigmoid(score / K) best predicts the game result (lowest cross-entropy)."""
    target = (result.astype(np.float64) + 1) / 2
    s = score.astype(np.float64)
    best_k, best_loss = None, float("inf")
    for k in np.logspace(1, 7, 241):
        p = 1 / (1 + np.exp(-np.clip(s / k, -50, 50)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        loss = -np.mean(target * np.log(p) + (1 - target) * np.log(1 - p))
        if loss < best_loss:
            best_k, best_loss = k, loss
    return float(best_k), best_loss


def to_tensors(data):
    return (torch.from_numpy(data["black"].astype(np.int64)), torch.from_numpy(data["white"].astype(np.int64)),
            torch.from_numpy(data["stm"].astype(np.int64)), torch.from_numpy(data["score"].astype(np.float32)),
            torch.from_numpy(data["result"].astype(np.float32)))


def batch_loss(net, batch, k, lam):
    black, white, stm, score, result = batch
    own, other = features(black, white, stm)
    pred = torch.sigmoid(net(own, other))
    target = lam * torch.sigmoid(score / k) + (1 - lam) * (result + 1) / 2
    return torch.mean((pred - target) ** 2)


def export(net, k, path):
    """Engine format (little-endian): "ABNN", u32 version=1, u32 inputs=122, u32 H, u32 H2=32,
    then float32 arrays: W1[122][H], b1[H], W2[32][2H], b2[32], w3[32] * K, b3 * K."""
    with torch.no_grad():
        w1 = net.l1.weight.t().contiguous().numpy().astype("<f4")   # [122][H]
        b1 = net.l1.bias.numpy().astype("<f4")
        w2 = net.l2.weight.contiguous().numpy().astype("<f4")       # [32][2H]
        b2 = net.l2.bias.numpy().astype("<f4")
        w3 = (net.l3.weight[0] * k).numpy().astype("<f4")
        b3 = (net.l3.bias * k).numpy().astype("<f4")
    with open(path, "wb") as f:
        f.write(b"ABNN")
        f.write(struct.pack("<4I", 1, INPUTS, net.hidden, H2))
        for arr in (w1, b1, w2, b2, w3, b3):
            f.write(arr.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="data files from `abalone gendata` (globs allowed)")
    ap.add_argument("--out", default="nets/nnue.bin", help="exported network for the engine")
    ap.add_argument("--hidden", type=int, default=128, help="first-layer size H (max 512)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=0.75, help="weight of the search score vs the game result")
    ap.add_argument("--scale", type=float, default=None, help="score scale K (default: fitted to the data)")
    ap.add_argument("--val", type=float, default=0.02, help="fraction of positions held out for validation")
    ap.add_argument("--init", default=None, help="checkpoint (.pt) to continue training from")
    ap.add_argument("--threads", type=int, default=None, help="PyTorch CPU threads")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = load(args.data)
    print(f"total {len(data):,} positions; results: win {np.mean(data['result'] == 1):.1%}, "
          f"draw {np.mean(data['result'] == 0):.1%}, loss {np.mean(data['result'] == -1):.1%} (side to move)")
    if len(data) < 1000:
        sys.exit("need at least 1000 positions")

    if args.init:
        ckpt = torch.load(args.init)
        hidden, k = ckpt["hidden"], ckpt["scale"]
        print(f"continuing from {args.init} (H={hidden}, K={k:.0f})")
    else:
        hidden = args.hidden
        k, ce = fit_scale(data["score"], data["result"])
        print(f"fitted score scale K = {k:.0f} (cross-entropy {ce:.4f}; 0.693 would mean scores predict nothing)")
    if args.scale:
        k = args.scale

    rng.shuffle(data)
    n_val = max(1, int(len(data) * args.val))
    val, train = to_tensors(data[:n_val]), to_tensors(data[n_val:])
    n_train = len(train[0])

    net = Net(hidden)
    if args.init:
        net.load_state_dict(ckpt["model"])
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(n_train / args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch, eta_min=args.lr / 30)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ckpt_path = os.path.splitext(args.out)[0] + ".pt"
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        net.train()
        perm = torch.randperm(n_train)
        total = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            loss = batch_loss(net, [t[idx] for t in train], k, args.lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            vl = sum(batch_loss(net, [t[j:j + 65536] for t in val], k, args.lam).item() * len(val[0][j:j + 65536])
                     for j in range(0, len(val[0]), 65536)) / len(val[0])
        mark = ""
        if vl < best_val:
            best_val = vl
            export(net, k, args.out)
            torch.save({"model": net.state_dict(), "hidden": hidden, "scale": k}, ckpt_path)
            mark = "  (saved)"
        print(f"epoch {epoch:2d}  train {total / n_train:.5f}  val {vl:.5f}  {time.time() - t0:.0f}s{mark}", flush=True)

    # How well the saved network agrees with the search scores it was trained on.
    with torch.no_grad():
        net.load_state_dict(torch.load(ckpt_path)["model"])
        black, white, stm, score, _ = [t[:65536] for t in val]
        own, other = features(black, white, stm)
        pred = net(own, other) * k
        sign = (torch.sign(pred) == torch.sign(score)).float().mean().item()
        corr = torch.corrcoef(torch.stack([pred, score]))[0, 1].item()
    print(f"validation: correlation with search score {corr:.3f}, same sign {sign:.1%}")
    print(f"wrote {args.out} and {ckpt_path}")


if __name__ == "__main__":
    main()
