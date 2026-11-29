"""Runs newmbewb/abalone-ai (MCTS with a Keras policy and value network, "Generation 2")
as a move server for tournament.py.

    python tools/mbw_server.py --repo C:/path/to/abalone-ai --rounds 3000 --width 3

Needs TensorFlow and tf_keras (Keras 2), since the networks are Keras 2 .h5 files. Reads one
JSON line per move, {"board": [[r, c, "b"|"w"], ...], "turn": "b"|"w"}, in the Python
project's coordinates, and answers with the board after the bot's move in the same form.
The bot is kept loaded between moves, so it reuses its search tree as it does in its own
server. Settings as in its run/server.py: fourplane encoder, temperature 0.01, no
randomness (train = False).
"""
import argparse
import json
import os
import sys
import types

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def keras_setup(threads):
    import tensorflow as tf
    import tf_keras as keras
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    K = keras.backend

    class Mish(keras.layers.Activation):
        def __init__(self, activation, **kw):
            super().__init__(activation, **kw)
            self.__name__ = "Mish"

    def mish(x):
        return x * K.tanh(K.softplus(x))

    def prepare():
        keras.utils.get_custom_objects().update({"Mish": Mish, "mish": Mish(mish)})

    # dlabalone/networks/base.py imports Keras 2 paths (keras.layers.core) that Keras 3 lacks;
    # the agent only needs prepare_tf_custom_objects from it.
    stub = types.ModuleType("dlabalone.networks.base")
    stub.prepare_tf_custom_objects = prepare
    sys.modules["dlabalone.networks.base"] = stub
    prepare()
    return keras


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()

    keras = keras_setup(a.threads)
    sys.path.insert(0, a.repo)
    from dlabalone.ablboard import Board, GameState
    from dlabalone.abltypes import Player
    from dlabalone.agent.mcts_ac import MCTSACBot
    from dlabalone.encoders.fourplane import FourPlaneEncoder

    encoder = FourPlaneEncoder(5, data_format="channels_last")
    actor = keras.models.load_model(os.path.join(a.repo, "data", "examples", "policy_model.h5"), compile=False)
    critic = keras.models.load_model(os.path.join(a.repo, "data", "examples", "value_model.h5"), compile=False)
    bot = MCTSACBot(encoder, actor, critic, width=a.width, num_rounds=a.rounds, temperature=0.01)
    bot.train = False

    # Python project (r, c), valid when 4 <= r + c <= 12  <->  dlabalone index y * 9 + x,
    # valid when |x - y| < 5, with x = r + c - 4 and y = r. This keeps every neighbour a
    # neighbour, so it is the same board.
    colour = {"b": Player.black, "w": Player.white}
    name = {Player.black: "b", Player.white: "w"}
    print("ready", flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        grid = {}
        for r, c, v in req["board"]:
            grid[r * 9 + (r + c - 4)] = colour[v]
        nb = sum(1 for v in grid.values() if v == Player.black)
        nw = len(grid) - nb
        state = GameState(Board(grid, 14 - nb, 14 - nw), colour[req["turn"]])
        move = bot.select_move(state)
        after = state.apply_move(move).board.grid
        out = []
        for idx, p in after.items():
            x, y = idx % 9, idx // 9
            out.append([y, x - y + 4, name[p]])
        print(json.dumps({"board": out}), flush=True)


if __name__ == "__main__":
    main()
