// Alpha-beta search: iterative deepening negamax with a transposition table,
// move ordering (table move, captures, pushes, killers, history), late-move
// reductions, a capture-only quiescence search, the game's move limit, and
// 3-fold repetition draws.
#pragma once

#include <chrono>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "board.h"
#include "eval.h"
#include "nnue.h"

namespace abalone {

constexpr int MATE = 1'000'000;
constexpr int MATE_BOUND = MATE - 1'000;  // scores beyond this are forced wins/losses
constexpr int LIMIT_WIN = 500'000;        // ahead on marbles when the move limit is reached
constexpr int EVAL_SCALE = 1'000;         // Python heuristic units -> integer score
constexpr int MAX_PLY = 128;

struct SearchLimits {
    int max_depth = 64;
    double time_sec = 0;   // 0 = no time limit
    int move_limit = -1;   // game ends once the turn number passes this; -1 = none
    bool plain = false;    // full-width fixed-depth alpha-beta: no quiescence search, no reductions
};

struct SearchResult {
    Move best;
    int score = 0;   // side to move's point of view
    // For showing to people: the average of the last two completed depths, because scores swing
    // between odd and even depths. Equal to score for decided games.
    int steady_score = 0;
    int depth = 0;   // deepest completed iteration
    u64 nodes = 0;
    double seconds = 0;
};

class Searcher {
public:
    // With a network, it evaluates with the NNUE instead of the hand-written heuristic.
    Searcher(const Weights& w, int hash_mb = 64, const Network* net = nullptr);

    // history: hashes of every position played so far in the game, including root.
    SearchResult search(const Position& root, int turn, const SearchLimits& limits,
                        const std::vector<u64>& history, bool verbose);

private:
    struct TTEntry {
        u64 key = 0;
        std::int32_t score = 0;
        std::uint32_t move = 0;
        std::int16_t depth = -1;
        std::uint8_t flag = 0;
    };
    enum { TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

    int negamax(const Position& p, int depth, int alpha, int beta, int ply, int turn);
    int quiesce(const Position& p, int alpha, int beta, int ply, int turn);
    int evaluate(const Position& p, int turn, int ply);
    void enter(const Position& p, int ply) {
        pos_[ply] = &p;
        acc_ok_[ply] = false;
    }
    bool terminal(const Position& p, int ply, int turn, int& score) const;
    bool is_repetition(const Position& p, int ply) const;
    void order(const Position& p, Move* moves, int* scores, int n, std::uint32_t tt_move, int ply) const;
    bool check_time();

    TTEntry* probe(u64 key) { return &tt_[key & tt_mask_]; }
    static int to_tt(int score, int ply);
    static int from_tt(int score, int ply);

    const Weights& weights_;
    const Network* net_ = nullptr;
    // NNUE accumulators along the current search path, filled in lazily when a node is evaluated.
    std::vector<Accumulator> acc_;
    const Position* pos_[MAX_PLY + 1] = {};
    bool acc_ok_[MAX_PLY + 1] = {};
    std::vector<TTEntry> tt_;
    u64 tt_mask_ = 0;
    Move killers_[MAX_PLY][2];
    int history_[2][NUM_SQ][6];
    u64 path_[MAX_PLY];
    std::unordered_map<u64, int> game_counts_;
    SearchLimits limits_;
    std::chrono::steady_clock::time_point start_;
    u64 nodes_ = 0;
    bool stop_ = false;
};

}  // namespace abalone
