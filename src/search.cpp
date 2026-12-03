#include "search.h"

#include "gus.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace abalone {

Searcher::Searcher(const Weights& w, int hash_mb, const Network* net) : weights_(w), net_(net) {
    if (net_) acc_.resize(MAX_PLY + 1);
    size_t entries = 1;
    const size_t want = static_cast<size_t>(std::max(1, hash_mb)) * 1024 * 1024 / sizeof(TTEntry);
    while (entries * 2 <= want) entries *= 2;
    tt_.assign(entries, TTEntry{});
    tt_mask_ = entries - 1;
}

int Searcher::to_tt(int score, int ply) {
    if (score > MATE_BOUND) return score + ply;
    if (score < -MATE_BOUND) return score - ply;
    return score;
}

int Searcher::from_tt(int score, int ply) {
    if (score > MATE_BOUND) return score - ply;
    if (score < -MATE_BOUND) return score + ply;
    return score;
}

int Searcher::evaluate(const Position& p, int turn, int ply) {
    if (net_) {
        // Bring the accumulators up to date from the nearest valid ancestor on the path.
        int k = ply;
        while (k > 0 && !acc_ok_[k]) --k;
        if (!acc_ok_[k]) net_->refresh(*pos_[k], acc_[k]);
        acc_ok_[k] = true;
        for (int i = k + 1; i <= ply; ++i) {
            net_->update(acc_[i - 1], *pos_[i - 1], *pos_[i], acc_[i]);
            acc_ok_[i] = true;
        }
        const float v = std::clamp(net_->forward(acc_[ply], p.side), -LIMIT_WIN / 2.0f, LIMIT_WIN / 2.0f);
        return static_cast<int>(std::lround(v));
    }
    const double w = weights_.gus ? evaluate_gus_white(p, weights_.gus_web, weights_.gus_level) : evaluate_white(p, turn, weights_);
    const int white = static_cast<int>(std::lround(w * EVAL_SCALE));
    return p.side == WHITE ? white : -white;
}

// Game-over checks shared by the main and quiescence searches.
bool Searcher::terminal(const Position& p, int ply, int turn, int& score) const {
    if (p.count(p.side) <= LOSS_MARBLES) {  // the opponent has pushed six of ours off
        score = -(MATE - ply);
        return true;
    }
    if (limits_.move_limit >= 0 && turn > limits_.move_limit) {
        const int diff = p.count(p.side) - p.count(1 - p.side);
        score = diff > 0 ? LIMIT_WIN : diff < 0 ? -LIMIT_WIN : 0;
        return true;
    }
    return false;
}

// Third occurrence of this position (same board, same side to move) counting the
// game so far and the current search path. The root itself is already in the game history.
bool Searcher::is_repetition(const Position& p, int ply) const {
    int seen = 1;
    auto it = game_counts_.find(p.hash);
    if (it != game_counts_.end()) seen += it->second;
    for (int i = ply - 2; i >= 1; i -= 2)  // same side to move only every second ply
        if (path_[i] == p.hash) ++seen;
    return seen >= 3;
}

bool Searcher::check_time() {
    if (limits_.time_sec <= 0) return false;
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    if (elapsed >= limits_.time_sec - 0.05) stop_ = true;
    return stop_;
}

void Searcher::order(const Position& p, Move* moves, int* scores, int n, std::uint32_t tt_move, int ply) const {
    for (int i = 0; i < n; ++i) {
        const Move& m = moves[i];
        int s;
        if (m.pack() == tt_move)
            s = 1 << 30;
        else if (m.capture)
            s = (1 << 29) + m.k;
        else if (m.pushed)
            s = (1 << 28) + m.k;
        else if (ply < MAX_PLY && m == killers_[ply][0])
            s = (1 << 27) + 1;
        else if (ply < MAX_PLY && m == killers_[ply][1])
            s = 1 << 27;
        else
            s = history_[p.side][m.a][m.dir];
        scores[i] = s;
    }
}

namespace {
// Selection sort step: move the best remaining move to index i.
inline void pick(Move* moves, int* scores, int n, int i) {
    int best = i;
    for (int j = i + 1; j < n; ++j)
        if (scores[j] > scores[best]) best = j;
    std::swap(moves[i], moves[best]);
    std::swap(scores[i], scores[best]);
}
}  // namespace

int Searcher::quiesce(const Position& p, int alpha, int beta, int ply, int turn) {
    ++nodes_;
    enter(p, ply);
    if ((nodes_ & 1023) == 0 && check_time()) return 0;
    int score;
    if (terminal(p, ply, turn, score)) return score;
    const int stand_pat = evaluate(p, turn, ply);
    if (limits_.plain) return stand_pat;
    if (stand_pat >= beta || ply >= MAX_PLY - 1) return stand_pat;
    alpha = std::max(alpha, stand_pat);

    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];
    const int n = generate_captures(p, moves);
    order(p, moves, scores, n, 0, ply);
    for (int i = 0; i < n; ++i) {
        pick(moves, scores, n, i);
        const int v = -quiesce(make_move(p, moves[i]), -beta, -alpha, ply + 1, turn + 1);
        if (stop_) return 0;
        if (v >= beta) return v;
        alpha = std::max(alpha, v);
    }
    return alpha;
}

int Searcher::negamax(const Position& p, int depth, int alpha, int beta, int ply, int turn) {
    ++nodes_;
    enter(p, ply);
    if ((nodes_ & 1023) == 0 && check_time()) return 0;

    int score;
    if (terminal(p, ply, turn, score)) return score;
    path_[ply] = p.hash;
    if (ply > 0 && is_repetition(p, ply)) return 0;  // checked before the table: table scores don't know the path
    if (depth <= 0) return quiesce(p, alpha, beta, ply, turn);
    if (ply >= MAX_PLY - 1) return evaluate(p, turn, ply);

    // The turn number is part of the table key: the evaluation and the move limit depend on it.
    const u64 key = p.hash ^ T.turn_key[std::min(turn, 255)];
    TTEntry* e = probe(key);
    std::uint32_t tt_move = 0;
    const bool pv = beta - alpha > 1;
    if (e->key == key) {
        tt_move = e->move;
        if (e->depth >= depth && !pv) {
            const int s = from_tt(e->score, ply);
            if (e->flag == TT_EXACT || (e->flag == TT_LOWER && s >= beta) || (e->flag == TT_UPPER && s <= alpha))
                return s;
        }
    }

    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];
    const int n = generate_moves(p, moves);
    if (n == 0) return -(MATE - ply);  // no legal move loses, as in game.py
    order(p, moves, scores, n, tt_move, ply);

    const int alpha0 = alpha;
    int best = -MATE - 1;
    Move best_move;
    for (int i = 0; i < n; ++i) {
        pick(moves, scores, n, i);
        const Move& m = moves[i];
        const Position child = make_move(p, m);
        const bool quiet = !m.pushed;
        int v;
        if (i == 0) {
            v = -negamax(child, depth - 1, -beta, -alpha, ply + 1, turn + 1);
        } else {
            // Late-move reduction for quiet moves far down the ordered list.
            int r = (!limits_.plain && depth >= 3 && i >= 4 && quiet) ? 1 + (i >= 16 && depth >= 5) : 0;
            v = -negamax(child, depth - 1 - r, -alpha - 1, -alpha, ply + 1, turn + 1);
            if (v > alpha && r > 0) v = -negamax(child, depth - 1, -alpha - 1, -alpha, ply + 1, turn + 1);
            if (v > alpha && v < beta) v = -negamax(child, depth - 1, -beta, -alpha, ply + 1, turn + 1);
        }
        if (stop_) return 0;
        if (v > best) {
            best = v;
            best_move = m;
        }
        if (v > alpha) alpha = v;
        if (alpha >= beta) {
            if (quiet && ply < MAX_PLY) {
                if (!(m == killers_[ply][0])) {
                    killers_[ply][1] = killers_[ply][0];
                    killers_[ply][0] = m;
                }
                int& h = history_[p.side][m.a][m.dir];
                h = std::min(h + depth * depth, 1 << 26);
            }
            break;
        }
    }

    e->key = key;
    e->score = to_tt(best, ply);
    e->move = best_move.pack();
    e->depth = static_cast<std::int16_t>(depth);
    e->flag = best <= alpha0 ? TT_UPPER : best >= beta ? TT_LOWER : TT_EXACT;
    return best;
}

SearchResult Searcher::search(const Position& root, int turn, const SearchLimits& limits,
                              const std::vector<u64>& history, bool verbose) {
    limits_ = limits;
    start_ = std::chrono::steady_clock::now();
    nodes_ = 0;
    stop_ = false;
    game_counts_.clear();
    for (u64 h : history) ++game_counts_[h];
    std::memset(killers_, 0, sizeof(killers_));
    std::memset(history_, 0, sizeof(history_));
    path_[0] = root.hash;
    enter(root, 0);

    SearchResult result;
    int last_score = 0;  // of the previous completed depth
    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];
    const int n = generate_moves(root, moves);
    if (n == 0) return result;
    result.best = moves[0];

    for (int depth = 1; depth <= limits.max_depth && depth < MAX_PLY - 1; ++depth) {
        // Previous best first, then the usual ordering.
        order(root, moves, scores, n, result.best.pack(), 0);
        int alpha = -MATE - 1;
        const int beta = MATE + 1;
        Move iter_best;
        int iter_score = -MATE - 1;
        int completed = 0;
        for (int i = 0; i < n; ++i) {
            pick(moves, scores, n, i);
            const Position child = make_move(root, moves[i]);
            int v;
            if (i == 0) {
                v = -negamax(child, depth - 1, -beta, -alpha, 1, turn + 1);
            } else {
                v = -negamax(child, depth - 1, -alpha - 1, -alpha, 1, turn + 1);
                if (!stop_ && v > alpha) v = -negamax(child, depth - 1, -beta, -alpha, 1, turn + 1);
            }
            if (stop_) break;
            ++completed;
            if (v > iter_score) {
                iter_score = v;
                iter_best = moves[i];
            }
            alpha = std::max(alpha, v);
        }
        // A partly finished iteration still counts if the previous best was searched first.
        if (completed > 0) {
            result.best = iter_best;
            result.score = iter_score;
            if (!stop_) {
                const bool decided = std::max(std::abs(iter_score), std::abs(last_score)) > LIMIT_WIN / 2;
                result.steady_score = depth == 1 || decided ? iter_score : (iter_score + last_score) / 2;
                last_score = iter_score;
                result.depth = depth;
            } else if (std::abs(iter_score) > LIMIT_WIN / 2) {
                result.steady_score = iter_score;
            }
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        if (verbose)
            std::fprintf(stderr, "depth %d score %d best %s nodes %llu time %.3f%s\n", depth, result.score,
                         move_to_string(result.best).c_str(), (unsigned long long)nodes_, elapsed,
                         stop_ ? " (stopped)" : "");
        if (stop_) break;
        if (std::abs(result.score) > MATE_BOUND) break;  // forced result found
        // Don't start an iteration that almost certainly can't finish.
        if (limits.time_sec > 0 && elapsed > limits.time_sec * 0.4) break;
    }
    result.nodes = nodes_;
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    return result;
}

}  // namespace abalone
