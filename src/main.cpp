// Command-line front end for the bitboard Abalone engine.
//
//   abalone perft <standard|german|belgian|file.input> <depth>
//   abalone moves                         position on stdin, prints its legal moves
//   abalone eval --weights F [--turn N]   position on stdin, prints features and score
//   abalone go --weights F [--depth N] [--time S] [--turn N] [--move-limit L]
//              first stdin line = position, any further lines = earlier game positions
//   abalone bench --weights F [--time S]
//   abalone selfplay --weights F [--weights2 F] [--layout L] [--time S] [--games N] [--move-limit L]
//
// Positions use the Python project's format: "b I5w,I6w,..." (side to move, then marbles),
// or the two-line .input format.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "board.h"
#include "eval.h"
#include "search.h"

using namespace abalone;

namespace {

struct Args {
    std::vector<std::string> positional;
    std::map<std::string, std::string> opts;
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = opts.find(k);
        return it == opts.end() ? def : it->second;
    }
    bool has(const std::string& k) const { return opts.count(k) > 0; }
};

Args parse_args(int argc, char** argv, int from) {
    Args a;
    for (int i = from; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            std::string key = s.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
                a.opts[key] = argv[++i];
            else
                a.opts[key] = "1";
        } else {
            a.positional.push_back(s);
        }
    }
    return a;
}

int die(const std::string& msg) {
    std::fprintf(stderr, "error: %s\n", msg.c_str());
    return 1;
}

bool load_position_arg(const std::string& arg, Position& p) {
    if (is_layout_name(arg)) {
        p = start_position(arg);
        return true;
    }
    std::ifstream f(arg);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    return parse_position(ss.str(), p);
}

// Reads non-empty stdin lines. A two-line .input file (side on its own line) is joined into one.
std::vector<std::string> read_stdin_positions() {
    std::vector<std::string> lines;
    std::string line, pending;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (line == "b" || line == "w") {
            pending = line;
            continue;
        }
        if (!pending.empty()) {
            line = pending + " " + line;
            pending.clear();
        }
        lines.push_back(line);
    }
    return lines;
}

bool load_weights_arg(const Args& a, Weights& w, const std::string& key = "weights") {
    std::string path = a.get(key);
    if (path.empty()) {
        std::fprintf(stderr, "error: --%s <file.json> is required\n", key.c_str());
        return false;
    }
    std::string err;
    if (!load_weights(path, w, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return false;
    }
    return true;
}

u64 perft(const Position& p, int depth) {
    Move moves[MAX_MOVES];
    int n = generate_moves(p, moves);
    if (depth == 1) return n;
    u64 total = 0;
    for (int i = 0; i < n; ++i) total += perft(make_move(p, moves[i]), depth - 1);
    return total;
}

int cmd_perft(const Args& a) {
    if (a.positional.size() < 2) return die("usage: perft <layout|file> <depth>");
    Position p;
    if (!load_position_arg(a.positional[0], p)) return die("cannot read position " + a.positional[0]);
    int depth = std::atoi(a.positional[1].c_str());
    for (int d = 1; d <= depth; ++d) {
        auto t0 = std::chrono::steady_clock::now();
        u64 n = perft(p, d);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("perft %d: %llu  (%.3fs, %.1fM nodes/s)\n", d, (unsigned long long)n, s,
                    s > 0 ? n / s / 1e6 : 0.0);
    }
    return 0;
}

int cmd_moves() {
    for (const auto& line : read_stdin_positions()) {
        Position p;
        if (!parse_position(line, p)) return die("bad position: " + line);
        Move moves[MAX_MOVES];
        int n = generate_moves(p, moves);
        std::printf("count %d\n", n);
        for (int i = 0; i < n; ++i)
            std::printf("%s | %s\n", move_to_string(moves[i]).c_str(),
                        position_to_string(make_move(p, moves[i])).c_str());
        std::printf("end\n");
    }
    return 0;
}

int cmd_eval(const Args& a) {
    Weights w;
    if (!load_weights_arg(a, w)) return 1;
    int turn = std::atoi(a.get("turn", "1").c_str());
    for (const auto& line : read_stdin_positions()) {
        Position p;
        if (!parse_position(line, p)) return die("bad position: " + line);
        auto f = features(p);
        std::printf("features");
        for (double v : f) std::printf(" %.12f", v);
        std::printf("\nscore %.12f\n", evaluate_white(p, turn, w));
    }
    return 0;
}

int cmd_go(const Args& a) {
    Weights w;
    if (!load_weights_arg(a, w)) return 1;
    auto lines = read_stdin_positions();
    if (lines.empty()) return die("no position on stdin");
    Position root;
    if (!parse_position(lines[0], root)) return die("bad position: " + lines[0]);
    std::vector<u64> history;
    for (size_t i = 1; i < lines.size(); ++i) {
        Position h;
        if (!parse_position(lines[i], h)) return die("bad history position: " + lines[i]);
        history.push_back(h.hash);
    }
    history.push_back(root.hash);  // the current position counts as one occurrence

    SearchLimits lim;
    lim.max_depth = std::atoi(a.get("depth", "64").c_str());
    lim.time_sec = std::atof(a.get("time", "0").c_str());
    lim.move_limit = std::atoi(a.get("move-limit", "-1").c_str());
    int turn = std::atoi(a.get("turn", "1").c_str());

    Searcher searcher(w, std::atoi(a.get("hash", "64").c_str()));
    SearchResult r = searcher.search(root, turn, lim, history, a.has("verbose"));
    std::printf("info depth %d score %d nodes %llu time %.3f nps %.0f\n", r.depth, r.score,
                (unsigned long long)r.nodes, r.seconds, r.seconds > 0 ? r.nodes / r.seconds : 0.0);
    std::printf("bestmove %s\n", move_to_string(r.best).c_str());
    std::fflush(stdout);
    return 0;
}

int cmd_bench(const Args& a) {
    Weights w;
    if (!load_weights_arg(a, w)) return 1;
    double secs = std::atof(a.get("time", "5").c_str());
    for (const char* layout : {"standard", "german", "belgian"}) {
        Searcher searcher(w, 64);
        SearchLimits lim;
        lim.time_sec = secs;
        std::vector<u64> history{start_position(layout).hash};
        SearchResult r = searcher.search(start_position(layout), 1, lim, history, false);
        std::printf("%-9s depth %2d  nodes %10llu  %.2fs  %.2fM nodes/s  best %s\n", layout, r.depth,
                    (unsigned long long)r.nodes, r.seconds, r.seconds > 0 ? r.nodes / r.seconds / 1e6 : 0.0,
                    move_to_string(r.best).c_str());
    }
    return 0;
}

int cmd_selfplay(const Args& a) {
    Weights w1, w2;
    if (!load_weights_arg(a, w1)) return 1;
    if (a.has("weights2")) {
        if (!load_weights_arg(a, w2, "weights2")) return 1;
    } else {
        w2 = w1;
    }
    std::string layout = a.get("layout", "standard");
    double secs = std::atof(a.get("time", "1").c_str());
    int games = std::atoi(a.get("games", "2").c_str());
    int move_limit = std::atoi(a.get("move-limit", "200").c_str());
    int score[3] = {0, 0, 0};  // engine 1 wins, engine 2 wins, draws
    for (int g = 0; g < games; ++g) {
        const bool one_is_black = g % 2 == 0;
        Searcher s1(w1, 64), s2(w2, 64);
        Position p = start_position(layout);
        std::vector<u64> history{p.hash};
        int turn = 1;
        std::string result = "move limit";
        for (;; ++turn) {
            if (p.count(BLACK) <= LOSS_MARBLES || p.count(WHITE) <= LOSS_MARBLES) {
                result = "six pushed off";
                break;
            }
            if (turn > move_limit) break;
            int reps = 0;
            for (u64 h : history) reps += h == p.hash;
            if (reps >= 3) {
                result = "repetition";
                break;
            }
            const bool engine_one = (p.side == BLACK) == one_is_black;
            SearchLimits lim;
            lim.time_sec = secs;
            lim.move_limit = move_limit;
            SearchResult r = (engine_one ? s1 : s2).search(p, turn, lim, history, false);
            if (r.best.is_null()) {
                result = "no moves";
                break;
            }
            p = make_move(p, r.best);
            history.push_back(p.hash);
        }
        // Winner: side with more marbles left (a six-marble win is a special case of this).
        int b = p.count(BLACK), wcount = p.count(WHITE);
        int winner = result == "repetition" ? -1 : b > wcount ? BLACK : wcount > b ? WHITE : -1;
        int idx = winner < 0 ? 2 : ((winner == BLACK) == one_is_black ? 0 : 1);
        ++score[idx];
        std::printf("game %d: engine1=%s  %s after %d moves  black %d white %d -> %s\n", g + 1,
                    one_is_black ? "black" : "white", result.c_str(), turn - 1, b, wcount,
                    idx == 0 ? "engine1" : idx == 1 ? "engine2" : "draw");
        std::fflush(stdout);
    }
    std::printf("engine1 %d  engine2 %d  draws %d\n", score[0], score[1], score[2]);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: abalone <perft|moves|eval|go|bench|selfplay> ...\n");
        return 1;
    }
    std::string cmd = argv[1];
    Args a = parse_args(argc, argv, 2);
    if (cmd == "perft") return cmd_perft(a);
    if (cmd == "moves") return cmd_moves();
    if (cmd == "eval") return cmd_eval(a);
    if (cmd == "go") return cmd_go(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "selfplay") return cmd_selfplay(a);
    return die("unknown command " + cmd);
}
