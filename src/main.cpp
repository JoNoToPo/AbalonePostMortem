// Command-line front end for the bitboard Abalone engine.
//
//   abalone perft <standard|german|belgian|file.input> <depth>
//   abalone moves                         position on stdin, prints its legal moves
//   abalone eval --weights F [--turn N] [--nnue NET]   position on stdin, prints features and score
//   abalone go (--weights F | --nnue NET) [--depth N] [--time S] [--turn N] [--move-limit L]
//              first stdin line = position, any further lines = earlier game positions
//   abalone bench (--weights F | --nnue NET) [--time S]
//   abalone selfplay  engine 1 vs engine 2, see cmd_selfplay
//   abalone gendata   self-play training data for the NNUE, see cmd_gendata
//   abalone nnuecheck --nnue NET          checks incremental NNUE updates against full refreshes
//
// Engine options: --weights F (heuristic weight file) and/or --nnue NET (network from
// nnue/train.py). With --nnue the network is used for evaluation. --eval gus evaluates with
// the Grandmaster Gus heuristic (grandMaster.py) instead; for engine 2 in selfplay, --eval2 gus.
// --eval gus-web uses the website's weight rule; go --plain --depth 3 then searches like the website.
// --eval web1..web8 are the website's levels' evaluations (web8 = gus-web); levels 1-6 search with
// go --plain --depth 1, level 7 --depth 2, and levels 1-4 add --random-move.
//
// Positions use the Python project's format: "b I5w,I6w,..." (side to move, then marbles),
// or the two-line .input format.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "board.h"
#include "eval.h"
#include "gus.h"
#include "nnue.h"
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
    int get_int(const std::string& k, int def) const { return has(k) ? std::atoi(get(k).c_str()) : def; }
    double get_double(const std::string& k, double def) const { return has(k) ? std::atof(get(k).c_str()) : def; }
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
        // Skip a UTF-8 byte order mark (PowerShell adds one when piping).
        if (line.rfind("\xEF\xBB\xBF", 0) == 0) line.erase(0, 3);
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

// An engine's evaluation: heuristic weights, and optionally an NNUE that replaces them.
struct EngineConfig {
    Weights weights;
    Network net;
    bool use_net = false;
    const Network* net_ptr() const { return use_net ? &net : nullptr; }
};

// Reads --<wkey> and --<nkey>. At least one must be given.
bool load_engine(const Args& a, EngineConfig& e, const std::string& wkey = "weights",
                 const std::string& nkey = "nnue", const std::string& ekey = "eval") {
    std::string err;
    if (a.has(ekey)) {
        const std::string v = a.get(ekey);
        const bool web_level = v.size() == 4 && v.rfind("web", 0) == 0 && v[3] >= '1' && v[3] <= '8';
        if (v != "gus" && v != "gus-web" && !web_level) {
            std::fprintf(stderr, "error: --%s must be gus, gus-web or web1..web8\n", ekey.c_str());
            return false;
        }
        e.weights.gus = true;
        e.weights.gus_web = v != "gus";
        e.weights.gus_level = web_level ? v[3] - '0' : 8;
        return true;
    }
    if (a.has(nkey)) {
        if (!e.net.load(a.get(nkey), err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return false;
        }
        e.use_net = true;
    }
    if (a.has(wkey)) {
        if (!load_weights(a.get(wkey), e.weights, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return false;
        }
    } else if (!e.use_net) {
        std::fprintf(stderr, "error: --%s <file.json> or --%s <net.bin> is required\n", wkey.c_str(), nkey.c_str());
        return false;
    }
    return true;
}

std::vector<std::string> layouts_arg(const std::string& s) {
    if (s == "all") return {"standard", "belgian", "german"};
    return {s};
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
    EngineConfig e;
    if (!load_engine(a, e)) return 1;
    int turn = a.get_int("turn", 1);
    for (const auto& line : read_stdin_positions()) {
        Position p;
        if (!parse_position(line, p)) return die("bad position: " + line);
        if (a.has("weights")) {
            auto f = features(p);
            std::printf("features");
            for (double v : f) std::printf(" %.12f", v);
            std::printf("\nscore %.12f\n", evaluate_white(p, turn, e.weights));
        }
        if (e.weights.gus) std::printf("gus %.12f\n", evaluate_gus_white(p, e.weights.gus_web, e.weights.gus_level));
        if (e.use_net) std::printf("nnue %.3f  (side to move, search units)\n", e.net.evaluate(p));
    }
    return 0;
}

int cmd_go(const Args& a) {
    EngineConfig e;
    if (!load_engine(a, e)) return 1;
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
    lim.max_depth = a.get_int("depth", 64);
    lim.time_sec = a.get_double("time", 0);
    lim.move_limit = a.get_int("move-limit", -1);
    lim.plain = a.has("plain");
    int turn = a.get_int("turn", 1);

    // --random-move P: with probability P play a random legal move instead of searching (the
    // website's easy levels do this: level 1 15%, 2 10%, 3 8%, 4 5%).
    const double random_p = a.get_double("random-move", 0);
    if (random_p > 0) {
        std::mt19937_64 rng(a.has("seed") ? static_cast<u64>(a.get_int("seed", 0)) : std::random_device{}());
        Move moves[MAX_MOVES];
        const int n = generate_moves(root, moves);
        if (n > 0 && std::uniform_real_distribution<double>(0, 1)(rng) < random_p) {
            std::printf("info random move\nbestmove %s\n", move_to_string(moves[rng() % n]).c_str());
            std::fflush(stdout);
            return 0;
        }
    }

    Searcher searcher(e.weights, a.get_int("hash", 64), e.net_ptr());
    SearchResult r = searcher.search(root, turn, lim, history, a.has("verbose"));
    std::printf("info depth %d score %d nodes %llu time %.3f nps %.0f\n", r.depth, r.score,
                (unsigned long long)r.nodes, r.seconds, r.seconds > 0 ? r.nodes / r.seconds : 0.0);
    std::printf("bestmove %s\n", move_to_string(r.best).c_str());
    std::fflush(stdout);
    return 0;
}

int cmd_bench(const Args& a) {
    EngineConfig e;
    if (!load_engine(a, e)) return 1;
    double secs = a.get_double("time", 5);
    for (const char* layout : {"standard", "german", "belgian"}) {
        Searcher searcher(e.weights, 64, e.net_ptr());
        SearchLimits lim;
        lim.time_sec = secs;
        lim.max_depth = a.get_int("depth", 64);
        std::vector<u64> history{start_position(layout).hash};
        SearchResult r = searcher.search(start_position(layout), 1, lim, history, false);
        std::printf("%-9s depth %2d  nodes %10llu  %.2fs  %.2fM nodes/s  best %s\n", layout, r.depth,
                    (unsigned long long)r.nodes, r.seconds, r.seconds > 0 ? r.nodes / r.seconds / 1e6 : 0.0,
                    move_to_string(r.best).c_str());
    }
    return 0;
}

// ---------- self-play ----------

struct GameOutcome {
    std::string reason;
    int winner = -1;  // BLACK, WHITE or -1 for a draw
    int moves = 0;
    int black = 0, white = 0;
};

using SearchCallback = std::function<void(const Position&, int turn, const SearchResult&)>;

// Plays one game. The first random_plies moves are random (to vary the openings); after that
// each side's searcher picks the move. Same rules as the game: six off, move limit, 3-fold repetition.
GameOutcome play_game(Searcher& black, Searcher& white, Position p, const SearchLimits& lim, int random_plies,
                      std::mt19937_64& rng, const SearchCallback& on_search = nullptr) {
    std::vector<u64> history{p.hash};
    GameOutcome g;
    g.reason = "move limit";
    int turn = 1;
    for (;; ++turn) {
        if (p.count(BLACK) <= LOSS_MARBLES || p.count(WHITE) <= LOSS_MARBLES) {
            g.reason = "six pushed off";
            break;
        }
        if (lim.move_limit >= 0 && turn > lim.move_limit) break;
        int reps = 0;
        for (u64 h : history) reps += h == p.hash;
        if (reps >= 3) {
            g.reason = "repetition";
            break;
        }
        Move moves[MAX_MOVES];
        const int n = generate_moves(p, moves);
        if (n == 0) {
            g.reason = "no moves";
            break;
        }
        Move m;
        if (turn <= random_plies) {
            m = moves[rng() % n];
        } else {
            SearchResult r = (p.side == BLACK ? black : white).search(p, turn, lim, history, false);
            if (r.best.is_null()) {
                g.reason = "no moves";
                break;
            }
            if (on_search) on_search(p, turn, r);
            m = r.best;
        }
        p = make_move(p, m);
        history.push_back(p.hash);
    }
    g.moves = turn - 1;
    g.black = p.count(BLACK);
    g.white = p.count(WHITE);
    if (g.reason == "repetition")
        g.winner = -1;
    else if (g.reason == "no moves")
        g.winner = 1 - p.side;  // having no legal move loses, as in the search
    else
        g.winner = g.black > g.white ? BLACK : g.white > g.black ? WHITE : -1;
    return g;
}

int default_threads() { return std::max(1, static_cast<int>(std::thread::hardware_concurrency()) - 2); }

u64 mix_seed(u64 seed, u64 n) {  // splitmix64
    u64 z = seed + 0x9E3779B97F4A7C15ULL * (n + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// abalone selfplay --weights F [--nnue NET] [--weights2 F] [--nnue2 NET] [--layout L|all]
//                  [--time S | --depth N] [--games N] [--threads T] [--random-plies N] [--move-limit L] [--seed S]
// Engine 2 defaults to the heuristic with the same weights (so --nnue alone tests the network
// against the hand-written evaluation). Games come in pairs with the same random opening and
// the colours swapped.
int cmd_selfplay(const Args& a) {
    EngineConfig e1, e2;
    if (!load_engine(a, e1)) return 1;
    if (a.has("weights2") || a.has("nnue2") || a.has("eval2")) {
        if (!load_engine(a, e2, "weights2", "nnue2", "eval2")) return 1;
    } else {
        e2.weights = e1.weights;
        e2.weights.gus = false;
        if (!a.has("weights")) return die("engine 2 needs --weights, --weights2, --nnue2 or --eval2");
    }

    const auto layouts = layouts_arg(a.get("layout", "standard"));
    SearchLimits lim;
    lim.time_sec = a.has("depth") ? 0 : a.get_double("time", 1);
    lim.max_depth = a.get_int("depth", 64);
    lim.move_limit = a.get_int("move-limit", 200);
    const int games = a.get_int("games", 2);
    const int threads = std::min(games, a.get_int("threads", 1));
    const int random_plies = a.get_int("random-plies", 4);
    const u64 seed = static_cast<u64>(a.get_int("seed", 1));

    std::atomic<int> next{0};
    std::mutex mu;
    int score[3] = {0, 0, 0};  // engine 1 wins, engine 2 wins, draws
    auto worker = [&] {
        Searcher s1(e1.weights, 32, e1.net_ptr()), s2(e2.weights, 32, e2.net_ptr());
        for (int g; (g = next++) < games;) {
            const bool one_is_black = g % 2 == 0;
            const std::string& layout = layouts[(g / 2) % layouts.size()];
            std::mt19937_64 rng(mix_seed(seed, g / 2));  // same opening for both games of a pair
            GameOutcome o = play_game(one_is_black ? s1 : s2, one_is_black ? s2 : s1, start_position(layout), lim,
                                      random_plies, rng);
            const int idx = o.winner < 0 ? 2 : ((o.winner == BLACK) == one_is_black ? 0 : 1);
            std::lock_guard<std::mutex> lock(mu);
            ++score[idx];
            std::printf("game %d (%s): engine1=%s  %s after %d moves  black %d white %d -> %s\n", g + 1,
                        layout.c_str(), one_is_black ? "black" : "white", o.reason.c_str(), o.moves, o.black, o.white,
                        idx == 0 ? "engine1" : idx == 1 ? "engine2" : "draw");
            std::fflush(stdout);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();

    const int n = score[0] + score[1] + score[2];
    std::printf("engine1 %d  engine2 %d  draws %d\n", score[0], score[1], score[2]);
    if (n > 0) {
        // Score and an Elo estimate with a rough 95% interval.
        const double s = (score[0] + 0.5 * score[2]) / n;
        const double var = (score[0] * (1 - s) * (1 - s) + score[1] * s * s + score[2] * (0.5 - s) * (0.5 - s)) / n;
        const double se = std::sqrt(var / n);
        auto elo = [](double x) { return -400.0 * std::log10(1.0 / x - 1.0); };
        const double lo = std::clamp(s - 1.96 * se, 1e-3, 1 - 1e-3), hi = std::clamp(s + 1.96 * se, 1e-3, 1 - 1e-3);
        const double mid = std::clamp(s, 1e-3, 1 - 1e-3);
        std::printf("engine1 score %.1f%%  Elo %+.0f  (95%% interval %+.0f to %+.0f)\n", 100 * s, elo(mid), elo(lo),
                    elo(hi));
    }
    return 0;
}

// ---------- training data ----------

// One training position. 24 bytes, little-endian, read by nnue/train.py.
struct Record {
    u64 black;          // bit i = black marble on cell i (cells 0-60, row-major from row I)
    u64 white;
    std::int32_t score; // search score for the side to move (search units)
    std::uint16_t turn; // turn number (1 = first move of the game)
    std::uint8_t stm;   // side to move: 0 black, 1 white
    std::int8_t result; // final game result for the side to move: 1 win, 0 draw, -1 loss
};
static_assert(sizeof(Record) == 24, "Record must be 24 bytes");

// abalone gendata (--weights F | --nnue NET) [--out data.bin] [--games N] [--threads T] [--depth D]
//                 [--random-plies N] [--move-limit L] [--layout L|all] [--starts layout|random]
//                 [--seed S] [--score-cap C] [--minutes M]  (stop starting new games after M minutes)
// Plays self-play games at a fixed search depth and appends one record per searched position
// to --out. Each game starts with 0..random-plies random moves (not recorded). --starts random
// begins each game from a random Belgian-Daisy-style position (see random_daisy_position) instead
// of the layout's start. Positions whose best move pushes a marble off, or whose score is a forced
// result or beyond --score-cap, are skipped: the network learns quiet positions.
int cmd_gendata(const Args& a) {
    EngineConfig e;
    if (!load_engine(a, e)) return 1;
    const std::string out_path = a.get("out", "data.bin");
    const int games = a.get_int("games", 1000);
    const double minutes = a.get_double("minutes", 0);  // stop starting new games after this long (0 = no limit)
    const int threads = std::max(1, std::min(games, a.get_int("threads", default_threads())));
    const int random_plies = a.get_int("random-plies", 8);
    const int score_cap = a.get_int("score-cap", 100000);
    const std::string starts = a.get("starts", "layout");
    if (starts != "layout" && starts != "random") return die("--starts must be layout or random");
    const bool random_starts = starts == "random";
    const auto layouts = layouts_arg(a.get("layout", "all"));
    const u64 seed = a.has("seed") ? static_cast<u64>(std::atoll(a.get("seed").c_str()))
                                   : static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
    SearchLimits lim;
    lim.max_depth = a.get_int("depth", 5);
    lim.time_sec = 0;
    lim.move_limit = a.get_int("move-limit", 150);

    std::FILE* out = std::fopen(out_path.c_str(), "ab");
    if (!out) return die("cannot open " + out_path);
    std::printf("gendata: %d games, depth %d, %d threads, appending to %s (seed %llu)\n", games, lim.max_depth,
                threads, out_path.c_str(), (unsigned long long)seed);
    std::fflush(stdout);

    std::atomic<int> next{0};
    std::mutex mu;
    long long total_positions = 0;
    int done = 0;
    int results[3] = {0, 0, 0};  // black wins, white wins, draws
    const auto t0 = std::chrono::steady_clock::now();
    auto last_report = t0;

    auto worker = [&] {
        Searcher s(e.weights, 16, e.net_ptr());
        std::vector<Record> recs;
        for (int g; (g = next++) < games;) {
            if (minutes > 0 &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > minutes * 60)
                break;
            std::mt19937_64 rng(mix_seed(seed, g));
            const int nrandom = static_cast<int>(rng() % (random_plies + 1));
            recs.clear();
            auto on_search = [&](const Position& p, int turn, const SearchResult& r) {
                if (r.best.capture || std::abs(r.score) >= score_cap) return;
                recs.push_back(Record{to_cells(p.bb[BLACK]), to_cells(p.bb[WHITE]), r.score,
                                      static_cast<std::uint16_t>(turn), static_cast<std::uint8_t>(p.side), 0});
            };
            const Position start = random_starts ? random_daisy_position(mix_seed(seed ^ 0x5eedULL, g))
                                                 : start_position(layouts[g % layouts.size()]);
            GameOutcome o = play_game(s, s, start, lim, nrandom, rng, on_search);
            for (auto& r : recs) r.result = static_cast<std::int8_t>(o.winner < 0 ? 0 : o.winner == r.stm ? 1 : -1);

            std::lock_guard<std::mutex> lock(mu);
            std::fwrite(recs.data(), sizeof(Record), recs.size(), out);
            total_positions += static_cast<long long>(recs.size());
            ++done;
            ++results[o.winner < 0 ? 2 : o.winner];
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - last_report).count() >= 60 || done == games) {
                last_report = now;
                std::fflush(out);
                const double secs = std::chrono::duration<double>(now - t0).count();
                std::printf("%d/%d games  %lld positions  %.0f positions/s  (black %d white %d draws %d)  %.0fs\n",
                            done, games, total_positions, total_positions / std::max(secs, 1e-9), results[0],
                            results[1], results[2], secs);
                std::fflush(stdout);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    std::fclose(out);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("done: %d games, %lld positions in %.0f minutes (black %d white %d draws %d)\n", done,
                total_positions, secs / 60, results[0], results[1], results[2]);
    return 0;
}

// Plays random games and checks that incrementally updated accumulators match full refreshes,
// and that the searcher's NNUE evaluation runs.
int cmd_nnuecheck(const Args& a) {
    EngineConfig e;
    if (!load_engine(a, e) || !e.use_net) return die("--nnue <net.bin> is required");
    std::mt19937_64 rng(7);
    double worst = 0;
    long long checked = 0;
    for (int g = 0; g < 200; ++g) {
        Position p = start_position(layouts_arg("all")[g % 3]);
        Accumulator acc, next_acc, fresh;
        e.net.refresh(p, acc);
        for (int ply = 0; ply < 150; ++ply) {
            Move moves[MAX_MOVES];
            const int n = generate_moves(p, moves);
            if (n == 0 || p.count(BLACK) <= LOSS_MARBLES || p.count(WHITE) <= LOSS_MARBLES) break;
            const Position child = make_move(p, moves[rng() % n]);
            e.net.update(acc, p, child, next_acc);
            e.net.refresh(child, fresh);
            for (int s = 0; s < 2; ++s)
                for (int i = 0; i < e.net.hidden(); ++i)
                    worst = std::max(worst, static_cast<double>(std::fabs(next_acc.v[s][i] - fresh.v[s][i])));
            worst = std::max(worst, static_cast<double>(std::fabs(e.net.forward(next_acc, child.side) -
                                                                   e.net.forward(fresh, child.side))) / 1000.0);
            acc = next_acc;
            p = child;
            ++checked;
        }
    }
    std::printf("checked %lld moves, largest accumulator difference %.3g\n", checked, worst);
    std::printf("start position eval (black to move): %.1f\n", e.net.evaluate(start_position("standard")));
    return worst < 1e-3 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: abalone <perft|moves|eval|go|bench|selfplay|gendata|nnuecheck> ...\n");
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
    if (cmd == "gendata") return cmd_gendata(a);
    if (cmd == "nnuecheck") return cmd_nnuecheck(a);
    return die("unknown command " + cmd);
}
