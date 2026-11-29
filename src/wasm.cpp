// WebAssembly entry points for the browser game (docs/). Built with Emscripten
// (see the Makefile's `web` target); not part of the native executable.
//
// The game state lives here: the current position, the turn number, and every
// position played so far (for undo and the 3-fold repetition rule). Each call
// returns a JSON string describing the new state, so the page never has to know
// the bitboard layout.
#include <emscripten/emscripten.h>

#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "board.h"
#include "eval.h"
#include "nnue.h"
#include "search.h"

using namespace abalone;

namespace {

constexpr int REPETITION_LIMIT = 3;

Weights g_weights;
constexpr int NET_SLOTS = 2;  // networks the page can load (e.g. round 1 and round 2)
Network g_nets[NET_SLOTS];
bool g_net_ok[NET_SLOTS] = {};
std::unique_ptr<Searcher> g_heuristic;         // searches with the hand-written evaluation
std::unique_ptr<Searcher> g_nnue[NET_SLOTS];   // one per loaded network, each with its own hash table
std::vector<Position> g_positions;  // g_positions.back() is the current position
int g_move_limit = -1;
std::string g_last_move;
std::string g_last_info;
std::string g_out;

const Position& cur() { return g_positions.back(); }
int turn_number() { return static_cast<int>(g_positions.size()); }  // turn 1 = first move

int repetitions() {
    int n = 0;
    for (const auto& p : g_positions) n += p.hash == cur().hash;
    return n;
}

std::vector<int> moved_marbles(const Move& m) {
    std::vector<int> out;
    const int off = DIR_OFF[m.kind == Move::INLINE ? m.dir : m.axis];
    for (int i = 0; i < m.k; ++i) out.push_back(m.a + i * off);
    return out;
}

std::string cell_json(int s) {
    return "[" + std::to_string(row_of(s)) + "," + std::to_string(col_of(s)) + "]";
}

// Why the game is over, or "" if it isn't.
std::string game_over() {
    const Position& p = cur();
    if (p.count(BLACK) <= LOSS_MARBLES) return "white pushed off six";
    if (p.count(WHITE) <= LOSS_MARBLES) return "black pushed off six";
    if (repetitions() >= REPETITION_LIMIT) return "position repeated 3 times";
    if (g_move_limit >= 0 && turn_number() > g_move_limit) return "move limit reached";
    Move moves[MAX_MOVES];
    if (generate_moves(p, moves) == 0) return "no legal moves";
    return "";
}

// winner: "b", "w" or "draw" (only meaningful once the game is over).
std::string winner(const std::string& reason) {
    if (reason == "position repeated 3 times") return "draw";
    const int b = cur().count(BLACK), w = cur().count(WHITE);
    return b > w ? "b" : w > b ? "w" : "draw";
}

const char* state_json() {
    const Position& p = cur();
    std::ostringstream o;
    o << "{\"side\":\"" << (p.side == BLACK ? "b" : "w") << "\"";
    o << ",\"turn\":" << turn_number();
    o << ",\"black\":" << p.count(BLACK) << ",\"white\":" << p.count(WHITE);
    o << ",\"moveLimit\":" << g_move_limit;
    o << ",\"canUndo\":" << (g_positions.size() > 1 ? "true" : "false");
    o << ",\"lastMove\":\"" << g_last_move << "\"";
    o << ",\"info\":\"" << g_last_info << "\"";
    const std::string reason = game_over();
    o << ",\"over\":\"" << reason << "\"";
    o << ",\"winner\":\"" << (reason.empty() ? "" : winner(reason)) << "\"";

    o << ",\"cells\":[";
    bool first = true;
    for (int color : {BLACK, WHITE})
        for (u128 x = p.bb[color]; x; x &= x - 1) {
            const int s = lsb(x);
            o << (first ? "" : ",") << "[" << row_of(s) << "," << col_of(s) << ",\""
              << (color == BLACK ? "b" : "w") << "\"]";
            first = false;
        }
    o << "]";

    // Legal moves: which marbles move, the direction index (0-5 = clock 1,3,5,7,9,11),
    // and the opponent marbles that get pushed.
    o << ",\"moves\":[";
    if (reason.empty()) {
        Move moves[MAX_MOVES];
        const int n = generate_moves(p, moves);
        for (int i = 0; i < n; ++i) {
            const Move& m = moves[i];
            o << (i ? "," : "") << "{\"dir\":" << int(m.dir) << ",\"inline\":"
              << (m.kind == Move::INLINE ? "true" : "false") << ",\"capture\":" << (m.capture ? "true" : "false")
              << ",\"text\":\"" << move_to_string(m) << "\",\"marbles\":[";
            const auto ms = moved_marbles(m);
            for (size_t j = 0; j < ms.size(); ++j) o << (j ? "," : "") << cell_json(ms[j]);
            o << "],\"pushed\":" << int(m.pushed) << "}";
        }
    }
    o << "]}";
    g_out = o.str();
    return g_out.c_str();
}

void play(const Move& m) {
    g_last_move = move_to_string(m);
    g_positions.push_back(make_move(cur(), m));
}

}  // namespace

extern "C" {

// Starts a new game. layout: "standard", "german" or "belgian". weights_json: a weight file's text.
// Returns "" on success, otherwise an error message.
EMSCRIPTEN_KEEPALIVE const char* ab_new_game(const char* layout, const char* weights_json, int move_limit) {
    std::string err;
    if (!is_layout_name(layout)) {
        g_out = std::string("unknown layout ") + layout;
        return g_out.c_str();
    }
    if (!parse_weights(weights_json, g_weights, err)) {
        g_out = err;
        return g_out.c_str();
    }
    if (!g_heuristic) g_heuristic = std::make_unique<Searcher>(g_weights, 32);
    g_positions = {start_position(layout)};
    g_move_limit = move_limit;
    g_last_move.clear();
    g_last_info.clear();
    g_out.clear();
    return g_out.c_str();
}

EMSCRIPTEN_KEEPALIVE const char* ab_state() { return state_json(); }

// Plays the index-th legal move (the order of "moves" in the state). Returns the new state.
EMSCRIPTEN_KEEPALIVE const char* ab_play(int index) {
    if (game_over().empty()) {
        Move moves[MAX_MOVES];
        const int n = generate_moves(cur(), moves);
        if (index >= 0 && index < n) play(moves[index]);
    }
    return state_json();
}

// Loads an NNUE network file's bytes (see nnue/README.md) into slot 0 or 1.
// Returns "" on success, otherwise an error.
EMSCRIPTEN_KEEPALIVE const char* ab_load_net(const char* data, int size, int slot) {
    if (slot < 0 || slot >= NET_SLOTS) {
        g_out = "bad network slot";
        return g_out.c_str();
    }
    std::istringstream in(std::string(data, static_cast<size_t>(size)), std::ios::binary);
    std::string err;
    g_net_ok[slot] = g_nets[slot].load(in, "network", err);
    if (g_net_ok[slot] && !g_nnue[slot]) g_nnue[slot] = std::make_unique<Searcher>(g_weights, 32, &g_nets[slot]);
    g_out = g_net_ok[slot] ? "" : err;
    return g_out.c_str();
}

// Lets the engine move for the side to move: with the network in slot `net` if it is loaded,
// otherwise (or with net = -1) with the heuristic. Returns the new state.
EMSCRIPTEN_KEEPALIVE const char* ab_ai_move(double seconds, int max_depth, int net) {
    if (game_over().empty()) {
        const bool use_net = net >= 0 && net < NET_SLOTS && g_net_ok[net];
        Searcher& searcher = use_net ? *g_nnue[net] : *g_heuristic;
        std::vector<u64> history;
        for (const auto& p : g_positions) history.push_back(p.hash);
        SearchLimits lim;
        lim.time_sec = seconds;
        lim.max_depth = max_depth > 0 ? max_depth : 64;
        lim.move_limit = g_move_limit;
        SearchResult r = searcher.search(cur(), turn_number(), lim, history, false);
        std::ostringstream info;
        info << "depth " << r.depth << ", " << r.nodes << " positions in " << static_cast<int>(r.seconds * 1000)
             << " ms";
        g_last_info = info.str();
        if (!r.best.is_null()) play(r.best);
    }
    return state_json();
}

// Takes back the last n moves (at least the start position stays). Returns the new state.
EMSCRIPTEN_KEEPALIVE const char* ab_undo(int n) {
    while (n-- > 0 && g_positions.size() > 1) g_positions.pop_back();
    g_last_move.clear();
    g_last_info.clear();
    return state_json();
}

}  // extern "C"
