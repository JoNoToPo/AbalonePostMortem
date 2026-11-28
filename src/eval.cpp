#include "eval.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace abalone {

namespace {

enum Cell : int { EMPTY = 0, B = 1, W = 2, OFF = 3 };

struct PushResult {
    double score = 0;
    bool off_edge = false;
};

// JonathanHeuristic.__submito: can a line of `pushing` marbles push the opponent marble at pos?
PushResult submito(const int* cell, int pushing, int pos, int o, int own) {
    int what = cell[pos];
    if (what == own || what == EMPTY || what == OFF) return {};
    int next = pos;
    for (int i = 0; i < pushing - 1; ++i) {
        int curr = next;
        next += o;
        what = cell[next];
        if (what == own) return {};
        if (what == EMPTY) {
            int nd = T.dist[next], cd = T.dist[curr];
            // Pushing the opponent away from the centre is good, sideways is neutral, inwards is bad.
            return {nd > cd ? 1.0 : nd == cd ? 0.5 : 0.0, false};
        }
        if (what == OFF) return {1.0, true};  // pushed off the board
    }
    return {};
}

// JonathanHeuristic.calculate_cohesion for one marble.
void marble_terms(const int* cell, int key, int own, double& cohesion, double& attack, double& edge_attack) {
    const int opp = own == W ? B : W;
    constexpr int DIRS[3] = {0, 1, 2};  // (-1,1), (0,1), (1,0)
    for (int d : DIRS) {
        const int o = DIR_OFF[d];
        const int od = DIR_OFF[opposite_dir(d)];
        int last = key, len = 1;
        int next = key + o;
        if (cell[next] == own) {
            cohesion += 2;
            ++len;
            last = next;
            next += o;
            if (cell[next] == own) {
                cohesion += 1;
                ++len;
                last = next;
            }
        }
        next = last + o;
        if (cell[next] == opp) {
            PushResult r = submito(cell, len, next, o, own);
            (r.off_edge ? edge_attack : attack) += r.score;
        }
        next = key + od;
        if (cell[next] == opp) {
            PushResult r = submito(cell, len, next, od, own);
            (r.off_edge ? edge_attack : attack) += r.score;
        }
    }
}

bool read_array(const std::string& text, const std::string& key, std::array<double, NUM_FEATURES>& out,
                std::string& error) {
    size_t at = text.find("\"" + key + "\"");
    if (at == std::string::npos) {
        error = "missing " + key;
        return false;
    }
    size_t open = text.find('[', at), close = text.find(']', at);
    if (open == std::string::npos || close == std::string::npos) {
        error = "bad array for " + key;
        return false;
    }
    std::string body = text.substr(open + 1, close - open - 1);
    for (char& ch : body)
        if (ch == ',') ch = ' ';
    std::istringstream in(body);
    int n = 0;
    double v;
    while (in >> v) {
        if (n < NUM_FEATURES) out[n] = v;
        ++n;
    }
    if (n != NUM_FEATURES) {
        error = key + " has " + std::to_string(n) + " weights, expected " + std::to_string(NUM_FEATURES);
        return false;
    }
    return true;
}

}  // namespace

bool load_weights(const std::string& path, Weights& out, std::string& error) {
    std::ifstream f(path);
    if (!f) {
        error = "cannot open " + path;
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return parse_weights(ss.str(), out, error);
}

bool parse_weights(const std::string& text, Weights& out, std::string& error) {
    return read_array(text, "start_game_weights", out.w[START], error) &&
           read_array(text, "mid_game_weights", out.w[MID], error) &&
           read_array(text, "end_game_weights", out.w[END], error);
}

std::array<double, NUM_FEATURES> features(const Position& p) {
    int cell[NUM_SQ];
    for (int s = 0; s < NUM_SQ; ++s) cell[s] = (T.valid >> s) & 1 ? EMPTY : OFF;
    for (u128 x = p.bb[BLACK]; x; x &= x - 1) cell[lsb(x)] = B;
    for (u128 x = p.bb[WHITE]; x; x &= x - 1) cell[lsb(x)] = W;

    double centre = 0, cohesion = 0, attack = 0, edge_attack = 0, edge_penalty = 0;
    for (int colour : {WHITE, BLACK}) {
        const int own = colour == WHITE ? W : B;
        const double sign = colour == WHITE ? 1.0 : -1.0;
        for (u128 x = p.bb[colour]; x; x &= x - 1) {
            const int s = lsb(x);
            const int position_value = 4 - T.dist[s];  // POSITION_VALUES = (4, 3, 2, 1, 0)
            double c = 0, a = 0, e = 0;
            marble_terms(cell, s, own, c, a, e);
            if (position_value == 0) edge_penalty += sign;
            centre += sign * position_value;
            cohesion += sign * c;
            attack += sign * a;
            edge_attack += sign * e;
        }
    }
    const int nw = p.count(WHITE), nb = p.count(BLACK);
    return {(nw - nb) / 6.0,
            (START_MARBLES - nb) / 6.0,
            (START_MARBLES - nw) / 6.0,
            centre / 36.0,
            cohesion / 96.0,
            attack / 12.0,
            edge_attack / 14.0,
            edge_penalty / 14.0};
}

Phase game_phase(int move_number, int white_captures, int black_captures) {
    if (white_captures + black_captures == 0 && move_number < 15) return START;
    if (white_captures < 4 && black_captures < 4 && move_number < 70) return MID;
    return END;
}

double evaluate_white(const Position& p, int move_number, const Weights& w) {
    const auto f = features(p);
    const int white_captures = START_MARBLES - p.count(BLACK);
    const int black_captures = START_MARBLES - p.count(WHITE);
    const auto& k = w.w[game_phase(move_number, white_captures, black_captures)];
    return k[0] * f[0] + k[1] * f[1] - k[2] * f[2] + k[3] * f[3] + k[4] * f[4] + k[5] * f[5] + k[6] * f[6] -
           k[7] * f[7];
}

}  // namespace abalone
