#include "gus.h"

#include <algorithm>
#include <cstdlib>

namespace abalone {

namespace {

constexpr int DR[6] = {-1, 0, 1, 1, 0, -1};
constexpr int DC[6] = {1, 1, 0, -1, -1, 0};

int hex_dist(int r1, int c1, int r2, int c2) {
    return std::max({std::abs(r2 - r1), std::abs(c2 - c1), std::abs((r2 + c2) - (r1 + c1))});
}

struct Tables {
    int dist[9][9]{};      // distance from the centre (E5)
    int edge_dir[9][9]{};  // direction to the nearest edge (the first in DR/DC order on ties)
};

const Tables T = [] {
    Tables t;
    for (int r = 0; r < 9; ++r)
        for (int c = 0; c < 9; ++c) {
            if (!on_board_rc(r, c)) continue;
            t.dist[r][c] = std::max({std::abs(r - 4), std::abs(c - 4), std::abs(r + c - 8)});
            int best = 999;
            for (int d = 0; d < 6; ++d) {
                int steps = 0, cr = r, cc = c;
                while (on_board_rc(cr, cc)) {
                    cr += DR[d];
                    cc += DC[d];
                    ++steps;
                }
                if (steps < best) {
                    best = steps;
                    t.edge_dir[r][c] = d;
                }
            }
        }
    return t;
}();

struct Marbles {
    int n = 0;
    int r[14] = {}, c[14] = {};
    bool at[9][9] = {};
};

Marbles marbles_of(u128 bb) {
    Marbles m;
    for (; bb && m.n < 14; bb &= bb - 1) {
        const int s = lsb(bb);
        m.r[m.n] = row_of(s);
        m.c[m.n] = col_of(s);
        m.at[m.r[m.n]][m.c[m.n]] = true;
        ++m.n;
    }
    return m;
}

double center_score(const Marbles& m) {
    int s = 0;
    for (int i = 0; i < m.n; ++i) s += 4 - T.dist[m.r[i]][m.c[i]];
    return s / 36.0;
}

double cohesion_score(const Marbles& m) {
    double s = 0;
    for (int i = 0; i < m.n; ++i)
        for (int j = i + 1; j < m.n; ++j) {
            const int d = hex_dist(m.r[i], m.c[i], m.r[j], m.c[j]);
            if (d > 0) s += 1.0 / d;
        }
    return s / 55.167;
}

double edge_attack_score(const Marbles& mine, const Marbles& opp) {
    double s = 0;
    for (int i = 0; i < mine.n; ++i)
        for (int j = 0; j < opp.n; ++j) {
            if (T.dist[opp.r[j]][opp.c[j]] < 3) continue;
            const int d = hex_dist(mine.r[i], mine.c[i], opp.r[j], opp.c[j]);
            if (d <= 2) s += d == 1 ? 3.0 : 1.0;
        }
    return s / 42.0;
}

double pushing_direction_score(const Marbles& mine, const Marbles& opp) {
    double s = 0;
    for (int j = 0; j < opp.n; ++j) {
        const int d = T.edge_dir[opp.r[j]][opp.c[j]];
        const int fr = -DR[d], fc = -DC[d];  // from the edge towards the opponent marble
        int cr = opp.r[j] + fr, cc = opp.c[j] + fc, consecutive = 0;
        for (int k = 0; k < 3; ++k) {
            if (!on_board_rc(cr, cc) || !mine.at[cr][cc]) break;
            s += ++consecutive;
            cr += fr;
            cc += fc;
        }
    }
    return s / std::max(opp.n, 1);
}

constexpr double CAPTURE_W = 1.0, CENTER_W = 2.0, COHESION_W = 0.3;
constexpr double EDGE_ATTACK_MIN = 0.0, EDGE_ATTACK_MAX = 0.5, PUSH_DIR_MIN = 0.0, PUSH_DIR_MAX = 0.5;

}  // namespace

double evaluate_gus_white(const Position& p, bool website_rule) {
    const Marbles black = marbles_of(p.bb[BLACK]), white = marbles_of(p.bb[WHITE]);
    const double b_center = center_score(black), w_center = center_score(white);

    // GusHeuristic._adjust_weights: grandMaster.py checks black's centre advantage; the website
    // checks the side to move's.
    const bool white_view = website_rule && p.side == WHITE;
    const double my_center = white_view ? w_center : b_center, opp_center = white_view ? b_center : w_center;
    double center_w = CENTER_W, edge_w = EDGE_ATTACK_MIN, push_w = PUSH_DIR_MIN;
    const double advantage = std::max(0.0, my_center - opp_center);
    if (my_center > 0.4 && advantage > 0.1) {
        const double advantage_factor = std::min(1.0, advantage / 0.3);
        const double center_factor = std::min(1.0, (my_center - 0.4) / 0.4);
        const double scaling = 0.7 * center_factor + 0.3 * advantage_factor;
        center_w = CENTER_W * (1.0 - 0.5 * scaling);
        edge_w = EDGE_ATTACK_MIN + (EDGE_ATTACK_MAX - EDGE_ATTACK_MIN) * scaling;
        push_w = PUSH_DIR_MIN + (PUSH_DIR_MAX - PUSH_DIR_MIN) * scaling;
    }

    double black_adv = (black.n - white.n) * CAPTURE_W + (b_center - w_center) * center_w +
                       (cohesion_score(black) - cohesion_score(white)) * COHESION_W;
    if (edge_w > 0) black_adv += (edge_attack_score(black, white) - edge_attack_score(white, black)) * edge_w;
    if (push_w > 0)
        black_adv += (pushing_direction_score(black, white) - pushing_direction_score(white, black)) * push_w;
    return -black_adv;
}

}  // namespace abalone
