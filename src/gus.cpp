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

// The website lists the directions in another order: (1,0), (1,-1), (0,-1), (-1,0), (-1,1), (0,1),
// i.e. indices 2, 3, 4, 5, 0, 1 of DR/DC. It matters for ties in the nearest edge.
constexpr int WEB_ORDER[6] = {2, 3, 4, 5, 0, 1};

struct Tables {
    int dist[9][9]{};          // distance from the centre (E5)
    int edge_dir[9][9]{};      // direction to the nearest edge (the first in DR/DC order on ties)
    int web_edge_dir[9][9]{};  // the same, first in the website's order on ties
};

const Tables T = [] {
    Tables t;
    for (int r = 0; r < 9; ++r)
        for (int c = 0; c < 9; ++c) {
            if (!on_board_rc(r, c)) continue;
            t.dist[r][c] = std::max({std::abs(r - 4), std::abs(c - 4), std::abs(r + c - 8)});
            int steps[6];
            for (int d = 0; d < 6; ++d) {
                int n = 0, cr = r, cc = c;
                while (on_board_rc(cr, cc)) {
                    cr += DR[d];
                    cc += DC[d];
                    ++n;
                }
                steps[d] = n;
            }
            int best = 999, web_best = 999;
            for (int d = 0; d < 6; ++d)
                if (steps[d] < best) best = steps[d], t.edge_dir[r][c] = d;
            for (int d : WEB_ORDER)
                if (steps[d] < web_best) web_best = steps[d], t.web_edge_dir[r][c] = d;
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

double pushing_direction_score(const Marbles& mine, const Marbles& opp, bool web) {
    double s = 0;
    for (int j = 0; j < opp.n; ++j) {
        const int d = web ? T.web_edge_dir[opp.r[j]][opp.c[j]] : T.edge_dir[opp.r[j]][opp.c[j]];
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

// The website's beginner terms (levels 1-4). Each is black's value minus white's, times its weight.
double aggression_score(const Marbles& mine, const Marbles& opp) {  // closeness to the opponent
    if (opp.n == 0 || mine.n == 0) return 0;
    double s = 0;
    for (int i = 0; i < mine.n; ++i) {
        int best = 999;
        for (int j = 0; j < opp.n; ++j) best = std::min(best, hex_dist(mine.r[i], mine.c[i], opp.r[j], opp.c[j]));
        s += (8 - best) / 8.0;
    }
    return s / mine.n;
}

double forward_score(const Marbles& m, bool black) {  // black starts at the bottom (row A = r 8)
    if (m.n == 0) return 0;
    double s = 0;
    for (int i = 0; i < m.n; ++i) s += black ? (8 - m.r[i]) / 8.0 : m.r[i] / 8.0;
    return s / m.n;
}

double self_danger_score(const Marbles& m) {  // marbles near the edge
    int s = 0;
    for (int i = 0; i < m.n; ++i)
        if (T.dist[m.r[i]][m.c[i]] >= 3) s += T.dist[m.r[i]][m.c[i]] - 2;
    return s / 28.0;
}

double isolated_score(const Marbles& m) {  // marbles with no neighbour of the same colour
    int n = 0;
    for (int i = 0; i < m.n; ++i) {
        bool ally = false;
        for (int j = 0; j < m.n && !ally; ++j) ally = j != i && hex_dist(m.r[i], m.c[i], m.r[j], m.c[j]) <= 1;
        n += !ally;
    }
    return n / 14.0;
}

struct Level {
    double center, cohesion, edge_max, push_max, aggression, forward, self_danger, isolated;
};

// DIFFICULTY_PRESETS in playabalone.com's minimax-ai.js (capture weight 1 at every level).
constexpr Level LEVELS[9] = {
    {2.0, 0.3, 0.5, 0.5, 0, 0, 0, 0},           // 0: grandMaster.py (= level 8)
    {0.5, 0.10, 0, 0, 0.4, 0.5, 0.1, 0.2},      // 1 Rookie Riley (also 15% random moves)
    {0.6, 0.15, 0, 0, 0.25, 0.3, 0.05, 0.1},    // 2 (10% random)
    {0.65, 0.18, 0, 0, 0.15, 0.1, 0, 0.05},     // 3 (8% random)
    {0.7, 0.2, 0, 0, 0.1, 0, 0, 0},             // 4 (5% random)
    {0.5, 0.1, 0.5, 0.5, 0, 0, 0, 0},           // 5 Brainy Blair
    {2.0, 0.3, 0.5, 0.5, 0, 0, 0, 0},           // 6
    {2.0, 0.3, 0.5, 0.5, 0, 0, 0, 0},           // 7 (depth 2)
    {2.0, 0.3, 0.5, 0.5, 0, 0, 0, 0},           // 8 Grandmaster Gus (depth 3)
};

}  // namespace

double evaluate_gus_white(const Position& p, bool website_rule, int level) {
    const Level& L = LEVELS[website_rule && level >= 1 && level <= 8 ? level : 0];
    const Marbles black = marbles_of(p.bb[BLACK]), white = marbles_of(p.bb[WHITE]);
    const double b_center = center_score(black), w_center = center_score(white);

    // adjustWeights: grandMaster.py checks black's centre advantage; the website checks the side
    // to move's.
    const bool white_view = website_rule && p.side == WHITE;
    const double my_center = white_view ? w_center : b_center, opp_center = white_view ? b_center : w_center;
    double center_w = L.center, edge_w = 0, push_w = 0;
    const double advantage = std::max(0.0, my_center - opp_center);
    if (my_center > 0.4 && advantage > 0.1) {
        const double advantage_factor = std::min(1.0, advantage / 0.3);
        const double center_factor = std::min(1.0, (my_center - 0.4) / 0.4);
        const double scaling = 0.7 * center_factor + 0.3 * advantage_factor;
        center_w = L.center * (1.0 - 0.5 * scaling);
        edge_w = L.edge_max * scaling;
        push_w = L.push_max * scaling;
    }

    double black_adv = (black.n - white.n) * 1.0 + (b_center - w_center) * center_w +
                       (cohesion_score(black) - cohesion_score(white)) * L.cohesion;
    if (edge_w > 0) black_adv += (edge_attack_score(black, white) - edge_attack_score(white, black)) * edge_w;
    if (push_w > 0)
        black_adv += (pushing_direction_score(black, white, website_rule) -
                      pushing_direction_score(white, black, website_rule)) * push_w;
    if (L.aggression) black_adv += (aggression_score(black, white) - aggression_score(white, black)) * L.aggression;
    if (L.forward) black_adv += (forward_score(black, true) - forward_score(white, false)) * L.forward;
    if (L.self_danger) black_adv += (self_danger_score(black) - self_danger_score(white)) * L.self_danger;
    if (L.isolated) black_adv += (isolated_score(black) - isolated_score(white)) * L.isolated;
    return -black_adv;
}

}  // namespace abalone
