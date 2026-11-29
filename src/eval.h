// Port of jonathan_heuristic.py (with the capture-count phase fix), so the
// Python project's weight files can be used unchanged.
#pragma once

#include <array>
#include <string>

#include "board.h"

namespace abalone {

constexpr int NUM_FEATURES = 8;
enum Phase { START = 0, MID = 1, END = 2 };

struct Weights {
    std::array<std::array<double, NUM_FEATURES>, 3> w{};  // [phase][feature]
    bool gus = false;      // evaluate with Grandmaster Gus (gus.h) instead of these weights
    bool gus_web = false;  // ...with the website's weight rule (--eval gus-web)
    int gus_level = 8;     // ...and the website's level 1-8 weights (--eval web1..web8)
};

// Reads start_game_weights / mid_game_weights / end_game_weights from a JSON weight file.
bool load_weights(const std::string& path, Weights& out, std::string& error);
// Same, from the JSON text itself.
bool parse_weights(const std::string& text, Weights& out, std::string& error);

// The eight features from JonathanHeuristic.get_features, white minus black.
std::array<double, NUM_FEATURES> features(const Position& p);

Phase game_phase(int move_number, int white_captures, int black_captures);

// Score from white's point of view, in the same units as the Python heuristic.
double evaluate_white(const Position& p, int move_number, const Weights& w);

}  // namespace abalone
