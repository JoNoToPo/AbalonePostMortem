// Port of grandMaster.py (GusHeuristic: the "Grandmaster Gus" heuristic that the Python
// project ported from the Abalone website's JS AI, level 8 weights), so the engine can
// play it with the same search as the other evaluations.
#pragma once

#include "board.h"

namespace abalone {

// Score from white's point of view, in the same units as GusHeuristic.calculate.
// Won and lost positions are left to the search.
// website_rule: shift the weights by the centre advantage of the side to move, as the
// playabalone.com JS does, instead of always black's (as grandMaster.py does), and break ties in
// the nearest edge in the website's direction order.
// level: with website_rule, the website's level 1-8 weights (DIFFICULTY_PRESETS); 8 = Gus.
double evaluate_gus_white(const Position& p, bool website_rule = false, int level = 8);

}  // namespace abalone
