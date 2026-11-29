// Port of grandMaster.py (GusHeuristic: the "Grandmaster Gus" heuristic that the Python
// project ported from the Abalone website's JS AI, level 8 weights), so the engine can
// play it with the same search as the other evaluations.
#pragma once

#include "board.h"

namespace abalone {

// Score from white's point of view, in the same units as GusHeuristic.calculate.
// Won and lost positions are left to the search.
double evaluate_gus_white(const Position& p);

}  // namespace abalone
