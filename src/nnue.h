// NNUE evaluation: a small neural network whose first layer is updated
// incrementally as moves are made.
//
// Inputs: 2 x 61 on/off features seen from one side's perspective: "my marble on
// cell i" and "opponent marble on cell i". White's perspective rotates the board
// 180 degrees (cell i -> 60 - i), so both colours see the board the same way.
//
// Network:  122 -> H (shared by both perspectives, clipped ReLU)
//           [side to move's H, other side's H] -> 32 (clipped ReLU) -> 1
// The output is a score for the side to move in the search's units (EVAL_SCALE).
//
// Weights come from nnue/train.py (see nnue/README.md for the file format).
#pragma once

#include <array>
#include <istream>
#include <string>
#include <vector>

#include "board.h"

namespace abalone {

constexpr int NUM_CELLS = 61;
constexpr int NNUE_INPUTS = 2 * NUM_CELLS;
constexpr int NNUE_MAX_H = 512;
constexpr int NNUE_H2 = 32;

// Board cells numbered 0-60 in row-major order (row I first). -1 for padding squares.
extern const std::array<int, NUM_SQ> CELL_OF_SQ;
// A bitboard as a 61-bit mask over cell numbers (the training data format).
u64 to_cells(u128 bb);

struct Accumulator {
    alignas(64) float v[2][NNUE_MAX_H];  // [perspective][hidden]
};

class Network {
public:
    bool load(const std::string& path, std::string& error);
    // Same, from a stream (path is only used in error messages).
    bool load(std::istream& in, const std::string& path, std::string& error);
    int hidden() const { return h_; }

    void refresh(const Position& p, Accumulator& acc) const;
    // acc_child = acc_parent updated for the marbles that changed between the two positions.
    void update(const Accumulator& parent_acc, const Position& parent, const Position& child,
                Accumulator& child_acc) const;
    // Score for the side to move, in search units.
    float forward(const Accumulator& acc, int side) const;

    // Full evaluation without an accumulator (slow; for tools and tests).
    float evaluate(const Position& p) const;

private:
    static int feature(int perspective, int colour, int cell) {
        return (colour == perspective ? 0 : NUM_CELLS) + (perspective == WHITE ? NUM_CELLS - 1 - cell : cell);
    }
    void add_row(float* acc, int f, float sign) const;

    int h_ = 0;
    std::vector<float> w1_;  // [NNUE_INPUTS][h]
    std::vector<float> b1_;  // [h]
    std::vector<float> w2_;  // [2h][NNUE_H2] (transposed from the file's [NNUE_H2][2h] when loading)
    std::vector<float> b2_;  // [NNUE_H2]
    std::vector<float> w3_;  // [NNUE_H2]
    float b3_ = 0;
};

}  // namespace abalone
