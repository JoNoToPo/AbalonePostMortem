#include "nnue.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace abalone {

const std::array<int, NUM_SQ> CELL_OF_SQ = [] {
    std::array<int, NUM_SQ> t{};
    t.fill(-1);
    int n = 0;
    for (int r = 0; r <= 8; ++r)
        for (int c = 0; c <= 8; ++c)
            if (on_board_rc(r, c)) t[sq_of(r, c)] = n++;
    return t;
}();

u64 to_cells(u128 bb) {
    u64 out = 0;
    for (; bb; bb &= bb - 1) out |= u64{1} << CELL_OF_SQ[lsb(bb)];
    return out;
}

namespace {

constexpr char MAGIC[4] = {'A', 'B', 'N', 'N'};
constexpr std::uint32_t VERSION = 1;

bool read_floats(std::istream& f, std::vector<float>& out, size_t n) {
    out.resize(n);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(float))));
}

inline float crelu(float x) { return std::min(std::max(x, 0.0f), 1.0f); }

}  // namespace

bool Network::load(const std::string& path, std::string& error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        error = "cannot open " + path;
        return false;
    }
    return load(f, path, error);
}

bool Network::load(std::istream& f, const std::string& path, std::string& error) {
    char magic[4];
    std::uint32_t header[4];  // version, inputs, h, h2
    if (!f.read(magic, 4) || std::memcmp(magic, MAGIC, 4) != 0) {
        error = path + " is not an Abalone NNUE file";
        return false;
    }
    if (!f.read(reinterpret_cast<char*>(header), sizeof(header))) {
        error = path + ": truncated header";
        return false;
    }
    if (header[0] != VERSION || header[1] != NNUE_INPUTS || header[3] != NNUE_H2 || header[2] == 0 ||
        header[2] > NNUE_MAX_H) {
        error = path + ": unsupported network shape";
        return false;
    }
    h_ = static_cast<int>(header[2]);
    std::vector<float> b3;
    if (!read_floats(f, w1_, size_t(NNUE_INPUTS) * h_) || !read_floats(f, b1_, h_) ||
        !read_floats(f, w2_, size_t(NNUE_H2) * 2 * h_) || !read_floats(f, b2_, NNUE_H2) ||
        !read_floats(f, w3_, NNUE_H2) || !read_floats(f, b3, 1)) {
        error = path + ": truncated weights";
        return false;
    }
    b3_ = b3[0];
    // Transpose W2 to [2h][H2] so the forward pass runs over the 32 outputs (vectorizes) and can skip
    // the many inputs that the clipped ReLU makes zero.
    std::vector<float> t(w2_.size());
    for (int o = 0; o < NNUE_H2; ++o)
        for (int i = 0; i < 2 * h_; ++i) t[size_t(i) * NNUE_H2 + o] = w2_[size_t(o) * 2 * h_ + i];
    w2_.swap(t);
    return true;
}

void Network::add_row(float* acc, int f, float sign) const {
    const float* row = &w1_[size_t(f) * h_];
    for (int i = 0; i < h_; ++i) acc[i] += sign * row[i];
}

void Network::refresh(const Position& p, Accumulator& acc) const {
    for (int persp = 0; persp < 2; ++persp) {
        float* a = acc.v[persp];
        std::copy(b1_.begin(), b1_.end(), a);
        for (int colour = 0; colour < 2; ++colour)
            for (u128 x = p.bb[colour]; x; x &= x - 1) add_row(a, feature(persp, colour, CELL_OF_SQ[lsb(x)]), 1.0f);
    }
}

void Network::update(const Accumulator& parent_acc, const Position& parent, const Position& child,
                     Accumulator& child_acc) const {
    for (int persp = 0; persp < 2; ++persp) {
        float* a = child_acc.v[persp];
        std::copy(parent_acc.v[persp], parent_acc.v[persp] + h_, a);
        for (int colour = 0; colour < 2; ++colour) {
            const u128 removed = parent.bb[colour] & ~child.bb[colour];
            const u128 added = child.bb[colour] & ~parent.bb[colour];
            for (u128 x = removed; x; x &= x - 1) add_row(a, feature(persp, colour, CELL_OF_SQ[lsb(x)]), -1.0f);
            for (u128 x = added; x; x &= x - 1) add_row(a, feature(persp, colour, CELL_OF_SQ[lsb(x)]), 1.0f);
        }
    }
}

float Network::forward(const Accumulator& acc, int side) const {
    alignas(64) float h[NNUE_H2];
    std::copy(b2_.begin(), b2_.end(), h);
    for (int half = 0; half < 2; ++half) {
        const float* a = acc.v[half == 0 ? side : 1 - side];
        const float* w = &w2_[size_t(half) * h_ * NNUE_H2];
        for (int i = 0; i < h_; ++i) {
            const float x = crelu(a[i]);
            if (x == 0.0f) continue;
            const float* row = w + size_t(i) * NNUE_H2;
            for (int o = 0; o < NNUE_H2; ++o) h[o] += x * row[o];
        }
    }
    float out = b3_;
    for (int o = 0; o < NNUE_H2; ++o) out += w3_[o] * crelu(h[o]);
    return out;
}

float Network::evaluate(const Position& p) const {
    Accumulator acc;
    refresh(p, acc);
    return forward(acc, p.side);
}

}  // namespace abalone
