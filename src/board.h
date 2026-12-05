// Bitboard Abalone board.
//
// Layout: the 61-cell hex board sits inside a padded 11x11 grid (one ring of
// off-board cells around it), stored in a 128-bit integer per colour. Row r and
// column c use the same axial coordinates as the Python project's board.py
// (0 <= r, c <= 8 and 4 <= r + c <= 12), so square index = (r + 1) * 11 + (c + 1).
// With that layout every hex direction is a fixed shift (+-1, +-10, +-11) and
// the padding ring makes "pushed off the edge" a mask test.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace abalone {

using u64 = std::uint64_t;
using u128 = unsigned __int128;

constexpr int STRIDE = 11;
constexpr int NUM_SQ = STRIDE * STRIDE;  // 121 padded squares
constexpr int BLACK = 0;
constexpr int WHITE = 1;
constexpr int START_MARBLES = 14;
constexpr int LOSS_MARBLES = 8;  // a side with 8 marbles left has lost (6 pushed off)
constexpr int MAX_MOVES = 256;

// Directions in the order of the Python project's clock codes 1, 3, 5, 7, 9, 11.
constexpr std::array<int, 6> DIR_CODE = {1, 3, 5, 7, 9, 11};
constexpr std::array<int, 6> DIR_DR = {-1, 0, 1, 1, 0, -1};
constexpr std::array<int, 6> DIR_DC = {1, 1, 0, -1, -1, 0};
constexpr std::array<int, 6> DIR_OFF = {-10, 1, 11, 10, -1, -11};
constexpr int opposite_dir(int d) { return (d + 3) % 6; }

constexpr int sq_of(int r, int c) { return (r + 1) * STRIDE + (c + 1); }
constexpr int row_of(int s) { return s / STRIDE - 1; }
constexpr int col_of(int s) { return s % STRIDE - 1; }
constexpr bool on_board_rc(int r, int c) {
    return r >= 0 && r <= 8 && c >= 0 && c <= 8 && r + c >= 4 && r + c <= 12;
}
constexpr u128 bit(int s) { return static_cast<u128>(1) << s; }

inline u128 shift(u128 x, int off) { return off >= 0 ? (x << off) : (x >> -off); }

inline int popcount(u128 x) {
    return __builtin_popcountll(static_cast<u64>(x)) + __builtin_popcountll(static_cast<u64>(x >> 64));
}

inline int lsb(u128 x) {
    u64 lo = static_cast<u64>(x);
    return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll(static_cast<u64>(x >> 64));
}

// Precomputed masks and tables, built once at startup.
struct Tables {
    u128 valid = 0;    // the 61 board cells
    u128 offring = 0;  // padding cells inside the 11x11 grid
    std::array<int, NUM_SQ> dist{};  // hex distance from the centre (0-4), -1 off board
    std::array<std::array<u64, NUM_SQ>, 2> zobrist{};
    u64 side_key = 0;
    std::array<u64, 256> turn_key{};
    Tables();
};
extern const Tables T;

struct Move {
    enum Kind : std::uint8_t { NONE = 0, INLINE = 1, SIDE = 2 };
    std::uint8_t kind = NONE;
    std::uint8_t dir = 0;     // 0-5, index into DIR_*
    std::uint8_t a = 0;       // inline: back marble; side: first marble
    std::uint8_t b = 0;       // inline: front marble; side: last marble
    std::uint8_t k = 0;       // marbles moved (1-3)
    std::uint8_t pushed = 0;  // inline: opponent marbles pushed (0-2)
    std::uint8_t capture = 0; // 1 if an opponent marble goes off the board
    std::uint8_t axis = 0;    // side: direction from a to b

    bool operator==(const Move& o) const { return kind == o.kind && dir == o.dir && a == o.a && b == o.b; }
    bool is_null() const { return kind == NONE; }
    std::uint32_t pack() const { return kind | (dir << 2) | (a << 5) | (b << 12); }
};

struct Position {
    std::array<u128, 2> bb{};  // marbles per colour
    int side = BLACK;          // side to move
    u64 hash = 0;              // board + side to move (no turn number)

    int count(int color) const { return popcount(bb[color]); }
    u128 empty() const { return T.valid & ~(bb[0] | bb[1]); }
    void rehash();
};

// Move generation. Writes every legal move to out and returns how many there are.
int generate_moves(const Position& p, Move* out);
// Only moves that push an opponent marble off the board.
int generate_captures(const Position& p, Move* out);
// Copy-make: returns the position after the move.
Position make_move(const Position& p, const Move& m);

// Text formats shared with the Python project.
std::string square_name(int s);                 // e.g. "C3"
int parse_square(const std::string& name);      // -1 if invalid
std::string move_to_string(const Move& m);      // "i C3 3" or "s C3 C4 5"
Move parse_move(const Position& p, const std::string& text);  // NONE if not legal here
std::string position_to_string(const Position& p);            // "b A1b,A2b,..."
bool parse_position(const std::string& text, Position& out);  // accepts the one-line or .input form
Position start_position(const std::string& layout);           // "standard", "german", "belgian"
bool is_layout_name(const std::string& name);
// A random legal start with 14 marbles each, grown as clusters in the style of the Belgian Daisy:
// a colour may have one or two clusters, and clusters may sit on opposite sides of the board.
// Deterministic for a given seed.
Position random_daisy_position(std::uint64_t seed);
void print_board(const Position& p);

}  // namespace abalone
