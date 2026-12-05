#include "board.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>

namespace abalone {

Tables::Tables() {
    dist.fill(-1);
    for (int r = -1; r <= 9; ++r) {
        for (int c = -1; c <= 9; ++c) {
            int s = sq_of(r, c);
            if (on_board_rc(r, c)) {
                valid |= bit(s);
                dist[s] = std::max({std::abs(r - 4), std::abs(c - 4), std::abs(r + c - 8)});
            } else {
                offring |= bit(s);
            }
        }
    }
    std::mt19937_64 rng(0xAB4A10E);
    for (auto& colour : zobrist)
        for (auto& key : colour) key = rng();
    side_key = rng();
    for (auto& key : turn_key) key = rng();
}

const Tables T;

void Position::rehash() {
    hash = 0;
    for (int c = 0; c < 2; ++c)
        for (u128 x = bb[c]; x; x &= x - 1) hash ^= T.zobrist[c][lsb(x)];
    if (side == WHITE) hash ^= T.side_key;
}

namespace {

template <bool CapturesOnly>
int generate(const Position& p, Move* out) {
    int n = 0;
    const u128 own = p.bb[p.side];
    const u128 opp = p.bb[1 - p.side];
    const u128 empty = T.valid & ~(own | opp);
    const u128 empty_or_off = empty | T.offring;

    // Inline moves: a line of k own marbles moving along its own axis.
    // g[k] has a bit on the FRONT marble of every k-long own line facing direction d.
    for (int d = 0; d < 6; ++d) {
        const int o = DIR_OFF[d];
        const u128 g1 = own;
        const u128 g2 = own & shift(own, o);
        const u128 g3 = g2 & shift(own, 2 * o);
        const u128 groups[3] = {g1, g2, g3};
        for (int k = 1; k <= 3; ++k) {
            const u128 target = shift(groups[k - 1], o);  // the cell in front of each line
            if (!CapturesOnly) {
                for (u128 m = target & empty; m; m &= m - 1) {
                    int t = lsb(m), front = t - o;
                    out[n++] = Move{Move::INLINE, (std::uint8_t)d, (std::uint8_t)(front - (k - 1) * o),
                                    (std::uint8_t)front, (std::uint8_t)k, 0, 0, 0};
                }
            }
            if (k >= 2) {
                // Push one opponent marble: the cell behind it must be empty or off the board.
                u128 p1 = target & opp & shift(empty_or_off, -o);
                if (CapturesOnly) p1 &= shift(T.offring, -o);
                for (u128 m = p1; m; m &= m - 1) {
                    int t = lsb(m), front = t - o;
                    bool cap = (T.offring >> (t + o)) & 1;
                    out[n++] = Move{Move::INLINE, (std::uint8_t)d, (std::uint8_t)(front - (k - 1) * o),
                                    (std::uint8_t)front, (std::uint8_t)k, 1, (std::uint8_t)cap, 0};
                }
            }
            if (k == 3) {
                // Push two opponent marbles.
                u128 p2 = target & opp & shift(opp, -o) & shift(empty_or_off, -2 * o);
                if (CapturesOnly) p2 &= shift(T.offring, -2 * o);
                for (u128 m = p2; m; m &= m - 1) {
                    int t = lsb(m), front = t - o;
                    bool cap = (T.offring >> (t + 2 * o)) & 1;
                    out[n++] = Move{Move::INLINE, (std::uint8_t)d, (std::uint8_t)(front - 2 * o),
                                    (std::uint8_t)front, 3, 2, (std::uint8_t)cap, 0};
                }
            }
        }
    }
    if (CapturesOnly) return n;

    // Sidestep (broadside) moves: a line of 2 or 3 moving sideways into empty cells.
    // Lines are enumerated along the three axes the Python generator uses, from the first marble.
    constexpr int AXES[3] = {1, 5, 0};  // directions (0,1), (-1,0), (-1,1)
    for (int a : AXES) {
        const int ao = DIR_OFF[a];
        const u128 pair = own & shift(own, -ao);           // bit s: s and s+ao are own
        const u128 triple = pair & shift(own, -2 * ao);    // bit s: s, s+ao, s+2ao are own
        for (int d = 0; d < 6; ++d) {
            if (d == a || d == opposite_dir(a)) continue;
            const int o = DIR_OFF[d];
            const u128 f0 = shift(empty, -o);
            const u128 f1 = shift(empty, -(o + ao));
            const u128 f2 = shift(empty, -(o + 2 * ao));
            for (u128 m = pair & f0 & f1; m; m &= m - 1) {
                int s = lsb(m);
                out[n++] = Move{Move::SIDE, (std::uint8_t)d, (std::uint8_t)s, (std::uint8_t)(s + ao), 2, 0, 0,
                                (std::uint8_t)a};
            }
            for (u128 m = triple & f0 & f1 & f2; m; m &= m - 1) {
                int s = lsb(m);
                out[n++] = Move{Move::SIDE, (std::uint8_t)d, (std::uint8_t)s, (std::uint8_t)(s + 2 * ao), 3, 0, 0,
                                (std::uint8_t)a};
            }
        }
    }
    return n;
}

}  // namespace

int generate_moves(const Position& p, Move* out) { return generate<false>(p, out); }
int generate_captures(const Position& p, Move* out) { return generate<true>(p, out); }

Position make_move(const Position& p, const Move& m) {
    Position q = p;
    const int us = p.side, them = 1 - p.side;
    const int o = DIR_OFF[m.dir];
    if (m.kind == Move::INLINE) {
        // Moving a line one step = remove the back marble, add one in front.
        const int t = m.b + o;
        q.bb[us] ^= bit(m.a) | bit(t);
        q.hash ^= T.zobrist[us][m.a] ^ T.zobrist[us][t];
        if (m.pushed) {
            // Pushed opponent line: the marble at t moves to the far end (or off the board).
            const int dest = t + m.pushed * o;
            q.bb[them] ^= bit(t);
            q.hash ^= T.zobrist[them][t];
            if (!m.capture) {
                q.bb[them] |= bit(dest);
                q.hash ^= T.zobrist[them][dest];
            }
        }
    } else {
        const int ao = DIR_OFF[m.axis];
        for (int i = 0; i < m.k; ++i) {
            const int s = m.a + i * ao;
            q.bb[us] ^= bit(s) | bit(s + o);
            q.hash ^= T.zobrist[us][s] ^ T.zobrist[us][s + o];
        }
    }
    q.side = them;
    q.hash ^= T.side_key;
    return q;
}

std::string square_name(int s) {
    std::string out;
    out += static_cast<char>('A' + (8 - row_of(s)));
    out += std::to_string(col_of(s) + 1);
    return out;
}

int parse_square(const std::string& name) {
    if (name.size() < 2) return -1;
    char letter = static_cast<char>(std::toupper(static_cast<unsigned char>(name[0])));
    int r = 8 - (letter - 'A');
    int c = name[1] - '1';
    if (!on_board_rc(r, c)) return -1;
    return sq_of(r, c);
}

std::string move_to_string(const Move& m) {
    if (m.kind == Move::INLINE) return "i " + square_name(m.a) + " " + std::to_string(DIR_CODE[m.dir]);
    if (m.kind == Move::SIDE)
        return "s " + square_name(m.a) + " " + square_name(m.b) + " " + std::to_string(DIR_CODE[m.dir]);
    return "none";
}

Move parse_move(const Position& p, const std::string& text) {
    Move moves[MAX_MOVES];
    int n = generate_moves(p, moves);
    std::string want = text;
    std::transform(want.begin(), want.end(), want.begin(), [](unsigned char ch) { return std::toupper(ch); });
    for (int i = 0; i < n; ++i) {
        std::string have = move_to_string(moves[i]);
        std::transform(have.begin(), have.end(), have.begin(), [](unsigned char ch) { return std::toupper(ch); });
        if (have == want) return moves[i];
    }
    return Move{};
}

std::string position_to_string(const Position& p) {
    std::string out = p.side == WHITE ? "w " : "b ";
    bool first = true;
    for (int c : {BLACK, WHITE}) {
        for (u128 x = p.bb[c]; x; x &= x - 1) {
            if (!first) out += ",";
            first = false;
            out += square_name(lsb(x));
            out += c == WHITE ? 'w' : 'b';
        }
    }
    return out;
}

bool parse_position(const std::string& text, Position& out) {
    Position p;
    bool have_side = false;
    std::string token;
    std::string cleaned = text;
    std::replace(cleaned.begin(), cleaned.end(), ',', ' ');
    std::istringstream in(cleaned);
    while (in >> token) {
        if (token == "b" || token == "w") {
            p.side = token == "w" ? WHITE : BLACK;
            have_side = true;
            continue;
        }
        if (token.size() < 3) return false;
        int s = parse_square(token.substr(0, token.size() - 1));
        char colour = token.back();
        if (s < 0 || (colour != 'b' && colour != 'w')) return false;
        p.bb[colour == 'w' ? WHITE : BLACK] |= bit(s);
    }
    if (!have_side) return false;
    p.rehash();
    out = p;
    return true;
}

bool is_layout_name(const std::string& name) {
    return name == "standard" || name == "german" || name == "belgian";
}

Position start_position(const std::string& layout) {
    // Same starting positions as the Python project's .input files.
    const char* text =
        layout == "german"
            ? "b B1b,B2b,C1b,C2b,C3b,D2b,D3b,F7b,F8b,G7b,G8b,G9b,H8b,H9b,"
              "B5w,B6w,C5w,C6w,C7w,D6w,D7w,F3w,F4w,G3w,G4w,G5w,H4w,H5w"
        : layout == "belgian"
            ? "b A1b,A2b,B1b,B2b,B3b,C2b,C3b,G7b,G8b,H7b,H8b,H9b,I8b,I9b,"
              "A4w,A5w,B4w,B5w,B6w,C5w,C6w,G4w,G5w,H4w,H5w,H6w,I5w,I6w"
            : "b I5w,I6w,I7w,I8w,I9w,H4w,H5w,H6w,H7w,H8w,H9w,G5w,G6w,G7w,"
              "A1b,A2b,A3b,A4b,A5b,B1b,B2b,B3b,B4b,B5b,B6b,C3b,C4b,C5b";
    Position p;
    parse_position(text, p);
    return p;
}

// Hex distance between two cells (0-8 on this board).
static int cell_distance(int a, int b) {
    int dr = row_of(a) - row_of(b), dc = col_of(a) - col_of(b);
    return (std::abs(dr) + std::abs(dc) + std::abs(dr + dc)) / 2;
}

Position random_daisy_position(std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int> cells;
    for (int s = 0; s < NUM_SQ; ++s)
        if ((T.valid >> s) & 1) cells.push_back(s);
    auto is_free = [](const Position& q, int s) { return ((T.valid >> s) & 1) && !((q.bb[0] | q.bb[1]) >> s & 1); };
    auto pick_free = [&](const Position& q, int min_dist_from, int far_from) {
        // A random empty cell; if far_from >= 0, at least min_dist_from away from it when possible.
        std::vector<int> ok, any;
        for (int s : cells) {
            if (!is_free(q, s)) continue;
            any.push_back(s);
            if (far_from < 0 || cell_distance(s, far_from) >= min_dist_from) ok.push_back(s);
        }
        const auto& pool = ok.empty() ? any : ok;
        return pool[rng() % pool.size()];
    };

    for (;;) {  // retry until the start has at least one legal move
        Position p;
        std::array<std::vector<int>, 2> marbles;
        auto place = [&](int colour, int s) {
            p.bb[colour] |= bit(s);
            marbles[colour].push_back(s);
        };

        // One seed per colour, the white seed on the opposite side half the time.
        const int first = pick_free(p, 0, -1);
        place(BLACK, first);
        const bool opposite = rng() % 2 == 0;
        place(WHITE, pick_free(p, 6, opposite ? first : -1));
        // Half the time each colour gets a second cluster, opposite its first one.
        for (int c = 0; c < 2; ++c)
            if (rng() % 2 == 0) place(c, pick_free(p, 6, marbles[c][0]));

        // Grow the clusters: each new marble is placed next to a marble of its colour.
        int turn = static_cast<int>(rng() % 2);
        while (p.count(BLACK) < START_MARBLES || p.count(WHITE) < START_MARBLES) {
            const int c = turn;
            turn ^= 1;
            if (p.count(c) >= START_MARBLES) continue;
            bool placed = false;
            for (int t = 0; t < 200 && !placed; ++t) {
                const int from = marbles[c][rng() % marbles[c].size()];
                const int n = from + DIR_OFF[rng() % 6];
                if (is_free(p, n)) {
                    place(c, n);
                    placed = true;
                }
            }
            if (!placed) place(c, pick_free(p, 0, -1));
        }

        p.side = BLACK;
        p.rehash();
        Move moves[MAX_MOVES];
        if (generate_moves(p, moves) > 0) return p;
    }
}

void print_board(const Position& p) {
    static const char* indent[9] = {"    ", "   ", "  ", " ", "", " ", "  ", "   ", "    "};
    for (int r = 0; r <= 8; ++r) {
        std::printf("%s%c ", indent[r], 'A' + (8 - r));
        for (int c = 0; c <= 8; ++c) {
            if (!on_board_rc(r, c)) continue;
            int s = sq_of(r, c);
            char ch = (p.bb[WHITE] >> s) & 1 ? 'W' : (p.bb[BLACK] >> s) & 1 ? 'B' : '.';
            std::printf("%c ", ch);
        }
        std::printf("\n");
    }
    std::printf("to move: %s   black %d  white %d\n", p.side == WHITE ? "white" : "black", p.count(BLACK),
                p.count(WHITE));
}

}  // namespace abalone
