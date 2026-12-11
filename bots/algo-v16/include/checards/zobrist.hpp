#pragma once
// =============================================================================
// zobrist.hpp — incremental board hashing. Full rank range (0..13) is kept
// even though only 7 values are ever populated, so the table trivially
// supports a future rules variant without renumbering.
// =============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>
#include "checards/board.hpp"

namespace checards {

class Zobrist {
public:
    // [x][y][rank 0..13][owner 0..1]
    std::array<std::array<std::array<std::array<uint64_t, 2>, 14>, kBoardSize>, kBoardSize> pieceKeys{};
    uint64_t turnKey = 0;
    // One extra key per (mover, movesRemaining) so that mid-turn information
    // states hash distinctly from the same board reached with a different
    // number of moves left in the turn (the old engine's Zobrist did not
    // account for this at all beyond a single hand-mixed constant at the
    // call site).
    std::array<std::array<uint64_t, kMovesPerTurn + 1>, 2> movesRemainingKeys{};

    explicit Zobrist(uint64_t seed = 1337ULL) {
        std::mt19937_64 rng(seed);
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int r = 0; r < 14; r++)
                    for (int o = 0; o < 2; o++)
                        pieceKeys[x][y][r][o] = rng();
        turnKey = rng();
        for (int f = 0; f < 2; f++)
            for (int m = 0; m <= kMovesPerTurn; m++)
                movesRemainingKeys[f][m] = rng();
    }

    uint64_t hash(const Board& board, Faction toMove, int movesRemaining) const {
        uint64_t h = 0;
        for (int x = 0; x < kBoardSize; x++) {
            for (int y = 0; y < kBoardSize; y++) {
                const Tile& t = board.grid[x][y];
                for (int i = 0; i < t.count; i++) {
                    const Card& c = t.cards[i];
                    h ^= pieceKeys[x][y][static_cast<int>(c.rank)][factionIndex(c.owner)];
                }
            }
        }
        if (toMove == Faction::Black) h ^= turnKey;
        h ^= movesRemainingKeys[factionIndex(toMove)][movesRemaining];
        return h;
    }
};

struct TTEntry {
    uint64_t hash = 0;
    float value = 0.f;
    int depth = -1;
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t sizeMb = 32) {
        size_t numEntries = (sizeMb * 1024ULL * 1024ULL) / sizeof(TTEntry);
        size_t p2 = 1;
        while (p2 * 2 <= numEntries) p2 <<= 1;
        table_.assign(std::max<size_t>(p2, 1), TTEntry{});
        mask_ = table_.size() - 1;
    }

    void store(uint64_t h, float value, int depth) {
        TTEntry& e = table_[h & mask_];
        if (e.hash != h || depth >= e.depth) { e.hash = h; e.value = value; e.depth = depth; }
    }
    bool probe(uint64_t h, float& outValue, int depth) const {
        const TTEntry& e = table_[h & mask_];
        if (e.hash == h && e.depth >= depth) { outValue = e.value; return true; }
        return false;
    }
    void clear() { std::fill(table_.begin(), table_.end(), TTEntry{}); }

private:
    std::vector<TTEntry> table_;
    size_t mask_ = 0;
};

} // namespace checards
