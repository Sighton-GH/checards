#pragma once
// =============================================================================
// action.hpp — the atomic action space.
//
// A "turn" is up to 3 atomic actions (or exactly 1 spawn, which consumes the
// whole turn). Every atomic action is one of:
//   - a single king-step of one card in one of 8 directions from one of the
//     49 squares  -> 49 * 8 = 392 actions
//   - a spawn into one of the 7 back-row columns                 -> 7 actions
// Total: 399. This matches the size the user's own brainstorm notes arrived
// at independently ("~399 logits" / "legal outputs when looking ahead").
// Doubling this (399*2=798, also a number from those notes) is exactly the
// size of the two policy heads concatenated — see network.hpp.
// =============================================================================

#include "checards/board.hpp"
#include "checards/types.hpp"

namespace checards {

constexpr int8_t kDx[8] = {0, 1, 1, 1, 0, -1, -1, -1};
constexpr int8_t kDy[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
// Direction names, same order, purely for logging/CLI.
inline const char* directionName(int d) {
    static const char* n[8] = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
    return n[d];
}

constexpr int kNumSquares      = kBoardSize * kBoardSize;      // 49
constexpr int kNumDirections   = 8;
constexpr int kNumMoveActions  = kNumSquares * kNumDirections; // 392
constexpr int kNumSpawnActions = kBoardSize;                   // 7
constexpr int kNumAtomicActions = kNumMoveActions + kNumSpawnActions; // 399

inline int squareIndex(Coordinate c) { return c.y * kBoardSize + c.x; }
inline Coordinate squareFromIndex(int idx) {
    return Coordinate{static_cast<int8_t>(idx % kBoardSize), static_cast<int8_t>(idx / kBoardSize)};
}
inline int encodeMoveAction(Coordinate from, int direction) { return squareIndex(from) * kNumDirections + direction; }
inline int encodeSpawnAction(int column) { return kNumMoveActions + column; }

struct Action {
    bool isSpawn = false;
    Coordinate from{}, to{};
    int direction = -1;          // 0..7 for moves, -1 for spawn
    Rank cardRank = RankVal::Joker; // bookkeeping/logging only — see note in header comment
    Suit cardSuit = SuitVal::JokerSuit;

    int atomicIndex() const {
        return isSpawn ? encodeSpawnAction(to.x) : encodeMoveAction(from, direction);
    }
    bool operator==(const Action& o) const {
        return isSpawn == o.isSpawn && from == o.from && to == o.to;
    }
};

inline Action decodeAtomicAction(int idx, Faction mover) {
    Action a{};
    if (idx >= kNumMoveActions) {
        a.isSpawn = true;
        int col = idx - kNumMoveActions;
        int row = Board::homeRow(mover);
        a.from = a.to = Coordinate{static_cast<int8_t>(col), static_cast<int8_t>(row)};
        a.direction = -1;
        return a;
    }
    a.isSpawn = false;
    int sq = idx / kNumDirections;
    a.direction = idx % kNumDirections;
    a.from = squareFromIndex(sq);
    a.to = Coordinate{static_cast<int8_t>(a.from.x + kDx[a.direction]),
                       static_cast<int8_t>(a.from.y + kDy[a.direction])};
    return a;
}

// ---------------------------------------------------------------------------
// Left/right mirroring — free data augmentation.
//
// Nothing in the rules distinguishes left from right: setup zones are
// row-based, and ranks/suits aren't tied to any column. Mirroring a
// position about the vertical axis (x -> boardSize-1-x) and correspondingly
// re-labeling every action produces an equally valid game, so a recorded
// training example and its mirror image are both legitimate data — see
// selfplay.hpp's mirrorExample(), which uses these two functions to build
// the mirrored copy.
//
// Direction indices are N,NE,E,SE,S,SW,W,NW (kDx/kDy above). Mirroring x
// negates dx and leaves dy alone, which permutes the 8 directions as below.
// This table is an involution (applying it twice is the identity) — see
// tests/smoke_core.cpp's testMirrorIsInvolution for the check.
// ---------------------------------------------------------------------------
constexpr int kMirrorDirection[8] = {0, 7, 6, 5, 4, 3, 2, 1};

inline Coordinate mirrorCoordinate(Coordinate c) {
    return Coordinate{static_cast<int8_t>(kBoardSize - 1 - c.x), c.y};
}

// Mirrors an atomic action INDEX (0..398). Used for policy targets, where
// only the index (not a full Action, which also carries card identity) is
// available.
inline int mirrorAtomicIndex(int idx) {
    if (idx >= kNumMoveActions) {
        int col = idx - kNumMoveActions;
        return encodeSpawnAction(kBoardSize - 1 - col);
    }
    int sq = idx / kNumDirections;
    int dir = idx % kNumDirections;
    Coordinate mirrored = mirrorCoordinate(squareFromIndex(sq));
    return encodeMoveAction(mirrored, kMirrorDirection[dir]);
}

} // namespace checards
