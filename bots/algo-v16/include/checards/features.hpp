#pragma once
// =============================================================================
// features.hpp — turns a Board (+ belief, + turn context) into NNUE inputs.
//
// PIECE-SQUARE PLANES (21 per square, 49 squares = 1029 total):
//   [0..6]   friendly rank one-hot (7 planes, kAllRanks order)
//   [7..13]  enemy rank planes — one-hot if the card is revealed; if it is
//            still hidden AND we are not inside a determinized rollout, this
//            is instead the *belief distribution* spread across all 7 planes
//            (fractional weights, not one-hot). This is the "explicit belief
//            rather than a single sample" idea from the brainstorm notes,
//            implemented directly as weighted feature activations.
//   [14..16] friendly stack-depth thermometer (>=2, >=3, ==4)
//   [17..19] enemy stack-depth thermometer (>=2, >=3, ==4)
//   [20]     "an unresolved hidden enemy card sits here" indicator
//
// `concreteKnown` selects which of two evaluation modes is active:
//   - false ("fog-aware"): used to evaluate the TRUE current position
//     without committing to any guess about hidden cards. Hidden enemy
//     squares get belief-weighted plane activations.
//   - true ("determinized rollout"): used inside MCTS, on a board already
//     produced by belief.hpp's determinize(). Every card — including the
//     guessed ones — is treated as concrete/one-hot, because from that
//     iteration's internal hypothesis nothing is hidden anymore. Averaging
//     over many such hypotheses is what the search itself does.
// =============================================================================

#include <array>
#include <vector>
#include "checards/action.hpp"
#include "checards/belief.hpp"
#include "checards/board.hpp"
#include "checards/types.hpp"

namespace checards {

// PLAN_V7 P1a: `make v7` defines CHECARDS_FEATURES_V7 and APPENDS planes/globals (the v6 ones keep their meaning
// and their order inside each square). A v6 network converts to v7 with zero weights on every new input
// (`checards convert-v7`), so the converted network computes exactly what the v6 one did.
//   [21]     own revealed cards here (count)              -- D1: own exposure
//   [22]     an own revealed ACE is here (0/1)            -- D1
//   [23..29] hidden enemy cards here: isInitial-aware rank expectation (aces only on initial cards; summed over
//            the hidden enemy cards on the square). Same in fog and concrete views (root belief).   -- D3
//   [30]     hidden enemy cards here (count), set in BOTH views: which identities are really private -- D2
//   [31..33] own cards here: never moved / moved / spawned (counts)                                -- D4
//   [34..36] enemy cards here: never PUBLICLY moved / may have moved / spawned (counts; Card::pubMoved)  -- D4
// Globals [30..35]: own revealed cards /13, own revealed aces alive /2, enemy hidden initial /7, enemy hidden
// spawned /6, isInitial-aware expected enemy lone aces /2, P(ace) of one hidden enemy initial card.
constexpr int kV6PlanesPerSquare = 21;
constexpr int kV6GlobalFeatures = 30;
#ifdef CHECARDS_FEATURES_V7
constexpr bool kFeaturesV7 = true;
constexpr int kPlanesPerSquare = 37;
constexpr int kNumGlobalFeatures = 36;
#else
constexpr bool kFeaturesV7 = false;
constexpr int kPlanesPerSquare = 21;
constexpr int kNumGlobalFeatures = 30;
#endif
constexpr int kNumPieceSquareFeatures = kNumSquares * kPlanesPerSquare; // 1029 (v6) / 1813 (v7)

// Rank distribution (kAllRanks order) of ONE hidden card of `owner`, given whether it is an initial card. Uses
// the public counts synced into `belief` when present, else counts them on `board`.
std::array<double, kNumRankPlanes> hiddenCardRankDistribution(const Board& board, Faction owner, const BeliefState& belief,
                                                              bool initial);

struct WeightedFeature {
    int index;
    float weight;
};

std::array<float, kPlanesPerSquare> squarePlaneVector(const Board& board, Coordinate sq, Faction perspective,
                                                        const BeliefState& belief, bool concreteKnown);

std::vector<WeightedFeature> fullPieceSquareFeatures(const Board& board, Faction perspective,
                                                       const BeliefState& belief, bool concreteKnown);

std::array<float, kNumGlobalFeatures> globalFeatures(const Board& board, Faction perspective, int movesRemaining,
                                                       Faction currentMover, const BeliefState& belief,
                                                       bool concreteKnown);

// Mirrors a single sparse piece-square feature INDEX about the board's
// vertical axis (see action.hpp's mirrorAtomicIndex for the same idea
// applied to policy indices, and its header comment for why this is a
// valid transform at all). Global features and every scalar/WDL target are
// already mirror-invariant — none of them depend on left/right position —
// so only the sparse features and the two 399-dim policy arrays need this;
// see selfplay.hpp's mirrorExample() for the whole-example version.
inline int mirrorFeatureIndex(int featureIndex) {
    int square = featureIndex / kPlanesPerSquare;
    int plane = featureIndex % kPlanesPerSquare;
    Coordinate mirrored = mirrorCoordinate(squareFromIndex(square));
    return squareIndex(mirrored) * kPlanesPerSquare + plane;
}

inline std::vector<WeightedFeature> mirrorPieceSquareFeatures(const std::vector<WeightedFeature>& feats) {
    std::vector<WeightedFeature> out;
    out.reserve(feats.size());
    for (const auto& f : feats) out.push_back({mirrorFeatureIndex(f.index), f.weight});
    return out;
}

// Exposed for selfplay.cpp, which needs these exact ground-truth numbers to
// build auxiliary-head training targets (see the long comment in
// selfplay.cpp about why aux targets are computed independently of whatever
// a mid-search determinization happened to guess).
int gamePhaseIndex(const Board& board);
float materialSum(const Board& board, Faction f);
float territoryFraction(const Board& board, Faction f);

} // namespace checards
