#pragma once
// =============================================================================
// opponent_model.hpp — "build an idea of what the other player is doing,
// rather than assuming they play like you" (brainstorm notes).
//
// This is deliberately lightweight: an empirical histogram of the specific
// opponent's actual chosen actions so far *this game*, blended into the
// priors search.cpp uses when simulating that opponent's replies deeper in
// the tree. It is a bias on top of the network's self-play policy, not a
// replacement for it — with too few observations it contributes nothing
// (see minObservations below), so it can only ever sharpen exploitation of
// a specific opponent's tendencies, never override the principled
// self-play-trained prior when there isn't yet evidence to justify doing so.
//
// This module tracks CARD-IDENTITY-BLIND behavioural statistics (which
// squares/directions/attacks the opponent tends to choose) — it is
// deliberately independent from belief.hpp's DeckPool, which tracks hidden
// CARD IDENTITY. The brainstorm notes call these out as "different things",
// and keeping them as separate classes with separate responsibilities is
// the direct implementation of that distinction.
//
// Extension point: persist an OpponentModel per named opponent across games
// (keyed by player name/id) instead of resetting every match, and/or replace
// the flat histogram with a small learned classifier over recent move
// features, for a richer "personality" read.
// =============================================================================

#include <array>
#include <vector>
#include "checards/action.hpp"

namespace checards {

class OpponentModel {
public:
    std::array<int, kNumAtomicActions> actionCounts{};
    int totalObserved = 0;
    int attackCount = 0;
    int spawnCount = 0;

    void reset() { actionCounts.fill(0); totalObserved = 0; attackCount = 0; spawnCount = 0; }

    void recordRealAction(const Action& a, bool wasAttack) {
        actionCounts[a.atomicIndex()]++;
        totalObserved++;
        if (a.isSpawn) spawnCount++;
        else if (wasAttack) attackCount++;
    }

    // Fraction of non-spawn moves that were attacks — a crude aggression
    // proxy usable by baseline_bots.hpp's personality knobs or for logging.
    // Starts at a neutral 0.5 prior with no data.
    double aggressionEstimate() const {
        int nonSpawn = totalObserved - spawnCount;
        return nonSpawn > 0 ? static_cast<double>(attackCount) / nonSpawn : 0.5;
    }

    // Empirical distribution over `candidateIndices` (typically: the
    // distinct atomicIndex()es among a node's legal children), renormalized
    // over just those candidates. Returns false (and leaves outDist zeroed)
    // if there isn't enough data yet to be worth using.
    bool empiricalDistributionOver(const std::vector<int>& candidateIndices, std::array<float, kNumAtomicActions>& outDist,
                                    int minObservations = 6) const {
        outDist.fill(0.f);
        if (totalObserved < minObservations) return false;
        double sum = 0.0;
        for (int idx : candidateIndices) sum += actionCounts[idx];
        if (sum <= 0.0) return false;
        for (int idx : candidateIndices) outDist[idx] = static_cast<float>(actionCounts[idx] / sum);
        return true;
    }
};

} // namespace checards
