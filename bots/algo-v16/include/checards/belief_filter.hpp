#pragma once
// =============================================================================
// belief_filter.hpp — P1.2 action-conditioned belief update.
//
// The historical belief is reveal-only and uniform over the remaining card
// identities. That is a valid prior, but it ignores a large, free signal: the
// opponent chose one action out of the legal set from their own hand. This
// filter samples K worlds from the current belief, asks the opponent-perspective
// network how likely the observed action was in each world, and folds those
// likelihoods back into per-identity weights on the opponent's DeckPool.
//
// It is deliberately a *marginal* particle filter, not a stored joint particle
// set: the weights are the posterior identity marginals, and each future
// determinization samples without replacement from them. That keeps the
// existing SearchTree/BeliefState interfaces intact and keeps the cost to K
// network forwards per observed opponent action (not per simulation).
//
// Safety properties:
//   * off by default (particles == 0); with uniform weights every old
//     determinization path and RNG draw is unchanged;
//   * all sampling comes from this filter's seed-derived RNG;
//   * the true board is used only to build a fogged determinization and to
//     score the diagnostic (never to compute the policy input);
//   * the filter is an observation-time component. It never reads a clock.
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>
#include "checards/action.hpp"
#include "checards/belief.hpp"
#include "checards/board.hpp"
#include "checards/combat.hpp"
#include "checards/features.hpp"
#include "checards/network.hpp"
#include "checards/rules.hpp"

namespace checards {

struct BeliefFilterStats {
    int updates = 0;
    long long cardsScored = 0;
    long long top1 = 0, top3 = 0, top5 = 0;
    double uniformTop1 = 0.0, uniformTop3 = 0.0, uniformTop5 = 0.0;
    double essSum = 0.0;
    double entropySum = 0.0;

    double top1Rate() const { return cardsScored ? static_cast<double>(top1) / cardsScored : 0.0; }
    double top3Rate() const { return cardsScored ? static_cast<double>(top3) / cardsScored : 0.0; }
    double top5Rate() const { return cardsScored ? static_cast<double>(top5) / cardsScored : 0.0; }
    double uniformTop1Rate() const { return cardsScored ? uniformTop1 / cardsScored : 0.0; }
    double uniformTop3Rate() const { return cardsScored ? uniformTop3 / cardsScored : 0.0; }
    double uniformTop5Rate() const { return cardsScored ? uniformTop5 / cardsScored : 0.0; }
    double meanEss() const { return updates ? essSum / updates : 0.0; }
    double meanEntropy() const { return updates ? entropySum / updates : 0.0; }
};

class BeliefFilter {
public:
    int particles = 0;
    double temperature = 1.0;
    std::mt19937 rng;
    BeliefFilterStats stats;

    BeliefFilter() = default;
    BeliefFilter(int k, uint64_t seed, double temp = 1.0)
        : particles(std::max(0, k)), temperature(temp > 0.0 ? temp : 1.0) {
        std::seed_seq ss{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
        rng.seed(ss);
    }

    // Observe one real action by `mover` (must be the opponent). `preBoard` is
    // the true position immediately before the action; it is only used to
    // build fogged determinizations and to score the diagnostic. `belief` is
    // updated in place (the opponent's identity weights). Call this BEFORE
    // removing newly revealed cards, so a reveal can still be used as a hard
    // consistency check.
    void observe(const Board& preBoard, const TurnContext& preCtx, const Action& action,
                 bool wasAttack, Faction mover, const std::vector<CombatEvent>* events,
                 BeliefState& belief, Network* net, Faction perspective) {
        if (particles <= 0 || !net || mover != otherFaction(perspective)) return;
        Faction opp = mover;
        DeckPool& pool = belief.decks[factionIndex(opp)];
        if (pool.total() <= 0) return;

        const int idx = action.atomicIndex();
        std::array<double, kPersonalDeck> post{};
        double sumW = 0.0, sumW2 = 0.0;
        bool anyCard = false;

        for (int p = 0; p < particles; p++) {
            Determinization det = determinize(preBoard, perspective, belief, rng, false);
            const double prob = actionProbability(det.board, preCtx, opp, idx, belief, net);
            double w = std::isfinite(prob) ? std::max(0.0, prob) : 0.0;
            if (w <= 0.0) w = 1e-12; // keep a tiny floor: one bad particle must not zero the posterior

            // Hard consistency with a reveal: if this action produced combat,
            // the moved opponent card must be one of the revealed attackers.
            if (wasAttack && events) {
                bool sawOppAttack = false, matched = false;
                for (const auto& ev : *events) {
                    if (ev.at != action.to || ev.attacker != opp) continue;
                    sawOppAttack = true;
                    const Tile& src = det.board.at(action.from);
                    for (int i = 0; i < src.count; i++) {
                        const Card& c = src.cards[i];
                        if (c.owner != opp) continue;
                        for (const Card& a : ev.attackerCards) {
                            if (a.owner == opp && a.rank == c.rank && a.suit == c.suit) matched = true;
                        }
                    }
                }
                if (sawOppAttack && !matched) w = 0.0;
            }

            sumW += w;
            sumW2 += w * w;

            if (w > 0.0) {
                for (int x = 0; x < kBoardSize; x++)
                    for (int y = 0; y < kBoardSize; y++)
                        for (int i = 0; i < det.board.grid[x][y].count; i++) {
                            const Card& c = det.board.grid[x][y].cards[i];
                            if (c.owner != opp || c.revealed) continue;
                            post[localCardIndex(c.rank, c.suit, opp)] += w;
                            anyCard = true;
                        }
                for (const auto& card : det.futureDraws[factionIndex(opp)]) {
                    post[localCardIndex(card.first, card.second, opp)] += w;
                    anyCard = true;
                }
            }
        }

        if (sumW <= 0.0 || !anyCard) return;

        // Fold the weighted particle identities back into the belief as
        // identity marginals. A small floor keeps an identity that happened
        // not to appear in K samples representable.
        for (int i = 0; i < kPersonalDeck; i++) {
            if (!pool.remaining[i]) { pool.weights[i] = 0.0; continue; }
            pool.weights[i] = std::max(1e-9, post[i]);
        }
        pool.weighted = true;
        pool.normalizeWeights();

        stats.updates++;
        stats.essSum += (sumW * sumW) / std::max(1e-300, sumW2);
        stats.entropySum += pool.entropyBits();

        // Diagnostic: compare the posterior marginals against the actual
        // hidden opponent cards on the pre-action board. This is the P1.1
        // top-k probe, computed only for the evaluator (never for search).
        std::vector<std::pair<double, int>> ranking;
        ranking.reserve(static_cast<size_t>(pool.total()));
        for (int i = 0; i < kPersonalDeck; i++)
            if (pool.remaining[i]) ranking.push_back({pool.weights[i], i});
        std::sort(ranking.begin(), ranking.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });

        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int i = 0; i < preBoard.grid[x][y].count; i++) {
                    const Card& c = preBoard.grid[x][y].cards[i];
                    if (c.owner != opp || c.revealed) continue;
                    int li = localCardIndex(c.rank, c.suit, opp);
                    if (!pool.remaining[li]) continue;
                    int rank = 0;
                    for (size_t r = 0; r < ranking.size(); r++) {
                        if (ranking[r].second == li) { rank = static_cast<int>(r) + 1; break; }
                    }
                    stats.cardsScored++;
                    if (rank == 1) stats.top1++;
                    if (rank <= 3) stats.top3++;
                    if (rank <= 5) stats.top5++;
                    const double n = static_cast<double>(std::max(1, pool.total()));
                    stats.uniformTop1 += std::min(1, pool.total()) / n;
                    stats.uniformTop3 += std::min(3, pool.total()) / n;
                    stats.uniformTop5 += std::min(5, pool.total()) / n;
                }
    }

private:
    static std::array<double, kNumAtomicActions> softmax(const std::array<float, kNumAtomicActions>& logits,
                                                          double temperature) {
        std::array<double, kNumAtomicActions> out{};
        const double invT = 1.0 / std::max(1e-3, temperature);
        double mx = -std::numeric_limits<double>::infinity();
        for (float v : logits) mx = std::max(mx, static_cast<double>(v));
        double sum = 0.0;
        for (int i = 0; i < kNumAtomicActions; i++) {
            double e = std::exp((static_cast<double>(logits[i]) - mx) * invT);
            out[i] = e;
            sum += e;
        }
        if (sum > 0.0) for (double& v : out) v /= sum;
        return out;
    }

    double actionProbability(const Board& board, const TurnContext& ctx, Faction mover,
                             int atomicIndex, const BeliefState& belief, Network* net) const {
        auto sparse = fullPieceSquareFeatures(board, mover, belief, false);
        auto glob = globalFeatures(board, mover, ctx.movesRemaining, mover, belief, false);
        Network::Output out = net->forward(sparse, glob, nullptr);
        auto tactical = softmax(out.tacticalLogits, temperature);
        auto strategic = softmax(out.strategicLogits, temperature);
        const double gate = std::max(0.0, std::min(1.0, static_cast<double>(out.tacticalityGate)));
        return gate * tactical[atomicIndex] + (1.0 - gate) * strategic[atomicIndex];
    }
};

} // namespace checards
