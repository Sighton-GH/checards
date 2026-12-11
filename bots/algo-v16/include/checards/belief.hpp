#pragma once
// =============================================================================
// belief.hpp — Bayesian tracking of hidden card identities + a determinizer
// that samples a full, jointly-consistent assignment for ISMCTS rollouts.
//
// BUG THIS FIXES: hybrid_engine_3.hpp's CardProbabilityTracker sampled each
// hidden square independently from a *marginal* distribution over remaining
// categories. Nothing stopped two, or even three, independently-sampled
// squares from all becoming "Ace" even though a faction only owns 2 — an
// impossible deal. DeckPool/determinize() below sample *without replacement*
// from one shared per-faction pool, so every determinization is a genuinely
// possible world consistent with everything that's been revealed so far.
//
// SECOND FIX: the old tracker assumed a mid-game spawn "mathematically
// cannot be an Ace or Joker". Aces are indeed always part of the mandatory
// initial 7 (never in the draw pile), but the Joker is one of the 11 cards a
// player freely chooses among for their 5 drafted slots — it absolutely can
// end up in the draw pile and be spawned later. determinize() below only
// constrains Aces to isInitial slots; the Joker is treated like any other
// non-ace identity.
//
// "EXPLICIT BELIEF, NOT JUST A SINGLE SAMPLE": in addition to sampling
// concrete determinizations for rollouts, DeckPool exposes rankDistribution()
// and entropyBits() so the belief itself — not just one guess drawn from it —
// can be fed directly into the network as belief-weighted feature
// activations and global features. See features.cpp.
// =============================================================================

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <random>
#include <utility>
#include <vector>
#include "checards/board.hpp"
#include "checards/portable_random.hpp"
#include "checards/types.hpp"

namespace checards {

class DeckPool {
public:
    Faction owner = Faction::None;
    std::bitset<kPersonalDeck> remaining; // true = this local-index card is still un-revealed

    // P1.2: optional per-identity weights for an action-conditioned particle
    // posterior. The historical belief is uniform, so `weighted` stays false
    // and every method below takes its exact old path (including the same RNG
    // draws) unless a particle filter explicitly installs non-uniform weights.
    std::array<double, kPersonalDeck> weights{};
    bool weighted = false;
    // PUBLIC counts of this owner's hidden (unrevealed) cards on the board, split initial/spawned (PLAN_V7 P1a).
    // -1 = not synced: the v7 features then count them from the board they are given. The search syncs them at
    // its root so that, inside a simulation, the isInitial-aware planes depend only on each square's own cards
    // (which keeps the incremental accumulator equal to a full refresh).
    int pubHiddenInitial = -1;
    int pubHiddenSpawned = -1;

    static DeckPool fullDeck(Faction f) {
        DeckPool p;
        p.owner = f;
        p.remaining.set();
        p.weights.fill(1.0);
        return p;
    }

    int total() const { return static_cast<int>(remaining.count()); }

    void removeIdentity(Rank r, Suit s) { removeIndex(localCardIndex(r, s, owner)); }
    void removeIndex(int idx) {
        remaining[idx] = false;
        weights[idx] = 0.0;
    }

    // A uniform pool is the historical case; keeping it on a distinct path
    // preserves the old determinization bits exactly.
    bool uniformWeights() const {
        if (!weighted) return true;
        for (int i = 0; i < kPersonalDeck; i++)
            if (remaining[i] && std::abs(weights[i] - 1.0) > 1e-12) return false;
        return true;
    }

    void normalizeWeights() {
        double sum = 0.0;
        for (int i = 0; i < kPersonalDeck; i++)
            if (remaining[i]) { weights[i] = std::max(0.0, weights[i]); sum += weights[i]; }
        if (sum <= 0.0) {
            for (int i = 0; i < kPersonalDeck; i++) if (remaining[i]) weights[i] = 1.0;
            weighted = false;
            return;
        }
        for (int i = 0; i < kPersonalDeck; i++)
            if (remaining[i]) weights[i] /= sum;
        weighted = true;
    }

    int countAcesRemaining() const { return (remaining[1] ? 1 : 0) + (remaining[2] ? 1 : 0); }

    // Marginal P(a still-hidden slot from this pool has rank r), aggregating
    // over whichever of the two same-rank local indices remain.
    double rankProbability(Rank r) const {
        int n = total();
        if (n <= 0) return 0.0;
        if (weighted) {
            // PLAN_V7 D3: honour the particle-filter weights, exactly like rankDistribution(). (The uniform
            // path below is unchanged, so every run without --belief-particles is bit-identical.)
            const auto d = rankDistribution();
            const int p = rankPlaneIndex(r);
            return p >= 0 ? d[static_cast<size_t>(p)] : 0.0;
        }
        int matches = 0;
        for (int i = 0; i < kPersonalDeck; i++) {
            if (!remaining[i]) continue;
            Rank rr; Suit ss;
            cardFromLocalIndex(i, owner, rr, ss);
            if (rr == r) matches++;
        }
        return static_cast<double>(matches) / n;
    }

    std::array<double, kNumRankPlanes> rankDistribution() const {
        std::array<double, kNumRankPlanes> d{};
        int n = total();
        if (n <= 0) return d;
        double sum = 0.0;
        for (int i = 0; i < kPersonalDeck; i++) {
            if (!remaining[i]) continue;
            Rank rr; Suit ss;
            cardFromLocalIndex(i, owner, rr, ss);
            double w = weighted ? weights[i] : 1.0;
            d[rankPlaneIndex(rr)] += w;
            sum += w;
        }
        if (sum <= 0.0) { for (auto& v : d) v = 0.0; return d; }
        for (auto& v : d) v /= sum;
        (void)n;
        return d;
    }

    // log2(number of remaining identities) in the uniform case; for a weighted
    // posterior, the entropy of the normalized identity distribution.
    double entropyBits() const {
        int n = total();
        if (n <= 0) return 0.0;
        if (!weighted) return std::log2(static_cast<double>(n));
        double sum = 0.0;
        for (int i = 0; i < kPersonalDeck; i++) if (remaining[i]) sum += std::max(0.0, weights[i]);
        if (sum <= 0.0) return 0.0;
        double h = 0.0;
        for (int i = 0; i < kPersonalDeck; i++) {
            if (!remaining[i] || weights[i] <= 0.0) continue;
            double p = weights[i] / sum;
            h -= p * std::log2(p);
        }
        return h;
    }

    int weightedPick(const std::vector<int>& cand, std::mt19937& rng) const {
        double sum = 0.0;
        for (int i : cand) sum += std::max(0.0, weights[i]);
        if (sum <= 0.0) return cand[prand::uniformInt<size_t>(rng, 0, cand.size() - 1)];
        double x = std::uniform_real_distribution<double>(0.0, sum)(rng);
        for (int i : cand) {
            x -= std::max(0.0, weights[i]);
            if (x <= 0.0) return i;
        }
        return cand.back();
    }

    int popRandomAceIndex(std::mt19937& rng) {
        int cand[2]; int nc = 0;
        if (remaining[1]) cand[nc++] = 1;
        if (remaining[2]) cand[nc++] = 2;
        if (nc == 0) return -1;
        int pick;
        if (uniformWeights()) {
            // Exact historical path, including the RNG consumption for nc == 1.
            pick = cand[nc == 1 ? 0 : prand::uniformInt<int>(rng, 0, 1)];
        } else {
            std::vector<int> c(cand, cand + nc);
            pick = weightedPick(c, rng);
        }
        removeIndex(pick);
        return pick;
    }
    int popRandomNonAceIndex(std::mt19937& rng) {
        std::vector<int> cand;
        cand.reserve(kPersonalDeck);
        for (int i = 0; i < kPersonalDeck; i++) if (i != 1 && i != 2 && remaining[i]) cand.push_back(i);
        if (cand.empty()) return -1;
        int pick = uniformWeights()
                       ? cand[prand::uniformInt<size_t>(rng, 0, cand.size() - 1)]
                       : weightedPick(cand, rng);
        removeIndex(pick);
        return pick;
    }
};

class BeliefState {
public:
    DeckPool decks[2];

    void resetForNewGame() {
        decks[factionIndex(Faction::Red)] = DeckPool::fullDeck(Faction::Red);
        decks[factionIndex(Faction::Black)] = DeckPool::fullDeck(Faction::Black);
    }
    void onReveal(Rank r, Suit s, Faction owner) { decks[factionIndex(owner)].removeIdentity(r, s); }

    // Resynchronize from a fully-revealed-flags-accurate board (e.g. on load).
    void syncFromBoard(const Board& board) {
        resetForNewGame();
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int i = 0; i < board.grid[x][y].count; i++) {
                    const Card& c = board.grid[x][y].cards[i];
                    if (c.revealed) onReveal(c.rank, c.suit, c.owner);
                }
    }
    double entropyBits(Faction of) const { return decks[factionIndex(of)].entropyBits(); }

    // Records the public hidden-card counts of both owners from `board` (positions, owners, revealed and
    // isInitial flags are all public). See DeckPool::pubHiddenInitial.
    void syncPublicCounts(const Board& board) {
        for (int fi = 0; fi < 2; fi++) { decks[fi].pubHiddenInitial = 0; decks[fi].pubHiddenSpawned = 0; }
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int i = 0; i < board.grid[x][y].count; i++) {
                    const Card& c = board.grid[x][y].cards[i];
                    if (c.revealed || c.owner == Faction::None) continue;
                    DeckPool& p = decks[factionIndex(c.owner)];
                    (c.isInitial ? p.pubHiddenInitial : p.pubHiddenSpawned)++;
                }
    }
};

// Strips the *true* identity of any not-yet-revealed opponent card, replacing
// it with a placeholder. This is "the information set `perspective` can
// actually see" — the object that must never be handed the true board.
inline Board obfuscate(const Board& trueBoard, Faction perspective) {
    Board b = trueBoard;
    Faction opp = otherFaction(perspective);
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++)
            for (int i = 0; i < b.grid[x][y].count; i++) {
                Card& c = b.grid[x][y].cards[i];
                if (c.owner == opp && !c.revealed) {
                    c.rank = RankVal::Joker;
                    c.suit = SuitVal::JokerSuit;
                    // A hidden card's TRUE move count is private (an observer cannot tell which card of a
                    // hidden stack moved); keep only the public "may have moved" bit (types.hpp).
                    c.moves = c.pubMoved ? 1 : 0;
                }
            }
    return b;
}

struct Determinization {
    Board board;
    std::vector<std::pair<Rank, Suit>> futureDraws[2]; // consumed front-to-back as spawns are simulated
};

// Produces one internally-consistent guess at the full board, from
// `perspective`'s point of view: their own cards are exactly as they truly
// are; the opponent's hidden cards are filled in by sampling *without
// replacement* from a shared pool (so e.g. two hidden squares can never both
// resolve to "the same Ace"), with Aces restricted to isInitial slots.
inline Determinization determinize(const Board& trueBoard, Faction perspective,
                                    const BeliefState& belief, std::mt19937& rng,
                                    bool omniscient = false) {
    Determinization d;
    d.board = obfuscate(trueBoard, perspective);
    Faction opp = otherFaction(perspective);

    struct SlotRef { int8_t x, y, i; };

    for (int fi = 0; fi < 2; fi++) {
        Faction f = static_cast<Faction>(fi);
        DeckPool pool = belief.decks[fi];

        if (f != opp) {
            // Exclude any of `perspective`'s own cards that are already
            // placed on the board (setup or an earlier spawn) — own cards
            // are never obfuscated, so their true identity is already known
            // directly from the board. Only genuinely-not-yet-placed cards
            // belong in the future-draw queue; without this exclusion a
            // long simulated rollout could "spawn" a card that is
            // simultaneously already sitting elsewhere on the board.
            std::bitset<kPersonalDeck> onBoard;
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++)
                    for (int i = 0; i < d.board.grid[x][y].count; i++) {
                        const Card& c = d.board.grid[x][y].cards[i];
                        if (c.owner == f) onBoard[localCardIndex(c.rank, c.suit, f)] = true;
                    }
            for (int idx = 0; idx < kPersonalDeck; idx++)
                if (onBoard[idx]) pool.removeIndex(idx);

            while (pool.total() > 0) {
                int idx = pool.popRandomAceIndex(rng);
                if (idx < 0) idx = pool.popRandomNonAceIndex(rng);
                if (idx < 0) break;
                Rank r; Suit s;
                cardFromLocalIndex(idx, f, r, s);
                d.futureDraws[fi].push_back({r, s});
            }
            continue;
        }

        std::vector<SlotRef> initRefs, spawnRefs;
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int i = 0; i < d.board.grid[x][y].count; i++) {
                    const Card& c = d.board.grid[x][y].cards[i];
                    if (c.owner == f && !c.revealed) {
                        (c.isInitial ? initRefs : spawnRefs).push_back({(int8_t)x, (int8_t)y, (int8_t)i});
                    }
                }
        prand::shuffle(initRefs.begin(), initRefs.end(), rng);
        prand::shuffle(spawnRefs.begin(), spawnRefs.end(), rng);

        // Pass 1: remaining Aces can only land on isInitial slots.
        size_t initCursor = 0;
        while (true) {
            int aceIdx = pool.popRandomAceIndex(rng);
            if (aceIdx < 0) break;
            if (initCursor >= initRefs.size()) break; // defensive; bookkeeping should prevent this
            Rank r; Suit s;
            cardFromLocalIndex(aceIdx, f, r, s);
            auto& slot = initRefs[initCursor++];
            d.board.grid[slot.x][slot.y].cards[slot.i].rank = r;
            d.board.grid[slot.x][slot.y].cards[slot.i].suit = s;
        }

        // Pass 2: everything else (Joker + high cards) distributed uniformly
        // across whatever board slots remain plus the future-draw queue.
        std::vector<SlotRef> remainingSlots(initRefs.begin() + initCursor, initRefs.end());
        remainingSlots.insert(remainingSlots.end(), spawnRefs.begin(), spawnRefs.end());
        prand::shuffle(remainingSlots.begin(), remainingSlots.end(), rng);

        size_t cursor = 0;
        while (pool.total() > 0) {
            int idx = pool.popRandomNonAceIndex(rng);
            if (idx < 0) break;
            Rank r; Suit s;
            cardFromLocalIndex(idx, f, r, s);
            if (cursor < remainingSlots.size()) {
                auto& slot = remainingSlots[cursor++];
                d.board.grid[slot.x][slot.y].cards[slot.i].rank = r;
                d.board.grid[slot.x][slot.y].cards[slot.i].suit = s;
            } else {
                d.futureDraws[fi].push_back({r, s});
            }
        }
    }
    if (omniscient) {
        // D.1 probe 2: perfect-information search. Overwrite the opponent's
        // hidden squares with their TRUE identities. The draw queues stay
        // belief-sampled on purpose: the real spawn order is random, so there
        // is nothing to "know" there beyond the (public) multiset.
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int i = 0; i < trueBoard.grid[x][y].count; i++) {
                    const Card& t = trueBoard.grid[x][y].cards[i];
                    if (t.owner != perspective && !t.revealed) {
                        Card& c = d.board.grid[x][y].cards[i];
                        c.rank = t.rank;
                        c.suit = t.suit;
                    }
                }
    }
    return d;
}
} // namespace checards
