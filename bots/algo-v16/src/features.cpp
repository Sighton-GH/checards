#include "checards/features.hpp"
#include <algorithm>

namespace checards {

std::array<double, kNumRankPlanes> hiddenCardRankDistribution(const Board& board, Faction owner, const BeliefState& belief,
                                                              bool initial) {
    std::array<double, kNumRankPlanes> d{};
    const DeckPool& pool = belief.decks[factionIndex(owner)];
    // Non-ace identities still unrevealed (weighted when a particle posterior is installed).
    std::array<double, kNumRankPlanes> q{};
    double qs = 0.0;
    for (int i = 0; i < kPersonalDeck; i++) {
        if (!pool.remaining[i]) continue;
        Rank rr; Suit ss;
        cardFromLocalIndex(i, owner, rr, ss);
        if (rr == RankVal::Ace) continue;
        const double w = pool.weighted ? std::max(0.0, pool.weights[i]) : 1.0;
        q[static_cast<size_t>(rankPlaneIndex(rr))] += w;
        qs += w;
    }
    if (qs > 0.0)
        for (auto& x : q) x /= qs;
    if (!initial) return q; // a spawned card is never an ace
    int hiddenInitial = pool.pubHiddenInitial;
    if (hiddenInitial < 0) {
        hiddenInitial = 0;
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int i = 0; i < board.grid[x][y].count; i++) {
                    const Card& c = board.grid[x][y].cards[i];
                    if (c.owner == owner && !c.revealed && c.isInitial) hiddenInitial++;
                }
    }
    // Every unrevealed ace is on one of the hidden initial cards (aces are never drawn later).
    const double pAce = hiddenInitial > 0 ? std::min(1.0, static_cast<double>(pool.countAcesRemaining()) / hiddenInitial) : 0.0;
    for (size_t p = 0; p < d.size(); p++) d[p] = q[p] * (1.0 - pAce);
    d[static_cast<size_t>(rankPlaneIndex(RankVal::Ace))] = pAce;
    return d;
}

std::array<float, kPlanesPerSquare> squarePlaneVector(const Board& board, Coordinate sq, Faction perspective,
                                                        const BeliefState& belief, bool concreteKnown) {
    std::array<float, kPlanesPerSquare> v{};
    const Tile& t = board.at(sq);
    Faction opp = otherFaction(perspective);
    int friendlyCount = 0, enemyCount = 0;
    bool anyHiddenEnemy = false;

    for (int i = 0; i < t.count; i++) {
        const Card& c = t.cards[i];
        bool isFriendly = (c.owner == perspective);
        if (isFriendly) friendlyCount++; else enemyCount++;

        if (isFriendly || c.revealed || concreteKnown) {
            int plane = rankPlaneIndex(c.rank);
            int base = isFriendly ? 0 : 7;
            v[base + plane] += 1.0f;
        } else {
            anyHiddenEnemy = true;
            auto dist = belief.decks[factionIndex(opp)].rankDistribution();
            for (int p = 0; p < kNumRankPlanes; p++) v[7 + p] += static_cast<float>(dist[p]);
        }
    }
#ifdef CHECARDS_FEATURES_V7
    {
        bool haveDist[2] = {false, false};
        std::array<double, kNumRankPlanes> dist[2];
        for (int i = 0; i < t.count; i++) {
            const Card& c = t.cards[i];
            if (c.owner == perspective) {
                if (c.revealed) {
                    v[21] += 1.0f;
                    if (c.rank == RankVal::Ace) v[22] = 1.0f;
                }
                v[c.moves == 0 ? 31 : 32] += 1.0f;
                if (!c.isInitial) v[33] += 1.0f;
            } else {
                if (!c.revealed) {
                    const int k = c.isInitial ? 1 : 0;
                    if (!haveDist[k]) { dist[k] = hiddenCardRankDistribution(board, opp, belief, c.isInitial); haveDist[k] = true; }
                    for (int p = 0; p < kNumRankPlanes; p++) v[23 + p] += static_cast<float>(dist[k][static_cast<size_t>(p)]);
                    v[30] += 1.0f;
                }
                v[c.pubMoved ? 35 : 34] += 1.0f;
                if (!c.isInitial) v[36] += 1.0f;
            }
        }
    }
#endif
    if (friendlyCount >= 2) v[14] = 1.f;
    if (friendlyCount >= 3) v[15] = 1.f;
    if (friendlyCount >= 4) v[16] = 1.f;
    if (enemyCount >= 2) v[17] = 1.f;
    if (enemyCount >= 3) v[18] = 1.f;
    if (enemyCount >= 4) v[19] = 1.f;
    if (anyHiddenEnemy) v[20] = 1.f;
    return v;
}

std::vector<WeightedFeature> fullPieceSquareFeatures(const Board& board, Faction perspective,
                                                       const BeliefState& belief, bool concreteKnown) {
    std::vector<WeightedFeature> out;
    out.reserve(256);
    for (int y = 0; y < kBoardSize; y++) {
        for (int x = 0; x < kBoardSize; x++) {
            Coordinate sq{static_cast<int8_t>(x), static_cast<int8_t>(y)};
            auto v = squarePlaneVector(board, sq, perspective, belief, concreteKnown);
            int base = squareIndex(sq) * kPlanesPerSquare;
            for (int p = 0; p < kPlanesPerSquare; p++) {
                if (v[p] != 0.f) out.push_back({base + p, v[p]});
            }
        }
    }
    return out;
}

namespace {

int gamePhaseIndexImpl(const Board& board) {
    int totalPieces = 0;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) totalPieces += board.grid[x][y].count;
    int acesLeft = board.acesAlive[0] + board.acesAlive[1];
    if (board.totalPlies < 10) return 0;       // opening
    if (acesLeft <= 2 || totalPieces <= 6) return 2; // endgame
    return 1;                                   // midgame
}

} // namespace

int gamePhaseIndex(const Board& board) { return gamePhaseIndexImpl(board); }

// Sum of combat values of `f`'s own on-board cards. Always exact: a faction's
// own cards are, by definition, never hidden from itself.
float materialSum(const Board& board, Faction f) {
    float sum = 0.f;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++)
            for (int i = 0; i < board.grid[x][y].count; i++)
                if (board.grid[x][y].cards[i].owner == f) sum += static_cast<float>(board.grid[x][y].cards[i].value());
    return sum;
}

float territoryFraction(const Board& board, Faction f) {
    int n = 0;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++)
            if (board.grid[x][y].countOwner(f) > board.grid[x][y].countOwner(otherFaction(f))) n++;
    return static_cast<float>(n) / static_cast<float>(kNumSquares);
}

namespace {

// Expected material for a faction whose *own* cards are always concrete —
// only meaningful as "expected" when summing the OPPONENT's hidden pieces
// under the current belief distribution (used by globalFeatures()).
float expectedMaterialUnderBelief(const Board& board, Faction of, const BeliefState& belief, bool concreteKnown) {
    float sum = 0.f;
    const DeckPool& pool = belief.decks[factionIndex(of)];
    auto dist = pool.rankDistribution();
    float expectedRankValue = 0.f;
    for (int p = 0; p < kNumRankPlanes; p++) expectedRankValue += static_cast<float>(dist[p]) * combatValue(kAllRanks[p]);

    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = board.grid[x][y];
            for (int i = 0; i < t.count; i++) {
                const Card& c = t.cards[i];
                if (c.owner != of) continue;
                if (c.revealed || concreteKnown) sum += static_cast<float>(c.value());
                else sum += expectedRankValue;
            }
        }
    }
    return sum;
}

} // namespace

std::array<float, kNumGlobalFeatures> globalFeatures(const Board& board, Faction perspective, int movesRemaining,
                                                       Faction currentMover, const BeliefState& belief,
                                                       bool concreteKnown) {
    std::array<float, kNumGlobalFeatures> g{};
    Faction opp = otherFaction(perspective);
    int pi = factionIndex(perspective), oi = factionIndex(opp);

    g[0] = board.acesAlive[pi] / 2.0f;
    g[1] = board.acesAlive[oi] / 2.0f;
    g[2] = board.drawPileSize[pi] / 6.0f;
    g[3] = board.drawPileSize[oi] / 6.0f;
    g[4] = movesRemaining / 3.0f;
    g[5] = (movesRemaining == kMovesPerTurn) ? 1.f : 0.f;
    g[6] = std::min(1.0f, board.totalPlies / 60.0f);
    g[7] = std::min(1.0f, board.inactivityPlies / static_cast<float>(std::max(1, board.maxInactivityPlies)));

    int phase = gamePhaseIndex(board);
    g[8] = (phase == 0) ? 1.f : 0.f;
    g[9] = (phase == 1) ? 1.f : 0.f;
    g[10] = (phase == 2) ? 1.f : 0.f;

    g[11] = materialSum(board, perspective) / 80.0f; // own cards are always concrete
    g[12] = expectedMaterialUnderBelief(board, opp, belief, concreteKnown) / 80.0f;

    double maxEntropy = std::log2(static_cast<double>(kPersonalDeck));
    g[13] = maxEntropy > 0 ? static_cast<float>(belief.entropyBits(opp) / maxEntropy) : 0.f;

    auto dist = belief.decks[oi].rankDistribution();
    for (int p = 0; p < kNumRankPlanes; p++) g[14 + p] = static_cast<float>(dist[p]);

    int ownCount = 0, enemyRevealedCount = 0, enemyHiddenCount = 0;
    int ownAlone = 0, ownStacked = 0, ownTotalForStackFrac = 0;
    float expectedEnemyLoneAce = 0.f;
    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = board.grid[x][y];
            int ownHere = t.countOwner(perspective);
            if (ownHere > 0) {
                ownCount += ownHere;
                ownTotalForStackFrac += ownHere;
                if (ownHere == 1) {
                    // Is this lone own card an ace? Own cards are always known.
                    for (int i = 0; i < t.count; i++)
                        if (t.cards[i].owner == perspective && t.cards[i].rank == RankVal::Ace) ownAlone++;
                } else {
                    ownStacked += ownHere;
                }
            }
            int enemyHere = t.countOwner(opp);
            if (enemyHere > 0) {
                for (int i = 0; i < t.count; i++) {
                    if (t.cards[i].owner != opp) continue;
                    if (t.cards[i].revealed) enemyRevealedCount++;
                    else enemyHiddenCount++;
                }
                if (enemyHere == 1 && !t.cards[0].revealed && t.cards[0].owner == opp) {
                    expectedEnemyLoneAce += static_cast<float>(belief.decks[oi].rankProbability(RankVal::Ace));
                }
            }
        }
    }
    g[21] = ownCount / 13.0f;
    g[22] = enemyRevealedCount / 13.0f;
    g[23] = (currentMover == perspective) ? 1.f : 0.f;
    g[24] = territoryFraction(board, perspective);
    g[25] = territoryFraction(board, opp);
    g[26] = ownAlone / 2.0f;
    g[27] = std::min(2.0f, expectedEnemyLoneAce) / 2.0f;
    g[28] = ownTotalForStackFrac > 0 ? static_cast<float>(ownStacked) / ownTotalForStackFrac : 0.f;
    g[29] = enemyHiddenCount / 13.0f;
#ifdef CHECARDS_FEATURES_V7
    {
        const auto dInit = hiddenCardRankDistribution(board, opp, belief, true);
        const double pAce = dInit[static_cast<size_t>(rankPlaneIndex(RankVal::Ace))];
        int ownRevealed = 0, ownRevealedAces = 0, enemyHiddenInitial = 0, enemyHiddenSpawned = 0;
        double expectedLoneAce = 0.0;
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++) {
                const Tile& t = board.grid[x][y];
                for (int i = 0; i < t.count; i++) {
                    const Card& c = t.cards[i];
                    if (c.owner == perspective) {
                        if (c.revealed) { ownRevealed++; if (c.rank == RankVal::Ace) ownRevealedAces++; }
                    } else if (!c.revealed) {
                        (c.isInitial ? enemyHiddenInitial : enemyHiddenSpawned)++;
                    }
                }
                if (t.countOwner(opp) == 1) {
                    for (int i = 0; i < t.count; i++)
                        if (t.cards[i].owner == opp && !t.cards[i].revealed && t.cards[i].isInitial) expectedLoneAce += pAce;
                }
            }
        g[30] = ownRevealed / 13.0f;
        g[31] = ownRevealedAces / 2.0f;
        g[32] = enemyHiddenInitial / 7.0f;
        g[33] = enemyHiddenSpawned / 6.0f;
        g[34] = static_cast<float>(std::min(2.0, expectedLoneAce) / 2.0);
        g[35] = static_cast<float>(pAce);
    }
#endif
    return g;
}

} // namespace checards
