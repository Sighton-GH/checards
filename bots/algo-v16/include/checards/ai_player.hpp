#pragma once
// =============================================================================
// ai_player.hpp — the bot itself: setup-phase placement + turn-phase search,
// with belief and the persistent search tree kept in sync by the driver
// calling observeExternalAction() after *every* atomic action in the game
// (this AI's own moves included, not just the opponent's).
//
// This uniform "observe everything" contract is deliberate: rather than one
// code path for "my move just happened" and a different one for "the
// opponent just moved" (a common source of subtle desync bugs — belief and
// the search tree only need to be correct, they don't care who acted), the
// driver (selfplay.cpp / main.cpp) treats every action identically.
// =============================================================================

#include <algorithm>
#include <memory>
#include <random>
#include <vector>
#include "checards/belief.hpp"
#include "checards/belief_filter.hpp"
#include "checards/board.hpp"
#include "checards/combat.hpp"
#include "checards/features.hpp"
#include "checards/network.hpp"
#include "checards/opponent_model.hpp"
#include "checards/rules.hpp"
#include "checards/search.hpp"

namespace checards {

class AIPlayer {
public:
    Faction faction;
    Network* network;
    BeliefState belief;
    OpponentModel opponentModel;
    SearchConfig searchConfig;
    std::mt19937 rng;
    // Separate stream for P0.4b concrete-view determinisations, so recording
    // training data never perturbs the play/search RNG stream.
    std::mt19937 recordingRng;
    // P1.2: observation-time belief filter, on its own RNG stream.
    BeliefFilter beliefFilter;
    std::unique_ptr<SearchTree> tree;
    SearchTree::SearchResult lastSearchResult; // stashed for training-data recording by selfplay.cpp
    // State immediately before the next observed action. Used by the belief
    // filter to score the opponent's choice; never exposed to search.
    Board lastObservedBoard;
    TurnContext lastObservedCtx;
    bool haveLastObservedPos = false;
    bool lastDecisionHadPolicy = true; // P2.3: false after a cheap playout-cap search

    AIPlayer(Faction f, Network* net, SearchConfig cfg, uint64_t seed)
        : faction(f), network(net), searchConfig(cfg), rng(seed), recordingRng(seed ^ 0x9E3779B97F4A7C15ull),
          beliefFilter(cfg.beliefParticles, seed ^ 0xD1B54A32D192ED03ull, cfg.beliefTemperature) {
        belief.resetForNewGame();
    }

    static std::vector<Card> fullPersonalDeck(Faction f) {
        std::vector<Card> deck;
        deck.push_back(Card(RankVal::Joker, SuitVal::JokerSuit, f));
        auto suits = suitsOf(f);
        deck.push_back(Card(RankVal::Ace, suits[0], f));
        deck.push_back(Card(RankVal::Ace, suits[1], f));
        for (Rank r : {RankVal::Nine, RankVal::Ten, RankVal::Jack, RankVal::Queen, RankVal::King}) {
            deck.push_back(Card(r, suits[0], f));
            deck.push_back(Card(r, suits[1], f));
        }
        return deck;
    }

    // Chooses 5 non-ace cards + placements for all 7 starting cards and
    // commits them directly onto `board`. `board` may already contain the
    // *other* player's placed-but-hidden cards if we're setting up second —
    // exactly like the reference engine, we can see their positions (fog of
    // war hides identity, not presence) and evaluation is fog-aware, so this
    // naturally "counter-picks" placement relative to visible enemy squares.
    void performSetup(Board& board, int setupIterations = 600) {
        belief.resetForNewGame();
        std::vector<Card> deck = fullPersonalDeck(faction);
        std::array<Card, 2> aces{};
        std::vector<Card> nonAcePool;
        int ai = 0;
        for (auto& c : deck) { if (c.rank == RankVal::Ace) aces[ai++] = c; else nonAcePool.push_back(c); }

        std::vector<Card> bestDraft;
        std::vector<Coordinate> bestPlacement;
        float bestScore = -1e18f;
        int yStart = (faction == Faction::Red) ? 0 : kBoardSize - kSetupBandRows;

        for (int it = 0; it < setupIterations; it++) {
            std::vector<Card> draft = {aces[0], aces[1]};
            std::vector<Card> pool = nonAcePool;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int i = 0; i < 5 && i < static_cast<int>(pool.size()); i++) draft.push_back(pool[i]);

            Board trial = board;
            std::vector<Coordinate> placement;
            bool ok = true;
            for (auto& c : draft) {
                Coordinate pos;
                int attempts = 0;
                do {
                    pos.x = static_cast<int8_t>(rng() % kBoardSize);
                    pos.y = static_cast<int8_t>(yStart + rng() % kSetupBandRows);
                    if (++attempts > 200) { ok = false; break; }
                } while (!legalSetupSquare(trial, faction, pos));
                if (!ok) break;
                Card placed = c;
                placed.isInitial = true;
                trial.at(pos).push(placed);
                placement.push_back(pos);
            }
            if (!ok) continue;

            auto sparse = fullPieceSquareFeatures(trial, faction, belief, false);
            const Faction setupMover = searchConfig.setupFirstMover ? Faction::Red : faction;
            auto glob = globalFeatures(trial, faction, kMovesPerTurn, setupMover, belief, false);
            auto out = network->forward(sparse, glob, nullptr);
            float score = out.wdl[0] - out.wdl[2];
            std::uniform_real_distribution<float> noise(-1e-4f, 1e-4f);
            score += noise(rng);
            if (score > bestScore) { bestScore = score; bestDraft = draft; bestPlacement = placement; }
        }

        for (size_t i = 0; i < bestDraft.size(); i++) {
            Card placed = bestDraft[i];
            placed.isInitial = true;
            board.at(bestPlacement[i]).push(placed);
        }
        board.drawPileSize[factionIndex(faction)] = static_cast<int>(nonAcePool.size()) - 5; // 11-5=6
    }

    Action chooseTurnAction(const Board& trueBoard, const TurnContext& ctx) {
        lastObservedBoard = trueBoard;
        lastObservedCtx = ctx;
        haveLastObservedPos = true;
        if (!tree) {
            tree = std::make_unique<SearchTree>(faction, network, searchConfig);
            // The tree's constructor seeds itself from std::random_device. Seeding it from this player's own
            // (already seed-derived) RNG makes a game reproducible from the seed it was started with, while
            // runs started from random_device seeds (all the existing CLI modes) stay just as random.
            tree->reseed(rng());
            tree->resetRoot(trueBoard, ctx, belief);
        }
        tree->opponentModel = &opponentModel;
        lastDecisionHadPolicy = true;
        if (searchConfig.playoutCapCheapSims > 0 && searchConfig.simsBase > 0) {
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            const bool full = unit(rng) < std::max(0.0, std::min(1.0, searchConfig.playoutCapFullFraction));
            const int fullSims = searchConfig.playoutCapFullSims > 0 ? searchConfig.playoutCapFullSims : searchConfig.simsBase;
            const int sims = full ? fullSims : searchConfig.playoutCapCheapSims;
            tree->setSimsBudget(sims, sims);
            lastDecisionHadPolicy = full;
        }
        lastSearchResult = tree->search();
        return lastSearchResult.bestAction;
    }

    // Call after EVERY atomic action in the game (this player's own moves
    // included). `combatEvents` should be non-null only on the action that
    // ended a turn and triggered resolveAllCombats().
    void observeExternalAction(const Action& action, bool wasAttack, Faction mover, const Board& boardAfterAction,
                                const TurnContext& ctxAfterAction, const std::vector<CombatEvent>* combatEvents) {
        // P1.2: score the opponent's action against the pre-action information
        // set BEFORE reveals are removed from the pool, so a combat reveal can
        // act as a hard particle-consistency check.
        if (mover != faction && searchConfig.beliefParticles > 0 && haveLastObservedPos)
            beliefFilter.observe(lastObservedBoard, lastObservedCtx, action, wasAttack, mover, combatEvents,
                                 belief, network, faction);
        if (combatEvents) {
            for (const auto& ev : *combatEvents) {
                for (const auto& c : ev.attackerCards) belief.onReveal(c.rank, c.suit, c.owner);
                for (const auto& c : ev.defenderCards) belief.onReveal(c.rank, c.suit, c.owner);
            }
        }
        if (mover != faction) opponentModel.recordRealAction(action, wasAttack);
        if (tree)
            tree->advanceRoot(action, boardAfterAction, ctxAfterAction, belief,
                              /*identityBlind=*/mover != faction && searchConfig.blindOpponentIdentity);
        lastObservedBoard = boardAfterAction;
        lastObservedCtx = ctxAfterAction;
        haveLastObservedPos = true;
    }
};

} // namespace checards
