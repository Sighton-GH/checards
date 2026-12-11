// smoke_v7.cpp - PLAN_V7 search-correctness fixes and information-view changes.
//
//   * remapMovingCard / SearchConfig::remapHiddenMoves: an opponent move generated in one sampled world must
//     move a card when replayed in another world (the historical replay silently moved nothing ~91% of the
//     time at game start);
//   * SearchConfig::blindOpponentIdentity: the search tree's reaction to an opponent move must not depend on the
//     true identity of the card that moved;
//   * SearchConfig::leafFogView: the incremental accumulator stays equal to a full refresh in fog mode, and the
//     default (concrete) search is unchanged.

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include "checards/ai_player.hpp"
#include "checards/belief.hpp"
#include "checards/game_record.hpp"
#include "checards/rules.hpp"
#include "checards/selfplay.hpp"

using namespace checards;

namespace {

Board setupBoard(uint64_t seed) {
    Board board;
    BaselineActor red(Faction::Red, defaultPersonalityRoster()[0], seed);
    BaselineActor black(Faction::Black, defaultPersonalityRoster()[1], seed + 1);
    red.performSetup(board);
    black.performSetup(board);
    board.recomputeAcesAlive();
    return board;
}

void testRemapReplay() {
    std::mt19937 rng(7);
    long long tried = 0, noopOld = 0, noopNew = 0;
    for (uint64_t g = 0; g < 60; g++) {
        Board board = setupBoard(g + 1);
        BeliefState belief;
        belief.resetForNewGame();
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Black); // the opponent of a Red observer is to move
        for (int rep = 0; rep < 10; rep++) {
            Determinization a = determinize(board, Faction::Red, belief, rng);
            Determinization b = determinize(board, Faction::Red, belief, rng);
            for (const Action& act : generateLegalActions(a.board, ctx)) {
                if (act.isSpawn) continue;
                tried++;
                // historical replay
                {
                    Board wb = b.board;
                    TurnContext c = ctx;
                    const int before = wb.at(act.from).countOwner(Faction::Black);
                    applyAction(wb, c, act);
                    if (wb.at(act.from).countOwner(Faction::Black) == before) noopOld++;
                }
                // remapped replay
                {
                    Board wb = b.board;
                    TurnContext c = ctx;
                    Action m = act;
                    const bool ok = remapMovingCard(wb, c, m, 0);
                    assert(ok); // the source square always holds an unfrozen Black card at turn start
                    const int before = wb.at(m.from).countOwner(Faction::Black);
                    applyAction(wb, c, m);
                    if (wb.at(m.from).countOwner(Faction::Black) == before) noopNew++;
                }
            }
        }
    }
    assert(tried > 1000);
    assert(noopOld > tried / 2); // the bug is real and large
    assert(noopNew == 0);        // and the remap removes it
    std::cout << "[ok] replay of " << tried << " opponent tree moves in a second world: historical no-ops "
              << noopOld << " (" << (100.0 * static_cast<double>(noopOld) / static_cast<double>(tried))
              << "%), remapped no-ops " << noopNew << "\n";
}

void testRemapKeepsKnownIdentity() {
    // When the named card IS there, the remap must not change the action (own cards, revealed cards).
    Board board = setupBoard(3);
    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);
    for (const Action& act : generateLegalActions(board, ctx)) {
        if (act.isSpawn) continue;
        Action m = act;
        for (int ord = -1; ord < 4; ord++) {
            m = act;
            assert(remapMovingCard(board, ctx, m, ord));
            assert(m.cardRank == act.cardRank && m.cardSuit == act.cardSuit);
        }
    }
    std::cout << "[ok] remap leaves a move alone when its card is on the source square\n";
}

// Plays the opening of a game between a network player (Red) and a baseline bot (Black); after Black's first
// move, the Red player is told that move with two different card identities. With blindOpponentIdentity the
// next Red decision must be identical.
void testBlindIdentity(bool remap, bool fogLeaves) {
    std::mt19937 netRng(11);
    Network net(netRng);
    SearchConfig cfg;
    cfg.numThreads = 1;
    cfg.simsBase = 96;
    cfg.simsHardCap = 96;
    cfg.stopEarlyIfMarginAbove = 2.0;
    cfg.dirichletEpsilon = 0.0;
    cfg.recordViews = 0;
    cfg.blindOpponentIdentity = true;
    cfg.remapHiddenMoves = remap;
    cfg.leafFogView = fogLeaves;
    int compared = 0;
    for (uint64_t seed = 1; seed <= 4; seed++) {
        Board board = setupBoard(seed);
        AIPlayer p1(Faction::Red, &net, cfg, seed * 13), p2(Faction::Red, &net, cfg, seed * 13);
        p1.belief.resetForNewGame();
        p2.belief.resetForNewGame();
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        // Red's turn: both players decide identically (same seed, same board)
        for (int step = 0; step < kMovesPerTurn; step++) {
            Action a1 = p1.chooseTurnAction(board, ctx);
            Action a2 = p2.chooseTurnAction(board, ctx);
            assert(a1.isSpawn == a2.isSpawn && a1.from == a2.from && a1.to == a2.to);
            ApplyOutcome o = a1.isSpawn ? applyAction(board, ctx, a1, RankVal::Nine, suitsOf(Faction::Red)[0])
                                        : applyAction(board, ctx, a1);
            std::vector<CombatEvent> ev;
            if (o.turnEnded) {
                ev = resolveAllCombats(board, Faction::Red);
                ctx.resetForNewTurn(Faction::Black);
            }
            p1.observeExternalAction(a1, false, Faction::Red, board, ctx, o.turnEnded ? &ev : nullptr);
            p2.observeExternalAction(a1, false, Faction::Red, board, ctx, o.turnEnded ? &ev : nullptr);
            if (o.turnEnded) break;
        }
        if (board.isTerminal()) continue;
        // Black's real move: a plain step of some Black card. p2 is told a different identity.
        Action real{};
        for (const Action& a : generateLegalActions(board, ctx))
            if (!a.isSpawn && !board.at(a.to).hasFaction(Faction::Red)) { real = a; break; }
        Action lie = real;
        lie.cardRank = real.cardRank == RankVal::King ? RankVal::Nine : RankVal::King;
        ApplyOutcome o = applyAction(board, ctx, real);
        p1.observeExternalAction(real, false, Faction::Black, board, ctx, nullptr);
        p2.observeExternalAction(lie, false, Faction::Black, board, ctx, nullptr);
        // finish Black's turn identically
        while (!o.turnEnded) {
            Action a = generateLegalActions(board, ctx).front();
            o = applyAction(board, ctx, a);
            std::vector<CombatEvent> ev;
            if (o.turnEnded) {
                ev = resolveAllCombats(board, Faction::Black);
                ctx.resetForNewTurn(Faction::Red);
            }
            p1.observeExternalAction(a, false, Faction::Black, board, ctx, o.turnEnded ? &ev : nullptr);
            p2.observeExternalAction(a, false, Faction::Black, board, ctx, o.turnEnded ? &ev : nullptr);
        }
        if (board.isTerminal()) continue;
        Action n1 = p1.chooseTurnAction(board, ctx);
        Action n2 = p2.chooseTurnAction(board, ctx);
        assert(n1.isSpawn == n2.isSpawn && n1.from == n2.from && n1.to == n2.to);
        compared++;
    }
    assert(compared > 0);
    std::cout << "[ok] blindOpponentIdentity: next decision independent of the moved card's identity (remap="
              << remap << ", fogLeaves=" << fogLeaves << ", " << compared << " positions)\n";
}

// In fog-leaf mode the incremental accumulator updates inside a simulation must match a full refresh. The search
// does not expose its internals, so check the identity the incremental path relies on: for any move, updating
// the from/to squares' fog planes reproduces a full fog refresh.
void testFogIncrementalMatchesRefresh() {
    std::mt19937 netRng(5);
    Network net(netRng);
    std::mt19937 rng(9);
    BeliefState belief;
    belief.resetForNewGame();
    double worst = 0.0;
    for (uint64_t g = 0; g < 20; g++) {
        Board board = setupBoard(g + 30);
        Determinization d = determinize(board, Faction::Red, belief, rng);
        Board w = d.board;
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        for (int ply = 0; ply < 30 && !w.isTerminal(); ply++) {
            auto legal = generateLegalActions(w, ctx);
            if (legal.empty()) break;
            Action a = legal[rng() % legal.size()];
            for (int fi = 0; fi < 2; fi++) {
                Faction f = static_cast<Faction>(fi);
                std::vector<float> acc;
                net.refreshAccumulator(w, f, belief, false, acc);
                auto oldFrom = squarePlaneVector(w, a.from, f, belief, false);
                auto oldTo = squarePlaneVector(w, a.to, f, belief, false);
                Board w2 = w;
                TurnContext c2 = ctx;
                if (a.isSpawn) applyAction(w2, c2, a, RankVal::Nine, suitsOf(ctx.mover)[0]);
                else applyAction(w2, c2, a);
                net.updateAccumulatorForSquare(acc, oldFrom, squarePlaneVector(w2, a.from, f, belief, false), a.from);
                if (!(a.from == a.to))
                    net.updateAccumulatorForSquare(acc, oldTo, squarePlaneVector(w2, a.to, f, belief, false), a.to);
                std::vector<float> full;
                net.refreshAccumulator(w2, f, belief, false, full);
                for (size_t i = 0; i < full.size(); i++) worst = std::max(worst, static_cast<double>(std::abs(full[i] - acc[i])));
            }
            ApplyOutcome o = a.isSpawn ? applyAction(w, ctx, a, RankVal::Nine, suitsOf(ctx.mover)[0]) : applyAction(w, ctx, a);
            if (o.turnEnded) {
                Faction m = ctx.mover;
                resolveAllCombats(w, m);
                if (!w.isTerminal()) ctx.resetForNewTurn(otherFaction(m));
            }
        }
    }
    assert(worst < 1e-3);
    std::cout << "[ok] fog-view incremental accumulator matches a full refresh (max |diff| " << worst << ")\n";
}

// With validateRootReuse the network player never plays an illegal action: every game it plays must replay as
// legal (the replay checks each recorded action against the legal list). The historical search is counted, not
// asserted on.
void testNetPlaysLegally() {
    std::mt19937 netRng(17);
    Network net(netRng);
    int illegalOld = 0, illegalNew = 0, games = 0;
    for (int fixed = 0; fixed < 2; fixed++) {
        SearchConfig cfg;
        cfg.numThreads = 1;
        cfg.simsBase = 64;
        cfg.simsHardCap = 64;
        cfg.stopEarlyIfMarginAbove = 2.0;
        cfg.dirichletEpsilon = 0.0;
        cfg.recordViews = 0;
        cfg.remapHiddenMoves = fixed;
        cfg.blindOpponentIdentity = fixed;
        cfg.validateRootReuse = fixed;
        for (uint64_t g = 0; g < 8; g++) {
            std::mt19937 driver(static_cast<uint32_t>(400 + g));
            AIActor red(Faction::Red, &net, cfg, 90 + g);
            BaselineActor black(Faction::Black, defaultPersonalityRoster()[g % 3], 60 + g);
            std::vector<TrainingExample> unused;
            GameRecord rec;
            playGame(red, black, driver, unused, 500, nullptr, nullptr, nullptr, &rec);
            std::string err;
            const bool ok = replayGameRecord(rec, nullptr, &err);
            if (!ok) (fixed ? illegalNew : illegalOld)++;
            if (fixed) games++;
        }
    }
    assert(illegalNew == 0);
    std::cout << "[ok] validateRootReuse: " << games << " network games replay as fully legal (historical search: "
              << illegalOld << " of 8 games contained an illegal move)\n";
}

} // namespace

int main() {
    testRemapReplay();
    testRemapKeepsKnownIdentity();
    testBlindIdentity(false, false);
    testBlindIdentity(true, false);
    testBlindIdentity(true, true);
    testFogIncrementalMatchesRefresh();
    testNetPlaysLegally();
    std::cout << "All PLAN_V7 search-fix tests passed.\n";
    return 0;
}
