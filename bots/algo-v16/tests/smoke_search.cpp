#include <cassert>
#include <iostream>
#include <random>
#include "checards/search.hpp"

using namespace checards;

static void runSearchIntegrationSmoke() {
    Board b;
    // Red: 2 aces + a few high cards, all in Red's setup zone.
    b.grid[3][0].push(Card(RankVal::Ace, SuitVal::Diamonds, Faction::Red, true));
    b.grid[3][0].cards[0].isInitial = true;
    b.grid[4][0].push(Card(RankVal::Ace, SuitVal::Hearts, Faction::Red, true));
    b.grid[2][1].push(Card(RankVal::King, SuitVal::Diamonds, Faction::Red, true));
    b.grid[5][1].push(Card(RankVal::Nine, SuitVal::Hearts, Faction::Red, true));
    b.grid[3][2].push(Card(RankVal::Queen, SuitVal::Diamonds, Faction::Red, true));

    // Black: 2 aces + a few high cards, hidden from Red.
    b.grid[3][6].push(Card(RankVal::Ace, SuitVal::Clubs, Faction::Black, true));
    b.grid[4][6].push(Card(RankVal::Ace, SuitVal::Spades, Faction::Black, true));
    b.grid[2][5].push(Card(RankVal::King, SuitVal::Clubs, Faction::Black, true));
    b.grid[5][5].push(Card(RankVal::Ten, SuitVal::Spades, Faction::Black, true));
    b.grid[3][4].push(Card(RankVal::Jack, SuitVal::Clubs, Faction::Black, true));

    b.drawPileSize[factionIndex(Faction::Red)] = 3;
    b.drawPileSize[factionIndex(Faction::Black)] = 3;
    b.recomputeAcesAlive();

    BeliefState belief;
    belief.resetForNewGame();
    // Red's own cards are never "hidden" from Red's own belief bookkeeping in
    // this test harness (search.cpp only ever samples the *opponent's* pool),
    // so we don't need to touch belief for Red's cards here. We do reveal
    // nothing about Black; the search must determinize Black's 5 hidden cards.

    std::mt19937 rng(123);
    Network net(rng);

    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);

    SearchConfig cfg;
    cfg.numThreads = 2;
    cfg.baseTimeMs = 150;
    cfg.hardCapMs = 400;
    cfg.minIterationsBeforeTimeCheck = 8;

    SearchTree tree(Faction::Red, &net, cfg);
    tree.resetRoot(b, ctx, belief);

    auto result = tree.search();
    std::cout << "iterations=" << result.totalIterations
              << " rootValue=" << result.rootValueEstimate
              << " gate=" << result.rootTacticalityGate << "\n";
    std::cout << "bestAction: isSpawn=" << result.bestAction.isSpawn
              << " from=(" << (int)result.bestAction.from.x << "," << (int)result.bestAction.from.y << ")"
              << " to=(" << (int)result.bestAction.to.x << "," << (int)result.bestAction.to.y << ")\n";

    assert(result.totalIterations > 0);
    float policySum = 0.f;
    for (float p : result.visitPolicy) policySum += p;
    assert(policySum > 0.9f && policySum < 1.1f);

    // The chosen action must be a real legal action for Red from this position.
    auto legal = generateLegalActions(b, ctx);
    bool found = false;
    for (auto& a : legal) {
        if (a.isSpawn == result.bestAction.isSpawn && a.from == result.bestAction.from && a.to == result.bestAction.to) {
            found = true;
            break;
        }
    }
    assert(found && "search must return a legal action");

    // Advance the tree by that action and confirm a second (short) search
    // still runs cleanly on the reused subtree.
    Board afterBoard = b;
    TurnContext afterCtx = ctx;
    Rank sr = RankVal::Nine; Suit ss = SuitVal::Clubs;
    if (!result.bestAction.isSpawn) {
        applyAction(afterBoard, afterCtx, result.bestAction);
    } else {
        applyAction(afterBoard, afterCtx, result.bestAction, sr, ss);
    }
    if (afterCtx.movesRemaining == 0 && !afterBoard.isTerminal()) {
        resolveAllCombats(afterBoard, Faction::Red);
        afterCtx.resetForNewTurn(Faction::Black);
    }
    tree.advanceRoot(result.bestAction, afterBoard, afterCtx, belief);
    auto result2 = tree.search();
    std::cout << "second search iterations=" << result2.totalIterations << "\n";
    assert(result2.totalIterations > 0);

    std::cout << "\nSearch integration smoke test passed.\n";
}

// Regression test for the backprop sign-convention bug (see the long
// comment above SearchTree::runOneIteration in search.cpp): before the fix,
// every node accumulated a raw, unflipped root-relative value and PUCT
// always maximized it — which silently modeled the OPPONENT as trying to
// help the root player win, rather than beat them, at every other ply.
//
// This has to hinge on an EXACT terminal value to be a fair test: a
// leaf evaluation via the (untrained, effectively random) network isn't a
// reliable enough signal either way to prove anything. So: Red has exactly
// one Ace on the board. Moving it one step brings it adjacent to Black's
// King; a lone Ace loses to *anything* that attacks it (combat.hpp rule 1),
// so if Black then captures, Red hits zero Aces — an exact, network-
// independent terminal loss. Every other direction keeps it out of range.
// A correctly-adversarial search must discover "Black's best reply there is
// a forced win for Black" and route around it; a search that models the
// opponent as cooperative has no mechanism to penalize walking into range
// at all, since it never expects Black to want to capture in the first
// place.
static void testAdversarialNotCooperative() {
    Board b;
    b.grid[2][2].push(Card(RankVal::Ace, SuitVal::Diamonds, Faction::Red, true));
    b.grid[0][0].push(Card(RankVal::King, SuitVal::Diamonds, Faction::Red, true));
    b.grid[4][2].push(Card(RankVal::King, SuitVal::Clubs, Faction::Black, true));
    b.grid[5][6].push(Card(RankVal::Ace, SuitVal::Clubs, Faction::Black, true));
    b.grid[6][6].push(Card(RankVal::Ace, SuitVal::Spades, Faction::Black, true));
    b.drawPileSize[0] = 0;
    b.drawPileSize[1] = 0;
    b.recomputeAcesAlive();
    assert(b.acesAlive[factionIndex(Faction::Red)] == 1);

    BeliefState belief;
    belief.resetForNewGame();
    // Black's King is deliberately left *revealed* so this test isolates the
    // backprop sign convention from any confound involving determinizing an
    // unknown piece's rank.
    b.grid[4][2].cards[0].revealed = true;
    belief.onReveal(RankVal::King, SuitVal::Clubs, Faction::Black);

    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);

    SearchConfig cfg;
    // Single-threaded + exact simulation budget: the point of this test is the
    // backprop sign, and neither a loaded machine nor the thread scheduler may
    // turn it into a different (shallower) search. The old wall-clock, 2-thread
    // setup made the assertion flaky in full-suite runs.
    cfg.numThreads = 1;
    cfg.simsBase = 12000;
    cfg.simsHardCap = 12000;
    cfg.baseTimeMs = 100000;
    cfg.hardCapMs = 100000;
    cfg.minIterationsBeforeTimeCheck = 16;
    cfg.dirichletEpsilon = 0.0; // no root noise: this test wants the pure exploitation signal, not exploration

    long intoRangeVisits = 0, awayVisits = 0;
    int badSeeds = 0;
    const int kNumSeeds = 6;
    for (uint64_t seed = 0; seed < kNumSeeds; seed++) {
        std::mt19937 rng(seed + 1);
        Network net(rng);
        SearchTree tree(Faction::Red, &net, cfg);
        tree.resetRoot(b, ctx, belief);
        // The constructor seeds from std::random_device; reseed so this test is
        // reproducible run-to-run (the trainer does the same for real games).
        tree.reseed(seed + 1);
        auto result = tree.search();

        // (2,2)->(3,2) is the move that walks the Ace adjacent to Black's King at (4,2).
        int intoRangeIdx = encodeMoveAction(Coordinate{2, 2}, /*E=*/2);
        intoRangeVisits += static_cast<long>(result.visitPolicy[intoRangeIdx] * result.totalIterations);
        for (int d = 0; d < 8; d++) {
            if (d == 2) continue;
            int idx = encodeMoveAction(Coordinate{2, 2}, d);
            awayVisits += static_cast<long>(result.visitPolicy[idx] * result.totalIterations);
        }
        std::cout << "  [seed " << seed << "] into-range visit share=" << result.visitPolicy[intoRangeIdx]
                  << ", totalIters=" << result.totalIterations << "\n";
        if (result.visitPolicy[intoRangeIdx] > 0.25f) badSeeds++;
    }
    std::cout << "  summed across " << kNumSeeds << " seeds: into-range=" << intoRangeVisits
              << " away-from-range=" << awayVisits << ", bad seeds=" << badSeeds << "\n";
    assert(awayVisits > intoRangeVisits * 5 &&
           "adversarial search should clearly avoid walking its only Ace into a forced capture");
    assert(badSeeds <= 1 && "at most one outlier seed should give heavy visit share to a forced-loss move");
    std::cout << "[ok] search treats the opponent as adversarial, not cooperative (avoids the forced loss)\n";
}

int main() {
    runSearchIntegrationSmoke();
    testAdversarialNotCooperative();
    std::cout << "\nAll search tests passed.\n";
    return 0;
}
