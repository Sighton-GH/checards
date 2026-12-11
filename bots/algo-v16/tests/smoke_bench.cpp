// smoke_bench.cpp — benchmark bots (benchmark_bots.hpp) and the fair-fog
// heatmap tool (heatmap.hpp).
//
// The properties that matter here:
//   * determinism: a fixed seed produces the same action / same map,
//   * legality: every bot returns an action generateLegalActions() offered,
//   * information hygiene: changing a hidden card's true identity (without
//     revealing it) cannot change a heatmap, because determinize() is the
//     only source of that information,
//   * the three heatmap components line up with the legal-action counts.

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include "checards/benchmark_bots.hpp"
#include "checards/heatmap.hpp"
#include "checards/selfplay.hpp"

using namespace checards;

namespace {

bool sameAction(const Action& a, const Action& b) {
    return a.isSpawn == b.isSpawn && a.from == b.from && a.to == b.to;
}

bool isLegal(const std::vector<Action>& legal, const Action& a) {
    for (const Action& l : legal)
        if (sameAction(l, a)) return true;
    return false;
}

Board makeBoard(Rank blackHiddenRank = RankVal::King) {
    Board b;
    b.grid[3][3].push(Card(RankVal::Queen, SuitVal::Diamonds, Faction::Red, true));
    b.grid[3][4].push(Card(RankVal::King, SuitVal::Hearts, Faction::Red, true));
    b.grid[2][2].push(Card(RankVal::Ten, SuitVal::Clubs, Faction::Black, true));
    Card hidden(blackHiddenRank, SuitVal::Spades, Faction::Black, true);
    hidden.revealed = false;
    b.grid[4][4].push(hidden);
    b.recomputeAcesAlive();
    return b;
}

TurnContext redToMove() {
    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);
    return ctx;
}

void assertHeatmapClose(const Heatmap& a, const Heatmap& b) {
    for (size_t i = 0; i < kNumSquares; i++) {
        assert(std::abs(a.mobilityFrom[i] - b.mobilityFrom[i]) < 1e-9);
        assert(std::abs(a.mobilityTo[i] - b.mobilityTo[i]) < 1e-9);
        assert(std::abs(a.movesNowEmpty[i] - b.movesNowEmpty[i]) < 1e-9);
        assert(std::abs(a.movesNowAttack[i] - b.movesNowAttack[i]) < 1e-9);
        assert(std::abs(a.movesNowReinforce[i] - b.movesNowReinforce[i]) < 1e-9);
        assert(std::abs(a.movesNowSpawn[i] - b.movesNowSpawn[i]) < 1e-9);
        assert(std::abs(a.cardsNow[i] - b.cardsNow[i]) < 1e-9);
        assert(std::abs(a.turnReach[i] - b.turnReach[i]) < 1e-9);
        assert(std::abs(a.attack[i] - b.attack[i]) < 1e-9);
        assert(std::abs(a.defense[i] - b.defense[i]) < 1e-9);
        assert(std::abs(a.pressure[i] - b.pressure[i]) < 1e-9);
        assert(std::abs(a.enemyAttackers[i] - b.enemyAttackers[i]) < 1e-9);
        assert(std::abs(a.aceThreat[i] - b.aceThreat[i]) < 1e-9);
        assert(std::abs(a.jokerThreat[i] - b.jokerThreat[i]) < 1e-9);
    }
}

void testHeatmapMobilityMatchesLegalActions() {
    Board b = makeBoard();
    BeliefState belief;
    belief.resetForNewGame();
    TurnContext ctx = redToMove();
    std::mt19937 rng(5);
    Heatmap h = computeHeatmap(b, belief, Faction::Red, ctx, rng, 1);
    std::mt19937 rng2(5);
    Determinization det = determinize(b, Faction::Red, belief, rng2);
    std::vector<Action> legal = generateLegalActions(det.board, ctx);
    int moves = 0, spawns = 0;
    for (const Action& a : legal) (a.isSpawn ? spawns : moves)++;
    double from = 0, to = 0, empty = 0, atk = 0, rein = 0, spawn = 0;
    for (int i = 0; i < kNumSquares; i++) {
        from += h.mobilityFrom[i]; to += h.mobilityTo[i];
        empty += h.movesNowEmpty[i]; atk += h.movesNowAttack[i]; rein += h.movesNowReinforce[i];
        spawn += h.movesNowSpawn[i];
        assert(h.cardsNow[i] <= h.mobilityTo[i] + 1e-9 && "distinct cards cannot exceed concrete move actions");
        assert(h.turnReach[i] + 1e-9 >= h.cardsNow[i] && "reach within the turn contains the first-step arrivals");
    }
    assert(std::abs(from - moves) < 1e-9);
    assert(std::abs(to - (moves + spawns)) < 1e-9);
    assert(std::abs(empty + atk + rein - moves) < 1e-9 && "move categories partition the non-spawn legal actions");
    assert(std::abs(spawn - spawns) < 1e-9);
    std::cout << "[ok] heatmap mobility/category totals equal generateLegalActions (" << moves << " moves (" << empty
              << " empty, " << atk << " attack, " << rein << " reinforce), " << spawns << " spawns)\n";
}

void testHeatmapDeterminismAndHiddenCardHygiene() {
    BeliefState belief;
    belief.resetForNewGame();
    TurnContext ctx = redToMove();

    std::mt19937 r1(11), r2(11);
    Heatmap a = computeHeatmap(makeBoard(RankVal::King), belief, Faction::Red, ctx, r1, 8);
    Heatmap b = computeHeatmap(makeBoard(RankVal::King), belief, Faction::Red, ctx, r2, 8);
    assertHeatmapClose(a, b);

    // Same public position, different true identity under the hidden flag:
    // a fair-fog calculation must not notice.
    std::mt19937 r3(11);
    Heatmap c = computeHeatmap(makeBoard(RankVal::Nine), belief, Faction::Red, ctx, r3, 8);
    assertHeatmapClose(a, c);
    std::cout << "[ok] heatmap is deterministic and reads no hidden card identity\n";
}

void testHeatmapMirrorSymmetry() {
    Board b = makeBoard();
    BeliefState belief;
    belief.resetForNewGame();
    TurnContext ctx = redToMove();
    std::mt19937 r1(17), r2(17);
    Heatmap h = computeHeatmap(b, belief, Faction::Red, ctx, r1, 4);

    Board m;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& src = b.grid[x][y];
            for (int i = 0; i < src.count; i++)
                m.grid[kBoardSize - 1 - x][y].push(src.cards[i]);
        }
    m.recomputeAcesAlive();
    Heatmap hm = computeHeatmap(m, belief, Faction::Red, ctx, r2, 4);
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const int i = squareIndex(Coordinate{static_cast<int8_t>(x), static_cast<int8_t>(y)});
            const int j = squareIndex(Coordinate{static_cast<int8_t>(kBoardSize - 1 - x), static_cast<int8_t>(y)});
            assert(std::abs(h.mobilityFrom[i] - hm.mobilityFrom[j]) < 1e-9);
            assert(std::abs(h.mobilityTo[i] - hm.mobilityTo[j]) < 1e-9);
            assert(std::abs(h.movesNowEmpty[i] - hm.movesNowEmpty[j]) < 1e-9);
            assert(std::abs(h.movesNowAttack[i] - hm.movesNowAttack[j]) < 1e-9);
            assert(std::abs(h.movesNowReinforce[i] - hm.movesNowReinforce[j]) < 1e-9);
            assert(std::abs(h.movesNowSpawn[i] - hm.movesNowSpawn[j]) < 1e-9);
            assert(std::abs(h.cardsNow[i] - hm.cardsNow[j]) < 1e-9);
            assert(std::abs(h.turnReach[i] - hm.turnReach[j]) < 1e-9);
            assert(std::abs(h.defense[i] - hm.defense[j]) < 1e-9);
            assert(std::abs(h.enemyAttackers[i] - hm.enemyAttackers[j]) < 1e-9);
        }
    std::cout << "[ok] heatmap mirrors with the board (no left/right asymmetry)\n";
}

void testBenchmarkBotsIgnoreHiddenIdentities() {
    // Same public position, different true identity behind the hidden flag:
    // a fair bot (belief determinization only) must choose the same action.
    BeliefState belief;
    belief.resetForNewGame();
    TurnContext ctx = redToMove();
    for (const std::string& name : {std::string("tactical-1"), std::string("tactical-2"), std::string("mcts-12"),
                                    std::string("belief-8")}) {
        std::string err;
        auto b1 = makeBenchmarkBot(name, Faction::Red, 55, &err);
        auto b2 = makeBenchmarkBot(name, Faction::Red, 55, &err);
        Action a1 = b1->chooseAction(makeBoard(RankVal::King), ctx, belief);
        Action a2 = b2->chooseAction(makeBoard(RankVal::Nine), ctx, belief);
        assert(sameAction(a1, a2) && "a hidden card's true rank must not change a fair bot's choice");
    }
    std::cout << "[ok] benchmark bots do not read hidden card identities\n";
}

void testBenchmarkBotsAreLegalAndDeterministic() {
    Board b = makeBoard();
    BeliefState belief;
    belief.resetForNewGame();
    TurnContext ctx = redToMove();
    std::vector<Action> legal = generateLegalActions(b, ctx);
    assert(!legal.empty());

    for (const std::string& name : {std::string("tactical-1"), std::string("tactical-2"), std::string("mcts-12"),
                                    std::string("belief-8")}) {
        std::string err;
        auto bot = makeBenchmarkBot(name, Faction::Red, 99, &err);
        assert(bot != nullptr);
        Action first = bot->chooseAction(b, ctx, belief);
        assert(isLegal(legal, first) && "benchmark bot must return a legal action");
        auto bot2 = makeBenchmarkBot(name, Faction::Red, 99, &err);
        Action second = bot2->chooseAction(b, ctx, belief);
        assert(sameAction(first, second) && "same seed must reproduce the same decision");
    }
    std::string err;
    assert(makeBenchmarkBot("not-a-bot", Faction::Red, 1, &err) == nullptr && !err.empty());

    bool threw = false;
    try {
        BenchmarkActor actor(Faction::Red, "not-a-bot", 1);
        (void)actor;
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw && "an unknown benchmark name must fail loudly, not silently fall back");
    std::cout << "[ok] benchmark bots are legal, deterministic for a fixed seed, and reject unknown names\n";
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    testHeatmapMobilityMatchesLegalActions();
    testHeatmapDeterminismAndHiddenCardHygiene();
    testHeatmapMirrorSymmetry();
    testBenchmarkBotsIgnoreHiddenIdentities();
    testBenchmarkBotsAreLegalAndDeterministic();
    std::cout << "\nAll benchmark/heatmap tests passed.\n";
    return 0;
}
