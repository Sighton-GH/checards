#include <cassert>
#include <iostream>
#include <random>
#include "checards/action.hpp"
#include "checards/belief.hpp"
#include "checards/board.hpp"
#include "checards/combat.hpp"
#include "checards/features.hpp"
#include <cmath>
#include <map>
#include <set>
#include "checards/rules.hpp"
#include "checards/types.hpp"
#include "checards/zobrist.hpp"

using namespace checards;

static void testCombatRules() {
    using namespace RankVal;
    auto S = [](std::initializer_list<std::pair<Rank,int>> ranks) {
        // pair.second unused; helper just to build a StackSummary quickly
        StackSummary s;
        for (auto& p : ranks) {
            s.count++;
            if (p.first == Ace) s.aces++;
            else if (p.first == Joker) s.jokers++;
            s.sum += combatValue(p.first);
        }
        return s;
    };

    // 1) An attacking lone Joker vs. a lone defending Ace: both count as 1
    //    (a defending Ace is ALWAYS worth 1, whether alone or stacked — see
    //    the correction note in combat.hpp), so this is a tie -> mutual
    //    destruction. (An earlier version of this file asserted the
    //    opposite — that a lone defending Ace loses unconditionally — which
    //    was a misreading of the rules text; corrected per the designer.)
    {
        StackSummary att = S({{Joker,0}});
        StackSummary def = S({{Ace,0}});
        auto r = resolveCombat(att, def);
        assert(r.occurred && r.attackerDies && r.defenderDies);
        std::cout << "[ok] lone joker attacker vs lone defending ace: tie -> mutual destruction\n";
    }
    // 2) Ace vs ace: attacker's ace auto-wins, not mutual despite equal sum.
    {
        auto r = resolveCombat(S({{Ace,0}}), S({{Ace,0}}));
        assert(r.defenderDies && !r.attackerDies);
        std::cout << "[ok] ace vs ace: attacker wins outright (except-ace-against-ace rule)\n";
    }
    // 3) Two attacking aces beat a defending joker.
    {
        auto r = resolveCombat(S({{Ace,0},{Ace,0}}), S({{Joker,0}}));
        assert(r.defenderDies && !r.attackerDies);
        std::cout << "[ok] 2 aces beat defending joker\n";
    }
    // 4) One attacking ace vs defending joker: mutual destruction.
    {
        auto r = resolveCombat(S({{Ace,0}}), S({{Joker,0}}));
        assert(r.attackerDies && r.defenderDies);
        std::cout << "[ok] 1 ace vs joker: mutual destruction\n";
    }
    // 5) Defending joker alone beats a non-ace attacker.
    {
        auto r = resolveCombat(S({{King,0}}), S({{Joker,0}}));
        assert(r.attackerDies && !r.defenderDies);
        std::cout << "[ok] defending joker beats non-ace attacker\n";
    }
    // 6) Equal-value stacks (non-ace) -> mutual destruction.
    {
        auto r = resolveCombat(S({{Nine,0},{Nine,0}}), S({{King,0}}));
        // att sum = 18, def sum = 13 -> attacker should win (defender dies)
        assert(r.defenderDies && !r.attackerDies);
        auto r2 = resolveCombat(S({{King,0}}), S({{King,0}}));
        assert(r2.attackerDies && r2.defenderDies);
        std::cout << "[ok] standard sum comparison + equal-stack mutual destruction\n";
    }
    // 7) Defending ace inside a stack (not alone) just contributes 1 to the sum.
    {
        auto r = resolveCombat(S({{Nine,0}}), S({{Ace,0},{King,0}})); // def sum = 1+13=14 > att sum 9
        assert(r.attackerDies && !r.defenderDies);
        std::cout << "[ok] stacked defending ace counts as 1, not an auto-loss\n";
    }
}

static void testFreezeAfterAttack() {
    Board b;
    // Place a red 9 next to a black 9 so red's move onto it is an attack.
    b.grid[0][0].push(Card(RankVal::Nine, SuitVal::Diamonds, Faction::Red, true));
    b.grid[1][0].push(Card(RankVal::Nine, SuitVal::Clubs, Faction::Black, true));
    b.grid[3][3].push(Card(RankVal::King, SuitVal::Hearts, Faction::Red, true));

    TurnContext ctx; ctx.resetForNewTurn(Faction::Red);
    auto actions = generateLegalActions(b, ctx);
    // Find the attacking move (Diamonds-9 from (0,0) to (1,0)).
    Action attackAction;
    bool found = false;
    for (auto& a : actions) {
        if (!a.isSpawn && a.from == Coordinate{0,0} && a.to == Coordinate{1,0}) { attackAction = a; found = true; break; }
    }
    assert(found);
    auto outcome = applyAction(b, ctx, attackAction);
    assert(outcome.wasAttack);
    assert(!outcome.turnEnded); // 2 moves remain, and the King at (3,3) can still move
    assert(ctx.movesRemaining == 2);

    // The attacking 9 must now be frozen and NOT show up in further legal actions this turn.
    auto actions2 = generateLegalActions(b, ctx);
    for (auto& a : actions2) {
        if (!a.isSpawn) {
            bool isFrozenCard = (a.cardRank == RankVal::Nine && a.cardSuit == SuitVal::Diamonds);
            assert(!isFrozenCard && "frozen attacker must not be selectable again this turn");
        }
    }
    std::cout << "[ok] a card that attacks is frozen for the rest of the turn\n";
}

static Action mustFindMove(const Board& b, const TurnContext& ctx, Coordinate from, Coordinate to, Rank r, Suit su) {
    for (auto& a : generateLegalActions(b, ctx))
        if (!a.isSpawn && a.from == from && a.to == to && a.cardRank == r && a.cardSuit == su) return a;
    std::cerr << "expected legal move was not generated\n";
    assert(false);
    return Action{};
}

static int cardsOnBoard(const Board& b, Faction f) {
    int n = 0;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) n += b.grid[x][y].countOwner(f);
    return n;
}

// REGRESSION (found by ts_bridge/test/wasm_conformance.mjs): the 4-card stack limit is PER SIDE, but tiles used to hold
// only 4 cards in total. Moving onto a square that already held 4 cards removed the card from its source and then
// silently failed to place it, so the card vanished — no combat, no reveal. Attacking a full 4-stack, or a second
// attacker joining an attack on a 3-stack, both hit it.
static void testTileHoldsDefendersPlusAttackers() {
    using namespace RankVal;
    // (a) one attacker onto a FULL 4-stack of defenders
    {
        Board b;
        b.grid[3][3].push(Card(Nine, SuitVal::Clubs, Faction::Black, true));
        b.grid[3][3].push(Card(Ten, SuitVal::Spades, Faction::Black, true));
        b.grid[3][3].push(Card(Jack, SuitVal::Clubs, Faction::Black, true));
        b.grid[3][3].push(Card(Queen, SuitVal::Spades, Faction::Black, true));
        b.grid[3][2].push(Card(King, SuitVal::Diamonds, Faction::Red, true));
        b.grid[0][0].push(Card(Ace, SuitVal::Diamonds, Faction::Red, true));
        b.grid[0][6].push(Card(Ace, SuitVal::Clubs, Faction::Black, true));
        b.recomputeAcesAlive();
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        Action atk = mustFindMove(b, ctx, Coordinate{3, 2}, Coordinate{3, 3}, King, SuitVal::Diamonds);
        int redBefore = cardsOnBoard(b, Faction::Red);
        applyAction(b, ctx, atk);
        assert(cardsOnBoard(b, Faction::Red) == redBefore && "the attacker must still be on the board");
        assert(b.grid[3][3].count == 5);
        auto ev = resolveAllCombats(b, Faction::Red);
        assert(ev.size() == 1 && "combat must actually happen");
        assert(ev[0].attackerDied && !ev[0].defenderDied);
        assert(ev[0].attackerCards.size() == 1 && ev[0].defenderCards.size() == 4);
        assert(b.grid[3][3].count == 4 && b.grid[3][3].countOwner(Faction::Black) == 4);
    }
    // (b) a gang attack: three attackers (all 3 moves of the turn) on a 3-stack. Used to lose attackers 2 and 3.
    {
        Board b;
        b.grid[3][3].push(Card(Ten, SuitVal::Spades, Faction::Black, true));
        b.grid[3][3].push(Card(Jack, SuitVal::Clubs, Faction::Black, true));
        b.grid[3][3].push(Card(Queen, SuitVal::Spades, Faction::Black, true)); // 33 total
        b.grid[3][2].push(Card(King, SuitVal::Diamonds, Faction::Red, true));
        b.grid[2][2].push(Card(King, SuitVal::Hearts, Faction::Red, true));
        b.grid[4][2].push(Card(Queen, SuitVal::Hearts, Faction::Red, true)); // 38 total
        b.grid[0][0].push(Card(Ace, SuitVal::Diamonds, Faction::Red, true));
        b.grid[0][6].push(Card(Ace, SuitVal::Clubs, Faction::Black, true));
        b.recomputeAcesAlive();
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        applyAction(b, ctx, mustFindMove(b, ctx, Coordinate{3, 2}, Coordinate{3, 3}, King, SuitVal::Diamonds));
        applyAction(b, ctx, mustFindMove(b, ctx, Coordinate{2, 2}, Coordinate{3, 3}, King, SuitVal::Hearts));
        ApplyOutcome last = applyAction(b, ctx, mustFindMove(b, ctx, Coordinate{4, 2}, Coordinate{3, 3}, Queen, SuitVal::Hearts));
        assert(last.turnEnded);
        assert(b.grid[3][3].count == 6 && b.grid[3][3].countOwner(Faction::Red) == 3);
        auto ev = resolveAllCombats(b, Faction::Red);
        assert(ev.size() == 1 && ev[0].attackerCards.size() == 3 && ev[0].defenderCards.size() == 3);
        assert(ev[0].defenderDied && !ev[0].attackerDied && "38 beats 33");
        assert(b.grid[3][3].count == 3 && b.grid[3][3].countOwner(Faction::Red) == 3);
    }
    // (c) the per-side RULE is untouched: you still cannot stack a 5th of your own cards.
    {
        Board b;
        for (Rank r : {Nine, Ten, Jack, Queen}) b.grid[3][3].push(Card(r, SuitVal::Diamonds, Faction::Red, true));
        b.grid[3][2].push(Card(King, SuitVal::Hearts, Faction::Red, true));
        b.grid[0][0].push(Card(Ace, SuitVal::Diamonds, Faction::Red, true));
        b.grid[0][6].push(Card(Ace, SuitVal::Clubs, Faction::Black, true));
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        for (auto& a : generateLegalActions(b, ctx)) assert(!(a.to == Coordinate{3, 3} && a.from == Coordinate{3, 2}) && "own stack is capped at 4");
        assert(!b.moveCardPreserving(Coordinate{3, 2}, Coordinate{3, 3}, King, SuitVal::Hearts, Faction::Red));
        assert(b.grid[3][2].count == 1 && "a refused move must not delete the card from its source");
    }
    std::cout << "[ok] tiles hold a full defending stack plus attackers (attackers no longer vanish)\n";
}

static void testConsistentDeterminization() {
    // Build a board where Black has 4 hidden pieces on board plus 2 more
    // "remaining" in the draw pile (6 total unrevealed, matching a full
    // 13-card pool with 7 revealed... simplify: just check that across many
    // determinizations, the ace count among Black's hidden+future cards
    // never exceeds 2, and Aces never land on a non-initial (spawn) slot.
    Board b;
    b.grid[0][0].push(Card(RankVal::Joker, SuitVal::JokerSuit, Faction::Black, true));  // hidden, isInitial
    b.grid[1][0].push(Card(RankVal::Joker, SuitVal::JokerSuit, Faction::Black, true));  // hidden, isInitial
    b.grid[2][0].push(Card(RankVal::Joker, SuitVal::JokerSuit, Faction::Black, false)); // hidden, spawned
    b.grid[3][0].push(Card(RankVal::Joker, SuitVal::JokerSuit, Faction::Black, true));  // hidden, isInitial
    b.drawPileSize[factionIndex(Faction::Black)] = 2;

    BeliefState belief;
    belief.resetForNewGame();
    // Simulate 9 of Black's 13 cards already revealed & gone, leaving exactly
    // 4 (matching the 4 on-board placeholders above) + 2 future = 6... but
    // resetForNewGame starts all 13 unrevealed; to keep this test simple we
    // instead just directly shrink the pool to 6 remaining identities: the
    // 2 real aces (both diamonds/hearts) + joker + 3 high cards, matching
    // the 4 on-board slots (one of which is already a *placed* joker) + 2
    // future draws. We do this by revealing the other 7 identities.
    auto suits = suitsOf(Faction::Black);
    belief.onReveal(RankVal::Nine, suits[0], Faction::Black);
    belief.onReveal(RankVal::Nine, suits[1], Faction::Black);
    belief.onReveal(RankVal::Ten, suits[0], Faction::Black);
    belief.onReveal(RankVal::Ten, suits[1], Faction::Black);
    belief.onReveal(RankVal::Jack, suits[0], Faction::Black);
    belief.onReveal(RankVal::Jack, suits[1], Faction::Black);
    belief.onReveal(RankVal::Queen, suits[0], Faction::Black);
    // Remaining unrevealed: Queen(suits[1]), King(suits[0]), King(suits[1]), Joker, Ace(suits[0]), Ace(suits[1]) = 6. Good.

    std::mt19937 rng(42);
    for (int trial = 0; trial < 2000; trial++) {
        auto det = determinize(b, Faction::Red, belief, rng);
        int blackAcesSeen = 0;
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int i = 0; i < det.board.grid[x][y].count; i++) {
                    const Card& c = det.board.grid[x][y].cards[i];
                    if (c.owner == Faction::Black && c.rank == RankVal::Ace) {
                        blackAcesSeen++;
                        assert(c.isInitial && "an Ace must never be assigned to a spawned slot");
                    }
                }
        for (auto& fd : det.futureDraws[factionIndex(Faction::Black)]) {
            if (fd.first == RankVal::Ace) blackAcesSeen++;
        }
        assert(blackAcesSeen <= 2 && "determinization must never invent more aces than exist");
    }
    std::cout << "[ok] 2000 determinizations: never >2 aces, never an ace on a spawned slot\n";
}

static void testOwnFutureDrawsExcludeOnBoardCards() {
    // Regression test for a real bug found during review: determinize()'s
    // "own side" branch used to drain the *entire* remaining belief pool
    // into futureDraws without excluding cards already sitting on the
    // board, so a simulated future spawn could produce a card that was
    // simultaneously already placed elsewhere.
    Board b;
    auto suits = suitsOf(Faction::Red);
    b.grid[2][0].push(Card(RankVal::King, suits[0], Faction::Red, true));
    b.grid[3][0].push(Card(RankVal::Ace, suits[0], Faction::Red, true));
    b.grid[4][0].push(Card(RankVal::Ace, suits[1], Faction::Red, true));
    b.drawPileSize[factionIndex(Faction::Red)] = 4;

    BeliefState belief;
    belief.resetForNewGame();

    std::mt19937 rng(99);
    for (int trial = 0; trial < 500; trial++) {
        auto det = determinize(b, Faction::Red, belief, rng);
        for (auto& fd : det.futureDraws[factionIndex(Faction::Red)]) {
            bool matchesOnBoardKing = (fd.first == RankVal::King && fd.second == suits[0]);
            bool matchesOnBoardAce0 = (fd.first == RankVal::Ace && fd.second == suits[0]);
            bool matchesOnBoardAce1 = (fd.first == RankVal::Ace && fd.second == suits[1]);
            assert(!matchesOnBoardKing && !matchesOnBoardAce0 && !matchesOnBoardAce1 &&
                   "own future draws must never duplicate a card already on the board");
        }
    }
    std::cout << "[ok] 500 determinizations: own future draws never duplicate an already-placed own card\n";
}


// ---------------------------------------------------------------------------
// Mirror (left/right symmetry augmentation) tests.
//
// An involution check alone proves very little — the identity map is also an
// involution. The checks that actually matter are semantic: mirrored indices
// must describe the *physically mirrored* move/position.
// ---------------------------------------------------------------------------
static Board mirrorBoardPhysically(const Board& b) {
    Board m = b;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) m.grid[kBoardSize - 1 - x][y] = b.grid[x][y];
    return m;
}

static Board makeAsymmetricTestBoard() {
    Board b;
    b.grid[1][0].push(Card(RankVal::Ace, SuitVal::Diamonds, Faction::Red, true));
    b.grid[2][1].push(Card(RankVal::King, SuitVal::Diamonds, Faction::Red, true));
    b.grid[2][1].push(Card(RankVal::Nine, SuitVal::Hearts, Faction::Red, true)); // a stack, to exercise stack-depth planes
    b.grid[5][2].push(Card(RankVal::Queen, SuitVal::Hearts, Faction::Red, true));
    b.grid[0][6].push(Card(RankVal::Ace, SuitVal::Clubs, Faction::Black, true));
    b.grid[3][5].push(Card(RankVal::Ten, SuitVal::Spades, Faction::Black, true));
    b.grid[3][5].cards[0].revealed = true;
    b.grid[6][4].push(Card(RankVal::Jack, SuitVal::Clubs, Faction::Black, true)); // still hidden
    b.drawPileSize[0] = 3;
    b.drawPileSize[1] = 3;
    b.recomputeAcesAlive();
    return b;
}

static void testMirrorIndexSemantics() {
    std::set<int> image;
    for (int i = 0; i < kNumAtomicActions; i++) {
        int m = mirrorAtomicIndex(i);
        assert(m >= 0 && m < kNumAtomicActions);
        assert(mirrorAtomicIndex(m) == i && "mirroring twice must return the original index");
        image.insert(m);

        Action a = decodeAtomicAction(i, Faction::Red);
        Action ma = decodeAtomicAction(m, Faction::Red);
        if (i < kNumMoveActions) {
            // The real correctness check: the mirrored action's source AND destination
            // are the mirror images of the original's. (This is what validates the
            // direction-permutation table, not just its self-inverseness.)
            assert(ma.from == mirrorCoordinate(a.from));
            assert(ma.to.x == kBoardSize - 1 - a.to.x && ma.to.y == a.to.y);
        } else {
            assert(ma.to.x == kBoardSize - 1 - a.to.x && ma.to.y == a.to.y);
        }
    }
    assert(static_cast<int>(image.size()) == kNumAtomicActions && "mirror must be a bijection on action indices");

    for (int f = 0; f < kNumPieceSquareFeatures; f++) {
        int m = mirrorFeatureIndex(f);
        assert(m >= 0 && m < kNumPieceSquareFeatures);
        assert(mirrorFeatureIndex(m) == f);
        assert(m % kPlanesPerSquare == f % kPlanesPerSquare && "mirroring moves squares, never changes the plane");
    }
    std::cout << "[ok] mirror: bijective involution on all 399 action and 1029 feature indices; "
                 "mirrored moves land on mirrored squares\n";
}

static void testMirrorFeaturesMatchPhysicalMirror() {
    Board b = makeAsymmetricTestBoard();
    BeliefState belief;
    belief.resetForNewGame();
    belief.onReveal(RankVal::Ten, SuitVal::Spades, Faction::Black);
    Board mb = mirrorBoardPhysically(b);

    for (bool concrete : {true, false}) {
        for (Faction persp : {Faction::Red, Faction::Black}) {
            auto orig = fullPieceSquareFeatures(b, persp, belief, concrete);
            auto viaTransform = mirrorPieceSquareFeatures(orig);
            auto onMirroredBoard = fullPieceSquareFeatures(mb, persp, belief, concrete);
            std::map<int, float> A, B;
            for (auto& f : viaTransform) A[f.index] += f.weight;
            for (auto& f : onMirroredBoard) B[f.index] += f.weight;
            assert(A.size() == B.size());
            for (auto& kv : A) {
                assert(B.count(kv.first));
                assert(std::abs(B[kv.first] - kv.second) < 1e-6f);
            }
        }
    }
    std::cout << "[ok] mirror: transformed sparse features == features of the physically mirrored board "
                 "(both perspectives, fog-aware and concrete modes, including a stack)\n";
}

static void testMirroredLegalActionsAreMirroredSet() {
    Board b = makeAsymmetricTestBoard();
    Board mb = mirrorBoardPhysically(b);
    for (Faction mover : {Faction::Red, Faction::Black}) {
        TurnContext ctx;
        ctx.resetForNewTurn(mover);
        std::set<int> expected, actual;
        for (auto& a : generateLegalActions(b, ctx)) expected.insert(mirrorAtomicIndex(a.atomicIndex()));
        for (auto& a : generateLegalActions(mb, ctx)) actual.insert(a.atomicIndex());
        assert(!expected.empty());
        assert(expected == actual &&
               "a mirrored policy target must only put mass on actions that are legal in the mirrored position");
    }
    std::cout << "[ok] mirror: legal actions of the mirrored board == mirror of the original's legal actions "
                 "(moves and spawns, both movers)\n";
}

int main() {
    testCombatRules();
    testFreezeAfterAttack();
    testTileHoldsDefendersPlusAttackers();
    testConsistentDeterminization();
    testOwnFutureDrawsExcludeOnBoardCards();
    testMirrorIndexSemantics();
    testMirrorFeaturesMatchPhysicalMirror();
    testMirroredLegalActionsAreMirroredSet();
    std::cout << "\nAll core rules-engine smoke tests passed.\n";
    return 0;
}
