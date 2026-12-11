// smoke_p1a.cpp - PLAN_V7 P1a: the v7 feature layout (built by `make v7`).
//
// In a v6 build this suite only reports that it was skipped. In a v7 build it checks:
//   1. convert-v7: a v6 weights file loads into the v7 layout with zero weights on every new input, so the
//      network output is bit-identical with and without the new inputs (and identical to the v6 computation,
//      whose float operations are the same ones in the same order); truncated / oversized / wrong-layout files
//      are refused, and plain load() refuses a v6 file;
//   2. the incremental accumulator equals a full refresh after random play (moves, stacks, spawns, combat
//      reveals), in fog and concrete views, with the public counts synced as the search does;
//   3. mirror equivariance of the new planes;
//   4. fog and concrete views differ only in the v6 hidden-rank planes 7..13 and 20;
//   5. shards: v7 round trip; a v6 shard is refused.

#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include "checards/features.hpp"
#include "checards/network.hpp"
#include "checards/selfplay.hpp"
#include "checards/trainer.hpp"

using namespace checards;

#ifndef CHECARDS_FEATURES_V7
int main() {
    std::cout << "[skip] smoke_p1a: v6 build (run `make v7` and bin-v7/smoke_p1a for the P1a checks)\n";
    std::cout << "All P1a tests passed (skipped in a v6 build).\n";
    return 0;
}
#else

namespace {

Board randomGameBoard(uint64_t seed, int plies, std::mt19937& rng) {
    Board board;
    BaselineActor red(Faction::Red, defaultPersonalityRoster()[0], seed);
    BaselineActor black(Faction::Black, defaultPersonalityRoster()[1], seed + 1);
    red.performSetup(board);
    black.performSetup(board);
    board.recomputeAcesAlive();
    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);
    for (int p = 0; p < plies && !board.isTerminal(); p++) {
        auto legal = generateLegalActions(board, ctx);
        if (legal.empty()) break;
        Action a = legal[rng() % legal.size()];
        ApplyOutcome o = a.isSpawn ? applyAction(board, ctx, a, RankVal::Nine, suitsOf(ctx.mover)[0]) : applyAction(board, ctx, a);
        if (o.turnEnded) {
            Faction m = ctx.mover;
            resolveAllCombats(board, m);
            if (!board.isTerminal()) ctx.resetForNewTurn(otherFaction(m));
        }
    }
    return board;
}

void writeRandomV6Weights(const std::string& path, std::mt19937& rng, size_t extraFloats = 0, bool truncate = false) {
    std::normal_distribution<float> d(0.f, 0.08f);
    std::ofstream out(path, std::ios::binary);
    out.write("CHKNNUE1", 8);
    int32_t t = 123;
    out.write(reinterpret_cast<const char*>(&t), 4);
    auto put = [&](size_t n) {
        for (size_t i = 0; i < n; i++) { float v = d(rng); out.write(reinterpret_cast<const char*>(&v), 4); }
    };
    const size_t H = Network::kAccHidden, G = Network::kGlobalHidden, T = Network::kSharedTrunk;
    const size_t P = Network::kPolicyHidden, A = Network::kAuxHidden, V = Network::kValueHidden;
    const size_t act = kNumAtomicActions;
    put(static_cast<size_t>(kNumSquares * kV6PlanesPerSquare) * H); put(H); // accInput
    put(G * kV6GlobalFeatures); put(G);                                       // globalBranch
    put((H + G) * T); put(T);                                                 // trunk
    put(T * V); put(V); put(V * 3); put(3);                                   // value
    put(T * P); put(P); put(P * act); put(act);                               // tactical
    put(T * P); put(P); put(P * act); put(act);                               // strategic
    put(T); put(1);                                                           // gate
    put(T * A); put(A); put(A); put(1); put(A); put(1); put(A * 3); put(3);   // aux + material/territory/phase
    put(extraFloats);
    out.close();
    if (truncate) {
        std::ifstream in(path, std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        std::ofstream again(path, std::ios::binary | std::ios::trunc);
        again.write(all.data(), static_cast<std::streamsize>(all.size() - 40));
    }
}

bool sameOutput(const Network::Output& a, const Network::Output& b) {
    for (int i = 0; i < 3; i++) if (a.wdl[static_cast<size_t>(i)] != b.wdl[static_cast<size_t>(i)]) return false;
    for (int i = 0; i < kNumAtomicActions; i++)
        if (a.tacticalLogits[static_cast<size_t>(i)] != b.tacticalLogits[static_cast<size_t>(i)] ||
            a.strategicLogits[static_cast<size_t>(i)] != b.strategicLogits[static_cast<size_t>(i)])
            return false;
    return a.tacticalityGate == b.tacticalityGate && a.materialEval == b.materialEval && a.territoryEval == b.territoryEval;
}

void testConverter() {
    std::mt19937 rng(1);
    const std::string path = "p1a_v6_weights.tmp";
    writeRandomV6Weights(path, rng);
    std::mt19937 dummy(2);
    Network net(dummy);
    assert(!net.load(path)); // plain load refuses the other layout
    assert(net.loadConvertedFromV6(path));
    assert(net.adamT == 0);
    // every new accumulator row and every new global column is exactly zero
    for (int sq = 0; sq < kNumSquares; sq++)
        for (int p = kV6PlanesPerSquare; p < kPlanesPerSquare; p++)
            for (int h = 0; h < Network::kAccHidden; h++)
                assert(net.accInput.W[static_cast<size_t>((sq * kPlanesPerSquare + p) * Network::kAccHidden + h)] == 0.f);
    for (int o = 0; o < Network::kGlobalHidden; o++)
        for (int i = kV6GlobalFeatures; i < kNumGlobalFeatures; i++)
            assert(net.globalBranch.W[static_cast<size_t>(o * kNumGlobalFeatures + i)] == 0.f);

    // Output identical with and without the new inputs, on real positions from both perspectives and views.
    int checked = 0;
    for (uint64_t g = 0; g < 12; g++) {
        Board b = randomGameBoard(g + 1, static_cast<int>(rng() % 80), rng);
        BeliefState belief;
        belief.syncFromBoard(b);
        for (int fi = 0; fi < 2; fi++)
            for (int concrete = 0; concrete < 2; concrete++) {
                const Faction f = static_cast<Faction>(fi);
                auto sparse = fullPieceSquareFeatures(b, f, belief, concrete != 0);
                auto glob = globalFeatures(b, f, kMovesPerTurn, f, belief, concrete != 0);
                std::vector<WeightedFeature> v6only;
                for (const auto& w : sparse)
                    if (w.index % kPlanesPerSquare < kV6PlanesPerSquare) v6only.push_back(w);
                auto glob6 = glob;
                for (int i = kV6GlobalFeatures; i < kNumGlobalFeatures; i++) glob6[static_cast<size_t>(i)] = 0.f;
                assert(v6only.size() < sparse.size()); // the new planes really fire
                assert(sameOutput(net.forward(sparse, glob, nullptr), net.forward(v6only, glob6, nullptr)));
                checked++;
            }
    }
    // A converted network round-trips through the v7 format.
    assert(net.save(path + ".v7"));
    Network back(dummy);
    assert(back.load(path + ".v7"));
    assert(back.accInput.W == net.accInput.W && back.globalBranch.W == net.globalBranch.W);
    // Damaged inputs are refused.
    writeRandomV6Weights(path, rng, 7);
    assert(!net.loadConvertedFromV6(path));
    writeRandomV6Weights(path, rng, 0, true);
    assert(!net.loadConvertedFromV6(path));
    assert(!net.loadConvertedFromV6(path + ".v7")); // a v7 file is not a v6 file
    std::remove(path.c_str());
    std::remove((path + ".v7").c_str());
    std::cout << "[ok] convert-v7: new inputs have zero weight; outputs bit-identical with/without them (" << checked
              << " evaluations); bad files refused\n";
}

void testIncrementalMatchesRefresh() {
    std::mt19937 netRng(5);
    Network net(netRng);
    // make the new rows non-zero so the check actually covers them
    std::normal_distribution<float> d(0.f, 0.05f);
    for (auto& w : net.accInput.W) w = d(netRng);
    std::mt19937 rng(9);
    double worst = 0.0;
    long long steps = 0;
    for (uint64_t g = 0; g < 16; g++) {
        Board w = randomGameBoard(g + 40, 0, rng);
        BeliefState belief;
        belief.resetForNewGame();
        belief.syncPublicCounts(w); // as SearchTree does at its root
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        for (int concrete = 0; concrete < 2; concrete++) {
            Board b = w;
            TurnContext c = ctx;
            std::array<std::vector<float>, 2> acc;
            for (int fi = 0; fi < 2; fi++) net.refreshAccumulator(b, static_cast<Faction>(fi), belief, concrete != 0, acc[static_cast<size_t>(fi)]);
            for (int ply = 0; ply < 120 && !b.isTerminal(); ply++) {
                auto legal = generateLegalActions(b, c);
                if (legal.empty()) break;
                // prefer attacks now and then so combat reveals are exercised
                Action a = legal[rng() % legal.size()];
                for (const Action& l : legal)
                    if (!l.isSpawn && b.at(l.to).hasFaction(otherFaction(c.mover)) && rng() % 3 == 0) { a = l; break; }
                std::array<std::array<float, kPlanesPerSquare>, 2> oldFrom, oldTo;
                for (int fi = 0; fi < 2; fi++) {
                    oldFrom[static_cast<size_t>(fi)] = squarePlaneVector(b, a.from, static_cast<Faction>(fi), belief, concrete != 0);
                    oldTo[static_cast<size_t>(fi)] = squarePlaneVector(b, a.to, static_cast<Faction>(fi), belief, concrete != 0);
                }
                ApplyOutcome o = a.isSpawn ? applyAction(b, c, a, RankVal::Nine, suitsOf(c.mover)[0]) : applyAction(b, c, a);
                for (int fi = 0; fi < 2; fi++) {
                    const Faction f = static_cast<Faction>(fi);
                    if (!a.isSpawn)
                        net.updateAccumulatorForSquare(acc[static_cast<size_t>(fi)], oldFrom[static_cast<size_t>(fi)],
                                                       squarePlaneVector(b, a.from, f, belief, concrete != 0), a.from);
                    if (!(a.from == a.to) || a.isSpawn)
                        net.updateAccumulatorForSquare(acc[static_cast<size_t>(fi)], oldTo[static_cast<size_t>(fi)],
                                                       squarePlaneVector(b, a.to, f, belief, concrete != 0), a.to);
                }
                if (o.turnEnded) {
                    // combat squares, exactly as SearchTree::finishTurnIncremental does
                    std::array<std::vector<std::pair<Coordinate, std::array<float, kPlanesPerSquare>>>, 2> before;
                    for (int x = 0; x < kBoardSize; x++)
                        for (int y = 0; y < kBoardSize; y++) {
                            Coordinate sq{static_cast<int8_t>(x), static_cast<int8_t>(y)};
                            if (b.at(sq).hasFaction(Faction::Red) && b.at(sq).hasFaction(Faction::Black))
                                for (int fi = 0; fi < 2; fi++)
                                    before[static_cast<size_t>(fi)].push_back({sq, squarePlaneVector(b, sq, static_cast<Faction>(fi), belief, concrete != 0)});
                        }
                    const Faction m = c.mover;
                    resolveAllCombats(b, m);
                    for (int fi = 0; fi < 2; fi++)
                        for (auto& pr : before[static_cast<size_t>(fi)])
                            net.updateAccumulatorForSquare(acc[static_cast<size_t>(fi)], pr.second,
                                                           squarePlaneVector(b, pr.first, static_cast<Faction>(fi), belief, concrete != 0), pr.first);
                    if (!b.isTerminal()) c.resetForNewTurn(otherFaction(m));
                }
                for (int fi = 0; fi < 2; fi++) {
                    std::vector<float> full;
                    net.refreshAccumulator(b, static_cast<Faction>(fi), belief, concrete != 0, full);
                    for (size_t i = 0; i < full.size(); i++)
                        worst = std::max(worst, static_cast<double>(std::abs(full[i] - acc[static_cast<size_t>(fi)][i])));
                }
                steps++;
            }
        }
    }
    assert(worst < 1e-3);
    std::cout << "[ok] v7 incremental accumulator == full refresh over " << steps << " steps, fog and concrete (max |diff| "
              << worst << ")\n";
}

Board mirrorBoard(const Board& b) {
    Board m = b;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) m.grid[kBoardSize - 1 - x][y] = b.grid[x][y];
    return m;
}

void testMirrorAndViews() {
    std::mt19937 rng(3);
    int boards = 0;
    for (uint64_t g = 0; g < 10; g++) {
        Board b = randomGameBoard(g + 70, static_cast<int>(rng() % 90), rng);
        BeliefState belief;
        belief.syncFromBoard(b);
        for (int fi = 0; fi < 2; fi++) {
            const Faction f = static_cast<Faction>(fi);
            // mirror equivariance (fog view)
            auto feats = fullPieceSquareFeatures(b, f, belief, false);
            auto mfeats = fullPieceSquareFeatures(mirrorBoard(b), f, belief, false);
            std::set<std::pair<int, float>> a, c;
            for (const auto& w : mirrorPieceSquareFeatures(feats)) a.insert({w.index, w.weight});
            for (const auto& w : mfeats) c.insert({w.index, w.weight});
            assert(a == c);
            // fog vs concrete: only v6 planes 7..13 and 20 may differ
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++) {
                    Coordinate sq{static_cast<int8_t>(x), static_cast<int8_t>(y)};
                    auto fog = squarePlaneVector(b, sq, f, belief, false);
                    auto con = squarePlaneVector(b, sq, f, belief, true);
                    for (int p = 0; p < kPlanesPerSquare; p++) {
                        if ((p >= 7 && p <= 13) || p == 20) continue;
                        assert(fog[static_cast<size_t>(p)] == con[static_cast<size_t>(p)]);
                    }
                }
            // globals: v7 entries identical in both views
            auto gf = globalFeatures(b, f, kMovesPerTurn, f, belief, false);
            auto gc = globalFeatures(b, f, kMovesPerTurn, f, belief, true);
            for (int i = kV6GlobalFeatures; i < kNumGlobalFeatures; i++) assert(gf[static_cast<size_t>(i)] == gc[static_cast<size_t>(i)]);
        }
        boards++;
    }
    std::cout << "[ok] v7 planes are mirror-equivariant and view-independent outside the v6 hidden-rank planes ("
              << boards << " positions)\n";
}

// Fairness of the v7 inputs inside a search: two true boards that differ only in PRIVATE facts about the
// opponent's hidden cards (identities, consistently permuted; true move counts) must give identical features in
// every sampled world, for both perspectives and both views.
void testHiddenHistoryIsPrivate() {
    std::mt19937 rng(21);
    int compared = 0;
    for (uint64_t g = 0; g < 12; g++) {
        Board b1 = randomGameBoard(g + 90, 20 + static_cast<int>(rng() % 60), rng);
        // finish at a turn boundary is not needed: features are per square
        Board b2 = b1;
        const Faction me = Faction::Red, opp = Faction::Black;
        // permute hidden opponent identities among initial / spawned slots, and scramble their true move counts
        for (int initial = 0; initial < 2; initial++) {
            std::vector<Card*> slots;
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++)
                    for (int i = 0; i < b2.grid[x][y].count; i++) {
                        Card& c = b2.grid[x][y].cards[i];
                        if (c.owner == opp && !c.revealed && c.isInitial == (initial == 1)) slots.push_back(&c);
                    }
            std::vector<std::pair<Rank, Suit>> ids;
            for (Card* c : slots) ids.push_back({c->rank, c->suit});
            std::shuffle(ids.begin(), ids.end(), rng);
            for (size_t k = 0; k < slots.size(); k++) {
                slots[k]->rank = ids[k].first;
                slots[k]->suit = ids[k].second;
                if (slots[k]->pubMoved) slots[k]->moves = static_cast<uint8_t>(1 + rng() % 9);
            }
        }
        BeliefState belief;
        belief.syncFromBoard(b1);
        belief.syncPublicCounts(b1);
        const uint32_t seed = static_cast<uint32_t>(rng());
        std::mt19937 r1(seed), r2(seed);
        Determinization d1 = determinize(b1, me, belief, r1);
        Determinization d2 = determinize(b2, me, belief, r2);
        for (int fi = 0; fi < 2; fi++)
            for (int concrete = 0; concrete < 2; concrete++) {
                auto f1 = fullPieceSquareFeatures(d1.board, static_cast<Faction>(fi), belief, concrete != 0);
                auto f2 = fullPieceSquareFeatures(d2.board, static_cast<Faction>(fi), belief, concrete != 0);
                assert(f1.size() == f2.size());
                for (size_t i = 0; i < f1.size(); i++) assert(f1[i].index == f2[i].index && f1[i].weight == f2[i].weight);
                compared++;
            }
    }
    std::cout << "[ok] v7 features in sampled worlds ignore private facts about hidden opponent cards (" << compared
              << " comparisons)\n";
}

void testShards() {
    std::mt19937 rng(4);
    Board b = randomGameBoard(5, 30, rng);
    BeliefState belief;
    belief.syncFromBoard(b);
    TrainingExample ex;
    ex.perspective = Faction::Red;
    ex.sparse = fullPieceSquareFeatures(b, Faction::Red, belief, false);
    ex.global = globalFeatures(b, Faction::Red, kMovesPerTurn, Faction::Red, belief, false);
    std::vector<TrainingExample> v{ex};
    std::string bytes = encodeShard(v);
    assert(bytes.compare(0, 8, "CHKRPL07") == 0);
    std::vector<TrainingExample> back;
    assert(decodeShard(bytes, back) && back.size() == 1 && back[0].sparse.size() == ex.sparse.size());
    std::string v6 = bytes;
    v6.replace(0, 8, "CHKRPL02");
    assert(!decodeShard(v6, back)); // a v7 build never reads a v6 shard
    std::cout << "[ok] v7 shards round-trip; v6 shards are refused\n";
}

// A v6-layout shard (hand-built: 21 planes per square, 30 globals) converts to the v7 layout without losing anything.
template <class T> void putRaw(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof(T)); }
void testLegacyShardConversion() {
    std::string s("CHKRPL02", 8);
    putRaw<uint32_t>(s, 2);
    const std::vector<std::vector<std::pair<int32_t, float>>> feats = {
        {{0, 1.f}, {21, 0.5f}, {22, 1.f}, {48 * 21 + 20, 1.f}}, {{5 * 21 + 3, 1.f}, {17 * 21 + 12, 0.25f}}};
    for (int e = 0; e < 2; e++) {
        putRaw<int8_t>(s, static_cast<int8_t>(e));
        putRaw<uint32_t>(s, static_cast<uint32_t>(feats[static_cast<size_t>(e)].size()));
        for (const auto& f : feats[static_cast<size_t>(e)]) { putRaw<int32_t>(s, f.first); putRaw<float>(s, f.second); }
        for (int g = 0; g < kV6GlobalFeatures; g++) putRaw<float>(s, 0.01f * static_cast<float>(g + 1 + e));
        for (int pol = 0; pol < 2; pol++) { // tactical and strategic policy: two nonzero entries each
            putRaw<uint32_t>(s, 2);
            putRaw<uint16_t>(s, static_cast<uint16_t>(3 + e)); putRaw<float>(s, 0.75f);
            putRaw<uint16_t>(s, 391); putRaw<float>(s, 0.25f);
        }
        putRaw<float>(s, 0.5f); putRaw<float>(s, 0.1f); putRaw<float>(s, 0.9f); // gate, material, territory
        for (int k = 0; k < 3; k++) putRaw<float>(s, 1.f / 3.f);                   // phase
        putRaw<float>(s, 1.f); putRaw<float>(s, 0.f); putRaw<float>(s, 0.f);       // wdl
        putRaw<float>(s, 0.3f);                                                    // searchValue
        putRaw<uint8_t>(s, static_cast<uint8_t>(1u | 2u));                         // flags
    }
    s.append("ENDSHRD!", 8);

    std::vector<TrainingExample> out;
    assert(!decodeShard(s, out) && "a v7 build still refuses the raw v6 shard");
    assert(decodeShardLegacyV6(s, out) && out.size() == 2);
    // sq*21+p  ->  sq*37+p
    assert(out[0].sparse.size() == 4 && out[0].sparse[0].index == 0 && out[0].sparse[1].index == 1 * kPlanesPerSquare + 0 &&
           out[0].sparse[2].index == 1 * kPlanesPerSquare + 1 && out[0].sparse[3].index == 48 * kPlanesPerSquare + 20);
    assert(out[1].sparse[0].index == 5 * kPlanesPerSquare + 3 && out[1].sparse[1].index == 17 * kPlanesPerSquare + 12);
    assert(out[1].sparse[1].weight == 0.25f && out[0].perspective == Faction::Red);
    for (int g = 0; g < kV6GlobalFeatures; g++) assert(out[0].global[static_cast<size_t>(g)] == 0.01f * static_cast<float>(g + 1));
    for (int g = kV6GlobalFeatures; g < kNumGlobalFeatures; g++) assert(out[0].global[static_cast<size_t>(g)] == 0.f);
    assert(out[0].tacticalPolicy[3] == 0.75f && out[1].strategicPolicy[4] == 0.75f && out[0].tacticalPolicy[391] == 0.25f);
    assert(out[0].hasSearchValue && out[0].concreteView && out[0].searchValue == 0.3f && out[0].wdlTarget[0] == 1.f);
    std::vector<TrainingExample> back;
    assert(decodeShard(encodeShard(out), back) && back.size() == 2 && sameExample(back[0], out[0]) && sameExample(back[1], out[1]));
    std::string trunc = s.substr(0, s.size() - 9);
    assert(!decodeShardLegacyV6(trunc, out) && "a truncated legacy shard is rejected");
    std::cout << "[ok] v6 shards convert to the v7 layout (feature indices remapped, new globals zero, round trip exact)" << std::endl;
}

} // namespace

int main() {
    testConverter();
    testIncrementalMatchesRefresh();
    testMirrorAndViews();
    testHiddenHistoryIsPrivate();
    testShards();
    testLegacyShardConversion();
    std::cout << "All P1a tests passed.\n";
    return 0;
}
#endif
