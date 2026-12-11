#include <cassert>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <random>
#include "checards/selfplay.hpp"

using namespace checards;


static void testMirrorExampleRoundTrip() {
    TrainingExample ex;
    ex.sparse = {{5, 1.0f}, {100, 0.6f}, {101, 0.4f}, {700, 1.0f}};
    ex.global.fill(0.25f);
    ex.tacticalPolicy[10] = 0.3f;
    ex.tacticalPolicy[395] = 0.7f; // a spawn-column slot
    ex.strategicPolicy[20] = 1.0f;
    ex.gateTarget = 0.4f; ex.materialTarget = -0.2f; ex.territoryTarget = 0.3f;
    ex.phaseTarget = {0.f, 1.f, 0.f};
    ex.wdlTarget = {1.f, 0.f, 0.f};
    ex.perspective = Faction::Red;

    TrainingExample m = mirrorExample(ex);
    TrainingExample mm = mirrorExample(m);

    // involution
    assert(mm.sparse.size() == ex.sparse.size());
    for (size_t i = 0; i < ex.sparse.size(); i++) {
        assert(mm.sparse[i].index == ex.sparse[i].index && mm.sparse[i].weight == ex.sparse[i].weight);
    }
    assert(mm.tacticalPolicy == ex.tacticalPolicy);
    assert(mm.strategicPolicy == ex.strategicPolicy);

    // everything mirror-invariant really is untouched
    assert(m.global == ex.global);
    assert(m.gateTarget == ex.gateTarget && m.materialTarget == ex.materialTarget &&
           m.territoryTarget == ex.territoryTarget);
    assert(m.phaseTarget == ex.phaseTarget && m.wdlTarget == ex.wdlTarget && m.perspective == ex.perspective);

    // total policy mass preserved, and the transform is non-trivial (it actually moved things)
    float s1 = 0, s2 = 0;
    for (float p : ex.tacticalPolicy) s1 += p;
    for (float p : m.tacticalPolicy) s2 += p;
    assert(std::abs(s1 - s2) < 1e-6f);
    assert(m.sparse[0].index != ex.sparse[0].index);
    assert(m.tacticalPolicy != ex.tacticalPolicy);
    std::cout << "[ok] mirrorExample: involution, invariants untouched, policy mass preserved, non-trivial\n";
}

// Exercises the arena gating *mechanics* (not whether gating makes training
// better — that needs a real run): that the best-net snapshot is a true deep
// copy, that a candidate which clears the threshold is promoted (best becomes
// equal to the trained candidate), and that one which doesn't leaves best
// completely untouched while the candidate keeps training past it.
static void testArenaGatingMechanics() {
    for (int mode = 0; mode < 2; mode++) {
        bool alwaysPromote = (mode == 0);
        std::mt19937 seedRng(11);
        Network net(seedRng);

        SearchConfig cfg;
        cfg.numThreads = 2;
        cfg.baseTimeMs = 25;
        cfg.hardCapMs = 60;
        cfg.minIterationsBeforeTimeCheck = 4;

        TrainingHarnessConfig h;
        h.useArenaGating = true;
        h.arenaGames = 2;
        h.arenaWinRateThreshold = alwaysPromote ? 0.0 : 1.01; // win rate is capped at 1.0, so 1.01 can never be met
        h.checkpointEveryGames = 1;
        h.trainStepsPerCheckpoint = 2;
        h.batchSize = 8;
        h.baselineOpponentFraction = 1.0; // games vs fast baseline bots, to keep this test quick
        // The system temp directory, not a literal "/tmp": that is <current drive>:\tmp on Windows and may not exist.
        h.checkpointPath = (std::filesystem::temp_directory_path() / "checards_arena_candidate.bin").string();
        h.bestModelPath = (std::filesystem::temp_directory_path() / "checards_arena_best.bin").string();

        TrainingHarness harness(&net, cfg, h, 5);
        assert(harness.bestNet != nullptr);
        std::vector<float> initialBestTrunk = harness.bestNet->trunk.W;
        assert(initialBestTrunk == net.trunk.W && "snapshot starts identical to the candidate");

        harness.runGames(1);
        assert(harness.arenaRoundsRun == 1);
        if (alwaysPromote) {
            assert(harness.arenaPromotions == 1);
            assert(harness.bestNet->trunk.W == net.trunk.W && "promotion copies the trained candidate into best");
            assert(harness.bestNet->trunk.W != initialBestTrunk);
        } else {
            assert(harness.arenaPromotions == 0);
            assert(harness.bestNet->trunk.W == initialBestTrunk && "a rejected candidate must not touch best");
            assert(net.trunk.W != initialBestTrunk && "the candidate really did train past the snapshot");
        }
    }

    // Gating off (the default): no second network is ever allocated.
    std::mt19937 r(1);
    Network n(r);
    SearchConfig c;
    TrainingHarnessConfig off;
    TrainingHarness hOff(&n, c, off, 1);
    assert(hOff.bestNet == nullptr);
    std::cout << "[ok] arena gating: deep-copy snapshot, promotion on pass, no-op on fail, nothing allocated when off\n";
}

static void testFinalAuxTargets() {
    // P2.4: the final-board copy is only used when the trainer opts in, but
    // the backfill itself must label every recorded perspective exactly.
    std::mt19937 netRng(12);
    Network net(netRng);
    SearchConfig cfg;
    cfg.numThreads = 1;
    cfg.simsBase = 8;
    cfg.simsHardCap = 8;
    std::mt19937 driver(123);
    AIActor red(Faction::Red, &net, cfg, driver()), black(Faction::Black, &net, cfg, driver());
    std::vector<TrainingExample> ex;
    Board finalBoard;
    EndCondition end = playGame(red, black, driver, ex, 80, nullptr, nullptr, &finalBoard);
    assert(end != EndCondition::Ongoing && !ex.empty());
    backfillFinalAuxTargets(ex, finalBoard);
    for (const auto& e : ex) {
        float my = materialSum(finalBoard, e.perspective);
        float opp = materialSum(finalBoard, otherFaction(e.perspective));
        assert(std::abs(e.materialTarget - std::tanh((my - opp) / 40.f)) < 1e-6f);
        assert(std::abs(e.territoryTarget - territoryFraction(finalBoard, e.perspective)) < 1e-6f);
    }
    std::cout << "[ok] P2.4 final aux targets: material/territory backfilled from the terminal board per perspective\n";
}

int main() {
    // 1) Baseline-vs-baseline: no network involved, exercises the rules
    //    engine (setup, movement, spawning, combat, win detection) at full
    //    game scale as a pure sanity check.
    {
        std::mt19937 driverRng(1);
        auto p1 = defaultPersonalityRoster()[0];
        auto p2 = defaultPersonalityRoster()[1];
        BaselineActor red(Faction::Red, p1, 11);
        BaselineActor black(Faction::Black, p2, 22);
        std::vector<TrainingExample> examples;
        auto start = std::chrono::steady_clock::now();
        EndCondition end = playGame(red, black, driverRng, examples, 300);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        std::cout << "baseline-vs-baseline: end=" << static_cast<int>(end) << " in " << ms << "ms, "
                  << "examples=" << examples.size() << " (expect 0, baselines don't record)\n";
        assert(examples.empty());
        assert(end != EndCondition::Ongoing);
    }

    // 2) Full AI-vs-AI self-play game with a small search budget, through
    //    the TrainingHarness (exercises AIPlayer setup+search+observe, the
    //    replay buffer, and a real training step).
    {
        std::mt19937 seedRng(7);
        Network net(seedRng);

        SearchConfig cfg;
        cfg.numThreads = 2;
        cfg.baseTimeMs = 60;
        cfg.hardCapMs = 150;
        cfg.minIterationsBeforeTimeCheck = 8;

        TrainingHarnessConfig hcfg;
        hcfg.checkpointEveryGames = 2;
        hcfg.trainStepsPerCheckpoint = 5;
        hcfg.batchSize = 16;
        hcfg.checkpointPath = (std::filesystem::temp_directory_path() / "checards_test_model.bin").string();
        hcfg.baselineOpponentFraction = 0.5;

        TrainingHarness harness(&net, cfg, hcfg, 99);

        auto start = std::chrono::steady_clock::now();
        harness.runGames(4, [](int g, EndCondition end, size_t n) {
            std::cout << "  game " << g << ": end=" << static_cast<int>(end) << " examples=" << n << "\n";
        });
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        std::cout << "4 self-play/baseline games + training in " << ms << "ms. "
                  << "Replay buffer size=" << harness.buffer.buffer.size() << "\n";

        assert(harness.buffer.buffer.size() > 0);

        // Model file should have been checkpointed and be loadable.
        Network reloaded;
        std::mt19937 dummyRng(1);
        reloaded = Network(dummyRng);
        bool ok = reloaded.load(hcfg.checkpointPath);
        assert(ok && "checkpoint should load back successfully");
        std::cout << "checkpoint saved+reloaded OK\n";
    }

    testMirrorExampleRoundTrip();
    testArenaGatingMechanics();
    testFinalAuxTargets();

    // 3) P1.2 belief filter + P2.3 cheap playout-cap path. These are opt-in;
    //    the default paths above remain the bit-identical historical ones.
    {
        std::mt19937 seedRng(11);
        Network net(seedRng);
        SearchConfig cfg;
        cfg.numThreads = 1;
        cfg.simsBase = 8;
        cfg.simsHardCap = 8;
        cfg.beliefParticles = 4;
        cfg.recordViews = SearchConfig::kRecordFogView;
        cfg.playoutCapCheapSims = 2;
        cfg.playoutCapFullSims = 8;
        cfg.playoutCapFullFraction = 0.0; // every decision cheap, deterministically

        std::vector<TrainingExample> examples;
        std::mt19937 driver(123);
        AIActor red(Faction::Red, &net, cfg, 31), black(Faction::Black, &net, cfg, 32);
        playGame(red, black, driver, examples, 80);
        assert(red.player.beliefFilter.stats.updates > 0);
        assert(red.player.beliefFilter.stats.cardsScored > 0);
        assert(red.player.beliefFilter.stats.top3Rate() >= 0.0);

        bool sawValueOnly = false;
        for (const auto& ex : examples) {
            float pol = 0.f;
            for (float v : ex.strategicPolicy) pol += v;
            if (pol == 0.f) {
                sawValueOnly = true;
                assert(ex.gateTarget < 0.f);
            }
        }
        assert(sawValueOnly && "the cheap-search path must emit value-only examples");
        std::cout << "[ok] belief filter updated " << red.player.beliefFilter.stats.updates
                  << " times; cheap searches emitted value-only examples\n";
    }

    std::cout << "\nFull self-play pipeline integration test passed.\n";
    return 0;
}
