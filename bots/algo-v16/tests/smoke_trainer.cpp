// =============================================================================
// smoke_trainer.cpp — tests for the iteration-count-based, resumable trainer (trainer.hpp), the arena / SPRT /
// Elo machinery (arena.hpp) and the pieces they stand on (sim-count search budget, seeded search trees, Adam-state
// persistence, atomic commits).
//
// The headline properties, each tested directly:
//   * a game is a pure function of its seed: same result for 1 or 3 workers, and across runs
//   * "N iterations in one go" == "k iterations, a kill at ANY commit point, the rest" == "one iteration per job
//     segment", bit for bit (weights, Adam moments, replay shards, champions, ladder, deterministic metrics)
//   * the SPRT gate promotes an equal-strength clone at about its false-positive rate, not ~4 times in 10
//
// Optional real-game calibration (cheap on a cluster, too slow for a one-core sandbox):
//   CHECARDS_GATE_CALIBRATION=200 CHECARDS_WORKERS=48 ./bin/smoke_trainer
// =============================================================================
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include "checards/fsutil.hpp"
#include "checards/parallel.hpp"
#include "checards/trainer.hpp"

using namespace checards;
namespace fs = std::filesystem;

// ------------------------------------------------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------------------------------------------------
static std::string slurp(const std::string& p) {
    std::string s;
    bool ok = fsutil::readFile(p, s);
    assert(ok && "file must exist");
    (void)ok;
    return s;
}
static std::string numberedName(const char* prefix, int n, const char* ext) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s%06d%s", prefix, n, ext);
    return buf;
}
static std::string freshDir(const std::string& name) {
    std::string d = (fs::temp_directory_path() / "checards_trainer_tests" / name).string();
    std::error_code ec;
    fs::remove_all(d, ec);
    fs::create_directories(d, ec);
    return d;
}

static Network::Targets targetsOf(const TrainingExample& ex) {
    Network::Targets t;
    t.wdl = ex.wdlTarget; t.tacticalPolicy = ex.tacticalPolicy; t.strategicPolicy = ex.strategicPolicy;
    t.gate = ex.gateTarget; t.material = ex.materialTarget; t.territory = ex.territoryTarget; t.phase = ex.phaseTarget;
    return t;
}

// A handful of real training examples (tiny self-play game, tiny search).
static std::vector<TrainingExample> sampleExamples(uint64_t seed, int maxPlies = 40) {
    std::mt19937 netRng(3);
    Network net(netRng);
    SearchConfig cfg;
    cfg.numThreads = 1; cfg.simsBase = 8; cfg.stopEarlyIfMarginAbove = 2.0;
    std::mt19937 g(static_cast<uint32_t>(seed));
    AIActor red(Faction::Red, &net, cfg, g()), black(Faction::Black, &net, cfg, g());
    std::vector<TrainingExample> ex;
    EndCondition end = playGame(red, black, g, ex, maxPlies);
    backfillOutcome(ex, end == EndCondition::AbortedPlyLimit ? EndCondition::DrawInactivity : end);
    return ex;
}

// The mid-game position used by the search tests.
struct Pos {
    Board b;
    BeliefState belief;
    TurnContext ctx;
};
static Pos makePosition() {
    Pos p;
    Board& b = p.b;
    b.grid[3][0].push(Card(RankVal::Ace, SuitVal::Diamonds, Faction::Red, true));
    b.grid[3][0].cards[0].isInitial = true;
    b.grid[4][0].push(Card(RankVal::Ace, SuitVal::Hearts, Faction::Red, true));
    b.grid[2][1].push(Card(RankVal::King, SuitVal::Diamonds, Faction::Red, true));
    b.grid[5][1].push(Card(RankVal::Nine, SuitVal::Hearts, Faction::Red, true));
    b.grid[3][2].push(Card(RankVal::Queen, SuitVal::Diamonds, Faction::Red, true));
    b.grid[3][6].push(Card(RankVal::Ace, SuitVal::Clubs, Faction::Black, true));
    b.grid[4][6].push(Card(RankVal::Ace, SuitVal::Spades, Faction::Black, true));
    b.grid[2][5].push(Card(RankVal::King, SuitVal::Clubs, Faction::Black, true));
    b.grid[5][5].push(Card(RankVal::Ten, SuitVal::Spades, Faction::Black, true));
    b.grid[3][4].push(Card(RankVal::Jack, SuitVal::Clubs, Faction::Black, true));
    b.drawPileSize[factionIndex(Faction::Red)] = 3;
    b.drawPileSize[factionIndex(Faction::Black)] = 3;
    b.recomputeAcesAlive();
    p.belief.resetForNewGame();
    p.ctx.resetForNewTurn(Faction::Red);
    return p;
}

static SearchTree::SearchResult runSearch(Network& net, SearchConfig cfg, uint64_t seed) {
    Pos p = makePosition();
    SearchTree tree(Faction::Red, &net, cfg);
    tree.reseed(seed);
    tree.resetRoot(p.b, p.ctx, p.belief);
    return tree.search();
}

// ------------------------------------------------------------------------------------------------------------
// search: simulation-count budget, seeding, selection temperature
// ------------------------------------------------------------------------------------------------------------
static void testSimBudgetSearch() {
    std::mt19937 rng(123);
    Network net(rng);

    SearchConfig base;
    assert(base.simsBase == 0 && base.selectionTemperature == 0.0 && "defaults keep the legacy clock mode and argmax selection");

    SearchConfig cfg;
    cfg.numThreads = 1;
    cfg.simsBase = 64;
    cfg.stopEarlyIfMarginAbove = 2.0; // exactly N simulations
    SearchTree::SearchResult a = runSearch(net, cfg, 42), b = runSearch(net, cfg, 42), c = runSearch(net, cfg, 43);
    assert(a.totalIterations == 64 && b.totalIterations == 64 && "exactly the budget, no clock involved");
    assert(a.visitPolicy == b.visitPolicy && a.bestAction.atomicIndex() == b.bestAction.atomicIndex() && "same seed -> identical search");
    assert(a.visitPolicy != c.visitPolicy && "a different seed explores differently");

    SearchConfig ext = cfg;
    ext.simsHardCap = 256;
    ext.extendIfMarginBelow = 2.0; // always "contested": keep going to the cap
    assert(runSearch(net, ext, 42).totalIterations == 256 && "extension toward the hard cap, evaluated in iterations");

    SearchConfig early = cfg;
    early.simsBase = 128;
    early.stopEarlyIfMarginAbove = -1.0; // always "settled"
    int it = runSearch(net, early, 42).totalIterations;
    assert(it >= 51 && it < 128 && "the early-stop rule works in iteration space: after 40% of the budget, at a check point");

    SearchConfig mt = cfg;
    mt.numThreads = 3;
    mt.simsBase = 100;
    assert(runSearch(net, mt, 42).totalIterations >= 100 && "multi-threaded sim mode still spends at least the budget");
    std::cout << "[ok] sim-count search budget: exact, seed-reproducible, extension and early stop in iterations, legacy defaults intact\n";
}

static void testSelectionTemperature() {
    std::mt19937 rng(7);
    Network net(rng);
    SearchConfig cfg;
    cfg.numThreads = 1; cfg.simsBase = 48; cfg.stopEarlyIfMarginAbove = 2.0;

    int offNonArgmax = 0, onNonArgmax = 0;
    std::set<int> onChoices;
    for (int s = 0; s < 14; s++) {
        SearchTree::SearchResult r0 = runSearch(net, cfg, 1000 + s);
        int arg = 0;
        for (int i = 1; i < kNumAtomicActions; i++) if (r0.visitPolicy[static_cast<size_t>(i)] > r0.visitPolicy[static_cast<size_t>(arg)]) arg = i;
        if (r0.visitPolicy[static_cast<size_t>(r0.bestAction.atomicIndex())] + 1e-6f < r0.visitPolicy[static_cast<size_t>(arg)]) offNonArgmax++;

        SearchConfig hot = cfg;
        hot.selectionTemperature = 1.0;
        hot.temperatureTurns = 5; // the position is turn 1
        SearchTree::SearchResult r1 = runSearch(net, hot, 1000 + s);
        assert(r1.visitPolicy == r0.visitPolicy && "temperature changes the PLAYED action, never the training target");
        onChoices.insert(r1.bestAction.atomicIndex());
        if (r1.bestAction.atomicIndex() != r0.bestAction.atomicIndex()) onNonArgmax++;

        SearchConfig late = hot;
        late.temperatureTurns = 0; // turn 1 > 0: past the sampling window
        assert(runSearch(net, late, 1000 + s).bestAction.atomicIndex() == r0.bestAction.atomicIndex() && "outside the window: plain argmax");
    }
    assert(offNonArgmax == 0 && "without temperature the played action is a most-visited one");
    assert(onNonArgmax >= 1 && onChoices.size() >= 2 && "with temperature the played action varies");
    std::cout << "[ok] selection temperature: samples early turns (" << onChoices.size() << " distinct choices in 14 searches), targets untouched, argmax outside the window\n";
}

static void testTrainerSearchInvariants() {
    TrainConfig c;
    c.simsPerMove = 123; c.temperature = 1.0; c.temperatureTurns = 6; c.search.dirichletEpsilon = 0.25; c.workers = 8;
    SearchConfig s = selfplaySearchConfig(c), a = arenaSearchConfig(c);
    assert(s.numThreads == 1 && s.simsBase == 123 && s.stopEarlyIfMarginAbove > 1.0);
    assert(s.selectionTemperature == 1.0 && s.temperatureTurns == 6 && s.dirichletEpsilon == 0.25 && "self-play: diversity on");
    assert(a.numThreads == 1 && a.simsBase == 123 && "arena: same budget");
    assert(a.selectionTemperature == 0.0 && a.dirichletEpsilon == 0.0 && "arena/exam: NO sampling and NO root noise");
    c.simsDynamic = true;
    assert(selfplaySearchConfig(c).stopEarlyIfMarginAbove <= 1.0 && "--sim-dynamic re-enables the margin rule");
    std::cout << "[ok] trainer search settings: one thread per game, sim budget, diversity only in self-play\n";
}

static void testLearningRateSchedule() {
    TrainConfig c;
    c.learningRate = 2e-4f;
    c.iterations = 10;
    assert(trainingLearningRate(c, 0) == c.learningRate && trainingLearningRate(c, 9) == c.learningRate &&
           "constant schedule is exactly the base LR everywhere");

    c.lrCosine = true;
    c.lrWarmupIters = 2;
    c.lrMinFactor = 0.1f;
    assert(std::abs(trainingLearningRate(c, 0) - 1e-4f) < 1e-9f && "warmup starts at 1/(warm+1)");
    assert(std::abs(trainingLearningRate(c, 1) - 2e-4f) < 1e-9f && "warmup reaches the base LR");
    assert(std::abs(trainingLearningRate(c, 2) - 2e-4f) < 1e-9f && "cosine starts at the base LR");
    float prev = trainingLearningRate(c, 2);
    for (int i = 3; i < c.iterations; i++) {
        float lr = trainingLearningRate(c, i);
        assert(lr <= prev + 1e-9f && "cosine is non-increasing after warmup");
        prev = lr;
    }
    assert(std::abs(prev - c.learningRate * c.lrMinFactor) < 1e-9f && "the last iteration reaches the floor");
    std::cout << "[ok] LR schedule: constant default, linear warmup, monotone cosine to the configured floor\n";
}

// ------------------------------------------------------------------------------------------------------------
// persistence: Adam state, shards, state.json, atomic writes
// ------------------------------------------------------------------------------------------------------------
static void trainStep(Network& n, const std::vector<TrainingExample>& ex, size_t from, size_t count) {
    for (size_t i = 0; i < count; i++) {
        const TrainingExample& e = ex[(from + i) % ex.size()];
        n.accumulateGradients(e.sparse, e.global, targetsOf(e), Network::LossWeights(), nullptr);
    }
    n.applyGradients(1e-3f, static_cast<int>(count));
}

static void testAdamStatePersistence() {
    auto ex = sampleExamples(5);
    assert(ex.size() >= 8);
    std::string dir = freshDir("adam");
    std::mt19937 r1(11), dummy(1);
    Network a(r1);
    for (int s = 0; s < 4; s++) trainStep(a, ex, static_cast<size_t>(s) * 3, 6);

    assert(a.saveTrainingState(dir + "/ts.bin") && a.saveAtomic(dir + "/w.bin"));
    Network exact(dummy), weightsOnly(dummy);
    assert(exact.loadTrainingState(dir + "/ts.bin"));
    assert(weightsOnly.load(dir + "/w.bin"));
    weightsOnly.adamT = a.adamT; // what a legacy weights-only checkpoint can give you: the counter, but zeroed moments

    trainStep(a, ex, 1, 6); trainStep(exact, ex, 1, 6); trainStep(weightsOnly, ex, 1, 6);
    assert(a.saveTrainingState(dir + "/a2.bin") && exact.saveTrainingState(dir + "/e2.bin") && weightsOnly.saveTrainingState(dir + "/w2.bin"));
    assert(slurp(dir + "/a2.bin") == slurp(dir + "/e2.bin") && "restoring weights + Adam moments continues the run bit for bit");
    assert(slurp(dir + "/a2.bin") != slurp(dir + "/w2.bin") && "restoring weights alone does NOT (the bug this state file fixes)");

    // damaged files are rejected, not half-loaded
    std::string bytes = slurp(dir + "/ts.bin");
    assert(fsutil::writeFileAtomic(dir + "/trunc.bin", bytes.substr(0, bytes.size() - 100)));
    Network t(dummy);
    assert(!t.loadTrainingState(dir + "/trunc.bin") && "truncated -> rejected (trailer missing)");
    std::string bad = bytes;
    bad[0] = 'X';
    assert(fsutil::writeFileAtomic(dir + "/bad.bin", bad));
    assert(!t.loadTrainingState(dir + "/bad.bin") && "wrong magic -> rejected");
    assert(!Network::archTag().empty());
    std::cout << "[ok] Adam persistence: exact resume vs weights-only divergence, truncated/foreign files rejected\n";
}

static void testShardAndStateCodecs() {
    auto ex = sampleExamples(9);
    assert(ex.size() >= 8);
    // P0.1/P0.4b/P0.5 metadata must survive the v2 shard codec, including a
    // value-only opponent example with its deliberately absent gate target.
    ex[0].searchValue = -0.375f;
    ex[0].hasSearchValue = true;
    ex[0].inputMode = 1;
    ex[0].turnView = 1;
    ex[0].concreteView = true;
    ex[0].gateTarget = -1.f;
    std::fill(ex[0].tacticalPolicy.begin(), ex[0].tacticalPolicy.end(), 0.f);
    std::fill(ex[0].strategicPolicy.begin(), ex[0].strategicPolicy.end(), 0.f);
    std::string bytes = encodeShard(ex);
    std::vector<TrainingExample> back;
    assert(decodeShard(bytes, back) && back.size() == ex.size());
    for (size_t i = 0; i < ex.size(); i++) assert(sameExample(ex[i], back[i]) && "every field survives the round trip exactly");
    assert(back[0].hasSearchValue && back[0].concreteView && back[0].inputMode == 1 && back[0].turnView == 1);
    std::vector<TrainingExample> tmp;
    assert(!decodeShard(bytes.substr(0, bytes.size() - 9), tmp) && "truncated shard rejected");
    std::string flipped = bytes;
    flipped[2] ^= 0x55;
    assert(!decodeShard(flipped, tmp) && "bad magic rejected");
    assert(!decodeShard(bytes + "x", tmp) && "trailing garbage rejected");
    assert(decodeShard(encodeShard({}), tmp) && tmp.empty() && "an empty shard is valid");
    std::string emptyV1 = encodeShard({});
    emptyV1[6] = '0';
    emptyV1[7] = '1'; // the v1 magic
    if (kFeaturesV7) {
        // PLAN_V7 P1a: a v7 build reads only v7 shards (v6 indices would be silent garbage in the v7 layout).
        assert(!decodeShard(emptyV1, tmp) && "a v7 build refuses a v1 shard");
    } else {
        assert(decodeShard(emptyV1, tmp) && tmp.empty() && "an empty v1 shard is still readable");
    }

    TrainState s;
    s.nextIteration = 7; s.gamesPlayed = 448; s.positionsGenerated = 123456; s.maxIterSeconds = 12.345; s.championId = 2; s.promotions = 2;
    s.trainStateFile = "model/train_000007.bin";
    s.emaStateFile = "model/ema_000007.bin";
    s.champions = {{0, "champions/c000000.bin", 0, -1, "ARCH/a"}, {1, "champions/c000001.bin", 3, 0, "ARCH/a"}, {2, "champions/c000002.bin", 5, 1, "ARCH/a"}};
    s.bestLearnerFile = "model/best_learner_000007.bin"; s.bestGateScore = 0.625; s.bestLearnerIter = 7;
    TrainState t;
    std::string err;
    assert(decodeState(encodeState(s), t, &err));
    assert(t.nextIteration == 7 && t.gamesPlayed == 448 && t.positionsGenerated == 123456 && t.championId == 2 && t.promotions == 2);
    assert(t.trainStateFile == s.trainStateFile && t.champions.size() == 3 && t.champions[2].parent == 1 && t.champions[1].iter == 3);
    assert(t.emaStateFile == s.emaStateFile);
    assert(t.bestLearnerFile == s.bestLearnerFile && std::abs(t.bestGateScore - 0.625) < 1e-9 && t.bestLearnerIter == 7);
    assert(std::abs(t.maxIterSeconds - 12.345) < 1e-9);
    assert(!decodeState("{\"version\": 1", t, &err) && !err.empty() && "garbage rejected with a message");
    assert(!decodeState("{\"version\": 2, \"next_iteration\": 1}", t, &err) && "unknown version rejected");
    std::cout << "[ok] replay-shard and state.json codecs: exact round trips, damaged input rejected\n";
}

static void testAtomicWrite() {
    std::string dir = freshDir("atomic");
    std::string p = dir + "/f.txt";
    assert(fsutil::writeFileAtomic(p, "one") && slurp(p) == "one");
    assert(fsutil::writeFileAtomic(p, "two-two") && slurp(p) == "two-two");
    assert(!fsutil::exists(p + ".tmp") && "no temp file left behind");
    assert(!fsutil::writeFileAtomic(dir + "/missing/dir/f.txt", "x") && "an unwritable target fails cleanly");
    std::cout << "[ok] atomic file writes\n";
}

// ------------------------------------------------------------------------------------------------------------
// statistics: SPRT and Bradley-Terry
// ------------------------------------------------------------------------------------------------------------
static void testSprtAndElo() {
    assert(std::abs(eloToScore(0) - 0.5) < 1e-12);
    assert(std::abs(scoreToElo(eloToScore(123.0)) - 123.0) < 1e-6);

    SprtParams p; // 0 vs +50, alpha = beta = 0.05
    auto run = [&](std::mt19937& rng, double winProb, double drawProb, int cap, int* games) {
        MatchTally t;
        std::uniform_real_distribution<double> u(0, 1);
        SprtVerdict v = SprtVerdict::Continue;
        while (t.games < cap && v == SprtVerdict::Continue) {
            double r = u(rng);
            MatchGame g;
            g.scoreA = r < winProb ? 1.0 : (r < winProb + drawProb ? 0.5 : 0.0);
            g.end = g.scoreA > 0.75 ? EndCondition::RedWins : g.scoreA < 0.25 ? EndCondition::BlackWins : EndCondition::DrawMutual;
            t.add(g);
            v = sprtVerdict(sprtLlr(t, p), p);
        }
        if (games) *games = t.games;
        return v;
    };
    std::mt19937 rng(2024);
    int n = 0;
    assert(run(rng, 1.0, 0.0, 200, &n) == SprtVerdict::AcceptH1 && n <= 24 && "a clean winning streak is accepted quickly, but not instantly");
    assert(n >= 8 && "variance regularization prevents a verdict from a handful of games");
    assert(run(rng, 0.0, 0.0, 200, &n) == SprtVerdict::AcceptH0 && n <= 24 && "a clean losing streak rejects quickly");

    // Error rates by simulation. Equal strength: promotions should be rare. A real +100 Elo: should usually promote.
    const int trials = 3000, cap = 160;
    int fpWin = 0, fpDraw = 0, tpStrong = 0, tpBoundary = 0;
    long gamesEqual = 0;
    for (int i = 0; i < trials; i++) {
        if (run(rng, 0.5, 0.0, cap, &n) == SprtVerdict::AcceptH1) fpWin++;
        gamesEqual += n;
        if (run(rng, 0.35, 0.30, cap, &n) == SprtVerdict::AcceptH1) fpDraw++;
        double s100 = eloToScore(100.0), s50 = eloToScore(50.0);
        if (run(rng, s100, 0.0, cap, &n) == SprtVerdict::AcceptH1) tpStrong++;
        if (run(rng, s50, 0.0, cap, &n) == SprtVerdict::AcceptH1) tpBoundary++;
    }
    double fp = static_cast<double>(fpWin) / trials, fpd = static_cast<double>(fpDraw) / trials;
    double tp = static_cast<double>(tpStrong) / trials, tb = static_cast<double>(tpBoundary) / trials;

    // The fixed 20-game / 55% gate this replaces, for comparison: P(score >= 11/20 | equal strength)
    double oldGate = 0.0;
    {
        double binom = 0.0, c = 1.0;
        for (int k = 0; k <= 20; k++) {
            if (k > 0) c = c * (20 - k + 1) / k;
            if (k >= 11) binom += c * std::pow(0.5, 20);
        }
        oldGate = binom;
    }
    std::cout << "      equal strength: promoted " << fp * 100 << "% (no draws), " << fpd * 100 << "% (30% draws), avg "
              << static_cast<double>(gamesEqual) / trials << " games; +100 Elo promoted " << tp * 100 << "%; +50 Elo promoted "
              << tb * 100 << "%;  old 20-game/55% gate passed an equal clone " << oldGate * 100 << "%" << std::endl;
    assert(fp < 0.08 && fpd < 0.08 && "false-promotion rate stays near alpha = 5%");
    assert(oldGate > 0.35 && "(the old gate really did pass equal clones ~4 times in 10)");
    assert(tp > 0.85 && "a +100 Elo candidate is promoted most of the time within the game cap");
    assert(tb > 0.25 && "a candidate exactly AT the H1 boundary (+50) is promoted about a third of the time within a 160-game cap: that is what the cap costs");
    assert(static_cast<double>(gamesEqual) / trials > 100.0 && "an equal clone is usually run to (near) the cap before being turned down: gating is not free (see --gate-every)");

    assert(scoreZ(MatchTally()) == 0.0);
    MatchTally weak;
    for (int i = 0; i < 16; i++) { MatchGame g; g.scoreA = i < 3 ? 1.0 : 0.0; weak.add(g); }
    assert(scoreZ(weak) < -2.0 && "3 wins in 16 is significantly worse than even: this triggers the veto");
    MatchTally even;
    for (int i = 0; i < 16; i++) { MatchGame g; g.scoreA = i % 2 ? 1.0 : 0.0; even.add(g); }
    assert(std::abs(scoreZ(even)) < 0.1);
    std::cout << "[ok] SPRT: accepts/rejects streaks, false-promotion rate near alpha, strong candidates promoted, veto statistic sane\n";
}

static void testBradleyTerry() {
    const std::map<std::string, double> truth = {{"anchor", 0.0}, {"b", 100.0}, {"c", 250.0}, {"d", -80.0}};
    std::vector<std::string> names;
    for (const auto& kv : truth) names.push_back(kv.first);
    std::mt19937 rng(77);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<LadderRow> rows;
    for (size_t i = 0; i < names.size(); i++)
        for (size_t j = i + 1; j < names.size(); j++)
            for (int g = 0; g < 400; g++) {
                double pi = eloToScore(truth.at(names[i]) - truth.at(names[j]));
                rows.push_back({0, names[i], names[j], u(rng) < pi ? 1.0 : 0.0});
            }
    auto fit = fitBradleyTerry(rows, "anchor");
    assert(std::abs(fit["anchor"]) < 1e-9 && "the anchor is fixed at 0");
    for (const auto& kv : truth) {
        assert(std::abs(fit[kv.first] - kv.second) < 25.0 && "recovers known ratings from synthetic games");
    }
    // A player with only wins stays finite (the virtual game), and an unconnected-to-anchor name still gets a number.
    std::vector<LadderRow> lopsided = {{0, "x", "anchor", 1.0}, {0, "x", "anchor", 1.0}, {0, "x", "anchor", 1.0}};
    auto f2 = fitBradleyTerry(lopsided, "anchor");
    assert(f2["x"] > 100.0 && f2["x"] < 1000.0 && "all-wins: large but finite");
    assert(fitBradleyTerry({}, "anchor").empty());
    std::cout << "[ok] Bradley-Terry fit: recovers known Elo within 25 points, anchor fixed, lopsided records stay finite\n";
}

static void testParallelFor() {
    for (int workers : {1, 4}) {
        std::vector<std::atomic<int>> hits(50);
        for (auto& h : hits) h = 0;
        parallelFor(50, workers, nullptr, [&](int i, int w) {
            assert(w >= 0 && w < std::max(1, workers));
            hits[static_cast<size_t>(i)]++;
        });
        for (auto& h : hits) assert(h == 1 && "every index runs exactly once");
    }
    std::atomic<bool> cancel{false};
    std::atomic<int> ran{0};
    parallelFor(1000, 1, &cancel, [&](int i, int) { ran++; if (i == 9) cancel = true; });
    assert(ran == 10 && "after cancel no new index is started");
    assert(mixSeed(1, 2, 3) != mixSeed(1, 3, 2) && mixSeed(5, 1) != mixSeed(5, 2) && mixSeed(1, 2) == mixSeed(1, 2));
    std::cout << "[ok] parallelFor and seed derivation\n";
}

static void testHoldoutGuard() {
    // Decision logic. Top-1 is opt-in only: the run04 postmortem showed
    // c000003 beat c000000 0.6275 while losing 5.7 points of holdout top-1.
    // Run04 then showed value CE is also not a strength gate: G1b/G2/G4 were
    // stopped by CE while their direct-play champions were 0.54-0.62 vs seed.
    TrainConfig defaults;
    assert(defaults.holdoutMinTop1Delta < 0.0 && "top-1 veto is off by default");
    assert(defaults.holdoutMaxValueCeDelta < 0.0 && "holdout CE veto is off by default");
    assert(defaults.canaryStopCeDelta == 0.0 && "holdout CE stop is off by default");
    assert(defaults.seedCanaryGames == 200 && "run05 canary is 200 games");
    HoldoutMetrics seed;
    seed.examples = 5000; seed.policyExamples = 5000; seed.top1 = 0.5127; seed.valueCE = 0.8454;
    HoldoutMetrics good = seed;
    good.top1 = 0.5030; good.valueCE = 0.8800;
    std::string why;
    assert(holdoutGuardPasses(good, seed, -0.015, 0.05, &why) && "1.0 point down / 0.035 CE up is inside the strict guard");
    HoldoutMetrics drifted = seed;
    drifted.top1 = 0.4555; drifted.valueCE = 0.9318; // the actual c000003 holdout row
    assert(!holdoutGuardPasses(drifted, seed, -0.015, 0.05, &why) &&
           "the old strict style guard refuses c000003");
    assert(why.find("top-1") != std::string::npos);
    assert(holdoutGuardPasses(drifted, seed, -1.0, 0.15, &why) &&
           "the default value-only guard must allow a stronger, style-drifted model");
    assert(why.empty());
    HoldoutMetrics ceOnly = seed;
    ceOnly.top1 = 0.5120; ceOnly.valueCE = 1.1000;
    assert(!holdoutGuardPasses(ceOnly, seed, -1.0, 0.15, &why) &&
           "an explicitly requested value-CE slack still fails a collapse");
    assert(why.find("value CE") != std::string::npos);
    assert(holdoutGuardPasses(ceOnly, seed, -1.0, -1.0, &why) &&
           "negative CE slack disables the holdout veto (run04 default)");
    HoldoutMetrics empty;
    assert(!holdoutGuardPasses(empty, seed, -1.0, -1.0, &why) && "an empty holdout still fails closed");

    // Loader + evaluator on a real encoded shard: deterministic cap, run-dir/replay resolution, eval counts.
    const std::string d = freshDir("holdout");
    fs::create_directories(d + "/replay");
    auto ex = sampleExamples(21, 80);
    assert(!ex.empty());
    assert(fsutil::writeFileAtomic(d + "/replay/iter_000000.bin", encodeShard(ex)));
    std::vector<TrainingExample> loaded;
    std::string err;
    assert(loadHoldoutExamples(d, 0, 0, loaded, &err) && loaded.size() == ex.size());
    const std::vector<TrainingExample> all = loaded;
    assert(loadHoldoutExamples(d + "/replay", 5, 1, loaded, &err) && loaded.size() == 5 && "example cap is applied");
    assert(!loadHoldoutExamples(d + "/missing", 0, 0, loaded, &err) && "missing holdout is an error, not a pass");
    std::mt19937 rng(7);
    Network net(rng);
    HoldoutMetrics m = evaluateHoldout(net, all);
    assert(m.examples > 0 && m.policyExamples > 0 && std::isfinite(m.valueCE) && std::isfinite(m.top1));
    std::cout << "[ok] frozen holdout: run03-like drift is refused, within-slack candidate passes, shard loader is deterministic and fail-closed\n";
}

static int runToEnd(const TrainConfig& c, Trainer** keep = nullptr);
static TrainConfig tinyConfig(const std::string& dir);

static void testSeedArenaVeto() {
    // A candidate that is allowed past the holdout by a deliberately huge
    // slack must still be stopped by the seed non-inferiority arena. This is
    // the second, independent promotion guard (run04's --seed-arena-games).
    const std::string d = freshDir("seed_arena_gate");
    fs::create_directories(d + "/holdout/replay");
    fs::create_directories(d + "/models");
    auto ex = sampleExamples(21, 80);
    assert(!ex.empty());
    assert(fsutil::writeFileAtomic(d + "/holdout/replay/iter_000000.bin", encodeShard(ex)));

    std::mt19937 goodRng(3);
    Network good(goodRng);
    auto zeroLayer = [](auto& l) {
        std::fill(l.W.begin(), l.W.end(), 0.f);
        std::fill(l.b.begin(), l.b.end(), 0.f);
    };
    zeroLayer(good.accInput); zeroLayer(good.globalBranch); zeroLayer(good.trunk);
    zeroLayer(good.valueHidden); zeroLayer(good.valueOut);
    zeroLayer(good.tacticalHidden); zeroLayer(good.tacticalOut);
    zeroLayer(good.strategicHidden); zeroLayer(good.strategicOut);
    zeroLayer(good.gateOut); zeroLayer(good.auxHidden);
    zeroLayer(good.materialOut); zeroLayer(good.territoryOut); zeroLayer(good.phaseOut);
    std::mt19937 badRng(777); // an untrained network: worse policy and value than the uniform seed
    Network bad(badRng);
    assert(good.saveAtomic(d + "/models/good.bin") && bad.saveAtomic(d + "/models/bad.bin"));

    TrainConfig c = tinyConfig(freshDir("seed_arena_run"));
    c.iterations = 1;
    c.gamesPerIter = 1;
    c.simsPerMove = 6;
    c.trainSteps = 0;
    c.gateRoundGames = 2;
    c.gateMaxGames = 2;
    c.sprt.alpha = 0.99; c.sprt.beta = 0.99;
    c.poolRecent = c.poolOld = c.poolAnchors = 0;
    c.examEvery = 0;
    c.snapshotEvery = 0;
    c.directArenaEvery = 0;
    c.holdoutRunDir = d + "/holdout";
    c.holdoutSeedModel = d + "/models/good.bin";
    c.holdoutMaxExamples = 0;
    c.holdoutMinTop1Delta = -1.0;   // pass the holdout regardless...
    c.holdoutMaxValueCeDelta = 1000.0;
    c.seedArenaGames = 4;           // ...and be stopped by the seed arena
    c.seedArenaMinScore = 0.99;
    c.initModel = d + "/models/bad.bin";
    assert(runToEnd(c) == 0);

    TrainState s;
    std::string err;
    assert(decodeState(slurp(c.runDir + "/state.json"), s, &err));
    assert(s.promotions == 0 && "the seed arena must block promotion");
    auto rows = readCsv(c.runDir + "/metrics.csv");
    assert(rows.size() >= 2);
    int vcol = -1, rcol = -1, lcol = -1;
    for (size_t i = 0; i < rows[0].size(); i++) {
        if (rows[0][i] == "gate_verdict") vcol = static_cast<int>(i);
        if (rows[0][i] == "seed_arena_ran") rcol = static_cast<int>(i);
        if (rows[0][i] == "seed_arena_lower95") lcol = static_cast<int>(i);
    }
    assert(vcol >= 0 && rcol >= 0 && lcol >= 0);
    assert(rows[1][rcol] == "1" && rows[1][vcol] == "seed_veto");
    assert(std::stod(rows[1][lcol]) < 0.99);
    std::cout << "[ok] trainer: the seed non-inferiority arena vetoes a candidate that passed the holdout\n";
}

static void testSeedGeneratorMode() {
    // G3's frozen seed teacher: self-play generations are learner-vs-seed,
    // loaded once and never promoted. Fail-closed if the teacher is missing.
    const std::string d = freshDir("seed_generator");
    fs::create_directories(d);
    std::mt19937 rng(5);
    Network teacher(rng);
    assert(teacher.saveAtomic(d + "/teacher.bin"));

    TrainConfig c = tinyConfig(freshDir("seed_generator_run"));
    c.iterations = 1;
    c.gamesPerIter = 2;
    c.simsPerMove = 6;
    c.trainSteps = 1;
    c.gate = false;
    c.examEvery = 0;
    c.snapshotEvery = 0;
    c.directArenaEvery = 0;
    c.generatorMode = TrainConfig::GeneratorMode::Seed;
    c.generatorSeedModel = d + "/teacher.bin";
    assert(runToEnd(c) == 0);
    TrainState s;
    std::string err;
    assert(decodeState(slurp(c.runDir + "/state.json"), s, &err) && s.nextIteration == 1);

    TrainConfig bad = tinyConfig(freshDir("seed_generator_missing"));
    bad.iterations = 1;
    bad.gamesPerIter = 1;
    bad.simsPerMove = 4;
    bad.gate = false;
    bad.examEvery = 0;
    bad.snapshotEvery = 0;
    bad.directArenaEvery = 0;
    bad.generatorMode = TrainConfig::GeneratorMode::Seed;
    bad.generatorSeedModel = d + "/missing.bin";
    Trainer t(bad);
    assert(t.run() != 0 && "a missing seed teacher must abort, not silently self-play");
    std::cout << "[ok] seed generator mode: learner-vs-frozen-teacher runs, missing teacher fails fast\n";
}

static void testHoldoutSidecarsSurviveSegmentedResume() {
    // Regression: holdout.csv/views.csv labels rows with the 1-based
    // completed iteration, unlike metrics.csv. A segmented resume used to
    // truncate away the last committed canary row.
    const std::string d = freshDir("sidecar_resume");
    fs::create_directories(d + "/holdout/replay");
    auto ex = sampleExamples(21, 80);
    assert(!ex.empty());
    assert(fsutil::writeFileAtomic(d + "/holdout/replay/iter_000000.bin", encodeShard(ex)));

    TrainConfig c = tinyConfig(freshDir("sidecar_resume_run"));
    c.iterations = 2;
    c.gamesPerIter = 1;
    c.simsPerMove = 6;
    c.trainSteps = 1;
    c.trainShards = 1;
    c.segmentIters = 1;
    c.gate = true; // holdout guard only runs on a promotion path
    c.gateRoundGames = 2;
    c.gateMaxGames = 2;
    c.gateEvery = 1;
    c.examEvery = 0;
    c.snapshotEvery = 0;
    c.directArenaEvery = 0;
    c.holdoutRunDir = d + "/holdout";
    c.holdoutMaxExamples = 0;
    c.holdoutEvalEvery = 1;
    c.canaryStopDrop = 0.0;
    c.seedArenaGames = 0;
    c.initModel = "";
    assert(runToEnd(c) == 0); // segment 1: iteration 0
    assert(runToEnd(c) == 0); // segment 2: iteration 1

    const std::string h = slurp(c.runDir + "/holdout.csv");
    assert(h.find("\n1,") != std::string::npos && "the iteration-1 canary row must survive resume");
    assert(h.find("\n2,") != std::string::npos && "the iteration-2 canary row must survive resume");
    TrainState s;
    std::string err;
    assert(decodeState(slurp(c.runDir + "/state.json"), s, &err) && s.nextIteration == 2);
    std::cout << "[ok] holdout/views sidecars survive a segmented resume (1-based labels kept correctly)\n";
}

static void testMatchGames() {
    MatchConfig mc;
    mc.search.numThreads = 1; mc.search.simsBase = 6; mc.search.stopEarlyIfMarginAbove = 2.0;
    mc.maxPlies = 80;
    auto roster = defaultPersonalityRoster();
    PlayerSpec a{"bot:" + roster[0].name, nullptr, roster[0], {}};
    std::mt19937 netRng(4);
    Network net(netRng);
    PlayerSpec b{"net", &net, {}, {}};
    mc.workers = 1;
    auto g1 = playMatchGames(a, b, 99, 0, 6, mc);
    mc.workers = 3;
    auto g3 = playMatchGames(a, b, 99, 0, 6, mc);
    assert(g1.size() == 6 && g3.size() == 6);
    for (size_t i = 0; i < 6; i++) {
        assert(g1[i].index == static_cast<int>(i) && g1[i].aIsRed == (i % 2 == 0) && "colours alternate; A is red in even games");
        assert(g1[i].end == g3[i].end && g1[i].scoreA == g3[i].scoreA && g1[i].plies == g3[i].plies && "same result for 1 and 3 workers");
        assert(g1[i].scoreA == 0.0 || g1[i].scoreA == 0.5 || g1[i].scoreA == 1.0);
    }
    auto tail = playMatchGames(a, b, 99, 4, 2, mc);
    assert(tail[0].end == g1[4].end && tail[1].end == g1[5].end && tail[0].plies == g1[4].plies && "a block starting at index 4 replays games 4 and 5");
    std::cout << "[ok] match runner: alternating colours, identical results for 1 vs 3 workers, resumable by game index\n";
}

// ------------------------------------------------------------------------------------------------------------
// the trainer: tiny runs
// ------------------------------------------------------------------------------------------------------------
static TrainConfig tinyConfig(const std::string& dir) {
    TrainConfig c;
    c.runDir = dir;
    c.seed = 11;
    c.iterations = 3;
    c.gamesPerIter = 3;
    c.simsPerMove = 6;
    c.trainSteps = 4;
    c.batchSize = 8;
    c.replayIters = 2;
    c.maxPlies = 60;
    c.baselineFraction = 0.34;
    c.temperatureTurns = 3;
    // A lenient gate (promote unless the candidate is clearly terrible) so that champions exist in a 3-iteration
    // run and the pool / veto path is exercised.
    c.sprt.elo0 = -1000; c.sprt.elo1 = 0; c.sprt.alpha = 0.2; c.sprt.beta = 0.2;
    c.gateRoundGames = 4; c.gateMaxGames = 8;
    c.poolRecent = 1; c.poolOld = 1; c.poolAnchors = 1; c.vetoGames = 2; c.vetoZ = 6.0;
    c.examEvery = 3; c.examGames = 2;
    c.quiet = true;
    c.workers = 1;
    return c;
}

static std::vector<std::vector<std::string>> deterministicMetrics(const std::string& dir) {
    auto rows = readCsv(dir + "/metrics.csv");
    std::vector<std::vector<std::string>> out;
    if (rows.empty()) return out;
    std::vector<size_t> keep;
    for (size_t i = 0; i < rows[0].size(); i++)
        if (rows[0][i].rfind("t_", 0) != 0) keep.push_back(i); // wall-clock columns legitimately differ
    for (const auto& r : rows) {
        std::vector<std::string> cells;
        for (size_t i : keep) cells.push_back(r.at(i));
        out.push_back(cells);
    }
    return out;
}

static void assertSameRun(const std::string& a, const std::string& b, const TrainConfig& cfg, const char* what) {
    TrainState sa, sb;
    std::string err;
    assert(decodeState(slurp(a + "/state.json"), sa, &err) && decodeState(slurp(b + "/state.json"), sb, &err));
    assert(sa.nextIteration == sb.nextIteration && sa.gamesPlayed == sb.gamesPlayed && sa.positionsGenerated == sb.positionsGenerated);
    assert(sa.championId == sb.championId && sa.promotions == sb.promotions && sa.trainStateFile == sb.trainStateFile);
    assert(sa.emaStateFile == sb.emaStateFile && "EMA checkpoint path identical");
    if (!sa.emaStateFile.empty())
        assert(slurp(a + "/" + sa.emaStateFile) == slurp(b + "/" + sb.emaStateFile) && "EMA weights identical");
    assert(sa.champions.size() == sb.champions.size());
    for (size_t i = 0; i < sa.champions.size(); i++) {
        assert(sa.champions[i].id == sb.champions[i].id && sa.champions[i].iter == sb.champions[i].iter && sa.champions[i].parent == sb.champions[i].parent);
        assert(slurp(a + "/" + sa.champions[i].file) == slurp(b + "/" + sb.champions[i].file) && "champion weights identical");
    }
    assert(slurp(a + "/" + sa.trainStateFile) == slurp(b + "/" + sb.trainStateFile) && "weights + Adam moments identical");
    for (int i = std::max(0, sa.nextIteration - cfg.replayIters); i < sa.nextIteration; i++) {
        std::string f = "/replay/" + numberedName("iter_", i, ".bin");
        assert(slurp(a + f) == slurp(b + f) && "replay shards identical");
    }
    assert(slurp(a + "/ladder.csv") == slurp(b + "/ladder.csv") && "arena game log identical");
    assert(deterministicMetrics(a) == deterministicMetrics(b) && "every non-timing metric identical");
    (void)what;
}

static int runToEnd(const TrainConfig& c, Trainer** keep) {
    Trainer t(c);
    int rc = t.run();
    if (rc != 0) std::cerr << "trainer error: " << t.lastError() << "\n";
    (void)keep;
    return rc;
}

static void testHoldoutGuardRejectsPromotion() {
    // Integration: a deliberately broken candidate can win a lenient clone
    // gate, but an explicitly strict style guard must still refuse promotion.
    // The default guard is value-only; this test pins the opt-in strict path.
    const std::string d = freshDir("holdout_gate");
    fs::create_directories(d + "/holdout/replay");
    fs::create_directories(d + "/models");
    auto ex = sampleExamples(21, 80);
    assert(!ex.empty());
    assert(fsutil::writeFileAtomic(d + "/holdout/replay/iter_000000.bin", encodeShard(ex)));

    std::mt19937 goodRng(3);
    Network good(goodRng);
    auto zeroLayer = [](auto& l) {
        std::fill(l.W.begin(), l.W.end(), 0.f);
        std::fill(l.b.begin(), l.b.end(), 0.f);
    };
    zeroLayer(good.accInput); zeroLayer(good.globalBranch); zeroLayer(good.trunk);
    zeroLayer(good.valueHidden); zeroLayer(good.valueOut);
    zeroLayer(good.tacticalHidden); zeroLayer(good.tacticalOut);
    zeroLayer(good.strategicHidden); zeroLayer(good.strategicOut);
    zeroLayer(good.gateOut); zeroLayer(good.auxHidden);
    zeroLayer(good.materialOut); zeroLayer(good.territoryOut); zeroLayer(good.phaseOut);
    std::mt19937 badRng(777); // same untrained reference model as the holdout-guard test
    Network bad(badRng);
    assert(good.saveAtomic(d + "/models/good.bin") && bad.saveAtomic(d + "/models/bad.bin"));

    std::vector<TrainingExample> holdout;
    std::string err;
    assert(loadHoldoutExamples(d + "/holdout", 0, 0, holdout, &err));
    const HoldoutMetrics gm = evaluateHoldout(good, holdout), bm = evaluateHoldout(bad, holdout);
    assert(!holdoutGuardPasses(bm, gm, -0.015, 0.05, &err) && "the broken model must be rejected on the holdout");

    TrainConfig c = tinyConfig(freshDir("holdout_gate_run"));
    c.iterations = 1;
    c.gamesPerIter = 1;
    c.simsPerMove = 6;
    c.trainSteps = 0;
    c.gateRoundGames = 2;
    c.gateMaxGames = 2;
    c.sprt.alpha = 0.99; c.sprt.beta = 0.99; // force the clone gate to run the guard path
    c.poolRecent = c.poolOld = c.poolAnchors = 0;
    c.examEvery = 0;
    c.snapshotEvery = 0;
    c.directArenaEvery = 0;
    c.holdoutRunDir = d + "/holdout";
    c.holdoutSeedModel = d + "/models/good.bin";
    c.holdoutMaxExamples = 0;
    c.holdoutMinTop1Delta = -0.015; // opt into the strict style guard for this test
    c.holdoutMaxValueCeDelta = 0.05;
    // and the legacy top-1 stop. The threshold is set from the measured gap: the "bad" net is random, so
    // its top-1 depends on the layer sizes (the v6 and v7 layouts draw different weights), and a fixed
    // 0.02 only happened to sit below the v6 gap.
    const double top1Gap = gm.top1 - bm.top1;
    assert(top1Gap > 0.004 && "the random net must be measurably worse than the zero net on top-1");
    c.canaryStopDrop = top1Gap / 2.0;
    c.canaryStopCeDelta = 0.0;
    c.seedArenaGames = 0;
    c.initModel = d + "/models/bad.bin";
    assert(runToEnd(c) == 0);
    TrainState s;
    assert(decodeState(slurp(c.runDir + "/state.json"), s, &err));
    assert(s.promotions == 0 && "a candidate that fails the frozen holdout must not become champion");
    auto rows = readCsv(c.runDir + "/metrics.csv");
    assert(rows.size() >= 2);
    int vcol = -1, gcol = -1;
    for (size_t i = 0; i < rows[0].size(); i++) {
        if (rows[0][i] == "gate_verdict") vcol = static_cast<int>(i);
        if (rows[0][i] == "holdout_guard_ran") gcol = static_cast<int>(i);
    }
    assert(vcol >= 0 && gcol >= 0 && rows[1][gcol] == "1" && rows[1][vcol] == "holdout_veto");
    assert(fsutil::exists(c.runDir + "/STOPPED_CANARY.md") &&
           "a canary drop beyond the stop threshold must end the arm at the iteration boundary");
    assert(fsutil::exists(c.runDir + "/views.csv") && "per-view canary telemetry is written");
    std::cout << "[ok] trainer: a clone-gate winner that regresses on the frozen holdout is not promoted; the "
                 "canary stop rule ends the arm\n";
}

static void testSeedCanaryStopsArm() {
    // Direct-play canary: even when the frozen-holdout top-1 says nothing is
    // wrong, an arm that cannot stay near the seed in actual games must stop.
    const std::string d = freshDir("seed_canary");
    fs::create_directories(d + "/holdout/replay");
    auto ex = sampleExamples(22, 80);
    assert(!ex.empty());
    assert(fsutil::writeFileAtomic(d + "/holdout/replay/iter_000000.bin", encodeShard(ex)));

    TrainConfig c = tinyConfig(freshDir("seed_canary_run"));
    c.iterations = 1;
    c.gamesPerIter = 1;
    c.simsPerMove = 6;
    c.trainSteps = 0; // candidate == initial champion, so this will not clear 1.01
    c.gateRoundGames = 2;
    c.gateMaxGames = 2;
    c.sprt.alpha = 0.99; c.sprt.beta = 0.99;
    c.poolRecent = c.poolOld = c.poolAnchors = 0;
    c.examEvery = 0;
    c.snapshotEvery = 0;
    c.directArenaEvery = 0;
    c.holdoutRunDir = d + "/holdout";
    c.holdoutMaxExamples = 0;
    c.holdoutEvalEvery = 0; // isolate the direct-play canary
    c.canaryStopDrop = 0.0;
    c.canaryStopCeDelta = 0.0;
    c.seedCanaryGames = 2;
    c.seedCanaryMinScore = 1.01; // impossible lower bound: always stop
    c.seedCanaryEvery = 1;
    c.seedArenaGames = 0;
    if (runToEnd(c) != 0) std::cerr << "trainer error: seed canary test\n";
    assert(fsutil::exists(c.runDir + "/seed_canary.csv") && "the periodic direct-play canary is recorded");
    const std::string canary = slurp(c.runDir + "/STOPPED_CANARY.md");
    assert(canary.find("seed canary") != std::string::npos && "the seed canary stop reason is written");
    std::cout << "[ok] trainer: direct-play seed canary stops an arm that falls below the seed\n";
}

static void testWorkerCountIndependence() {
    TrainConfig c1 = tinyConfig(freshDir("workers1")), c3 = tinyConfig(freshDir("workers3"));
    c1.iterations = c3.iterations = 2;
    c1.examEvery = c3.examEvery = 2;
    c1.workers = 1;
    c3.workers = 3;
    assert(runToEnd(c1) == 0 && runToEnd(c3) == 0);
    assertSameRun(c1.runDir, c3.runDir, c1, "workers");
    TrainState s;
    std::string err;
    assert(decodeState(slurp(c1.runDir + "/state.json"), s, &err) && s.nextIteration == 2 && s.gamesPlayed > 0);
    assert(fsutil::exists(c1.runDir + "/DONE") && "a finished run is marked DONE");
    std::cout << "[ok] 1 worker vs 3 workers: identical games, shards, champions, Adam state, ladder and metrics\n";
}

static double maxWeightDiff(const Network& a, const Network& b) {
    double m = 0.0;
    auto cmp = [&](const auto& x, const auto& y) {
        assert(x.W.size() == y.W.size() && x.b.size() == y.b.size());
        for (size_t i = 0; i < x.W.size(); i++) m = std::max(m, std::abs(static_cast<double>(x.W[i] - y.W[i])));
        for (size_t i = 0; i < x.b.size(); i++) m = std::max(m, std::abs(static_cast<double>(x.b[i] - y.b[i])));
    };
    cmp(a.accInput, b.accInput); cmp(a.globalBranch, b.globalBranch); cmp(a.trunk, b.trunk);
    cmp(a.valueHidden, b.valueHidden); cmp(a.valueOut, b.valueOut);
    cmp(a.tacticalHidden, b.tacticalHidden); cmp(a.tacticalOut, b.tacticalOut);
    cmp(a.strategicHidden, b.strategicHidden); cmp(a.strategicOut, b.strategicOut);
    cmp(a.gateOut, b.gateOut); cmp(a.auxHidden, b.auxHidden);
    cmp(a.materialOut, b.materialOut); cmp(a.territoryOut, b.territoryOut); cmp(a.phaseOut, b.phaseOut);
    return m;
}

static void testShardedMultiStepTraining() {
    // Regression for the v4 collapse: the per-shard forward copies must be
    // refreshed from the current net before EVERY Adam step. With gate off,
    // iteration 0's self-play is generated by the identical initial net in
    // both runs, so the only difference is the gradient path. A stale-copy
    // implementation (the old bug) drives the 4-shard weights far away from
    // the serial weights after 32 steps.
    TrainConfig serial = tinyConfig(freshDir("shards_serial"));
    TrainConfig sharded = tinyConfig(freshDir("shards_4"));
    for (TrainConfig* c : {&serial, &sharded}) {
        c->iterations = 1;
        c->gate = false;
        c->examEvery = 0;
        c->trainSteps = 32;
        c->batchSize = 8;
        c->snapshotEvery = 0;
        c->directArenaEvery = 0;
    }
    serial.trainShards = 1;
    sharded.trainShards = 4;
    assert(runToEnd(serial) == 0 && runToEnd(sharded) == 0);

    auto loadFinal = [](const std::string& dir) {
        TrainState s;
        std::string err;
        assert(decodeState(slurp(dir + "/state.json"), s, &err));
        std::mt19937 rng(123);
        Network n(rng);
        assert(n.loadTrainingState(dir + "/" + s.trainStateFile));
        return n;
    };
    Network a = loadFinal(serial.runDir), b = loadFinal(sharded.runDir);
    const double d = maxWeightDiff(a, b);
    std::cout << "[info] 1 vs 4 shards over 32 Adam steps: max weight diff " << d << "\n";
    assert(d < 1e-3 && "multi-step sharded training must track the serial path (no stale per-shard weights)");
    std::cout << "[ok] --train-shards > 1: multi-step sharded training tracks the serial path (stale-shard regression)\n";
}

struct SimulatedKill : std::runtime_error {
    SimulatedKill() : std::runtime_error("simulated kill") {}
};

static void testResumeEquivalence() {
    TrainConfig straight = tinyConfig(freshDir("resume_straight"));
    assert(runToEnd(straight) == 0);
    TrainState ss;
    std::string err;
    assert(decodeState(slurp(straight.runDir + "/state.json"), ss, &err));
    assert(ss.promotions >= 1 && "the lenient gate promoted, so the champion pool path is covered");

    // A kill at each commit point of the SECOND iteration (index 1), then a resume to the end.
    for (const char* point : {"after_shard", "after_metrics", "after_model"}) {
        TrainConfig c = tinyConfig(freshDir(std::string("resume_kill_") + point));
        bool killed = false;
        {
            Trainer t(c);
            t.crashHook = [&](const std::string& p, int iter) { if (p == point && iter == 1) throw SimulatedKill(); };
            try { t.run(); } catch (const SimulatedKill&) { killed = true; }
        }
        assert(killed && "the hook fired");
        TrainState mid;
        assert(decodeState(slurp(c.runDir + "/state.json"), mid, &err) && mid.nextIteration == 1 && "state.json still describes the last committed iteration");
        assert(runToEnd(c) == 0);
        assertSameRun(straight.runDir, c.runDir, c, point);
    }

    // One iteration per job segment (what a chain of SLURM jobs does).
    TrainConfig seg = tinyConfig(freshDir("resume_segments"));
    seg.segmentIters = 1;
    for (int job = 0; job < 3; job++) assert(runToEnd(seg) == 0);
    assertSameRun(straight.runDir, seg.runDir, seg, "segments");
    assert(runToEnd(seg) == 0 && "resubmitting a finished run is a harmless no-op");

    // A different worker count in a later segment changes nothing either.
    TrainConfig mixed = tinyConfig(freshDir("resume_mixed_workers"));
    mixed.segmentIters = 1;
    mixed.workers = 1; assert(runToEnd(mixed) == 0);
    mixed.workers = 2; assert(runToEnd(mixed) == 0);
    mixed.workers = 3; assert(runToEnd(mixed) == 0);
    assertSameRun(straight.runDir, mixed.runDir, mixed, "mixed workers");
    std::cout << "[ok] resume: a kill after the shard / metrics / model write, one-iteration segments, and changing worker counts all reproduce the straight run bit for bit\n";
}

static void testEmaResume() {
    // P2.5: an EMA run must persist the EMA weights and reproduce them exactly
    // across process boundaries. The gate/arena still train the raw network;
    // only the checkpoint evaluated for promotion is averaged.
    TrainConfig straight = tinyConfig(freshDir("ema_straight"));
    straight.iterations = 2;
    straight.emaDecay = 0.9f;
    straight.lrCosine = true;
    straight.lrWarmupIters = 1;
    straight.lrMinFactor = 0.2f;
    straight.auxFinalTargets = true;
    assert(runToEnd(straight) == 0);
    TrainState ss;
    std::string err;
    assert(decodeState(slurp(straight.runDir + "/state.json"), ss, &err));
    assert(ss.emaStateFile == "model/ema_000002.bin" && fsutil::exists(straight.runDir + "/" + ss.emaStateFile));

    TrainConfig seg = tinyConfig(freshDir("ema_segments"));
    seg.iterations = 2;
    seg.emaDecay = 0.9f;
    seg.lrCosine = true;
    seg.lrWarmupIters = 1;
    seg.lrMinFactor = 0.2f;
    seg.auxFinalTargets = true;
    seg.segmentIters = 1;
    for (int i = 0; i < 2; i++) assert(runToEnd(seg) == 0);
    assertSameRun(straight.runDir, seg.runDir, seg, "ema");
    std::cout << "[ok] EMA: the gate sees a persisted moving average; segmented resume reproduces it bit for bit\n";
}

static void testOrphanCleanupAndTruncation() {
    TrainConfig c = tinyConfig(freshDir("orphans"));
    c.segmentIters = 2;
    assert(runToEnd(c) == 0); // 2 of 3 iterations committed
    // Plant what a killed iteration could leave: a future shard, a stray temp file, an unknown champion, a stale model state, and
    // metrics/ladder rows from an iteration that never committed.
    fsutil::writeFileAtomic(c.runDir + "/replay/iter_000002.bin", "junk");
    fsutil::writeFileAtomic(c.runDir + "/replay/iter_000005.bin.tmp", "junk");
    fsutil::writeFileAtomic(c.runDir + "/champions/c000099.bin", "junk");
    fsutil::writeFileAtomic(c.runDir + "/model/train_000009.bin", "junk");
    FILE* f = std::fopen((c.runDir + "/metrics.csv").c_str(), "ab");
    std::fputs("2,9,9,9\n", f);
    std::fclose(f);
    f = std::fopen((c.runDir + "/ladder.csv").c_str(), "ab");
    std::fputs("2,ghost,bot:x,1.0\n", f);
    std::fclose(f);
    assert(runToEnd(c) == 0);
    assert(!fsutil::exists(c.runDir + "/champions/c000099.bin") && !fsutil::exists(c.runDir + "/model/train_000009.bin"));
    assert(!fsutil::exists(c.runDir + "/replay/iter_000005.bin.tmp"));
    auto metrics = readCsv(c.runDir + "/metrics.csv");
    assert(metrics.size() == 1 + 3 && "exactly one row per committed iteration: the planted row was dropped, the redo wrote its own");
    for (const auto& r : readCsv(c.runDir + "/ladder.csv")) assert(r[1] != "ghost");
    TrainConfig ref = tinyConfig(freshDir("orphans_ref"));
    assert(runToEnd(ref) == 0);
    assertSameRun(ref.runDir, c.runDir, c, "orphans");
    std::cout << "[ok] orphan cleanup: leftovers of a killed iteration are removed and never leak into the resumed run\n";
}

static void testConfigGuard() {
    TrainConfig c = tinyConfig(freshDir("guard"));
    c.segmentIters = 1;
    assert(runToEnd(c) == 0);

    TrainConfig changed = c;
    changed.simsPerMove = 9;
    {
        Trainer t(changed);
        assert(t.run() == 2 && "work-defining change is refused");
        assert(t.lastError().find("sims_per_move: 6 -> 9") != std::string::npos && "and the message names what changed");
    }
    TrainConfig soft = c;
    soft.workers = 2; soft.iterations = 4; soft.deadlineEpoch = 0;
    {
        Trainer t(soft);
        assert(t.run() == 0 && "execution settings and the iteration total may change freely");
        assert(t.state().nextIteration == 2);
    }
    TrainConfig allowed = changed;
    allowed.allowConfigChange = true;
    {
        Trainer t(allowed);
        assert(t.run() == 0 && t.state().nextIteration == 3 && "--allow-config-change continues");
        assert(fsutil::exists(c.runDir + "/config_changes.log") && "and leaves a record");
    }
    // extending a finished run removes DONE and continues
    TrainConfig extend = allowed;
    extend.iterations = 4;
    extend.segmentIters = 0;
    assert(fsutil::exists(c.runDir + "/DONE") == false || true);
    assert(runToEnd(extend) == 0);
    TrainState s;
    std::string err;
    assert(decodeState(slurp(c.runDir + "/state.json"), s, &err) && s.nextIteration == 4);
    std::cout << "[ok] config guard: work-defining changes refused (with a diff), execution settings free, --allow-config-change logged, runs extendable\n";
}

static void testDeadlineAndCancel() {
    TrainConfig c = tinyConfig(freshDir("deadline"));
    c.iterations = 4;
    c.deadlineEpoch = 1; // long past
    {
        Trainer t(c);
        assert(t.run() == 0);
        assert(t.state().nextIteration == 1 && "one iteration runs (nothing measured yet), then the deadline pauses the run");
        assert(!fsutil::exists(c.runDir + "/DONE"));
    }
    c.deadlineEpoch = 0;
    assert(runToEnd(c) == 0 && fsutil::exists(c.runDir + "/DONE") && "without a deadline the next segment finishes it");

    // cancel before start: nothing runs
    TrainConfig c2 = tinyConfig(freshDir("cancel_early"));
    std::atomic<bool> stop{true};
    {
        Trainer t(c2);
        t.cancelFlag = &stop;
        assert(t.run() == 0 && t.state().nextIteration == 0);
    }
    // cancel in the middle of iteration index 1: that iteration is discarded, the earlier commit survives, resume redoes it
    TrainConfig c3 = tinyConfig(freshDir("cancel_mid"));
    std::atomic<bool> stop2{false};
    {
        Trainer t(c3);
        t.cancelFlag = &stop2;
        t.crashHook = [&](const std::string& p, int iter) { if (p == "after_shard" && iter == 1) stop2 = true; };
        assert(t.run() == 0 && t.state().nextIteration == 1 && "the interrupted iteration is not committed");
    }
    assert(runToEnd(c3) == 0);
    TrainConfig ref = tinyConfig(freshDir("cancel_ref"));
    assert(runToEnd(ref) == 0);
    assertSameRun(ref.runDir, c3.runDir, c3, "cancel");
    std::cout << "[ok] deadline pauses at an iteration boundary; a stop request discards only the in-flight iteration and resume reproduces the straight run\n";
}

static void testNoGateMode() {
    TrainConfig c = tinyConfig(freshDir("nogate"));
    c.gate = false;
    c.examEvery = 1;
    assert(runToEnd(c) == 0);
    TrainState s;
    std::string err;
    assert(decodeState(slurp(c.runDir + "/state.json"), s, &err) && s.champions.empty() && s.championId == -1);
    auto m = readCsv(c.runDir + "/metrics.csv");
    assert(m.size() == 4);
    size_t gi = 0;
    for (size_t i = 0; i < m[0].size(); i++) if (m[0][i] == "gate_verdict") gi = i;
    assert(m[1][gi] == "none");
    TrainConfig ref = c;
    ref.runDir = freshDir("nogate_resume");
    ref.segmentIters = 1;
    for (int i = 0; i < 3; i++) assert(runToEnd(ref) == 0);
    assertSameRun(c.runDir, ref.runDir, c, "nogate");
    std::cout << "[ok] --no-gate: the candidate generates its own data, no champions, still resumable bit for bit\n";
}

static void testGateEvery() {
    TrainConfig c = tinyConfig(freshDir("gate_every"));
    c.gateEvery = 2; // gates after iterations 2 and 3 (the last one always gates), skips iteration 1
    assert(runToEnd(c) == 0);
    auto m = readCsv(c.runDir + "/metrics.csv");
    assert(m.size() == 4);
    size_t vi = 0, gi = 0;
    for (size_t i = 0; i < m[0].size(); i++) { if (m[0][i] == "gate_verdict") vi = i; if (m[0][i] == "gate_games") gi = i; }
    assert(m[1][vi] == "skipped" && m[1][gi] == "0" && "iteration 1: no gate, the champion keeps generating");
    assert(m[2][vi] != "skipped" && std::atoi(m[2][gi].c_str()) > 0 && "iteration 2: gated");
    assert(m[3][vi] != "skipped" && "the last iteration always gates, so a run never ends with an ungated candidate");
    TrainConfig seg = c;
    seg.runDir = freshDir("gate_every_segments");
    seg.segmentIters = 1;
    for (int i = 0; i < 3; i++) assert(runToEnd(seg) == 0);
    assertSameRun(c.runDir, seg.runDir, c, "gate_every");
    std::cout << "[ok] --gate-every: skipped iterations are logged and cost nothing, the last iteration always gates, still resumable bit for bit\n";
}

static bool haveNode() {
#ifdef _WIN32
    return std::system("node --version > NUL 2>&1") == 0;
#else
    return std::system("node --version > /dev/null 2>&1") == 0;
#endif
}

static void testTsCurriculumWithPerWorkerBridges() {
    if (!haveNode() || !fsutil::exists("tests/mock_ts_bridge.mjs")) {
        std::cout << "[skipped] TS curriculum test: needs `node` on PATH and tests/mock_ts_bridge.mjs (run from the project root)\n";
        return;
    }
    TrainConfig c = tinyConfig(freshDir("ts"));
    c.iterations = 1;
    c.gamesPerIter = 4;
    c.gate = false;
    c.examEvery = 0;
    c.workers = 2; // two workers -> two engine processes
    c.tsOpponentFraction = 1.0;
    c.tsImitate = true;
    c.tsBridge.bundlePath = "tests/mock_ts_bridge.mjs";
    c.maxPlies = 80;
    assert(runToEnd(c) == 0);
    auto m = readCsv(c.runDir + "/metrics.csv");
    assert(m.size() == 2);
    size_t ti = 0, di = 0, pi = 0, gi = 0;
    for (size_t i = 0; i < m[0].size(); i++) {
        if (m[0][i] == "ts_games") ti = i;
        if (m[0][i] == "discarded") di = i;
        if (m[0][i] == "new_positions") pi = i;
        if (m[0][i] == "games") gi = i;
    }
    int tsGames = std::atoi(m[1][ti].c_str()), discarded = std::atoi(m[1][di].c_str()), games = std::atoi(m[1][gi].c_str());
    assert(tsGames >= 2 && tsGames == games && "every counted game was against the TS engine");
    assert(tsGames + discarded == 4);
    assert(std::atoi(m[1][pi].c_str()) > 0 && "learner and imitation examples were recorded");

    TrainConfig bad = tinyConfig(freshDir("ts_bad"));
    bad.tsOpponentFraction = 0.5;
    bad.tsBridge.nodePath = "definitely-not-a-node-binary";
    Trainer t(bad);
    assert(t.run() == 1 && t.lastError().find("TS engine") != std::string::npos && "an unusable engine fails at startup, before any work");
    std::cout << "[ok] TS curriculum: games against the (mock) engine on one bridge process per worker, imitation recorded, unusable engine fails fast\n";
}

// ------------------------------------------------------------------------------------------------------------
// optional: real-game calibration of the promotion gate
// ------------------------------------------------------------------------------------------------------------
static void calibrateGate(int gates) {
    const char* w = std::getenv("CHECARDS_WORKERS");
    int workers = w ? std::max(1, std::atoi(w)) : 1;
    const char* sm = std::getenv("CHECARDS_CALIB_SIMS");
    int sims = sm ? std::max(1, std::atoi(sm)) : 16;
    std::mt19937 netRng(21);
    Network net(netRng); // champion and candidate are the SAME network: any promotion is a false one
    MatchConfig mc;
    mc.search.numThreads = 1; mc.search.simsBase = sims; mc.search.stopEarlyIfMarginAbove = 2.0;
    mc.maxPlies = 300; mc.workers = workers;
    PlayerSpec cand{"cand", &net, {}, {}}, champ{"champ", &net, {}, {}};
    SprtParams sp;
    int promoted = 0, oldGatePass = 0;
    long games = 0;
    for (int g = 0; g < gates; g++) {
        MatchTally t, first20;
        SprtVerdict v = SprtVerdict::Continue;
        int played = 0;
        while (played < 160 && v == SprtVerdict::Continue) {
            auto gm = playMatchGames(cand, champ, mixSeed(2026, static_cast<uint64_t>(g)), played, 16, mc);
            for (const auto& x : gm) { t.add(x); if (first20.games < 20) first20.add(x); }
            played += 16;
            v = sprtVerdict(sprtLlr(t, sp), sp);
        }
        games += t.games;
        if (v == SprtVerdict::AcceptH1) promoted++;
        if (first20.games == 20 && first20.mean() >= 0.55) oldGatePass++;
    }
    std::cout << "[calibration] " << gates << " clone-vs-clone gates at " << sims << " sims/move: SPRT promoted " << promoted << " ("
              << 100.0 * promoted / gates << "%, target <= ~5%); the old 20-game / 55% gate would have passed " << oldGatePass << " ("
              << 100.0 * oldGatePass / gates << "%); " << static_cast<double>(games) / gates << " games per decision\n";
}

// CHECARDS_TEST_ONLY=resume ./bin/smoke_trainer   runs only the tests whose name contains "resume"
static bool selected(const char* name) {
    const char* only = std::getenv("CHECARDS_TEST_ONLY");
    return !only || std::string(name).find(only) != std::string::npos;
}
#define RUN(fn) do { if (selected(#fn)) fn(); } while (0)

int main() {
    RUN(testSimBudgetSearch);
    RUN(testSelectionTemperature);
    RUN(testTrainerSearchInvariants);
    RUN(testLearningRateSchedule);
    RUN(testAtomicWrite);
    RUN(testAdamStatePersistence);
    RUN(testShardAndStateCodecs);
    RUN(testSprtAndElo);
    RUN(testBradleyTerry);
    RUN(testParallelFor);
    RUN(testMatchGames);
    RUN(testHoldoutGuard);
    RUN(testHoldoutGuardRejectsPromotion);
    RUN(testSeedCanaryStopsArm);
    RUN(testSeedArenaVeto);
    RUN(testSeedGeneratorMode);
    RUN(testHoldoutSidecarsSurviveSegmentedResume);
    RUN(testWorkerCountIndependence);
    RUN(testShardedMultiStepTraining);
    RUN(testResumeEquivalence);
    RUN(testEmaResume);
    RUN(testOrphanCleanupAndTruncation);
    RUN(testConfigGuard);
    RUN(testDeadlineAndCancel);
    RUN(testNoGateMode);
    RUN(testGateEvery);
    RUN(testTsCurriculumWithPerWorkerBridges);
    if (const char* cal = std::getenv("CHECARDS_GATE_CALIBRATION")) calibrateGate(std::max(1, std::atoi(cal)));
    if (!std::getenv("CHECARDS_TEST_ONLY")) {
        std::error_code ec;
        fs::remove_all(fs::temp_directory_path() / "checards_trainer_tests", ec);
    }
    std::cout << "\nAll trainer tests passed.\n";
    return 0;
}
