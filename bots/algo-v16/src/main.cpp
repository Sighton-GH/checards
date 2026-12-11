// =============================================================================
// main.cpp — CLI glue for the CHECARDS engine.
//
//   selfplay --games N [--threads T] [--time-ms MS] [--checkpoint PATH] [--load PATH]
//   play     [--model PATH] [--human red|black] [--threads T] [--time-ms MS]
//   bench    [--model PATH] [--games N] [--threads T] [--time-ms MS] [--opponent baseline|ts] [--omniscient]
//   train    --run-dir DIR --iterations N [...]                  iteration-count-based, resumable training (trainer.hpp)
//   eval     [--model PATH] [--run-dir DIR]                      replay diagnostic split by fog/concrete and turn view
//   pretrain-ts --games N [--load PATH] [--checkpoint PATH]      supervised warm-start from the TS engine
//   ts-check [--plies N]                                         self-test of the C++ <-> TS engine link
//   ts-reserialize                                               (dev tool) stdin: web-app state JSON lines -> stdout: this build's
//                                                                serialization of the same positions; used by ts_bridge/test/wasm_conformance.mjs
//
// The TypeScript engine options (--ts-*) are described in README.md ("TypeScript engine integration").
//
// See README.md for a full walkthrough of what each mode does and how to
// interpret its output.
// =============================================================================
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <thread>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "checards/algo_bot.hpp"
#include "checards/fsutil.hpp"
#include "checards/heatmap.hpp"
#include "checards/json_min.hpp"
#include "checards/parallel.hpp"
#include "checards/selfplay.hpp"
#include "checards/suite.hpp"
#include "checards/trainer.hpp"
#include "checards/ts_actor.hpp"

using namespace checards;

namespace {

std::map<std::string, std::string> parseArgs(int argc, char** argv, int startAt) {
    std::map<std::string, std::string> out;
    for (int i = startAt; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--", 0) == 0) {
            std::string key = a.substr(2);
            std::string val = "1";
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) { val = argv[i + 1]; i++; }
            out[key] = val;
        }
    }
    return out;
}
int getInt(const std::map<std::string, std::string>& a, const std::string& k, int def) {
    auto it = a.find(k);
    return it == a.end() ? def : std::stoi(it->second);
}
float getFloat(const std::map<std::string, std::string>& a, const std::string& k, float def) {
    auto it = a.find(k);
    return it == a.end() ? def : std::stof(it->second);
}
std::string getStr(const std::map<std::string, std::string>& a, const std::string& k, const std::string& def) {
    auto it = a.find(k);
    return it == a.end() ? def : it->second;
}

// Options shared by every mode that can talk to the TS engine.
//   --ts-bridge PATH   the bundled bridge (default: ts_bridge/dist/ts_engine_bridge.mjs, searched
//                      relative to the working directory and to this executable)
//   --ts-node PATH     the node executable (default: node on PATH)
//   --ts-timeout-ms N  per-request timeout (default 180000)
//   --ts-fast          run the engine with skipMinimax (quicker, weaker)
TsBridgeConfig parseTsBridgeConfig(const std::map<std::string, std::string>& args, const char* argv0) {
    TsBridgeConfig c;
    c.nodePath = getStr(args, "ts-node", "node");
    c.bundlePath = locateTsBridgeBundle(getStr(args, "ts-bridge", ""), argv0 ? argv0 : "");
    c.callTimeoutMs = getInt(args, "ts-timeout-ms", c.callTimeoutMs);
    c.fast = args.count("ts-fast") > 0;
    return c;
}

void printTsScoreboard(const TsMatchStats& st) {
    std::cout << "vs TS engine: " << st.wins << "W " << st.losses << "L " << st.draws << "D over " << st.games << " games";
    if (st.aborted > 0) std::cout << " (" << st.aborted << " discarded after bridge failures)";
    std::cout << "\n";
}

void printResult(EndCondition e) {
    switch (e) {
        case EndCondition::RedWins: std::cout << "RED WINS\n"; break;
        case EndCondition::BlackWins: std::cout << "BLACK WINS\n"; break;
        case EndCondition::DrawMutual: std::cout << "DRAW (mutual destruction)\n"; break;
        case EndCondition::DrawInactivity: std::cout << "DRAW (inactivity)\n"; break;
        case EndCondition::AbortedPlyLimit: std::cout << "ABORTED (hit the ply safety net, not a rules outcome)\n"; break;
        default: std::cout << "ONGOING\n"; break;
    }
}

int runSelfplay(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    int games = getInt(args, "games", 100);
    int threads = getInt(args, "threads", static_cast<int>(std::thread::hardware_concurrency()));
    int timeMs = getInt(args, "time-ms", 400);
    std::string checkpoint = getStr(args, "checkpoint", "checards_model.bin");
    std::string load = getStr(args, "load", "");

    std::mt19937 seedRng(std::random_device{}());
    Network net(seedRng);
    if (!load.empty()) {
        if (net.load(load)) std::cout << "Loaded weights from " << load << "\n";
        else std::cout << "Could not load " << load << "; starting from random weights\n";
    }

    SearchConfig cfg;
    cfg.numThreads = std::max(1, threads);
    cfg.baseTimeMs = timeMs;
    cfg.hardCapMs = timeMs * 3;
    cfg.beliefParticles = getInt(args, "belief-particles", 0);
    cfg.beliefTemperature = getFloat(args, "belief-temp", static_cast<float>(cfg.beliefTemperature));
    cfg.policyPruneFraction = getFloat(args, "policy-prune-pct", 0.0f) / 100.0f;
    cfg.playoutCapCheapSims = getInt(args, "playout-cap-cheap", 0);
    cfg.playoutCapFullSims = getInt(args, "playout-cap-full", 0);
    cfg.playoutCapFullFraction = getFloat(args, "playout-cap-full-pct", 25.0f) / 100.0f;

    TrainingHarnessConfig hcfg;
    hcfg.checkpointPath = checkpoint;
    hcfg.checkpointEveryGames = getInt(args, "checkpoint-every", 20);
    hcfg.trainStepsPerCheckpoint = getInt(args, "train-steps", 25); // see TrainingHarnessConfig comment for why 25, not 200
    hcfg.batchSize = getInt(args, "batch-size", 64);
    hcfg.learningRate = static_cast<float>(getInt(args, "lr-e5", 20)) / 1e5f; // e.g. --lr-e5 20 -> 2e-4
    hcfg.baselineOpponentFraction = getInt(args, "baseline-pct", 50) / 100.0;
    // Arena-gated promotion (off by default; see TrainingHarnessConfig for what it does and costs).
    // With it on, `checkpoint` holds the latest *candidate* and `best-checkpoint` holds the last
    // network that actually won an arena match — use the latter for `bench`/`play`.
    hcfg.useArenaGating = args.count("arena") > 0;
    hcfg.arenaGames = getInt(args, "arena-games", 20);
    hcfg.arenaWinRateThreshold = getInt(args, "arena-threshold-pct", 55) / 100.0;
    hcfg.bestModelPath = getStr(args, "best-checkpoint", "checards_model_best.bin");
    hcfg.useSymmetryAugmentation = args.count("no-symmetry") == 0;

    // TypeScript engine as sparring partner (off unless --ts-pct is given; see README).
    //   --ts-pct P                 percent of games played against the TS engine
    //   --ts-imitate               also learn from the TS engine's own moves (policy targets)
    //   --ts-imitate-keep-pct P    keep only P% of those imitation examples (default 100)
    //   --ts-smoothing-pct P       label smoothing of the imitation policy target (default 10)
    hcfg.tsOpponentFraction = getInt(args, "ts-pct", 0) / 100.0;
    hcfg.tsImitate = args.count("ts-imitate") > 0;
    hcfg.tsImitationKeepFraction = getInt(args, "ts-imitate-keep-pct", 100) / 100.0;
    hcfg.tsLabelSmoothing = static_cast<float>(getInt(args, "ts-smoothing-pct", 10)) / 100.0f;
    hcfg.tsBridge = parseTsBridgeConfig(args, argv[0]);
    const bool useTs = hcfg.tsOpponentFraction > 0.0;

    std::cout << "Self-play: " << games << " games, " << cfg.numThreads << " threads, " << timeMs
              << "ms/move base budget, checkpointing every " << hcfg.checkpointEveryGames << " games to '"
              << checkpoint << "'\n";

    TrainingHarness harness(&net, cfg, hcfg, std::random_device{}());
    if (useTs) {
        std::string err;
        if (!harness.preflightTsBridge(&err)) {
            std::cerr << "ERROR: --ts-pct " << getInt(args, "ts-pct", 0) << " needs the TS engine, but it is not usable:\n  " << err << "\n";
            return 2;
        }
        std::cout << "TS engine: " << hcfg.tsOpponentFraction * 100.0 << "% of games ("
                  << harness.tsBridge(0)->info << (hcfg.tsBridge.fast ? ", fast mode" : "") << "; bundle "
                  << hcfg.tsBridge.bundlePath << ")" << (hcfg.tsImitate ? ", imitation targets ON" : ", imitation targets off") << "\n";
    }
    int redWins = 0, blackWins = 0, draws = 0;
    float lastReportedLoss = -1.f;
    harness.runGames(games, [&](int g, EndCondition end, size_t n) {
        if (end == EndCondition::AbortedPlyLimit) {
            std::cout << "game " << g + 1 << "/" << games
                      << ": aborted (hit the ply safety net, not a rules outcome) — discarded, not trained on\n";
            return;
        }
        if (end == EndCondition::RedWins) redWins++;
        else if (end == EndCondition::BlackWins) blackWins++;
        else draws++;
        std::cout << "game " << g + 1 << "/" << games << (useTs ? " [" + harness.lastGameOpponent + "]" : std::string()) << ": ";
        printResult(end);
        if (useTs && harness.lastGameOpponent == "ts-engine") {
            std::cout << "  ";
            printTsScoreboard(harness.tsStats);
        }
        std::cout << "  (" << n << " training examples recorded; buffer=" << harness.buffer.buffer.size()
                  << "; Red " << redWins << " / Black " << blackWins << " / Draw " << draws
                  << (harness.discardedAbortedGames > 0 ? " / Aborted " + std::to_string(harness.discardedAbortedGames) : "")
                  << ")\n";
        if (harness.lastCheckpointAvgLoss >= 0.f && harness.lastCheckpointAvgLoss != lastReportedLoss) {
            lastReportedLoss = harness.lastCheckpointAvgLoss;
            std::cout << "  [checkpoint] avg training loss over last " << hcfg.trainStepsPerCheckpoint
                      << " steps: " << lastReportedLoss << "\n";
            const auto& bd = harness.lastCheckpointLossBreakdown;
            std::cout << "    per-head: value=" << bd.value << " tactical=" << bd.tacticalPolicy
                      << " strategic=" << bd.strategicPolicy << " gate=" << bd.gate
                      << " material=" << bd.material << " territory=" << bd.territory
                      << " phase=" << bd.phase << "\n";
            if (hcfg.useArenaGating) {
                std::cout << "    arena: " << harness.arenaPromotions << "/" << harness.arenaRoundsRun
                          << " candidates promoted so far (best model: " << hcfg.bestModelPath << ")\n";
            }
        }
    });
    net.save(checkpoint);
    std::cout << "Final checkpoint saved to " << checkpoint << "\n";
    if (!harness.lossHistory.empty()) {
        std::cout << "Loss history (" << harness.lossHistory.size() << " checkpoints): ";
        for (float l : harness.lossHistory) std::cout << l << " ";
        std::cout << "\n";
    }
    if (useTs) printTsScoreboard(harness.tsStats);
    return 0;
}

// Supervised warm-start: the TS engine plays (against itself and against baseline personalities) and every
// one of its decisions becomes a policy-target example. Run this once on a fresh network, then continue
// with `selfplay --load <that checkpoint> --ts-pct 20` (see README "Recommended curriculum").
int runPretrainTs(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    int games = getInt(args, "games", 100);
    std::string checkpoint = getStr(args, "checkpoint", "checards_model.bin");
    std::string load = getStr(args, "load", "");

    std::mt19937 seedRng(std::random_device{}());
    Network net(seedRng);
    if (!load.empty()) {
        if (net.load(load)) std::cout << "Loaded weights from " << load << "\n";
        else std::cout << "Could not load " << load << "; starting from random weights\n";
    }

    SearchConfig cfg; // unused by the teacher games themselves (no learner search runs); the harness just requires one
    TrainingHarnessConfig hcfg;
    hcfg.checkpointPath = checkpoint;
    hcfg.batchSize = getInt(args, "batch-size", 64);
    hcfg.learningRate = static_cast<float>(getInt(args, "lr-e5", 20)) / 1e5f;
    hcfg.useSymmetryAugmentation = args.count("no-symmetry") == 0;
    hcfg.tsImitationKeepFraction = getInt(args, "ts-imitate-keep-pct", 100) / 100.0;
    hcfg.tsLabelSmoothing = static_cast<float>(getInt(args, "ts-smoothing-pct", 10)) / 100.0f;
    hcfg.tsBridge = parseTsBridgeConfig(args, argv[0]);

    TsTeacherConfig tc;
    tc.vsBaselineFraction = getInt(args, "ts-vs-baseline-pct", 25) / 100.0;
    tc.exploreProb = getInt(args, "explore-pct", 10) / 100.0;
    tc.checkpointEveryGames = getInt(args, "checkpoint-every", tc.checkpointEveryGames);
    tc.trainStepsPerCheckpoint = getInt(args, "train-steps", tc.trainStepsPerCheckpoint);

    TrainingHarness harness(&net, cfg, hcfg, std::random_device{}());
    std::string err;
    if (!harness.preflightTsBridge(&err)) {
        std::cerr << "ERROR: pretrain-ts needs the TS engine, but it is not usable:\n  " << err << "\n";
        return 2;
    }
    std::cout << "TS pre-training: " << games << " games, " << harness.tsBridge(0)->info << (hcfg.tsBridge.fast ? ", fast mode" : "")
              << "\n  " << tc.vsBaselineFraction * 100.0 << "% vs baseline personalities, the rest TS-vs-TS; "
              << tc.exploreProb * 100.0 << "% exploratory moves; training " << tc.trainStepsPerCheckpoint << " steps every "
              << tc.checkpointEveryGames << " games; checkpoint '" << checkpoint << "'\n";

    int redWins = 0, blackWins = 0, draws = 0;
    float lastReportedLoss = -1.f;
    harness.runTsTeacherGames(games, tc, [&](int g, EndCondition end, size_t n) {
        if (end == EndCondition::AbortedPlyLimit) {
            std::cout << "game " << g + 1 << "/" << games << ": aborted (ply safety net) — discarded\n";
            return;
        }
        if (end == EndCondition::RedWins) redWins++;
        else if (end == EndCondition::BlackWins) blackWins++;
        else draws++;
        std::cout << "game " << g + 1 << "/" << games << " [" << harness.lastGameOpponent << "]: ";
        printResult(end);
        std::cout << "  (" << n << " imitation examples; buffer=" << harness.buffer.buffer.size() << "; Red " << redWins << " / Black "
                  << blackWins << " / Draw " << draws << ")\n";
        const auto& ag = harness.lastImitationAgreement;
        if (ag.positions > 0)
            std::cout << "  [imitation] before training on this game the network already picked the engine's move in "
                      << 100.0 * ag.top1Rate() << "% of " << ag.positions << " positions (prob on the engine's move "
                      << 100.0 * ag.meanProbOnExpert << "%; picking at random would score " << 100.0 * ag.meanChance << "%)\n";
        if (harness.lastCheckpointAvgLoss >= 0.f && harness.lastCheckpointAvgLoss != lastReportedLoss) {
            lastReportedLoss = harness.lastCheckpointAvgLoss;
            const auto& bd = harness.lastCheckpointLossBreakdown;
            std::cout << "  [checkpoint] avg loss " << lastReportedLoss << "  (value=" << bd.value << " tactical=" << bd.tacticalPolicy
                      << " strategic=" << bd.strategicPolicy << " gate=" << bd.gate << " material=" << bd.material
                      << " territory=" << bd.territory << " phase=" << bd.phase << ")\n";
        }
    });
    net.save(checkpoint);
    std::cout << "Final checkpoint saved to " << checkpoint << "\n";
    if (!harness.lossHistory.empty()) {
        std::cout << "Loss history (" << harness.lossHistory.size() << " checkpoints): ";
        for (float l : harness.lossHistory) std::cout << l << " ";
        std::cout << "\n";
    }
    {
        // Trend of the held-out agreement: first third of the games vs last third.
        const auto& h = harness.imitationAgreementHistory;
        auto pool = [&](size_t from, size_t to) {
            ImitationAgreement t;
            for (size_t i = from; i < to && i < h.size(); i++) {
                t.positions += h[i].positions;
                t.top1 += h[i].top1;
                t.meanProbOnExpert += h[i].meanProbOnExpert * h[i].positions;
                t.meanChance += h[i].meanChance * h[i].positions;
            }
            if (t.positions > 0) { t.meanProbOnExpert /= t.positions; t.meanChance /= t.positions; }
            return t;
        };
        if (h.size() >= 3) {
            size_t third = h.size() / 3;
            auto first = pool(0, third), last = pool(h.size() - third, h.size());
            std::cout << "Held-out agreement with the engine: first " << third << " games " << 100.0 * first.top1Rate() << "% -> last " << third
                      << " games " << 100.0 * last.top1Rate() << "% (random would score ~" << 100.0 * last.meanChance << "%)\n";
        }
    }
    if (harness.tsStats.aborted > 0) std::cout << harness.tsStats.aborted << " game(s) were discarded after bridge failures.\n";
    return 0;
}

// End-to-end self-test of the C++ <-> TS link: starts the bridge, asks the engine for a formation, then lets it
// play the opening of a real game (against a baseline bot) so that state serialization, the public event log and
// move decoding are all exercised with the REAL engine. Exit code 0 = healthy.
int runTsCheck(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    int plies = getInt(args, "plies", 24);
    TsBridgeConfig bc = parseTsBridgeConfig(args, argv[0]);
    std::cout << "TS bridge check\n  node:   " << bc.nodePath << "\n  bundle: " << bc.bundlePath << "\n";

    TsBridge bridge(bc);
    std::string err;
    if (!bridge.start(&err)) {
        std::cerr << "FAIL: " << err << "\n";
        return 2;
    }
    std::cout << "  link:   " << bridge.info << "  [ok]\n";

    std::mt19937 rng(std::random_device{}());
    TsActorOptions to;
    to.fast = bc.fast;
    int failures = 0;
    for (int side = 0; side < 2; side++) {
        Faction tsFaction = side == 0 ? Faction::Red : Faction::Black;
        try {
            TsEngineActor ts(tsFaction, &bridge, to, rng());
            BaselineActor opp(otherFaction(tsFaction), defaultPersonalityRoster()[0], rng());
            std::vector<TrainingExample> unused;
            // maxPlies caps the game on purpose: the check is about the link, not about finishing a game.
            EndCondition end = tsFaction == Faction::Red ? playGame(ts, opp, rng, unused, plies) : playGame(opp, ts, rng, unused, plies);
            std::cout << "  TS as " << (tsFaction == Faction::Red ? "Red  " : "Black") << ": " << ts.decisions() << " decisions, "
                      << (ts.decisions() ? ts.engineMs() / ts.decisions() : 0.0) << " ms avg engine time"
                      << (ts.setupFallbacks() ? ", SETUP FELL BACK TO RANDOM" : "") << "  (game ended: ";
            printResult(end);
            std::cout << "  )\n";
            if (ts.decisions() == 0 || ts.setupFallbacks() > 0) failures++;
        } catch (const TsBridgeError& e) {
            std::cerr << "FAIL (TS as " << (tsFaction == Faction::Red ? "Red" : "Black") << "): " << e.what() << "\n";
            failures++;
            std::string rerr;
            if (!bridge.running() && !bridge.start(&rerr)) { std::cerr << "  could not restart the bridge: " << rerr << "\n"; break; }
        }
    }
    std::cout << (failures == 0 ? "TS bridge check PASSED\n" : "TS bridge check FAILED\n");
    return failures == 0 ? 0 : 2;
}

bool applySearchOverrides(SearchConfig& c, const std::string& spec, std::string& err); // defined with arena

int runBench(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    std::string model = getStr(args, "model", "checards_model.bin");
    int games = getInt(args, "games", 20);
    int threads = getInt(args, "threads", static_cast<int>(std::thread::hardware_concurrency()));
    int timeMs = getInt(args, "time-ms", 500);

    std::mt19937 seedRng(std::random_device{}());
    Network net(seedRng);
    if (!net.load(model)) std::cout << "Could not load '" << model << "'; benchmarking a random-weight network\n";

    SearchConfig cfg;
    cfg.numThreads = std::max(1, threads);
    cfg.baseTimeMs = timeMs;
    cfg.hardCapMs = timeMs * 3;
    // Dirichlet root noise is a self-play training exploration device (it
    // diversifies training data) — it has no business being active when
    // measuring the bot's actual strength. SearchConfig's default (0.25) is
    // meant for TrainingHarness's self-play games specifically; every other
    // caller in this file needs to override it back to 0 explicitly, which
    // is exactly the bug that wasn't being caught: `bench` and `play` were
    // both silently inheriting the training default, meaning every reported
    // benchmark result and every real game against a human had ~25% of the
    // root's move preference replaced with noise on top of the network's
    // actual judgment — worse the more peaked (i.e. the more trained) that
    // judgment gets, since noise dilutes a confident distribution more
    // visibly than an already-uncertain one. This is fixed here for bench;
    // see runPlay() below for the same fix.
    cfg.dirichletEpsilon = 0.0;
    cfg.recordViews = 0; // measurement only: never build unused training examples
    // D.1 probe 2: perfect-information search (true hidden cards instead of
    // belief sampling). Diagnostic only; off unless --omniscient is passed.
    cfg.omniscient = args.count("omniscient") > 0;
    // PLAN_V7 search fixes for the network side: --search remap,blind,reuse (or fixes), fogleaf, setupfix.
    if (args.count("search")) {
        std::string serr;
        if (!applySearchOverrides(cfg, getStr(args, "search", ""), serr)) { std::cerr << "ERROR: " << serr << "\n"; return 1; }
        std::cout << "search overrides: " << getStr(args, "search", "") << "\n";
    }

    auto roster = defaultPersonalityRoster();
    std::mt19937 driverRng(std::random_device{}());
    int wins = 0, losses = 0, draws = 0;

    // `bench --opponent ts`: measure the network against the TypeScript engine instead of the baseline roster.
    if (getStr(args, "opponent", "baseline") == "ts") {
        TsBridgeConfig bc = parseTsBridgeConfig(args, argv[0]);
        TsBridge bridge(bc);
        std::string err;
        if (!bridge.start(&err)) {
            std::cerr << "ERROR: bench --opponent ts needs the TS engine, but it is not usable:\n  " << err << "\n";
            return 2;
        }
        std::cout << "Benchmarking against the TS engine (" << bridge.info << (bc.fast ? ", fast mode" : "") << ")\n";
        int played = 0, aborted = 0, winsRed = 0, winsBlack = 0, gamesRed = 0, gamesBlack = 0;
        double tsMs = 0.0;
        long long tsDecisions = 0;
        for (int g = 0; g < games; g++) {
            bool aiIsRed = (g % 2 == 0);
            AIActor ai(aiIsRed ? Faction::Red : Faction::Black, &net, cfg, driverRng());
            TsActorOptions to;
            to.fast = bc.fast;
            EndCondition end;
            try {
                TsEngineActor opp(aiIsRed ? Faction::Black : Faction::Red, &bridge, to, driverRng());
                std::vector<TrainingExample> unused;
                end = aiIsRed ? playGame(ai, opp, driverRng, unused) : playGame(opp, ai, driverRng, unused);
                tsMs += opp.engineMs();
                tsDecisions += opp.decisions();
            } catch (const TsBridgeError& e) {
                aborted++;
                std::cerr << "game " << g + 1 << " discarded (bridge failure): " << e.what() << "\n";
                std::string rerr;
                if (!bridge.running() && !bridge.start(&rerr)) { std::cerr << "cannot restart the bridge: " << rerr << "\n"; break; }
                continue;
            }
            bool aiWon = (aiIsRed && end == EndCondition::RedWins) || (!aiIsRed && end == EndCondition::BlackWins);
            bool aiLost = (aiIsRed && end == EndCondition::BlackWins) || (!aiIsRed && end == EndCondition::RedWins);
            played++;
            (aiIsRed ? gamesRed : gamesBlack)++;
            if (aiWon) { wins++; (aiIsRed ? winsRed : winsBlack)++; } else if (aiLost) losses++; else draws++;
            std::cout << "game " << g + 1 << "/" << games << " vs TS engine (AI as " << (aiIsRed ? "Red" : "Black") << "): ";
            printResult(end);
        }
        std::cout << "\nResult: " << wins << "W " << losses << "L " << draws << "D over " << played << " games vs the TS engine";
        if (aborted) std::cout << " (" << aborted << " discarded)";
        std::cout << "\n  as Red: " << winsRed << "/" << gamesRed << " won, as Black: " << winsBlack << "/" << gamesBlack << " won";
        if (tsDecisions > 0) std::cout << "\n  TS engine think time: " << tsMs / tsDecisions << " ms per decision on average";
        std::cout << "\n";
        return 0;
    }

    // `bench --opponent bot:NAME` / `bench:tactical-1` / `bench:tactical-2` /
    // `bench:mcts-200` / `bench:belief-800`: a single fixed opponent instead of
    // the rotating personality roster.
    {
        const std::string oppArg = getStr(args, "opponent", "baseline");
        if (oppArg != "baseline" && oppArg != "ts") {
            bool baselineBot = oppArg.rfind("bot:", 0) == 0 || oppArg.rfind("baseline:", 0) == 0;
            std::string who = oppArg;
            if (who.rfind("bench:", 0) == 0) who = who.substr(6);
            if (who.rfind("bot:", 0) == 0) who = who.substr(4);
            if (who.rfind("baseline:", 0) == 0) who = who.substr(9);
            if (!baselineBot)
                for (const auto& p : roster)
                    if (p.name == who) { baselineBot = true; break; }
            for (int g = 0; g < games; g++) {
                bool aiIsRed = (g % 2 == 0);
                AIActor ai(aiIsRed ? Faction::Red : Faction::Black, &net, cfg, driverRng());
                std::unique_ptr<GameActor> opp;
                if (baselineBot) {
                    bool found = false;
                    for (const auto& p : roster)
                        if (p.name == who) { opp = std::make_unique<BaselineActor>(aiIsRed ? Faction::Black : Faction::Red, p, driverRng()); found = true; }
                    if (!found) { std::cerr << "ERROR: unknown baseline bot '" << who << "'\n"; return 1; }
                } else {
                    try {
                        opp = std::make_unique<BenchmarkActor>(aiIsRed ? Faction::Black : Faction::Red, who, driverRng());
                    } catch (const std::exception& e) {
                        std::cerr << "ERROR: " << e.what() << "\n";
                        return 1;
                    }
                }
                std::vector<TrainingExample> unused;
                EndCondition end = aiIsRed ? playGame(ai, *opp, driverRng, unused) : playGame(*opp, ai, driverRng, unused);
                bool aiWon = (aiIsRed && end == EndCondition::RedWins) || (!aiIsRed && end == EndCondition::BlackWins);
                bool aiLost = (aiIsRed && end == EndCondition::BlackWins) || (!aiIsRed && end == EndCondition::RedWins);
                if (aiWon) wins++; else if (aiLost) losses++; else draws++;
                std::cout << "game " << g + 1 << "/" << games << " vs '" << oppArg << "' (AI as "
                          << (aiIsRed ? "Red" : "Black") << "): ";
                printResult(end);
            }
            std::cout << "\nResult: " << wins << "W " << losses << "L " << draws << "D over " << games
                      << " games vs " << oppArg << "\n";
            return 0;
        }
    }

    for (int g = 0; g < games; g++) {
        bool aiIsRed = (g % 2 == 0);
        Personality p = roster[g % roster.size()];
        AIActor ai(aiIsRed ? Faction::Red : Faction::Black, &net, cfg, driverRng());
        BaselineActor opp(aiIsRed ? Faction::Black : Faction::Red, p, driverRng());
        std::vector<TrainingExample> unused;
        EndCondition end = aiIsRed ? playGame(ai, opp, driverRng, unused) : playGame(opp, ai, driverRng, unused);
        bool aiWon = (aiIsRed && end == EndCondition::RedWins) || (!aiIsRed && end == EndCondition::BlackWins);
        bool aiLost = (aiIsRed && end == EndCondition::BlackWins) || (!aiIsRed && end == EndCondition::RedWins);
        if (aiWon) wins++; else if (aiLost) losses++; else draws++;
        std::cout << "game " << g + 1 << "/" << games << " vs '" << p.name << "' (AI as " << (aiIsRed ? "Red" : "Black")
                  << "): ";
        printResult(end);
    }
    std::cout << "\nResult: " << wins << "W " << losses << "L " << draws << "D over " << games << " games vs baseline roster\n";
    return 0;
}

Coordinate readCoord(const std::string& prompt) {
    std::cout << prompt;
    int x, y;
    std::cin >> x >> y;
    return Coordinate{static_cast<int8_t>(x), static_cast<int8_t>(y)};
}

// ---- arena: model-vs-model / model-vs-bot match ---------------------------------------------------------------
struct ArenaSide {
    std::string id;
    std::unique_ptr<Network> net;
    PlayerSpec spec;
};

// True for the names this file and benchmark_bots.hpp agree on. Used to tell
// "bench:mcts-200" from a network file literally named "mcts-200".
bool looksLikeBenchmarkName(const std::string& s) {
    return s == "tactical-1" || s == "tactical-2" || s.rfind("mcts-", 0) == 0 || s.rfind("belief-", 0) == 0;
}

// Fairness guard (PLAN_V8 Gate 0): `cheat=1` makes an algo player read the opponent's hidden cards. It exists only
// for the exploiter panel (X3/X5), so every command refuses it unless --allow-cheat is given (arena and algo-spsa;
// the play-server never allows it).
bool g_allowCheat = false;
const char* const kCheatRefused =
    "cheat=1 reads the opponent's hidden cards (exploiter panel only); pass --allow-cheat to use it";

bool parseArenaSide(const std::string& arg, ArenaSide& out, std::string& err, const TsBridgeConfig* tsCfg = nullptr) {
    out.net.reset();
    out.spec = PlayerSpec{};
    if (arg == "ts" || arg == "ts:fast") {
        if (!tsCfg) { err = "the TS engine is not available in this mode"; return false; }
        out.id = arg;
        out.spec.id = arg;
        out.spec.ts = true;
        out.spec.tsConfig = *tsCfg;
        if (arg == "ts:fast") out.spec.tsConfig.fast = true;
        return true;
    }
    if (arg == "algo" || arg.rfind("algo:", 0) == 0) {
        const std::string opts = arg.size() > 5 ? arg.substr(5) : std::string("default");
        AlgoConfig probe;
        if (!parseAlgoConfig(opts, probe, &err)) return false;
        if (probe.cheat && !g_allowCheat) { err = kCheatRefused; return false; }
        out.id = arg;
        out.spec.id = arg;
        out.spec.algo = opts;
        return true;
    }
    if (arg.rfind("bench:", 0) == 0) {
        const std::string name = arg.substr(6);
        if (!looksLikeBenchmarkName(name)) {
            err = "unknown benchmark bot '" + name + "' (try bench:tactical-1, bench:tactical-2, bench:mcts-200, or bench:belief-800)";
            return false;
        }
        out.id = "bench:" + name;
        out.spec.id = out.id;
        out.spec.benchmark = name;
        return true;
    }
    if (looksLikeBenchmarkName(arg)) {
        out.id = "bench:" + arg;
        out.spec.id = out.id;
        out.spec.benchmark = arg;
        return true;
    }
    std::string who = arg;
    if (who.rfind("bot:", 0) == 0) who = who.substr(4);
    if (who.rfind("baseline:", 0) == 0) who = who.substr(9);
    if (arg.rfind("bot:", 0) == 0 || arg.rfind("baseline:", 0) == 0) {
        for (const auto& p : defaultPersonalityRoster()) {
            if (p.name == who) {
                out.id = "bot:" + p.name;
                out.spec.id = out.id;
                out.spec.personality = p;
                return true;
            }
        }
        err = "unknown baseline bot '" + who + "'";
        return false;
    }
    std::mt19937 dummy(1);
    out.net = std::make_unique<Network>(dummy);
    if (!out.net->load(arg)) {
        err = "cannot load network '" + arg + "'";
        out.net.reset();
        return false;
    }
    out.id = std::filesystem::path(arg).stem().string();
    if (out.id.empty()) out.id = arg;
    out.spec.id = out.id;
    out.spec.net = out.net.get();
    return true;
}

// "remap=1,blind=1,fogleaf=1" -> SearchConfig switches (PLAN_V7 search fixes). Unknown keys are an error.
bool applySearchOverrides(SearchConfig& c, const std::string& spec, std::string& err) {
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const size_t eq = item.find('=');
        const std::string k = item.substr(0, eq);
        const bool on = eq == std::string::npos || item.substr(eq + 1) != "0";
        if (k == "remap") c.remapHiddenMoves = on;
        else if (k == "blind") c.blindOpponentIdentity = on;
        else if (k == "fogleaf") c.leafFogView = on;
        else if (k == "setupfix") c.setupFirstMover = on;
        else if (k == "reuse") c.validateRootReuse = on;
        else if (k == "fixes") { c.remapHiddenMoves = on; c.blindOpponentIdentity = on; c.validateRootReuse = on; }
        else { err = "unknown search override '" + k + "' (remap, blind, fogleaf, setupfix, reuse, fixes)"; return false; }
    }
    return true;
}

void printArenaUsage() {
    std::cout <<
        "Usage: checards arena --a A --b B [options]\n"
        "       checards arena --a A --roster [options]     run the fixed benchmark ladder against A\n"
        "  Plays a colour-balanced, seed-paired match between two players. Each item is a network file\n"
        "  (e.g. champions/c000000.bin), a baseline bot (bot:positional), or a fixed benchmark bot\n"
        "  (bench:tactical-1, bench:tactical-2, bench:mcts-200, bench:belief-800; the bench: prefix is optional),\n"
        "  the algorithmic bot (algo, or algo:key=value,... - see algo_bot.hpp), or the TypeScript engine\n"
        "  (ts, ts:fast; one bridge process per game, needs Node and --ts-bridge or an auto-located bundle).\n"
        "  --roster plays A against bench:tactical-1, bench:mcts-200, bot:positional and bot:aggressive.\n"
        "    --export PATH   write every game as one JSON line (game_record.hpp) to PATH\n"
        "    --allow-cheat   allow an algo player with cheat=1 (reads hidden cards; exploiter panel only)\n"
        "    --results PATH  write one JSON line per game (pair, colours, score, aces and cards lost by each side)\n"
        "    --a-search S / --b-search S   per-side search fixes for network players,\n"
        "                    S = remap,blind,reuse,fogleaf,setupfix (fixes = remap+blind+reuse)\n"
        "                    (e.g. --a-search remap=1,blind=1; all off by default = the historical search)\n"
        "    --ts-bridge PATH --ts-node PATH --ts-timeout-ms N   TS engine settings (for ts / ts:fast)\n"
        "    --games N       total games per match (rounded up to even; default 400, or 100 with --roster)\n"
        "    --sims N        simulation-count budget per move (default 400; 0 = use --time-ms)\n"
        "    --a-sims N      override A's simulation budget (default: --sims)\n"
        "    --b-sims N      override B's simulation budget (e.g. seed@2x: --sims 400 --b-sims 800)\n"
        "    --time-ms N     wall-clock budget per move when --sims 0 (default 500)\n"
        "    --threads N     parallel games, one search thread each (default: hardware concurrency)\n"
        "    --seed N        base seed for pairing/draws (default 1)\n"
        "    --max-plies N   abort a game after N plies (default 1500)\n"
        "    --json          print one machine-readable JSON result line instead of the report\n"
        "  Game k has A as Red iff k is even; games 2m and 2m+1 share their driver seed, so the colour swap\n"
        "  cancels draw luck within a pair. Score is from A's point of view (win 1, draw 0.5, loss 0).\n";
}

struct MatchStats {
    MatchTally tally;
    int winsRed = 0, winsBlack = 0, gamesRed = 0, gamesBlack = 0, aborted = 0, pairs = 0, discarded = 0;
    double mean = 0.5, se = 0.25, lo = 0.0, hi = 1.0;
    double pairedMean = 0.5, pairedLo = 0.0, pairedHi = 1.0;
    double elo = 0.0;
    // PLAN_V9 1.1: end-of-game differentials from A's side (B's losses minus A's), with paired 95% intervals.
    double aceDiff = 0.0, aceDiffLo = 0.0, aceDiffHi = 0.0;
    double cardDiff = 0.0, cardDiffLo = 0.0, cardDiffHi = 0.0;
};

// Mean and paired 95% interval of a per-game value (pairs = consecutive colour-swapped games).
void pairedInterval(const std::vector<double>& v, double& mean, double& lo, double& hi) {
    mean = lo = hi = 0.0;
    if (v.empty()) return;
    for (double x : v) mean += x;
    mean /= static_cast<double>(v.size());
    std::vector<double> pv;
    for (size_t i = 0; i + 1 < v.size(); i += 2) pv.push_back(0.5 * (v[i] + v[i + 1]));
    if (pv.size() < 2) { lo = hi = mean; return; }
    double pm = 0.0, var = 0.0;
    for (double x : pv) pm += x;
    pm /= static_cast<double>(pv.size());
    for (double x : pv) var += (x - pm) * (x - pm);
    const double se = std::sqrt(var / static_cast<double>(pv.size() - 1) / static_cast<double>(pv.size()));
    lo = pm - 1.96 * se;
    hi = pm + 1.96 * se;
}

MatchStats summarizeMatch(const std::vector<MatchGame>& allGames) {
    // A discarded game (TS bridge failure) is not a result. Drop its whole colour-swapped pair so the paired
    // statistics stay paired.
    std::vector<MatchGame> gamesPlayed;
    int discarded = 0;
    for (size_t i = 0; i < allGames.size(); i += 2) {
        const bool pairOk = !allGames[i].discarded && (i + 1 >= allGames.size() || !allGames[i + 1].discarded);
        for (size_t j = i; j < std::min(allGames.size(), i + 2); j++) {
            if (allGames[j].discarded) discarded++;
            if (pairOk) gamesPlayed.push_back(allGames[j]);
        }
    }
    MatchStats s;
    s.discarded = discarded;
    for (const auto& g : gamesPlayed) {
        s.tally.add(g);
        if (g.end == EndCondition::AbortedPlyLimit) s.aborted++;
        (g.aIsRed ? s.gamesRed : s.gamesBlack)++;
        if (g.scoreA > 0.75) (g.aIsRed ? s.winsRed : s.winsBlack)++;
    }
    const double n = std::max(1, s.tally.games);
    s.mean = s.tally.mean();
    double var = 0.0;
    for (const auto& g : gamesPlayed) var += (g.scoreA - s.mean) * (g.scoreA - s.mean);
    s.se = s.tally.games > 1 ? std::sqrt(var / (n - 1) / n) : 0.25;
    s.lo = std::max(0.0, s.mean - 1.96 * s.se);
    s.hi = std::min(1.0, s.mean + 1.96 * s.se);

    // Paired result: average the two colour-swapped games that share a driver
    // seed, so luck of the draw cancels inside a pair.
    s.pairedMean = s.mean;
    double pairedSe = s.se;
    if (gamesPlayed.size() >= 2) {
        std::vector<double> pv;
        for (size_t i = 0; i + 1 < gamesPlayed.size(); i += 2)
            pv.push_back(0.5 * (gamesPlayed[i].scoreA + gamesPlayed[i + 1].scoreA));
        s.pairs = static_cast<int>(pv.size());
        if (!pv.empty()) {
            s.pairedMean = 0.0;
            for (double v : pv) s.pairedMean += v;
            s.pairedMean /= static_cast<double>(pv.size());
            double pvariance = 0.0;
            for (double v : pv) pvariance += (v - s.pairedMean) * (v - s.pairedMean);
            pairedSe = pv.size() > 1
                           ? std::sqrt(pvariance / static_cast<double>(pv.size() - 1) / static_cast<double>(pv.size()))
                           : 0.25;
        }
    }
    s.pairedLo = std::max(0.0, s.pairedMean - 1.96 * pairedSe);
    s.pairedHi = std::min(1.0, s.pairedMean + 1.96 * pairedSe);
    s.elo = scoreToElo(s.mean);
    std::vector<double> aceV, cardV;
    for (const auto& g : gamesPlayed) { aceV.push_back(g.aceDiffA()); cardV.push_back(g.cardDiffA()); }
    pairedInterval(aceV, s.aceDiff, s.aceDiffLo, s.aceDiffHi);
    pairedInterval(cardV, s.cardDiff, s.cardDiffLo, s.cardDiffHi);
    return s;
}

void printArenaMatchReport(const std::string& aId, const std::string& bId, int games, int sims, int timeMs, int threads,
                           uint64_t seedBase, const MatchStats& s) {
    std::cout << std::fixed << std::setprecision(2)
              << "arena: " << aId << " vs " << bId << "\n"
              << "  " << games << " games, "
              << (sims > 0 ? std::to_string(sims) + " sims/move" : std::to_string(timeMs) + " ms/move") << ", "
              << threads << " workers, seed " << seedBase << "\n"
              << "  A: " << s.tally.wins << "W " << s.tally.losses << "L " << s.tally.draws << "D"
              << (s.aborted ? " (" + std::to_string(s.aborted) + " aborted)" : "")
              << "   score " << std::setprecision(4) << s.mean << "   Elo " << std::showpos << std::setprecision(1)
              << s.elo << std::noshowpos << "   95% CI [" << s.lo << ", " << s.hi << "]\n"
              << "  paired: n=" << s.pairs << " score " << s.pairedMean << "   95% CI [" << s.pairedLo << ", "
              << s.pairedHi << "]\n"
              << "  as Red: " << s.winsRed << "/" << s.gamesRed << " won   as Black: " << s.winsBlack << "/"
              << s.gamesBlack << " won\n"
              << std::showpos << std::setprecision(3) << "  ace diff (B's aces lost - A's): " << s.aceDiff
              << " per game, paired 95% CI [" << s.aceDiffLo << ", " << s.aceDiffHi << "]\n"
              << "  card diff (B's cards lost - A's): " << s.cardDiff << " per game, paired 95% CI [" << s.cardDiffLo
              << ", " << s.cardDiffHi << "]\n" << std::noshowpos;
    if (s.discarded)
        std::cout << "  " << s.discarded << " game(s) discarded after a TS bridge failure (their pairs are excluded)\n";
}

int runArena(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {"a", "b", "games", "sims", "time-ms", "threads", "seed",
                                                "max-plies", "json", "roster", "help", "a-sims", "b-sims",
                                                "export", "ts-bridge", "ts-node", "ts-timeout-ms", "ts-fast",
                                                "a-search", "b-search", "allow-cheat", "results"};
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << " (try: checards arena --help)\n"; return 1; }
    if (args.count("help")) { printArenaUsage(); return 0; }
    g_allowCheat = args.count("allow-cheat") > 0;
    const bool roster = args.count("roster") > 0;
    if (!args.count("a") || (!roster && !args.count("b"))) { printArenaUsage(); return 1; }
    const TsBridgeConfig tsCfg = parseTsBridgeConfig(args, argv[0]);
    const std::string exportPath = getStr(args, "export", "");

    ArenaSide a;
    std::string err;
    if (!parseArenaSide(args["a"], a, err, &tsCfg)) { std::cerr << "ERROR: A: " << err << "\n"; return 1; }

    int games = std::max(2, getInt(args, "games", roster ? 100 : 400));
    games += games % 2;
    const int sims = std::max(0, getInt(args, "sims", 400));
    const int aSims = getInt(args, "a-sims", -1);
    const int bSims = getInt(args, "b-sims", -1);
    const int timeMs = std::max(1, getInt(args, "time-ms", 500));
    const int threads = std::max(1, getInt(args, "threads", static_cast<int>(std::thread::hardware_concurrency())));
    const int maxPlies = std::max(1, getInt(args, "max-plies", 1500));
    const uint64_t seedBase = static_cast<uint64_t>(std::stoull(getStr(args, "seed", "1")));
    const bool json = args.count("json") > 0;

    MatchConfig mc;
    mc.search.numThreads = 1;
    mc.search.dirichletEpsilon = 0.0;
    mc.search.selectionTemperature = 0.0;
    mc.search.recordViews = 0;
    mc.search.stopEarlyIfMarginAbove = 2.0; // exactly N simulations, as in the trainer's arena
    if (sims > 0) {
        mc.search.simsBase = sims;
        mc.search.simsHardCap = sims;
    } else {
        mc.search.baseTimeMs = timeMs;
        mc.search.hardCapMs = timeMs * 3;
    }
    // Keep the untuned base budget so --a-sims/--b-sims stay independent:
    // changing one side must never silently change the other.
    const SearchConfig baseSearch = mc.search;
    auto withSims = [](SearchConfig c, int n) {
        c.simsBase = n;
        c.simsHardCap = n;
        return c;
    };
    if (aSims > 0) mc.search = withSims(baseSearch, aSims);
    if (aSims > 0 || bSims > 0) {
        mc.searchB = bSims > 0 ? withSims(baseSearch, bSims) : baseSearch;
        mc.useSearchB = true;
    }
    if (args.count("a-search") || args.count("b-search")) {
        if (!mc.useSearchB) { mc.searchB = baseSearch; mc.useSearchB = true; }
        std::string serr;
        if (!applySearchOverrides(mc.search, getStr(args, "a-search", ""), serr) ||
            !applySearchOverrides(mc.searchB, getStr(args, "b-search", ""), serr)) {
            std::cerr << "ERROR: " << serr << "\n";
            return 1;
        }
    }
    const int simsA = aSims > 0 ? aSims : sims;
    const int simsB = bSims > 0 ? bSims : sims;
    mc.maxPlies = maxPlies;
    mc.workers = threads;

    if (roster) {
        // The fixed benchmark ladder. Every rung is evaluation-only and uses
        // the same fair-fog information set; the roster never mutates training.
        const std::vector<std::string> names = {"bench:tactical-1", "bench:mcts-200", "bot:positional",
                                                "bot:aggressive"};
        std::vector<std::pair<std::string, MatchStats>> results;
        for (const std::string& name : names) {
            ArenaSide b;
            if (!parseArenaSide(name, b, err)) { std::cerr << "ERROR: roster entry " << name << ": " << err << "\n"; return 1; }
            auto played = playMatchGames(a.spec, b.spec, seedBase, 0, games, mc);
            results.push_back({b.id, summarizeMatch(played)});
            if (!json) printArenaMatchReport(a.id, b.id, games, simsA, timeMs, threads, seedBase, results.back().second);
        }
        if (json) {
            std::cout << std::fixed << std::setprecision(6) << "{\"a\":\"" << a.id << "\",\"games\":" << games
                      << ",\"sims\":" << simsA << ",\"seed\":" << seedBase << ",\"opponents\":[";
            for (size_t i = 0; i < results.size(); i++) {
                const MatchStats& s = results[i].second;
                if (i) std::cout << ",";
                std::cout << "{\"b\":\"" << results[i].first << "\",\"wins_a\":" << s.tally.wins
                          << ",\"draws\":" << s.tally.draws << ",\"losses_a\":" << s.tally.losses
                          << ",\"aborted\":" << s.aborted << ",\"score_a\":" << s.mean << ",\"elo_a\":" << s.elo
                          << ",\"ci95_lo\":" << s.lo << ",\"ci95_hi\":" << s.hi << ",\"paired_score_a\":" << s.pairedMean
                          << ",\"paired_ci95_lo\":" << s.pairedLo << ",\"paired_ci95_hi\":" << s.pairedHi << "}";
            }
            std::cout << "]}\n";
        }
        return 0;
    }

    ArenaSide b;
    if (!parseArenaSide(args["b"], b, err, &tsCfg)) { std::cerr << "ERROR: B: " << err << "\n"; return 1; }
    mc.keepRecords = !exportPath.empty();
    if (!json) {
        std::cout << "arena: " << a.id << " vs " << b.id << "\n"
                  << "  " << games << " games, ";
        if (simsA != simsB)
            std::cout << simsA << " sims/move (A) vs " << simsB << " sims/move (B)";
        else
            std::cout << (simsA > 0 ? std::to_string(simsA) + " sims/move" : std::to_string(timeMs) + " ms/move");
        std::cout << ", " << threads << " workers, seed " << seedBase << "\n";
    }
    auto played = playMatchGames(a.spec, b.spec, seedBase, 0, games, mc);
    MatchStats s = summarizeMatch(played);
    if (!exportPath.empty()) {
        std::ofstream ex(exportPath, std::ios::binary);
        int written = 0;
        for (const MatchGame& g : played) {
            if (!g.record) continue;
            GameRecord r = *g.record;
            r.meta["index"] = std::to_string(g.index);
            r.meta["a"] = json::escape(a.id);
            r.meta["b"] = json::escape(b.id);
            r.meta["a_is_red"] = g.aIsRed ? "true" : "false";
            r.meta["score_a"] = std::to_string(g.scoreA);
            r.meta["seed"] = std::to_string(seedBase);
            r.meta["sims_a"] = std::to_string(simsA);
            r.meta["sims_b"] = std::to_string(simsB);
            ex << gameRecordToJson(r) << "\n";
            written++;
        }
        if (!ex) { std::cerr << "ERROR: cannot write --export file " << exportPath << "\n"; return 1; }
        if (!json) std::cout << "  exported " << written << " game record(s) to " << exportPath << "\n";
    }
    // Per-game results (PLAN_V9 1.1/1.2): one JSON line per game, for sequential tests over pairs. Kept out of the
    // --export records so their bytes (and the regression gate over them) do not change.
    const std::string resultsPath = getStr(args, "results", "");
    if (!resultsPath.empty()) {
        std::ofstream rs(resultsPath, std::ios::binary);
        for (const MatchGame& g : played)
            rs << "{\"index\":" << g.index << ",\"pair\":" << g.index / 2 << ",\"a_is_red\":" << (g.aIsRed ? "true" : "false")
               << ",\"discarded\":" << (g.discarded ? "true" : "false") << ",\"end\":" << json::escape(endConditionName(g.end))
               << ",\"score_a\":" << g.scoreA << ",\"aces_lost_a\":" << g.acesLostA << ",\"aces_lost_b\":" << g.acesLostB
               << ",\"cards_lost_a\":" << g.cardsLostA << ",\"cards_lost_b\":" << g.cardsLostB << ",\"plies\":" << g.plies
               << ",\"seed\":" << seedBase << "}\n";
        if (!rs) { std::cerr << "ERROR: cannot write --results file " << resultsPath << "\n"; return 1; }
    }

    if (json) {
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"a\":\"" << a.id << "\",\"b\":\"" << b.id << "\",\"games\":" << s.tally.games
                  << ",\"wins_a\":" << s.tally.wins << ",\"draws\":" << s.tally.draws << ",\"losses_a\":" << s.tally.losses
                  << ",\"aborted\":" << s.aborted << ",\"score_a\":" << s.mean << ",\"elo_a\":" << s.elo
                  << ",\"ci95_lo\":" << s.lo << ",\"ci95_hi\":" << s.hi
                  << ",\"pairs\":" << s.pairs << ",\"paired_score_a\":" << s.pairedMean
                  << ",\"paired_ci95_lo\":" << s.pairedLo << ",\"paired_ci95_hi\":" << s.pairedHi
                  << ",\"sims\":" << simsA << ",\"sims_b\":" << simsB
                  << ",\"seed\":" << seedBase
                  << ",\"ace_diff_a\":" << s.aceDiff << ",\"ace_diff_ci95_lo\":" << s.aceDiffLo
                  << ",\"ace_diff_ci95_hi\":" << s.aceDiffHi << ",\"card_diff_a\":" << s.cardDiff
                  << ",\"card_diff_ci95_lo\":" << s.cardDiffLo << ",\"card_diff_ci95_hi\":" << s.cardDiffHi << "}\n";
        return 0;
    }
    printArenaMatchReport(a.id, b.id, games, simsA, timeMs, threads, seedBase, s);
    return 0;
}

// ---- convert-v7: v6 weights -> v7 feature layout (PLAN_V7 P1a) ------------------------------------------------------
// ---- convert-shards-v7: carry a v6 holdout/replay directory into the v7 layout --------------------------------------
int runConvertShardsV7(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    if (!args.count("in") || !args.count("out")) {
        std::cerr << "Usage: checards convert-shards-v7 --in DIR --out DIR   (DIR or DIR/replay holds iter_*.bin shards)" << std::endl;
        return 1;
    }
    namespace fs = std::filesystem;
    fs::path in = args["in"];
    std::error_code ec;
    if (fs::is_directory(in / "replay", ec)) in /= "replay";
    const fs::path out = fs::path(args["out"]) / "replay";
    fs::create_directories(out, ec);
    int files = 0;
    long long examples = 0;
    std::vector<fs::path> shards;
    for (const auto& ent : fs::directory_iterator(in, ec))
        if (ent.is_regular_file() && ent.path().extension() == ".bin") shards.push_back(ent.path());
    std::sort(shards.begin(), shards.end());
    for (const auto& p : shards) {
        std::string bytes;
        if (!fsutil::readFile(p.string(), bytes)) { std::cerr << "ERROR: cannot read " << p << std::endl; return 1; }
        std::vector<TrainingExample> ex;
        if (!decodeShardLegacyV6(bytes, ex)) { std::cerr << "ERROR: " << p << " is not a valid v6 shard" << std::endl; return 1; }
        if (!fsutil::writeFileAtomic((out / p.filename()).string(), encodeShard(ex))) { std::cerr << "ERROR: cannot write " << (out / p.filename()) << std::endl; return 1; }
        files++;
        examples += static_cast<long long>(ex.size());
    }
    if (files == 0) { std::cerr << "ERROR: no .bin shards in " << in << std::endl; return 1; }
    std::cout << "converted " << files << " shard(s), " << examples << " example(s) to " << out << std::endl;
    return 0;
}

int runConvertV7(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    if (!args.count("in") || !args.count("out")) {
        std::cout << "Usage: checards convert-v7 --in V6_WEIGHTS --out V7_WEIGHTS   (v7 builds only: make v7)\n";
        return 1;
    }
    if (!kFeaturesV7) {
        std::cerr << "ERROR: this binary uses the v6 feature layout; build the v7 binary (make v7) to convert.\n";
        return 2;
    }
    std::mt19937 dummy(1);
    Network net(dummy);
    if (!net.loadConvertedFromV6(getStr(args, "in", ""))) {
        std::cerr << "ERROR: " << getStr(args, "in", "") << " is not a complete v6 (CHKNNUE1) weights file\n";
        return 1;
    }
    if (!net.save(getStr(args, "out", ""))) { std::cerr << "ERROR: cannot write " << getStr(args, "out", "") << "\n"; return 1; }
    std::cout << "converted " << getStr(args, "in", "") << " -> " << getStr(args, "out", "") << " (" << Network::archTag()
              << "; every new input has zero weight)\n";
    return 0;
}

// ---- fit-prior: behavioural belief prior from exported games (algo v2) ------------------------------------------
// For every turn start of the OBSERVER (the fitted player's opponent), counts the true rank of each of the fitted
// player's hidden cards by its public bucket (priorBucket). Prints counts and the likelihood-ratio table
// P(rank | bucket) / P(rank) as a C++ initializer for algo_bot.cpp's defaultFittedPrior().
int runFitPrior(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    if (!args.count("games") || !args.count("player")) {
        std::cout << "Usage: checards fit-prior --games A.jsonl[,B.jsonl...] --player NAME [--smoothing K] [--out FILE]\n"
                     "  NAME is the arena id of the player whose hidden cards are modelled (e.g. ts).\n"
                     "  --out FILE writes the table for the algo option priorPath=FILE (PLAN_V9 1.5).\n";
        return 1;
    }
    const std::string player = json::escape(getStr(args, "player", ""));
    const double smoothing = static_cast<double>(getFloat(args, "smoothing", 5.0f));
    std::vector<std::string> files;
    {
        std::stringstream ss(getStr(args, "games", ""));
        std::string f;
        while (std::getline(ss, f, ',')) if (!f.empty()) files.push_back(f);
    }
    double counts[kNumRankPlanes][kPriorBuckets] = {};
    int games = 0, skipped = 0;
    for (const std::string& path : files) {
        std::ifstream in(path);
        if (!in) { std::cerr << "ERROR: cannot read " << path << "\n"; return 1; }
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            GameRecord r;
            std::string err;
            if (!gameRecordFromJson(line, r, &err)) { skipped++; continue; }
            const bool aIsPlayer = r.meta["a"] == player;
            const bool bIsPlayer = r.meta["b"] == player;
            if (!aIsPlayer && !bIsPlayer) { skipped++; continue; }
            const bool aIsRed = r.meta["a_is_red"] == "true";
            const Faction fitted = (aIsPlayer == aIsRed) ? Faction::Red : Faction::Black;
            const Faction observer = otherFaction(fitted);
            bool ok = replayGameRecord(r, nullptr, &err, [&](const Board& b, const TurnContext& ctx, int) {
                if (ctx.mover != observer || ctx.movesRemaining != kMovesPerTurn) return;
                for (int x = 0; x < kBoardSize; x++)
                    for (int y = 0; y < kBoardSize; y++)
                        for (int i = 0; i < b.grid[x][y].count; i++) {
                            const Card& c = b.grid[x][y].cards[i];
                            if (c.owner != fitted || c.revealed) continue;
                            counts[rankPlaneIndex(c.rank)][priorBucket(c, x, y)] += 1.0;
                        }
            });
            if (!ok) { skipped++; std::cerr << "skipping a game: " << err << "\n"; continue; }
            games++;
        }
    }
    double rankTotal[kNumRankPlanes] = {}, bucketTotal[kPriorBuckets] = {}, total = 0.0;
    for (int r = 0; r < kNumRankPlanes; r++)
        for (int b = 0; b < kPriorBuckets; b++) { rankTotal[r] += counts[r][b]; bucketTotal[b] += counts[r][b]; total += counts[r][b]; }
    static const char* names[kNumRankPlanes] = {"Jkr", "A", "9", "10", "J", "Q", "K"};
    std::cout << "fit-prior: " << games << " games (" << skipped << " skipped), " << total
              << " hidden-card observations of " << player << "\n  counts  (buckets 0-5 never moved: depth x flank/centre; 6 moved; 7 spawned)\n";
    for (int r = 0; r < kNumRankPlanes; r++) {
        std::cout << "  " << std::setw(4) << names[r];
        for (int b = 0; b < kPriorBuckets; b++) std::cout << std::setw(8) << static_cast<long long>(counts[r][b]);
        std::cout << "\n";
    }
    std::cout << "  likelihood ratios P(rank|bucket)/P(rank), smoothing " << smoothing << ":\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "    static const double k[kNumRankPlanes][kPriorBuckets] = {\n";
    PriorTable fittedTable{};
    for (int r = 0; r < kNumRankPlanes; r++) {
        std::cout << "        {";
        const double pr = (rankTotal[r] + smoothing) / (total + smoothing * kNumRankPlanes);
        for (int b = 0; b < kPriorBuckets; b++) {
            const double prb = (counts[r][b] + smoothing * pr) / (bucketTotal[b] + smoothing);
            double lr = pr > 0.0 ? prb / pr : 1.0;
            if (r == 1 && b == 7) lr = 0.0; // a spawned card is never an ace (rule)
            fittedTable[static_cast<size_t>(r)][static_cast<size_t>(b)] = lr;
            std::cout << (b ? ", " : "") << lr;
        }
        std::cout << "}" << (r + 1 < kNumRankPlanes ? "," : "") << "  // " << names[r] << "\n";
    }
    std::cout << "    };\n";
    const std::string outPath = getStr(args, "out", "");
    if (!outPath.empty()) {
        std::ostringstream c;
        c << "fitted on " << games << " games of " << player << " from " << getStr(args, "games", "") << ", smoothing "
          << smoothing;
        if (!savePriorTable(outPath, fittedTable, c.str())) { std::cerr << "ERROR: cannot write " << outPath << "\n"; return 1; }
        std::cout << "  wrote " << outPath << " (use algo option priorPath=" << outPath << ")\n";
    }
    return 0;
}

// ---- heatmap: mobility/attack/defense maps from fair-fog games ---------------------------------------------------
struct HeatmapBucket {
    Heatmap sum;
    int decisions = 0;
};

void addHeatmap(HeatmapBucket& dst, const Heatmap& h) {
    for (size_t i = 0; i < kNumSquares; i++) {
        dst.sum.mobilityFrom[i] += h.mobilityFrom[i];
        dst.sum.mobilityTo[i] += h.mobilityTo[i];
        dst.sum.attack[i] += h.attack[i];
        dst.sum.defense[i] += h.defense[i];
        dst.sum.pressure[i] += h.pressure[i];
    }
    dst.decisions++;
}

Heatmap averagedHeatmap(const HeatmapBucket& b) {
    Heatmap h = b.sum;
    if (b.decisions > 0) h.scale(1.0 / static_cast<double>(b.decisions));
    h.worlds = b.decisions;
    return h;
}

// Wraps any GameActor and samples a heatmap from that actor's *own* belief at
// every decision. Because it reads BeliefState (never the true hidden cards),
// the recorded map is exactly what a fair-fog player could compute.
class RecordingActor : public GameActor {
public:
    std::unique_ptr<GameActor> inner;
    Faction side;
    int worlds;
    std::mt19937 rng;
    HeatmapBucket bucket;

    RecordingActor(std::unique_ptr<GameActor> in, Faction f, int worlds_, uint64_t seed)
        : inner(std::move(in)), side(f), worlds(std::max(1, worlds_)), rng(seed) {}

    Faction faction() const override { return side; }
    const BeliefState* beliefState() const override { return inner->beliefState(); }
    void performSetup(Board& board) override { inner->performSetup(board); }
    Action chooseAction(const Board& trueBoard, const TurnContext& ctx) override {
        if (const BeliefState* b = inner->beliefState()) {
            Heatmap h = computeHeatmap(trueBoard, *b, side, ctx, rng, worlds);
            addHeatmap(bucket, h);
        }
        return inner->chooseAction(trueBoard, ctx);
    }
    void observe(const Action& a, bool wasAttack, Faction mover, const Board& boardAfter,
                 const TurnContext& ctxAfter, const std::vector<CombatEvent>* events) override {
        inner->observe(a, wasAttack, mover, boardAfter, ctxAfter, events);
    }
    bool wantsTrainingData() const override { return inner->wantsTrainingData(); }
    void recordDecision(std::vector<TrainingExample>& out, const Board& trueBoard, const TurnContext& ctx) override {
        inner->recordDecision(out, trueBoard, ctx);
    }
};

void printHeatmapSummary(const std::string& label, const HeatmapBucket& b) {
    if (b.decisions == 0) {
        std::cout << "  " << label << ": no decisions recorded\n";
        return;
    }
    Heatmap h = averagedHeatmap(b);
    double from = 0, to = 0, atk = 0, def = 0, pres = 0;
    for (size_t i = 0; i < kNumSquares; i++) {
        from += h.mobilityFrom[i]; to += h.mobilityTo[i]; atk += h.attack[i];
        def += h.defense[i]; pres += h.pressure[i];
    }
    std::cout << std::fixed << std::setprecision(2) << "  " << label << ": " << b.decisions
              << " games, per-decision means: mobility-from " << from << ", mobility-to " << to << ", attack " << atk
              << ", defense " << def << ", pressure " << pres << "\n";
}

void printHeatmapUsage() {
    std::cout <<
        "Usage: checards heatmap --model PATH [options]\n"
        "  Plays fair-fog games and records mobility/attack/defense maps from each player's own belief at every\n"
        "  decision. Hidden cards are never read: every world is a belief.hpp determinization.\n"
        "    --model PATH       the network to record (required)\n"
        "    --opponent NAME    opponent: bot:positional (default) or bench:tactical-1 / bench:mcts-200\n"
        "    --games N          games (default 4; colours alternate, so both views are covered)\n"
        "    --sims N           search budget per move for both sides (default 200)\n"
        "    --threads N        parallel games (default: hardware concurrency)\n"
        "    --worlds N         determinizations per recorded decision (default 8; more = smoother)\n"
        "    --out DIR          write heatmap_a_red.csv etc.; without it the first map is printed\n"
        "    --seed N           base seed (default 1)\n"
        "    --json             print a compact aggregate summary\n";
}

int runHeatmap(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {"model", "opponent", "games", "sims", "threads", "worlds",
                                                "out", "seed", "json", "help"};
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << " (try: checards heatmap --help)\n"; return 1; }
    if (args.count("help")) { printHeatmapUsage(); return 0; }
    if (!args.count("model")) { printHeatmapUsage(); return 1; }

    const std::string modelPath = args["model"];
    const std::string opponent = getStr(args, "opponent", "bot:positional");
    const int games = std::max(1, getInt(args, "games", 4));
    const int sims = std::max(1, getInt(args, "sims", 200));
    const int threads = std::max(1, getInt(args, "threads", static_cast<int>(std::thread::hardware_concurrency())));
    const int worlds = std::max(1, getInt(args, "worlds", 8));
    const std::string outDir = getStr(args, "out", "");
    const uint64_t seedBase = static_cast<uint64_t>(std::stoull(getStr(args, "seed", "1")));
    const bool json = args.count("json") > 0;

    ArenaSide a;
    std::string err;
    if (!parseArenaSide(modelPath, a, err)) { std::cerr << "ERROR: --model: " << err << "\n"; return 1; }
    ArenaSide b;
    if (!parseArenaSide(opponent, b, err)) { std::cerr << "ERROR: --opponent: " << err << "\n"; return 1; }
    if (!a.spec.net) { std::cerr << "ERROR: --model must be a network file\n"; return 1; }

    SearchConfig cfg;
    cfg.numThreads = 1;
    cfg.simsBase = sims;
    cfg.simsHardCap = sims;
    cfg.dirichletEpsilon = 0.0;
    cfg.selectionTemperature = 0.0;
    cfg.recordViews = 0;
    cfg.stopEarlyIfMarginAbove = 2.0;

    // Four buckets keyed by (player, colour), because heatmap cells use
    // absolute board coordinates and Red/Black must not be averaged together.
    HeatmapBucket aRed, aBlack, bRed, bBlack;
    std::mutex bucketMutex;
    parallelFor(games, threads, nullptr, [&](int g, int /*worker*/) {
        const bool aIsRed = (g % 2 == 0);
        const uint64_t gseed = mixSeed(seedBase, 0xB5A5EED, static_cast<uint64_t>(g));
        std::mt19937 driver = makeRng(mixSeed(seedBase, 0xD817E, static_cast<uint64_t>(g / 2)));
        Faction aFaction = aIsRed ? Faction::Red : Faction::Black;
        Faction bFaction = otherFaction(aFaction);
        auto innerA = std::make_unique<AIActor>(aFaction, const_cast<Network*>(a.spec.net), cfg, mixSeed(seedBase, 1, gseed));
        std::unique_ptr<GameActor> innerB;
        if (!b.spec.benchmark.empty())
            innerB = std::make_unique<BenchmarkActor>(bFaction, b.spec.benchmark, mixSeed(seedBase, 2, gseed));
        else
            innerB = std::make_unique<BaselineActor>(bFaction, b.spec.personality, mixSeed(seedBase, 2, gseed));
        auto ra = std::make_unique<RecordingActor>(std::move(innerA), aFaction, worlds, mixSeed(seedBase, 3, gseed));
        auto rb = std::make_unique<RecordingActor>(std::move(innerB), bFaction, worlds, mixSeed(seedBase, 4, gseed));
        RecordingActor* pa = ra.get();
        RecordingActor* pb = rb.get();
        std::vector<TrainingExample> unused;
        if (aIsRed) playGame(*ra, *rb, driver, unused, 1500);
        else playGame(*rb, *ra, driver, unused, 1500);
        HeatmapBucket* bucketA = aIsRed ? &aRed : &aBlack;
        HeatmapBucket* bucketB = aIsRed ? &bBlack : &bRed;
        std::lock_guard<std::mutex> lock(bucketMutex);
        addHeatmap(*bucketA, averagedHeatmap(pa->bucket));
        addHeatmap(*bucketB, averagedHeatmap(pb->bucket));
    });

    // Each bucket holds one averaged map per game; dividing by the number of
    // games brings them back to the same units as a single decision.
    auto writeBucket = [&](const std::string& name, const HeatmapBucket& b, Faction side) {
        if (outDir.empty() || b.decisions == 0) return;
        Heatmap h = averagedHeatmap(b);
        fsutil::writeFileAtomic(outDir + "/" + name, heatmapCsv(h, side));
    };
    if (!outDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(outDir, ec);
        writeBucket("heatmap_a_red.csv", aRed, Faction::Red);
        writeBucket("heatmap_a_black.csv", aBlack, Faction::Black);
        writeBucket("heatmap_b_red.csv", bRed, Faction::Red);
        writeBucket("heatmap_b_black.csv", bBlack, Faction::Black);
    }

    if (json) {
        std::cout << "{\"model\":\"" << a.id << "\",\"opponent\":\"" << b.id << "\",\"games\":" << games
                  << ",\"worlds\":" << worlds << ",\"a_red_decisions\":" << aRed.decisions
                  << ",\"a_black_decisions\":" << aBlack.decisions << ",\"b_red_decisions\":" << bRed.decisions
                  << ",\"b_black_decisions\":" << bBlack.decisions << "}\n";
        return 0;
    }
    std::cout << "heatmap: " << a.id << " vs " << b.id << " (" << games << " games, " << worlds
              << " worlds/decision)\n";
    printHeatmapSummary("A as Red", aRed);
    printHeatmapSummary("A as Black", aBlack);
    printHeatmapSummary("B as Red", bRed);
    printHeatmapSummary("B as Black", bBlack);
    if (outDir.empty()) {
        const HeatmapBucket* pick = aRed.decisions ? &aRed : (aBlack.decisions ? &aBlack : nullptr);
        if (pick) std::cout << "\n" << heatmapCsv(averagedHeatmap(*pick), pick == &aRed ? Faction::Red : Faction::Black);
        else std::cout << "(no decisions recorded)\n";
    } else {
        std::cout << "  wrote " << outDir << "/heatmap_{a,b}_{red,black}.csv\n";
    }
    return 0;
}

int runPlay(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    std::string model = getStr(args, "model", "checards_model.bin");
    std::string humanSide = getStr(args, "human", "red");
    int threads = getInt(args, "threads", static_cast<int>(std::thread::hardware_concurrency()));
    int timeMs = getInt(args, "time-ms", 1500);

    Faction human = (humanSide == "black") ? Faction::Black : Faction::Red;
    Faction ai = otherFaction(human);

    std::mt19937 seedRng(std::random_device{}());
    Network net(seedRng);
    if (!net.load(model)) std::cout << "Could not load '" << model << "'; playing against a random-weight network\n";

    SearchConfig cfg;
    cfg.numThreads = std::max(1, threads);
    cfg.baseTimeMs = timeMs;
    cfg.hardCapMs = timeMs * 3;
    cfg.dirichletEpsilon = 0.0; // real play against a human: best judgment, not training-time exploration noise
    AIPlayer aiPlayer(ai, &net, cfg, std::random_device{}());

    Board board;
    std::cout << "\n=== CHECARDS: setup phase ===\n";
    std::cout << "You are " << (human == Faction::Red ? "RED" : "BLACK") << ".\n";

    // Human setup: place 2 aces then 5 drafted cards.
    std::vector<Card> humanDeck = AIPlayer::fullPersonalDeck(human);
    std::vector<Card> humanAces, humanPool;
    for (auto& c : humanDeck) (c.rank == RankVal::Ace ? humanAces : humanPool).push_back(c);

    auto placeHuman = [&](Card c) {
        Coordinate pos;
        do {
            std::cout << board.render(human);
            std::cout << "Place " << c.name() << " — enter x y (setup zone rows for you: "
                      << (human == Faction::Red ? "0-2" : "4-6") << "): ";
            int x, y;
            std::cin >> x >> y;
            if (!std::cin) { std::cout << "\nInput ended; exiting.\n"; std::exit(0); }
            pos = Coordinate{static_cast<int8_t>(x), static_cast<int8_t>(y)};
        } while (!legalSetupSquare(board, human, pos));
        Card placed = c;
        placed.isInitial = true;
        board.at(pos).push(placed);
    };

    auto readHumanDraftPick = [&](std::vector<Card>& pool) -> Card {
        while (true) {
            std::cout << "Enter rank(0=Jkr,1=A,9-13) suit(0=C,1=D,2=H,3=S) — from the pool above, not yet chosen: ";
            int r, s;
            std::cin >> r >> s;
            if (!std::cin) { std::cout << "\nInput ended; exiting.\n"; std::exit(0); }
            for (size_t i = 0; i < pool.size(); i++) {
                if (pool[i].rank == static_cast<Rank>(r) && pool[i].suit == static_cast<Suit>(s)) {
                    Card c = pool[i];
                    pool.erase(pool.begin() + i);
                    return c;
                }
            }
            std::cout << "That card isn't in your remaining pool. Try again.\n";
        }
    };

    if (human == Faction::Red) {
        for (auto& c : humanAces) placeHuman(c);
        std::cout << "Now choose 5 more cards from your remaining pool:\n";
        for (auto& c : humanPool) std::cout << "  " << c.name() << "\n";
        for (int i = 0; i < 5; i++) {
            std::cout << "Card " << i + 1 << "/5:\n";
            Card chosen = readHumanDraftPick(humanPool);
            placeHuman(chosen);
        }
        aiPlayer.performSetup(board);
    } else {
        aiPlayer.performSetup(board);
        for (auto& c : humanAces) placeHuman(c);
        std::cout << "Now choose 5 more cards from your remaining pool:\n";
        for (auto& c : humanPool) std::cout << "  " << c.name() << "\n";
        for (int i = 0; i < 5; i++) {
            std::cout << "Card " << i + 1 << "/5:\n";
            Card chosen = readHumanDraftPick(humanPool);
            placeHuman(chosen);
        }
    }
    board.drawPileSize[factionIndex(human)] = 6;
    board.recomputeAcesAlive();

    std::mt19937 driverRng(std::random_device{}());
    std::vector<Card> humanRealDeck;
    {
        std::vector<Card> full = AIPlayer::fullPersonalDeck(human);
        for (auto& c : full) {
            bool placed = false;
            int yStart = (human == Faction::Red) ? 0 : kBoardSize - kSetupBandRows;
            for (int y = yStart; y < yStart + kSetupBandRows && !placed; y++)
                for (int x = 0; x < kBoardSize && !placed; x++)
                    for (int i = 0; i < board.grid[x][y].count && !placed; i++) {
                        auto& bc = board.grid[x][y].cards[i];
                        if (bc.rank == c.rank && bc.suit == c.suit && bc.owner == human) placed = true;
                    }
            if (!placed) humanRealDeck.push_back(c);
        }
        std::shuffle(humanRealDeck.begin(), humanRealDeck.end(), driverRng);
    }

    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);

    while (board.endCondition == EndCondition::Ongoing) {
        std::cout << "\n" << board.render(human);
        std::cout << "Turn " << board.currentTurnNumber << " | " << (ctx.mover == Faction::Red ? "RED" : "BLACK")
                  << " to move | moves remaining: " << ctx.movesRemaining << "\n";

        Action action;
        if (ctx.mover == human) {
            auto legal = generateLegalActions(board, ctx);
            if (legal.empty()) { std::cout << "No legal actions; turn passes.\n"; }
            else {
                bool chosen = false;
                while (!chosen) {
                    std::cout << "Move (m) or spawn (s)? ";
                    char choice;
                    std::cin >> choice;
                    if (!std::cin) { std::cout << "\nInput ended; exiting.\n"; return 0; }

                    if (choice == 's') {
                        if (!spawnEligible(ctx) || board.drawPileSize[factionIndex(human)] <= 0) {
                            std::cout << "Spawning isn't available right now (only legal as your first action of a turn, "
                                          "and your deck isn't empty).\n";
                            continue;
                        }
                        std::cout << "Column (0-6): ";
                        int col;
                        std::cin >> col;
                        if (!std::cin) { std::cout << "\nInput ended; exiting.\n"; return 0; }
                        for (auto& a : legal) {
                            if (a.isSpawn && a.to.x == col) { action = a; chosen = true; break; }
                        }
                        if (!chosen) std::cout << "That column isn't a legal spawn target (must be empty).\n";
                    } else if (choice == 'm') {
                        Coordinate from = readCoord("From x y: ");
                        if (!std::cin) { std::cout << "\nInput ended; exiting.\n"; return 0; }
                        Coordinate to = readCoord("To x y (must be adjacent): ");
                        if (!std::cin) { std::cout << "\nInput ended; exiting.\n"; return 0; }
                        for (auto& a : legal) {
                            if (!a.isSpawn && a.from == from && a.to == to) { action = a; chosen = true; break; }
                        }
                        if (!chosen) {
                            std::cout << "That isn't a legal move right now (check ownership, adjacency, the stack "
                                          "cap, and that this card hasn't already attacked this turn).\n";
                        }
                    } else {
                        std::cout << "Please enter 'm' or 's'.\n";
                    }
                }
            }
        } else {
            std::cout << "AI is thinking...\n";
            action = aiPlayer.chooseTurnAction(board, ctx);
            std::cout << "AI plays: " << (action.isSpawn ? "spawn at column " + std::to_string(action.to.x)
                                                            : "move (" + std::to_string(action.from.x) + "," +
                                                                  std::to_string(action.from.y) + ")->(" +
                                                                  std::to_string(action.to.x) + "," +
                                                                  std::to_string(action.to.y) + ")")
                      << "\n";
        }

        Faction mover = ctx.mover;
        Rank spawnRank = RankVal::Joker;
        Suit spawnSuit = SuitVal::JokerSuit;
        if (action.isSpawn) {
            if (mover == human && !humanRealDeck.empty()) {
                spawnRank = humanRealDeck.back().rank;
                spawnSuit = humanRealDeck.back().suit;
                humanRealDeck.pop_back();
            } else if (mover == ai) {
                // The AI's own draw pile isn't materialized as a separate
                // shuffled vector here; sample uniformly from whatever
                // AIPlayer's belief says remains in its own (exactly known)
                // pool, which is equivalent and reuses existing machinery.
                auto& pool = aiPlayer.belief.decks[factionIndex(ai)];
                if (pool.total() > 0) {
                    int idx = pool.popRandomAceIndex(driverRng);
                    if (idx < 0) idx = pool.popRandomNonAceIndex(driverRng);
                    if (idx >= 0) cardFromLocalIndex(idx, ai, spawnRank, spawnSuit);
                }
            }
        }
        bool wasAttack = !action.isSpawn && board.at(action.to).hasFaction(otherFaction(mover));
        // applyAction() already decrements drawPileSize for a spawn; decrementing again here made the draw pile
        // shrink twice per spawn in this mode (it never affected selfplay/bench, whose playGame() resyncs it).
        ApplyOutcome outcome = applyAction(board, ctx, action, spawnRank, spawnSuit);
        board.totalPlies++;

        std::vector<CombatEvent> events;
        if (outcome.turnEnded) {
            events = resolveAllCombats(board, mover);
            for (auto& ev : events) {
                std::cout << "  Combat at (" << (int)ev.at.x << "," << (int)ev.at.y << "): "
                          << (ev.attackerDied ? "attacker destroyed  " : "attacker survives  ")
                          << (ev.defenderDied ? "defender destroyed" : "defender survives") << "\n";
            }
            if (!board.isTerminal()) {
                if (mover == Faction::Black) board.currentTurnNumber++;
                ctx.resetForNewTurn(otherFaction(mover));
            }
        }
        aiPlayer.observeExternalAction(action, wasAttack, mover, board, ctx, outcome.turnEnded ? &events : nullptr);
    }

    std::cout << "\n" << board.render(Faction::None);
    printResult(board.endCondition);
    return 0;
}

// Developer tool behind ts_bridge/test/wasm_conformance.mjs. Reads positions in the WEB APP's state schema (one JSON
// object per line, as produced by the app's WASM engine for a human player), rebuilds each one as a Board+TurnContext
// in THIS engine, and prints how this engine would serialize it for the TS bot. The conformance script then checks
// the two agree: same tiles, same fog-of-war masking, and — the important part — the same legal-move list in the same
// order, which is what proves this engine and the web app's engine play the same game.
int runTsReserialize() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json::Value v;
        std::string err;
        if (!json::parse(line, v, &err)) {
            std::cout << "{\"error\":" << json::escape("parse: " + err) << "}\n";
            continue;
        }
        auto faction = [](int i) { return i == 0 ? Faction::Red : Faction::Black; };
        Board board;
        const Faction viewer = faction(v.getInt("human"));
        TurnContext ctx;
        ctx.resetForNewTurn(faction(v.getInt("mover")));
        ctx.movesRemaining = v.getInt("movesRemaining", kMovesPerTurn);
        board.currentTurnNumber = v.getInt("turn", 1);
        board.inactivityPlies = v.getInt("inactivity", 0);
        if (const json::Value* d = v.find("draw")) {
            if (d->isArray() && d->size() == 2) { board.drawPileSize[0] = (*d)[0].asInt(); board.drawPileSize[1] = (*d)[1].asInt(); }
        }
        const json::Value* tiles = v.find("board");
        if (!tiles || !tiles->isArray() || tiles->size() != 49) {
            std::cout << "{\"error\":\"board must be an array of 49 tiles\"}\n";
            continue;
        }
        for (int idx = 0; idx < 49; idx++) {
            Coordinate at{static_cast<int8_t>(idx / 7), static_cast<int8_t>(idx % 7)};
            for (const auto& cj : (*tiles)[static_cast<size_t>(idx)].arr) {
                Faction owner = faction(cj.getInt("owner"));
                // Unidentified cards (the opponent's hidden ones) get a placeholder identity. The serializer must mask
                // them again, and nothing that gets compared depends on what they are.
                Rank rank = cj.has("rank") ? static_cast<Rank>(cj.getInt("rank")) : RankVal::Nine;
                Suit suit = cj.has("suit") ? static_cast<Suit>(cj.getInt("suit")) : suitsOf(owner)[0];
                Card c(rank, suit, owner, false);
                c.revealed = cj.getInt("revealed") != 0;
                board.at(at).push(c);
            }
        }
        // A card of the mover's that shares a square with enemy cards attacked earlier this turn (enemies cannot
        // move during the mover's turn), so it is frozen.
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++) {
                const Tile& t = board.grid[x][y];
                if (t.countOwner(ctx.mover) > 0 && t.countOwner(otherFaction(ctx.mover)) > 0)
                    for (int i = 0; i < t.count; i++)
                        if (t.cards[i].owner == ctx.mover) ctx.frozen[t.cards[i].localIndex()] = true;
            }
        std::cout << tsStateJson(board, ctx, viewer, generateLegalActions(board, ctx)) << "\n";
    }
    return 0;
}

} // namespace


// ---- train: the iteration-count-based, resumable loop (see trainer.hpp for the design) ---------------------------
std::atomic<bool> g_stopRequested{false};
extern "C" void onStopSignal(int) { g_stopRequested.store(true, std::memory_order_relaxed); }

double getDouble(const std::map<std::string, std::string>& a, const std::string& k, double def) {
    auto it = a.find(k);
    return it == a.end() ? def : std::stod(it->second);
}
long long getI64(const std::map<std::string, std::string>& a, const std::string& k, long long def) {
    auto it = a.find(k);
    return it == a.end() ? def : std::stoll(it->second);
}

void printTrainUsage() {
    std::cout <<
        "Usage: checards train --run-dir DIR --iterations N [options]\n"
        "  The work (one iteration = games-per-iter self-play games at sims simulations/move, then train-steps Adam steps,\n"
        "  then a gate against the champion pool). Nothing here is measured in seconds.\n"
        "    --iterations N          TOTAL iterations for the whole run, across all job segments (default 50)\n"
        "    --games-per-iter N      self-play games per iteration (default 64)\n"
        "    --sims N                search simulations per move (default 200)   [--sims-cap N] [--sim-dynamic]\n"
        "    --train-steps N         Adam steps per iteration (default 100)      [--batch-size N] [--lr-e5 N]\n"
        "    --train-shards N        gradient shards per minibatch (default 1; >1 = deterministic data-parallel)\n"
        "    --ema-decay X           gate/arena the EMA of learner weights (default 0 = off; e.g. 0.999)\n"
        "    --lr-cosine             cosine LR over the run (default constant)  [--lr-warmup-iters N] [--lr-min-factor X]\n"
        "    --loss-value X --loss-tactical X --loss-strategic X   head loss weights (default 1 / 1 / 0.7)\n"
        "    --loss-gate X --loss-material X --loss-territory X --loss-phase X   aux-head weights (default 0.1)\n"
        "    --replay-iters N        replay window, in iterations (default 8)    [--no-symmetry]\n"
        "    --baseline-pct P        percent of games vs training baseline bots (default 25)\n"
        "    --temperature X --temp-turns N   early-turn move sampling in self-play (default 1.0 for 6 turns; 0 = off)\n"
        "    --cpuct X  --dirichlet-alpha X  --dirichlet-eps X  [--no-fog-root-priors]\n"
        "    --belief-particles K   action-conditioned belief particle filter (default 0 = historical uniform belief)\n"
        "    --belief-temp T        opponent-policy softmax temperature for that filter (default 1.0; <1 sharpens)\n"
        "    --policy-prune-pct P   drop visit-policy entries below P% of max, then renormalise (default 0)\n"
        "    --playout-cap-cheap N --playout-cap-full N --playout-cap-full-pct P   cheap value-only searches (default off)\n"
        "  Learner lifecycle and data generation (P0/P2):\n"
        "    --generator MODE        champion (historical), learner (true self-play), mix (default champion), or seed\n"
        "    --generator-seed-model PATH   seed mode's frozen teacher (default: holdout seed or initial champion)\n"
        "    --generator-learner-pct P --generator-champion-pct P   Mix shares of self-play games (65 / 25)\n"
        "    --reset-champion-every-iter   S2: start each iteration from the champion\n"
        "    --reset-best-on-reject        S3: restore the best gate result after a rejection\n"
        "    --teacher-omniscient          P1.5: teacher searches with true hidden cards (student stays fogged)\n"
        "    --aux-final-targets           P2.4: train material/territory on the final position, not the current one\n"
        "    --views fog|concrete|both|all   training-data views (default both; all adds opponent value examples)\n"
        "    --value-search-mix X    blend realised outcome with search value for fog views (default 0.5; 0 = legacy)\n"
        "  Gating and the champion pool:\n"
        "    --no-gate               the candidate generates its own data; no champions\n"
        "    --gate-elo0 X --gate-elo1 X     SPRT hypotheses: promote when the candidate is >= elo1 better (default 0 / 50)\n"
        "    --gate-round-games N --gate-max-games N     SPRT is evaluated every N games; undecided at the cap (default 400) = not promoted\n"
        "    --gate-every N          gate once per N iterations (default 1); an equal candidate costs ~gate-max-games games to reject\n"
        "    --holdout-run DIR       frozen replay shards for the promotion guard (fail-closed if missing/corrupt)\n"
        "    --holdout-seed PATH     frozen reference model (default: the run's initial champion, c000000)\n"
        "    --holdout-max-examples N --holdout-shards N   deterministic holdout sample (default 20000 / all)\n"
        "    --holdout-eval-every N  write holdout.csv every N iterations (default 50; only with --holdout-run)\n"
        "    --holdout-top1-slack X  optional top-1 style veto (default -1 = off; holdout top-1 is NOT strength)\n"
        "    --holdout-ce-slack X    optional value-CE veto; negative = off (default -1; diagnostic only)\n"
        "    --canary-stop-drop X    optional legacy top-1 stop (default 0 = off)\n"
        "    --canary-stop-ce X      optional value-CE stop; 0 = off (default 0; direct play is the stop)\n"
        "    --seed-canary-games N   periodic direct-play games vs the frozen seed (default 200; 0 = off)\n"
        "    --seed-canary-min X     stop if that canary's lower 95% bound is below X (default 0.40)\n"
        "    --seed-canary-every N   run the direct-play canary every N iterations (default 25)\n"
        "    --view-telemetry-examples N   per-view canary rows in views.csv (default 2000; 0 = off)\n"
        "    --seed-arena-games N    paired non-inferiority games vs the seed on promotion (default 400)\n"
        "    --seed-arena-min X      required lower one-sided 95% bound (default 0.45)\n"
        "    --pool-recent N --pool-old N --pool-anchors N --veto-games N --veto-z X   non-regression opponents\n"
        "    --exam-bots a,b|none    baselines held out of ALL training and gating (default positional,aggressive)\n"
        "    --exam-every N --exam-games N\n"
        "  Diagnostics (telemetry only; do not change what is trained):\n"
        "    --snapshot-every N      save model/candidate_<iter>.bin every N iterations (default 5; 0 = off)\n"
        "    --arena-every N --arena-games N   direct candidate-vs-champion arena (default 10 / 200; 0 = off)\n"
        "  Execution:\n"
        "    --workers K             parallel games, one search thread each (default 1)\n"
        "    --seed N                run seed; everything random is derived from it (default 1)\n"
        "    --init-model PATH       start a FRESH run from these weights (e.g. a pretrain-ts checkpoint)\n"
        "    --deadline-epoch E      stop at an iteration boundary if the next one would not finish before E (unix seconds)\n"
        "    --segment-iters N       stop cleanly after N iterations in this process\n"
        "    --allow-config-change   continue a run whose work-defining settings differ from run_config.json\n"
        "    --quiet\n"
        "  TS engine in the curriculum (needs Node; one engine process per worker):\n"
        "    --ts-pct P [--ts-imitate] [--ts-imitate-keep-pct P] [--ts-smoothing-pct P] [--ts-bridge PATH] [--ts-node PATH]\n"
        "    [--ts-timeout-ms N] [--ts-fast]\n"
        "  PLAN_V7 search fixes (off by default; each is a work-defining change - start a fresh run):\n"
        "    --remap-hidden-moves   opponent tree moves replay with the card actually on the square in every world\n"
        "    --blind-opp-identity   subtree reuse ignores the true identity of the opponent's moved card\n"
        "    --leaf-fog-view        evaluate simulation leaves from the mover's own fog view (P1b)\n"
        "    --setup-first-mover    score candidate setups with Red (the real first mover) to move (D5)\n"
        "    --validate-root-reuse  discard a reused subtree whose root moves are not the real legal moves\n"
        "  Re-running the same command resumes automatically from DIR/state.json. Exit code 0 = finished or paused cleanly.\n";
}

int runTrain(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {
        "run-dir", "iterations", "games-per-iter", "sims", "sims-cap", "sim-dynamic", "train-steps", "train-shards", "batch-size", "lr-e5",
        "ema-decay", "lr-cosine", "lr-warmup-iters", "lr-min-factor",
        "loss-value", "loss-tactical", "loss-strategic", "loss-gate", "loss-material", "loss-territory", "loss-phase",
        "replay-iters", "no-symmetry", "baseline-pct", "temperature", "temp-turns", "max-plies", "cpuct", "dirichlet-alpha",
        "dirichlet-eps", "no-fog-root-priors", "no-gate", "gate-every", "gate-elo0", "gate-elo1", "gate-round-games", "gate-max-games", "pool-recent", "pool-old",
        "pool-anchors", "veto-games", "veto-z", "exam-bots", "exam-every", "exam-games", "workers", "seed", "init-model",
        "deadline-epoch", "segment-iters", "allow-config-change", "quiet", "help", "ts-pct", "ts-imitate", "ts-imitate-keep-pct",
        "ts-smoothing-pct", "ts-bridge", "ts-node", "ts-timeout-ms", "ts-fast",
        "holdout-run", "holdout-seed", "holdout-max-examples", "holdout-shards", "holdout-top1-slack", "holdout-ce-slack",
        "holdout-min-top1-delta", "holdout-max-ce-delta", "holdout-eval-every", "canary-stop-drop", "canary-stop-ce",
        "seed-canary-games", "seed-canary-min", "seed-canary-every",
        "view-telemetry-examples",
        "seed-arena-games", "seed-arena-min", "snapshot-every", "arena-every", "arena-games", "belief-particles",
        "belief-temp", "policy-prune-pct", "playout-cap-cheap", "playout-cap-full", "playout-cap-full-pct",
        "generator", "generator-learner-pct", "generator-champion-pct", "generator-seed-model",
        "reset-champion-every-iter", "reset-best-on-reject",
        "teacher-omniscient", "aux-final-targets", "views", "value-search-mix", "snapshot-every", "arena-every", "arena-games", "belief-particles",
        "belief-temp", "policy-prune-pct", "playout-cap-cheap", "playout-cap-full", "playout-cap-full-pct",
        "remap-hidden-moves", "blind-opp-identity", "leaf-fog-view", "setup-first-mover", "validate-root-reuse"};
    // A misspelt option on a 10-hour job must be an error, not a silently ignored default.
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << " (try: checards train --help)\n"; return 1; }
    if (args.count("help") || args.find("run-dir") == args.end()) { printTrainUsage(); return args.count("help") ? 0 : 1; }

    TrainConfig c;
    try {
        c.runDir = getStr(args, "run-dir", "");
        c.iterations = getInt(args, "iterations", c.iterations);
        c.gamesPerIter = getInt(args, "games-per-iter", c.gamesPerIter);
        c.simsPerMove = getInt(args, "sims", c.simsPerMove);
        c.simsHardCap = getInt(args, "sims-cap", c.simsHardCap);
        c.simsDynamic = args.count("sim-dynamic") > 0;
        c.trainSteps = getInt(args, "train-steps", c.trainSteps);
        c.trainShards = getInt(args, "train-shards", c.trainShards);
        c.lossValue = getFloat(args, "loss-value", c.lossValue);
        c.lossTactical = getFloat(args, "loss-tactical", c.lossTactical);
        c.lossStrategic = getFloat(args, "loss-strategic", c.lossStrategic);
        c.lossGate = getFloat(args, "loss-gate", c.lossGate);
        c.lossMaterial = getFloat(args, "loss-material", c.lossMaterial);
        c.lossTerritory = getFloat(args, "loss-territory", c.lossTerritory);
        c.lossPhase = getFloat(args, "loss-phase", c.lossPhase);
        c.batchSize = getInt(args, "batch-size", c.batchSize);
        c.learningRate = static_cast<float>(getDouble(args, "lr-e5", c.learningRate * 1e5) * 1e-5);
        c.emaDecay = getFloat(args, "ema-decay", c.emaDecay);
        if (c.emaDecay < 0.f || c.emaDecay >= 1.f) throw std::runtime_error("--ema-decay must be in [0, 1)");
        c.lrCosine = args.count("lr-cosine") > 0;
        c.lrWarmupIters = getInt(args, "lr-warmup-iters", c.lrWarmupIters);
        c.lrMinFactor = getFloat(args, "lr-min-factor", c.lrMinFactor);
        if (c.lrWarmupIters < 0) throw std::runtime_error("--lr-warmup-iters must be >= 0");
        if (c.lrMinFactor < 0.f || c.lrMinFactor > 1.f) throw std::runtime_error("--lr-min-factor must be in [0, 1]");
        c.replayIters = getInt(args, "replay-iters", c.replayIters);
        c.symmetry = args.count("no-symmetry") == 0;
        c.baselineFraction = getDouble(args, "baseline-pct", c.baselineFraction * 100.0) / 100.0;
        c.temperature = getDouble(args, "temperature", c.temperature);
        c.temperatureTurns = getInt(args, "temp-turns", c.temperatureTurns);
        c.maxPlies = getInt(args, "max-plies", c.maxPlies);
        c.search.cpuct = getDouble(args, "cpuct", c.search.cpuct);
        c.search.dirichletAlpha = getDouble(args, "dirichlet-alpha", c.search.dirichletAlpha);
        c.search.dirichletEpsilon = getDouble(args, "dirichlet-eps", c.search.dirichletEpsilon);
        c.search.fogRootPriors = args.count("no-fog-root-priors") == 0;
        c.search.beliefParticles = getInt(args, "belief-particles", c.search.beliefParticles);
        c.search.beliefTemperature = getDouble(args, "belief-temp", c.search.beliefTemperature);
        c.search.remapHiddenMoves = args.count("remap-hidden-moves") > 0;
        c.search.blindOpponentIdentity = args.count("blind-opp-identity") > 0;
        c.search.leafFogView = args.count("leaf-fog-view") > 0;
        c.search.setupFirstMover = args.count("setup-first-mover") > 0;
        c.search.validateRootReuse = args.count("validate-root-reuse") > 0;
        c.search.policyPruneFraction = static_cast<float>(getDouble(args, "policy-prune-pct", 0.0) / 100.0);
        c.search.playoutCapCheapSims = getInt(args, "playout-cap-cheap", c.search.playoutCapCheapSims);
        c.search.playoutCapFullSims = getInt(args, "playout-cap-full", c.search.playoutCapFullSims);
        c.search.playoutCapFullFraction = getDouble(args, "playout-cap-full-pct", c.search.playoutCapFullFraction * 100.0) / 100.0;
        const std::string gen = getStr(args, "generator", "champion");
        if (gen == "champion") c.generatorMode = TrainConfig::GeneratorMode::Champion;
        else if (gen == "learner") c.generatorMode = TrainConfig::GeneratorMode::Learner;
        else if (gen == "mix") c.generatorMode = TrainConfig::GeneratorMode::Mix;
        else if (gen == "seed") c.generatorMode = TrainConfig::GeneratorMode::Seed;
        else throw std::runtime_error("--generator must be champion, learner, mix, or seed");
        c.generatorLearnerShare = getDouble(args, "generator-learner-pct", c.generatorLearnerShare * 100.0) / 100.0;
        c.generatorChampionShare = getDouble(args, "generator-champion-pct", c.generatorChampionShare * 100.0) / 100.0;
        c.generatorSeedModel = getStr(args, "generator-seed-model", "");
        c.resetToChampionEveryIter = args.count("reset-champion-every-iter") > 0;
        c.resetToBestOnReject = args.count("reset-best-on-reject") > 0;
        c.teacherOmniscient = args.count("teacher-omniscient") > 0;
        c.auxFinalTargets = args.count("aux-final-targets") > 0;
        const std::string views = getStr(args, "views", "both");
        if (views == "fog") c.trainingViews = SearchConfig::kRecordFogView;
        else if (views == "concrete") c.trainingViews = SearchConfig::kRecordConcreteView;
        else if (views == "both") c.trainingViews = SearchConfig::kRecordFogView | SearchConfig::kRecordConcreteView;
        else if (views == "all") c.trainingViews = SearchConfig::kRecordFogView | SearchConfig::kRecordConcreteView |
                                                    SearchConfig::kRecordOpponentView;
        else throw std::runtime_error("--views must be fog, concrete, both, or all");
        c.valueSearchMix = getFloat(args, "value-search-mix", c.valueSearchMix);
        c.snapshotEvery = getInt(args, "snapshot-every", c.snapshotEvery);
        c.directArenaEvery = getInt(args, "arena-every", c.directArenaEvery);
        c.directArenaGames = getInt(args, "arena-games", c.directArenaGames);
        c.gate = args.count("no-gate") == 0;
        c.sprt.elo0 = getDouble(args, "gate-elo0", c.sprt.elo0);
        c.sprt.elo1 = getDouble(args, "gate-elo1", c.sprt.elo1);
        c.gateEvery = getInt(args, "gate-every", c.gateEvery);
        c.gateRoundGames = getInt(args, "gate-round-games", c.gateRoundGames);
        c.gateMaxGames = getInt(args, "gate-max-games", c.gateMaxGames);
        c.holdoutRunDir = getStr(args, "holdout-run", "");
        c.holdoutSeedModel = getStr(args, "holdout-seed", "");
        c.holdoutMaxExamples = getInt(args, "holdout-max-examples", c.holdoutMaxExamples);
        c.holdoutShards = getInt(args, "holdout-shards", c.holdoutShards);
        // PLAN_V5 names (--holdout-min-top1-delta / --holdout-max-ce-delta)
        // and the shorter original names are both accepted; the value passed
        // is the *slack* magnitude in both spellings.
        if (args.count("holdout-min-top1-delta"))
            c.holdoutMinTop1Delta = -std::abs(getDouble(args, "holdout-min-top1-delta", 0.015));
        else
            c.holdoutMinTop1Delta = -std::abs(getDouble(args, "holdout-top1-slack", -c.holdoutMinTop1Delta));
        if (args.count("holdout-max-ce-delta"))
            c.holdoutMaxValueCeDelta = getDouble(args, "holdout-max-ce-delta", c.holdoutMaxValueCeDelta);
        else if (args.count("holdout-ce-slack"))
            c.holdoutMaxValueCeDelta = getDouble(args, "holdout-ce-slack", c.holdoutMaxValueCeDelta);
        // Negative values are intentional: they disable the holdout CE veto.
        c.holdoutEvalEvery = getInt(args, "holdout-eval-every", c.holdoutEvalEvery);
        c.canaryStopDrop = std::abs(getDouble(args, "canary-stop-drop", c.canaryStopDrop));
        c.canaryStopCeDelta = std::max(0.0, getDouble(args, "canary-stop-ce", c.canaryStopCeDelta));
        c.seedCanaryGames = getInt(args, "seed-canary-games", c.seedCanaryGames);
        c.seedCanaryMinScore = getDouble(args, "seed-canary-min", c.seedCanaryMinScore);
        c.seedCanaryEvery = getInt(args, "seed-canary-every", c.seedCanaryEvery);
        c.viewTelemetryExamples = getInt(args, "view-telemetry-examples", c.viewTelemetryExamples);
        c.seedArenaGames = getInt(args, "seed-arena-games", c.seedArenaGames);
        c.seedArenaMinScore = getDouble(args, "seed-arena-min", c.seedArenaMinScore);
        c.poolRecent = getInt(args, "pool-recent", c.poolRecent);
        c.poolOld = getInt(args, "pool-old", c.poolOld);
        c.poolAnchors = getInt(args, "pool-anchors", c.poolAnchors);
        c.vetoGames = getInt(args, "veto-games", c.vetoGames);
        c.vetoZ = getDouble(args, "veto-z", c.vetoZ);
        if (args.count("exam-bots")) {
            c.examBots.clear();
            std::string list = args["exam-bots"], item;
            std::istringstream ss(list);
            while (std::getline(ss, item, ',')) if (!item.empty() && item != "none") c.examBots.push_back(item);
        }
        c.examEvery = getInt(args, "exam-every", c.examEvery);
        c.examGames = getInt(args, "exam-games", c.examGames);
        c.workers = getInt(args, "workers", c.workers);
        c.seed = static_cast<uint64_t>(getI64(args, "seed", static_cast<long long>(c.seed)));
        c.initModel = getStr(args, "init-model", "");
        c.deadlineEpoch = getI64(args, "deadline-epoch", 0);
        c.segmentIters = getInt(args, "segment-iters", 0);
        c.allowConfigChange = args.count("allow-config-change") > 0;
        c.quiet = args.count("quiet") > 0;
        c.tsOpponentFraction = getDouble(args, "ts-pct", 0.0) / 100.0;
        c.tsImitate = args.count("ts-imitate") > 0;
        c.tsImitationKeepFraction = getDouble(args, "ts-imitate-keep-pct", 100.0) / 100.0;
        c.tsLabelSmoothing = static_cast<float>(getDouble(args, "ts-smoothing-pct", 10.0) / 100.0);
        if (c.tsOpponentFraction > 0.0) c.tsBridge = parseTsBridgeConfig(args, argv[0]);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: bad option value (" << e.what() << ")\n";
        return 1;
    }

    // SIGTERM is what SLURM sends at the time limit (and on scancel); SIGUSR1 is for `--signal=USR1@...`. The
    // trainer stops at the next ply and discards the in-flight iteration; the commit protocol makes even a
    // SIGKILL safe, so this only avoids wasted work.
    std::signal(SIGINT, onStopSignal);
    std::signal(SIGTERM, onStopSignal);
#ifdef SIGUSR1
    std::signal(SIGUSR1, onStopSignal);
#endif

    Trainer trainer(c);
    trainer.cancelFlag = &g_stopRequested;
    int rc = trainer.run();
    if (rc != 0) std::cerr << "ERROR: " << trainer.lastError() << "\n";
    return rc;
}

// ---- eval: per-head diagnostic on replay shards, split by input view and turn ---------------------------------
struct EvalAccum {
    long long nValue = 0, nPolicy = 0, nGate = 0, top1 = 0;
    double valueCE = 0.0, valueBrier = 0.0;
    double strategicCE = 0.0, tacticalCE = 0.0, gateCE = 0.0;
};

void addEvalExample(EvalAccum& a, const Network& net, const TrainingExample& ex) {
    Network::Output out = net.forward(ex.sparse, ex.global);

    float wsum = ex.wdlTarget[0] + ex.wdlTarget[1] + ex.wdlTarget[2];
    if (wsum > 0.f) {
        for (int k = 0; k < 3; k++) {
            const auto u = static_cast<size_t>(k);
            a.valueCE -= ex.wdlTarget[u] * std::log(std::max(1e-9f, out.wdl[u]));
            const double d = static_cast<double>(out.wdl[u] - ex.wdlTarget[u]);
            a.valueBrier += d * d;
        }
        a.nValue++;
    }

    float psum = 0.f;
    for (float v : ex.strategicPolicy) psum += v;
    if (psum > 0.f) {
        auto strat = softmaxArr(out.strategicLogits);
        auto tact = softmaxArr(out.tacticalLogits);
        int bestT = -1, bestP = -1;
        for (int i = 0; i < kNumAtomicActions; i++) {
            const auto u = static_cast<size_t>(i);
            if (ex.strategicPolicy[u] > 0.f) {
                a.strategicCE -= ex.strategicPolicy[u] * std::log(std::max(1e-9f, strat[u]));
                if (bestT < 0 || ex.strategicPolicy[u] > ex.strategicPolicy[static_cast<size_t>(bestT)]) bestT = i;
                if (bestP < 0 || strat[u] > strat[static_cast<size_t>(bestP)]) bestP = i;
            }
            if (ex.tacticalPolicy[u] > 0.f)
                a.tacticalCE -= ex.tacticalPolicy[u] * std::log(std::max(1e-9f, tact[u]));
        }
        if (bestT >= 0 && bestT == bestP) a.top1++;
        a.nPolicy++;
    }

    if (ex.gateTarget >= 0.f && ex.gateTarget <= 1.f) {
        const double p = std::max(1e-9f, std::min(1.f - 1e-9f, out.tacticalityGate));
        const double t = ex.gateTarget;
        a.gateCE -= t * std::log(p) + (1.0 - t) * std::log(1.0 - p);
        a.nGate++;
    }
}

std::string evalModeName(uint8_t mode) { return mode ? "concrete" : "fog"; }
std::string evalTurnName(uint8_t turn) { return turn ? "opponent" : "own"; }

void printEvalRow(const std::string& label, const EvalAccum& a) {
    auto avg = [](double sum, long long n) { return n > 0 ? sum / static_cast<double>(n) : 0.0; };
    std::cout << std::left << std::setw(22) << label << std::right
              << std::setw(8) << a.nValue
              << std::setw(12) << std::fixed << std::setprecision(4) << avg(a.valueCE, a.nValue)
              << std::setw(12) << avg(a.valueBrier, a.nValue)
              << std::setw(8) << a.nPolicy
              << std::setw(12) << avg(a.strategicCE, a.nPolicy)
              << std::setw(10) << avg(static_cast<double>(a.top1), a.nPolicy)
              << std::setw(12) << avg(a.tacticalCE, a.nPolicy)
              << std::setw(8) << a.nGate
              << std::setw(12) << avg(a.gateCE, a.nGate) << "\n";
}

void printEvalUsage() {
    std::cout <<
        "Usage: checards eval [--model PATH] [--run-dir DIR] [--shards N] [--max-examples N]\n"
        "  Reports value/policy/gate loss on replay shards, split by input mode\n"
        "  (fog vs concrete) and turn (own vs opponent). This is the P0.1\n"
        "  diagnostic for the fixed-teacher collapse.\n"
        "    --model PATH       network checkpoint (default: DIR/model/champion.bin,\n"
        "                       falling back to DIR/model/candidate.bin)\n"
        "    --run-dir DIR      directory containing replay/iter_*.bin (default .)\n"
        "    --shards N         use the newest N shards (default 8; 0 = all)\n"
        "    --max-examples N   cap examples evaluated (default 20000)\n";
}

int runEval(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {"model", "run-dir", "shards", "max-examples", "help"};
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << "\n"; return 1; }
    if (args.count("help")) { printEvalUsage(); return 0; }

    const std::string runDir = getStr(args, "run-dir", ".");
    std::string model = getStr(args, "model", "");
    if (model.empty()) {
        const std::string champ = runDir + "/model/champion.bin";
        const std::string cand = runDir + "/model/candidate.bin";
        if (std::filesystem::exists(champ)) model = champ;
        else if (std::filesystem::exists(cand)) model = cand;
        else { std::cerr << "ERROR: no --model given and neither " << champ << " nor " << cand << " exists\n"; return 1; }
    }

    std::mt19937 dummy(1);
    Network net(dummy);
    if (!net.load(model)) { std::cerr << "ERROR: cannot load model '" << model << "'\n"; return 1; }

    namespace fs = std::filesystem;
    const std::string replayDir = runDir + "/replay";
    std::vector<fs::path> shards;
    std::error_code ec;
    if (fs::is_directory(replayDir, ec)) {
        for (const auto& ent : fs::directory_iterator(replayDir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string n = ent.path().filename().string();
            if (n.rfind("iter_", 0) == 0 && n.size() > 4 && n.substr(n.size() - 4) == ".bin") shards.push_back(ent.path());
        }
    }
    std::sort(shards.begin(), shards.end());
    const int want = std::max(0, getInt(args, "shards", 8));
    if (want > 0 && shards.size() > static_cast<size_t>(want))
        shards.erase(shards.begin(), shards.end() - static_cast<long>(want));
    if (shards.empty()) { std::cerr << "ERROR: no replay shards in '" << replayDir << "'\n"; return 1; }

    const long long cap = std::max<long long>(1, getI64(args, "max-examples", 20000));
    std::map<std::pair<int, int>, EvalAccum> groups;
    EvalAccum all;
    long long seen = 0;
    for (const auto& path : shards) {
        std::string bytes;
        if (!fsutil::readFile(path.string(), bytes)) { std::cerr << "ERROR: cannot read " << path << "\n"; return 1; }
        std::vector<TrainingExample> ex;
        if (!decodeShard(bytes, ex)) { std::cerr << "ERROR: corrupt shard " << path << "\n"; return 1; }
        for (const auto& e : ex) {
            if (seen >= cap) break;
            addEvalExample(all, net, e);
            addEvalExample(groups[{static_cast<int>(e.inputMode), static_cast<int>(e.turnView)}], net, e);
            seen++;
        }
        if (seen >= cap) break;
    }

    std::cout << "model: " << model << "\n"
              << "shards: " << shards.size() << ", examples: " << seen << "\n";
    std::cout << std::left << std::setw(22) << "group" << std::right
              << std::setw(8) << "n_val" << std::setw(12) << "val_ce" << std::setw(12) << "val_brier"
              << std::setw(8) << "n_pol" << std::setw(12) << "strat_ce" << std::setw(10) << "top1"
              << std::setw(12) << "tact_ce" << std::setw(8) << "n_gate" << std::setw(12) << "gate_ce" << "\n";
    printEvalRow("all", all);
    for (const auto& kv : groups) {
        const std::string label = evalModeName(static_cast<uint8_t>(kv.first.first)) + "/" +
                                  evalTurnName(static_cast<uint8_t>(kv.first.second));
        printEvalRow(label, kv.second);
    }
    return 0;
}

// ---- belief: P1.1/P1.2 diagnostic ------------------------------------------------------------
// Runs ordinary fogged self-play games and reports the filter's top-k coverage of the
// *actually hidden* opponent cards, alongside uniform-belief baselines and particle ESS.
// This is a measurement tool only: it never writes replay data and never trains.
int runBelief(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {"model", "games", "threads", "time-ms", "seed",
                                                "belief-particles", "belief-temp", "particles", "max-plies", "help"};
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << "\n"; return 1; }
    if (args.count("help")) {
        std::cout << "Usage: checards belief [--model PATH] [--games N] [--threads T] [--time-ms MS]\n"
                     "                       [--seed N] [--belief-particles K] [--belief-temp T] [--max-plies N]\n"
                     "  Runs fogged self-play and reports P1.1 identity top-k coverage and P1.2 ESS.\n";
        return 0;
    }

    const int games = std::max(1, getInt(args, "games", 20));
    const int threads = std::max(1, getInt(args, "threads", 1));
    const int timeMs = std::max(1, getInt(args, "time-ms", 100));
    const int maxPlies = std::max(10, getInt(args, "max-plies", 1500));
    const int particles = std::max(0, getInt(args, "belief-particles", getInt(args, "particles", 32)));
    uint64_t seed = static_cast<uint64_t>(getI64(args, "seed", 1));

    std::mt19937 netRng(static_cast<uint32_t>(seed ^ 0x5EED1234u));
    Network net(netRng);
    std::string model = getStr(args, "model", "");
    if (!model.empty() && !net.load(model)) {
        std::cerr << "ERROR: cannot load model '" << model << "'\n";
        return 1;
    }

    SearchConfig cfg;
    cfg.numThreads = threads;
    cfg.baseTimeMs = timeMs;
    cfg.hardCapMs = timeMs * 3;
    cfg.beliefParticles = particles;
    cfg.beliefTemperature = getDouble(args, "belief-temp", cfg.beliefTemperature);
    cfg.recordViews = 0; // no training-data recording in this diagnostic
    cfg.dirichletEpsilon = 0.0;
    cfg.selectionTemperature = 0.0;

    BeliefFilterStats total;
    for (int g = 0; g < games; g++) {
        std::mt19937 driver(static_cast<uint32_t>(seed + 0x9E3779B9u * static_cast<uint64_t>(g + 1)));
        std::vector<TrainingExample> dummy;
        AIActor red(Faction::Red, &net, cfg, seed + 2ull * static_cast<uint64_t>(g) + 1ull);
        AIActor black(Faction::Black, &net, cfg, seed + 2ull * static_cast<uint64_t>(g) + 2ull);
        playGame(red, black, driver, dummy, maxPlies);
        for (const BeliefFilterStats* s : {&red.player.beliefFilter.stats, &black.player.beliefFilter.stats}) {
            total.updates += s->updates;
            total.cardsScored += s->cardsScored;
            total.top1 += s->top1;
            total.top3 += s->top3;
            total.top5 += s->top5;
            total.uniformTop1 += s->uniformTop1;
            total.uniformTop3 += s->uniformTop3;
            total.uniformTop5 += s->uniformTop5;
            total.essSum += s->essSum;
            total.entropySum += s->entropySum;
        }
    }

    std::cout << "belief probe: games=" << games << " particles=" << particles << " seed=" << seed << "\n";
    if (total.cardsScored == 0) {
        std::cout << "no hidden-card observations (particles must be > 0)\n";
        return 0;
    }
    std::cout << std::fixed << std::setprecision(4)
              << "updates=" << total.updates << " hidden_cards=" << total.cardsScored << "\n"
              << "top1=" << total.top1Rate() << " (uniform " << total.uniformTop1Rate() << ")\n"
              << "top3=" << total.top3Rate() << " (uniform " << total.uniformTop3Rate() << ")\n"
              << "top5=" << total.top5Rate() << " (uniform " << total.uniformTop5Rate() << ")\n"
              << "top3_lift=" << (total.uniformTop3Rate() > 0.0 ? total.top3Rate() / total.uniformTop3Rate() : 0.0)
              << " ess_fraction=" << (particles > 0 ? total.meanEss() / particles : 0.0)
              << " mean_entropy_bits=" << total.meanEntropy() << "\n";
    return 0;
}

// ---- play-server: one human-vs-bot game at a time over JSON lines (stdin -> stdout) -------------------------------
// The game runs in the REAL driver (playGame) on a worker thread; a HumanActor blocks inside chooseAction until the
// page sends a move. So the rules are exactly the ones used in training and evaluation, the opponent is any arena
// player (TS engine, algo bot, network with the search fixes), and the finished game is a full-information
// GameRecord. The page only ever receives the human's information set (obfuscate()), plus the true board once over.
struct PlaySrv {
    std::mutex mu;
    std::condition_variable cv;
    Faction human = Faction::Red;
    bool awaiting = false, hasPending = false, done = false;
    Action pending;
    Board view;
    TurnContext ctx;
    std::vector<Action> legal;
    std::vector<std::string> events;
    std::array<std::vector<std::string>, 2> dead;
    EndCondition end = EndCondition::Ongoing;
    Board finalBoard;
    GameRecord record;
    bool haveRecord = false;
    std::string error, oppId;
    std::vector<std::pair<Card, Coordinate>> setup;
    std::thread th;
    std::atomic<bool> cancel{false};
};

class PlayHumanActor : public GameActor {
public:
    explicit PlayHumanActor(PlaySrv& s) : S(s) {}
    Faction faction() const override { return S.human; }
    void performSetup(Board& board) override {
        for (const auto& pc : S.setup) {
            Card c = pc.first;
            c.isInitial = true;
            board.at(pc.second).push(c);
        }
    }
    Action chooseAction(const Board& trueBoard, const TurnContext& ctx) override {
        std::unique_lock<std::mutex> lk(S.mu);
        S.view = obfuscate(trueBoard, S.human);
        S.ctx = ctx;
        S.legal = generateLegalActions(trueBoard, ctx);
        S.awaiting = true;
        S.cv.notify_all();
        S.cv.wait(lk, [&] { return S.hasPending || S.cancel.load(); });
        S.awaiting = false;
        if (!S.hasPending) return S.legal.empty() ? Action{} : S.legal.front(); // cancelled: playGame stops next loop
        S.hasPending = false;
        return S.pending;
    }
    void observe(const Action& a, bool wasAttack, Faction mover, const Board& after, const TurnContext& ctxAfter,
                 const std::vector<CombatEvent>* evs) override {
        std::lock_guard<std::mutex> lk(S.mu);
        std::ostringstream o;
        const int m = factionIndex(mover);
        if (a.isSpawn) {
            o << "{\"t\":\"spawn\",\"m\":" << m << ",\"col\":" << static_cast<int>(a.to.x) << "}";
        } else {
            o << "{\"t\":\"move\",\"m\":" << m << ",\"f\":[" << static_cast<int>(a.from.x) << "," << static_cast<int>(a.from.y)
              << "],\"to\":[" << static_cast<int>(a.to.x) << "," << static_cast<int>(a.to.y) << "]";
            if (mover == S.human) o << ",\"c\":" << json::escape(Card(a.cardRank, a.cardSuit, mover).name());
            o << ",\"atk\":" << (wasAttack ? "true" : "false") << "}";
        }
        S.events.push_back(o.str());
        if (evs) {
            for (const CombatEvent& ev : *evs) {
                std::ostringstream c;
                c << "{\"t\":\"combat\",\"at\":[" << static_cast<int>(ev.at.x) << "," << static_cast<int>(ev.at.y)
                  << "],\"att\":" << factionIndex(ev.attacker) << ",\"attCards\":[";
                for (size_t i = 0; i < ev.attackerCards.size(); i++) c << (i ? "," : "") << json::escape(ev.attackerCards[i].name());
                c << "],\"defCards\":[";
                for (size_t i = 0; i < ev.defenderCards.size(); i++) c << (i ? "," : "") << json::escape(ev.defenderCards[i].name());
                c << "],\"attDied\":" << (ev.attackerDied ? "true" : "false") << ",\"defDied\":" << (ev.defenderDied ? "true" : "false") << "}";
                S.events.push_back(c.str());
                if (ev.attackerDied) for (const Card& k : ev.attackerCards) S.dead[factionIndex(ev.attacker)].push_back(k.name());
                if (ev.defenderDied) for (const Card& k : ev.defenderCards) S.dead[factionIndex(ev.defender)].push_back(k.name());
            }
        }
        S.view = obfuscate(after, S.human);
        S.ctx = ctxAfter;
        S.cv.notify_all();
    }
    bool wantsTrainingData() const override { return false; }
    void recordDecision(std::vector<TrainingExample>&, const Board&, const TurnContext&) override {}
private:
    PlaySrv& S;
};

static std::string playBoardJson(const Board& b, Faction human, bool revealAll) {
    std::ostringstream o;
    o << "[";
    bool first = true;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            if (t.count == 0) continue;
            o << (first ? "" : ",") << "{\"x\":" << x << ",\"y\":" << y << ",\"c\":[";
            first = false;
            for (int i = 0; i < t.count; i++) {
                const Card& c = t.cards[i];
                const bool known = revealAll || c.owner == human || c.revealed;
                o << (i ? "," : "") << "{\"o\":" << factionIndex(c.owner) << ",\"r\":" << (c.revealed ? 1 : 0);
                if (known) o << ",\"n\":" << json::escape(c.name());
                o << "}";
            }
            o << "]}";
        }
    o << "]";
    return o.str();
}

// Caller holds S.mu.
static std::string playViewJson(PlaySrv& S, size_t since) {
    std::ostringstream o;
    const bool started = S.view.totalPlies >= 0 && (S.awaiting || S.done || !S.events.empty() || S.view.drawPileSize[0] >= 0);
    (void)started;
    o << "{\"ok\":true,\"human\":" << factionIndex(S.human) << ",\"awaiting\":" << (S.awaiting ? "true" : "false")
      << ",\"done\":" << (S.done ? "true" : "false") << ",\"mover\":" << factionIndex(S.ctx.mover)
      << ",\"moves\":" << S.ctx.movesRemaining << ",\"turn\":" << S.view.currentTurnNumber
      << ",\"draw\":[" << S.view.drawPileSize[0] << "," << S.view.drawPileSize[1] << "]"
      << ",\"inact\":" << S.view.inactivityPlies << ",\"inactMax\":" << S.view.effectiveInactivityThreshold()
      << ",\"opp\":" << json::escape(S.oppId) << ",\"board\":" << playBoardJson(S.view, S.human, false)
      << ",\"dead\":[";
    for (int f = 0; f < 2; f++) {
        o << (f ? "," : "") << "[";
        for (size_t i = 0; i < S.dead[f].size(); i++) o << (i ? "," : "") << json::escape(S.dead[f][i]);
        o << "]";
    }
    o << "],\"legal\":[";
    if (S.awaiting) {
        for (size_t i = 0; i < S.legal.size(); i++) {
            const Action& a = S.legal[i];
            o << (i ? "," : "");
            if (a.isSpawn) o << "{\"s\":1,\"col\":" << static_cast<int>(a.to.x) << "}";
            else
                o << "{\"f\":[" << static_cast<int>(a.from.x) << "," << static_cast<int>(a.from.y) << "],\"t\":["
                  << static_cast<int>(a.to.x) << "," << static_cast<int>(a.to.y) << "],\"c\":"
                  << json::escape(Card(a.cardRank, a.cardSuit, S.human).name()) << "}";
        }
    }
    o << "],\"nev\":" << S.events.size() << ",\"events\":[";
    for (size_t i = since; i < S.events.size(); i++) o << (i > since ? "," : "") << S.events[i];
    o << "]";
    if (S.done) {
        o << ",\"end\":" << json::escape(endConditionName(S.end)) << ",\"final\":" << playBoardJson(S.finalBoard, S.human, true);
        if (!S.error.empty()) o << ",\"error\":" << json::escape(S.error);
    }
    o << "}";
    return o.str();
}

static std::string playErr(const std::string& m) { return "{\"ok\":false,\"error\":" + json::escape(m) + "}"; }

int runPlayServer(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {"opponents", "sims", "threads", "time-ms", "fixes", "save", "ts-bridge",
                                                "ts-node", "ts-timeout-ms", "ts-fast", "help"};
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << "\n"; return 1; }
    if (args.count("help")) {
        std::cout << "Usage: checards play-server [--opponents 'Label=spec|Label=spec'] [--sims N] [--threads T] [--fixes 0|1]\n"
                     "       [--save games.jsonl] [--ts-bridge PATH] [--ts-node PATH]\n"
                     "  JSON lines on stdin, one JSON reply per line on stdout. Normally started by tools/play_server.py.\n"
                     "  spec: ts | algo[:k=v,...] | a network .bin path | bench:tactical-1 ...\n";
        return 0;
    }
    const TsBridgeConfig tsCfg = parseTsBridgeConfig(args, argv[0]);
    std::vector<std::pair<std::string, std::string>> opponents;
    {
        std::stringstream ss(getStr(args, "opponents", "TS engine=ts|Algo bot v2=algo:hiddenAceTarget=1,loneAce=60,aceGuard=15,prior=1"));
        std::string item;
        while (std::getline(ss, item, '|')) {
            const size_t eq = item.find('=');
            if (eq == std::string::npos) continue;
            opponents.push_back({item.substr(0, eq), item.substr(eq + 1)});
        }
    }
    SearchConfig scfg;
    scfg.numThreads = std::max(1, getInt(args, "threads", 4));
    scfg.dirichletEpsilon = 0.0;
    scfg.selectionTemperature = 0.0;
    scfg.recordViews = 0;
    const int sims = getInt(args, "sims", 800);
    scfg.simsBase = sims;
    scfg.simsHardCap = sims;
    scfg.stopEarlyIfMarginAbove = 2.0;
    if (getInt(args, "fixes", 1) != 0) {
        std::string serr;
        applySearchOverrides(scfg, "fixes", serr);
    }
    const std::string savePath = getStr(args, "save", "");

    PlaySrv S;
    ArenaSide oppSide;   // keeps a loaded network alive for the whole game
    auto stopGame = [&]() {
        if (S.th.joinable()) {
            S.cancel = true;
            S.cv.notify_all();
            S.th.join();
        }
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json::Value req;
        std::string perr;
        if (!json::parse(line, req, &perr)) { std::cout << playErr("bad JSON: " + perr) << "\n"; continue; }
        const std::string cmd = req.getString("cmd");
        if (cmd == "quit") { stopGame(); std::cout << "{\"ok\":true}\n"; return 0; }
        if (cmd == "hello") { std::cout << "{\"ok\":true,\"engine\":\"checards-play-server\"}\n"; continue; }
        if (cmd == "config") {
            std::ostringstream o;
            o << "{\"ok\":true,\"sims\":" << sims << ",\"opponents\":[";
            for (size_t i = 0; i < opponents.size(); i++)
                o << (i ? "," : "") << "{\"label\":" << json::escape(opponents[i].first) << ",\"spec\":" << json::escape(opponents[i].second) << "}";
            o << "]}";
            std::cout << o.str() << "\n";
            continue;
        }
        if (cmd == "auto_setup") {
            const Faction f = req.getInt("human", 0) == 1 ? Faction::Black : Faction::Red;
            Board scratch;
            makeAlgoActor(f, "default", static_cast<uint64_t>(std::random_device{}()))->performSetup(scratch);
            std::ostringstream o;
            o << "{\"ok\":true,\"setup\":[";
            bool first = true;
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++)
                    for (int i = 0; i < scratch.grid[x][y].count; i++) {
                        const Card& c = scratch.grid[x][y].cards[i];
                        if (c.owner != f) continue;
                        o << (first ? "" : ",") << "{\"n\":" << json::escape(c.name()) << ",\"x\":" << x << ",\"y\":" << y << "}";
                        first = false;
                    }
            o << "]}";
            std::cout << o.str() << "\n";
            continue;
        }
        if (cmd == "new") {
            stopGame();
            const Faction f = req.getInt("human", 0) == 1 ? Faction::Black : Faction::Red;
            std::string spec;
            for (const auto& op : opponents) if (op.first == req.getString("opp")) spec = op.second;
            if (spec.empty()) { std::cout << playErr("unknown opponent '" + req.getString("opp") + "'") << "\n"; continue; }
            // Validate the human's setup: both aces, 5 distinct other cards of the deck, legal squares.
            std::vector<std::pair<Card, Coordinate>> setup;
            {
                const std::vector<Card> deck = AIPlayer::fullPersonalDeck(f);
                const json::Value* sv = req.find("setup");
                std::string bad;
                Board scratch;
                int aces = 0;
                if (!sv || !sv->isArray() || sv->size() != 7) bad = "the setup must list exactly 7 cards";
                for (size_t i = 0; bad.empty() && i < sv->size(); i++) {
                    const json::Value& e = (*sv)[i];
                    const std::string nm = e.getString("n");
                    const Coordinate pos{static_cast<int8_t>(e.getInt("x", -1)), static_cast<int8_t>(e.getInt("y", -1))};
                    const Card* hit = nullptr;
                    for (const Card& c : deck) if (c.name() == nm) hit = &c;
                    if (!hit) { bad = "unknown card '" + nm + "'"; break; }
                    for (const auto& have : setup) if (have.first.name() == nm) bad = "card '" + nm + "' listed twice";
                    if (!bad.empty()) break;
                    if (!legalSetupSquare(scratch, f, pos)) { bad = nm + ": square (" + std::to_string(pos.x) + "," + std::to_string(pos.y) + ") is not a free square of your setup rows"; break; }
                    scratch.at(pos).push(*hit);
                    if (hit->rank == RankVal::Ace) aces++;
                    setup.push_back({*hit, pos});
                }
                if (bad.empty() && aces != 2) bad = "both aces must be in the setup";
                if (!bad.empty()) { std::cout << playErr(bad) << "\n"; continue; }
            }
            std::string err;
            if (!parseArenaSide(spec, oppSide, err, &tsCfg)) { std::cout << playErr("opponent: " + err) << "\n"; continue; }
            std::unique_ptr<GameActor> oppActor;
            const uint64_t seed = static_cast<uint64_t>(req.getNumber("seed", static_cast<double>(std::random_device{}())));
            try {
                oppActor = makeArenaActor(oppSide.spec, otherFaction(f), scfg, seed * 2654435761ULL + 7);
            } catch (const std::exception& e) {
                std::cout << playErr(std::string("could not start the opponent: ") + e.what()) << "\n";
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(S.mu);
                S.human = f; S.awaiting = S.hasPending = S.done = false; S.cancel = false;
                S.events.clear(); S.dead[0].clear(); S.dead[1].clear(); S.error.clear(); S.haveRecord = false;
                S.view = Board{}; S.ctx = TurnContext{}; S.legal.clear(); S.setup = setup; S.oppId = req.getString("opp");
                S.end = EndCondition::Ongoing;
            }
            S.th = std::thread([&S, act = std::shared_ptr<GameActor>(std::move(oppActor)), seed, savePath, f, spec]() mutable {
                PlayHumanActor human(S);
                GameActor& red = f == Faction::Red ? static_cast<GameActor&>(human) : *act;
                GameActor& black = f == Faction::Red ? *act : static_cast<GameActor&>(human);
                std::mt19937 rng(static_cast<uint32_t>(seed ^ 0x9e3779b9u));
                std::vector<TrainingExample> ex;
                int plies = 0;
                Board fin;
                GameRecord rec;
                EndCondition e = EndCondition::AbortedPlyLimit;
                std::string error;
                try {
                    e = playGame(red, black, rng, ex, 4000, &S.cancel, &plies, &fin, &rec);
                } catch (const std::exception& ex2) {
                    error = ex2.what();
                }
                std::lock_guard<std::mutex> lk(S.mu);
                S.end = e; S.finalBoard = fin; S.record = rec; S.haveRecord = error.empty() && !S.cancel;
                S.error = error; S.done = true; S.awaiting = false;
                if (S.haveRecord) {
                    S.record.meta["human"] = f == Faction::Red ? "\"red\"" : "\"black\"";
                    S.record.meta["opponent"] = json::escape(S.oppId);
                    S.record.meta["opponent_spec"] = json::escape(spec);
                    if (!savePath.empty()) {
                        std::ofstream sf(savePath, std::ios::app | std::ios::binary);
                        sf << gameRecordToJson(S.record) << "\n";
                    }
                }
                S.cv.notify_all();
            });
            std::unique_lock<std::mutex> lk(S.mu);
            S.cv.wait_for(lk, std::chrono::milliseconds(static_cast<int>(req.getNumber("wait_ms", 1500))),
                          [&] { return S.awaiting || S.done; });
            std::cout << playViewJson(S, 0) << "\n";
            continue;
        }
        if (cmd == "state" || cmd == "act" || cmd == "spawn") {
            std::unique_lock<std::mutex> lk(S.mu);
            const size_t since = static_cast<size_t>(std::max(0, req.getInt("since", 0)));
            if (cmd != "state") {
                if (!S.awaiting) { std::cout << playErr("it is not your move") << "\n"; continue; }
                const Action* chosen = nullptr;
                for (const Action& a : S.legal) {
                    if (cmd == "spawn") {
                        if (a.isSpawn && a.to.x == req.getInt("col", -1)) chosen = &a;
                    } else if (!a.isSpawn) {
                        const json::Value* fr = req.find("from");
                        const json::Value* to = req.find("to");
                        if (!fr || !to || fr->size() != 2 || to->size() != 2) break;
                        if (a.from.x == (*fr)[0].asInt(-9) && a.from.y == (*fr)[1].asInt(-9) && a.to.x == (*to)[0].asInt(-9) &&
                            a.to.y == (*to)[1].asInt(-9) && Card(a.cardRank, a.cardSuit, S.human).name() == req.getString("card"))
                            chosen = &a;
                    }
                }
                if (!chosen) { std::cout << playErr("that is not a legal action") << "\n"; continue; }
                S.pending = *chosen;
                S.hasPending = true;
                S.awaiting = false;
                S.cv.notify_all();
                S.cv.wait_for(lk, std::chrono::milliseconds(300), [] { return false; });
            } else {
                const int waitMs = req.getInt("wait_ms", 0);
                if (waitMs > 0) S.cv.wait_for(lk, std::chrono::milliseconds(waitMs), [&] { return S.events.size() > since || S.awaiting || S.done; });
            }
            std::cout << playViewJson(S, since) << "\n";
            continue;
        }
        if (cmd == "export") {
            std::lock_guard<std::mutex> lk(S.mu);
            if (!S.haveRecord) { std::cout << playErr("no finished game to export") << "\n"; continue; }
            std::cout << "{\"ok\":true,\"record\":" << gameRecordToJson(S.record) << "}\n";
            continue;
        }
        std::cout << playErr("unknown cmd '" + cmd + "'") << "\n";
    }
    stopGame();
    return 0;
}

// ---- algo-spsa: SPSA tuning of the algorithmic bot's evaluation weights -------------------------------------------
// Each iteration plays the bot at theta+ and at theta- against the same opponent on the SAME game seeds (paired, so
// draw luck cancels in the difference), estimates the gradient of the mean score and steps. Count budgets only: the
// result is reproducible per seed and does not depend on machine load (except against the TS engine, see
// ALGO_STATUS.md). State is checkpointed every iteration, so a Slurm segment can be killed and resumed.
// ---- replay-bot: does this build make the moves a recorded game shows? (PLAN_V9 Gate 0b.4) -------------------
//
// Deployment parity. One algo bot is driven through a recorded game exactly as playGame() drives it: setup on the
// same board, chooseAction() at each of its decisions, observe() after every action with the same combat events.
// Its own choice is compared with the recorded action; the RECORDED action is then applied, so the game stays on
// the record. Seeds follow the play-server (runPlayServer): the bot gets seed * 2654435761 + 7 and the deal comes
// from mt19937(seed ^ 0x9e3779b9). The deal and the bot's setup are checked first, so a seeding difference shows up
// before any move does. The first differing decision is what matters: after it, the bot's turn plan and RNG are off
// the record, so later comparisons are reported but not meaningful.
namespace {
std::string describeRecordedAction(const Action& a) {
    std::ostringstream o;
    if (a.isSpawn) o << "spawn (" << int(a.to.x) << "," << int(a.to.y) << ")";
    else o << Card(a.cardRank, a.cardSuit, Faction::None).name() << " (" << int(a.from.x) << "," << int(a.from.y) << ")->("
           << int(a.to.x) << "," << int(a.to.y) << ")";
    return o.str();
}
bool sameRecordedAction(const Action& a, const Action& b) {
    return a.isSpawn == b.isSpawn && a.from == b.from && a.to == b.to &&
           (a.isSpawn || (a.cardRank == b.cardRank && a.cardSuit == b.cardSuit));
}
// The cards of `f` on each square of `b`, bottom first, as text (used to compare setups).
std::string factionCards(const Board& b, Faction f) {
    std::ostringstream o;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++)
            for (int i = 0; i < b.grid[x][y].count; i++) {
                const Card& c = b.grid[x][y].cards[i];
                if (c.owner == f) o << c.name() << "@" << x << y << " ";
            }
    return o.str();
}
} // namespace

int runReplayBot(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {"games", "line", "spec", "seed", "side", "help"};
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << "\n"; return 1; }
    if (args.count("help") || !args.count("games")) {
        std::cout <<
            "Usage: checards replay-bot --games FILE.jsonl [--line N] [--spec algo:OPTS] [--seed S] [--side red|black]\n"
            "  One game record per line (game_record.hpp). Defaults come from each record's meta: the bot is the side\n"
            "  that is not meta.human, its spec is meta.opponent_spec, its game seed is meta.seed (play-server seeding).\n"
            "  Exit code 0 only if every checked game matches in deal, setup and every bot decision.\n";
        return args.count("help") ? 0 : 1;
    }
    std::ifstream in(args["games"]);
    if (!in) { std::cerr << "ERROR: cannot read " << args["games"] << "\n"; return 1; }
    const int want = getInt(args, "line", 0);
    int lineNo = 0, games = 0, clean = 0;
    std::string line;
    while (std::getline(in, line)) {
        lineNo++;
        if ((want > 0 && lineNo != want) || line.find_first_not_of(" \t\r") == std::string::npos) continue;
        GameRecord rec;
        std::string err;
        json::Value v;
        if (!gameRecordFromJson(line, rec, &err) || !json::parse(line, v, &err)) {
            std::cout << "line " << lineNo << ": cannot parse: " << err << "\n";
            continue;
        }
        const json::Value* meta = v.find("meta");
        const std::string human = meta ? meta->getString("human") : "";
        std::string sideArg = getStr(args, "side", "");
        if (sideArg.empty()) sideArg = human == "red" ? "black" : human == "black" ? "red" : "";
        if (sideArg != "red" && sideArg != "black") { std::cout << "line " << lineNo << ": no --side and no meta.human\n"; continue; }
        const Faction bot = sideArg == "red" ? Faction::Red : Faction::Black;
        std::string spec = getStr(args, "spec", meta ? meta->getString("opponent_spec") : "");
        if (spec != "algo" && spec.rfind("algo:", 0) != 0) { std::cout << "line " << lineNo << ": not an algo bot ('" << spec << "')\n"; continue; }
        const std::string opts = spec.size() > 5 ? spec.substr(5) : std::string("default");
        const double seedD = args.count("seed") ? std::stod(args["seed"]) : (meta ? meta->getNumber("seed", -1.0) : -1.0);
        if (seedD < 0) { std::cout << "line " << lineNo << ": no --seed and no meta.seed\n"; continue; }
        const uint64_t seed = static_cast<uint64_t>(seedD);
        AlgoConfig probe;
        if (!parseAlgoConfig(opts, probe, &err)) { std::cout << "line " << lineNo << ": spec: " << err << "\n"; continue; }
        if (probe.cheat) { std::cout << "line " << lineNo << ": " << kCheatRefused << "\n"; continue; }
        games++;

        // 1. The deal: the same driver RNG as the play-server, shuffling what is left after both setups.
        std::mt19937 driver(static_cast<uint32_t>(seed ^ 0x9e3779b9u));
        std::mt19937 driverCxx(static_cast<uint32_t>(seed ^ 0x9e3779b9u));
        bool dealOk = true, dealCxxOk = true;
        for (int fi = 0; fi < 2; fi++) {
            const Faction f = static_cast<Faction>(fi);
            std::vector<Card> rest;   // as computeRemainingDrawPile() in selfplay.cpp
            const int y0 = f == Faction::Red ? 0 : kBoardSize - kSetupBandRows;
            for (const Card& c : AIPlayer::fullPersonalDeck(f)) {
                bool placed = false;
                for (int y = y0; y < y0 + kSetupBandRows && !placed; y++)
                    for (int x = 0; x < kBoardSize && !placed; x++)
                        for (int i = 0; i < rec.initial.grid[x][y].count && !placed; i++) {
                            const Card& bc = rec.initial.grid[x][y].cards[i];
                            if (bc.rank == c.rank && bc.suit == c.suit && bc.owner == f) placed = true;
                        }
                if (!placed) rest.push_back(c);
            }
            std::vector<Card> restCxx = rest;
            std::shuffle(rest.begin(), rest.end(), driver);
            prand::libcxxShuffle(restCxx.begin(), restCxx.end(), driverCxx);
            if (rest.size() != rec.piles[fi].size()) dealOk = dealCxxOk = false;
            for (size_t i = 0; dealOk && i < rest.size(); i++)
                if (rest[i].rank != rec.piles[fi][i].first || rest[i].suit != rec.piles[fi][i].second) dealOk = false;
            for (size_t i = 0; dealCxxOk && i < restCxx.size(); i++)
                if (restCxx[i].rank != rec.piles[fi][i].first || restCxx[i].suit != rec.piles[fi][i].second) dealCxxOk = false;
        }

        // 2. The bot's setup, on a board holding whatever was set up before it (Red sets up first).
        auto actor = makeAlgoActor(bot, opts, seed * 2654435761ULL + 7);
        Board pre;
        if (bot == Faction::Black)
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++)
                    for (int i = 0; i < rec.initial.grid[x][y].count; i++)
                        if (rec.initial.grid[x][y].cards[i].owner == Faction::Red) pre.grid[x][y].push(rec.initial.grid[x][y].cards[i]);
        actor->performSetup(pre);
        const bool setupOk = factionCards(pre, bot) == factionCards(rec.initial, bot);

        // 3. The game, as playGame() runs it, on the recorded actions.
        Board board = rec.initial;
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        int pile[2] = {static_cast<int>(rec.piles[0].size()), static_cast<int>(rec.piles[1].size())};
        int decisions = 0, same = 0, firstDiff = -1, turns = 0;
        double thinkMs = 0.0, worstTurnMs = 0.0;
        std::string diffText;
        bool desync = false;
        for (size_t p = 0; p < rec.moves.size(); p++) {
            const GameRecordMove& m = rec.moves[p];
            if (m.mover != ctx.mover || board.isTerminal()) { desync = true; break; }
            if (m.mover == bot) {
                const auto t0 = std::chrono::steady_clock::now();
                const Action mine = actor->chooseAction(board, ctx);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                thinkMs += ms;
                if (ctx.movesRemaining == kMovesPerTurn) { turns++; worstTurnMs = std::max(worstTurnMs, ms); }
                decisions++;
                if (sameRecordedAction(mine, m.action)) same++;
                else if (firstDiff < 0) {
                    firstDiff = static_cast<int>(p);
                    diffText = "turn " + std::to_string(board.currentTurnNumber) + ", this build plays " +
                               describeRecordedAction(mine) + ", the record has " + describeRecordedAction(m.action);
                }
            }
            const Action& a = m.action;
            const bool wasAttack = !a.isSpawn && board.at(a.to).hasFaction(otherFaction(m.mover));
            const ApplyOutcome o = applyAction(board, ctx, a, m.spawnRank, m.spawnSuit);
            const int fi = factionIndex(m.mover);
            if (a.isSpawn && pile[fi] > 0) pile[fi]--;
            board.drawPileSize[fi] = pile[fi];
            board.totalPlies++;
            std::vector<CombatEvent> events;
            if (o.turnEnded) {
                events = resolveAllCombats(board, m.mover);
                if (!board.isTerminal()) {
                    if (m.mover == Faction::Black) board.currentTurnNumber++;
                    ctx.resetForNewTurn(otherFaction(m.mover));
                }
            }
            actor->observe(a, wasAttack, m.mover, board, ctx, o.turnEnded ? &events : nullptr);
        }
        const bool endOk = !desync && board.endCondition == rec.end;
        // The deal is shuffled by the client's standard library: libstdc++ here, libc++ in the browser's wasm build.
        const bool ok = (dealOk || dealCxxOk) && setupOk && endOk && firstDiff < 0;
        clean += ok;
        std::cout << "line " << lineNo << ": " << (meta ? meta->getString("opponent") : std::string("?")) << " as "
                  << sideArg << ", seed " << seed << ": deal "
                  << (dealOk ? "same (libstdc++ shuffle)" : dealCxxOk ? "same (libc++ shuffle)" : "DIFFERENT") << ", setup "
                  << (setupOk ? "same" : "DIFFERENT") << ", " << same << "/" << decisions << " decisions same";
        if (firstDiff >= 0) std::cout << "; FIRST DIFFERENCE at ply " << firstDiff << " (" << diffText << ")";
        if (!endOk) std::cout << "; the record does not replay to its end";
        std::cout << "\n    time: " << turns << " turns, " << std::fixed << std::setprecision(0) << thinkMs / std::max(1, turns)
                  << " ms per turn (worst turn start " << worstTurnMs << " ms), " << std::setprecision(1)
                  << thinkMs / 1000.0 << " s in total, one thread\n" << std::defaultfloat;
        if (!setupOk)
            std::cout << "    setup here:   " << factionCards(pre, bot) << "\n    setup record: " << factionCards(rec.initial, bot) << "\n";
    }
    std::cout << "replay-bot: " << clean << " of " << games << " games identical\n";
    return games > 0 && clean == games ? 0 : 2;
}

// ---- suite-pilot: is a one-turn ace-safety suite informative? (PLAN_V9 1.4 pilot) --------------------------------
// For every turn start after which the recorded bot lost an ace before its next turn: the played turn's ace risk on
// sampled worlds (the bot's information only) and on the TRUE world (the oracle's correctness check: a recorded loss
// must show up there), and the turn a reference search plays from the same position with its risk.
int runSuitePilot(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {"games", "bot", "ref", "worlds", "max", "seed", "help"};
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << "\n"; return 1; }
    if (args.count("help") || !args.count("games") || !args.count("ref")) {
        std::cout << "Usage: checards suite-pilot --games F.jsonl[,G.jsonl] --ref algo:OPTS [--bot ID] [--worlds N] [--max N]\n"
                     "  The bot is meta.a or meta.b when --bot names it (arena exports), else the side that is not\n"
                     "  meta.human (browser records). --worlds: oracle worlds per turn (default 200).\n";
        return args.count("help") ? 0 : 1;
    }
    const std::string refSpec = args["ref"];
    AlgoConfig refCfg;
    std::string err;
    if (refSpec.rfind("algo:", 0) != 0 || !parseAlgoConfig(refSpec.substr(5), refCfg, &err)) {
        std::cerr << "ERROR: --ref: " << (err.empty() ? "must be algo:OPTS" : err) << "\n";
        return 1;
    }
    if (refCfg.cheat) { std::cerr << "ERROR: --ref: " << kCheatRefused << "\n"; return 1; }
    const int worlds = std::max(1, getInt(args, "worlds", 200));
    const int maxPos = getInt(args, "max", 1000000);
    const uint64_t seed = static_cast<uint64_t>(std::stoull(getStr(args, "seed", "1")));
    const std::string botId = getStr(args, "bot", "");
    std::vector<std::string> files;
    {
        std::stringstream ss(args["games"]);
        std::string f;
        while (std::getline(ss, f, ',')) if (!f.empty()) files.push_back(f);
    }
    int n = 0, exactMissed = 0, blunders = 0, tooLate = 0, gray = 0;
    std::cout << std::fixed << std::setprecision(2);
    for (const std::string& path : files) {
        std::ifstream in(path);
        if (!in) { std::cerr << "ERROR: cannot read " << path << "\n"; return 1; }
        std::string line;
        int lineNo = 0;
        while (std::getline(in, line) && n < maxPos) {
            lineNo++;
            if (line.empty()) continue;
            GameRecord rec;
            json::Value v;
            if (!gameRecordFromJson(line, rec, &err) || !json::parse(line, v, &err)) continue;
            const json::Value* meta = v.find("meta");
            Faction side = Faction::None;
            if (!botId.empty() && meta) {
                const bool aRed = meta->getBool("a_is_red");
                if (meta->getString("a") == botId) side = aRed ? Faction::Red : Faction::Black;
                else if (meta->getString("b") == botId) side = aRed ? Faction::Black : Faction::Red;
            } else if (meta) {
                const std::string h = meta->getString("human");
                if (h == "red") side = Faction::Black;
                else if (h == "black") side = Faction::Red;
            }
            if (side == Faction::None) continue;
            for (SuitePosition& p : aceLossPositions(rec, side, &err)) {
                if (n >= maxPos) break;
                n++;
                p.source = path + ":" + std::to_string(lineNo);
                Board truth;
                TurnContext tctx;
                std::vector<CombatEvent> hist;
                positionAt(p.rec, p.ply, truth, tctx, hist);
                const uint64_t ws = seed * 1000003ULL + static_cast<uint64_t>(n);
                const AceRisk played = aceRisk(p, p.played, worlds, ws);
                const AceRisk exact = aceRisk(p, p.played, 1, 0, &truth);
                double refMs = 0.0;
                const std::vector<Action> refTurn = botTurnAt(p, refCfg, ws + 17, &refMs);
                const AceRisk ref = aceRisk(p, refTurn, worlds, ws);
                const bool exactOk = exact.ownLoss + exact.replyLoss > 0;
                if (!exactOk) exactMissed++;
                const char* cls = ref.frac() <= 0.10 && played.frac() >= ref.frac() + 0.20 ? "BLUNDER"
                                  : ref.frac() >= 0.50                                      ? "too-late"
                                                                                            : "gray";
                (cls[0] == 'B' ? blunders : cls[0] == 't' ? tooLate : gray)++;
                std::cout << p.source << " ply " << p.ply << " turn " << truth.currentTurnNumber << " lost own/reply "
                          << p.lostOwn << "/" << p.lostReply << ": played risk " << played.frac() << " (own "
                          << played.ownLoss << ", reply " << played.replyLoss << " of " << played.worlds << "), true world "
                          << (exactOk ? "loss found" : "LOSS NOT FOUND") << "; ref risk " << ref.frac() << " ("
                          << std::setprecision(0) << refMs << " ms) " << std::setprecision(2) << cls << "\n"
                          << "    played: " << describeTurn(p.played) << "\n    ref:    " << describeTurn(refTurn) << "\n";
                std::cout.flush();
            }
        }
    }
    std::cout << "suite-pilot: " << n << " positions: " << blunders << " one-turn blunders, " << tooLate << " too late, "
              << gray << " gray; oracle missed the recorded loss on the true world " << exactMissed << " time(s)\n";
    return exactMissed == 0 ? 0 : 2;
}

int runAlgoSpsa(int argc, char** argv) {
    auto args = parseArgs(argc, argv, 2);
    static const std::set<std::string> known = {"base", "params", "opponent", "iters", "games", "threads", "seed",
                                                "a0", "c0", "out", "max-plies", "ts-bridge", "ts-node",
                                                "ts-timeout-ms", "ts-fast", "opp-sims", "allow-cheat", "objective", "help"};
    for (const auto& kv : args)
        if (!known.count(kv.first)) { std::cerr << "ERROR: unknown option --" << kv.first << "\n"; return 1; }
    g_allowCheat = args.count("allow-cheat") > 0;
    if (args.count("help") || !args.count("params") || !args.count("out")) {
        std::cout <<
            "Usage: checards algo-spsa --params name:init:lo:hi,... --out DIR [options]\n"
            "  --base OPTS      fixed algo options applied first (e.g. prior=1,worlds=12)\n"
            "  --opponent SIDE  ts | algo:OPTS | a network file (default ts)\n"
            "  --iters N        SPSA iterations (default 100)         --games N   games per candidate per iteration (even, default 32)\n"
            "  --a0 X --c0 X    step / perturbation size in normalized [0,1] units (default 0.12 / 0.12)\n"
            "  --threads T --seed S --opp-sims N (network opponents) --ts-bridge PATH\n"
            "  --allow-cheat    allow cheat=1 in --base or --opponent (exploiter panel only)\n"
            "  --objective O    score (mean game score, default) | aces (0.5 + ace differential / 4) | mix (their mean).\n"
            "                   With 95%+ draws the score is nearly flat; the ace differential still moves (PLAN_V9 1.1).\n"
            "  Resumes from DIR/state.txt. Writes DIR/spsa.csv (one row per iteration) and DIR/best.txt.\n";
        return args.count("help") ? 0 : 1;
    }
    struct P { std::string name; double init, lo, hi, theta; };
    std::vector<P> ps;
    {
        std::stringstream ss(args["params"]);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            std::stringstream is(item);
            std::string f[4];
            for (int i = 0; i < 4; i++)
                if (!std::getline(is, f[i], ':')) { std::cerr << "ERROR: --params item '" << item << "' is not name:init:lo:hi\n"; return 1; }
            P p{f[0], std::stod(f[1]), std::stod(f[2]), std::stod(f[3]), 0.0};
            if (!(p.hi > p.lo) || p.init < p.lo || p.init > p.hi) { std::cerr << "ERROR: bad range for " << p.name << "\n"; return 1; }
            p.theta = p.init;
            ps.push_back(p);
        }
    }
    const size_t K = ps.size();
    if (K == 0) { std::cerr << "ERROR: no parameters\n"; return 1; }
    const std::string base = getStr(args, "base", "");
    const int iters = std::max(1, getInt(args, "iters", 100));
    int games = std::max(2, getInt(args, "games", 32));
    games += games % 2;
    const int threads = std::max(1, getInt(args, "threads", static_cast<int>(std::thread::hardware_concurrency())));
    const uint64_t seed0 = static_cast<uint64_t>(std::stoull(getStr(args, "seed", "1")));
    const double a0 = std::stod(getStr(args, "a0", "0.12")), c0 = std::stod(getStr(args, "c0", "0.12"));
    const std::string outDir = args["out"];
    std::filesystem::create_directories(outDir);

    const TsBridgeConfig tsCfg = parseTsBridgeConfig(args, argv[0]);
    ArenaSide opp;
    std::string err;
    if (!parseArenaSide(getStr(args, "opponent", "ts"), opp, err, &tsCfg)) { std::cerr << "ERROR: opponent: " << err << "\n"; return 1; }
    MatchConfig mc;
    mc.search.numThreads = 1;
    mc.search.dirichletEpsilon = 0.0;
    mc.search.selectionTemperature = 0.0;
    mc.search.recordViews = 0;
    mc.search.stopEarlyIfMarginAbove = 2.0;
    const int oppSims = std::max(1, getInt(args, "opp-sims", 400));
    mc.search.simsBase = oppSims;
    mc.search.simsHardCap = oppSims;
    mc.maxPlies = std::max(1, getInt(args, "max-plies", 1500));
    mc.workers = threads;

    auto optionString = [&](const std::vector<double>& u) {
        std::ostringstream o;
        if (!base.empty()) o << base << ",";
        for (size_t i = 0; i < K; i++) {
            if (i) o << ",";
            o << ps[i].name << "=" << std::setprecision(6) << (ps[i].lo + u[i] * (ps[i].hi - ps[i].lo));
        }
        return o.str();
    };
    for (const auto& p : ps) {  // fail fast on a misspelt parameter
        AlgoConfig probe;
        if (!parseAlgoConfig(p.name + "=" + std::to_string(p.init), probe, &err)) { std::cerr << "ERROR: " << err << "\n"; return 1; }
        if (p.name == "cheat" && !g_allowCheat) { std::cerr << "ERROR: " << kCheatRefused << "\n"; return 1; }
    }
    {   // the tuned bot itself must not read hidden cards unless explicitly allowed
        AlgoConfig probe;
        std::vector<double> u0(K);
        for (size_t i = 0; i < K; i++) u0[i] = (ps[i].init - ps[i].lo) / (ps[i].hi - ps[i].lo);
        if (!parseAlgoConfig(optionString(u0), probe, &err)) { std::cerr << "ERROR: --base/--params: " << err << "\n"; return 1; }
        if (probe.cheat && !g_allowCheat) { std::cerr << "ERROR: --base: " << kCheatRefused << "\n"; return 1; }
    }
    std::vector<double> u(K);
    for (size_t i = 0; i < K; i++) u[i] = (ps[i].init - ps[i].lo) / (ps[i].hi - ps[i].lo);
    int k0 = 0;
    {   // resume
        std::ifstream st(outDir + "/state.txt");
        std::string line;
        if (st && std::getline(st, line) && line.rfind("iter ", 0) == 0) {
            k0 = std::stoi(line.substr(5));
            for (size_t i = 0; i < K; i++) {
                std::string nm; double v;
                if (!(st >> nm >> v) || nm != ps[i].name) { std::cerr << "ERROR: state.txt does not match --params\n"; return 1; }
                u[i] = v;
            }
            std::cout << "resuming at iteration " << k0 << "\n";
        }
    }
    auto clip01 = [](double x) { return std::min(1.0, std::max(0.0, x)); };
    const std::string objective = getStr(args, "objective", "score");
    if (objective != "score" && objective != "aces" && objective != "mix") {
        std::cerr << "ERROR: --objective must be score, aces or mix\n";
        return 1;
    }
    // y_plus / y_minus in spsa.csv are this objective (identical to the mean score when it is "score").
    auto objectiveOf = [&](const MatchStats& s) {
        const double aces = 0.5 + s.aceDiff / 4.0;
        return objective == "score" ? s.mean : objective == "aces" ? aces : 0.5 * (s.mean + aces);
    };
    auto play = [&](const std::vector<double>& cand, uint64_t seed) {
        PlayerSpec a;
        a.id = "algo-spsa";
        a.algo = optionString(cand);
        auto played = playMatchGames(a, opp.spec, seed, 0, games, mc);
        return summarizeMatch(played);
    };
    std::ofstream csv(outDir + "/spsa.csv", std::ios::app);
    if (k0 == 0) {
        csv << "iter,y_plus,y_minus,games_plus,games_minus,a_k,c_k";
        for (const auto& p : ps) csv << "," << p.name;
        csv << "\n";
    }
    std::mt19937_64 rng(seed0 * 7919 + 17);
    for (int k = 0; k < k0; k++)  // advance the perturbation stream so a resumed run draws what an unbroken one would
        for (size_t i = 0; i < K; i++) rng();
    const double A = 0.1 * iters;
    for (int k = k0; k < iters; k++) {
        const double ak = a0 / std::pow(k + 1 + A, 0.602) * std::pow(1 + A, 0.602);
        const double ck = c0 / std::pow(k + 1, 0.101);
        std::vector<double> delta(K), up(K), um(K);
        for (size_t i = 0; i < K; i++) {
            delta[i] = (rng() & 1) ? 1.0 : -1.0;
            up[i] = clip01(u[i] + ck * delta[i]);
            um[i] = clip01(u[i] - ck * delta[i]);
        }
        const uint64_t seed = seed0 + 1000003ULL * static_cast<uint64_t>(k);
        MatchStats sp = play(up, seed), sm = play(um, seed);
        const double diff = objectiveOf(sp) - objectiveOf(sm);
        for (size_t i = 0; i < K; i++) {
            const double span = up[i] - um[i];
            if (std::fabs(span) < 1e-9) continue; // clipped on both sides: no information on this axis
            const double g = diff / span;
            u[i] = clip01(u[i] + std::min(0.2, std::max(-0.2, ak * g)));
        }
        csv << k << "," << objectiveOf(sp) << "," << objectiveOf(sm) << "," << sp.tally.games << "," << sm.tally.games << "," << ak << "," << ck;
        for (size_t i = 0; i < K; i++) csv << "," << (ps[i].lo + u[i] * (ps[i].hi - ps[i].lo));
        csv << "\n";
        csv.flush();
        std::ostringstream stateText;
        stateText << "iter " << (k + 1) << "\n";
        for (size_t i = 0; i < K; i++) stateText << ps[i].name << " " << std::setprecision(10) << u[i] << "\n";
        fsutil::writeFileAtomic(outDir + "/state.txt", stateText.str());
        fsutil::writeFileAtomic(outDir + "/best.txt", "algo:" + optionString(u) + "\n");
        std::cout << "iter " << k << " y+=" << objectiveOf(sp) << " y-=" << objectiveOf(sm) << " (" << objective << ") a_k=" << ak << " -> " << optionString(u) << "\n";
    }
    std::cout << "done. final: algo:" << optionString(u) << "\n";
    return 0;
}

int main(int argc, char** argv) {
    // Flush after every write: runs with TS-engine games take hours, and people redirect output to a log file;
    // with a pipe/file stdout is block-buffered and progress would otherwise show up minutes late (or not at all
    // if the run is interrupted).
    std::cout << std::unitbuf;
    if (argc < 2) {
        std::cout << "Usage: checards <selfplay|train|eval|belief|play|bench|arena|heatmap|pretrain-ts|ts-check> [options]\n"
                     "  selfplay --games N [--threads T] [--time-ms MS] [--checkpoint PATH] [--load PATH]\n"
                     "           [--arena [--arena-games N] [--arena-threshold-pct P] [--best-checkpoint PATH]] [--no-symmetry]\n"
                     "           [--ts-pct P [--ts-imitate] [--ts-imitate-keep-pct P] [--ts-smoothing-pct P]]\n"
                     "  train    --run-dir DIR --iterations N [...]   iteration-count-based, resumable (checards train --help)\n"
                     "  eval     [--model PATH] [--run-dir DIR]        per-view replay diagnostic (checards eval --help)\n"
                     "  belief   [--model PATH] [--games N]            P1.1/P1.2 belief-coverage and ESS probe\n"
                     "  play     [--model PATH] [--human red|black] [--threads T] [--time-ms MS]\n"
                     "  bench    [--model PATH] [--games N] [--threads T] [--time-ms MS]\n"
                     "           [--opponent baseline|ts|bot:name|bench:tactical-1|bench:mcts-200]\n"
                     "  arena    --a A --b B [--games N] [--sims N] [--threads T]   model-vs-model / model-vs-bot match\n"
                     "           arena --a MODEL --roster                           fixed benchmark ladder\n"
                     "  heatmap  --model PATH [--opponent NAME] [--games N]         fair-fog mobility/attack/defense maps\n"
                     "  pretrain-ts --games N [--load PATH] [--checkpoint PATH] [--ts-vs-baseline-pct P] [--explore-pct P]\n"
                     "           [--checkpoint-every N] [--train-steps N] [--batch-size N] [--lr-e5 N] [--no-symmetry]\n"
                     "  ts-check [--plies N]\n"
                     "  replay-bot --games FILE.jsonl [--line N] [--spec algo:OPTS] [--seed S]   does this build make a record's bot moves?\n"
                     "TS engine options (selfplay / bench / pretrain-ts / ts-check):\n"
                     "  [--ts-bridge PATH] [--ts-node PATH] [--ts-timeout-ms N] [--ts-fast]\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "selfplay") return runSelfplay(argc, argv);
    if (mode == "train") return runTrain(argc, argv);
    if (mode == "eval") return runEval(argc, argv);
    if (mode == "belief") return runBelief(argc, argv);
    if (mode == "bench") return runBench(argc, argv);
    if (mode == "arena") return runArena(argc, argv);
    if (mode == "fit-prior") return runFitPrior(argc, argv);
    if (mode == "algo-spsa") return runAlgoSpsa(argc, argv);
    if (mode == "replay-bot") return runReplayBot(argc, argv);
    if (mode == "suite-pilot") return runSuitePilot(argc, argv);
    if (mode == "play-server") return runPlayServer(argc, argv);
    if (mode == "convert-v7") return runConvertV7(argc, argv);
    if (mode == "convert-shards-v7") return runConvertShardsV7(argc, argv);
    if (mode == "heatmap") return runHeatmap(argc, argv);
    if (mode == "play") return runPlay(argc, argv);
    if (mode == "pretrain-ts") return runPretrainTs(argc, argv);
    if (mode == "ts-check") return runTsCheck(argc, argv);
    if (mode == "ts-reserialize") return runTsReserialize();
    std::cout << "Unknown mode '" << mode << "'\n";
    return 1;
}
