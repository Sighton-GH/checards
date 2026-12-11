#pragma once
// =============================================================================
// selfplay.hpp — plays games, records training data, and trains the network.
//
// Every atomic action in a game is fed to BOTH players' observe() hooks
// (see ai_player.hpp's header comment for why "observe everything uniformly"
// is deliberate), which is what keeps belief and each side's persistent
// search tree correctly synchronized without special-casing "my move" vs
// "opponent's move" in the driver itself.
//
// GameActor is the abstraction that lets the same playGame() loop drive
// AI-vs-AI (true self-play — both sides trained on), AI-vs-baseline (only
// the learner's decisions are recorded), or baseline-vs-baseline (useful for
// quickly sanity-checking the rules engine at scale, no network involved).
// =============================================================================

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "checards/ai_player.hpp"
#include "checards/baseline_bots.hpp"
#include "checards/benchmark_bots.hpp"
#include "checards/game_record.hpp"
#include "checards/network.hpp"
#include "checards/ts_bridge.hpp"

namespace checards {

struct TrainingExample {
    std::vector<WeightedFeature> sparse;
    std::array<float, kNumGlobalFeatures> global{};
    std::array<float, kNumAtomicActions> tacticalPolicy{};
    std::array<float, kNumAtomicActions> strategicPolicy{};
    // -1 is a sentinel for "no gate target" (opponent value-only examples).
    float gateTarget = 0.f;
    float materialTarget = 0.f;
    float territoryTarget = 0.f;
    std::array<float, 3> phaseTarget{};
    std::array<float, 3> wdlTarget{}; // filled in by backfillOutcome() once the game ends
    Faction perspective = Faction::None;

    // P0.5: the searcher's root value in this example's perspective
    // (rootValueEstimate; already sign-flipped for opponent examples).
    // hasSearchValue distinguishes a genuine 0.0 estimate from "not recorded".
    float searchValue = 0.f;
    bool hasSearchValue = false;
    // P0.1/P0.4b diagnostics: which input view this example was recorded from,
    // and whether it is the side to move or the opponent. 0=fog, 1=concrete.
    uint8_t inputMode = 0;
    uint8_t turnView = 0; // 0 = own turn, 1 = opponent turn
    bool concreteView = false; // target selection: use search value, not realised outcome
};

// `searchMix` in [0,1] blends each example's realised outcome with the
// searcher's value target: outcome*(1-mix) + searchWdl*mix. Concrete-view
// examples (P0.4b) use the search target directly when one was recorded.
// The default 0 preserves the historical outcome-only behaviour.
void backfillOutcome(std::vector<TrainingExample>& examples, EndCondition end, float searchMix = 0.0f);

// Fills the auxiliary-head targets (material / territory / game phase) from the TRUE board.
// Shared by every actor that records training data, so a self-play example and a TS-engine
// imitation example describe the same position with identical aux labels.
void fillAuxiliaryTargets(TrainingExample& ex, const Board& trueBoard, Faction perspective);

// P2.4: replace the material/territory aux targets with the game's FINAL
// material difference and territory fraction, from each example's perspective.
// This is a training-objective option (`--aux-final-targets`), not an arch
// change: it reuses the existing heads and shard fields. Phase remains the
// current-position phase target.
void backfillFinalAuxTargets(std::vector<TrainingExample>& examples, const Board& finalBoard);

// Mirrors a training example about the board's vertical axis — see
// features.hpp's mirrorFeatureIndex / action.hpp's mirrorAtomicIndex header
// comments for why this produces an equally valid example. Global features
// and every scalar/WDL target are already mirror-invariant (copied
// unchanged); only the sparse features and the two 399-dim policy arrays
// need transforming.
TrainingExample mirrorExample(const TrainingExample& ex);

class ReplayBuffer {
public:
    std::vector<TrainingExample> buffer;
    size_t maxSize;
    std::mt19937 rng;

    explicit ReplayBuffer(size_t maxSize_ = 60000, uint64_t seed = 1) : maxSize(maxSize_), rng(seed) {}

    void addGame(std::vector<TrainingExample>& gameExamples) {
        if (buffer.size() + gameExamples.size() > maxSize) {
            size_t overflow = std::min(buffer.size(), buffer.size() + gameExamples.size() - maxSize);
            buffer.erase(buffer.begin(), buffer.begin() + overflow);
        }
        for (auto& e : gameExamples) buffer.push_back(std::move(e));
    }

    std::vector<TrainingExample*> sampleBatch(size_t n) {
        std::vector<TrainingExample*> batch;
        if (buffer.empty()) return batch;
        std::uniform_int_distribution<size_t> dist(0, buffer.size() - 1);
        batch.reserve(n);
        for (size_t i = 0; i < n; i++) batch.push_back(&buffer[dist(rng)]);
        return batch;
    }
};

// --- GameActor: the common interface playGame() drives ---------------------
class GameActor {
public:
    virtual ~GameActor() = default;
    virtual Faction faction() const = 0;
    virtual void performSetup(Board& board) = 0;
    virtual Action chooseAction(const Board& trueBoard, const TurnContext& ctx) = 0;
    // Optional: the actor's public-information belief, used by evaluation
    // tooling (heatmaps) that must never touch a hidden card. Actors that have
    // no belief return nullptr.
    virtual const BeliefState* beliefState() const { return nullptr; }
    virtual void observe(const Action& action, bool wasAttack, Faction mover, const Board& boardAfter,
                          const TurnContext& ctxAfter, const std::vector<CombatEvent>* events) = 0;
    virtual bool wantsTrainingData() const = 0;
    virtual void recordDecision(std::vector<TrainingExample>& out, const Board& trueBoard, const TurnContext& ctx) = 0;
};

class AIActor : public GameActor {
public:
    AIPlayer player;
    explicit AIActor(Faction f, Network* net, SearchConfig cfg, uint64_t seed) : player(f, net, cfg, seed) {}

    Faction faction() const override { return player.faction; }
    const BeliefState* beliefState() const override { return &player.belief; }
    void performSetup(Board& board) override { player.performSetup(board); }
    Action chooseAction(const Board& trueBoard, const TurnContext& ctx) override {
        return player.chooseTurnAction(trueBoard, ctx);
    }
    void observe(const Action& action, bool wasAttack, Faction mover, const Board& boardAfter,
                 const TurnContext& ctxAfter, const std::vector<CombatEvent>* events) override {
        player.observeExternalAction(action, wasAttack, mover, boardAfter, ctxAfter, events);
    }
    bool wantsTrainingData() const override { return player.searchConfig.recordViews != 0u; }
    void recordDecision(std::vector<TrainingExample>& out, const Board& trueBoard, const TurnContext& ctx) override;
};

class BaselineActor : public GameActor {
public:
    BaselineBot bot;
    BeliefState belief;
    explicit BaselineActor(Faction f, Personality p, uint64_t seed) : bot(f, std::move(p), seed) {
        belief.resetForNewGame();
    }

    Faction faction() const override { return bot.faction; }
    const BeliefState* beliefState() const override { return &belief; }
    void performSetup(Board& board) override {
        std::vector<Card> deck = AIPlayer::fullPersonalDeck(bot.faction);
        std::array<Card, 2> aces{};
        std::vector<Card> nonAce;
        int ai = 0;
        for (auto& c : deck) { if (c.rank == RankVal::Ace) aces[ai++] = c; else nonAce.push_back(c); }
        auto choice = bot.chooseSetup(board, nonAce, aces);
        for (size_t i = 0; i < choice.draft.size(); i++) {
            Card placed = choice.draft[i];
            placed.isInitial = true;
            board.at(choice.placement[i]).push(placed);
        }
        board.drawPileSize[factionIndex(bot.faction)] = static_cast<int>(nonAce.size()) - 5;
    }
    Action chooseAction(const Board& trueBoard, const TurnContext& ctx) override {
        return bot.chooseAction(trueBoard, ctx, belief);
    }
    void observe(const Action&, bool, Faction, const Board&, const TurnContext&,
                 const std::vector<CombatEvent>* events) override {
        if (events) {
            for (const auto& ev : *events) {
                for (const auto& c : ev.attackerCards) belief.onReveal(c.rank, c.suit, c.owner);
                for (const auto& c : ev.defenderCards) belief.onReveal(c.rank, c.suit, c.owner);
            }
        }
    }
    bool wantsTrainingData() const override { return false; }
    void recordDecision(std::vector<TrainingExample>&, const Board&, const TurnContext&) override {}
};

// A fixed benchmark-ladder opponent (benchmark_bots.hpp). It uses the same
// belief and obfuscation path as BaselineActor, so its extra lookahead is the
// only difference from the personality bots — never an information advantage.
class BenchmarkActor : public GameActor {
public:
    std::unique_ptr<BenchmarkBot> bot;
    BaselineBot setupBot;
    BeliefState belief;

    BenchmarkActor(Faction f, const std::string& botName, uint64_t seed)
        : setupBot(f, Personality{"bench-setup", 1.0f, 1.0f, 0.5f, 1.0f, 0.0f}, seed) {
        std::string err;
        bot = makeBenchmarkBot(botName, f, seed ^ 0x9E3779B97F4A7C15ull, &err);
        if (!bot) throw std::runtime_error("BenchmarkActor: " + err);
        belief.resetForNewGame();
    }

    Faction faction() const override { return setupBot.faction; }
    const BeliefState* beliefState() const override { return &belief; }
    void performSetup(Board& board) override {
        std::vector<Card> deck = AIPlayer::fullPersonalDeck(setupBot.faction);
        std::array<Card, 2> aces{};
        std::vector<Card> nonAce;
        int ai = 0;
        for (auto& c : deck) { if (c.rank == RankVal::Ace) aces[ai++] = c; else nonAce.push_back(c); }
        auto choice = setupBot.chooseSetup(board, nonAce, aces);
        for (size_t i = 0; i < choice.draft.size(); i++) {
            Card placed = choice.draft[i];
            placed.isInitial = true;
            board.at(choice.placement[i]).push(placed);
        }
        board.drawPileSize[factionIndex(setupBot.faction)] = static_cast<int>(nonAce.size()) - 5;
    }
    Action chooseAction(const Board& trueBoard, const TurnContext& ctx) override {
        return bot->chooseAction(trueBoard, ctx, belief);
    }
    void observe(const Action&, bool, Faction, const Board&, const TurnContext&,
                 const std::vector<CombatEvent>* events) override {
        if (events) {
            for (const auto& ev : *events) {
                for (const auto& c : ev.attackerCards) belief.onReveal(c.rank, c.suit, c.owner);
                for (const auto& c : ev.defenderCards) belief.onReveal(c.rank, c.suit, c.owner);
            }
        }
    }
    bool wantsTrainingData() const override { return false; }
    void recordDecision(std::vector<TrainingExample>&, const Board&, const TurnContext&) override {}
};

// Plays one full game (setup through terminal condition, or the maxPlies
// engineering safety net — see the EndCondition::AbortedPlyLimit comment
// in board.hpp for why that's deliberately a *very* generous last resort,
// not a normal outcome). Red always sets up and moves first (see
// types.hpp header comment — a fixed game rule, not a choice made here).
// Returns the final EndCondition.
// `cancel` (optional): when it becomes true the game stops at the next ply and is reported as AbortedPlyLimit
// (callers discard those anyway), so a shutdown request does not have to wait for a long game to finish.
// `pliesOut` (optional): receives the number of atomic actions played.
// `finalBoardOut` (optional): receives a copy of the terminal (or aborted)
// board, for post-game auxiliary targets such as P2.4's final material.
// `record` (optional, PLAN_V7 P1c): receives a complete omniscient record of the game for offline analysis
// (game_record.hpp). Recording never changes the game: no RNG draws, no actor calls.
EndCondition playGame(GameActor& redActor, GameActor& blackActor, std::mt19937& driverRng,
                       std::vector<TrainingExample>& outExamples, int maxPlies = 1500,
                       const std::atomic<bool>* cancel = nullptr, int* pliesOut = nullptr,
                       Board* finalBoardOut = nullptr, GameRecord* record = nullptr);

struct TrainingHarnessConfig {
    size_t replayBufferSize = 60000;
    double baselineOpponentFraction = 0.5; // fraction of games played vs a baseline personality rather than self-play
    int checkpointEveryGames = 20;
    // Reduced from an earlier default of 200: at batchSize=64 that was
    // 12,800 example-draws per checkpoint against ~1000 newly-added
    // examples (20 games * ~50 examples/game) — each example in the buffer
    // was being trained on roughly 50+ times before eviction over a long
    // run, which is a real overfitting risk, especially early when the
    // buffer's contents are still a narrow, low-diversity slice of self-play.
    // 25 keeps new-data-to-training-steps much closer to parity. Still a
    // starting point, not a tuned value — revisit with real loss curves
    // (TrainingHarness::lossHistory) once you have some.
    int trainStepsPerCheckpoint = 25;
    int batchSize = 64;
    float learningRate = 2e-4f;
    std::string checkpointPath = "checards_model.bin";

    // The board has no left/right rule asymmetry (setup zones are row-based,
    // ranks/suits aren't tied to columns) — mirroring a recorded position
    // end-to-end (features + both policy targets; global features and every
    // scalar target are already mirror-invariant, see action.hpp's
    // mirrorAtomicIndex) produces an equally valid training example. Doubles
    // effective data for free, which matters most exactly when data is
    // scarce (early in a run, or at the 2k-4k game scale).
    bool useSymmetryAugmentation = true;
    // P0.4b/P0.5 knobs for the standalone `selfplay` harness. The trainer has
    // its own TrainConfig fields; these keep the CLI harness in step.
    unsigned trainingViews = 1u; // SearchTree::SearchConfig::kRecord*View bits
    float valueSearchMix = 0.0f; // 0 = outcome-only value target (legacy)

    // Arena-gated promotion (AlphaGo Zero's approach): `net` is trained
    // continuously, but self-play data generation uses a separate "current
    // best" snapshot that only gets updated when a freshly-trained
    // candidate actually beats it by a real margin. Without this, a
    // training run that regresses (exactly what happened at the 2k-4k game
    // mark) silently keeps generating self-play data from the *worse*
    // network, compounding the problem — this is the structural fix for
    // that failure mode, not just a diagnostic for it. Off by default
    // because it roughly doubles memory (a second Network) and spends
    // `arenaGames` games' worth of compute on evaluation rather than
    // training data at every checkpoint; worth turning on once a run is
    // long enough for that cost to be worth it.
    bool useArenaGating = false;
    int arenaGames = 20;
    double arenaWinRateThreshold = 0.55; // candidate must win this fraction (draws count as half) to be promoted
    std::string bestModelPath = "checards_model_best.bin";

    // --- TypeScript smart engine as sparring partner / teacher (ts_bridge.hpp) ---------------
    // Fraction of games played against the TS engine. Checked BEFORE the baseline/self-play
    // choice; the remaining games split as usual per baselineOpponentFraction. 0 = off, and in
    // that case no Node process is ever started and runGames() behaves exactly as before.
    double tsOpponentFraction = 0.0;
    // In those games, ALSO record the TS engine's own moves as supervised policy targets
    // (alongside the learner's search-visit targets). See TsActorOptions for the details.
    bool tsImitate = false;
    double tsImitationKeepFraction = 1.0;
    float tsLabelSmoothing = 0.10f;
    TsBridgeConfig tsBridge;
};

// Settings for TrainingHarness::runTsTeacherGames() (the `pretrain-ts` CLI mode).
struct TsTeacherConfig {
    // Fraction of games where the TS engine plays a baseline personality instead of another TS
    // engine: more varied positions (a TS-vs-TS pairing is nearly deterministic).
    double vsBaselineFraction = 0.25;
    // See TsActorOptions::exploreProb. Default 10%: enough to leave the engine's own narrow
    // path, little enough that games still look like real play.
    double exploreProb = 0.10;
    // Supervised data is consumed faster than self-play data, so these differ from the
    // self-play defaults (checkpointEveryGames=20, trainStepsPerCheckpoint=25).
    int checkpointEveryGames = 10;
    int trainStepsPerCheckpoint = 60;
};

// How well the network ALREADY predicts the TS engine's moves, measured on a game's imitation examples BEFORE the
// network trains on them (so it is held-out data, game after game — a free progress curve for pre-training).
// Move priors are computed exactly as the search does (gate-weighted blend of the tactical and strategic softmaxes)
// and restricted to the legal moves (the support of the smoothed target).
struct ImitationAgreement {
    int positions = 0;           // examples evaluated (those with >= 2 legal atomic moves)
    int top1 = 0;                // the network's favourite legal move == the engine's move
    double meanProbOnExpert = 0; // average prior the network puts on the engine's move
    double meanChance = 0;       // average 1/#legal: what picking at random would score
    double top1Rate() const { return positions ? static_cast<double>(top1) / positions : 0.0; }
};
ImitationAgreement measureImitationAgreement(const Network& net, const std::vector<TrainingExample>& examples);

// Learner-vs-TS scoreboard, from the learner's point of view.
struct TsMatchStats {
    int games = 0, wins = 0, losses = 0, draws = 0;
    int aborted = 0; // games thrown away because the bridge failed mid-game
};

class TrainingHarness {
public:
    Network* net;                     // continuously trained candidate
    std::unique_ptr<Network> bestNet; // only allocated if cfg.useArenaGating; self-play generation uses this instead
    ReplayBuffer buffer;
    SearchConfig selfplayCfg;
    TrainingHarnessConfig cfg;
    std::mt19937 rng;
    int gamesPlayed = 0;
    int discardedAbortedGames = 0;      // games that hit AbortedPlyLimit — not trained on, see board.hpp
    float lastCheckpointAvgLoss = -1.f; // -1 = no checkpoint has run yet
    std::vector<float> lossHistory;     // one entry per checkpoint; plot this to sanity-check a training run
    Network::LossBreakdown lastCheckpointLossBreakdown;
    std::vector<Network::LossBreakdown> lossBreakdownHistory; // one entry per checkpoint, same cadence as lossHistory
    int arenaRoundsRun = 0;
    int arenaPromotions = 0; // how many of those rounds actually promoted the candidate

    TsMatchStats tsStats;                // learner-vs-TS results so far
    ImitationAgreement lastImitationAgreement;                // from the most recent runTsTeacherGames() game
    std::vector<ImitationAgreement> imitationAgreementHistory; // one entry per teacher game, in order
    std::string lastGameOpponent;        // "self-play", "baseline:<name>" or "ts-engine" — for onGameDone callbacks to print
    // Receives warnings (discarded TS games etc.). Defaults to std::cerr when unset.
    std::function<void(const std::string&)> onWarning;

    TrainingHarness(Network* net_, SearchConfig searchCfg, TrainingHarnessConfig cfg_, uint64_t seed)
        : net(net_), buffer(cfg_.replayBufferSize, seed), selfplayCfg(searchCfg), cfg(cfg_), rng(seed ^ 0xABCDEF) {
        if (cfg.useArenaGating) {
            bestNet = std::make_unique<Network>(*net); // deep copy: candidate and best start identical
        }
    }

    // Plays `numGames` games (alternating colors, mixing self-play and
    // baseline opponents per cfg.baselineOpponentFraction), training and
    // checkpointing periodically. `onGameDone`, if set, is called after each
    // game with (gameIndex, EndCondition, examplesRecorded) for logging —
    // examplesRecorded is 0 for a discarded AbortedPlyLimit game.
    void runGames(int numGames, const std::function<void(int, EndCondition, size_t)>& onGameDone = nullptr);

    // Supervised pre-training from the TS engine (see TsTeacherConfig): plays TS-vs-TS and
    // TS-vs-baseline games with imitation recording on for the TS side(s), then trains on the
    // result exactly like self-play data (same buffer, symmetry augmentation, losses, checkpoints).
    void runTsTeacherGames(int numGames, const TsTeacherConfig& teacher,
                           const std::function<void(int, EndCondition, size_t)>& onGameDone = nullptr);

    // Lazily starts bridge process `slot` (0 or 1; slot 1 is only used for TS-vs-TS games, since
    // the engine's global state means one process can serve only one side). Throws TsBridgeError
    // if it cannot be started.
    TsBridge* tsBridge(int slot);
    // Starts slot 0 now and returns false (with *err) if the TS engine is unusable — lets the CLI
    // fail fast instead of discovering it on the first TS game.
    bool preflightTsBridge(std::string* err);

    ~TrainingHarness();

private:
    // The "every N games, train and checkpoint" block shared by runGames() and runTsTeacherGames().
    void trainCheckpoint(int steps, bool allowArena);
    void warn(const std::string& msg);
    std::unique_ptr<TsBridge> tsBridges_[2];

    // Plays `cfg.arenaGames` games between `net` (candidate) and `bestNet`,
    // alternating colors, with search noise disabled (this is an
    // evaluation match, not self-play data generation). Returns candidate's
    // win rate (draws count as 0.5).
    double runArenaMatch();
};

} // namespace checards
