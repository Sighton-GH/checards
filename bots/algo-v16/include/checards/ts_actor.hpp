#pragma once
// =============================================================================
// ts_actor.hpp — the TypeScript smart engine as a GameActor.
//
// Drop-in for AIActor/BaselineActor in playGame(): it can be the sparring
// partner in learner-vs-TS games, be benchmarked against, or (TS-vs-TS or
// TS-vs-baseline) act as the TEACHER whose decisions are recorded as
// supervised examples. See ts_bridge.hpp for the design and fairness notes.
//
// The actor keeps the engine's view of the game in sync: every action in the
// game (both sides', via observe()) is turned into a sanitized public-log event
// and shipped with the next decision request, exactly like the web app's
// extractSanitizedPublicLog does.
//
// FAILURE POLICY: if the bridge fails mid-game the engine's per-game state is
// gone, so continuing would mean the "TS side" is silently someone else. The
// actor throws TsBridgeError and the caller discards the game.
// =============================================================================

#include <random>
#include <string>
#include <vector>
#include "checards/selfplay.hpp"
#include "checards/ts_bridge.hpp"

namespace checards {

class TsEngineActor : public GameActor {
public:
    TsEngineActor(Faction f, TsBridge* bridge, TsActorOptions opts, uint64_t seed);

    Faction faction() const override { return faction_; }
    void performSetup(Board& board) override;
    Action chooseAction(const Board& trueBoard, const TurnContext& ctx) override;
    void observe(const Action& action, bool wasAttack, Faction mover, const Board& boardAfter,
                 const TurnContext& ctxAfter, const std::vector<CombatEvent>* events) override;
    bool wantsTrainingData() const override { return opts_.imitate; }
    void recordDecision(std::vector<TrainingExample>& out, const Board& trueBoard, const TurnContext& ctx) override;

    // --- diagnostics (per game) ---
    int decisions() const { return decisions_; }
    int exploredMoves() const { return explored_; }
    int setupFallbacks() const { return setupFallbacks_; }
    double engineMs() const { return engineMs_; }
    int lastFormationVariant() const { return lastVariant_; }

    // Exposed for tests: builds the (smoothed) policy targets for an expert choice.
    static void buildImitationTargets(TrainingExample& ex, const Board& trueBoard, Faction mover,
                                      const std::vector<Action>& legal, const Action& expert, float smoothing);

private:
    bool validSetup(const Board& board, const std::vector<TsSetupPlacement>& plan, std::string* why) const;
    std::vector<TsSetupPlacement> randomSetup(const Board& board);

    Faction faction_;
    TsBridge* bridge_;
    TsActorOptions opts_;
    std::mt19937 rng_;
    BeliefState belief_;

    std::vector<std::string> pendingLog_; // public events the engine hasn't been sent yet
    std::string setupDoneJson_;
    bool setupDoneEmitted_ = false;

    Action lastExpert_{};
    bool lastExpertValid_ = false;
    bool perturbedThisTurn_ = false;
    bool skipRecord_ = false;

    int decisions_ = 0;
    int explored_ = 0;
    int setupFallbacks_ = 0;
    int lastVariant_ = -1;
    double engineMs_ = 0.0;
};

} // namespace checards
