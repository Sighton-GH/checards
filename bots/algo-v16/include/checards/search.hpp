#pragma once
// =============================================================================
// search.hpp — persistent, multithreaded SO-ISMCTS (single-observer
// information-set MCTS) with PUCT, virtual loss, and dynamic time management.
//
// PERSISTENT TREE / SUBTREE REUSE: unlike the old engine (which called
// runISMCTS() from scratch for every single micro-move, discarding all
// accumulated statistics), the tree here survives across an entire game.
// advanceRoot() re-roots at whichever child matches a real action just taken
// — by either player — keeping that child's subtree; only a genuinely novel
// action rebuilds from empty. Nodes are keyed by ATOMIC ACTIONS (action.hpp),
// so both a player's own micro-moves within a turn and the opponent's later
// moves all advance the same tree.
//
// EACH ITERATION redeterminizes the hidden cards from the current belief
// (belief.hpp) and replays the path from root to the selected leaf on a
// fresh working board, exactly as PIMC/ISMCTS requires — see the long
// comment above runOneIteration() in search.cpp for why nodes can't just
// cache a concrete board.
// =============================================================================

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>
#include "checards/belief.hpp"
#include "checards/board.hpp"
#include "checards/combat.hpp"
#include "checards/mcts_node.hpp"
#include "checards/network.hpp"
#include "checards/opponent_model.hpp"
#include "checards/rules.hpp"
#include "checards/zobrist.hpp"

namespace checards {

struct SearchConfig {
    double cpuct = 1.6;
    double dirichletAlpha = 0.3;
    double dirichletEpsilon = 0.25;
    double virtualLoss = 1.0;
    double fpuReduction = 0.15; // first-play-urgency: unvisited children start at parentQ - fpuReduction
    int numThreads = 1;
    int baseTimeMs = 400;
    int hardCapMs = 1500;
    int minIterationsBeforeTimeCheck = 32;
    // Dynamic time management thresholds (see search.cpp::shouldExtend/shouldStopEarly).
    double extendIfMarginBelow = 0.15;
    double stopEarlyIfMarginAbove = 0.6;
    // D.1 probe 2 only (`bench --omniscient`): determinize() uses the true
    // hidden cards instead of sampling them from the belief, i.e. a
    // perfect-information search. Diagnostic only -- the trainer never sets
    // it, and it is NOT recorded in workDefiningSettings.
    bool omniscient = false;
    double stopEarlyMinFractionOfBase = 0.4;
    // P0.4a: evaluate the ROOT with belief-weighted (fog) features, matching
    // the training distribution, instead of one sampled concrete world.
    // Deeper leaves stay concrete (the incremental-accumulator path).
    bool fogRootPriors = true;
    // P0.4b: which views AIActor::recordDecision writes for each decision.
    // Bit 1 = fog view (always the historical default), bit 2 = one concrete
    // determinization of the same position, bit 4 = value-only example from
    // the opponent's side to move (policy/gate targets deliberately absent).
    // Kept out of SearchConfig's behaviour: it only affects recorded data.
    unsigned recordViews = 1u;
    static constexpr unsigned kRecordFogView = 1u;
    static constexpr unsigned kRecordConcreteView = 2u;
    static constexpr unsigned kRecordOpponentView = 4u;
    // Opponent-model blending weight for the OPPONENT's simulated move priors
    // (see search.cpp expansion code); 0 disables it entirely.
    double opponentModelBlend = 0.25;
    // P1.2: number of action-conditioned belief particles. 0 = the historical
    // reveal-only uniform belief. >0 enables BeliefFilter in AIPlayer; this is
    // a training/search behaviour knob, not just telemetry.
    int beliefParticles = 0;
    // Softmax temperature for the opponent-action likelihood. <1 sharpens a
    // raw policy whose probabilities are often under-confident.
    double beliefTemperature = 1.0;
    // P2.3: prune visit-policy entries below this fraction of the maximum visit
    // count, then renormalise. 0 = keep the historical full target.
    float policyPruneFraction = 0.0f;
    // P2.3 playout-cap randomization. 0 cheap sims = off. A fraction of moves
    // use `playoutCapCheapSims` and produce only value targets; the rest use
    // `playoutCapFullSims` (0 = the trainer's normal budget) and full targets.
    int playoutCapCheapSims = 0;
    int playoutCapFullSims = 0;
    double playoutCapFullFraction = 0.25;

    // --- Simulation-count budget (deterministic, hardware-independent) ---------------------------------
    // 0 = off: the wall-clock budget above (baseTimeMs / hardCapMs) applies, exactly as before.
    // >0 = the search is bounded by iteration COUNT and never reads a clock: it runs `simsBase` iterations,
    // and, if simsHardCap > simsBase, may keep going toward simsHardCap while the root is still contested
    // (the same margin rule as the clock mode, evaluated in iterations instead of milliseconds). With
    // numThreads == 1 the iterations run inline on the calling thread (no thread is spawned, no 10 ms
    // polling), so one (seed, position, network) always yields the same result. Early stopping on a settled
    // root only applies when stopEarlyIfMarginAbove <= 1.0 (the default 0.6 enables it; the trainer sets
    // it above 1.0 so that "N simulations" means exactly N).
    int simsBase = 0;
    int simsHardCap = 0;     // 0 = no extension beyond simsBase
    int simsCheckEvery = 16; // how often (in iterations) the margin rule is evaluated

    // --- Root move SELECTION temperature (self-play data diversity; never for bench/play/arena) --------
    // 0 = pick the most-visited root child (the default). >0 = while board.currentTurnNumber <=
    // temperatureTurns, sample a root child with probability proportional to visits^(1/temperature).
    // This changes only which action is PLAYED; the visit-count policy used as the training target is
    // untouched, so the targets stay unbiased.
    double selectionTemperature = 0.0;
    int temperatureTurns = 0;

    // --- PLAN_V7 search-correctness fixes (off by default: the historical behaviour is bit-identical) -----------
    // remapHiddenMoves: a tree child names the moving card's identity FROM THE WORLD IT WAS EXPANDED IN. Replayed
    // in another determinization, that identity is usually not on the source square (for an opponent's hidden
    // card it is absent ~91% of the time at game start), and applyAction() then silently moves NOTHING while
    // still spending the move point. With this flag the replay moves the card in the same stack position
    // (the node's recorded ordinal) instead, so the opponent's simulated moves actually happen in every world.
    bool remapHiddenMoves = false;
    // blindOpponentIdentity: advanceRoot() matched the opponent's REAL move against tree children using the
    // moved card's true identity, which leaks hidden information into subtree reuse. With this flag the match
    // uses only the public squares (and the most-visited child when several match).
    bool blindOpponentIdentity = false;
    // leafFogView (P1b): evaluate non-root leaves from the side to move's OWN information - its own cards exact,
    // the other side's hidden cards as the public belief marginal - instead of the concrete sampled world.
    bool leafFogView = false;
    // validateRootReuse: when a reused subtree becomes OUR decision root, its children must be exactly the legal
    // actions of the real position; otherwise the subtree is discarded. Without it, a child expanded in a sampled
    // world where combat went differently can name a card that is really dead (an illegal move that playGame()
    // applies as a silent no-op, losing a move point) and real legal moves can be missing from the root.
    bool validateRootReuse = false;
    // setupFirstMover (PLAN_V7 D5): score candidate setups with the real first mover (Red) to move. The
    // historical scorer used the setting-up side as the mover, so Black scored with g[23] = 1 although Red
    // moves first. Only AIPlayer::performSetup reads it.
    bool setupFirstMover = false;
};

class SearchTree {
public:
    SearchTree(Faction perspective, Network* network, SearchConfig cfg = SearchConfig());

    // (Re)initializes the tree for a brand-new game / position with no
    // reusable history (e.g. right after setup).
    void resetRoot(const Board& trueBoard, const TurnContext& ctx, const BeliefState& belief);

    // Advances the persistent tree by one real atomic action (taken by
    // either player). Reuses the matching child subtree when found.
    // `identityBlind`: match children on public squares only (see SearchConfig::blindOpponentIdentity).
    void advanceRoot(const Action& realAction, const Board& newTrueBoard, const TurnContext& newCtx,
                      const BeliefState& newBelief, bool identityBlind = false);

    // P2.3 playout caps: change the simulation budget for the next search()
    // call. The tree keeps its accumulated visits; `base == 0` restores the
    // constructor's budget.
    void setSimsBudget(int base, int hardCap) {
        if (base <= 0) return;
        cfg_.simsBase = base;
        cfg_.simsHardCap = std::max(base, hardCap);
    }

    struct SearchResult {
        Action bestAction{};
        std::array<float, kNumAtomicActions> visitPolicy{};         // strategic policy training target
        std::array<float, kNumAtomicActions> tacticalVisitPolicy{}; // tactical policy training target
        float rootValueEstimate = 0.f;
        float rootTacticalityGate = 0.5f;
        // Fraction of ALL root visits that went to a forcing/attacking action.
        // This is the gate-head training target (selfplay.cpp), and it's
        // deliberately NOT "did a legal attack merely exist" (see the long
        // comment in AIActor::recordDecision in selfplay.cpp for why that
        // earlier version of the target was miscalibrated).
        float tacticalVisitFraction = 0.f;
        int totalIterations = 0;
    };
    SearchResult search();

    // Fast, no-search evaluation of the true (fog-aware) current position —
    // used for dynamic time management seeding, opponent-model context, and
    // any UI/logging that wants "how are things right now" without paying
    // for a full search.
    Network::Output quickFogEval() const;

    OpponentModel* opponentModel = nullptr; // non-owning; null disables blending

    // Re-seeds the tree's master RNG. The constructor seeds it from std::random_device, which is right for
    // real play; the trainer calls this (via AIPlayer) so that a game is a pure function of its seed.
    void reseed(uint64_t seed) {
        std::seed_seq ss{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
        masterRng_.seed(ss);
    }

private:
    Faction perspective_;
    Network* network_;
    SearchConfig cfg_;
    std::unique_ptr<MCTSNode> root_;
    Board trueBoard_;
    TurnContext rootCtx_;
    BeliefState belief_;
    std::mt19937 masterRng_;
    Zobrist zobrist_; // immutable after construction, safe to share read-only across search threads

    struct SimContext {
        Board board;
        TurnContext ctx;
        Determinization det;
        size_t futureCursor[2] = {0, 0};
        // P0.3: one incremental accumulator per faction (indexed by
        // factionIndex). Both are kept current; the leaf evaluates with the
        // side-to-move's accumulator, so g[23] (currentMover == perspective)
        // is always 1 there, exactly as in training.
        std::array<std::vector<float>, 2> accPreact;
        std::vector<float>& accFor(Faction f) { return accPreact[static_cast<size_t>(factionIndex(f))]; }
        const std::vector<float>& accFor(Faction f) const { return accPreact[static_cast<size_t>(factionIndex(f))]; }
    };

    void expandRootWithDirichletIfNeeded();
    MCTSNode* selectChild(MCTSNode* node) const;
    // Populates node's children using an ALREADY-COMPUTED network output
    // (the caller gets this from the same forward pass it uses for the leaf
    // value — see the note in search.cpp about the redundant-call bug this
    // fixes). Does nothing if node is already expanded.
    void expand(MCTSNode* node, SimContext& sim, const Network::Output& netOut, std::mt19937& rng);
    float terminalValue(const Board& b) const;
    void applyChildAction(SimContext& sim, MCTSNode* child) const;
    void finishTurnIncremental(SimContext& sim, Faction mover) const;
    // `localTT` is a per-WORKER-THREAD cache (see workerLoop) — never shared
    // across threads, so it needs no locking. It caches leaf VALUES only
    // (not policy, to keep memory small); see search.cpp for exactly which
    // cases this avoids a redundant network call for.
    void runOneIteration(std::mt19937& rng, std::atomic<int>& iterCounter, TranspositionTable& localTT);
    void workerLoop(uint64_t seed, std::atomic<bool>& stop, std::atomic<int>& iterCounter);
    // Runs iterations until the simulation-count budget (cfg_.simsBase / simsHardCap) is spent.
    void runBySimCount(std::atomic<int>& iterCounter);
    // (top - second) / total visits over the root's children: how settled the root is.
    double rootVisitMargin() const;

    // A node's valueSum accumulates in ITS OWN moverAtNode's perspective
    // (see the long comment in search.cpp above this function's
    // implementation for the full derivation of why). This converts to the
    // perspective of an arbitrary player: same mover -> value as-is,
    // opposite mover -> negate (this is a zero-sum, two-player game, so a
    // perspective flip is always just a sign flip).
    static double valueFromMoverPerspective(const MCTSNode* n, Faction mover) {
        return (n->moverAtNode == mover) ? n->q() : -n->q();
    }
    // Feature mode for everything evaluated inside a simulation: concrete sampled world (historical) or each
    // side's own fog view (SearchConfig::leafFogView).
    bool leafConcrete() const { return !cfg_.leafFogView; }
};

} // namespace checards
