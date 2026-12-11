#include "checards/search.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include "checards/features.hpp"

namespace checards {

// -----------------------------------------------------------------------------
// WHY NODES DON'T CACHE A BOARD:
// Combat outcomes that involve a still-hidden card depend on that card's
// (guessed) identity, which differs across determinizations. So the concrete
// board reachable via a given sequence of actions is not single-valued in
// this game — it's an information set. Each iteration below therefore
// re-determinizes the hidden cards from the current belief, then replays the
// path from root to the selected node on a fresh working board, exactly as
// PIMC/ISMCTS requires. What nodes *do* cache (mover, prior, visit stats,
// and — approximately, for display only — moves-remaining/attack status) is
// all public information that never depends on the determinization, so it's
// safe to share across every iteration and thread.
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// SIGN CONVENTION FOR valueSum (the bug this fixes, and why):
//
// Every node's valueSum accumulates leafValue *in the perspective of that
// node's own moverAtNode* — i.e. positive means "good for whoever took the
// action this node represents," not "good for the root player." This is
// necessary for PUCT selection to be correct: selectChild() always picks
// the MAXIMUM q+u among a node's children, and children are only ever
// compared against their own siblings, which by construction all share the
// same mover (whoever generateLegalActions() was called for at that
// expansion). Maximizing is only correct if q is expressed in *that
// mover's* own interest — comparing raw root-relative values across an
// opponent's own children would silently model the opponent as trying to
// help the root player win, rather than beat them.
//
// A prior version of this file stored every node's valueSum as a raw,
// unflipped root-relative leafValue and always maximized. That is wrong in
// exactly the way just described for any node where moverAtNode is the
// opponent — which is roughly half the tree. It doesn't crash or fail an
// assert (every test in this suite still passes with it), it just quietly
// makes the search treat the opponent as cooperative instead of
// adversarial. hybrid_engine_3.hpp's original runISMCTS got this right
// (`perspectiveValue = (node->parent->turnToMove == faction) ? leafValue :
// -leafValue`) — re-deriving that convention carefully while porting it
// for legacy_hybrid.hpp is what surfaced the same bug here.
//
// Root is treated as if its own moverAtNode is `perspective_` by
// convention (it has no real incoming action) — see resetRoot()/
// advanceRoot() below. valueFromMoverPerspective() (search.hpp) converts
// any node's value into an arbitrary player's perspective by exploiting
// that this is a two-player zero-sum game: same mover -> unchanged,
// opposite mover -> negate.
// -----------------------------------------------------------------------------

SearchTree::SearchTree(Faction perspective, Network* network, SearchConfig cfg)
    : perspective_(perspective), network_(network), cfg_(cfg), masterRng_(std::random_device{}()) {
    root_ = std::make_unique<MCTSNode>();
    root_->moverAtNode = perspective_;
}

void SearchTree::resetRoot(const Board& trueBoard, const TurnContext& ctx, const BeliefState& belief) {
    root_ = std::make_unique<MCTSNode>();
    root_->moverAtNode = perspective_;
    root_->toMoveAfter = ctx.mover;
    root_->movesRemainingAfter = ctx.movesRemaining;
    trueBoard_ = trueBoard;
    rootCtx_ = ctx;
    belief_ = belief;
    belief_.syncPublicCounts(trueBoard_); // P1a: fixed public counts inside every simulation (v6 never reads them)
}

void SearchTree::advanceRoot(const Action& realAction, const Board& newTrueBoard, const TurnContext& newCtx,
                              const BeliefState& newBelief, bool identityBlind) {
    std::unique_ptr<MCTSNode> newRoot;
    if (root_ && root_->expanded.load(std::memory_order_acquire)) {
        if (identityBlind) {
            // Public squares only; several children can share them (a stack). Take the most-visited one.
            std::unique_ptr<MCTSNode>* best = nullptr;
            int bestVisits = -1;
            for (auto& c : root_->children) {
                bool match = (c->action.isSpawn && realAction.isSpawn && c->action.to == realAction.to) ||
                             (!c->action.isSpawn && !realAction.isSpawn && c->action.from == realAction.from &&
                              c->action.to == realAction.to);
                const int v = c->visits.load(std::memory_order_relaxed);
                if (match && v > bestVisits) { best = &c; bestVisits = v; }
            }
            if (best) newRoot = std::move(*best);
        } else {
            for (auto& c : root_->children) {
                bool match = (c->action.isSpawn && realAction.isSpawn && c->action.to == realAction.to) ||
                             (!c->action.isSpawn && !realAction.isSpawn && c->action.from == realAction.from &&
                              c->action.to == realAction.to && c->action.cardRank == realAction.cardRank &&
                              c->action.cardSuit == realAction.cardSuit);
                if (match) { newRoot = std::move(c); break; }
            }
        }
    }
    if (newRoot && cfg_.validateRootReuse && newCtx.mover == perspective_ &&
        newRoot->expanded.load(std::memory_order_acquire) && !newTrueBoard.isTerminal()) {
        // The reused node's children were generated in ONE sampled world. If combat came out differently there
        // than in the real game, a child can move one of our cards that is really dead (an illegal action that
        // playGame() would apply as a silent no-op) and real legal moves can be missing. Our own cards are known,
        // so the check is exact: the children must be exactly the legal actions of the real position.
        std::vector<Action> legal = generateLegalActions(newTrueBoard, newCtx);
        auto same = [](const Action& a, const Action& b) {
            return a.isSpawn == b.isSpawn && (a.isSpawn ? a.to == b.to
                                                        : (a.from == b.from && a.to == b.to && a.cardRank == b.cardRank &&
                                                           a.cardSuit == b.cardSuit));
        };
        bool ok = legal.size() == newRoot->children.size();
        for (size_t i = 0; ok && i < legal.size(); i++) {
            bool found = false;
            for (const auto& c : newRoot->children)
                if (same(c->action, legal[i])) { found = true; break; }
            ok = found;
        }
        if (!ok) newRoot.reset();
    }
    if (newRoot) {
        // Promoted from a real non-root node: its moverAtNode is already
        // correctly set from when it was expanded, and its existing
        // valueSum was accumulated in that same (possibly opponent's)
        // perspective — leave both alone. valueFromMoverPerspective()
        // handles converting for reporting/FPU regardless of which mover
        // it turns out to be.
        newRoot->parent = nullptr;
        root_ = std::move(newRoot);
    } else {
        root_ = std::make_unique<MCTSNode>();
        root_->moverAtNode = perspective_;
    }
    trueBoard_ = newTrueBoard;
    rootCtx_ = newCtx;
    belief_ = newBelief;
    belief_.syncPublicCounts(trueBoard_);
}

Network::Output SearchTree::quickFogEval() const {
    auto sparse = fullPieceSquareFeatures(trueBoard_, perspective_, belief_, false);
    auto glob = globalFeatures(trueBoard_, perspective_, rootCtx_.movesRemaining, rootCtx_.mover, belief_, false);
    return network_->forward(sparse, glob, nullptr);
}

MCTSNode* SearchTree::selectChild(MCTSNode* node) const {
    if (node->children.empty()) return nullptr;
    int parentVisits = node->visits.load(std::memory_order_relaxed);
    // Every child shares moverAtNode == node->toMoveAfter by construction
    // (expand() sets it from sim.ctx.mover at that point), so a visited
    // child's raw q() is already in the correct shared frame for direct
    // comparison. The FPU baseline borrows the *parent's* q(), which is in
    // the parent's own moverAtNode's frame — only the same frame if the
    // turn didn't pass between them, so it needs the explicit conversion.
    double fpuBase = valueFromMoverPerspective(node, node->toMoveAfter) - cfg_.fpuReduction;
    double best = -1e18;
    MCTSNode* bestChild = nullptr;
    double sqrtParent = std::sqrt(static_cast<double>(std::max(1, parentVisits)));
    for (auto& c : node->children) {
        int cv = c->visits.load(std::memory_order_relaxed);
        double q = (cv > 0) ? c->q() : fpuBase;
        double u = cfg_.cpuct * c->prior * sqrtParent / (1.0 + cv);
        double score = q + u;
        if (score > best) { best = score; bestChild = c.get(); }
    }
    return bestChild;
}

void SearchTree::expand(MCTSNode* node, SimContext& sim, const Network::Output& netOut, std::mt19937& rng) {
    if (node->expanded.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(node->expandMutex);
    if (node->expanded.load(std::memory_order_acquire)) return; // double-checked

    std::vector<Action> rawActions = generateLegalActions(sim.board, sim.ctx);
    if (rawActions.empty()) {
        node->expanded.store(true, std::memory_order_release);
        return;
    }

    // netOut is passed in by the caller — see the note in runOneIteration
    // about the redundant-network-call bug this signature change fixes.
    auto tacticalSm = softmaxArr(netOut.tacticalLogits);
    auto strategicSm = softmaxArr(netOut.strategicLogits);
    float gate = netOut.tacticalityGate;

    std::vector<int> idxOf(rawActions.size());
    for (size_t i = 0; i < rawActions.size(); i++) idxOf[i] = rawActions[i].atomicIndex();

    std::array<float, kNumAtomicActions> combinedByIdx;
    combinedByIdx.fill(-1.f);
    for (size_t i = 0; i < rawActions.size(); i++) {
        int idx = idxOf[i];
        if (combinedByIdx[idx] < 0.f) combinedByIdx[idx] = gate * tacticalSm[idx] + (1.f - gate) * strategicSm[idx];
    }

    std::vector<int> presentIdx;
    presentIdx.reserve(rawActions.size());
    for (int i = 0; i < kNumAtomicActions; i++) if (combinedByIdx[i] >= 0.f) presentIdx.push_back(i);

    // Root-only Dirichlet noise for self-play exploration diversity.
    if (node == root_.get()) {
        std::gamma_distribution<double> gamma(cfg_.dirichletAlpha, 1.0);
        std::vector<double> noise(presentIdx.size());
        double sum = 0;
        for (auto& n : noise) { n = std::max(1e-6, gamma(rng)); sum += n; }
        for (size_t k = 0; k < presentIdx.size(); k++) {
            double nn = noise[k] / sum;
            combinedByIdx[presentIdx[k]] = static_cast<float>(
                (1.0 - cfg_.dirichletEpsilon) * combinedByIdx[presentIdx[k]] + cfg_.dirichletEpsilon * nn);
        }
    }

    // Opponent-model blend when simulating the opponent's own decision.
    if (opponentModel != nullptr && sim.ctx.mover != perspective_ && cfg_.opponentModelBlend > 0.0) {
        std::array<float, kNumAtomicActions> empirical{};
        if (opponentModel->empiricalDistributionOver(presentIdx, empirical)) {
            for (int idx : presentIdx) {
                combinedByIdx[idx] = static_cast<float>(
                    (1.0 - cfg_.opponentModelBlend) * combinedByIdx[idx] + cfg_.opponentModelBlend * empirical[idx]);
            }
        }
    }

    std::array<int, kNumAtomicActions> groupSize{};
    for (int idx : idxOf) groupSize[idx]++;

    node->children.reserve(rawActions.size());
    for (size_t i = 0; i < rawActions.size(); i++) {
        auto child = std::make_unique<MCTSNode>();
        child->action = rawActions[i];
        child->moverAtNode = sim.ctx.mover;
        child->parent = node;
        int idx = idxOf[i];
        child->prior = combinedByIdx[idx] / static_cast<float>(std::max(1, groupSize[idx]));
        child->wasAttackWhenGenerated =
            !child->action.isSpawn && sim.board.at(child->action.to).hasFaction(otherFaction(sim.ctx.mover));
        if (!child->action.isSpawn) {
            const Tile& src = sim.board.at(child->action.from);
            int ord = 0;
            for (int k = 0; k < src.count; k++) {
                const Card& c = src.cards[k];
                if (c.owner != sim.ctx.mover) continue;
                if (c.rank == child->action.cardRank && c.suit == child->action.cardSuit) { child->moverOrdinal = static_cast<int8_t>(ord); break; }
                ord++;
            }
        }
        // Approximate, display-only turn bookkeeping — applyChildAction()
        // always recomputes the real outcome via applyAction()/
        // resolveAllCombats() during replay, so this cache is never load-bearing.
        int movesAfterGuess = child->action.isSpawn ? 0 : std::max(0, sim.ctx.movesRemaining - 1);
        bool turnEndsGuess = child->action.isSpawn || movesAfterGuess == 0;
        child->movesRemainingAfter = turnEndsGuess ? kMovesPerTurn : movesAfterGuess;
        child->toMoveAfter = turnEndsGuess ? otherFaction(sim.ctx.mover) : sim.ctx.mover;
        node->children.push_back(std::move(child));
    }
    node->expanded.store(true, std::memory_order_release);
}

float SearchTree::terminalValue(const Board& b) const {
    if (b.endCondition == EndCondition::RedWins) return perspective_ == Faction::Red ? 1.f : -1.f;
    if (b.endCondition == EndCondition::BlackWins) return perspective_ == Faction::Black ? 1.f : -1.f;
    return 0.f; // both flavors of draw
}

void SearchTree::finishTurnIncremental(SimContext& sim, Faction mover) const {
    // P0.3: combat can change the same square's plane vector differently for
    // each perspective (one side's friendly card is the other's enemy card),
    // so capture both before/after views and update both accumulators.
    std::array<std::vector<std::pair<Coordinate, std::array<float, kPlanesPerSquare>>>, 2> before;
    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            Coordinate c{static_cast<int8_t>(x), static_cast<int8_t>(y)};
            if (sim.board.at(c).hasFaction(Faction::Red) && sim.board.at(c).hasFaction(Faction::Black)) {
                for (int fi = 0; fi < 2; fi++)
                    before[static_cast<size_t>(fi)].push_back(
                        {c, squarePlaneVector(sim.board, c, static_cast<Faction>(fi), belief_, leafConcrete())});
            }
        }
    }
    resolveAllCombats(sim.board, mover);
    for (int fi = 0; fi < 2; fi++) {
        Faction f = static_cast<Faction>(fi);
        for (auto& pr : before[static_cast<size_t>(fi)]) {
            auto newP = squarePlaneVector(sim.board, pr.first, f, belief_, leafConcrete());
            network_->updateAccumulatorForSquare(sim.accFor(f), pr.second, newP, pr.first);
        }
    }
    if (!sim.board.isTerminal()) sim.ctx.resetForNewTurn(otherFaction(mover));
}

void SearchTree::applyChildAction(SimContext& sim, MCTSNode* child) const {
    Faction mover = sim.ctx.mover;
    auto updateBoth = [&](Coordinate sq, const std::array<std::array<float, kPlanesPerSquare>, 2>& oldP,
                          const std::array<std::array<float, kPlanesPerSquare>, 2>& newP) {
        for (int fi = 0; fi < 2; fi++) {
            Faction f = static_cast<Faction>(fi);
            network_->updateAccumulatorForSquare(sim.accFor(f), oldP[static_cast<size_t>(fi)],
                                                  newP[static_cast<size_t>(fi)], sq);
        }
    };
    if (child->action.isSpawn) {
        Rank spawnRank = RankVal::Joker;
        Suit spawnSuit = SuitVal::JokerSuit;
        int fi = factionIndex(mover);
        if (sim.futureCursor[fi] < sim.det.futureDraws[fi].size()) {
            spawnRank = sim.det.futureDraws[fi][sim.futureCursor[fi]].first;
            spawnSuit = sim.det.futureDraws[fi][sim.futureCursor[fi]].second;
            sim.futureCursor[fi]++;
        }
        std::array<std::array<float, kPlanesPerSquare>, 2> oldP, newP;
        for (int p = 0; p < 2; p++)
            oldP[static_cast<size_t>(p)] = squarePlaneVector(sim.board, child->action.to, static_cast<Faction>(p), belief_, leafConcrete());
        ApplyOutcome out = applyAction(sim.board, sim.ctx, child->action, spawnRank, spawnSuit);
        for (int p = 0; p < 2; p++)
            newP[static_cast<size_t>(p)] = squarePlaneVector(sim.board, child->action.to, static_cast<Faction>(p), belief_, leafConcrete());
        updateBoth(child->action.to, oldP, newP);
        if (out.turnEnded) finishTurnIncremental(sim, mover);
    } else {
        std::array<std::array<float, kPlanesPerSquare>, 2> oldFrom, newFrom, oldTo, newTo;
        for (int p = 0; p < 2; p++) {
            Faction f = static_cast<Faction>(p);
            oldFrom[static_cast<size_t>(p)] = squarePlaneVector(sim.board, child->action.from, f, belief_, leafConcrete());
            oldTo[static_cast<size_t>(p)] = squarePlaneVector(sim.board, child->action.to, f, belief_, leafConcrete());
        }
        Action act = child->action;
        if (cfg_.remapHiddenMoves) remapMovingCard(sim.board, sim.ctx, act, child->moverOrdinal);
        ApplyOutcome out = applyAction(sim.board, sim.ctx, act);
        for (int p = 0; p < 2; p++) {
            Faction f = static_cast<Faction>(p);
            newFrom[static_cast<size_t>(p)] = squarePlaneVector(sim.board, child->action.from, f, belief_, leafConcrete());
            newTo[static_cast<size_t>(p)] = squarePlaneVector(sim.board, child->action.to, f, belief_, leafConcrete());
        }
        updateBoth(child->action.from, oldFrom, newFrom);
        updateBoth(child->action.to, oldTo, newTo);
        if (out.turnEnded) finishTurnIncremental(sim, mover);
    }
}

void SearchTree::runOneIteration(std::mt19937& rng, std::atomic<int>& iterCounter, TranspositionTable& localTT) {
    SimContext sim;
    sim.det = determinize(trueBoard_, perspective_, belief_, rng, cfg_.omniscient);
    sim.board = sim.det.board;
    sim.ctx = rootCtx_;
    // P0.3: initialise both perspective accumulators. The leaf evaluator uses
    // sim.ctx.mover's accumulator; the other one is maintained for whenever
    // the turn flips during the rollout.
    for (int fi = 0; fi < 2; fi++)
        network_->refreshAccumulator(sim.board, static_cast<Faction>(fi), belief_, leafConcrete(),
                                      sim.accPreact[static_cast<size_t>(fi)]);

    root_->visits.fetch_add(1, std::memory_order_relaxed);
    std::vector<MCTSNode*> path;
    path.push_back(root_.get());
    MCTSNode* node = root_.get();

    while (true) {
        if (sim.board.isTerminal()) break;
        if (!node->expanded.load(std::memory_order_acquire) || node->children.empty()) break;

        MCTSNode* chosen = selectChild(node);
        if (!chosen) break;

        chosen->visits.fetch_add(1, std::memory_order_relaxed);
        atomicAddDouble(chosen->valueSum, -cfg_.virtualLoss);

        applyChildAction(sim, chosen);
        path.push_back(chosen);
        node = chosen;
    }

    float leafValue;
    if (sim.board.isTerminal()) {
        leafValue = terminalValue(sim.board);
    } else if (node->expanded.load(std::memory_order_acquire)) {
        // Reached a node that's already expanded with zero children (a
        // legitimate dead end — see rules.hpp — which the selection loop
        // above can't walk past) or lost a narrow race where another
        // thread expanded it between the loop's check and here. Either
        // way, no priors are needed, only a value — exactly the case a
        // thread-local value cache helps with, since without one this
        // dead-end case would otherwise re-run a full forward pass every
        // single time any iteration reaches it.
        uint64_t hash = zobrist_.hash(sim.board, sim.ctx.mover, sim.ctx.movesRemaining);
        float cached;
        if (localTT.probe(hash, cached, 0)) {
            leafValue = cached;
        } else {
            Faction evalMover = sim.ctx.mover;
            auto glob = globalFeatures(sim.board, evalMover, sim.ctx.movesRemaining, sim.ctx.mover, belief_, leafConcrete());
            Network::Output netOut = network_->forwardFromAccumulator(sim.accFor(evalMover), glob);
            float moverValue = netOut.wdl[0] - netOut.wdl[2];
            // TT contract (unchanged): values are stored root-relative.
            leafValue = (evalMover == perspective_) ? moverValue : -moverValue;
            localTT.store(hash, leafValue, 0);
        }
    } else {
        // The common case: a genuinely new leaf. ONE forward pass serves
        // both expand()'s priors and the backprop value — a prior version
        // of this function called the network a second time via a since-
        // removed evaluateLeaf(), silently doubling every expansion's cost
        // for no behavioral difference (both calls were deterministic
        // given the same input, so it was pure waste, not a correctness bug).
        //
        // P0.3: evaluate from the SIDE TO MOVE, not the root player. The
        // network's policy is then asked to rank the mover's legal actions
        // and g[23] is 1, matching every training example; the WDL is in
        // the mover's frame and is flipped back to root-relative for backup.
        Faction evalMover = sim.ctx.mover;
        auto glob = globalFeatures(sim.board, evalMover, sim.ctx.movesRemaining, sim.ctx.mover, belief_, leafConcrete());
        Network::Output netOut = network_->forwardFromAccumulator(sim.accFor(evalMover), glob);
        expand(node, sim, netOut, rng);
        float moverValue = netOut.wdl[0] - netOut.wdl[2];
        leafValue = (evalMover == perspective_) ? moverValue : -moverValue;
        uint64_t hash = zobrist_.hash(sim.board, sim.ctx.mover, sim.ctx.movesRemaining);
        localTT.store(hash, leafValue, 0);
    }

    double rootContribution = (path[0]->moverAtNode == perspective_) ? leafValue : -leafValue;
    atomicAddDouble(path[0]->valueSum, rootContribution);
    for (size_t i = 1; i < path.size(); i++) {
        double contribution = (path[i]->moverAtNode == perspective_) ? leafValue : -leafValue;
        atomicAddDouble(path[i]->valueSum, contribution + cfg_.virtualLoss);
    }

    iterCounter.fetch_add(1, std::memory_order_relaxed);
}

void SearchTree::workerLoop(uint64_t seed, std::atomic<bool>& stop, std::atomic<int>& iterCounter) {
    std::mt19937 rng(seed);
    // Thread-local: never shared, so it needs no locking at all. Small
    // (1MB) since each thread gets its own — see the header comment on
    // runOneIteration's localTT parameter for what it caches and why.
    TranspositionTable localTT(1);
    while (!stop.load(std::memory_order_relaxed)) {
        runOneIteration(rng, iterCounter, localTT);
    }
}

void SearchTree::expandRootWithDirichletIfNeeded() {
    if (!root_->expanded.load(std::memory_order_acquire)) {
        SimContext sim;
        sim.det = determinize(trueBoard_, perspective_, belief_, masterRng_, cfg_.omniscient);
        sim.board = sim.det.board;
        sim.ctx = rootCtx_;
        for (int fi = 0; fi < 2; fi++)
            network_->refreshAccumulator(sim.board, static_cast<Faction>(fi), belief_, leafConcrete(),
                                          sim.accPreact[static_cast<size_t>(fi)]);
        Network::Output netOut;
        if (cfg_.fogRootPriors) {
            // P0.4a: priors from the belief-weighted root features, the same
            // mode as training and quickFogEval(), not one concrete world.
            auto sparse = fullPieceSquareFeatures(sim.board, perspective_, belief_, false);
            auto glob = globalFeatures(sim.board, perspective_, sim.ctx.movesRemaining, sim.ctx.mover, belief_, false);
            netOut = network_->forward(sparse, glob, nullptr);
        } else {
            auto glob = globalFeatures(sim.board, perspective_, sim.ctx.movesRemaining, sim.ctx.mover, belief_, leafConcrete());
            netOut = network_->forwardFromAccumulator(sim.accFor(perspective_), glob);
        }
        expand(root_.get(), sim, netOut, masterRng_); // applies Dirichlet noise internally (node == root_.get())
        return;
    }
    if (root_->children.empty()) return;
    // Root was promoted from a previously-expanded non-root node via
    // advanceRoot() (subtree reuse): its children's priors were set without
    // root-level noise back when they were created. Mix noise in once now,
    // so this move's search still benefits from exploration diversity.
    std::gamma_distribution<double> gamma(cfg_.dirichletAlpha, 1.0);
    std::vector<double> noise(root_->children.size());
    double sum = 0;
    for (auto& n : noise) { n = std::max(1e-6, gamma(masterRng_)); sum += n; }
    for (size_t i = 0; i < root_->children.size(); i++) {
        double nn = noise[i] / sum;
        auto& c = root_->children[i];
        c->prior = static_cast<float>((1.0 - cfg_.dirichletEpsilon) * c->prior + cfg_.dirichletEpsilon * nn);
    }
}

SearchTree::SearchResult SearchTree::search() {
    // Immediate forced-win shortcut, matching hybrid_engine_3.hpp's
    // moveCreatesImmediateWin(): if any legal action right now ends the game
    // in the root player's favor, take it without spending any search
    // budget. A real gap in this engine before this fix — it relied on MCTS
    // *discovering* forced wins via exact terminal-value backup, which is
    // reliable given enough iterations but, unlike an explicit check, isn't
    // guaranteed with a small budget or unhelpful priors.
    {
        auto legalNow = generateLegalActions(trueBoard_, rootCtx_);
        for (auto& a : legalNow) {
            Board trial = trueBoard_;
            TurnContext trialCtx = rootCtx_;
            Rank sr = RankVal::Nine;
            Suit ss = suitsOf(rootCtx_.mover)[0];
            ApplyOutcome outcome = applyAction(trial, trialCtx, a, sr, ss);
            if (outcome.turnEnded) resolveAllCombats(trial, rootCtx_.mover);
            bool weWin = (trial.endCondition == EndCondition::RedWins && perspective_ == Faction::Red) ||
                         (trial.endCondition == EndCondition::BlackWins && perspective_ == Faction::Black);
            if (weWin) {
                SearchResult forced;
                forced.bestAction = a;
                forced.visitPolicy[a.atomicIndex()] = 1.0f;
                forced.tacticalVisitPolicy[a.atomicIndex()] = 1.0f;
                forced.rootValueEstimate = 1.0f;
                forced.rootTacticalityGate = 1.0f;
                forced.tacticalVisitFraction = 1.0f;
                forced.totalIterations = 0;
                return forced;
            }
        }
    }

    expandRootWithDirichletIfNeeded();

    std::atomic<bool> stop{false};
    std::atomic<int> iterCounter{0};
    auto startTime = std::chrono::steady_clock::now();

    if (cfg_.simsBase > 0) {
        runBySimCount(iterCounter);
    } else {
    std::vector<std::thread> workers;
    int nThreads = std::max(1, cfg_.numThreads);
    workers.reserve(nThreads);
    for (int t = 0; t < nThreads; t++) {
        uint64_t seed = masterRng_(); // drawn on this (single) thread before spawning — no data race
        workers.emplace_back([this, &stop, &iterCounter, seed]() { workerLoop(seed, stop, iterCounter); });
    }

    // Dynamic time management ("budget searching"): keep sampling the root's
    // visit margin between the two best children. A clear leader well before
    // the base budget is spent lets us stop early; a close race at the base
    // budget's edge earns extra time, up to a hard cap.
    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        int elapsedMs = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime).count());
        int iters = iterCounter.load(std::memory_order_relaxed);

        if (elapsedMs >= cfg_.hardCapMs) break;
        if (iters < cfg_.minIterationsBeforeTimeCheck) continue;

        int top = 0, second = 0;
        for (auto& c : root_->children) {
            int v = c->visits.load(std::memory_order_relaxed);
            if (v > top) { second = top; top = v; } else if (v > second) second = v;
        }
        int totalRootVisits = std::max(1, root_->visits.load(std::memory_order_relaxed));
        double margin = static_cast<double>(top - second) / totalRootVisits;

        if (elapsedMs >= cfg_.baseTimeMs) {
            if (margin < cfg_.extendIfMarginBelow) continue; // uncertain: keep going toward hardCapMs
            break;
        }
        if (elapsedMs >= cfg_.baseTimeMs * cfg_.stopEarlyMinFractionOfBase && margin > cfg_.stopEarlyIfMarginAbove) {
            break; // clearly settled: don't burn the rest of the budget
        }
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : workers) th.join();
    } // legacy wall-clock budget

    SearchResult result;
    result.totalIterations = iterCounter.load();
    result.rootValueEstimate = static_cast<float>(valueFromMoverPerspective(root_.get(), perspective_));

    int totalVisits = 0;
    for (auto& c : root_->children) totalVisits += c->visits.load(std::memory_order_relaxed);

    std::array<int, kNumAtomicActions> tacticalVisitSum{};
    tacticalVisitSum.fill(0);
    int tacticalTotal = 0;
    int maxVisits = -1;

    for (auto& c : root_->children) {
        int v = c->visits.load(std::memory_order_relaxed);
        int idx = c->action.atomicIndex();
        result.visitPolicy[idx] += static_cast<float>(v);
        if (c->wasAttackWhenGenerated) { tacticalVisitSum[idx] += v; tacticalTotal += v; }
        if (v > maxVisits) { maxVisits = v; result.bestAction = c->action; }
    }
    if (totalVisits > 0) for (auto& x : result.visitPolicy) x /= static_cast<float>(totalVisits);
    if (tacticalTotal > 0) {
        for (int i = 0; i < kNumAtomicActions; i++)
            result.tacticalVisitPolicy[i] = static_cast<float>(tacticalVisitSum[i]) / tacticalTotal;
    } else {
        result.tacticalVisitPolicy = result.visitPolicy; // no forcing moves were visited: fall back to the full policy
    }
    result.tacticalVisitFraction = totalVisits > 0 ? static_cast<float>(tacticalTotal) / totalVisits : 0.f;
    result.rootTacticalityGate = quickFogEval().tacticalityGate;

    // Early-turn move sampling for self-play data diversity (see SearchConfig::selectionTemperature). Only the
    // PLAYED action changes; visitPolicy / tacticalVisitPolicy above are the unmodified training targets.
    if (cfg_.selectionTemperature > 0.0 && trueBoard_.currentTurnNumber <= cfg_.temperatureTurns && totalVisits > 0) {
        const double inv = 1.0 / cfg_.selectionTemperature;
        std::vector<double> w(root_->children.size());
        double sum = 0.0;
        for (size_t i = 0; i < w.size(); i++) {
            w[i] = std::pow(static_cast<double>(std::max(0, root_->children[i]->visits.load(std::memory_order_relaxed))), inv);
            sum += w[i];
        }
        if (sum > 0.0) {
            std::uniform_real_distribution<double> u(0.0, sum);
            const double r = u(masterRng_);
            double acc = 0.0;
            size_t pick = w.size() - 1;
            for (size_t i = 0; i < w.size(); i++) {
                acc += w[i];
                if (w[i] > 0.0 && r < acc) { pick = i; break; }
            }
            result.bestAction = root_->children[pick]->action;
        }
    }
    return result;
}

double SearchTree::rootVisitMargin() const {
    int top = 0, second = 0;
    for (auto& c : root_->children) {
        int v = c->visits.load(std::memory_order_relaxed);
        if (v > top) { second = top; top = v; } else if (v > second) second = v;
    }
    int totalRootVisits = std::max(1, root_->visits.load(std::memory_order_relaxed));
    return static_cast<double>(top - second) / totalRootVisits;
}

void SearchTree::runBySimCount(std::atomic<int>& iterCounter) {
    const int base = cfg_.simsBase;
    const int cap = std::max(base, cfg_.simsHardCap);
    const int every = std::max(1, cfg_.simsCheckEvery);

    // The same three rules as the clock mode's loop, with iterations standing in for milliseconds.
    auto done = [&](int iters) {
        if (iters >= cap) return true;
        if (iters < cfg_.minIterationsBeforeTimeCheck) return false;
        const double margin = rootVisitMargin();
        if (iters >= base) return !(margin < cfg_.extendIfMarginBelow); // contested: keep going toward the cap
        return iters >= base * cfg_.stopEarlyMinFractionOfBase && margin > cfg_.stopEarlyIfMarginAbove;
    };

    const int nThreads = std::max(1, cfg_.numThreads);
    if (nThreads == 1) {
        // Inline: no thread, no polling, and the RNG stream is a pure function of the tree's seed.
        std::mt19937 rng(masterRng_());
        TranspositionTable localTT(1);
        for (;;) {
            runOneIteration(rng, iterCounter, localTT);
            const int iters = iterCounter.load(std::memory_order_relaxed);
            if (iters >= cap) break;
            if ((iters == base || iters % every == 0) && done(iters)) break;
        }
        return;
    }

    // Multi-threaded: the COUNT is bounded (up to a few iterations of overshoot while threads wind down), but
    // thread interleaving makes the result non-deterministic, exactly as in the clock mode.
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    workers.reserve(nThreads);
    for (int t = 0; t < nThreads; t++) {
        uint64_t seed = masterRng_();
        workers.emplace_back([this, &stop, &iterCounter, seed]() { workerLoop(seed, stop, iterCounter); });
    }
    while (!done(iterCounter.load(std::memory_order_relaxed))) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : workers) th.join();
}

} // namespace checards
