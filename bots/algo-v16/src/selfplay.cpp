#include "checards/selfplay.hpp"
#include <algorithm>
#include <iostream>
#include "checards/ts_actor.hpp"

namespace checards {

namespace {

// Soft WDL distribution from a scalar expected value in [-1, 1]. The
// searcher's rootValueEstimate is P(win) - P(loss); with no separate draw
// estimate the least-committal conversion is to put the remaining mass on
// the draw outcome. This is only a distillation target, not a claim that the
// search distinguishes wins from draws.
std::array<float, 3> wdlFromSearchValue(float v) {
    v = std::max(-1.f, std::min(1.f, v));
    const float win = v > 0.f ? v : 0.f;
    const float loss = v < 0.f ? -v : 0.f;
    return {win, std::max(0.f, 1.f - win - loss), loss};
}

std::array<float, 3> mixWdl(const std::array<float, 3>& a, const std::array<float, 3>& b, float t) {
    t = std::max(0.f, std::min(1.f, t));
    return {a[0] * (1.f - t) + b[0] * t, a[1] * (1.f - t) + b[1] * t, a[2] * (1.f - t) + b[2] * t};
}

} // namespace

void backfillOutcome(std::vector<TrainingExample>& examples, EndCondition end, float searchMix) {
    for (auto& ex : examples) {
        if (end == EndCondition::AbortedPlyLimit) {
            // Not a rules-based outcome (see the EndCondition comment in
            // board.hpp) — leaving wdlTarget at its default (all zeros)
            // rather than falling through to the loss-label branch below,
            // which would otherwise mislabel every example in the game as
            // a loss regardless of perspective. All-zero contributes
            // nothing to the value head's cross-entropy loss if this ever
            // does reach training, which is a safe (if not ideal) default.
            // TrainingHarness::runGames doesn't call this function at all
            // for AbortedPlyLimit games — it discards them before this
            // point — so this branch is a defensive fallback for any other
            // caller, not the primary safeguard.
            continue;
        }
        std::array<float, 3> outcome;
        if (end == EndCondition::DrawMutual || end == EndCondition::DrawInactivity) {
            outcome = {0.f, 1.f, 0.f};
        } else {
            bool won = (end == EndCondition::RedWins && ex.perspective == Faction::Red) ||
                        (end == EndCondition::BlackWins && ex.perspective == Faction::Black);
            outcome = won ? std::array<float, 3>{1.f, 0.f, 0.f} : std::array<float, 3>{0.f, 0.f, 1.f};
        }
        if (ex.hasSearchValue) {
            const auto search = wdlFromSearchValue(ex.searchValue);
            // A concrete-view example is conditioned on one hidden world;
            // the realised outcome is a sample from that world, while the
            // search value is the belief-consistent expectation we actually
            // want that view to learn.
            ex.wdlTarget = ex.concreteView ? search : mixWdl(outcome, search, searchMix);
        } else {
            ex.wdlTarget = outcome;
        }
    }
}

TrainingExample mirrorExample(const TrainingExample& ex) {
    TrainingExample m = ex; // global features, gate/material/territory/phase/wdl targets, perspective: all mirror-invariant
    m.sparse = mirrorPieceSquareFeatures(ex.sparse);
    // mirrorAtomicIndex is a bijection (an involution, in fact), so writing
    // every source slot to its mirrored destination fully overwrites the
    // copied arrays — no need to zero them first.
    for (int i = 0; i < kNumAtomicActions; i++) {
        int j = mirrorAtomicIndex(i);
        m.tacticalPolicy[j] = ex.tacticalPolicy[i];
        m.strategicPolicy[j] = ex.strategicPolicy[i];
    }
    return m;
}

void fillAuxiliaryTargets(TrainingExample& ex, const Board& trueBoard, Faction perspective) {
    float myMat = materialSum(trueBoard, perspective);
    float oppMat = materialSum(trueBoard, otherFaction(perspective));
    ex.materialTarget = std::tanh((myMat - oppMat) / 40.0f);
    ex.territoryTarget = territoryFraction(trueBoard, perspective);
    int phase = gamePhaseIndex(trueBoard);
    ex.phaseTarget = {phase == 0 ? 1.f : 0.f, phase == 1 ? 1.f : 0.f, phase == 2 ? 1.f : 0.f};
}

void backfillFinalAuxTargets(std::vector<TrainingExample>& examples, const Board& finalBoard) {
    for (auto& ex : examples) {
        if (ex.perspective == Faction::None) continue;
        float myMat = materialSum(finalBoard, ex.perspective);
        float oppMat = materialSum(finalBoard, otherFaction(ex.perspective));
        ex.materialTarget = std::tanh((myMat - oppMat) / 40.0f);
        ex.territoryTarget = territoryFraction(finalBoard, ex.perspective);
    }
}

namespace {
// P2.3: drop one-visit noise from a visit-count target. With fraction == 0
// this is a no-op, so legacy runs keep their exact targets.
void pruneVisitPolicy(std::array<float, kNumAtomicActions>& p, float fraction) {
    if (!(fraction > 0.0f)) return;
    float mx = 0.0f;
    for (float v : p) mx = std::max(mx, v);
    if (mx <= 0.0f) return;
    const float threshold = fraction * mx;
    float sum = 0.0f;
    for (float& v : p) {
        if (v < threshold) v = 0.0f;
        sum += v;
    }
    if (sum > 0.0f) for (float& v : p) v /= sum;
}
} // namespace

void AIActor::recordDecision(std::vector<TrainingExample>& out, const Board& trueBoard, const TurnContext& ctx) {
    const SearchTree::SearchResult& sr = player.lastSearchResult;
    const unsigned views = player.searchConfig.recordViews ? player.searchConfig.recordViews
                                                            : SearchConfig::kRecordFogView;
    const float prune = player.searchConfig.policyPruneFraction;

    auto fillRootTargets = [&](TrainingExample& ex) {
        if (player.lastDecisionHadPolicy) {
            ex.tacticalPolicy = sr.tacticalVisitPolicy;
            ex.strategicPolicy = sr.visitPolicy;
            pruneVisitPolicy(ex.tacticalPolicy, prune);
            pruneVisitPolicy(ex.strategicPolicy, prune);
            // Gate target: what fraction of the search's OWN attention went to
            // forcing/attacking actions, not "did a legal attack merely exist".
            // The latter is a much weaker, more permissive signal — in a game
            // where pieces spread across the board, *something* being technically
            // attackable is common even when attacking it would be a bad trade, so
            // training the gate on "any attack exists" teaches it to fire on
            // availability rather than merit. Search already did the work of
            // figuring out whether tactics were actually worth the tree's
            // attention; reuse that instead of a cheaper, weaker proxy.
            ex.gateTarget = sr.tacticalVisitFraction;
        } else {
            // P2.3 playout cap: a cheap search supplies a value target only.
            ex.tacticalPolicy.fill(0.f);
            ex.strategicPolicy.fill(0.f);
            ex.gateTarget = -1.f;
        }
        ex.searchValue = sr.rootValueEstimate;
        ex.hasSearchValue = true;
    };

    if (views & SearchConfig::kRecordFogView) {
        TrainingExample ex;
        ex.perspective = player.faction;
        ex.sparse = fullPieceSquareFeatures(trueBoard, player.faction, player.belief, false);
        ex.global = globalFeatures(trueBoard, player.faction, ctx.movesRemaining, ctx.mover, player.belief, false);
        fillRootTargets(ex);
        ex.inputMode = 0;
        ex.turnView = 0;
        fillAuxiliaryTargets(ex, trueBoard, player.faction);
        out.push_back(std::move(ex));
    }

    if (views & SearchConfig::kRecordConcreteView) {
        // P0.4b: one concrete determinization from the recording player's
        // belief, with the same search policy/gate targets. This is exactly
        // the input distribution the search evaluates leaves in (P0.3).
        Determinization det = determinize(trueBoard, player.faction, player.belief, player.recordingRng);
        TrainingExample ex;
        ex.perspective = player.faction;
        ex.sparse = fullPieceSquareFeatures(det.board, player.faction, player.belief, true);
        ex.global = globalFeatures(det.board, player.faction, ctx.movesRemaining, ctx.mover, player.belief, true);
        fillRootTargets(ex);
        ex.inputMode = 1;
        ex.turnView = 0;
        ex.concreteView = true;
        fillAuxiliaryTargets(ex, trueBoard, player.faction);
        out.push_back(std::move(ex));
    }

    if (views & SearchConfig::kRecordOpponentView) {
        // P0.3 leaves are evaluated from the side to move, including opponent
        // nodes. Record one concrete, value-only example for that side so the
        // diagnostic can measure the opponent-turn distribution and the value
        // head gets direct coverage there. Policy/gate targets are absent:
        // the root search's policy is not the opponent's policy.
        Faction opp = otherFaction(player.faction);
        // A concrete world from the *opponent's* information set: the
        // opponent's own cards are true, the recorder's hidden cards are
        // sampled from the same reveal-only pool. Using trueBoard with
        // concreteKnown=true here would leak the recorder's identities and
        // teach the value head an impossible input distribution.
        Determinization oppDet = determinize(trueBoard, opp, player.belief, player.recordingRng);
        TrainingExample ex;
        ex.perspective = opp;
        ex.sparse = fullPieceSquareFeatures(oppDet.board, opp, player.belief, true);
        // The opponent node that P0.3 evaluates is a fresh opponent turn, so
        // its global feature must say "opponent to move", not "player to move".
        // The board is still the pre-action position available to the
        // recorder; the root search value supplies the matching target.
        ex.global = globalFeatures(oppDet.board, opp, kMovesPerTurn, opp, player.belief, true);
        ex.tacticalPolicy.fill(0.f);
        ex.strategicPolicy.fill(0.f);
        ex.gateTarget = -1.f;
        ex.searchValue = -sr.rootValueEstimate; // zero-sum perspective flip
        ex.hasSearchValue = true;
        ex.inputMode = 1;
        ex.turnView = 1;
        ex.concreteView = true;
        fillAuxiliaryTargets(ex, trueBoard, opp);
        out.push_back(std::move(ex));
    }
}

namespace {
std::vector<Card> computeRemainingDrawPile(const Board& board, Faction f) {
    std::vector<Card> full = AIPlayer::fullPersonalDeck(f);
    std::vector<Card> remaining;
    int yStart = (f == Faction::Red) ? 0 : kBoardSize - kSetupBandRows;
    for (auto& c : full) {
        bool placed = false;
        for (int y = yStart; y < yStart + kSetupBandRows && !placed; y++)
            for (int x = 0; x < kBoardSize && !placed; x++)
                for (int i = 0; i < board.grid[x][y].count && !placed; i++) {
                    const Card& bc = board.grid[x][y].cards[i];
                    if (bc.rank == c.rank && bc.suit == c.suit && bc.owner == f) placed = true;
                }
        if (!placed) remaining.push_back(c);
    }
    return remaining;
}
} // namespace

EndCondition playGame(GameActor& redActor, GameActor& blackActor, std::mt19937& driverRng,
                       std::vector<TrainingExample>& outExamples, int maxPlies,
                       const std::atomic<bool>* cancel, int* pliesOut, Board* finalBoardOut, GameRecord* record) {
    Board board;
    redActor.performSetup(board);
    blackActor.performSetup(board);
    board.recomputeAcesAlive();

    std::vector<Card> realDeck[2];
    realDeck[factionIndex(Faction::Red)] = computeRemainingDrawPile(board, Faction::Red);
    realDeck[factionIndex(Faction::Black)] = computeRemainingDrawPile(board, Faction::Black);
    std::shuffle(realDeck[0].begin(), realDeck[0].end(), driverRng);
    std::shuffle(realDeck[1].begin(), realDeck[1].end(), driverRng);
    board.drawPileSize[0] = static_cast<int>(realDeck[0].size());
    board.drawPileSize[1] = static_cast<int>(realDeck[1].size());
    if (record) {
        *record = GameRecord{};
        record->initial = board;
        for (int f = 0; f < 2; f++)
            for (const Card& c : realDeck[f]) record->piles[f].push_back({c.rank, c.suit});
    }

    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red); // Red always moves first

    int plies = 0;
    while (board.endCondition == EndCondition::Ongoing && plies < maxPlies) {
        if (cancel && cancel->load(std::memory_order_relaxed)) break;
        GameActor& actor = (ctx.mover == Faction::Red) ? redActor : blackActor;
        Faction mover = ctx.mover;

        Action action = actor.chooseAction(board, ctx);
        if (actor.wantsTrainingData()) actor.recordDecision(outExamples, board, ctx);

        Rank spawnRank = RankVal::Joker;
        Suit spawnSuit = SuitVal::JokerSuit;
        if (action.isSpawn) {
            auto& pile = realDeck[factionIndex(mover)];
            if (!pile.empty()) { spawnRank = pile.back().rank; spawnSuit = pile.back().suit; pile.pop_back(); }
        }
        bool wasAttack = !action.isSpawn && board.at(action.to).hasFaction(otherFaction(mover));

        ApplyOutcome outcome = applyAction(board, ctx, action, spawnRank, spawnSuit);
        board.drawPileSize[factionIndex(mover)] = static_cast<int>(realDeck[factionIndex(mover)].size());
        board.totalPlies++;

        std::vector<CombatEvent> events;
        bool turnJustEnded = outcome.turnEnded;
        if (turnJustEnded) {
            events = resolveAllCombats(board, mover);
            if (!board.isTerminal()) {
                if (mover == Faction::Black) board.currentTurnNumber++;
                ctx.resetForNewTurn(otherFaction(mover));
            }
        }
        if (record) {
            GameRecordMove m;
            m.action = action;
            m.mover = mover;
            m.spawnRank = spawnRank;
            m.spawnSuit = spawnSuit;
            m.wasAttack = wasAttack;
            m.turnEnded = turnJustEnded;
            record->moves.push_back(m);
            for (const auto& ev : events) record->combats.push_back({plies, ev});
        }

        redActor.observe(action, wasAttack, mover, board, ctx, turnJustEnded ? &events : nullptr);
        blackActor.observe(action, wasAttack, mover, board, ctx, turnJustEnded ? &events : nullptr);

        plies++;
    }
    // Reaching this means Ongoing survived `maxPlies` total atomic actions
    // WITHOUT the real inactivity counter above ever tripping — which, by
    // construction, means combat kept happening periodically throughout
    // (every combat resets it to 0). That's the opposite of "inactive": it's
    // an unusually long, still-contested game hitting an engineering
    // safety net, not a rules-based draw. See the EndCondition comment in
    // board.hpp and TrainingHarness::runGames, which discards these rather
    // than training on a fabricated label.
    if (board.endCondition == EndCondition::Ongoing) board.endCondition = EndCondition::AbortedPlyLimit;
    if (record) {
        record->end = board.endCondition;
        record->plies = plies;
    }
    if (pliesOut) *pliesOut = plies;
    if (finalBoardOut) *finalBoardOut = board;
    return board.endCondition;
}

double TrainingHarness::runArenaMatch() {
    if (!bestNet) return 0.5; // defensive: only meaningful when arena gating is on
    SearchConfig arenaCfg = selfplayCfg;
    // An evaluation match measures actual strength, not exploration — same
    // reasoning as bench/play mode (see main.cpp): Dirichlet root noise is a
    // self-play data-diversity device and has no business here.
    arenaCfg.dirichletEpsilon = 0.0;

    int wins = 0, draws = 0;
    for (int i = 0; i < cfg.arenaGames; i++) {
        bool candidateIsRed = (i % 2 == 0);
        auto candidate = std::make_unique<AIActor>(candidateIsRed ? Faction::Red : Faction::Black, net, arenaCfg, rng());
        auto best = std::make_unique<AIActor>(candidateIsRed ? Faction::Black : Faction::Red, bestNet.get(), arenaCfg, rng());
        std::vector<TrainingExample> unused; // arena games are evaluation only, never training data
        EndCondition end = candidateIsRed ? playGame(*candidate, *best, rng, unused)
                                           : playGame(*best, *candidate, rng, unused);
        bool candidateWon = (candidateIsRed && end == EndCondition::RedWins) ||
                            (!candidateIsRed && end == EndCondition::BlackWins);
        bool candidateLost = (candidateIsRed && end == EndCondition::BlackWins) ||
                             (!candidateIsRed && end == EndCondition::RedWins);
        if (candidateWon) wins++;
        else if (!candidateLost) draws++; // DrawMutual/DrawInactivity/AbortedPlyLimit: no decisive result, half credit
    }
    arenaRoundsRun++;
    return (wins + 0.5 * draws) / static_cast<double>(std::max(1, cfg.arenaGames));
}

void TrainingHarness::trainCheckpoint(int steps, bool allowArena) {
    double lossSum = 0.0;
    int lossCount = 0;
    Network::LossBreakdown sumBd;
    for (int step = 0; step < steps; step++) {
        auto batch = buffer.sampleBatch(static_cast<size_t>(cfg.batchSize));
        if (batch.empty()) break;
        for (auto* ex : batch) {
            Network::Targets t;
            t.wdl = ex->wdlTarget;
            t.tacticalPolicy = ex->tacticalPolicy;
            t.strategicPolicy = ex->strategicPolicy;
            t.gate = ex->gateTarget;
            t.material = ex->materialTarget;
            t.territory = ex->territoryTarget;
            t.phase = ex->phaseTarget;
            Network::LossBreakdown bd;
            float loss = net->accumulateGradients(ex->sparse, ex->global, t, Network::LossWeights(), &bd);
            lossSum += loss;
            lossCount++;
            sumBd.total += bd.total;
            sumBd.value += bd.value;
            sumBd.tacticalPolicy += bd.tacticalPolicy;
            sumBd.strategicPolicy += bd.strategicPolicy;
            sumBd.gate += bd.gate;
            sumBd.material += bd.material;
            sumBd.territory += bd.territory;
            sumBd.phase += bd.phase;
        }
        net->applyGradients(cfg.learningRate, static_cast<int>(batch.size()));
    }
    if (lossCount > 0) {
        float inv = 1.0f / static_cast<float>(lossCount);
        lastCheckpointAvgLoss = static_cast<float>(lossSum / lossCount);
        lossHistory.push_back(lastCheckpointAvgLoss);
        Network::LossBreakdown avg;
        avg.total = sumBd.total * inv;
        avg.value = sumBd.value * inv;
        avg.tacticalPolicy = sumBd.tacticalPolicy * inv;
        avg.strategicPolicy = sumBd.strategicPolicy * inv;
        avg.gate = sumBd.gate * inv;
        avg.material = sumBd.material * inv;
        avg.territory = sumBd.territory * inv;
        avg.phase = sumBd.phase * inv;
        lastCheckpointLossBreakdown = avg;
        lossBreakdownHistory.push_back(avg);
    }
    net->save(cfg.checkpointPath); // always: latest candidate, useful for resuming/inspecting training

    if (allowArena && cfg.useArenaGating && bestNet) {
        double winRate = runArenaMatch();
        if (winRate >= cfg.arenaWinRateThreshold) {
            *bestNet = *net; // promote: candidate becomes the new self-play generator
            bestNet->save(cfg.bestModelPath);
            arenaPromotions++;
        }
        // else: bestNet unchanged; the candidate keeps training and gets re-evaluated next checkpoint
    }

}

void TrainingHarness::runGames(int numGames, const std::function<void(int, EndCondition, size_t)>& onGameDone) {
    auto roster = defaultPersonalityRoster();
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    selfplayCfg.recordViews = cfg.trainingViews;

    for (int g = 0; g < numGames; g++) {
        // The TS-engine coin is only flipped when that feature is on, so with it off the RNG stream
        // (and therefore every existing run's behaviour) is exactly what it was before.
        bool vsTs = false;
        if (cfg.tsOpponentFraction > 0.0) vsTs = coin(rng) < cfg.tsOpponentFraction;
        bool vsBaseline = !vsTs && (coin(rng) < cfg.baselineOpponentFraction);
        bool learnerIsRed = (g % 2 == 0);

        // With arena gating on, self-play DATA is generated by the last
        // network that actually earned promotion, not by whatever `net` is
        // mid-training — otherwise a regressing candidate would keep feeding
        // its own degraded play back into its own training data. Gradient
        // updates below always go to `net` (the candidate) regardless.
        Network* selfplayNet = (cfg.useArenaGating && bestNet) ? bestNet.get() : net;

        std::vector<TrainingExample> gameExamples;
        EndCondition end;

        if (vsTs) {
            lastGameOpponent = "ts-engine";
            try {
                TsBridge* bridge = tsBridge(0);
                TsActorOptions to;
                to.imitate = cfg.tsImitate;
                to.imitationKeepProb = cfg.tsImitationKeepFraction;
                to.labelSmoothing = cfg.tsLabelSmoothing;
                to.fast = cfg.tsBridge.fast;
                auto learner = std::make_unique<AIActor>(learnerIsRed ? Faction::Red : Faction::Black, selfplayNet, selfplayCfg, rng());
                auto opp = std::make_unique<TsEngineActor>(learnerIsRed ? Faction::Black : Faction::Red, bridge, to, rng());
                end = learnerIsRed ? playGame(*learner, *opp, rng, gameExamples) : playGame(*opp, *learner, rng, gameExamples);
            } catch (const TsBridgeError& e) {
                // The engine's per-game state is gone, so whatever happened after the failure was not the
                // TS engine playing. Throw the whole game (and its examples) away; the next TS game
                // restarts the bridge if it died.
                tsStats.aborted++;
                warn(std::string("game ") + std::to_string(g + 1) + " vs TS engine discarded: " + e.what());
                continue;
            }
        } else if (vsBaseline) {
            Personality p = roster[rng() % roster.size()];
            lastGameOpponent = std::string("baseline:") + p.name;
            auto learner = std::make_unique<AIActor>(learnerIsRed ? Faction::Red : Faction::Black, selfplayNet, selfplayCfg, rng());
            auto opp = std::make_unique<BaselineActor>(learnerIsRed ? Faction::Black : Faction::Red, p, rng());
            end = learnerIsRed ? playGame(*learner, *opp, rng, gameExamples) : playGame(*opp, *learner, rng, gameExamples);
        } else {
            lastGameOpponent = "self-play";
            auto redA = std::make_unique<AIActor>(Faction::Red, selfplayNet, selfplayCfg, rng());
            auto blackA = std::make_unique<AIActor>(Faction::Black, selfplayNet, selfplayCfg, rng());
            end = playGame(*redA, *blackA, rng, gameExamples);
        }

        if (end == EndCondition::AbortedPlyLimit) {
            // Not a rules-based outcome (board.hpp) — discard rather than
            // train on a fabricated win/loss/draw label.
            discardedAbortedGames++;
            if (onGameDone) onGameDone(g, end, 0);
            continue;
        }

        if (vsTs) {
            bool learnerWon = (learnerIsRed && end == EndCondition::RedWins) || (!learnerIsRed && end == EndCondition::BlackWins);
            bool learnerLost = (learnerIsRed && end == EndCondition::BlackWins) || (!learnerIsRed && end == EndCondition::RedWins);
            tsStats.games++;
            if (learnerWon) tsStats.wins++;
            else if (learnerLost) tsStats.losses++;
            else tsStats.draws++;
        }

        backfillOutcome(gameExamples, end, cfg.valueSearchMix);
        size_t nExamples = gameExamples.size(); // reported to onGameDone as "recorded this game", pre-augmentation

        if (cfg.useSymmetryAugmentation) {
            size_t original = gameExamples.size();
            gameExamples.reserve(original * 2);
            for (size_t i = 0; i < original; i++) gameExamples.push_back(mirrorExample(gameExamples[i]));
        }

        buffer.addGame(gameExamples);
        gamesPlayed++;

        if (gamesPlayed % cfg.checkpointEveryGames == 0) trainCheckpoint(cfg.trainStepsPerCheckpoint, /*allowArena=*/true);

        if (onGameDone) onGameDone(g, end, nExamples);
    }
}

// ---------------------------------------------------------------------------
// TypeScript engine support
// ---------------------------------------------------------------------------
TrainingHarness::~TrainingHarness() = default;

void TrainingHarness::warn(const std::string& msg) {
    if (onWarning) onWarning(msg);
    else std::cerr << "[warn] " << msg << "\n";
}

TsBridge* TrainingHarness::tsBridge(int slot) {
    if (slot < 0 || slot > 1) throw TsBridgeError("tsBridge: slot must be 0 or 1");
    auto& b = tsBridges_[slot];
    if (!b) b = std::make_unique<TsBridge>(cfg.tsBridge);
    if (!b->running()) {
        std::string err;
        if (!b->start(&err)) throw TsBridgeError("cannot start the TS engine bridge: " + err);
    }
    return b.get();
}

bool TrainingHarness::preflightTsBridge(std::string* err) {
    try {
        tsBridge(0);
        return true;
    } catch (const TsBridgeError& e) {
        if (err) *err = e.what();
        return false;
    }
}

ImitationAgreement measureImitationAgreement(const Network& net, const std::vector<TrainingExample>& examples) {
    ImitationAgreement a;
    for (const auto& ex : examples) {
        // The engine's move is the argmax of its (label-smoothed) target; the legal moves are the target's support.
        int expert = 0;
        int legalCount = 0;
        for (int i = 0; i < kNumAtomicActions; i++) {
            if (ex.strategicPolicy[static_cast<size_t>(i)] > 0.f) legalCount++;
            if (ex.strategicPolicy[static_cast<size_t>(i)] > ex.strategicPolicy[static_cast<size_t>(expert)]) expert = i;
        }
        if (legalCount < 2) continue; // smoothing 0 (no legal-set information) or a forced move: nothing to measure
        Network::Output out = net.forward(ex.sparse, ex.global);
        auto tactical = softmaxArr(out.tacticalLogits);
        auto strategic = softmaxArr(out.strategicLogits);
        const float g = out.tacticalityGate;
        double sum = 0.0, best = -1.0;
        int bestIdx = -1;
        for (int i = 0; i < kNumAtomicActions; i++) {
            if (ex.strategicPolicy[static_cast<size_t>(i)] <= 0.f) continue;
            double p = g * tactical[static_cast<size_t>(i)] + (1.f - g) * strategic[static_cast<size_t>(i)];
            sum += p;
            if (p > best) { best = p; bestIdx = i; }
        }
        a.positions++;
        if (bestIdx == expert) a.top1++;
        a.meanProbOnExpert += sum > 0.0 ? (g * tactical[static_cast<size_t>(expert)] + (1.f - g) * strategic[static_cast<size_t>(expert)]) / sum : 0.0;
        a.meanChance += 1.0 / legalCount;
    }
    if (a.positions > 0) {
        a.meanProbOnExpert /= a.positions;
        a.meanChance /= a.positions;
    }
    return a;
}

void TrainingHarness::runTsTeacherGames(int numGames, const TsTeacherConfig& tc,
                                        const std::function<void(int, EndCondition, size_t)>& onGameDone) {
    auto roster = defaultPersonalityRoster();
    std::uniform_real_distribution<double> coin(0.0, 1.0);

    for (int g = 0; g < numGames; g++) {
        bool vsBaseline = coin(rng) < tc.vsBaselineFraction;
        bool tsIsRed = (g % 2 == 0);

        TsActorOptions to;
        to.imitate = true; // the whole point of this mode
        to.imitationKeepProb = cfg.tsImitationKeepFraction;
        to.labelSmoothing = cfg.tsLabelSmoothing;
        to.exploreProb = tc.exploreProb;
        to.fast = cfg.tsBridge.fast;

        std::vector<TrainingExample> gameExamples;
        EndCondition end;
        try {
            if (vsBaseline) {
                Personality p = roster[rng() % roster.size()];
                lastGameOpponent = std::string("ts-engine vs baseline:") + p.name;
                auto ts = std::make_unique<TsEngineActor>(tsIsRed ? Faction::Red : Faction::Black, tsBridge(0), to, rng());
                auto opp = std::make_unique<BaselineActor>(tsIsRed ? Faction::Black : Faction::Red, p, rng());
                end = tsIsRed ? playGame(*ts, *opp, rng, gameExamples) : playGame(*opp, *ts, rng, gameExamples);
            } else {
                lastGameOpponent = "ts-engine vs ts-engine";
                // Two processes: the engine keeps process-global state, so one process cannot play both sides.
                auto redTs = std::make_unique<TsEngineActor>(Faction::Red, tsBridge(0), to, rng());
                auto blackTs = std::make_unique<TsEngineActor>(Faction::Black, tsBridge(1), to, rng());
                end = playGame(*redTs, *blackTs, rng, gameExamples);
            }
        } catch (const TsBridgeError& e) {
            tsStats.aborted++;
            warn(std::string("teacher game ") + std::to_string(g + 1) + " discarded: " + e.what());
            continue;
        }

        if (end == EndCondition::AbortedPlyLimit) {
            discardedAbortedGames++;
            if (onGameDone) onGameDone(g, end, 0);
            continue;
        }

        backfillOutcome(gameExamples, end);
        size_t nExamples = gameExamples.size();
        // Held-out progress measure: score the network on this game BEFORE it trains on it.
        lastImitationAgreement = measureImitationAgreement(*net, gameExamples);
        imitationAgreementHistory.push_back(lastImitationAgreement);
        if (cfg.useSymmetryAugmentation) {
            size_t original = gameExamples.size();
            gameExamples.reserve(original * 2);
            for (size_t i = 0; i < original; i++) gameExamples.push_back(mirrorExample(gameExamples[i]));
        }
        buffer.addGame(gameExamples);
        gamesPlayed++;

        // No arena in pre-training: the point is to move the network toward the teacher, and an
        // arena of AIActor-vs-AIActor matches would just burn time measuring a network that is
        // being deliberately pulled somewhere new.
        if (gamesPlayed % tc.checkpointEveryGames == 0) trainCheckpoint(tc.trainStepsPerCheckpoint, /*allowArena=*/false);

        if (onGameDone) onGameDone(g, end, nExamples);
    }
}

} // namespace checards
