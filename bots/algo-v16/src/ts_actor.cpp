#include "checards/ts_actor.hpp"

#include <algorithm>
#include <iostream>
#include <set>

namespace checards {

TsEngineActor::TsEngineActor(Faction f, TsBridge* bridge, TsActorOptions opts, uint64_t seed)
    : faction_(f), bridge_(bridge), opts_(opts), rng_(seed) {
    belief_.resetForNewGame();
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------
bool TsEngineActor::validSetup(const Board& board, const std::vector<TsSetupPlacement>& plan, std::string* why) const {
    auto bad = [&](const std::string& m) { if (why) *why = m; return false; };
    if (static_cast<int>(plan.size()) != kStartingHand) return bad("expected " + std::to_string(kStartingHand) + " placements, got " + std::to_string(plan.size()));
    auto suits = suitsOf(faction_);
    std::set<int> squares;
    std::set<int> idents;
    int aces = 0;
    for (const auto& p : plan) {
        bool rankOk = p.rank == RankVal::Joker || p.rank == RankVal::Ace || (p.rank >= RankVal::Nine && p.rank <= RankVal::King);
        if (!rankOk) return bad("illegal rank " + std::to_string(static_cast<int>(p.rank)));
        bool suitOk = (p.rank == RankVal::Joker) ? (p.suit == SuitVal::JokerSuit) : (p.suit == suits[0] || p.suit == suits[1]);
        if (!suitOk) return bad("suit " + std::to_string(static_cast<int>(p.suit)) + " does not belong to this faction");
        if (!legalSetupSquare(board, faction_, p.at)) return bad("square (" + std::to_string(static_cast<int>(p.at.x)) + "," + std::to_string(static_cast<int>(p.at.y)) + ") is outside the setup zone or occupied");
        if (!squares.insert(squareIndex(p.at)).second) return bad("two cards on one square");
        if (!idents.insert(p.rank * 16 + p.suit).second) return bad("duplicate card");
        if (p.rank == RankVal::Ace) aces++;
    }
    if (aces != 2) return bad("both aces must be in the starting hand");
    return true;
}

std::vector<TsSetupPlacement> TsEngineActor::randomSetup(const Board& board) {
    std::vector<Card> deck = AIPlayer::fullPersonalDeck(faction_);
    std::vector<Card> aces, rest;
    for (auto& c : deck) (c.rank == RankVal::Ace ? aces : rest).push_back(c);
    std::shuffle(rest.begin(), rest.end(), rng_);
    std::vector<Card> hand = aces;
    for (int i = 0; i < kStartingHand - 2; i++) hand.push_back(rest[i]);
    int yStart = (faction_ == Faction::Red) ? 0 : kBoardSize - kSetupBandRows;
    std::vector<Coordinate> free;
    for (int y = yStart; y < yStart + kSetupBandRows; y++)
        for (int x = 0; x < kBoardSize; x++) {
            Coordinate c{static_cast<int8_t>(x), static_cast<int8_t>(y)};
            if (board.at(c).empty()) free.push_back(c);
        }
    std::shuffle(free.begin(), free.end(), rng_);
    std::vector<TsSetupPlacement> out;
    for (size_t i = 0; i < hand.size(); i++) out.push_back({hand[i].rank, hand[i].suit, free[i]});
    return out;
}

void TsEngineActor::performSetup(Board& board) {
    belief_.resetForNewGame();
    pendingLog_.clear();
    setupDoneJson_.clear();
    setupDoneEmitted_ = false;
    lastExpertValid_ = false;
    perturbedThisTurn_ = false;
    decisions_ = explored_ = setupFallbacks_ = 0;
    engineMs_ = 0.0;

    std::string err;
    if (!bridge_->newGame(faction_, opts_.fast, &err)) throw TsBridgeError("TS bridge new_game failed: " + err);

    std::vector<TsSetupPlacement> plan;
    uint32_t seed = static_cast<uint32_t>(rng_());
    std::string why;
    bool ok = bridge_->requestSetup(faction_, seed, plan, &err);
    if (ok && !validSetup(board, plan, &why)) { ok = false; err = "engine proposed an illegal formation: " + why; }
    if (!ok) {
        // The engine has not seen a position yet, so a failed/illegal setup request does not corrupt the
        // game the way a mid-game failure would. Degrade to a random legal setup — loudly, and counted.
        if (!bridge_->running()) throw TsBridgeError("TS bridge died during setup: " + err);
        setupFallbacks_++;
        std::cerr << "[ts] WARNING: using a random setup instead of the engine's (" << err << ")\n";
        plan = randomSetup(board);
        lastVariant_ = -1;
    }
    for (const auto& p : plan) {
        Card c(p.rank, p.suit, faction_, /*initial=*/true);
        board.at(p.at).push(c);
    }
    board.drawPileSize[factionIndex(faction_)] = kPersonalDeck - kStartingHand; // 6
    // Black sets up second, so its board already holds Red's squares here and this snapshot is
    // complete. Red's snapshot is refreshed on its first decision (see chooseAction).
    setupDoneJson_ = tsSetupDoneEventJson(board);
}

// ---------------------------------------------------------------------------
// Decisions
// ---------------------------------------------------------------------------
Action TsEngineActor::chooseAction(const Board& trueBoard, const TurnContext& ctx) {
    std::vector<Action> legal = generateLegalActions(trueBoard, ctx);
    if (legal.empty()) throw TsBridgeError("TS side has no legal action");

    if (!setupDoneEmitted_) {
        // On the very first ply of the game the board is exactly the post-setup board (this is what
        // Red sees; Black captured its complete snapshot in performSetup).
        if (trueBoard.totalPlies == 0 || setupDoneJson_.empty()) setupDoneJson_ = tsSetupDoneEventJson(trueBoard);
        pendingLog_.insert(pendingLog_.begin(), setupDoneJson_);
        setupDoneEmitted_ = true;
    }
    if (ctx.movesRemaining == kMovesPerTurn) perturbedThisTurn_ = false;
    skipRecord_ = perturbedThisTurn_; // after an exploratory move the engine's remaining plan for this turn is stale

    std::string logJson = "[";
    for (size_t i = 0; i < pendingLog_.size(); i++) {
        if (i) logJson += ",";
        logJson += pendingLog_[i];
    }
    logJson += "]";

    TsActReply rep;
    std::string err;
    if (!bridge_->requestAct(tsStateJson(trueBoard, ctx, faction_, legal), logJson, rep, &err))
        throw TsBridgeError("TS engine decision failed: " + err);
    pendingLog_.clear();
    if (rep.actionIndex < 0 || rep.actionIndex >= static_cast<int>(legal.size()))
        throw TsBridgeError("TS engine returned action index " + std::to_string(rep.actionIndex) + " outside 0.." +
                            std::to_string(legal.size() - 1));

    decisions_++;
    engineMs_ += rep.engineMs;
    lastExpert_ = legal[static_cast<size_t>(rep.actionIndex)];
    lastExpertValid_ = true;

    Action executed = lastExpert_;
    if (opts_.exploreProb > 0.0) {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (u(rng_) < opts_.exploreProb) {
            executed = legal[rng_() % legal.size()];
            explored_++;
            perturbedThisTurn_ = true;
        }
    }
    return executed;
}

void TsEngineActor::observe(const Action& action, bool, Faction mover, const Board& boardAfter, const TurnContext&,
                            const std::vector<CombatEvent>* events) {
    if (events) {
        for (const auto& ev : *events) {
            for (const auto& c : ev.attackerCards) belief_.onReveal(c.rank, c.suit, c.owner);
            for (const auto& c : ev.defenderCards) belief_.onReveal(c.rank, c.suit, c.owner);
        }
    }
    pendingLog_.push_back(tsActEventJson(action, mover, faction_, boardAfter, events));
}

// ---------------------------------------------------------------------------
// Imitation data
// ---------------------------------------------------------------------------
// Policy targets for "the engine chose `expert` among `legal`":
//   strategic = label-smoothed one-hot over the legal ATOMIC indices (several concrete
//               actions can share an index when stacked cards move from one square).
//   tactical  = the same restricted to forcing (attacking) actions when the expert's
//               choice is forcing; otherwise it falls back to the strategic target —
//               exactly the convention SearchTree::search() uses for visit counts.
//   gate      = the strategic probability mass sitting on forcing actions, the analogue
//               of "fraction of search visits that went to forcing moves".
void TsEngineActor::buildImitationTargets(TrainingExample& ex, const Board& trueBoard, Faction mover,
                                          const std::vector<Action>& legal, const Action& expert, float smoothing) {
    Faction opp = otherFaction(mover);
    std::set<int> all, forcing;
    for (const auto& a : legal) {
        int idx = a.atomicIndex();
        all.insert(idx);
        if (!a.isSpawn && trueBoard.at(a.to).hasFaction(opp)) forcing.insert(idx);
    }
    const int e = expert.atomicIndex();
    all.insert(e); // defensive: the expert's own choice is always representable
    const bool expertForcing = !expert.isSpawn && trueBoard.at(expert.to).hasFaction(opp);
    if (expertForcing) forcing.insert(e);

    auto smoothed = [&](const std::set<int>& support, std::array<float, kNumAtomicActions>& dst) {
        dst.fill(0.f);
        const float n = static_cast<float>(support.size());
        for (int i : support) dst[static_cast<size_t>(i)] = smoothing / n;
        dst[static_cast<size_t>(e)] += 1.f - smoothing;
    };
    smoothed(all, ex.strategicPolicy);
    if (expertForcing) smoothed(forcing, ex.tacticalPolicy);
    else ex.tacticalPolicy = ex.strategicPolicy;

    float gate = 0.f;
    for (int i : forcing) gate += ex.strategicPolicy[static_cast<size_t>(i)];
    ex.gateTarget = std::min(1.f, gate);
}

void TsEngineActor::recordDecision(std::vector<TrainingExample>& out, const Board& trueBoard, const TurnContext& ctx) {
    if (!opts_.imitate || !lastExpertValid_ || skipRecord_) return;
    if (opts_.imitationKeepProb < 1.0) {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (u(rng_) >= opts_.imitationKeepProb) return;
    }
    TrainingExample ex;
    ex.perspective = faction_;
    ex.sparse = fullPieceSquareFeatures(trueBoard, faction_, belief_, false);
    ex.global = globalFeatures(trueBoard, faction_, ctx.movesRemaining, ctx.mover, belief_, false);
    buildImitationTargets(ex, trueBoard, faction_, generateLegalActions(trueBoard, ctx), lastExpert_, opts_.labelSmoothing);
    fillAuxiliaryTargets(ex, trueBoard, faction_);
    out.push_back(std::move(ex));
}

} // namespace checards
