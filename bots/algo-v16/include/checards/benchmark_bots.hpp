#pragma once
// =============================================================================
// benchmark_bots.hpp — the fixed, hand-written rungs of the benchmark ladder.
//
// These are EVALUATION-ONLY opponents. They are never selected by the trainer
// for data generation, and they never appear in hidden panels. Both bots use
// exactly the same information set as a real player:
//   * only the public board plus their own BeliefState,
//   * every hidden card is filled in by belief.hpp's determinize(), which
//     samples jointly-consistent worlds without replacement.
// There is no `omniscient` path here on purpose; the only fair-fog oracle is a
// separate, later diagnostic (see PLAN_V5.md).
//
// The ladder (weak -> strong):
//   bot:<personality>   baseline_bots.hpp, one determinized sample + 1-ply
//   bench:tactical-1    K-world 1-ply lookahead, deterministic argmax
//   bench:tactical-2    K-world 2-ply reply search + explicit ace safety
//   bench:mcts-<N>      flat root MCTS with N freshly determinized playouts/decision
//   bench:belief-<N>    fixed-particle (shared-world) MCTS with N playouts/decision
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "checards/action.hpp"
#include "checards/belief.hpp"
#include "checards/board.hpp"
#include "checards/combat.hpp"
#include "checards/rules.hpp"
#include "checards/types.hpp"

namespace checards {

// ---------------------------------------------------------------------------
// Hand-written evaluation, in combat-value units (Ace/Joker = 1 in combat,
// but an Ace is worth far more than its combat sum because losing it loses
// the game — see board.hpp's acesAlive). Positive = good for `side`.
// ---------------------------------------------------------------------------
inline double benchmarkEvaluate(const Board& b, Faction side) {
    Faction opp = otherFaction(side);
    if (b.endCondition == EndCondition::RedWins) return side == Faction::Red ? 1e6 : -1e6;
    if (b.endCondition == EndCondition::BlackWins) return side == Faction::Black ? 1e6 : -1e6;
    if (b.endCondition == EndCondition::DrawMutual || b.endCondition == EndCondition::DrawInactivity ||
        b.endCondition == EndCondition::AbortedPlyLimit)
        return 0.0;

    double score = 0.0;
    const int oppHome = Board::homeRow(opp);
    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            const int mine = t.countOwner(side), theirs = t.countOwner(opp);
            for (int i = 0; i < t.count; i++) {
                const Card& c = t.cards[i];
                double v;
                if (c.rank == RankVal::Ace) {
                    v = 80.0;
                    if (mine == 1 && theirs == 0) v -= 50.0; // lone ace: one attack from death
                } else if (c.rank == RankVal::Joker) {
                    v = 55.0;
                } else {
                    v = static_cast<double>(c.rank) * 1.5;
                }
                score += (c.owner == side) ? v : -v;
            }
            if (mine > theirs) {
                score += 3.0;
                // pushing pieces toward the enemy home row is the only real
                // territorial objective in this game; central files connect faster.
                if (y == oppHome - (opp == Faction::Black ? 1 : -1)) score += 2.0;
                if (x >= 2 && x <= 4) score += 0.5;
            } else if (theirs > mine) {
                score -= 3.0;
            }
        }
    }
    return score;
}

inline double benchmarkSigmoid(double x) { return 1.0 / (1.0 + std::exp(-x / 60.0)); }

// Immediate combat swing of a move that has just landed on `tile`, computed
// by the same resolveCombat() the game uses. Used only as a rollout-policy
// tiebreak / one-ply bonus, never as a substitute for full resolution.
inline double benchmarkAttackSwing(const Tile& tile, Faction side) {
    Faction opp = otherFaction(side);
    StackSummary att = summarize(tile, side), def = summarize(tile, opp);
    if (att.count == 0 || def.count == 0) return 0.0;
    CombatResult cr = resolveCombat(att, def);
    double s = 0.0;
    if (cr.defenderDies) s += def.sum;
    if (cr.attackerDies) s -= att.sum;
    return s;
}

// Explicit ace-safety term used by tactical-2 (not by tactical-1, so the two
// rungs stay comparable). A lone ace is only worth 1 in combat; the material
// term already discounts it, but a 2-ply search also needs to see that an
// adjacent enemy stack can remove it on the reply turn. Returns a penalty for
// every own lone ace that is currently attackable.
inline double benchmarkAceSafety(const Board& b, Faction side) {
    Faction opp = otherFaction(side);
    double score = 0.0;
    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            if (t.countAces(side) != 1 || t.countOwner(side) != 1) continue;
            const int defense = t.factionSum(side);
            bool threatened = false;
            for (int d = 0; d < kNumDirections && !threatened; d++) {
                const int nx = x + kDx[d], ny = y + kDy[d];
                if (nx < 0 || ny < 0 || nx >= kBoardSize || ny >= kBoardSize) continue;
                const Tile& n = b.grid[nx][ny];
                if (n.countOwner(opp) > 0 && n.factionSum(opp) > defense) threatened = true;
            }
            if (threatened) score -= 60.0;
        }
    }
    return score;
}

inline double benchmarkLeafEval(const Board& b, Faction side) {
    double v = benchmarkEvaluate(b, side);
    if (b.endCondition == EndCondition::Ongoing) v += benchmarkAceSafety(b, side);
    return v;
}

// Convenience: draw queues and board in one mutable world.
struct BenchWorld {
    Determinization det;
    TurnContext ctx;
};

// Applies one action inside `w`, consuming a future-draw card for spawns.
inline ApplyOutcome benchApply(BenchWorld& w, const Action& a, Faction mover, bool* hadDraw = nullptr) {
    if (hadDraw) *hadDraw = false;
    if (!a.isSpawn) return applyAction(w.det.board, w.ctx, a);
    const int fi = factionIndex(mover);
    Rank r = RankVal::Nine;
    Suit s = suitsOf(mover)[0];
    if (!w.det.futureDraws[fi].empty()) {
        r = w.det.futureDraws[fi].front().first;
        s = w.det.futureDraws[fi].front().second;
        w.det.futureDraws[fi].erase(w.det.futureDraws[fi].begin());
        if (hadDraw) *hadDraw = true;
    }
    return applyAction(w.det.board, w.ctx, a, r, s);
}

// Fast, eval-free policy used inside MCTS playouts: prefer a winning attack,
// then any attack, then forward/central movement. Ties are broken by the RNG
// so playouts explore different lines instead of repeating one deterministic
// rollout. This is deliberately not the benchmark's own move choice.
inline Action benchRolloutPolicy(const BenchWorld& w, Faction mover, std::mt19937& rng) {
    std::vector<Action> legal = generateLegalActions(w.det.board, w.ctx);
    if (legal.empty()) return Action{};
    std::vector<double> scores(legal.size(), 0.0);
    const int oppHome = Board::homeRow(otherFaction(mover));
    for (size_t i = 0; i < legal.size(); i++) {
        const Action& a = legal[i];
        if (a.isSpawn) { scores[i] = 1.0; continue; }
        const Tile& dst = w.det.board.at(a.to);
        BenchWorld sim = w;
        ApplyOutcome out = benchApply(sim, a, mover);
        if (out.turnEnded) resolveAllCombats(sim.det.board, mover);
        if (out.wasAttack) scores[i] += 40.0 + 10.0 * benchmarkAttackSwing(sim.det.board.at(a.to), mover);
        if (dst.countOwner(otherFaction(mover)) > 0) scores[i] += 25.0;
        const int forward = (oppHome > Board::homeRow(mover)) ? 1 : -1;
        scores[i] += 1.5 * static_cast<double>((a.to.y - a.from.y) * forward);
        if (a.to.y == oppHome - forward) scores[i] += 3.0; // one step before the enemy home row
        if (a.to.x >= 2 && a.to.x <= 4) scores[i] += 1.0;
        scores[i] += 0.001 * static_cast<double>(rng() % 1000);
    }
    size_t best = 0;
    for (size_t i = 1; i < scores.size(); i++) if (scores[i] > scores[best]) best = i;
    return legal[best];
}

class BenchmarkBot {
public:
    Faction faction;
    std::string name;
    std::mt19937 rng;
    int budget = 1;

    BenchmarkBot(Faction f, std::string n, uint64_t seed, int b)
        : faction(f), name(std::move(n)), rng(seed), budget(b) {}
    virtual ~BenchmarkBot() = default;

    virtual Action chooseAction(const Board& trueBoard, const TurnContext& ctx, const BeliefState& belief) = 0;
};

// K-world, one-ply lookahead with deterministic argmax. With K -> 1 this is a
// slightly stronger BaselineBot (same fair information set, no temperature).
class TacticalBot : public BenchmarkBot {
public:
    int worlds;

    TacticalBot(Faction f, uint64_t seed, int worlds_ = 24)
        : BenchmarkBot(f, "tactical-1", seed, worlds_), worlds(std::max(1, worlds_)) {}

    Action chooseAction(const Board& trueBoard, const TurnContext& ctx, const BeliefState& belief) override {
        std::vector<Action> legal = generateLegalActions(trueBoard, ctx);
        if (legal.empty()) return Action{};
        std::vector<double> sums(legal.size(), 0.0);
        for (int s = 0; s < worlds; s++) {
            Determinization det = determinize(trueBoard, faction, belief, rng);
            for (size_t i = 0; i < legal.size(); i++) {
                BenchWorld w{det, ctx};
                ApplyOutcome out = benchApply(w, legal[i], faction);
                if (out.turnEnded) resolveAllCombats(w.det.board, faction);
                double v = benchmarkEvaluate(w.det.board, faction);
                if (out.wasAttack && !out.turnEnded)
                    v += 20.0 * benchmarkAttackSwing(w.det.board.at(legal[i].to), faction);
                sums[i] += v;
            }
        }
        size_t best = 0;
        for (size_t i = 1; i < sums.size(); i++) {
            if (sums[i] > sums[best] || (sums[i] == sums[best] && legal[i].atomicIndex() < legal[best].atomicIndex()))
                best = i;
        }
        return legal[best];
    }
};

// Two-ply tactical rung: exact combat plus one reply turn. Every root action is
// scored by the WORST reply turn it allows. The reply's first atomic action is
// enumerated (attacks first, capped at maxReplies); the rest of that turn is
// finished with the cheap rollout policy, combat is resolved, and the leaf is
// evaluated with the explicit ace-exposure term. `worlds` joint particles are
// sampled once per decision.
class Tactical2Bot : public BenchmarkBot {
public:
    int worlds;
    int maxReplies;

    Tactical2Bot(Faction f, uint64_t seed, int worlds_ = 16, int maxReplies_ = 24)
        : BenchmarkBot(f, "tactical-2", seed, worlds_),
          worlds(std::max(1, worlds_)), maxReplies(std::max(1, maxReplies_)) {}

    Action chooseAction(const Board& trueBoard, const TurnContext& ctx, const BeliefState& belief) override {
        std::vector<Action> legal = generateLegalActions(trueBoard, ctx);
        if (legal.empty()) return Action{};
        if (legal.size() == 1) return legal[0];
        std::vector<double> sums(legal.size(), 0.0);
        const Faction opp = otherFaction(faction);
        for (int s = 0; s < worlds; s++) {
            Determinization det = determinize(trueBoard, faction, belief, rng);
            for (size_t i = 0; i < legal.size(); i++) {
                BenchWorld w{det, ctx};
                ApplyOutcome out = benchApply(w, legal[i], faction);
                double v;
                if (out.turnEnded) {
                    resolveAllCombats(w.det.board, faction);
                    v = benchmarkLeafEval(w.det.board, faction);
                } else {
                    w.ctx.resetForNewTurn(opp);
                    v = worstReplyTurn(w, opp);
                }
                sums[i] += v;
            }
        }
        size_t best = 0;
        for (size_t i = 1; i < sums.size(); i++) {
            if (sums[i] > sums[best] || (sums[i] == sums[best] && legal[i].atomicIndex() < legal[best].atomicIndex()))
                best = i;
        }
        return legal[best];
    }

private:
    double worstReplyTurn(BenchWorld w, Faction opp) {
        std::vector<Action> replies = generateLegalActions(w.det.board, w.ctx);
        if (replies.empty()) {
            resolveAllCombats(w.det.board, opp);
            return benchmarkLeafEval(w.det.board, faction);
        }
        if (replies.size() > static_cast<size_t>(maxReplies)) {
            // Punishing replies (landing on our cards) first; stable so a fixed
            // seed reproduces the same subset.
            std::stable_sort(replies.begin(), replies.end(), [&](const Action& a, const Action& b) {
                const bool aa = !a.isSpawn && w.det.board.at(a.to).countOwner(faction) > 0;
                const bool bb = !b.isSpawn && w.det.board.at(b.to).countOwner(faction) > 0;
                return aa > bb;
            });
            replies.resize(static_cast<size_t>(maxReplies));
        }
        double worst = 1e18;
        for (const Action& r : replies) {
            BenchWorld sim = w;
            ApplyOutcome out = benchApply(sim, r, opp);
            int guard = 0;
            while (!out.turnEnded && !sim.det.board.isTerminal() && guard++ < 4) {
                Action a = benchRolloutPolicy(sim, opp, rng);
                if (!a.to.valid()) break;
                out = benchApply(sim, a, opp);
            }
            if (!sim.det.board.isTerminal()) resolveAllCombats(sim.det.board, opp);
            const double v = benchmarkLeafEval(sim.det.board, faction);
            if (v < worst) worst = v;
        }
        return worst;
    }
};

// One MCTS playout: apply the root action, finish the turn with the cheap
// policy, give the opponent one reply turn in the same world, then evaluate.
// Shared by MctsBot (a fresh world per playout) and BeliefMctsBot (a fixed
// particle set), so the only difference between the two rungs is how the
// hidden information is sampled.
inline double benchMctsRollout(Faction faction, std::mt19937& rng, Determinization det, TurnContext ctx,
                               const Action& rootAction) {
    BenchWorld w{det, ctx};
    ApplyOutcome out = benchApply(w, rootAction, faction);
    if (out.turnEnded) resolveAllCombats(w.det.board, faction);
    // finish this turn with the cheap policy
    int guard = 0;
    while (!out.turnEnded && !w.det.board.isTerminal() && guard++ < 5) {
        Action a = benchRolloutPolicy(w, faction, rng);
        if (!a.to.valid()) break; // Action{} sentinel from an empty legal list
        out = benchApply(w, a, faction);
        if (out.turnEnded) resolveAllCombats(w.det.board, faction);
    }
    // one opponent reply turn, same world
    if (!w.det.board.isTerminal() && out.turnEnded) {
        Faction opp = otherFaction(faction);
        w.ctx.resetForNewTurn(opp);
        int oppPlies = 0;
        while (!w.det.board.isTerminal() && oppPlies++ < 5) {
            Action a = benchRolloutPolicy(w, opp, rng);
            if (!a.to.valid()) break;
            ApplyOutcome oo = benchApply(w, a, opp);
            if (oo.turnEnded) { resolveAllCombats(w.det.board, opp); break; }
        }
    }
    return benchmarkEvaluate(w.det.board, faction);
}

// Flat root MCTS over one turn's atomic actions. Each playout samples one
// belief-consistent world, selects a root action by UCB1, rolls the rest of
// the turn out with benchRolloutPolicy(), gives the opponent one reply turn in
// the same world, then backs up a sigmoid of the evaluator. The budget is in
// playouts (mcts-200 = 200 per decision), matching the name.
class MctsBot : public BenchmarkBot {
public:
    explicit MctsBot(Faction f, uint64_t seed, int playouts = 200)
        : BenchmarkBot(f, "mcts-" + std::to_string(playouts), seed, playouts), playouts_(std::max(2, playouts)) {}

    Action chooseAction(const Board& trueBoard, const TurnContext& ctx, const BeliefState& belief) override {
        std::vector<Action> legal = generateLegalActions(trueBoard, ctx);
        if (legal.empty()) return Action{};
        if (legal.size() == 1) return legal[0];
        const size_t n = legal.size();
        std::vector<int> visits(n, 0);
        std::vector<double> value(n, 0.0);
        int total = 0;
        const double c = 1.25;
        for (int t = 0; t < playouts_; t++) {
            size_t pick = 0;
            double bestUcb = -1e18;
            for (size_t i = 0; i < n; i++) {
                if (visits[i] == 0) { pick = i; break; }
                const double mean = value[i] / visits[i];
                const double ucb = mean + c * std::sqrt(std::log(static_cast<double>(total)) / visits[i]);
                if (ucb > bestUcb) { bestUcb = ucb; pick = i; }
            }
            Determinization det = determinize(trueBoard, faction, belief, rng);
            double result = benchmarkSigmoid(benchMctsRollout(faction, rng, std::move(det), ctx, legal[pick]));
            visits[pick]++;
            value[pick] += result;
            total++;
        }
        size_t best = 0;
        for (size_t i = 1; i < n; i++) {
            if (visits[i] > visits[best] || (visits[i] == visits[best] && value[i] > value[best])) best = i;
        }
        return legal[best];
    }

private:
    int playouts_;
};

// Fixed-particle belief MCTS: the ISMCTS counterpart of MctsBot. One joint
// particle set is sampled per decision and every playout reuses it, so action
// values are averaged over the same hidden worlds instead of re-drawing a
// world on each visit. This is the rung that tests whether the hidden-
// information handling, rather than raw playout count, is the bottleneck.
class BeliefMctsBot : public BenchmarkBot {
public:
    BeliefMctsBot(Faction f, uint64_t seed, int playouts = 800, int particles = 32)
        : BenchmarkBot(f, "belief-" + std::to_string(playouts), seed, playouts),
          playouts_(std::max(2, playouts)), particles_(std::max(2, particles)) {}

    Action chooseAction(const Board& trueBoard, const TurnContext& ctx, const BeliefState& belief) override {
        std::vector<Action> legal = generateLegalActions(trueBoard, ctx);
        if (legal.empty()) return Action{};
        if (legal.size() == 1) return legal[0];
        std::vector<Determinization> worlds;
        worlds.reserve(static_cast<size_t>(particles_));
        for (int i = 0; i < particles_; i++) worlds.push_back(determinize(trueBoard, faction, belief, rng));

        const size_t n = legal.size();
        std::vector<int> visits(n, 0);
        std::vector<double> value(n, 0.0);
        int total = 0;
        const double c = 1.25;
        for (int t = 0; t < playouts_; t++) {
            size_t pick = 0;
            double bestUcb = -1e18;
            for (size_t i = 0; i < n; i++) {
                if (visits[i] == 0) { pick = i; break; }
                const double mean = value[i] / visits[i];
                const double ucb = mean + c * std::sqrt(std::log(static_cast<double>(total)) / visits[i]);
                if (ucb > bestUcb) { bestUcb = ucb; pick = i; }
            }
            const Determinization& det = worlds[static_cast<size_t>(t) % worlds.size()];
            double result = benchmarkSigmoid(benchMctsRollout(faction, rng, det, ctx, legal[pick]));
            visits[pick]++;
            value[pick] += result;
            total++;
        }
        size_t best = 0;
        for (size_t i = 1; i < n; i++) {
            if (visits[i] > visits[best] || (visits[i] == visits[best] && value[i] > value[best])) best = i;
        }
        return legal[best];
    }

private:
    int playouts_;
    int particles_;
};

// Builds one of the benchmark bots by name. Returns nullptr for an unknown
// name, with `err` filled in. Supported: "tactical-1", "tactical-2",
// "mcts-<N>", "belief-<N>".
inline std::unique_ptr<BenchmarkBot> makeBenchmarkBot(const std::string& name, Faction f, uint64_t seed,
                                                      std::string* err = nullptr) {
    if (name == "tactical-1") return std::make_unique<TacticalBot>(f, seed);
    if (name == "tactical-2") return std::make_unique<Tactical2Bot>(f, seed);
    if (name.rfind("mcts-", 0) == 0) {
        int playouts = 200;
        try {
            playouts = std::stoi(name.substr(5));
        } catch (...) {
            if (err) *err = "mcts-: expected a playout count, e.g. mcts-200";
            return nullptr;
        }
        if (playouts < 2) {
            if (err) *err = "mcts-: playout count must be at least 2";
            return nullptr;
        }
        return std::make_unique<MctsBot>(f, seed, playouts);
    }
    if (name.rfind("belief-", 0) == 0) {
        int playouts = 800;
        try {
            playouts = std::stoi(name.substr(7));
        } catch (...) {
            if (err) *err = "belief-: expected a playout count, e.g. belief-800";
            return nullptr;
        }
        if (playouts < 2) {
            if (err) *err = "belief-: playout count must be at least 2";
            return nullptr;
        }
        return std::make_unique<BeliefMctsBot>(f, seed, playouts);
    }
    if (err) *err = "unknown benchmark bot '" + name + "' (try tactical-1, tactical-2, mcts-200, or belief-800)";
    return nullptr;
}

} // namespace checards
