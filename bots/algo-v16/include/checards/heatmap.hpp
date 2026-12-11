#pragma once
// =============================================================================
// heatmap.hpp — fair-fog mobility / attack / defense maps for a bot.
//
// These are diagnostics, not training features. They are computed from a
// determinized world sampled through the same belief machinery the real bot
// uses, so a heatmap can never contain a hidden card's true identity. The
// attack and defense numbers call combat.hpp's resolveCombat() (the single
// source of truth for combat) and rules.hpp's generateLegalActions() /
// applyAction() (the single source of truth for legality) instead of
// re-deriving either.
//
// Cells are indexed by squareIndex(): x + y * kBoardSize. Everything is a
// per-decision average over `worlds` independent determinizations.
//
// Definitions (PLAN_V5 section 5.2), all counts of concrete actions:
//   mobilityFrom[dst]     legal moves whose source is this square
//   mobilityTo[dst]       legal actions whose destination is this square
//   movesNowEmpty[dst]    ... where dst is empty (move)
//   movesNowAttack[dst]   ... where dst holds an enemy (attack)
//   movesNowReinforce[dst] ... where dst holds a friendly card (reinforce)
//   movesNowSpawn[dst]    spawn actions into this home-row square
//   cardsNow[dst]         distinct friendly cards with a legal move to dst
//   turnReach[dst]        distinct friendly cards that can reach dst within
//                         the remaining move points, respecting frozen cards,
//                         the per-side stack cap and the tile capacity
//   attack[dst]           expected immediate combat swing of the best attack
//                         onto dst (positive = good for `side`)
//   defense[dst]          own material that survives the worst enemy attack
//                         onto dst this coming turn (0 = the stack dies)
//   pressure[from]        enemy material this square's stack can kill
//   enemyAttackers[dst]   enemy actions that can attack dst next turn,
//                         weighted by the attacking card's combat value
//   aceThreat[dst]        enemy attacks that kill a friendly ace on dst
//   jokerThreat[dst]      enemy attacks that kill a friendly joker on dst
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
#include "checards/belief.hpp"
#include "checards/combat.hpp"
#include "checards/rules.hpp"
#include "checards/types.hpp"

namespace checards {

struct Heatmap {
    std::array<double, kNumSquares> mobilityFrom{};
    std::array<double, kNumSquares> mobilityTo{};
    std::array<double, kNumSquares> movesNowEmpty{};
    std::array<double, kNumSquares> movesNowAttack{};
    std::array<double, kNumSquares> movesNowReinforce{};
    std::array<double, kNumSquares> movesNowSpawn{};
    std::array<double, kNumSquares> cardsNow{};
    std::array<double, kNumSquares> turnReach{};
    std::array<double, kNumSquares> attack{};
    std::array<double, kNumSquares> defense{};
    std::array<double, kNumSquares> pressure{};
    std::array<double, kNumSquares> enemyAttackers{};
    std::array<double, kNumSquares> aceThreat{};
    std::array<double, kNumSquares> jokerThreat{};
    int worlds = 0;

    void scale(double invWorlds) {
        if (invWorlds == 1.0) return;
        for (auto* a : {&mobilityFrom, &mobilityTo, &movesNowEmpty, &movesNowAttack, &movesNowReinforce,
                        &movesNowSpawn, &cardsNow, &turnReach, &attack, &defense, &pressure, &enemyAttackers,
                        &aceThreat, &jokerThreat})
            for (double& v : *a) v *= invWorlds;
    }
};

namespace heatmap_detail {

// Distinct-card bitset for one destination: bit i corresponds to local card i
// of the mover (0..12). 16 bits is enough for kPersonalDeck=13.
using CardBits = uint16_t;
inline int bitCount(CardBits b) {
    int n = 0;
    while (b) { b &= static_cast<CardBits>(b - 1); n++; }
    return n;
}

// One enemy move simulation: attacker moves onto `to`, combat resolves as in
// the real game if the move ends the turn, otherwise the immediate tile
// matchup is scored with resolveCombat(). Returns the swing for `side`.
struct MoveSim {
    double swing = 0.0;
    int defSumKilled = 0;
    int ownSumLost = 0;
    bool attackerDies = false;
    bool defenderDies = false;
    bool turnEnded = false;
};

inline MoveSim simulateMove(const Board& board, const TurnContext& ctx, const Action& a, Faction side) {
    MoveSim m;
    Board b = board;
    TurnContext c = ctx;
    Faction opp = otherFaction(side);
    ApplyOutcome out = applyAction(b, c, a);
    m.turnEnded = out.turnEnded;
    if (!out.wasAttack) return m;
    // Capture both stacks BEFORE resolving: resolveAllCombats removes the
    // losing side, so reading the tile afterwards would see an empty square.
    StackSummary att = summarize(b.at(a.to), side), def = summarize(b.at(a.to), opp);
    if (att.count == 0 || def.count == 0) return m;
    CombatResult cr = resolveCombat(att, def);
    if (out.turnEnded) resolveAllCombats(b, side);
    m.attackerDies = cr.attackerDies;
    m.defenderDies = cr.defenderDies;
    if (cr.defenderDies) { m.swing += def.sum; m.defSumKilled = def.sum; }
    if (cr.attackerDies) { m.swing -= att.sum; m.ownSumLost = att.sum; }
    return m;
}

} // namespace heatmap_detail

// One determinized world -> one contribution to each per-cell accumulator.
// `ctx` must describe `side` to move (it is the context the bot is about to
// act in), so generateLegalActions() returns exactly the moves the bot can
// legally choose this decision.
inline void accumulateWorld(Heatmap& h, const Determinization& det, Faction side, const TurnContext& ctx) {
    using namespace heatmap_detail;
    const Faction opp = otherFaction(side);

    // 1) My legal actions: mobility, category counts, distinct-card reach,
    //    and the exact swing of every attack available right now.
    std::vector<Action> legal = generateLegalActions(det.board, ctx);
    std::array<CardBits, kNumSquares> nowCards{};
    std::array<CardBits, kNumSquares> reachCards{};
    for (const Action& a : legal) {
        const int to = squareIndex(a.to);
        if (a.isSpawn) {
            h.mobilityTo[to] += 1.0;
            h.movesNowSpawn[to] += 1.0;
            continue;
        }
        const int from = squareIndex(a.from);
        h.mobilityFrom[from] += 1.0;
        h.mobilityTo[to] += 1.0;
        nowCards[to] |= static_cast<CardBits>(1u << localCardIndex(a.cardRank, a.cardSuit, side));
        reachCards[to] |= nowCards[to];
        const int mine = det.board.at(a.to).countOwner(side), theirs = det.board.at(a.to).countOwner(opp);
        if (theirs > 0) {
            h.movesNowAttack[to] += 1.0;
            MoveSim sim = simulateMove(det.board, ctx, a, side);
            h.attack[to] += sim.swing;
            if (sim.defSumKilled > 0) h.pressure[from] += static_cast<double>(sim.defSumKilled);
        } else if (mine > 0) {
            h.movesNowReinforce[to] += 1.0;
        } else {
            h.movesNowEmpty[to] += 1.0;
        }
    }

    // 2) turnReach: distinct cards that can reach each destination within the
    //    remaining move points. Exhaustive over legal actions (no Manhattan
    //    shortcuts), depth-limited to the current turn and capped so a wide
    //    midgame position cannot explode the diagnostic.
    if (ctx.movesRemaining > 0) {
        struct Node { Board b; TurnContext c; };
        std::vector<Node> frontier;
        frontier.push_back({det.board, ctx});
        const size_t kNodeCap = 256;
        for (int depth = 0; depth < ctx.movesRemaining && !frontier.empty(); depth++) {
            std::vector<Node> next;
            next.reserve(std::min(kNodeCap, frontier.size() * 8));
            for (const Node& n : frontier) {
                if (n.b.isTerminal()) continue;
                std::vector<Action> acts = generateLegalActions(n.b, n.c);
                for (const Action& a : acts) {
                    if (a.isSpawn) continue;
                    Board nb = n.b;
                    TurnContext nc = n.c;
                    ApplyOutcome out = applyAction(nb, nc, a);
                    const int to = squareIndex(a.to);
                    reachCards[to] |= static_cast<CardBits>(1u << localCardIndex(a.cardRank, a.cardSuit, side));
                    if (!out.turnEnded && next.size() < kNodeCap) next.push_back({nb, nc});
                }
            }
            frontier.swap(next);
        }
    }
    for (int i = 0; i < kNumSquares; i++) {
        h.cardsNow[i] += bitCount(nowCards[i]);
        h.turnReach[i] += bitCount(reachCards[i]);
    }

    // 3) Enemy's next-turn attacks: exact defense, attacker weights, and
    //    ace/joker threats. A fresh TurnContext gives the opponent all of its
    //    move points, which is the conservative assumption for "next turn".
    TurnContext ectx;
    ectx.resetForNewTurn(opp);
    std::vector<Action> elegal = generateLegalActions(det.board, ectx);
    std::array<double, kNumSquares> worstSurvival{};
    for (int i = 0; i < kNumSquares; i++) worstSurvival[i] = -1.0;
    for (const Action& a : elegal) {
        if (a.isSpawn) continue;
        const Tile& dst = det.board.at(a.to);
        if (dst.countOwner(side) == 0) continue;
        const int to = squareIndex(a.to);
        Board b = det.board;
        TurnContext c = ectx;
        ApplyOutcome out = applyAction(b, c, a);
        (void)out;
        StackSummary att = summarize(b.at(a.to), opp), def = summarize(b.at(a.to), side);
        if (att.count == 0 || def.count == 0) continue;
        CombatResult cr = resolveCombat(att, def);
        h.enemyAttackers[to] += static_cast<double>(att.sum);
        if (cr.defenderDies) {
            const Tile& tile = b.at(a.to);
            h.aceThreat[to] += static_cast<double>(tile.countAces(side));
            h.jokerThreat[to] += static_cast<double>(tile.countJokers(side));
        }
        const double survives = cr.defenderDies ? 0.0 : static_cast<double>(def.sum);
        if (worstSurvival[to] < 0.0 || survives < worstSurvival[to]) worstSurvival[to] = survives;
    }
    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = det.board.grid[x][y];
            if (t.countOwner(side) == 0) continue;
            const int i = squareIndex(Coordinate{static_cast<int8_t>(x), static_cast<int8_t>(y)});
            // No enemy attack reaches it => the whole stack survives.
            h.defense[i] += worstSurvival[i] >= 0.0 ? worstSurvival[i] : static_cast<double>(t.factionSum(side));
        }
    }
    h.worlds++;
}

// Averages `worlds` sampled determinizations of `trueBoard` from `perspective`.
// Deterministic for a fixed rng seed. Nothing here reads a hidden card's rank:
// determinize() obfuscates first and then samples from the belief pool.
inline Heatmap computeHeatmap(const Board& trueBoard, const BeliefState& belief, Faction perspective,
                              const TurnContext& ctx, std::mt19937& rng, int worlds = 32) {
    Heatmap h;
    worlds = std::max(1, worlds);
    for (int i = 0; i < worlds; i++) {
        Determinization det = determinize(trueBoard, perspective, belief, rng);
        accumulateWorld(h, det, perspective, ctx);
    }
    h.scale(1.0 / static_cast<double>(worlds));
    return h;
}

// CSV helper: header + 49 rows (x,y,metrics) for one heatmap.
inline std::string heatmapCsv(const Heatmap& h, Faction side) {
    std::string out =
        "x,y,side,mobility_from,mobility_to,moves_now_empty,moves_now_attack,moves_now_reinforce,moves_now_spawn,"
        "cards_now,turn_reach,attack,defense,pressure,enemy_attackers,ace_threat,joker_threat\n";
    char buf[512];
    for (int y = 0; y < kBoardSize; y++) {
        for (int x = 0; x < kBoardSize; x++) {
            const int i = squareIndex(Coordinate{static_cast<int8_t>(x), static_cast<int8_t>(y)});
            std::snprintf(buf, sizeof buf, "%d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                          x, y, side == Faction::Red ? "red" : "black", h.mobilityFrom[i], h.mobilityTo[i],
                          h.movesNowEmpty[i], h.movesNowAttack[i], h.movesNowReinforce[i], h.movesNowSpawn[i],
                          h.cardsNow[i], h.turnReach[i], h.attack[i], h.defense[i], h.pressure[i],
                          h.enemyAttackers[i], h.aceThreat[i], h.jokerThreat[i]);
            out += buf;
        }
    }
    return out;
}

} // namespace checards
