#pragma once
// =============================================================================
// suite.hpp - the position suite (PLAN_V9 1.4): turn starts after which a bot lost an ace, and an ace-safety
// oracle that scores any turn from such a position.
//
// THE ORACLE. A turn is judged by the share of worlds in which it loses an ace before the bot moves again:
//   * worlds are sampled from the bot's OWN information only (the obfuscated board plus the public belief built from
//     combat reveals), with the uniform prior, so the judgement never depends on the true hidden cards;
//   * in each world the turn is applied with the engine (applyAction, resolveAllCombats). An ace lost in the
//     turn's own combat is an own-combat loss;
//   * otherwise the opponent gets one full turn: every way of bringing 1-3 of its cards onto one square holding an
//     ace of ours within the 3 move points (shortest king-step paths, each step a legal action) is played out and
//     the combat resolved by the engine. Any ace killed is a reply loss.
// Only attacks on ace squares can kill an ace, and combat resolves per square, so this enumeration is exact for
// "can the opponent kill an ace next turn in this world" (up to path choice when two paths of equal length differ
// in legality, which only stack capacity can cause).
//
// `exactWorld` replaces the sampled worlds with one given board, the TRUE one: that is the oracle's correctness test
// (a recorded reply that killed an ace must be found there).
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>
#include "checards/action.hpp"
#include "checards/algo_bot.hpp"
#include "checards/board.hpp"
#include "checards/combat.hpp"
#include "checards/game_record.hpp"
#include "checards/rules.hpp"

namespace checards {

struct SuitePosition {
    GameRecord rec;              // the whole game (full information; the bot and the oracle only see `side`'s view)
    std::string source;          // where it came from (file:line), for reports
    int ply = 0;                 // index into rec.moves of the first action of `side`'s turn
    Faction side = Faction::None;
    std::vector<Action> played;  // the turn the recorded bot played from here
    int lostOwn = 0;             // aces `side` lost in that turn's own combat (from the record)
    int lostReply = 0;           // aces `side` lost in the opponent's next turn (from the record)
    std::string botSpec;         // the recorded bot's option string, if known
    uint64_t seed = 0;           // the recorded game seed, if known
};

// Replays `rec` up to `ply` (exclusive): the true board and context before that action, and every combat before it.
bool positionAt(const GameRecord& rec, int ply, Board& board, TurnContext& ctx, std::vector<CombatEvent>& history,
                std::string* err = nullptr);

// Every turn start of `side` after which `side` lost at least one ace before its next turn start.
std::vector<SuitePosition> aceLossPositions(const GameRecord& rec, Faction side, std::string* err = nullptr);

// The turn an algo bot plays from position `p`: a fresh AlgoActor fed the public combat history, then asked for each
// micro-move on a copy of the board. `thinkMs` (if given) receives the time spent.
std::vector<Action> botTurnAt(const SuitePosition& p, const AlgoConfig& cfg, uint64_t seed, double* thinkMs = nullptr);

struct AceRisk {
    int worlds = 0;
    int ownLoss = 0;    // worlds where the turn's own combat killed an ace
    int replyLoss = 0;  // worlds where a one-turn opponent attack kills an ace afterwards
    double frac() const { return worlds > 0 ? static_cast<double>(ownLoss + replyLoss) / worlds : 0.0; }
};

AceRisk aceRisk(const SuitePosition& p, const std::vector<Action>& turn, int worlds, uint64_t worldSeed,
                const Board* exactWorld = nullptr);

// True if `attacker` (to move with a full turn) can kill at least one ace of the other side on `b` this turn.
bool canKillAceNextTurn(const Board& b, Faction attacker);

std::string describeTurn(const std::vector<Action>& turn);

} // namespace checards
