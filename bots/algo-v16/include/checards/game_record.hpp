#pragma once
// =============================================================================
// game_record.hpp - a complete, replayable record of one game (PLAN_V7 P1c).
//
// The record is OMNISCIENT on purpose: it is an offline analysis artifact
// (export from `arena --export`), never an input to any player. It stores
// the true board right after both setups, the shuffled draw piles, and every
// atomic action with its true card identity and spawn outcome. That is enough
// to replay the game exactly with the rules engine and check that the replay
// reaches the same final board and end condition (replayGameRecord), which is
// how the export is verified.
//
// JSON format (one game per line in a .jsonl file), version 1:
//   {"v":1,"end":"RedWins","plies":N,
//    "setup":[[x,y,owner,rank,suit,initial,revealed],...],   // tile order preserved
//    "piles":[[[rank,suit],...],[[rank,suit],...]],           // spawns pop from the back
//    "moves":[[mover,spawn,fx,fy,tx,ty,rank,suit,spawnRank,spawnSuit,attack,turnEnded],...],
//    "combats":[[ply,x,y,attacker,attackerDied,defenderDied,[[r,s],...],[[r,s],...]],...],
//    "meta":{...}}                                             // free-form, caller supplied
// =============================================================================

#include <functional>
#include <map>
#include <string>
#include <vector>
#include "checards/action.hpp"
#include "checards/board.hpp"
#include "checards/combat.hpp"
#include "checards/rules.hpp"

namespace checards {

struct GameRecordMove {
    Action action{};                 // true identity of the moved card (offline record only)
    Faction mover = Faction::None;
    Rank spawnRank = RankVal::Joker; // only meaningful when action.isSpawn
    Suit spawnSuit = SuitVal::JokerSuit;
    bool wasAttack = false;
    bool turnEnded = false;
};

struct GameRecordCombat {
    int ply = 0;                     // index into moves of the action that ended the turn
    CombatEvent event;
};

struct GameRecord {
    Board initial;                   // true board after both setups (draw-pile sizes already set)
    std::vector<std::pair<Rank, Suit>> piles[2]; // shuffled real draw piles, indexed by factionIndex
    std::vector<GameRecordMove> moves;
    std::vector<GameRecordCombat> combats;
    EndCondition end = EndCondition::Ongoing;
    int plies = 0;
    std::map<std::string, std::string> meta; // values are emitted verbatim (caller provides valid JSON values)
};

std::string endConditionName(EndCondition e);
bool endConditionFromName(const std::string& s, EndCondition& out);

// Canonical text form of a board (every tile's cards in order, plus counters). Two boards with the same
// signature are the same position for every rules purpose.
std::string boardSignature(const Board& b);

std::string gameRecordToJson(const GameRecord& r);
bool gameRecordFromJson(const std::string& line, GameRecord& out, std::string* err = nullptr);

// Re-plays the record with the rules engine. Fails (with *err) if any recorded action is illegal at its
// point in the game, a spawn draws a different card than recorded, a turn ends at a different ply, the
// combat outcomes differ, or the replay ends with a different end condition. `finalOut` receives the
// replayed final board.
bool replayGameRecord(const GameRecord& r, Board* finalOut, std::string* err = nullptr,
                      const std::function<void(const Board&, const TurnContext&, int ply)>& beforeAction = nullptr);

} // namespace checards
