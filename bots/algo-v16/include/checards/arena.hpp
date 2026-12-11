#pragma once
// =============================================================================
// arena.hpp — evaluation matches, the promotion test, and the rating fit.
//
//  * playMatchGames(): plays a block of games between two players (a network or a baseline bot each), in
//    parallel, with colours alternating and the two games of every colour-swapped pair sharing their driver
//    seed (same draw-pile shuffles), so luck of the draw cancels within a pair.
//  * SPRT: a sequential probability ratio test on the mean per-game score, so an arena stops as soon as it has
//    seen enough instead of always playing a fixed 20 games (whose standard error is ~11 points: an
//    equal-strength candidate passed a 55% gate roughly 4 times in 10).
//  * fitBradleyTerry(): turns the raw log of every arena game into one Elo number per player, with an anchor
//    player fixed at 0, so "how strong is the champion" has one comparable answer across a whole run.
// =============================================================================

#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "checards/baseline_bots.hpp"
#include "checards/game_record.hpp"
#include "checards/ts_bridge.hpp"
#include "checards/network.hpp"
#include "checards/search.hpp"
#include "checards/selfplay.hpp"

namespace checards {

struct PlayerSpec {
    std::string id;                 // "c000003", "bot:turtle", "bench:mcts-200", ...
    const Network* net = nullptr;   // non-null: an AIActor driven by this network (read-only)
    Personality personality;        // used when net == nullptr and benchmark is empty: a BaselineBot
    std::string benchmark;          // non-empty: a fixed benchmark bot from benchmark_bots.hpp
    // The TypeScript engine (evaluation only). Every game starts its OWN bridge process, because the
    // engine keeps per-game global state; a game whose bridge fails is discarded, never scored.
    bool ts = false;
    TsBridgeConfig tsConfig;
    // Non-empty: the algorithmic bot (algo_bot.hpp) with this option string ("" = defaults is "default").
    std::string algo;
};

struct MatchGame {
    int index = 0;           // global game index within the match (decides colours and seeds)
    bool aIsRed = false;
    EndCondition end = EndCondition::Ongoing;
    double scoreA = 0.5;     // 1 win, 0.5 draw / aborted, 0 loss — from A's point of view
    int plies = 0;
    bool discarded = false;  // a TS bridge failed mid-game: not a result, excluded from every statistic
    std::string discardReason;
    // PLAN_V9 1.1, the finer score: what each side lost by the end of the game (read from the final board; recording
    // it never changes play). Cards lost = 13 - own cards on the board - own draw pile; aces are counted in both.
    int acesLostA = 0, acesLostB = 0, cardsLostA = 0, cardsLostB = 0;
    int aceDiffA() const { return acesLostB - acesLostA; }   // > 0: A is ahead in aces
    int cardDiffA() const { return cardsLostB - cardsLostA; }
    std::shared_ptr<GameRecord> record; // only when MatchConfig::keepRecords
};

struct MatchTally {
    int games = 0, wins = 0, draws = 0, losses = 0, aborted = 0;
    double scoreSum = 0.0, scoreSqSum = 0.0;
    void add(const MatchGame& g);
    double mean() const { return games > 0 ? scoreSum / games : 0.5; }
};

struct MatchConfig {
    SearchConfig search;     // used as is: the caller must already have noise and temperature off
    SearchConfig searchB;    // side B override; ignored unless useSearchB is true
    bool useSearchB = false; // allows seed@2x: the same network at two simulation budgets
    int maxPlies = 1500;
    int workers = 1;
    const std::atomic<bool>* cancel = nullptr;
    bool keepRecords = false; // fill MatchGame::record (PLAN_V7 P1c export)
};

// Plays games [firstIndex, firstIndex + n). Game k: A is Red iff k is even; the driver RNG of games 2m and 2m+1
// is the same. n should be even when called for a fresh pair block.
std::vector<MatchGame> playMatchGames(const PlayerSpec& a, const PlayerSpec& b, uint64_t seedBase, int firstIndex, int n,
                                      const MatchConfig& mc);

// One actor for `p` (TS engine, algorithmic bot, benchmark bot, network, baseline bot). Used by the arena and by
// the interactive play server. The TS actor starts its own bridge process.
std::unique_ptr<GameActor> makeArenaActor(const PlayerSpec& p, Faction f, const SearchConfig& cfg, uint64_t seed);

// ---- SPRT on the mean per-game score ----------------------------------------------------------------------------
struct SprtParams {
    double elo0 = 0.0;    // H0: the candidate is no better than the champion
    double elo1 = 50.0;   // H1: the candidate is at least this much better
    double alpha = 0.05;  // P(accept H1 | H0)
    double beta = 0.05;   // P(accept H0 | H1)
};
enum class SprtVerdict { Continue, AcceptH1, AcceptH0 };

double eloToScore(double elo);
double scoreToElo(double score);
// Per-game score variance, shrunk toward the maximum (0.25) with 8 pseudo-games so that a short winning streak
// cannot produce an absurdly confident test statistic from a variance estimate of ~0.
double regularizedVariance(const MatchTally& t);
double sprtLlr(const MatchTally& t, const SprtParams& p);
SprtVerdict sprtVerdict(double llr, const SprtParams& p);
// (mean - nullMean) / standard error: negative = worse than nullMean. Used as a one-sided "significantly worse" veto.
double scoreZ(const MatchTally& t, double nullMean = 0.5);

// ---- Bradley-Terry ratings ------------------------------------------------------------------------------------
struct LadderRow {
    int iter = 0;
    std::string a, b;
    double scoreA = 0.5;
};
// Maximum-likelihood BT ratings in Elo, with `anchorId` fixed at 0. One virtual drawn game between every player
// and the anchor keeps ratings finite (and shrinks them slightly toward 0) when a player has only wins or only
// losses so far. Players with no games are absent from the result.
std::map<std::string, double> fitBradleyTerry(const std::vector<LadderRow>& rows, const std::string& anchorId);

} // namespace checards
