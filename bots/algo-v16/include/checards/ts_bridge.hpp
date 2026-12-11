#pragma once
// =============================================================================
// ts_bridge.hpp — client side of the bridge to the TypeScript "smart engine"
// (ts_bridge/src/bridge.ts, bundled to ts_bridge/dist/ts_engine_bridge.mjs).
//
// WHY A BRIDGE AND NOT A PORT: the TS engine is ~11k lines of tactical search
// and Bayesian belief heuristics that its author is still actively changing.
// Re-implementing it in C++ would fork it on day one. Instead this process stays
// the GAME MASTER (rules, hidden information, legal moves, training data) and
// the TS engine is consulted purely as a decision function: "here is what you
// can see — which legal action do you pick?". Rebuilding the bundle is all it
// takes to pick up changes to the TS bot.
//
// FAIRNESS: the position handed to the TS engine is built by tsStateJson() with
// the same fog of war the web app applies (getAIPerspectiveState): the TS side's
// own cards are identified; the opponent's unrevealed cards are anonymous. The
// public event log (tsActEventJson) likewise never carries the opponent's
// un-revealed card names. tests/smoke_tsbridge.cpp asserts both.
//
// The pure serialization helpers below have no process dependency, so they are
// unit-tested without Node installed.
// =============================================================================

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "checards/action.hpp"
#include "checards/board.hpp"
#include "checards/child_process.hpp"
#include "checards/combat.hpp"
#include "checards/json_min.hpp"
#include "checards/rules.hpp"
#include "checards/types.hpp"

namespace checards {

// Thrown when the bridge fails in a way that makes the current game's TS side
// untrustworthy (timeout, crash, protocol error). Callers discard that game
// rather than train on moves the TS engine didn't actually choose.
struct TsBridgeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TsBridgeConfig {
    std::string nodePath = "node";
    std::string bundlePath;      // empty = auto-locate (see locateTsBridgeBundle)
    int startTimeoutMs = 20000;  // node start + ready banner
    int callTimeoutMs = 180000;  // one request; the engine's slowest turn plans take a few seconds
    bool fast = false;           // chooseGrandmasterAction(state, skipMinimax = true): quicker, weaker
};

// How a TsEngineActor (ts_actor.hpp) uses the engine in one game.
struct TsActorOptions {
    // Record the engine's own choices as supervised policy targets ("imitation" /
    // distillation data). Off when the engine is merely a sparring partner.
    bool imitate = false;
    // Each imitation example is kept with this probability (1 = keep all).
    double imitationKeepProb = 1.0;
    // Label smoothing for the one-hot "engine chose this" policy target: the engine's
    // move gets 1-eps (+ its share of eps), the other legal moves split eps. Several
    // different move orders often reach the same turn plan, so a hard one-hot would
    // over-claim.
    float labelSmoothing = 0.10f;
    // DAgger-style exploration: with this probability a random legal action is EXECUTED
    // instead of the engine's choice, while the training label stays the engine's choice.
    // Visits positions the engine alone would never reach, with correct expert labels.
    double exploreProb = 0.0;
    // Mirror of TsBridgeConfig::fast, forwarded to new_game.
    bool fast = false;
};

// Explicit path wins. Otherwise tries ./ts_bridge/dist/..., ../ts_bridge/dist/...
// and the same two relative to the executable's directory. Returns the explicit
// path (or the first default) unchanged if nothing exists, so the error message
// names what was looked for.
std::string locateTsBridgeBundle(const std::string& explicitPath, const std::string& argv0 = "");

struct TsSetupPlacement {
    Rank rank = RankVal::Joker;
    Suit suit = SuitVal::JokerSuit;
    Coordinate at{};
};

struct TsActReply {
    int actionIndex = -1;
    double score = 0.0;
    std::string reason;
    double engineMs = 0.0; // time the engine reports having spent
    int depth = 0;
    std::string mate;
};

class TsBridge {
public:
    explicit TsBridge(TsBridgeConfig cfg) : cfg_(std::move(cfg)) {}
    ~TsBridge() { stop(); }
    TsBridge(const TsBridge&) = delete;
    TsBridge& operator=(const TsBridge&) = delete;

    // Spawns node, waits for the ready banner, performs the hello handshake.
    bool start(std::string* err);
    void stop();
    bool restart(std::string* err) { stop(); return start(err); }
    bool running() const { return proc_.running(); }

    // Resets every piece of per-game engine state (belief tracker, tables, event log).
    bool newGame(Faction ts, bool fast, std::string* err);
    bool requestSetup(Faction ts, uint32_t seed, std::vector<TsSetupPlacement>& out, std::string* err);
    // `logArrayJson` is a JSON array of NEW public events since the previous act call.
    bool requestAct(const std::string& stateJson, const std::string& logArrayJson, TsActReply& out, std::string* err);

    // Sends an arbitrary protocol request (one JSON object) and returns the parsed reply. For diagnostics and tests.
    bool rawCommand(const std::string& requestJson, json::Value& reply, std::string* err) { return roundTrip(requestJson, reply, err); }

    // Lifetime statistics (for run summaries).
    long long calls = 0;
    long long failures = 0;
    double totalRoundTripMs = 0.0;
    double totalEngineMs = 0.0;
    long long actCalls = 0;
    std::string info; // e.g. "node v22.22.2, protocol 1"

    const TsBridgeConfig& config() const { return cfg_; }

private:
    // Sends one request line, reads one reply line. False on I/O failure or ok:false.
    // I/O failures (timeout/EOF) kill the child: its per-game state can't be trusted any more.
    bool roundTrip(const std::string& request, json::Value& reply, std::string* err);

    TsBridgeConfig cfg_;
    ChildProcess proc_;
};

// ---------------------------------------------------------------------------
// Serialization of the TS engine's input (pure functions)
// ---------------------------------------------------------------------------

// "10H", "AD", "Jkr*", "KS" — same naming as Card::name() and the web app.
std::string tsCardName(Rank r, Suit s);

// The position as `viewer` is entitled to see it, in the web app's state schema:
// board[x*7+y] = stack (bottom->top); the viewer's cards and revealed cards are
// identified; other cards are {"owner":o,"revealed":0}. `legal` is serialized in
// the order given (callers pass generateLegalActions() output; the engine replies
// with an index into this exact list).
std::string tsStateJson(const Board& board, const TurnContext& ctx, Faction viewer, const std::vector<Action>& legal);

// {"ev":"setup_done","squares":[{x,y,owner},...]} — positions only, never identities.
std::string tsSetupDoneEventJson(const Board& board);

// One public log event for an action as `viewer` observed it. The card's name is
// included ONLY for the viewer's own moves/spawns; `events` (non-null only on the
// action that ended a turn) become the combat list, whose card names are public
// because combat reveals both sides.
std::string tsActEventJson(const Action& action, Faction mover, Faction viewer, const Board& boardAfter,
                           const std::vector<CombatEvent>* events);

} // namespace checards
