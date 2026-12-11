#include "checards/ts_bridge.hpp"

#include <chrono>
#include <fstream>
#include <sstream>

namespace checards {

// ---------------------------------------------------------------------------
// Bundle location
// ---------------------------------------------------------------------------
namespace {
bool fileExists(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}
std::string dirOf(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}
} // namespace

std::string locateTsBridgeBundle(const std::string& explicitPath, const std::string& argv0) {
    if (!explicitPath.empty()) return explicitPath;
    const std::string rel = "ts_bridge/dist/ts_engine_bridge.mjs";
    std::vector<std::string> candidates = {rel, "../" + rel};
    if (!argv0.empty()) {
        std::string d = dirOf(argv0);
        candidates.push_back(d + "/" + rel);
        candidates.push_back(d + "/../" + rel);
    }
    for (const auto& c : candidates) if (fileExists(c)) return c;
    return candidates.front();
}

// ---------------------------------------------------------------------------
// Process client
// ---------------------------------------------------------------------------
namespace {
double nowMs() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
} // namespace

bool TsBridge::roundTrip(const std::string& request, json::Value& reply, std::string* err) {
    calls++;
    double t0 = nowMs();
    auto fail = [&](const std::string& msg, bool killChild) {
        failures++;
        if (killChild) proc_.terminate();
        if (err) *err = msg;
        return false;
    };
    if (!proc_.running()) return fail("bridge process is not running", false);
    if (!proc_.writeLine(request)) return fail("could not write to the bridge (process died?)", true);

    std::string line;
    auto st = proc_.readLine(line, cfg_.callTimeoutMs);
    if (st == ChildProcess::ReadStatus::Timeout)
        return fail("bridge did not answer within " + std::to_string(cfg_.callTimeoutMs) + " ms", true);
    if (st == ChildProcess::ReadStatus::Eof) return fail("bridge process exited unexpectedly", true);
    if (st != ChildProcess::ReadStatus::Line) return fail("I/O error reading from the bridge", true);

    std::string perr;
    if (!json::parse(line, reply, &perr)) {
        std::string head = line.substr(0, 200);
        return fail("bridge sent invalid JSON (" + perr + "): " + head, true);
    }
    totalRoundTripMs += nowMs() - t0;
    if (!reply.getBool("ok", false)) {
        failures++;
        if (err) *err = "bridge error: " + reply.getString("error", "(no message)");
        return false; // protocol-level error: process is still healthy
    }
    return true;
}

bool TsBridge::start(std::string* err) {
    stop();
    std::string bundle = locateTsBridgeBundle(cfg_.bundlePath);
    if (!fileExists(bundle)) {
        if (err) *err = "TS bridge bundle not found: '" + bundle +
                        "'. Build it with `make ts-bridge` (or `node ts_bridge/build.mjs`), or pass --ts-bridge PATH.";
        return false;
    }
    std::string spawnErr;
    if (!proc_.start({cfg_.nodePath, bundle}, &spawnErr)) {
        if (err) *err = spawnErr + " — is Node.js installed and on PATH? (override with --ts-node PATH)";
        return false;
    }
    std::string banner;
    auto st = proc_.readLine(banner, cfg_.startTimeoutMs);
    if (st != ChildProcess::ReadStatus::Line) {
        proc_.terminate();
        if (err) *err = std::string(st == ChildProcess::ReadStatus::Timeout ? "timed out waiting for" : "node exited before sending") +
                        " the bridge's ready banner. Run `node " + bundle + "` by hand to see the error.";
        return false;
    }
    json::Value b;
    std::string perr;
    if (!json::parse(banner, b, &perr) || !b.getBool("ready", false)) {
        proc_.terminate();
        if (err) *err = "unexpected first line from the bridge: " + banner.substr(0, 200);
        return false;
    }
    json::Value hello;
    if (!roundTrip("{\"cmd\":\"hello\"}", hello, err)) { proc_.terminate(); return false; }
    int proto = hello.getInt("protocol", 0);
    if (proto != b.getInt("protocol", -1) || proto != 1) {
        proc_.terminate();
        if (err) *err = "bridge protocol version mismatch (bundle reports " + std::to_string(proto) +
                        ", this build expects 1) — rebuild the bundle: make ts-bridge";
        return false;
    }
    info = "node " + hello.getString("node", "?") + ", bridge protocol " + std::to_string(proto);
    return true;
}

void TsBridge::stop() { proc_.terminate(); }

bool TsBridge::newGame(Faction ts, bool fast, std::string* err) {
    json::Value r;
    std::ostringstream req;
    req << "{\"cmd\":\"new_game\",\"faction\":" << factionIndex(ts) << ",\"fast\":" << (fast ? "true" : "false") << "}";
    return roundTrip(req.str(), r, err);
}

bool TsBridge::requestSetup(Faction ts, uint32_t seed, std::vector<TsSetupPlacement>& out, std::string* err) {
    json::Value r;
    std::ostringstream req;
    req << "{\"cmd\":\"setup\",\"faction\":" << factionIndex(ts) << ",\"seed\":" << seed << "}";
    if (!roundTrip(req.str(), r, err)) return false;
    const json::Value* pl = r.find("placements");
    if (!pl || !pl->isArray()) { if (err) *err = "setup reply has no placements array"; return false; }
    out.clear();
    for (const auto& p : pl->arr) {
        TsSetupPlacement sp;
        sp.rank = static_cast<Rank>(p.getInt("rank", -1));
        sp.suit = static_cast<Suit>(p.getInt("suit", -1));
        sp.at = Coordinate{static_cast<int8_t>(p.getInt("x", -1)), static_cast<int8_t>(p.getInt("y", -1))};
        out.push_back(sp);
    }
    return true;
}

bool TsBridge::requestAct(const std::string& stateJson, const std::string& logArrayJson, TsActReply& out, std::string* err) {
    json::Value r;
    std::string req;
    req.reserve(stateJson.size() + logArrayJson.size() + 48);
    req += "{\"cmd\":\"act\",\"state\":";
    req += stateJson;
    req += ",\"log\":";
    req += logArrayJson;
    req += "}";
    if (!roundTrip(req, r, err)) return false;
    const json::Value* idx = r.find("actionIndex");
    if (!idx || !idx->isNumber()) { if (err) *err = "act reply has no actionIndex"; failures++; return false; }
    out.actionIndex = idx->asInt(-1);
    out.score = r.getNumber("score", 0.0);
    out.reason = r.getString("reason", "");
    out.engineMs = r.getNumber("ms", 0.0);
    out.depth = r.getInt("depth", 0);
    out.mate = r.getString("mate", "");
    totalEngineMs += out.engineMs;
    actCalls++;
    return true;
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------
std::string tsCardName(Rank r, Suit s) {
    Card c;
    c.rank = r;
    c.suit = s;
    return c.name();
}

namespace {

void appendCardJson(std::string& out, const Card& c, bool identify) {
    out += "{\"owner\":";
    out += std::to_string(factionIndex(c.owner));
    out += ",\"revealed\":";
    out += c.revealed ? "1" : "0";
    if (identify) {
        out += ",\"name\":";
        out += json::escape(c.name());
        out += ",\"rank\":";
        out += std::to_string(static_cast<int>(c.rank));
        out += ",\"suit\":";
        out += std::to_string(static_cast<int>(c.suit));
    }
    out += "}";
}

void appendCoord(std::string& out, Coordinate c) {
    out += "[";
    out += std::to_string(static_cast<int>(c.x));
    out += ",";
    out += std::to_string(static_cast<int>(c.y));
    out += "]";
}

int stackOrdinal(const Board& board, const Action& a, Faction mover) {
    const Tile& t = board.at(a.from);
    for (int i = 0; i < t.count; i++) {
        const Card& c = t.cards[i];
        if (c.owner == mover && c.rank == a.cardRank && c.suit == a.cardSuit) return i;
    }
    return 0;
}

} // namespace

std::string tsStateJson(const Board& board, const TurnContext& ctx, Faction viewer, const std::vector<Action>& legal) {
    std::string out;
    out.reserve(8192);
    out += "{\"phase\":\"play\",\"human\":";
    out += std::to_string(factionIndex(viewer));
    out += ",\"mover\":";
    out += std::to_string(factionIndex(ctx.mover));
    out += ",\"movesRemaining\":";
    out += std::to_string(ctx.movesRemaining);
    out += ",\"turn\":";
    out += std::to_string(board.currentTurnNumber);
    out += ",\"draw\":[";
    out += std::to_string(board.drawPileSize[0]);
    out += ",";
    out += std::to_string(board.drawPileSize[1]);
    out += "],\"result\":0,\"inactivity\":";
    out += std::to_string(board.inactivityPlies);
    out += ",\"board\":[";
    // The web app indexes tiles x*7+y (x-major); Board::grid is [x][y], so the loop order is natural.
    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            if (x || y) out += ",";
            const Tile& t = board.grid[x][y];
            out += "[";
            for (int i = 0; i < t.count; i++) {
                if (i) out += ",";
                const Card& c = t.cards[i];
                appendCardJson(out, c, c.owner == viewer || c.revealed);
            }
            out += "]";
        }
    }
    out += "],\"legal\":[";
    for (size_t i = 0; i < legal.size(); i++) {
        const Action& a = legal[i];
        if (i) out += ",";
        out += "{\"spawn\":";
        out += a.isSpawn ? "1" : "0";
        out += ",\"from\":";
        appendCoord(out, a.from);
        out += ",\"to\":";
        appendCoord(out, a.to);
        out += ",\"ord\":";
        out += std::to_string(a.isSpawn ? 0 : stackOrdinal(board, a, ctx.mover));
        out += ",\"card\":";
        out += json::escape(a.isSpawn ? std::string() : tsCardName(a.cardRank, a.cardSuit));
        out += "}";
    }
    out += "]}";
    return out;
}

std::string tsSetupDoneEventJson(const Board& board) {
    std::string out = "{\"ev\":\"setup_done\",\"squares\":[";
    bool first = true;
    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = board.grid[x][y];
            for (int i = 0; i < t.count; i++) {
                if (!first) out += ",";
                first = false;
                out += "{\"x\":" + std::to_string(x) + ",\"y\":" + std::to_string(y) +
                       ",\"owner\":" + std::to_string(factionIndex(t.cards[i].owner)) + "}";
            }
        }
    }
    out += "]}";
    return out;
}

std::string tsActEventJson(const Action& action, Faction mover, Faction viewer, const Board& boardAfter,
                           const std::vector<CombatEvent>* events) {
    std::string cardName;
    if (mover == viewer) {
        if (action.isSpawn) {
            const Tile& t = boardAfter.at(action.to);
            for (int i = t.count - 1; i >= 0; i--) {
                if (t.cards[i].owner == mover) { cardName = t.cards[i].name(); break; }
            }
        } else {
            cardName = tsCardName(action.cardRank, action.cardSuit);
        }
    }
    std::string out = "{\"ev\":\"act\",\"mover\":" + std::to_string(factionIndex(mover)) +
                      ",\"spawn\":" + (action.isSpawn ? "true" : "false") + ",\"from\":";
    appendCoord(out, action.from);
    out += ",\"to\":";
    appendCoord(out, action.to);
    out += ",\"card\":" + json::escape(cardName) + ",\"combat\":[";
    if (events) {
        for (size_t i = 0; i < events->size(); i++) {
            const CombatEvent& ev = (*events)[i];
            if (i) out += ",";
            out += "{\"at\":";
            appendCoord(out, ev.at);
            out += ",\"attacker\":" + std::to_string(factionIndex(ev.attacker));
            out += ",\"attackerDied\":" + std::string(ev.attackerDied ? "1" : "0");
            out += ",\"defenderDied\":" + std::string(ev.defenderDied ? "1" : "0");
            out += ",\"att\":[";
            for (size_t k = 0; k < ev.attackerCards.size(); k++) {
                if (k) out += ",";
                out += json::escape(ev.attackerCards[k].name());
            }
            out += "],\"def\":[";
            for (size_t k = 0; k < ev.defenderCards.size(); k++) {
                if (k) out += ",";
                out += json::escape(ev.defenderCards[k].name());
            }
            out += "]}";
        }
    }
    out += "]}";
    return out;
}

} // namespace checards
