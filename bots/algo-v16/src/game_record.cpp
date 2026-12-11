#include "checards/game_record.hpp"

#include <sstream>
#include "checards/json_min.hpp"

namespace checards {

std::string endConditionName(EndCondition e) {
    switch (e) {
        case EndCondition::Ongoing: return "Ongoing";
        case EndCondition::RedWins: return "RedWins";
        case EndCondition::BlackWins: return "BlackWins";
        case EndCondition::DrawMutual: return "DrawMutual";
        case EndCondition::DrawInactivity: return "DrawInactivity";
        case EndCondition::AbortedPlyLimit: return "AbortedPlyLimit";
    }
    return "Ongoing";
}

bool endConditionFromName(const std::string& s, EndCondition& out) {
    static const EndCondition all[] = {EndCondition::Ongoing, EndCondition::RedWins, EndCondition::BlackWins,
                                       EndCondition::DrawMutual, EndCondition::DrawInactivity,
                                       EndCondition::AbortedPlyLimit};
    for (EndCondition e : all)
        if (endConditionName(e) == s) { out = e; return true; }
    return false;
}

std::string boardSignature(const Board& b) {
    std::ostringstream o;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            if (t.count == 0) continue;
            o << x << y << ':';
            for (int i = 0; i < t.count; i++) {
                const Card& c = t.cards[i];
                o << static_cast<int>(c.owner) << '.' << static_cast<int>(c.rank) << '.' << static_cast<int>(c.suit)
                  << (c.revealed ? 'r' : 'h') << (c.isInitial ? 'i' : 's') << ',';
            }
            o << ';';
        }
    o << "|a" << b.acesAlive[0] << ',' << b.acesAlive[1] << "|d" << b.drawPileSize[0] << ',' << b.drawPileSize[1]
      << "|e" << static_cast<int>(b.endCondition) << "|i" << b.inactivityPlies << "|p" << b.totalPlies << "|t"
      << b.currentTurnNumber;
    return o.str();
}

namespace {

void putCards(std::ostringstream& o, const std::vector<Card>& cards) {
    o << '[';
    for (size_t i = 0; i < cards.size(); i++) {
        if (i) o << ',';
        o << '[' << static_cast<int>(cards[i].rank) << ',' << static_cast<int>(cards[i].suit) << ']';
    }
    o << ']';
}

bool getCards(const json::Value& v, Faction owner, std::vector<Card>& out) {
    if (!v.isArray()) return false;
    out.clear();
    for (const auto& c : v.arr) {
        if (!c.isArray() || c.size() != 2) return false;
        out.push_back(Card(static_cast<Rank>(c[0].asInt()), static_cast<Suit>(c[1].asInt()), owner));
    }
    return true;
}

} // namespace

std::string gameRecordToJson(const GameRecord& r) {
    std::ostringstream o;
    o << "{\"v\":1,\"end\":" << json::escape(endConditionName(r.end)) << ",\"plies\":" << r.plies << ",\"setup\":[";
    bool first = true;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = r.initial.grid[x][y];
            for (int i = 0; i < t.count; i++) {
                const Card& c = t.cards[i];
                if (!first) o << ',';
                first = false;
                o << '[' << x << ',' << y << ',' << static_cast<int>(c.owner) << ',' << static_cast<int>(c.rank) << ','
                  << static_cast<int>(c.suit) << ',' << (c.isInitial ? 1 : 0) << ',' << (c.revealed ? 1 : 0) << ']';
            }
        }
    o << "],\"piles\":[";
    for (int f = 0; f < 2; f++) {
        if (f) o << ',';
        o << '[';
        for (size_t i = 0; i < r.piles[f].size(); i++) {
            if (i) o << ',';
            o << '[' << static_cast<int>(r.piles[f][i].first) << ',' << static_cast<int>(r.piles[f][i].second) << ']';
        }
        o << ']';
    }
    o << "],\"moves\":[";
    for (size_t i = 0; i < r.moves.size(); i++) {
        const GameRecordMove& m = r.moves[i];
        if (i) o << ',';
        o << '[' << static_cast<int>(m.mover) << ',' << (m.action.isSpawn ? 1 : 0) << ',' << static_cast<int>(m.action.from.x)
          << ',' << static_cast<int>(m.action.from.y) << ',' << static_cast<int>(m.action.to.x) << ','
          << static_cast<int>(m.action.to.y) << ',' << static_cast<int>(m.action.cardRank) << ','
          << static_cast<int>(m.action.cardSuit) << ',' << static_cast<int>(m.spawnRank) << ','
          << static_cast<int>(m.spawnSuit) << ',' << (m.wasAttack ? 1 : 0) << ',' << (m.turnEnded ? 1 : 0) << ']';
    }
    o << "],\"combats\":[";
    for (size_t i = 0; i < r.combats.size(); i++) {
        const GameRecordCombat& c = r.combats[i];
        if (i) o << ',';
        o << '[' << c.ply << ',' << static_cast<int>(c.event.at.x) << ',' << static_cast<int>(c.event.at.y) << ','
          << static_cast<int>(c.event.attacker) << ',' << (c.event.attackerDied ? 1 : 0) << ','
          << (c.event.defenderDied ? 1 : 0) << ',';
        putCards(o, c.event.attackerCards);
        o << ',';
        putCards(o, c.event.defenderCards);
        o << ']';
    }
    o << "],\"meta\":{";
    bool firstMeta = true;
    for (const auto& kv : r.meta) {
        if (!firstMeta) o << ',';
        firstMeta = false;
        o << json::escape(kv.first) << ':' << kv.second;
    }
    o << "}}";
    return o.str();
}

bool gameRecordFromJson(const std::string& line, GameRecord& out, std::string* err) {
    auto bad = [&](const std::string& m) { if (err) *err = m; return false; };
    json::Value v;
    std::string perr;
    if (!json::parse(line, v, &perr)) return bad("json: " + perr);
    if (!v.isObject() || v.getInt("v", 0) != 1) return bad("unsupported game-record version");
    out = GameRecord{};
    if (!endConditionFromName(v.getString("end"), out.end)) return bad("bad end condition");
    out.plies = v.getInt("plies");

    const json::Value* setup = v.find("setup");
    if (!setup || !setup->isArray()) return bad("missing setup");
    Board b;
    for (const auto& c : setup->arr) {
        if (!c.isArray() || c.size() != 7) return bad("bad setup entry");
        Card card(static_cast<Rank>(c[3].asInt()), static_cast<Suit>(c[4].asInt()), static_cast<Faction>(c[2].asInt()),
                  c[5].asInt() != 0);
        card.revealed = c[6].asInt() != 0;
        Coordinate at{static_cast<int8_t>(c[0].asInt()), static_cast<int8_t>(c[1].asInt())};
        if (!at.valid() || !b.at(at).push(card)) return bad("bad setup square");
    }
    b.recomputeAcesAlive();

    const json::Value* piles = v.find("piles");
    if (!piles || !piles->isArray() || piles->size() != 2) return bad("missing piles");
    for (int f = 0; f < 2; f++) {
        std::vector<Card> cards;
        if (!getCards((*piles)[static_cast<size_t>(f)], static_cast<Faction>(f), cards)) return bad("bad pile");
        for (const auto& c : cards) out.piles[f].push_back({c.rank, c.suit});
        b.drawPileSize[f] = static_cast<int>(cards.size());
    }
    out.initial = b;

    const json::Value* moves = v.find("moves");
    if (!moves || !moves->isArray()) return bad("missing moves");
    for (const auto& m : moves->arr) {
        if (!m.isArray() || m.size() != 12) return bad("bad move entry");
        GameRecordMove gm;
        gm.mover = static_cast<Faction>(m[0].asInt());
        gm.action.isSpawn = m[1].asInt() != 0;
        gm.action.from = Coordinate{static_cast<int8_t>(m[2].asInt()), static_cast<int8_t>(m[3].asInt())};
        gm.action.to = Coordinate{static_cast<int8_t>(m[4].asInt()), static_cast<int8_t>(m[5].asInt())};
        gm.action.cardRank = static_cast<Rank>(m[6].asInt());
        gm.action.cardSuit = static_cast<Suit>(m[7].asInt());
        if (!gm.action.isSpawn) {
            const int dx = gm.action.to.x - gm.action.from.x, dy = gm.action.to.y - gm.action.from.y;
            gm.action.direction = -1;
            for (int d = 0; d < kNumDirections; d++)
                if (kDx[d] == dx && kDy[d] == dy) gm.action.direction = d;
        }
        gm.spawnRank = static_cast<Rank>(m[8].asInt());
        gm.spawnSuit = static_cast<Suit>(m[9].asInt());
        gm.wasAttack = m[10].asInt() != 0;
        gm.turnEnded = m[11].asInt() != 0;
        out.moves.push_back(gm);
    }

    if (const json::Value* meta = v.find("meta")) {
        if (meta->isObject())
            for (const auto& kv : meta->obj) {
                const json::Value& mv = kv.second;
                if (mv.isString()) out.meta[kv.first] = json::escape(mv.str);
                else if (mv.isBool()) out.meta[kv.first] = mv.b ? "true" : "false";
                else if (mv.isNumber()) {
                    std::ostringstream num;
                    num << mv.num;
                    out.meta[kv.first] = num.str();
                }
            }
    }

    const json::Value* combats = v.find("combats");
    if (combats && combats->isArray()) {
        for (const auto& c : combats->arr) {
            if (!c.isArray() || c.size() != 8) return bad("bad combat entry");
            GameRecordCombat gc;
            gc.ply = c[0].asInt();
            gc.event.at = Coordinate{static_cast<int8_t>(c[1].asInt()), static_cast<int8_t>(c[2].asInt())};
            gc.event.attacker = static_cast<Faction>(c[3].asInt());
            gc.event.defender = otherFaction(gc.event.attacker);
            gc.event.attackerDied = c[4].asInt() != 0;
            gc.event.defenderDied = c[5].asInt() != 0;
            if (!getCards(c[6], gc.event.attacker, gc.event.attackerCards)) return bad("bad combat cards");
            if (!getCards(c[7], gc.event.defender, gc.event.defenderCards)) return bad("bad combat cards");
            out.combats.push_back(gc);
        }
    }
    return true;
}

bool replayGameRecord(const GameRecord& r, Board* finalOut, std::string* err,
                      const std::function<void(const Board&, const TurnContext&, int ply)>& beforeAction) {
    auto bad = [&](const std::string& m) { if (err) *err = m; return false; };
    Board board = r.initial;
    std::vector<std::pair<Rank, Suit>> piles[2] = {r.piles[0], r.piles[1]};
    board.drawPileSize[0] = static_cast<int>(piles[0].size());
    board.drawPileSize[1] = static_cast<int>(piles[1].size());
    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);
    size_t combatCursor = 0;

    for (size_t ply = 0; ply < r.moves.size(); ply++) {
        const GameRecordMove& m = r.moves[ply];
        const std::string at = "ply " + std::to_string(ply) + ": ";
        if (board.isTerminal()) return bad(at + "game already over");
        if (m.mover != ctx.mover) return bad(at + "wrong mover");
        if (beforeAction) beforeAction(board, ctx, static_cast<int>(ply));
        bool legal = false;
        for (const Action& a : generateLegalActions(board, ctx)) {
            if (a.isSpawn != m.action.isSpawn) continue;
            if (a.isSpawn ? (a.to == m.action.to)
                          : (a.from == m.action.from && a.to == m.action.to && a.cardRank == m.action.cardRank &&
                             a.cardSuit == m.action.cardSuit)) {
                legal = true;
                break;
            }
        }
        if (!legal) return bad(at + "recorded action is not legal");
        Rank sr = RankVal::Joker;
        Suit ss = SuitVal::JokerSuit;
        const int fi = factionIndex(m.mover);
        if (m.action.isSpawn && !piles[fi].empty()) {
            sr = piles[fi].back().first;
            ss = piles[fi].back().second;
            piles[fi].pop_back();
            if (sr != m.spawnRank || ss != m.spawnSuit) return bad(at + "spawn drew a different card");
        }
        const bool wasAttack = !m.action.isSpawn && board.at(m.action.to).hasFaction(otherFaction(m.mover));
        if (wasAttack != m.wasAttack) return bad(at + "attack flag differs");
        ApplyOutcome out = applyAction(board, ctx, m.action, sr, ss);
        board.drawPileSize[fi] = static_cast<int>(piles[fi].size());
        board.totalPlies++;
        if (out.turnEnded != m.turnEnded) return bad(at + "turn boundary differs");
        if (out.turnEnded) {
            std::vector<CombatEvent> events = resolveAllCombats(board, m.mover);
            for (const auto& ev : events) {
                if (combatCursor >= r.combats.size()) return bad(at + "extra combat in replay");
                const GameRecordCombat& rc = r.combats[combatCursor++];
                if (rc.ply != static_cast<int>(ply) || !(rc.event.at == ev.at) || rc.event.attackerDied != ev.attackerDied ||
                    rc.event.defenderDied != ev.defenderDied || rc.event.attackerCards.size() != ev.attackerCards.size() ||
                    rc.event.defenderCards.size() != ev.defenderCards.size())
                    return bad(at + "combat outcome differs");
            }
            if (!board.isTerminal()) {
                if (m.mover == Faction::Black) board.currentTurnNumber++;
                ctx.resetForNewTurn(otherFaction(m.mover));
            }
        }
    }
    if (combatCursor != r.combats.size()) return bad("replay produced fewer combats than recorded");
    EndCondition end = board.endCondition == EndCondition::Ongoing ? EndCondition::AbortedPlyLimit : board.endCondition;
    if (end != r.end) return bad("end condition differs: replay " + endConditionName(end) + ", record " + endConditionName(r.end));
    if (finalOut) *finalOut = board;
    return true;
}

} // namespace checards
