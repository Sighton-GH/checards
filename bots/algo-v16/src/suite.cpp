#include "checards/suite.hpp"

#include <algorithm>
#include <chrono>
#include <sstream>
#include "checards/belief.hpp"

namespace checards {

namespace {

int acesOf(const Board& b, Faction f) {
    int n = 0;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++)
            for (int i = 0; i < b.grid[x][y].count; i++) {
                const Card& c = b.grid[x][y].cards[i];
                if (c.owner == f && c.rank == RankVal::Ace) n++;
            }
    return n;
}

// The legal action that moves the card (r, s) of ctx.mover from `from` to `to`, if there is one.
bool findStep(const Board& b, const TurnContext& ctx, Coordinate from, Coordinate to, Rank r, Suit s, Action& out) {
    for (const Action& a : generateLegalActions(b, ctx))
        if (!a.isSpawn && a.from == from && a.to == to && a.cardRank == r && a.cardSuit == s) { out = a; return true; }
    return false;
}

struct Attacker {
    Coordinate at;
    Rank rank;
    Suit suit;
    int dist;
};

// Plays `who` (in order) onto `target` along shortest paths given by `dist`; false if some step is not legal.
bool bringOnto(Board& b, TurnContext& ctx, const std::vector<Attacker>& who, Coordinate target,
               const int dist[kBoardSize][kBoardSize]) {
    for (const Attacker& a : who) {
        Coordinate cur = a.at;
        while (!(cur == target)) {
            bool stepped = false;
            for (int dir = 0; dir < 8 && !stepped; dir++) {
                const Coordinate n{static_cast<int8_t>(cur.x + kDx[dir]), static_cast<int8_t>(cur.y + kDy[dir])};
                if (!n.valid() || dist[n.x][n.y] != dist[cur.x][cur.y] - 1) continue;
                Action step;
                if (!findStep(b, ctx, cur, n, a.rank, a.suit, step)) continue;
                applyAction(b, ctx, step);
                cur = n;
                stepped = true;
            }
            if (!stepped) return false;
        }
    }
    return true;
}

} // namespace

bool canKillAceNextTurn(const Board& b, Faction attacker) {
    const Faction me = otherFaction(attacker);
    const int before = acesOf(b, me);
    if (before == 0) return false;
    for (int sx = 0; sx < kBoardSize; sx++)
        for (int sy = 0; sy < kBoardSize; sy++) {
            const Tile& st = b.grid[sx][sy];
            bool ace = false;
            for (int i = 0; i < st.count; i++) ace |= st.cards[i].owner == me && st.cards[i].rank == RankVal::Ace;
            if (!ace) continue;
            const Coordinate target{static_cast<int8_t>(sx), static_cast<int8_t>(sy)};
            // Reverse BFS: king steps from the target through squares that hold none of our cards.
            int dist[kBoardSize][kBoardSize];
            for (auto& row : dist) for (int& d : row) d = 99;
            dist[sx][sy] = 0;
            std::vector<Coordinate> queue{target};
            for (size_t qi = 0; qi < queue.size(); qi++) {
                const Coordinate c = queue[qi];
                if (dist[c.x][c.y] >= kMovesPerTurn) continue;
                for (int dir = 0; dir < 8; dir++) {
                    const Coordinate n{static_cast<int8_t>(c.x + kDx[dir]), static_cast<int8_t>(c.y + kDy[dir])};
                    if (!n.valid() || dist[n.x][n.y] != 99 || b.at(n).hasFaction(me)) continue;
                    dist[n.x][n.y] = dist[c.x][c.y] + 1;
                    queue.push_back(n);
                }
            }
            std::vector<Attacker> cands;
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++) {
                    if (dist[x][y] < 1 || dist[x][y] > kMovesPerTurn) continue;
                    const Tile& t = b.grid[x][y];
                    for (int i = 0; i < t.count; i++)
                        if (t.cards[i].owner == attacker)
                            cands.push_back({Coordinate{static_cast<int8_t>(x), static_cast<int8_t>(y)}, t.cards[i].rank,
                                             t.cards[i].suit, dist[x][y]});
                }
            auto tryAttack = [&](const std::vector<Attacker>& who) {
                Board w = b;
                TurnContext ctx;
                ctx.resetForNewTurn(attacker);
                if (!bringOnto(w, ctx, who, target, dist)) return false;
                resolveAllCombats(w, attacker);
                return acesOf(w, me) < before;
            };
            const size_t n = cands.size();
            for (size_t i = 0; i < n; i++) {
                if (tryAttack({cands[i]})) return true;
                for (size_t j = i + 1; j < n; j++) {
                    if (cands[i].dist + cands[j].dist > kMovesPerTurn) continue;
                    // farther card first, so a nearer card never blocks its path by standing on the target early
                    const bool iFirst = cands[i].dist >= cands[j].dist;
                    if (tryAttack(iFirst ? std::vector<Attacker>{cands[i], cands[j]} : std::vector<Attacker>{cands[j], cands[i]}))
                        return true;
                    for (size_t k = j + 1; k < n; k++)
                        if (cands[i].dist + cands[j].dist + cands[k].dist <= kMovesPerTurn &&
                            tryAttack({cands[i], cands[j], cands[k]}))
                            return true;
                }
            }
        }
    return false;
}

bool positionAt(const GameRecord& rec, int ply, Board& board, TurnContext& ctx, std::vector<CombatEvent>& history,
                std::string* err) {
    bool found = false;
    std::string e;
    const bool ok = replayGameRecord(rec, nullptr, &e, [&](const Board& b, const TurnContext& c, int p) {
        if (p == ply) { board = b; ctx = c; found = true; }
    });
    if (!ok) { if (err) *err = e; return false; }
    if (!found) { if (err) *err = "ply " + std::to_string(ply) + " is not in the record"; return false; }
    history.clear();
    for (const auto& c : rec.combats)
        if (c.ply < ply) history.push_back(c.event);
    return true;
}

std::vector<SuitePosition> aceLossPositions(const GameRecord& rec, Faction side, std::string* err) {
    struct Mark { int ply; Faction mover; int aces; };
    std::vector<Mark> marks;
    Board fin;
    std::string e;
    const bool ok = replayGameRecord(rec, &fin, &e, [&](const Board& b, const TurnContext& c, int p) {
        if (c.movesRemaining == kMovesPerTurn) marks.push_back({p, c.mover, acesOf(b, side)});
    });
    std::vector<SuitePosition> out;
    if (!ok) { if (err) *err = e; return out; }
    marks.push_back({static_cast<int>(rec.moves.size()), Faction::None, acesOf(fin, side)});
    for (size_t i = 0; i + 1 < marks.size(); i++) {
        if (marks[i].mover != side) continue;
        size_t j = i + 1;                      // the opponent's turn start (or the end)
        size_t k = j;                          // our next turn start (or the end)
        while (k + 1 < marks.size() && marks[k].mover != side) k++;
        const int afterOwn = marks[j].aces, atNext = marks[k].aces;
        const int lostOwn = marks[i].aces - afterOwn, lostReply = afterOwn - atNext;
        if (lostOwn + lostReply <= 0) continue;
        SuitePosition p;
        p.rec = rec;
        p.ply = marks[i].ply;
        p.side = side;
        p.lostOwn = lostOwn;
        p.lostReply = lostReply;
        for (int m = p.ply; m < static_cast<int>(rec.moves.size()) && rec.moves[static_cast<size_t>(m)].mover == side; m++) {
            p.played.push_back(rec.moves[static_cast<size_t>(m)].action);
            if (rec.moves[static_cast<size_t>(m)].turnEnded) break;
        }
        out.push_back(std::move(p));
    }
    return out;
}

std::vector<Action> botTurnAt(const SuitePosition& p, const AlgoConfig& cfg, uint64_t seed, double* thinkMs) {
    Board board;
    TurnContext ctx;
    std::vector<CombatEvent> history;
    std::vector<Action> turn;
    if (!positionAt(p.rec, p.ply, board, ctx, history)) return turn;
    AlgoActor actor(p.side, cfg, seed);
    for (const auto& ev : history) {
        const std::vector<CombatEvent> one{ev};
        actor.observe(Action{}, false, otherFaction(p.side), board, ctx, &one);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < kMovesPerTurn; step++) {
        const Action a = actor.chooseAction(board, ctx);
        turn.push_back(a);
        const ApplyOutcome o = a.isSpawn ? applyAction(board, ctx, a, RankVal::Nine, suitsOf(p.side)[0]) : applyAction(board, ctx, a);
        if (o.turnEnded) break;
    }
    if (thinkMs) *thinkMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return turn;
}

AceRisk aceRisk(const SuitePosition& p, const std::vector<Action>& turn, int worlds, uint64_t worldSeed,
                const Board* exactWorld) {
    AceRisk r;
    Board board;
    TurnContext ctx;
    std::vector<CombatEvent> history;
    if (!positionAt(p.rec, p.ply, board, ctx, history)) return r;
    // The public belief: a default (uniform-prior) actor fed every reveal so far.
    AlgoActor observer(p.side, AlgoConfig{}, 1);
    for (const auto& ev : history) {
        const std::vector<CombatEvent> one{ev};
        observer.observe(Action{}, false, otherFaction(p.side), board, ctx, &one);
    }
    const BeliefState& belief = *observer.beliefState();
    std::mt19937 rng(static_cast<uint32_t>(worldSeed));
    const int n = exactWorld ? 1 : worlds;
    for (int w = 0; w < n; w++) {
        Determinization d;
        if (exactWorld) d.board = *exactWorld;
        else d = determinize(board, p.side, belief, rng);
        Board b = d.board;
        TurnContext c = ctx;
        const int before = acesOf(b, p.side);
        auto& draws = d.futureDraws[factionIndex(p.side)];
        bool legal = true;
        for (const Action& a : turn) {
            if (c.movesRemaining <= 0) break;
            Rank sr = RankVal::Nine;
            Suit ss = suitsOf(p.side)[0];
            if (a.isSpawn && !draws.empty()) { sr = draws.front().first; ss = draws.front().second; draws.erase(draws.begin()); }
            Action real;
            if (a.isSpawn) {
                real = a;
            } else if (!findStep(b, c, a.from, a.to, a.cardRank, a.cardSuit, real)) {
                legal = false; // cannot happen with our own (known) cards; counted as a loss to be safe
                break;
            }
            const ApplyOutcome o = applyAction(b, c, real, sr, ss);
            if (o.turnEnded) break;
        }
        r.worlds++;
        if (!legal) { r.ownLoss++; continue; }
        resolveAllCombats(b, p.side);
        if (acesOf(b, p.side) < before) { r.ownLoss++; continue; }
        if (!b.isTerminal() && canKillAceNextTurn(b, otherFaction(p.side))) r.replyLoss++;
    }
    return r;
}

std::string describeTurn(const std::vector<Action>& turn) {
    std::ostringstream o;
    for (size_t i = 0; i < turn.size(); i++) {
        const Action& a = turn[i];
        if (i) o << ", ";
        if (a.isSpawn) o << "spawn (" << int(a.to.x) << "," << int(a.to.y) << ")";
        else o << Card(a.cardRank, a.cardSuit, Faction::None).name() << " " << int(a.from.x) << int(a.from.y) << ">"
               << int(a.to.x) << int(a.to.y);
    }
    return o.str();
}

} // namespace checards
