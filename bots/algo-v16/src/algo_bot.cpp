#include "checards/algo_bot.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <tuple>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include "checards/ai_player.hpp"
#include "checards/baseline_bots.hpp"
#include "checards/combat.hpp"
#include "checards/features.hpp"
#include "checards/network.hpp"

namespace checards {

namespace {

inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline double cardValue(const Card& c, const AlgoConfig& cfg) {
    const int p = rankPlaneIndex(c.rank);
    return p >= 0 ? cfg.rankValue[static_cast<size_t>(p)] : 0.0;
}

inline double hiddenBonus(const Card& c, const AlgoConfig& cfg) {
    if (c.revealed) return 0.0;
    if (c.rank == RankVal::Ace) return cfg.hiddenAce;
    if (c.rank == RankVal::Joker) return cfg.hiddenJoker;
    return cfg.hiddenCourt;
}

inline int chebyshev(int x0, int y0, int x1, int y1) { return std::max(std::abs(x0 - x1), std::abs(y0 - y1)); }

// King-move BFS distances FROM `t`. Squares holding `defender` cards (other than t itself) are impassable:
// stepping onto them would be an attack there, which freezes the card.
void bfsDistances(const Board& b, Coordinate t, Faction defender, int dist[kBoardSize][kBoardSize]) {
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) dist[x][y] = 99;
    int qx[kNumSquares], qy[kNumSquares], head = 0, tail = 0;
    dist[t.x][t.y] = 0;
    qx[tail] = t.x; qy[tail] = t.y; tail++;
    while (head < tail) {
        const int cx = qx[head], cy = qy[head];
        head++;
        const int nd = dist[cx][cy] + 1;
        if (nd > 3) continue;
        for (int d = 0; d < kNumDirections; d++) {
            const int nx = cx + kDx[d], ny = cy + kDy[d];
            if (nx < 0 || ny < 0 || nx >= kBoardSize || ny >= kBoardSize) continue;
            if (dist[nx][ny] <= nd) continue;
            dist[nx][ny] = nd;
            // A defender square is a dead end: an attacker may START there? No - attackers never share a square
            // with defenders after combat resolution, so a defender square can only be passed through, which is
            // illegal. Keep its distance (unused) but do not expand from it.
            if (b.grid[nx][ny].hasFaction(defender)) continue;
            qx[tail] = nx; qy[tail] = ny; tail++;
        }
    }
}

struct AttackerCard {
    int x, y;
    Card card;
};

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------------------------------------
bool parseAlgoConfig(const std::string& options, AlgoConfig& out, std::string* err) {
    auto bad = [&](const std::string& m) { if (err) *err = m; return false; };
    out = AlgoConfig{};
    if (options.empty() || options == "default") return true;
    std::stringstream ss(options);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const size_t eq = item.find('=');
        if (eq == std::string::npos) return bad("algo option '" + item + "' is not key=value");
        const std::string k = item.substr(0, eq);
        const std::string vs = item.substr(eq + 1);
        if (k == "net") { out.netPath = vs; continue; } // non-numeric options
        if (k == "evalw") { out.evalPath = vs; continue; }
        if (k == "priorPath") { out.priorPath = vs; continue; }
        char* end = nullptr;
        const double v = std::strtod(vs.c_str(), &end);
        if (!end || *end != '\0' || vs.empty()) return bad("algo option '" + k + "': '" + vs + "' is not a number");
        const int iv = static_cast<int>(v);
        if (k == "worlds") out.worlds = std::max(1, iv);
        else if (k == "quickWorlds") out.quickWorlds = std::max(1, iv);
        else if (k == "beam1") out.beam1 = std::max(1, iv);
        else if (k == "beam2") out.beam2 = std::max(1, iv);
        else if (k == "final") out.finalCandidates = std::max(1, iv);
        else if (k == "reply") out.reply = iv;
        else if (k == "replyCandidates") out.replyCandidates = std::max(1, iv);
        else if (k == "replyBeam") out.replyBeam = std::max(1, iv);
        else if (k == "oppInfo") out.oppInfo = iv;
        else if (k == "oppViews") out.oppViews = std::max(1, iv);
        else if (k == "setup") out.setup = iv;
        else if (k == "vJoker") out.rankValue[0] = v;
        else if (k == "vAce") out.rankValue[1] = v;
        else if (k == "v9") out.rankValue[2] = v;
        else if (k == "v10") out.rankValue[3] = v;
        else if (k == "vJ") out.rankValue[4] = v;
        else if (k == "vQ") out.rankValue[5] = v;
        else if (k == "vK") out.rankValue[6] = v;
        else if (k == "hiddenAce") out.hiddenAce = v;
        else if (k == "hiddenJoker") out.hiddenJoker = v;
        else if (k == "hiddenCourt") out.hiddenCourt = v;
        else if (k == "revealedAce") out.revealedAce = v;
        else if (k == "pileFactor") out.pileFactor = v;
        else if (k == "advance") out.advance = v;
        else if (k == "threatOpp") out.threatOpp = v;
        else if (k == "threatOwn") out.threatOwn = v;
        else if (k == "hiddenTarget") out.hiddenTarget = v;
        else if (k == "winBonus") out.winBonus = v;
        else if (k == "hiddenAceTarget") out.hiddenAceTarget = v;
        else if (k == "loneAce") out.loneAce = v;
        else if (k == "aceGuard") out.aceGuard = v;
        else if (k == "aceJoker") out.aceJoker = v;
        else if (k == "hunt") out.hunt = v;
        else if (k == "huntBare") out.huntBare = v;
        else if (k == "huntFlee") out.huntFlee = iv;
        else if (k == "aceTwin") out.aceTwin = v;
        else if (k == "klOppLook") out.klOppLook = v;
        else if (k == "klOppPartial") out.klOppPartial = v != 0.0;
        else if (k == "endCards") out.endCards = iv;
        else if (k == "endBeam") out.endBeam = iv;
        else if (k == "suspicion") out.suspicion = v;
        else if (k == "suspFloor") out.suspFloor = v;
        else if (k == "prior") out.prior = iv;
        else if (k == "priorMix") out.priorMix = std::max(0.0, std::min(1.0, v));
        else if (k == "contempt") out.contempt = v;
        else if (k == "drawPressure") out.drawPressure = v;
        else if (k == "drawPressureAhead") out.drawPressureAhead = v;
        else if (k == "nnWeight") out.nnWeight = v;
        else if (k == "nnScale") out.nnScale = v;
        else if (k == "nnPhase") out.nnPhase = iv;
        else if (k == "eval") out.evalMode = iv;
        else if (k == "kl") out.kl = iv;
        else if (k == "klCands") out.klCands = std::max(1, iv);
        else if (k == "klDeep") out.klDeep = std::max(0, iv);
        else if (k == "ownPartial") out.ownPartial = std::max(0.0, v);
        else if (k == "klDeepGate") out.klDeepGate = v;
        else if (k == "klReply") out.klReply = std::max(0, iv);
        else if (k == "klReplyWorlds") out.klReplyWorlds = std::max(1, iv);
        else if (k == "klReplyPool") out.klReplyPool = std::max(1, iv);
        else if (k == "jokerRead") out.jokerRead = std::min(1.0, std::max(0.0, v));
        else if (k == "jokerMix") out.jokerMix = std::min(1.0, std::max(0.0, v));
        else if (k == "atkExpose") out.atkExpose = std::max(0.0, v);
        else if (k == "atkFix") out.atkFix = v != 0.0;
        else if (k == "threatNext") out.threatNext = std::max(0.0, v);
        else if (k == "threatNextSym") out.threatNextSym = v != 0.0;
        else if (k == "selfRead") out.selfRead = std::min(1.0, std::max(0.0, v));
        else if (k == "guardJoker") out.guardJoker = iv != 0;
        else if (k == "klOppCands") out.klOppCands = std::max(1, iv);
        else if (k == "klOppBeam") out.klOppBeam = std::max(1, iv);
        else if (k == "klViews") out.klViews = std::max(0, iv);
        else if (k == "klTrue") out.klTrue = std::min(1.0, std::max(0.0, v));
        else if (k == "klIters") out.klIters = std::max(1, iv);
        else if (k == "klPurify") out.klPurify = std::max(1, iv);
        else if (k == "klMinProb") out.klMinProb = v;
        else if (k == "klWorlds") out.klWorlds = std::max(1, iv);
        else if (k == "cheat") out.cheat = iv;
        else if (k == "deep") out.deep = iv;
        else if (k == "pressOwn") out.pressOwn = v;
        else if (k == "pressOpp") out.pressOpp = v;
        else if (k == "pressTurns") out.pressTurns = std::max(2, std::min(5, iv));
        else if (k == "pressGamma") out.pressGamma = v;
        else if (k == "deepCands") out.deepCands = std::max(1, iv);
        else if (k == "deepReplies") out.deepReplies = std::max(1, iv);
        else if (k == "deepBeam") out.deepBeam = std::max(1, iv);
        else if (k == "deepWorlds") out.deepWorlds = std::max(1, iv);
        else if (k == "evalScale") out.evalScale = v;
        else return bad("unknown algo option '" + k + "'");
    }
    if (out.evalMode == 1) {
        out.evalW = defaultLearnedWeights();
        if (!out.evalPath.empty() && !loadLearnedWeights(out.evalPath, out.evalW))
            return bad("cannot read evaluation weights '" + out.evalPath + "'");
    }
    if (!out.priorPath.empty()) {
        std::string perr;
        if (!loadPriorTable(out.priorPath, out.priorFile, &perr)) return bad("priorPath: " + perr);
        out.prior = 1;
    }
    return true;
}

bool loadPriorTable(const std::string& path, PriorTable& out, std::string* err) {
    std::ifstream in(path);
    if (!in) { if (err) *err = "cannot read '" + path + "'"; return false; }
    std::vector<double> v;
    std::string line;
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        std::stringstream ls(line);
        double x;
        while (ls >> x) v.push_back(x);
        if (!ls.eof()) { if (err) *err = "'" + path + "': not a number in '" + line + "'"; return false; }
    }
    if (v.size() != static_cast<size_t>(kNumRankPlanes * kPriorBuckets)) {
        if (err) *err = "'" + path + "': expected " + std::to_string(kNumRankPlanes * kPriorBuckets) + " numbers, read " +
                        std::to_string(v.size());
        return false;
    }
    for (size_t i = 0; i < v.size(); i++) {
        if (!(v[i] >= 0.0)) { if (err) *err = "'" + path + "': negative or NaN weight"; return false; }
        out[i / kPriorBuckets][i % kPriorBuckets] = v[i];
    }
    return true;
}

bool savePriorTable(const std::string& path, const PriorTable& t, const std::string& comment) {
    std::ofstream o(path, std::ios::binary);
    if (!o) return false;
    o << "# checards prior table (fit-prior --out): rows Jkr A 9 10 J Q K, columns buckets 0-7 (algo_bot.hpp)\n";
    if (!comment.empty()) o << "# " << comment << "\n";
    o << std::setprecision(17);
    for (const auto& row : t) {
        for (size_t b = 0; b < row.size(); b++) o << (b ? " " : "") << row[b];
        o << "\n";
    }
    return static_cast<bool>(o);
}

std::string describeAlgoConfig(const AlgoConfig& c) {
    std::ostringstream o;
    o << "worlds=" << c.worlds << ",quickWorlds=" << c.quickWorlds << ",beam1=" << c.beam1 << ",beam2=" << c.beam2
      << ",final=" << c.finalCandidates << ",reply=" << c.reply << ",replyCandidates=" << c.replyCandidates
      << ",replyBeam=" << c.replyBeam << ",oppInfo=" << c.oppInfo << ",oppViews=" << c.oppViews << ",setup=" << c.setup
      << ",threatOpp=" << c.threatOpp << ",threatOwn=" << c.threatOwn << ",hiddenTarget=" << c.hiddenTarget
      << ",revealedAce=" << c.revealedAce << ",advance=" << c.advance << ",pileFactor=" << c.pileFactor
      << ",hiddenAceTarget=" << c.hiddenAceTarget << ",loneAce=" << c.loneAce << ",aceGuard=" << c.aceGuard
      << ",prior=" << c.prior << ",contempt=" << c.contempt << ",drawPressure=" << c.drawPressure
      << ",drawPressureAhead=" << c.drawPressureAhead;
    if (!c.netPath.empty())
        o << ",net=" << c.netPath << ",nnWeight=" << c.nnWeight << ",nnScale=" << c.nnScale << ",nnPhase=" << c.nnPhase;
    return o.str();
}

// ---------------------------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------------------------
double algoBestAttackGain(const Board& b, Faction attacker, const AlgoConfig& c, bool attackerIsOpponent, int budget) {
    const Faction defender = otherFaction(attacker);
    AttackerCard atk[2 * kPersonalDeck];
    int nAtk = 0;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            for (int i = 0; i < t.count; i++)
                if (t.cards[i].owner == attacker && nAtk < 2 * kPersonalDeck) atk[nAtk++] = {x, y, t.cards[i]};
        }
    if (nAtk == 0) return 0.0;
    const int attackerAces = b.acesAlive[factionIndex(attacker)];
    const int defenderAces = b.acesAlive[factionIndex(defender)];

    double best = 0.0;
    int dist[kBoardSize][kBoardSize];
    double susp[kBoardSize][kBoardSize];
    bool suspReady = false;
    for (int tx = 0; tx < kBoardSize; tx++) {
        for (int ty = 0; ty < kBoardSize; ty++) {
            const Tile& tile = b.grid[tx][ty];
            if (!tile.hasFaction(defender) || tile.hasFaction(attacker)) continue;
            bool near = false;
            for (int i = 0; i < nAtk && !near; i++) near = chebyshev(atk[i].x, atk[i].y, tx, ty) <= budget;
            if (!near) continue;
            bfsDistances(b, Coordinate{static_cast<int8_t>(tx), static_cast<int8_t>(ty)}, defender, dist);

            bool defenderNear = false; // v14 atkExpose: another defender card within one turn of the target
            bool defenderAceNear = false; // v15 atkFix: ... and one of them an ace (it beats any stack without a Joker)
            if (c.atkExpose > 0.0)
                for (int u = 0; u < kBoardSize; u++)
                    for (int v = 0; v < kBoardSize; v++)
                        if ((u != tx || v != ty) && b.grid[u][v].hasFaction(defender) && chebyshev(u, v, tx, ty) <= kMovesPerTurn) {
                            defenderNear = true;
                            if (b.grid[u][v].countAces(defender) > 0) defenderAceNear = true;
                        }
            const StackSummary def = summarize(tile, defender);
            double defVal = 0.0;
            bool allHidden = true;
            for (int i = 0; i < tile.count; i++) {
                if (tile.cards[i].owner != defender) continue;
                defVal += cardValue(tile.cards[i], c);
                if (tile.cards[i].revealed) allHidden = false;
            }
            if (def.aces > 0 && def.aces >= defenderAces) defVal += c.winBonus;

            int cand[2 * kPersonalDeck], cost[2 * kPersonalDeck], nc = 0;
            for (int i = 0; i < nAtk; i++) {
                const int d = dist[atk[i].x][atk[i].y];
                if (d >= 1 && d <= budget) { cand[nc] = i; cost[nc] = d; nc++; }
            }
            if (nc == 0) continue;
            auto gainOf = [&](const int* sel, int n) {
                StackSummary att;
                double attVal = 0.0;
                for (int k = 0; k < n; k++) {
                    const Card& cd = atk[cand[sel[k]]].card;
                    att.count++;
                    if (cd.rank == RankVal::Ace) att.aces++;
                    else if (cd.rank == RankVal::Joker) att.jokers++;
                    att.sum += cd.value();
                    attVal += cardValue(cd, c);
                }
                const CombatResult r = resolveCombat(att, def);
                double g = 0.0;
                if (r.defenderDies) g += defVal;
                if (r.attackerDies) g -= attVal + ((att.aces > 0 && att.aces >= attackerAces) ? c.winBonus : 0.0);
                else if (c.atkExpose > 0.0 && att.aces > 0 && att.jokers == 0 && defenderNear &&
                         (att.sum < 20 || (c.atkFix && defenderAceNear)) &&
                         !(c.atkFix && r.defenderDies && def.aces > 0 && def.aces >= defenderAces)) {
                    // v14: an ace that wins its fight is left standing on the target square without a guard, and
                    // anything that reaches it next turn kills it. Count that, so a retake we would never make
                    // (because it loses the ace) is not counted as a threat or as protection.
                    double aceVal = 0.0;
                    for (int k = 0; k < n; k++)
                        if (atk[cand[sel[k]]].card.rank == RankVal::Ace) aceVal += cardValue(atk[cand[sel[k]]].card, c);
                    g -= c.atkExpose * (aceVal + (att.aces >= attackerAces ? c.winBonus : 0.0));
                }
                return g;
            };
            double local = 0.0;
            int sel[3];
            for (int i = 0; i < nc; i++) {
                sel[0] = i;
                local = std::max(local, gainOf(sel, 1));
                for (int j = i + 1; j < nc; j++) {
                    if (cost[i] + cost[j] > budget) continue;
                    sel[1] = j;
                    local = std::max(local, gainOf(sel, 2));
                    for (int k = j + 1; k < nc; k++) {
                        if (cost[i] + cost[j] + cost[k] > budget) continue;
                        sel[2] = k;
                        local = std::max(local, gainOf(sel, 3));
                    }
                }
            }
            if (allHidden) {
                const bool ourAceThere = attackerIsOpponent && def.aces > 0;
                if (ourAceThere && c.suspicion > 0.0) {
                    if (!suspReady) { publicAceSuspicion(b, defender, susp); suspReady = true; }
                    local *= std::min(1.0, c.suspFloor + c.suspicion * susp[tx][ty]);
                } else {
                    local *= (ourAceThere && c.hiddenAceTarget >= 0.0) ? c.hiddenAceTarget : c.hiddenTarget;
                }
            }
            best = std::max(best, local);
        }
    }
    return best;
}



void publicAceSuspicion(const Board& b, Faction owner, double out[kBoardSize][kBoardSize]) {
    double total = 0.0;
    int hiddenAces = 0;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            out[x][y] = 0.0;
            const Tile& t = b.grid[x][y];
            int n = 0;
            bool canAce = false, knownAce = false, neverMoved = true;
            for (int i = 0; i < t.count; i++) {
                const Card& c = t.cards[i];
                if (c.owner != owner) continue;
                n++;
                if (c.revealed && c.rank == RankVal::Ace) knownAce = true;
                if (!c.revealed && c.isInitial) {
                    canAce = true;
                    if (c.pubMoved) neverMoved = false;
                    if (c.rank == RankVal::Ace) hiddenAces++;
                }
            }
            if (!canAce || knownAce) continue;
            const int depth = owner == Faction::Red ? y : (kBoardSize - 1 - y);
            const double stat = neverMoved ? std::min(8.0, b.currentTurnNumber / 2.0) : 1.0;
            double w;
            if (depth == 0) w = (5.8 + stat * 1.45) * (n >= 2 ? 1.85 : 1.0);
            else if (depth == 1) w = (2.0 + stat * 0.95) * (n >= 2 ? 1.55 : 1.0);
            else if (depth == 2) w = (0.75 + stat * 0.85) * (n >= 2 ? 1.35 : 1.0);
            else w = (0.95 + stat * 1.25) * (n == 1 ? 0.45 : 1.0);
            out[x][y] = w;
            total += w;
        }
    if (total <= 0.0) return;
    const double mass = std::max(1, hiddenAces);
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) out[x][y] = std::min(1.0, mass * out[x][y] / total);
}

namespace {
// BFS (king moves) from `t` up to maxD; squares holding `defender` cards are dead ends.
void bfsDistancesTo(const Board& b, Coordinate t, Faction defender, int maxD, int dist[kBoardSize][kBoardSize]) {
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) dist[x][y] = 99;
    int qx[kNumSquares], qy[kNumSquares], head = 0, tail = 0;
    dist[t.x][t.y] = 0;
    qx[tail] = t.x; qy[tail] = t.y; tail++;
    while (head < tail) {
        const int cx = qx[head], cy = qy[head];
        head++;
        const int nd = dist[cx][cy] + 1;
        if (nd > maxD) continue;
        for (int d = 0; d < kNumDirections; d++) {
            const int nx = cx + kDx[d], ny = cy + kDy[d];
            if (nx < 0 || ny < 0 || nx >= kBoardSize || ny >= kBoardSize) continue;
            if (dist[nx][ny] <= nd) continue;
            dist[nx][ny] = nd;
            if (b.grid[nx][ny].hasFaction(defender)) continue;
            qx[tail] = nx; qy[tail] = ny; tail++;
        }
    }
}
} // namespace

double algoHunt(const Board& b, Faction side, const AlgoConfig& c) {
    const Faction opp = otherFaction(side);
    double best = 0.0;
    int dist[kBoardSize][kBoardSize];
    int flee[kBoardSize][kBoardSize];
    int hd[kBoardSize][kBoardSize];
    for (int tx = 0; tx < kBoardSize; tx++)
        for (int ty = 0; ty < kBoardSize; ty++) {
            const Tile& tile = b.grid[tx][ty];
            if (tile.hasFaction(side) || summarize(tile, opp).aces == 0) continue;
            const Coordinate tc{static_cast<int8_t>(tx), static_cast<int8_t>(ty)};
            bfsDistancesTo(b, tc, opp, 12, dist);
            // huntFlee: where can their ace stand after its next turn (3 king steps; our squares end the walk)?
            if (c.huntFlee) bfsDistancesTo(b, tc, side, kMovesPerTurn, flee);
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++) {
                    const Tile& t = b.grid[x][y];
                    if (t.hasFaction(opp)) continue;
                    const StackSummary st = summarize(t, side);
                    if (st.aces == 0 || dist[x][y] > 12) continue;
                    const double w = st.jokers > 0 ? c.hunt : c.huntBare;
                    if (w <= best) continue;
                    int d = dist[x][y];
                    if (c.huntFlee) {
                        // worst case over their flight squares: our hunter's path length to each of them
                        bfsDistancesTo(b, Coordinate{static_cast<int8_t>(x), static_cast<int8_t>(y)}, opp, 12, hd);
                        int worst = d;
                        for (int fx = 0; fx < kBoardSize; fx++)
                            for (int fy = 0; fy < kBoardSize; fy++)
                                if (flee[fx][fy] <= kMovesPerTurn && !(fx == x && fy == y)) worst = std::max(worst, hd[fx][fy]);
                        d = std::min(worst, 12);
                    }
                    const double v = w * std::pow(0.5, std::max(0, d - kMovesPerTurn));
                    if (v > best) best = v;
                }
        }
    return best;
}

double algoPressure(const Board& b, Faction attacker, const AlgoConfig& c, bool attackerIsOpponent) {
    const Faction defender = otherFaction(attacker);
    const int H = std::max(2, c.pressTurns);
    const int maxD = 3 * H;
    AttackerCard atk[2 * kPersonalDeck];
    int nAtk = 0;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            for (int i = 0; i < t.count; i++)
                if (t.cards[i].owner == attacker && nAtk < 2 * kPersonalDeck) atk[nAtk++] = {x, y, t.cards[i]};
        }
    if (nAtk == 0) return 0.0;
    const int attackerAces = b.acesAlive[factionIndex(attacker)];
    const int defenderAces = b.acesAlive[factionIndex(defender)];
    double disc[8];
    disc[0] = disc[1] = 0.0;
    for (int h = 2; h <= H && h < 8; h++) disc[h] = (h == 2) ? c.pressGamma : disc[h - 1] * c.pressGamma;
    double best = 0.0;
    int dist[kBoardSize][kBoardSize];
    double susp[kBoardSize][kBoardSize];
    bool suspReady = false;
    for (int tx = 0; tx < kBoardSize; tx++)
        for (int ty = 0; ty < kBoardSize; ty++) {
            const Tile& tile = b.grid[tx][ty];
            if (!tile.hasFaction(defender) || tile.hasFaction(attacker)) continue;
            bfsDistancesTo(b, Coordinate{static_cast<int8_t>(tx), static_cast<int8_t>(ty)}, defender, maxD, dist);
            const StackSummary def = summarize(tile, defender);
            double defVal = 0.0;
            bool allHidden = true;
            for (int i = 0; i < tile.count; i++) {
                if (tile.cards[i].owner != defender) continue;
                defVal += cardValue(tile.cards[i], c);
                if (tile.cards[i].revealed) allHidden = false;
            }
            if (def.aces > 0 && def.aces >= defenderAces) defVal += c.winBonus;
            int cand[2 * kPersonalDeck], cost[2 * kPersonalDeck], nc = 0;
            for (int i = 0; i < nAtk; i++) {
                const int d = dist[atk[i].x][atk[i].y];
                if (d >= 1 && d <= maxD) { cand[nc] = i; cost[nc] = d; nc++; }
            }
            if (nc == 0) continue;
            double local = 0.0;
            int sel[4];
            // enumerate subsets of up to 4 attackers whose total cost needs >= 2 turns and <= H turns
            auto consider = [&](int n, int totalCost) {
                const int h = (totalCost + kMovesPerTurn - 1) / kMovesPerTurn;
                if (h < 2 || h > H) return;
                StackSummary att;
                double attVal = 0.0;
                for (int k = 0; k < n; k++) {
                    const Card& cd = atk[cand[sel[k]]].card;
                    att.count++;
                    if (cd.rank == RankVal::Ace) att.aces++;
                    else if (cd.rank == RankVal::Joker) att.jokers++;
                    att.sum += cd.value();
                    attVal += cardValue(cd, c);
                }
                const CombatResult r = resolveCombat(att, def);
                double g = 0.0;
                if (r.defenderDies) g += defVal;
                if (r.attackerDies) g -= attVal + ((att.aces > 0 && att.aces >= attackerAces) ? c.winBonus : 0.0);
                g *= disc[h];
                if (g > local) local = g;
            };
            for (int i = 0; i < nc; i++) {
                sel[0] = i;
                consider(1, cost[i]);
                for (int j = i + 1; j < nc; j++) {
                    if (cost[i] + cost[j] > maxD) continue;
                    sel[1] = j;
                    consider(2, cost[i] + cost[j]);
                    for (int k = j + 1; k < nc; k++) {
                        if (cost[i] + cost[j] + cost[k] > maxD) continue;
                        sel[2] = k;
                        consider(3, cost[i] + cost[j] + cost[k]);
                        for (int l = k + 1; l < nc; l++) {
                            if (cost[i] + cost[j] + cost[k] + cost[l] > maxD) continue;
                            sel[3] = l;
                            consider(4, cost[i] + cost[j] + cost[k] + cost[l]);
                        }
                    }
                }
            }
            if (allHidden) {
                const bool ourAceThere = attackerIsOpponent && def.aces > 0;
                if (ourAceThere && c.suspicion > 0.0) {
                    if (!suspReady) { publicAceSuspicion(b, defender, susp); suspReady = true; }
                    local *= std::min(1.0, c.suspFloor + c.suspicion * susp[tx][ty]);
                } else {
                    local *= (ourAceThere && c.hiddenAceTarget >= 0.0) ? c.hiddenAceTarget : c.hiddenTarget;
                }
            }
            best = std::max(best, local);
        }
    return best;
}

double algoEvaluate(const Board& b, Faction side, Faction toMove, const AlgoConfig& c) {
    switch (b.endCondition) {
        case EndCondition::RedWins: return side == Faction::Red ? 1e6 : -1e6;
        case EndCondition::BlackWins: return side == Faction::Black ? 1e6 : -1e6;
        case EndCondition::DrawMutual:
        case EndCondition::DrawInactivity:
        case EndCondition::AbortedPlyLimit: return c.contempt;
        default: break;
    }
    if (c.evalMode == 1) {
        AlgoFeatureVec f;
        algoFeatures(b, side, toMove, f);
        double z = 0.0;
        for (int i = 0; i < kAlgoFeatures; i++) z += c.evalW[static_cast<size_t>(i)] * f[static_cast<size_t>(i)];
        return c.evalScale * z;
    }
    const Faction opp = otherFaction(side);
    double s = 0.0;
    int acesOwn = 0, acesOpp = 0; // both aces start on the board (setup rule), so board count == aces alive
    for (int x = 0; x < kBoardSize; x++) {
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            for (int i = 0; i < t.count; i++) {
                const Card& cd = t.cards[i];
                if (cd.rank == RankVal::Ace) ((cd.owner == side) ? acesOwn : acesOpp)++;
                double v = cardValue(cd, c) + hiddenBonus(cd, c);
                if (cd.rank == RankVal::Ace && cd.revealed) v -= c.revealedAce;
                if (cd.rank != RankVal::Ace) {
                    const int adv = cd.owner == Faction::Red ? y : (kBoardSize - 1 - y);
                    v += c.advance * adv;
                }
                s += (cd.owner == side) ? v : -v;
            }
        }
    }
    const double avgCard = 18.0;
    s += c.pileFactor * avgCard *
         static_cast<double>(b.drawPileSize[factionIndex(side)] - b.drawPileSize[factionIndex(opp)]);
    if (c.loneAce != 0.0 || c.aceGuard != 0.0 || c.aceJoker != 0.0 || c.aceTwin != 0.0) {
        // Ace safety beyond the one-turn horizon: an ace alone on its square dies to anything with a sum >= 2.
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++) {
                const Tile& t = b.grid[x][y];
                for (int fi = 0; fi < 2; fi++) {
                    const Faction f = static_cast<Faction>(fi);
                    const int aces = t.countAces(f);
                    if (aces == 0) continue;
                    const StackSummary st = summarize(t, f);
                    double v = 0.0;
                    if (st.count == aces) v -= c.loneAce * aces;
                    else if ((st.jokers > 0 && c.guardJoker) || st.sum >= 20) v += c.aceGuard * aces;
                    if (st.jokers > 0) v += c.aceJoker * aces;
                    if (aces >= 2) v -= c.aceTwin; // v12: one attack (two aces, or one ace vs no Joker) kills both
                    s += (f == side) ? v : -v;
                }
            }
    }
    if (c.drawPressure != 0.0) {
        const double frac = static_cast<double>(b.inactivityPlies) / std::max(1, b.effectiveInactivityThreshold());
        s -= c.drawPressure * frac * frac;
    }
    if (c.drawPressureAhead != 0.0 && acesOwn > acesOpp) {
        // v4: only when a full ace up. Local TS games: 24 of 62 draws stalled with the opponent one ace down and
        // none lost; a global pressure (v3) also cost games from level or worse positions.
        const double frac = static_cast<double>(b.inactivityPlies) / std::max(1, b.effectiveInactivityThreshold());
        s -= c.drawPressureAhead * frac * frac;
    }
    if ((c.hunt != 0.0 || c.huntBare != 0.0) && acesOwn > acesOpp && acesOpp > 0) s += algoHunt(b, side, c);
    const double g = algoBestAttackGain(b, toMove, c, toMove != side);
    s += (toMove == side ? c.threatOwn : -c.threatOpp) * g;
    // v17: a leaf with us to move still counts part of the opponent's strike after our turn (a fork or an
    // unblockable raid on our last ace is not undone by having the move)
    if (c.threatNext > 0.0) {
        if (toMove == side) s -= c.threatNext * algoBestAttackGain(b, opp, c, true);
        else if (c.threatNextSym) s += c.threatNext * algoBestAttackGain(b, side, c, false);
    }
    if (c.pressOwn != 0.0) s += c.pressOwn * algoPressure(b, side, c, false);
    if (c.pressOpp != 0.0) s -= c.pressOpp * algoPressure(b, opp, c, true);
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// v5: learned outcome evaluation
// ---------------------------------------------------------------------------------------------------------------
const char* const* algoFeatureNames() {
    static const char* const names[kAlgoFeatures] = {
        "nJoker", "nAce", "n9", "n10", "nJ", "nQ", "nK",            // 0-6 on-board count difference per rank
        "hidAce", "hidJoker", "hidCourt", "revAce", "pile",         // 7-11
        "advance", "loneAce", "guardAce",                           // 12-14
        "threatMover", "threatOther", "tempo",                      // 15-17
        "aceDiffClock", "aceDiffClock2", "aceUpHidden", "oneAce",   // 18-21
        "revLoneAce", "aceDiffMaterial", "aceAdvance", "aceDist"};  // 22-25
    return names;
}

namespace {
AlgoConfig featureRefConfig() {
    AlgoConfig c; // v2 weights for the threat features (units: TS material / 100)
    return c;
}
// King-move distance from the nearest card of `from` owner to the nearest ace of `aceOwner` (capped at 6).
int nearestAceDistance(const Board& b, Faction aceOwner) {
    int best = 6;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            if (b.grid[x][y].countAces(aceOwner) == 0) continue;
            for (int u = 0; u < kBoardSize; u++)
                for (int v = 0; v < kBoardSize; v++)
                    if (b.grid[u][v].hasFaction(otherFaction(aceOwner))) best = std::min(best, chebyshev(x, y, u, v));
        }
    return best;
}
} // namespace

void algoFeatures(const Board& b, Faction side, Faction toMove, AlgoFeatureVec& f) {
    f.fill(0.0);
    const Faction opp = otherFaction(side);
    int cnt[2][kNumRankPlanes] = {};
    int hidAce[2] = {}, hidJoker[2] = {}, hidCourt[2] = {}, revAce[2] = {}, lone[2] = {}, guard[2] = {};
    int revLone[2] = {}, hidden[2] = {}, total = 0;
    double adv[2] = {}, aceAdv[2] = {};
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            for (int i = 0; i < t.count; i++) {
                const Card& c = t.cards[i];
                const int o = c.owner == side ? 0 : 1;
                total++;
                cnt[o][rankPlaneIndex(c.rank)]++;
                const int rowAdv = c.owner == Faction::Red ? y : (kBoardSize - 1 - y);
                if (!c.revealed) {
                    hidden[o]++;
                    if (c.rank == RankVal::Ace) hidAce[o]++;
                    else if (c.rank == RankVal::Joker) hidJoker[o]++;
                    else hidCourt[o]++;
                }
                if (c.rank == RankVal::Ace) {
                    aceAdv[o] += rowAdv;
                    if (c.revealed) revAce[o]++;
                } else {
                    adv[o] += rowAdv;
                }
            }
            for (int fi = 0; fi < 2; fi++) {
                const Faction fct = static_cast<Faction>(fi);
                const int aces = t.countAces(fct);
                if (aces == 0) continue;
                const int o = fct == side ? 0 : 1;
                const StackSummary st = summarize(t, fct);
                if (st.count == aces) {
                    lone[o] += aces;
                    for (int i = 0; i < t.count; i++)
                        if (t.cards[i].owner == fct && t.cards[i].rank == RankVal::Ace && t.cards[i].revealed) revLone[o]++;
                } else if (st.jokers > 0 || st.sum >= 20) {
                    guard[o] += aces;
                }
            }
        }
    for (int r = 0; r < kNumRankPlanes; r++) f[static_cast<size_t>(r)] = cnt[0][r] - cnt[1][r];
    f[7] = hidAce[0] - hidAce[1];
    f[8] = hidJoker[0] - hidJoker[1];
    f[9] = (hidCourt[0] - hidCourt[1]) / 4.0;
    f[10] = revAce[0] - revAce[1];
    f[11] = (b.drawPileSize[factionIndex(side)] - b.drawPileSize[factionIndex(opp)]) / 4.0;
    f[12] = (adv[0] - adv[1]) / 10.0;
    f[13] = lone[0] - lone[1];
    f[14] = guard[0] - guard[1];
    static const AlgoConfig ref = featureRefConfig();
    const Faction other = otherFaction(toMove);
    const double gm = algoBestAttackGain(b, toMove, ref, false) / 1000.0;
    const double go = algoBestAttackGain(b, other, ref, false) / 1000.0;
    f[15] = toMove == side ? gm : -gm;
    f[16] = other == side ? go : -go;
    f[17] = toMove == side ? 1.0 : -1.0;
    const int acesOwn = cnt[0][1], acesOpp = cnt[1][1];
    const double aceDiff = acesOwn - acesOpp;
    const double frac = static_cast<double>(b.inactivityPlies) / std::max(1, b.effectiveInactivityThreshold());
    f[18] = aceDiff * frac;
    f[19] = aceDiff * frac * frac;
    f[20] = ((acesOwn > acesOpp) ? hidden[1] : 0) / 4.0 - ((acesOpp > acesOwn) ? hidden[0] : 0) / 4.0;
    f[21] = (acesOwn == 1 ? 1.0 : 0.0) - (acesOpp == 1 ? 1.0 : 0.0);
    f[22] = revLone[0] - revLone[1];
    f[23] = aceDiff * total / 20.0;
    f[24] = (aceAdv[0] - aceAdv[1]) / 4.0;
    // distance from the enemy to our nearest ace minus the same for theirs (bigger = our aces safer)
    f[25] = (nearestAceDistance(b, side) - nearestAceDistance(b, opp)) / 3.0;
}

AlgoFeatureVec defaultLearnedWeights() {
    AlgoFeatureVec w{};
    // FITTED_WEIGHTS_BEGIN
    // FITTED_WEIGHTS_END
    return w;
}

bool loadLearnedWeights(const std::string& path, AlgoFeatureVec& out) {
    std::ifstream in(path);
    if (!in) return false;
    for (int i = 0; i < kAlgoFeatures; i++) {
        double v;
        if (!(in >> v)) return false;
        out[static_cast<size_t>(i)] = v;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Behavioural belief prior
// ---------------------------------------------------------------------------------------------------------------
int priorBucket(const Card& c, int x, int y) {
    if (!c.isInitial) return 7;
    if (c.pubMoved) return 6;
    int depth = c.owner == Faction::Red ? y : (kBoardSize - 1 - y);
    depth = std::max(0, std::min(2, depth));
    const int centre = (x >= 2 && x <= 4) ? 1 : 0;
    return depth * 2 + centre;
}

PriorTable uniformPrior() {
    PriorTable t;
    for (auto& row : t) row.fill(1.0);
    return t;
}

PriorTable defaultFittedPrior() {
    // Likelihood ratios P(rank | bucket) / P(rank) for hidden TS-engine cards, from `checards fit-prior` over 67
    // local TS games (algo v0 vs ts, champion-fir@400 vs ts; 11,591 hidden-card observations, smoothing 5).
    // Rows: Joker, Ace, 9, 10, J, Q, K. Columns: buckets 0..7 (see priorBucket). This is OPPONENT MODELLING of the
    // TS engine's formation book (it always drafts A A Jkr K K Q Q/J), not a general prior: use prior=1 vs TS.
    static const double k[kNumRankPlanes][kPriorBuckets] = {
        {0.004, 0.010, 2.268, 7.591, 1.000, 5.635, 2.389, 0.001},  // Jkr
        {2.948, 3.109, 1.373, 0.148, 1.000, 0.088, 1.768, 0.000},  // A
        {0.004, 0.010, 0.057, 0.012, 1.000, 0.088, 0.002, 1.969},  // 9
        {0.004, 0.010, 0.057, 0.012, 1.000, 0.088, 0.002, 1.969},  // 10
        {0.251, 0.359, 0.057, 0.012, 1.000, 0.088, 0.325, 1.700},  // J
        {0.863, 0.010, 0.199, 1.433, 1.000, 6.894, 1.766, 0.608},  // Q
        {0.004, 0.010, 6.154, 7.190, 1.000, 2.019, 2.414, 0.001}}; // K
    PriorTable t;
    for (size_t r = 0; r < static_cast<size_t>(kNumRankPlanes); r++)
        for (size_t b = 0; b < static_cast<size_t>(kPriorBuckets); b++) t[r][b] = k[r][b];
    return t;
}

// v16 priorMix: the fitted table models the TS engine's formation book; blending it toward uniform keeps a player
// who moves aces like TS never would (a human, an exploiter) from hiding them where the belief has no weight.
PriorTable mixedPrior(const PriorTable& fitted, double m) {
    PriorTable t = fitted;
    for (auto& row : t)
        for (double& v : row) v = 1.0 + m * (v - 1.0);
    return t;
}

Determinization determinizeWithPrior(const Board& obs, Faction perspective, const BeliefState& belief,
                                     std::mt19937& rng, const PriorTable& prior) {
    Determinization d = determinize(obs, perspective, belief, rng); // own draw queue + a uniform opponent deal
    const Faction opp = otherFaction(perspective);
    const int oi = factionIndex(opp);
    struct Slot { int x, y, i; bool initial; int bucket; };
    std::vector<Slot> slots;
    std::vector<std::pair<Rank, Suit>> pool;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++)
            for (int i = 0; i < obs.grid[x][y].count; i++) {
                const Card& oc = obs.grid[x][y].cards[i];
                if (oc.owner != opp || oc.revealed) continue;
                slots.push_back({x, y, i, oc.isInitial, priorBucket(oc, x, y)});
                const Card& dc = d.board.grid[x][y].cards[i];
                pool.push_back({dc.rank, dc.suit});
            }
    for (const auto& fd : d.futureDraws[oi]) pool.push_back(fd);
    if (slots.empty()) return d;

    auto plane = [](Rank r) { const int p = rankPlaneIndex(r); return p < 0 ? 0 : p; };
    std::vector<int> assign(slots.size(), -1);
    std::vector<char> used(pool.size(), 0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    // Aces first: they can only be on initial slots.
    for (size_t k = 0; k < pool.size(); k++) {
        if (pool[k].first != RankVal::Ace) continue;
        double sum = 0.0;
        for (size_t s = 0; s < slots.size(); s++)
            if (assign[s] < 0 && slots[s].initial) sum += prior[1][static_cast<size_t>(slots[s].bucket)];
        if (sum <= 0.0) return d; // degenerate: keep the uniform deal
        double r = unit(rng) * sum;
        size_t pick = slots.size();
        for (size_t s = 0; s < slots.size(); s++) {
            if (assign[s] >= 0 || !slots[s].initial) continue;
            r -= prior[1][static_cast<size_t>(slots[s].bucket)];
            pick = s;
            if (r <= 0.0) break;
        }
        assign[pick] = static_cast<int>(k);
        used[k] = 1;
    }
    std::vector<size_t> order;
    for (size_t s = 0; s < slots.size(); s++)
        if (assign[s] < 0) order.push_back(s);
    prand::shuffle(order.begin(), order.end(), rng);
    for (size_t s : order) {
        const size_t b = static_cast<size_t>(slots[s].bucket);
        double sum = 0.0;
        for (size_t k = 0; k < pool.size(); k++)
            if (!used[k] && pool[k].first != RankVal::Ace) sum += prior[static_cast<size_t>(plane(pool[k].first))][b];
        size_t pick = pool.size();
        if (sum > 0.0) {
            double r = unit(rng) * sum;
            for (size_t k = 0; k < pool.size(); k++) {
                if (used[k] || pool[k].first == RankVal::Ace) continue;
                r -= prior[static_cast<size_t>(plane(pool[k].first))][b];
                pick = k;
                if (r <= 0.0) break;
            }
        } else {
            for (size_t k = 0; k < pool.size(); k++)
                if (!used[k] && pool[k].first != RankVal::Ace) { pick = k; break; }
        }
        if (pick >= pool.size()) return d; // cannot happen with a consistent belief; keep the uniform deal
        assign[s] = static_cast<int>(pick);
        used[pick] = 1;
    }
    for (size_t s = 0; s < slots.size(); s++) {
        Card& c = d.board.grid[slots[s].x][slots[s].y].cards[slots[s].i];
        c.rank = pool[static_cast<size_t>(assign[s])].first;
        c.suit = pool[static_cast<size_t>(assign[s])].second;
    }
    d.futureDraws[oi].clear();
    for (size_t k = 0; k < pool.size(); k++)
        if (!used[k]) d.futureDraws[oi].push_back(pool[k]);
    prand::shuffle(d.futureDraws[oi].begin(), d.futureDraws[oi].end(), rng);
    return d;
}

// ---------------------------------------------------------------------------------------------------------------
// The planner
// ---------------------------------------------------------------------------------------------------------------
AlgoBot::AlgoBot(Faction f, AlgoConfig cfg, uint64_t seed)
    : faction_(f), cfg_(cfg),
      prior_(cfg.prior ? mixedPrior(cfg.priorPath.empty() ? defaultFittedPrior() : cfg.priorFile, cfg.priorMix) : uniformPrior()),
      rng_(static_cast<uint32_t>(mix64(seed))) {
    baseAceJoker_ = cfg_.aceJoker;
    if (!cfg.netPath.empty() && cfg.nnWeight > 0.0) {
        // One read-only network per path, shared by every bot / game / thread (forward() is const).
        static std::mutex mu;
        static std::map<std::string, std::shared_ptr<const Network>> cache;
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(cfg.netPath);
        if (it == cache.end()) {
            std::mt19937 dummy(1);
            auto n = std::make_shared<Network>(dummy);
            if (!n->load(cfg.netPath)) throw std::runtime_error("algo: cannot load network '" + cfg.netPath + "'");
            it = cache.emplace(cfg.netPath, std::shared_ptr<const Network>(n)).first;
        }
        net_ = it->second;
    }
}

double AlgoBot::evalBoard(const Board& b, Faction side, Faction toMove, const BeliefState& belief) {
    const double base = algoEvaluate(b, side, toMove, cfg_);
    if (!net_ || cfg_.nnWeight <= 0.0 || !(nnActive_ || cfg_.nnPhase >= 2) || b.isTerminal()) return base;
    // The network is trained with the side to move as the perspective; evaluate the concrete sampled world the
    // way the search does at a leaf (concreteKnown = true) and convert back to `side`.
    const auto sparse = fullPieceSquareFeatures(b, toMove, belief, true);
    const auto glob = globalFeatures(b, toMove, kMovesPerTurn, toMove, belief, true);
    const Network::Output out = net_->forward(sparse, glob, nullptr);
    double v = static_cast<double>(out.wdl[0]) - static_cast<double>(out.wdl[2]); // win - loss for toMove
    if (toMove != side) v = -v;
    return (1.0 - cfg_.nnWeight) * base + cfg_.nnWeight * cfg_.nnScale * v;
}

Determinization AlgoBot::sampleWorld(const Board& obs, Faction perspective, const BeliefState& belief) {
    if (cheat_) {
        Determinization d = determinize(obs, perspective, belief, rng_); // draw queues
        d.board = *cheat_;
        return d;
    }
    Determinization d = cfg_.prior ? determinizeWithPrior(obs, perspective, belief, rng_, prior_)
                                   : determinize(obs, perspective, belief, rng_);
    if (cfg_.jokerRead > 0.0 && std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < cfg_.jokerRead)
        applyJokerRead(d, perspective);
    return d;
}

// v14 exploiter model: "their Joker rides with an ace". If the opponent's hidden Joker was sampled onto a single
// card (or into the draw pile), swap its identity with a hidden non-ace card on the opponent's biggest stack that
// holds an ace in this world (any multi-card stack if none does). A human reads this from how the stacks move.
void AlgoBot::applyJokerRead(Determinization& d, Faction perspective) {
    const Faction opp = otherFaction(perspective);
    Board& b = d.board;
    Card* joker = nullptr;
    int jokerStack = 0;
    Card* target = nullptr;
    int bestRank = -1;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            Tile& t = b.grid[x][y];
            const int n = t.countOwner(opp);
            const int aces = t.countAces(opp);
            for (int i = 0; i < t.count; i++) {
                Card& c = t.cards[i];
                if (c.owner != opp || c.revealed) continue;
                if (c.rank == RankVal::Joker) { joker = &c; jokerStack = n; continue; }
                if (c.rank == RankVal::Ace || n < 2) continue;
                const int rank = (aces > 0 ? 100 : 0) + n;
                if (rank > bestRank) { bestRank = rank; target = &c; }
            }
        }
    if (!target) return;
    if (joker && jokerStack >= 2) return; // already on a stack
    if (joker) {
        std::swap(joker->rank, target->rank);
        std::swap(joker->suit, target->suit);
        return;
    }
    auto& draws = d.futureDraws[factionIndex(opp)];
    for (auto& dr : draws)
        if (dr.first == RankVal::Joker) {
            const std::pair<Rank, Suit> was{target->rank, target->suit};
            target->rank = dr.first;
            target->suit = dr.second;
            dr = was;
            return;
        }
}

uint64_t AlgoBot::partialKey(const Board& b, const TurnContext& ctx) const {
    uint64_t h = 0x1234567ull ^ static_cast<uint64_t>(ctx.movesRemaining);
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            // own cards in a canonical (identity-sorted) order per square
            // order-independent: a bitmask of the own identities on this square
            uint32_t mask = 0;
            for (int i = 0; i < t.count; i++)
                if (t.cards[i].owner == faction_) mask |= 1u << t.cards[i].localIndex();
            if (mask) h = mix64(h ^ (static_cast<uint64_t>(x * kBoardSize + y) << 16) ^ static_cast<uint64_t>(mask));
        }
    return mix64(h ^ (ctx.frozen.to_ullong() << 20));
}

namespace {
void applyOwnSeq(Board& b, TurnContext& c, const std::vector<Action>& seq, const std::vector<std::pair<Rank, Suit>>& draws) {
    size_t cursor = 0;
    for (const Action& a : seq) {
        if (a.isSpawn) {
            Rank r = RankVal::Nine;
            Suit s = suitsOf(c.mover)[0];
            if (cursor < draws.size()) { r = draws[cursor].first; s = draws[cursor].second; cursor++; }
            applyAction(b, c, a, r, s); // applyAction itself decrements drawPileSize for a spawn
        } else {
            applyAction(b, c, a);
        }
    }
}
} // namespace

double AlgoBot::scoreInWorld(const Determinization& w, const TurnContext& ctx, const std::vector<Action>& seq,
                             bool withReply, const BeliefState& belief) {
    Board b = w.board;
    TurnContext c = ctx;
    applyOwnSeq(b, c, seq, w.futureDraws[factionIndex(faction_)]);
    resolveAllCombats(b, faction_);
    evals_++;
    const Faction opp = otherFaction(faction_);
    if (b.isTerminal() || !withReply) return evalBoard(b, faction_, opp, belief);
    return replyValue(b, w.futureDraws[factionIndex(opp)], belief);
}

double AlgoBot::replyValue(const Board& after, const std::vector<std::pair<Rank, Suit>>& oppDraws,
                           const BeliefState& belief) {
    const Faction opp = otherFaction(faction_);
    TurnContext oc;
    oc.resetForNewTurn(opp);

    // The opponent's information: its own cards are exactly as in this world; ours are resampled from the
    // public belief about our deck (aces only on initial slots), unless oppInfo=0 (omniscient opponent).
    std::vector<Determinization> views;
    if (cfg_.oppInfo) {
        for (int v = 0; v < cfg_.oppViews; v++) views.push_back(determinize(after, opp, belief, rng_));
    } else {
        Determinization d;
        d.board = after;
        d.futureDraws[factionIndex(opp)] = oppDraws;
        views.push_back(d);
    }

    struct OP {
        std::vector<Action> seq;
        Board board;
        TurnContext ctx;
        double score;
    };
    auto oppScore = [&](const std::vector<Action>& seq) {
        double sum = 0.0;
        for (const auto& v : views) {
            Board vb = v.board;
            TurnContext vc = oc;
            applyOwnSeq(vb, vc, seq, v.futureDraws[factionIndex(opp)]);
            resolveAllCombats(vb, opp);
            evals_++;
            sum += algoEvaluate(vb, opp, faction_, cfg_);
        }
        return sum / static_cast<double>(views.size());
    };

    std::vector<OP> frontier;
    frontier.push_back({{}, after, oc, 0.0});
    std::vector<OP> complete;
    for (int depth = 0; depth < kMovesPerTurn && !frontier.empty(); depth++) {
        std::vector<OP> next;
        std::unordered_set<uint64_t> seen;
        for (const OP& p : frontier) {
            for (const Action& a : generateLegalActions(p.board, p.ctx)) {
                OP q{p.seq, p.board, p.ctx, 0.0};
                q.seq.push_back(a);
                ApplyOutcome o;
                if (a.isSpawn) {
                    o = applyAction(q.board, q.ctx, a, RankVal::Nine, suitsOf(opp)[0]);
                } else {
                    o = applyAction(q.board, q.ctx, a);
                }
                uint64_t key = a.isSpawn ? mix64(0xABCDull + static_cast<uint64_t>(a.to.x)) : 0;
                if (!a.isSpawn) {
                    key = 0x77ull ^ static_cast<uint64_t>(q.ctx.movesRemaining);
                    for (int x = 0; x < kBoardSize; x++)
                        for (int y = 0; y < kBoardSize; y++) {
                            const Tile& t = q.board.grid[x][y];
                            for (int i = 0; i < t.count; i++)
                                if (t.cards[i].owner == opp)
                                    key = mix64(key ^ (static_cast<uint64_t>(x * kBoardSize + y) << 8) ^
                                                static_cast<uint64_t>(t.cards[i].localIndex()));
                        }
                    key = mix64(key ^ (q.ctx.frozen.to_ullong() << 20));
                }
                if (!seen.insert(key).second) continue;
                q.score = oppScore(q.seq);
                if (o.turnEnded) complete.push_back(std::move(q));
                else next.push_back(std::move(q));
            }
        }
        std::stable_sort(next.begin(), next.end(), [](const OP& x, const OP& y) { return x.score > y.score; });
        if (static_cast<int>(next.size()) > cfg_.replyBeam) next.resize(static_cast<size_t>(cfg_.replyBeam));
        frontier = std::move(next);
    }
    if (complete.empty()) return evalBoard(after, faction_, faction_, belief);
    size_t bestIdx = 0;
    for (size_t i = 1; i < complete.size(); i++)
        if (complete[i].score > complete[bestIdx].score) bestIdx = i;

    // Score the opponent's chosen reply against OUR TRUE cards in this world.
    Board b = after;
    TurnContext c = oc;
    applyOwnSeq(b, c, complete[bestIdx].seq, oppDraws);
    resolveAllCombats(b, opp);
    evals_++;
    return evalBoard(b, faction_, faction_, belief);
}


namespace {
struct TurnCand {
    std::vector<Action> seq;
    Board board; // after the whole turn AND its combat
    double score = 0.0;
};
uint64_t moverKey(const Board& b, const TurnContext& c, Faction mover, bool ended) {
    uint64_t key = 0x77ull ^ static_cast<uint64_t>(c.movesRemaining);
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            uint32_t mask = 0;
            for (int k = 0; k < t.count; k++)
                if (t.cards[k].owner == mover) mask |= 1u << t.cards[k].localIndex();
            if (mask) key = mix64(key ^ (static_cast<uint64_t>(x * kBoardSize + y) << 16) ^ mask);
        }
    if (!ended) key = mix64(key ^ (c.frozen.to_ullong() << 20));
    return key;
}
// Best complete turns of `mover` on the concrete board `b`, by `score` (mover's view) of the board after the turn's
// combat. Beam search over micro-moves; partial turns are scored as if the turn ended there.
template <class F>
std::vector<TurnCand> topTurns(const Board& b, Faction mover, const std::vector<std::pair<Rank, Suit>>& draws,
                               int beam, int n, F&& score) {
    struct P { std::vector<Action> seq; Board board; TurnContext ctx; double s; };
    TurnContext c0;
    c0.resetForNewTurn(mover);
    std::vector<P> frontier{{{}, b, c0, 0.0}};
    std::vector<TurnCand> done;
    std::unordered_set<uint64_t> seenDone;
    for (int depth = 0; depth < kMovesPerTurn && !frontier.empty(); depth++) {
        std::vector<P> next;
        std::unordered_set<uint64_t> seen;
        for (const P& p : frontier) {
            for (const Action& a : generateLegalActions(p.board, p.ctx)) {
                P q{p.seq, p.board, p.ctx, 0.0};
                q.seq.push_back(a);
                ApplyOutcome o;
                if (a.isSpawn) {
                    Rank r = RankVal::Nine;
                    Suit s = suitsOf(mover)[0];
                    if (!draws.empty()) { r = draws.front().first; s = draws.front().second; }
                    o = applyAction(q.board, q.ctx, a, r, s);
                } else {
                    o = applyAction(q.board, q.ctx, a);
                }
                const uint64_t key = a.isSpawn ? mix64(0xABCDull + static_cast<uint64_t>(a.to.x)) : moverKey(q.board, q.ctx, mover, o.turnEnded);
                Board after = q.board;
                resolveAllCombats(after, mover);
                const double sc = score(after);
                if (o.turnEnded) {
                    if (!seenDone.insert(key).second) continue;
                    done.push_back({std::move(q.seq), std::move(after), sc});
                } else {
                    if (!seen.insert(key).second) continue;
                    q.s = sc;
                    next.push_back(std::move(q));
                }
            }
        }
        std::stable_sort(next.begin(), next.end(), [](const P& x, const P& y) { return x.s > y.s; });
        if (static_cast<int>(next.size()) > beam) next.resize(static_cast<size_t>(beam));
        frontier = std::move(next);
    }
    std::stable_sort(done.begin(), done.end(), [](const TurnCand& x, const TurnCand& y) { return x.score > y.score; });
    if (static_cast<int>(done.size()) > n) done.resize(static_cast<size_t>(n));
    return done;
}
} // namespace

double AlgoBot::deepValue(const Board& after, const Determinization& w, const BeliefState& belief) {
    const Faction me = faction_, opp = otherFaction(me);
    if (after.isTerminal()) return evalBoard(after, me, opp, belief);
    auto replies = topTurns(after, opp, w.futureDraws[factionIndex(opp)], cfg_.deepBeam, cfg_.deepReplies,
                            [&](const Board& b) { evals_++; return algoEvaluate(b, opp, me, cfg_); });
    if (replies.empty()) return evalBoard(after, me, me, belief);
    double worst = 1e18;
    for (const TurnCand& r : replies) {
        double v;
        if (r.board.isTerminal()) {
            v = evalBoard(r.board, me, me, belief);
        } else {
            auto ours = topTurns(r.board, me, w.futureDraws[factionIndex(me)], cfg_.deepBeam, 1,
                                 [&](const Board& b) { evals_++; return evalBoard(b, me, opp, belief); });
            v = ours.empty() ? evalBoard(r.board, me, me, belief) : ours.front().score;
        }
        worst = std::min(worst, v);
    }
    return worst;
}

std::vector<Action> AlgoBot::planTurn(const Board& obs, const TurnContext& ctx, const BeliefState& belief) {
    const int W = std::max(1, cfg_.worlds);
    std::vector<Determinization> worlds;
    worlds.reserve(static_cast<size_t>(W));
    for (int i = 0; i < W; i++) worlds.push_back(sampleWorld(obs, faction_, belief));
    const int Q = std::min(W, std::max(1, cfg_.quickWorlds));

    std::vector<Partial> frontier;
    {
        Partial root;
        root.board = obs;
        root.ctx = ctx;
        frontier.push_back(std::move(root));
    }
    int ownCards = 0; // v10: with few cards left the turn tree is small, so search it (almost) exhaustively
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) ownCards += obs.grid[x][y].countOwner(faction_);
    std::vector<Partial> complete;
    std::unordered_set<uint64_t> seenComplete;
    for (int depth = 0; depth < kMovesPerTurn && !frontier.empty(); depth++) {
        std::vector<Partial> next;
        std::unordered_set<uint64_t> seen;
        for (const Partial& p : frontier) {
            for (const Action& a : generateLegalActions(p.board, p.ctx)) {
                Partial q;
                q.seq = p.seq;
                q.seq.push_back(a);
                q.board = p.board;
                q.ctx = p.ctx;
                ApplyOutcome o;
                if (a.isSpawn) o = applyAction(q.board, q.ctx, a, RankVal::Nine, suitsOf(faction_)[0]);
                else o = applyAction(q.board, q.ctx, a);
                q.ended = o.turnEnded;
                q.key = a.isSpawn ? mix64(0xABCDull + static_cast<uint64_t>(a.to.x)) : partialKey(q.board, q.ctx);
                if (q.ended) q.key = mix64(q.key ^ 0x5555ull);
                if (!seen.insert(q.key).second) continue;
                double sum = 0.0;
                if (!q.ended && cfg_.ownPartial > 0.0) {
                    // v17 ownPartial: mid-turn we are still the side to move, so the opponent's strike on a piece in
                    // transit does not count yet; what our remaining moves can still hit does.
                    AlgoConfig pc = cfg_;
                    pc.threatOwn = 0.0;
                    pc.threatOpp = 0.0;
                    pc.threatNext = 0.0;
                    for (int j = 0; j < Q; j++) {
                        const Determinization& w = worlds[static_cast<size_t>(j)];
                        Board b = w.board;
                        TurnContext c = ctx;
                        applyOwnSeq(b, c, q.seq, w.futureDraws[factionIndex(faction_)]);
                        resolveAllCombats(b, faction_);
                        evals_++;
                        sum += algoEvaluate(b, faction_, faction_, pc) +
                               cfg_.ownPartial * algoBestAttackGain(b, faction_, cfg_, false, c.movesRemaining);
                    }
                } else {
                    for (int j = 0; j < Q; j++) sum += scoreInWorld(worlds[static_cast<size_t>(j)], ctx, q.seq, false, belief);
                }
                q.score = sum / Q;
                if (q.ended) {
                    if (seenComplete.insert(q.key).second) complete.push_back(std::move(q));
                } else {
                    next.push_back(std::move(q));
                }
            }
        }
        std::stable_sort(next.begin(), next.end(), [](const Partial& x, const Partial& y) { return x.score > y.score; });
        int keep = depth == 0 ? cfg_.beam1 : cfg_.beam2;
        if (cfg_.endCards > 0 && ownCards <= cfg_.endCards) keep *= std::max(1, cfg_.endBeam);
        if (static_cast<int>(next.size()) > keep) next.resize(static_cast<size_t>(keep));
        frontier = std::move(next);
    }
    if (complete.empty()) return {};

    std::stable_sort(complete.begin(), complete.end(), [](const Partial& x, const Partial& y) { return x.score > y.score; });
    std::vector<Partial> replyPool; // v14: a wider pool for the reply-aware KL slots (see klReply below)
    if (cfg_.klReply > 0)
        replyPool.assign(complete.begin(), complete.begin() + static_cast<std::ptrdiff_t>(std::min(complete.size(), static_cast<size_t>(cfg_.klReplyPool))));
    if (static_cast<int>(complete.size()) > cfg_.finalCandidates) complete.resize(static_cast<size_t>(cfg_.finalCandidates));
    nnActive_ = true; // the network (when configured) scores the final candidates, on all worlds
    for (Partial& p : complete) {
        double sum = 0.0;
        for (int j = 0; j < W; j++) sum += scoreInWorld(worlds[static_cast<size_t>(j)], ctx, p.seq, false, belief);
        p.score = sum / W;
    }
    std::stable_sort(complete.begin(), complete.end(), [](const Partial& x, const Partial& y) { return x.score > y.score; });

    // kl=1: always solve the knowledge-limited subgame; kl=2: only while we have more aces alive (conversion)
    const bool useKl = cfg_.kl == 1 ||
                       (cfg_.kl == 2 && obs.acesAlive[factionIndex(faction_)] > obs.acesAlive[factionIndex(otherFaction(faction_))]);
    if (cfg_.deep) {
        const size_t n = std::min(complete.size(), static_cast<size_t>(cfg_.deepCands));
        const int DW = std::min(W, cfg_.deepWorlds);
        for (size_t i = 0; i < n; i++) {
            double sum = 0.0;
            for (int j = 0; j < DW; j++) {
                const Determinization& w = worlds[static_cast<size_t>(j)];
                Board b = w.board;
                TurnContext c = ctx;
                applyOwnSeq(b, c, complete[i].seq, w.futureDraws[factionIndex(faction_)]);
                resolveAllCombats(b, faction_);
                sum += deepValue(b, w, belief);
            }
            complete[i].score = sum / DW;
        }
        std::stable_sort(complete.begin(), complete.begin() + static_cast<std::ptrdiff_t>(n),
                         [](const Partial& x, const Partial& y) { return x.score > y.score; });
        if (std::getenv("ALGO_DEBUG")) {
            for (size_t i = 0; i < complete.size(); i++) {
                std::fprintf(stderr, "cand %zu score %.1f :", i, complete[i].score);
                for (const Action& a : complete[i].seq)
                    std::fprintf(stderr, " %s%d,%d>%d,%d", a.isSpawn ? "S" : "", a.from.x, a.from.y, a.to.x, a.to.y);
                std::fprintf(stderr, "\n");
            }
        }
        if (!useKl) { nnActive_ = false; return complete.front().seq; }
    }
    if (useKl) {
        nnActive_ = false;
        if (cfg_.klReply > 0 && replyPool.size() > static_cast<size_t>(cfg_.klCands) - std::min(cfg_.klCands, cfg_.klReply)) {
            // v14: the beam ranks turns without any opponent reply, so a turn that grabs material with a piece the
            // opponent then takes for free can fill every KL slot while the quiet safe turn never gets a slot.
            // Reserve klReply slots for the best turns by a one-reply lookahead.
            const int RW = std::min(W, cfg_.klReplyWorlds);
            std::vector<std::pair<double, size_t>> rs;
            rs.reserve(replyPool.size());
            for (size_t i = 0; i < replyPool.size(); i++) {
                double sum = 0.0;
                for (int j = 0; j < RW; j++) sum += scoreInWorld(worlds[static_cast<size_t>(j)], ctx, replyPool[i].seq, true, belief);
                rs.push_back({sum / RW, i});
            }
            std::stable_sort(rs.begin(), rs.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
            const size_t K = static_cast<size_t>(cfg_.klCands);
            const size_t fromBeam = std::min(complete.size(), K > static_cast<size_t>(cfg_.klReply) ? K - static_cast<size_t>(cfg_.klReply) : 0);
            std::vector<Partial> pick(complete.begin(), complete.begin() + static_cast<std::ptrdiff_t>(fromBeam));
            std::unordered_set<uint64_t> used;
            for (const Partial& p : pick) used.insert(p.key);
            for (const auto& r : rs) {
                if (pick.size() >= K) break;
                const Partial& p = replyPool[r.second];
                if (used.insert(p.key).second) {
                    Partial q = p;
                    double sum = 0.0; // the solver reads .score as the beam value: put it on the same all-worlds scale
                    for (int j = 0; j < W; j++) sum += scoreInWorld(worlds[static_cast<size_t>(j)], ctx, q.seq, false, belief);
                    q.score = sum / W;
                    pick.push_back(std::move(q));
                }
            }
            if (std::getenv("ALGO_KLDEBUG")) {
                for (size_t i = 0; i < std::min<size_t>(rs.size(), std::string(std::getenv("ALGO_KLDEBUG")) == "2" ? 400 : 6); i++) {
                    std::fprintf(stderr, "reply-rank %zu score %.1f (beam #%zu):", i, rs[i].first, rs[i].second);
                    for (const Action& a : replyPool[rs[i].second].seq)
                        std::fprintf(stderr, " %s%d,%d>%d,%d", a.isSpawn ? "S" : "", a.from.x, a.from.y, a.to.x, a.to.y);
                    std::fprintf(stderr, "\n");
                }
            }
            return klSolve(obs, ctx, belief, pick, worlds);
        }
        if (std::getenv("ALGO_KLDEBUG")) {
            std::fprintf(stderr, "kl turn %d complete %zu firsts:", obs.currentTurnNumber, complete.size());
            for (const Partial& p : complete)
                if (!p.seq.empty()) std::fprintf(stderr, " %s%d,%d>%d,%d(%.0f)", p.seq[0].isSpawn ? "S" : "", p.seq[0].from.x, p.seq[0].from.y, p.seq[0].to.x, p.seq[0].to.y, p.score);
            std::fprintf(stderr, "\n");
        }
        return klSolve(obs, ctx, belief, complete, worlds);
    }
    if (cfg_.reply) {
        const size_t n = std::min(complete.size(), static_cast<size_t>(cfg_.replyCandidates));
        for (size_t i = 0; i < n; i++) {
            double sum = 0.0;
            for (int j = 0; j < W; j++) sum += scoreInWorld(worlds[static_cast<size_t>(j)], ctx, complete[i].seq, true, belief);
            complete[i].score = sum / W;
        }
        std::stable_sort(complete.begin(), complete.begin() + static_cast<std::ptrdiff_t>(n),
                         [](const Partial& x, const Partial& y) { return x.score > y.score; });
    }
    nnActive_ = false;
    return complete.front().seq;
}


// ---------------------------------------------------------------------------------------------------------------
// v6: knowledge-limited subgame solving
// ---------------------------------------------------------------------------------------------------------------
namespace {
// Position (0-based) of `mover`'s card with identity (r, s) among `mover`'s cards on tile t; -1 if absent.
int ownOrdinal(const Tile& t, Faction mover, Rank r, Suit s) {
    int ord = 0;
    for (int k = 0; k < t.count; k++) {
        if (t.cards[k].owner != mover) continue;
        if (t.cards[k].rank == r && t.cards[k].suit == s) return ord;
        ord++;
    }
    return -1;
}
// The identity of `mover`'s card at ordinal `ord` on t (false if there is none).
bool cardAtOrdinal(const Tile& t, Faction mover, int ord, Rank& r, Suit& s) {
    int o = 0;
    for (int k = 0; k < t.count; k++) {
        if (t.cards[k].owner != mover) continue;
        if (o == ord) { r = t.cards[k].rank; s = t.cards[k].suit; return true; }
        o++;
    }
    return false;
}
// Hash of everything an observer sees: card positions/owners, and identities only of revealed cards.
uint64_t publicSignature(const Board& b) {
    uint64_t h = 0x9ABCDEFull ^ static_cast<uint64_t>(b.inactivityPlies);
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++) {
            const Tile& t = b.grid[x][y];
            for (int i = 0; i < t.count; i++) {
                const Card& c = t.cards[i];
                uint64_t v = static_cast<uint64_t>(x * kBoardSize + y) | (static_cast<uint64_t>(i) << 6) |
                             (static_cast<uint64_t>(factionIndex(c.owner)) << 10);
                if (c.revealed) v |= (1ull << 12) | (static_cast<uint64_t>(c.rank & 0xF) << 13) | (static_cast<uint64_t>(c.suit & 0x7) << 17);
                h = mix64(h ^ v);
            }
        }
    return h;
}
// Applies our turn `seq` (identities from the reference world) in another world by stack ordinal.
void applyRemapped(Board& b, TurnContext& c, const std::vector<Action>& seq, const std::vector<int>& ords,
                   const std::vector<std::pair<Rank, Suit>>& draws) {
    size_t cursor = 0;
    for (size_t k = 0; k < seq.size(); k++) {
        Action a = seq[k];
        if (a.isSpawn) {
            Rank r = RankVal::Nine;
            Suit s = suitsOf(c.mover)[0];
            if (cursor < draws.size()) { r = draws[cursor].first; s = draws[cursor].second; cursor++; }
            applyAction(b, c, a, r, s);
            continue;
        }
        if (ords[k] >= 0) {
            Rank r; Suit s;
            if (cardAtOrdinal(b.at(a.from), c.mover, ords[k], r, s)) { a.cardRank = r; a.cardSuit = s; }
        }
        applyAction(b, c, a);
    }
}
} // namespace

std::vector<Action> AlgoBot::klSolve(const Board& obs, const TurnContext& ctx, const BeliefState& belief,
                                     const std::vector<Partial>& cands, const std::vector<Determinization>& worlds) {
    const Faction me = faction_, opp = otherFaction(me);
    const int K = static_cast<int>(std::min(cands.size(), static_cast<size_t>(cfg_.klCands)));
    if (K <= 0) return {};
    const int N = static_cast<int>(std::min(worlds.size(), static_cast<size_t>(cfg_.klWorlds)));
    const int M = cfg_.klViews;
    if (std::getenv("ALGO_ACEDEBUG")) { // analysis: how often each hidden opponent square holds an ace in our worlds
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++) {
                const Tile& t = obs.grid[x][y];
                bool hid = false;
                for (int i = 0; i < t.count; i++) if (t.cards[i].owner == opp && !t.cards[i].revealed) hid = true;
                if (!hid) continue;
                int aces = 0;
                for (int i = 0; i < N; i++) aces += worlds[static_cast<size_t>(i)].board.grid[x][y].countAces(opp) > 0;
                std::fprintf(stderr, "ace@%d,%d %.2f  ", x, y, static_cast<double>(aces) / N);
            }
        std::fprintf(stderr, "\n");
    }
    const int U = 1 + M;

    // --- stack ordinals of every own move, on our own (true) information ---
    std::vector<std::vector<int>> ords(static_cast<size_t>(K));
    for (int t = 0; t < K; t++) {
        Board b = obs;
        TurnContext c = ctx;
        for (const Action& a : cands[static_cast<size_t>(t)].seq) {
            ords[static_cast<size_t>(t)].push_back(a.isSpawn ? -1 : ownOrdinal(b.at(a.from), me, a.cardRank, a.cardSuit));
            if (a.isSpawn) applyAction(b, c, a, RankVal::Nine, suitsOf(me)[0]);
            else applyAction(b, c, a);
        }
    }

    // --- our hidden slots and their resamplings (what the opponent cannot rule out) ---
    struct Slot { int x, y, i; };
    std::vector<Slot> slots;
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++)
            for (int i = 0; i < obs.grid[x][y].count; i++) {
                const Card& c = obs.grid[x][y].cards[i];
                if (c.owner == me && !c.revealed) slots.push_back({x, y, i});
            }
    std::vector<std::vector<std::pair<Rank, Suit>>> uIds(static_cast<size_t>(U)), uDraws(static_cast<size_t>(U));
    for (int j = 1; j < U; j++) {
        Determinization d = determinize(obs, opp, belief, rng_);
        // v14 selfRead: the opponent may read our habits (a human did: "the Joker rides with an ace"), so some of
        // its views of our cards put our Joker on our ace stack instead of spreading it by the public belief.
        if (cfg_.selfRead > 0.0 && std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < cfg_.selfRead)
            applyJokerRead(d, opp);
        for (const Slot& sl : slots) {
            const Card& c = d.board.grid[sl.x][sl.y].cards[sl.i];
            uIds[static_cast<size_t>(j)].push_back({c.rank, c.suit});
        }
        uDraws[static_cast<size_t>(j)] = d.futureDraws[factionIndex(me)];
    }
    std::vector<double> pu(static_cast<size_t>(U), 0.0);
    pu[0] = M > 0 ? cfg_.klTrue : 1.0;
    for (int j = 1; j < U; j++) pu[static_cast<size_t>(j)] = (1.0 - cfg_.klTrue) / M;

    auto worldBoard = [&](int j, int i, Board& b, std::vector<std::pair<Rank, Suit>>& ourDraws) {
        b = worlds[static_cast<size_t>(i)].board;
        if (j == 0) {
            ourDraws = worlds[static_cast<size_t>(i)].futureDraws[factionIndex(me)];
            return;
        }
        for (size_t k = 0; k < slots.size(); k++) {
            Card& c = b.grid[slots[k].x][slots[k].y].cards[slots[k].i];
            c.rank = uIds[static_cast<size_t>(j)][k].first;
            c.suit = uIds[static_cast<size_t>(j)][k].second;
        }
        ourDraws = uDraws[static_cast<size_t>(j)];
    };

    // --- boards after our turn; opponent information sets ---
    struct InfoSet {
        int t, i;
        uint64_t sig;
        std::vector<int> members;               // u indices
        std::vector<std::vector<Action>> replies;
        std::vector<std::vector<double>> val;   // [member][reply] our evaluation
        std::vector<double> regret, sum, cur;
    };
    std::vector<InfoSet> isets;
    // leaf[(t*N+i)*U+j]: index of the info set, or -1 with a terminal value
    const size_t L = static_cast<size_t>(K) * N * U;
    std::vector<int> leafSet(L, -1), leafMember(L, -1);
    std::vector<double> leafTerm(L, 0.0);
    std::vector<Board> after(L);
    std::map<std::tuple<int, int, uint64_t>, int> isIndex;
    for (int t = 0; t < K; t++)
        for (int i = 0; i < N; i++)
            for (int j = 0; j < U; j++) {
                const size_t li = (static_cast<size_t>(t) * N + i) * U + j;
                Board b;
                std::vector<std::pair<Rank, Suit>> ourDraws;
                worldBoard(j, i, b, ourDraws);
                TurnContext c = ctx;
                applyRemapped(b, c, cands[static_cast<size_t>(t)].seq, ords[static_cast<size_t>(t)], ourDraws);
                resolveAllCombats(b, me);
                evals_++;
                if (b.isTerminal()) {
                    leafTerm[li] = evalBoard(b, me, opp, belief);
                    continue;
                }
                const auto key = std::make_tuple(t, i, publicSignature(b));
                auto it = isIndex.find(key);
                int si;
                if (it == isIndex.end()) {
                    si = static_cast<int>(isets.size());
                    isIndex.emplace(key, si);
                    InfoSet s;
                    s.t = t; s.i = i; s.sig = std::get<2>(key);
                    isets.push_back(std::move(s));
                } else {
                    si = it->second;
                }
                leafSet[li] = si;
                leafMember[li] = static_cast<int>(isets[static_cast<size_t>(si)].members.size());
                isets[static_cast<size_t>(si)].members.push_back(j);
                after[li] = std::move(b);
            }

    // --- opponent replies per information set (generated on what the opponent can see) ---
    const auto& oppDrawsOf = [&](int i) -> const std::vector<std::pair<Rank, Suit>>& {
        return worlds[static_cast<size_t>(i)].futureDraws[factionIndex(opp)];
    };
    for (InfoSet& s : isets) {
        // views for ranking: up to 3 members (the opponent averages over them; it cannot tell them apart)
        std::vector<const Board*> views;
        for (size_t m = 0; m < s.members.size() && views.size() < 3; m++) {
            const size_t li = (static_cast<size_t>(s.t) * N + s.i) * U + s.members[m];
            views.push_back(&after[li]);
        }
        TurnContext oc;
        oc.resetForNewTurn(opp);
        struct OP { std::vector<Action> seq; Board board; TurnContext ctx; double score; };
        // partial: a turn still in progress. With klOppLook the opponent's own next-turn threats count for it
        // (so a piece walking up to an exposed ace is not pruned before it can strike).
        AlgoConfig partCfg = cfg_; // v15 klOppPartial: mid-turn, the opponent is still the side to move
        partCfg.threatOwn = 0.0;
        partCfg.threatOpp = 0.0;
        auto oppScore = [&](const std::vector<Action>& seq, bool partial = false) {
            double sum = 0.0;
            for (const Board* v : views) {
                Board vb = *v;
                TurnContext vc = oc;
                applyOwnSeq(vb, vc, seq, oppDrawsOf(s.i));
                resolveAllCombats(vb, opp);
                evals_++;
                if (partial && cfg_.klOppPartial) sum += algoEvaluate(vb, opp, opp, partCfg);
                else sum += algoEvaluate(vb, opp, me, cfg_);
                // the strike its remaining move points can still make THIS turn (a fresh 3-point threat is the same
                // for every partial turn, so it cannot tell them apart)
                if (partial && cfg_.klOppLook > 0.0 && vc.movesRemaining > 0)
                    sum += cfg_.klOppLook * algoBestAttackGain(vb, opp, cfg_, false, vc.movesRemaining);
            }
            return sum / static_cast<double>(views.size());
        };
        std::vector<OP> frontier{{{}, *views[0], oc, 0.0}};
        std::vector<OP> complete;
        std::unordered_set<uint64_t> seenDone;
        for (int depth = 0; depth < kMovesPerTurn && !frontier.empty(); depth++) {
            std::vector<OP> next;
            std::unordered_set<uint64_t> seen;
            for (const OP& p : frontier) {
                for (const Action& a : generateLegalActions(p.board, p.ctx)) {
                    OP q{p.seq, p.board, p.ctx, 0.0};
                    q.seq.push_back(a);
                    const ApplyOutcome o = a.isSpawn ? applyAction(q.board, q.ctx, a, RankVal::Nine, suitsOf(opp)[0])
                                                     : applyAction(q.board, q.ctx, a);
                    uint64_t key = a.isSpawn ? mix64(0xABCDull + static_cast<uint64_t>(a.to.x)) : 0x77ull ^ static_cast<uint64_t>(q.ctx.movesRemaining);
                    if (!a.isSpawn) {
                        for (int x = 0; x < kBoardSize; x++)
                            for (int y = 0; y < kBoardSize; y++) {
                                const Tile& tt = q.board.grid[x][y];
                                for (int k = 0; k < tt.count; k++)
                                    if (tt.cards[k].owner == opp)
                                        key = mix64(key ^ (static_cast<uint64_t>(x * kBoardSize + y) << 8) ^
                                                    static_cast<uint64_t>(tt.cards[k].localIndex()));
                            }
                        if (!o.turnEnded) key = mix64(key ^ (q.ctx.frozen.to_ullong() << 20));
                    }
                    if (o.turnEnded) {
                        if (!seenDone.insert(key).second) continue;
                        q.score = oppScore(q.seq);
                        complete.push_back(std::move(q));
                    } else {
                        if (!seen.insert(key).second) continue;
                        q.score = oppScore(q.seq, true);
                        next.push_back(std::move(q));
                    }
                }
            }
            std::stable_sort(next.begin(), next.end(), [](const OP& x, const OP& y) { return x.score > y.score; });
            if (static_cast<int>(next.size()) > cfg_.klOppBeam) next.resize(static_cast<size_t>(cfg_.klOppBeam));
            frontier = std::move(next);
        }
        std::stable_sort(complete.begin(), complete.end(), [](const OP& x, const OP& y) { return x.score > y.score; });
        if (static_cast<int>(complete.size()) > cfg_.klOppCands) complete.resize(static_cast<size_t>(cfg_.klOppCands));
        if (complete.empty()) complete.push_back({{}, *views[0], oc, 0.0}); // no legal reply: pass
        for (auto& op : complete) s.replies.push_back(op.seq);
        const size_t R = s.replies.size();
        s.val.assign(s.members.size(), std::vector<double>(R, 0.0));
        for (size_t m = 0; m < s.members.size(); m++) {
            const size_t li = (static_cast<size_t>(s.t) * N + s.i) * U + s.members[m];
            for (size_t r = 0; r < R; r++) {
                Board b = after[li];
                TurnContext c = oc;
                applyOwnSeq(b, c, s.replies[r], oppDrawsOf(s.i));
                resolveAllCombats(b, opp);
                evals_++;
                s.val[m][r] = evalBoard(b, me, me, belief);
                // v17 klDeep: the leaf has us to move, so its value ignores what the opponent strikes next. When
                // that strike is big (typically: our last ace with no square left to hide), look one turn further:
                // our best turn, then the position with the opponent to move.
                if (cfg_.klDeep > 0 && !b.isTerminal() && algoBestAttackGain(b, opp, cfg_, true) >= cfg_.klDeepGate) {
                    static const std::vector<std::pair<Rank, Suit>> noDraws;
                    auto ours = topTurns(b, me, noDraws, cfg_.deepBeam, 1, [&](const Board& nb) {
                        evals_++;
                        return evalBoard(nb, me, opp, belief);
                    });
                    if (!ours.empty()) s.val[m][r] = ours.front().score;
                }
            }
        }
        s.regret.assign(R, 0.0);
        s.sum.assign(R, 0.0);
        s.cur.assign(R, 1.0 / static_cast<double>(R));
    }

    // --- CFR+ ---
    std::vector<std::vector<double>> uReg(static_cast<size_t>(U), std::vector<double>(static_cast<size_t>(K), 0.0));
    std::vector<std::vector<double>> uSum = uReg, uCur(static_cast<size_t>(U), std::vector<double>(static_cast<size_t>(K), 1.0 / K));
    auto match = [](const std::vector<double>& reg, std::vector<double>& cur) {
        double z = 0.0;
        for (double r : reg) z += std::max(0.0, r);
        for (size_t a = 0; a < reg.size(); a++) cur[a] = z > 0 ? std::max(0.0, reg[a]) / z : 1.0 / static_cast<double>(reg.size());
    };
    const double invN = 1.0 / N;
    std::vector<std::vector<double>> qU(static_cast<size_t>(U), std::vector<double>(static_cast<size_t>(K), 0.0));
    for (int it = 1; it <= cfg_.klIters; it++) {
        // our action values given the opponent's current strategy
        for (int j = 0; j < U; j++) std::fill(qU[static_cast<size_t>(j)].begin(), qU[static_cast<size_t>(j)].end(), 0.0);
        for (int t = 0; t < K; t++)
            for (int i = 0; i < N; i++)
                for (int j = 0; j < U; j++) {
                    const size_t li = (static_cast<size_t>(t) * N + i) * U + j;
                    double v;
                    if (leafSet[li] < 0) {
                        v = leafTerm[li];
                    } else {
                        const InfoSet& s = isets[static_cast<size_t>(leafSet[li])];
                        const auto& row = s.val[static_cast<size_t>(leafMember[li])];
                        v = 0.0;
                        for (size_t r = 0; r < row.size(); r++) v += s.cur[r] * row[r];
                    }
                    qU[static_cast<size_t>(j)][static_cast<size_t>(t)] += invN * v;
                }
        // opponent regrets given our current strategy (its payoff is minus ours)
        for (InfoSet& s : isets) {
            const size_t R = s.replies.size();
            std::vector<double> q(R, 0.0);
            for (size_t m = 0; m < s.members.size(); m++) {
                const int j = s.members[m];
                const double reach = pu[static_cast<size_t>(j)] * uCur[static_cast<size_t>(j)][static_cast<size_t>(s.t)] * invN;
                if (reach <= 0.0) continue;
                for (size_t r = 0; r < R; r++) q[r] -= reach * s.val[m][r];
            }
            double node = 0.0;
            for (size_t r = 0; r < R; r++) node += s.cur[r] * q[r];
            for (size_t r = 0; r < R; r++) s.regret[r] = std::max(0.0, s.regret[r] + q[r] - node);
        }
        for (int j = 0; j < U; j++) {
            auto& q = qU[static_cast<size_t>(j)];
            double node = 0.0;
            for (int t = 0; t < K; t++) node += uCur[static_cast<size_t>(j)][static_cast<size_t>(t)] * q[static_cast<size_t>(t)];
            for (int t = 0; t < K; t++) {
                auto& rg = uReg[static_cast<size_t>(j)][static_cast<size_t>(t)];
                rg = std::max(0.0, rg + pu[static_cast<size_t>(j)] * (q[static_cast<size_t>(t)] - node));
            }
        }
        // new strategies; linear averaging (CFR+)
        for (int j = 0; j < U; j++) {
            match(uReg[static_cast<size_t>(j)], uCur[static_cast<size_t>(j)]);
            for (int t = 0; t < K; t++) uSum[static_cast<size_t>(j)][static_cast<size_t>(t)] += it * uCur[static_cast<size_t>(j)][static_cast<size_t>(t)];
        }
        for (InfoSet& s : isets) {
            match(s.regret, s.cur);
            for (size_t r = 0; r < s.cur.size(); r++) s.sum[r] += it * s.cur[r];
        }
    }

    // --- play: the averaged strategy at our true cards, purified ---
    std::vector<double> avg = uSum[0];
    double z = 0.0;
    for (double v : avg) z += v;
    std::vector<int> order(static_cast<size_t>(K));
    for (int t = 0; t < K; t++) order[static_cast<size_t>(t)] = t;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return avg[static_cast<size_t>(a)] > avg[static_cast<size_t>(b)]; });
    const double top = avg[static_cast<size_t>(order[0])];
    std::vector<int> keep;
    for (int t : order) {
        if (static_cast<int>(keep.size()) >= cfg_.klPurify) break;
        if (avg[static_cast<size_t>(t)] < cfg_.klMinProb * top) break;
        keep.push_back(t);
    }
    double kz = 0.0;
    for (int t : keep) kz += avg[static_cast<size_t>(t)];
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    double r = unit(rng_) * kz;
    int pick = keep.front();
    for (int t : keep) {
        r -= avg[static_cast<size_t>(t)];
        pick = t;
        if (r <= 0.0) break;
    }
    klValue_ = z > 0 ? qU[0][static_cast<size_t>(pick)] : 0.0;
    if (std::getenv("ALGO_KLDEBUG")) {
        for (int t = 0; t < K; t++) {
            std::fprintf(stderr, "kl cand %d p=%.3f q=%.1f beam=%.1f :", t, z > 0 ? avg[static_cast<size_t>(t)] / z : 0.0,
                         qU[0][static_cast<size_t>(t)], cands[static_cast<size_t>(t)].score);
            for (const Action& a : cands[static_cast<size_t>(t)].seq)
                std::fprintf(stderr, " %d,%d>%d,%d", a.from.x, a.from.y, a.to.x, a.to.y);
            // the true-view opponent reply with the highest current weight in world 0
            const size_t li = (static_cast<size_t>(t) * N + 0) * U + 0;
            if (leafSet[li] >= 0) {
                const InfoSet& st = isets[static_cast<size_t>(leafSet[li])];
                size_t br = 0;
                for (size_t q = 0; q < st.sum.size(); q++) if (st.sum[q] > st.sum[br]) br = q;
                std::fprintf(stderr, "  | w0 reply(%zu of %zu):", br, st.replies.size());
                for (const Action& a : st.replies[br]) std::fprintf(stderr, " %d,%d>%d,%d", a.from.x, a.from.y, a.to.x, a.to.y);
                std::fprintf(stderr, " val=%.1f", st.val[static_cast<size_t>(leafMember[li])][br]);
            }
            std::fprintf(stderr, "\n");
        }
        std::fprintf(stderr, "kl pick %d\n", pick);
    }
    return cands[static_cast<size_t>(pick)].seq;
}

Action AlgoBot::chooseAction(const Board& obs, const TurnContext& ctx, const BeliefState& belief) {
    if (const char* e = std::getenv("ALGO_OPTS_AT")) { // analysis only: "TURN;options" re-reads the options from TURN on
        const std::string v(e);
        const size_t semi = v.find(';');
        if (semi != std::string::npos && obs.currentTurnNumber >= std::atoi(v.substr(0, semi).c_str())) {
            AlgoConfig c;
            if (parseAlgoConfig(v.substr(semi + 1), c, nullptr)) {
                cfg_ = c;
                prior_ = cfg_.prior ? mixedPrior(cfg_.priorPath.empty() ? defaultFittedPrior() : cfg_.priorFile, cfg_.priorMix)
                                    : uniformPrior();
            }
        }
    }
    std::vector<Action> legal = generateLegalActions(obs, ctx);
    if (legal.empty()) return Action{};
    auto findLegal = [&](const Action& want) -> int {
        for (size_t i = 0; i < legal.size(); i++) {
            const Action& a = legal[i];
            if (a.isSpawn != want.isSpawn) continue;
            if (a.isSpawn ? a.to == want.to
                          : (a.from == want.from && a.to == want.to && a.cardRank == want.cardRank && a.cardSuit == want.cardSuit))
                return static_cast<int>(i);
        }
        return -1;
    };
    if (ctx.movesRemaining == kMovesPerTurn) plan_.clear();
    if (!plan_.empty()) {
        const int idx = findLegal(plan_.front());
        if (idx >= 0) {
            plan_.erase(plan_.begin());
            return legal[static_cast<size_t>(idx)];
        }
        replans_++;
        plan_.clear();
    }
    plan_ = planTurn(obs, ctx, belief);
    plans_++;
    if (plan_.empty()) return legal.front();
    const int idx = findLegal(plan_.front());
    plan_.erase(plan_.begin());
    return idx >= 0 ? legal[static_cast<size_t>(idx)] : legal.front();
}

// ---------------------------------------------------------------------------------------------------------------
// Setup: the formation book (the TS engine's 12 formations, mirrored and suit-swapped at random)
// ---------------------------------------------------------------------------------------------------------------
namespace {
struct FormationSlot {
    int x;
    int row; // 0 = back row, 1 = second row, 2 = front row (relative to the owner)
    int card; // 0 ace1, 1 ace2, 2 joker, 3 king1, 4 king2, 5 queen1, 6 seventh starter
};
// Verbatim geometry of ts_bridge/src/formations.ts (buildFormation), cases 0-11.
const FormationSlot kFormations[12][7] = {
    {{1, 0, 0}, {4, 0, 1}, {5, 0, 6}, {2, 1, 3}, {2, 2, 5}, {4, 1, 4}, {3, 1, 2}},
    {{1, 0, 6}, {5, 0, 1}, {2, 1, 0}, {1, 1, 3}, {4, 1, 4}, {3, 1, 5}, {4, 2, 2}},
    {{1, 0, 6}, {2, 0, 0}, {5, 0, 1}, {2, 1, 3}, {4, 1, 4}, {5, 1, 5}, {3, 1, 2}},
    {{1, 0, 0}, {5, 0, 1}, {0, 0, 6}, {2, 1, 3}, {3, 1, 5}, {5, 1, 4}, {4, 1, 2}},
    {{1, 0, 0}, {4, 0, 6}, {5, 1, 1}, {1, 1, 3}, {2, 1, 2}, {4, 1, 4}, {3, 2, 5}},
    {{1, 0, 0}, {4, 0, 1}, {6, 0, 6}, {1, 1, 3}, {2, 1, 2}, {4, 1, 4}, {3, 1, 5}},
    {{1, 0, 0}, {5, 0, 1}, {6, 0, 6}, {1, 1, 2}, {2, 1, 3}, {4, 1, 4}, {4, 2, 5}},
    {{1, 0, 6}, {2, 0, 0}, {5, 0, 1}, {2, 1, 3}, {3, 1, 5}, {4, 1, 4}, {4, 2, 2}},
    {{1, 0, 6}, {3, 0, 0}, {5, 0, 1}, {2, 1, 3}, {2, 2, 5}, {4, 1, 4}, {4, 2, 2}},
    {{3, 0, 0}, {5, 0, 1}, {0, 0, 6}, {1, 1, 3}, {2, 1, 2}, {4, 1, 4}, {5, 1, 5}},
    {{1, 0, 6}, {2, 1, 0}, {5, 0, 1}, {2, 2, 3}, {3, 1, 5}, {4, 1, 2}, {5, 1, 4}},
    {{1, 0, 0}, {4, 0, 1}, {5, 0, 6}, {1, 1, 2}, {2, 1, 3}, {3, 1, 5}, {4, 1, 4}},
};
} // namespace

void AlgoBot::performSetup(Board& board) {
    std::vector<Card> deck = AIPlayer::fullPersonalDeck(faction_);
    if (cfg_.setup == 0) {
        BaselineBot setupBot(faction_, Personality{"bench-setup", 1.0f, 1.0f, 0.5f, 1.0f, 0.0f}, rng_());
        std::array<Card, 2> aces{};
        std::vector<Card> nonAce;
        int ai = 0;
        for (auto& c : deck) { if (c.rank == RankVal::Ace) aces[ai++] = c; else nonAce.push_back(c); }
        auto choice = setupBot.chooseSetup(board, nonAce, aces);
        for (size_t i = 0; i < choice.draft.size(); i++) {
            Card placed = choice.draft[i];
            placed.isInitial = true;
            board.at(choice.placement[i]).push(placed);
        }
        board.drawPileSize[factionIndex(faction_)] = static_cast<int>(nonAce.size()) - 5;
        return;
    }
    if (cfg_.jokerMix > 0.0) {
        // v14: in a "decoy" game the Joker is set up and played away from the aces, so a single card can be the
        // Joker and attacking one with a non-ace stack is a gamble. Without this the Joker always rides with an ace
        // and every single is free to take (a human found this). The coin is per game and never revealed.
        decoy_ = std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < cfg_.jokerMix;
        if (decoy_) { cfg_.aceJoker = 0.0; cfg_.guardJoker = false; }
        else { cfg_.aceJoker = baseAceJoker_; cfg_.guardJoker = true; }
    }
    const uint32_t bits = static_cast<uint32_t>(rng_());
    const int variant = static_cast<int>(bits % 12u);
    const bool mirror = ((bits >> 4) & 1u) != 0;
    const bool swapSuits = ((bits >> 5) & 1u) != 0;
    const bool jackDecoy = variant == 2 || variant == 4 || variant == 7 || variant == 9 || variant == 11;
    const auto suits = suitsOf(faction_);
    const Suit s1 = swapSuits ? suits[1] : suits[0];
    const Suit s2 = swapSuits ? suits[0] : suits[1];
    const Card cards[7] = {Card(RankVal::Ace, s1, faction_, true),   Card(RankVal::Ace, s2, faction_, true),
                           decoy_ ? Card(RankVal::King, s1, faction_, true) : Card(RankVal::Joker, SuitVal::JokerSuit, faction_, true),
                           decoy_ ? Card(RankVal::Joker, SuitVal::JokerSuit, faction_, true) : Card(RankVal::King, s1, faction_, true),
                           Card(RankVal::King, s2, faction_, true),
                           Card(RankVal::Queen, s1, faction_, true),
                           Card(jackDecoy ? RankVal::Jack : RankVal::Queen, s2, faction_, true)};
    const int back = Board::homeRow(faction_);
    const int dir = faction_ == Faction::Red ? 1 : -1;
    for (const FormationSlot& slot : kFormations[variant]) {
        const int x = mirror ? (kBoardSize - 1 - slot.x) : slot.x;
        Coordinate at{static_cast<int8_t>(x), static_cast<int8_t>(back + dir * slot.row)};
        board.at(at).push(cards[slot.card]);
    }
    board.drawPileSize[factionIndex(faction_)] = kPersonalDeck - kStartingHand;
}

// ---------------------------------------------------------------------------------------------------------------
// Actor
// ---------------------------------------------------------------------------------------------------------------
AlgoActor::AlgoActor(Faction f, const AlgoConfig& cfg, uint64_t seed) : bot_(f, cfg, seed) { belief_.resetForNewGame(); }

void AlgoActor::performSetup(Board& board) {
    belief_.resetForNewGame();
    bot_.performSetup(board);
}

Action AlgoActor::chooseAction(const Board& trueBoard, const TurnContext& ctx) {
    // Fairness: everything below sees only this side's information set.
    const Board obs = obfuscate(trueBoard, bot_.faction());
    if (bot_.config().cheat) bot_.setCheatBoard(&trueBoard);
    const Action a = bot_.chooseAction(obs, ctx, belief_);
    bot_.setCheatBoard(nullptr);
    return a;
}

void AlgoActor::observe(const Action&, bool, Faction, const Board&, const TurnContext&,
                        const std::vector<CombatEvent>* events) {
    // Only combat reveals are used: they are public. The opponent's Action carries the moved card's true
    // identity and must never be read; the board after the action is the TRUE board and is not read either.
    if (!events) return;
    for (const auto& ev : *events) {
        for (const auto& c : ev.attackerCards) belief_.onReveal(c.rank, c.suit, c.owner);
        for (const auto& c : ev.defenderCards) belief_.onReveal(c.rank, c.suit, c.owner);
    }
}

std::unique_ptr<GameActor> makeAlgoActor(Faction f, const std::string& options, uint64_t seed) {
    AlgoConfig cfg;
    std::string err;
    if (!parseAlgoConfig(options, cfg, &err)) throw std::runtime_error(err);
    return std::make_unique<AlgoActor>(f, cfg, seed);
}

} // namespace checards
