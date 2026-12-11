// smoke_algo.cpp - the algorithmic bot (algo_bot.hpp) and the game record (game_record.hpp).
//
// Properties checked:
//   * game records round-trip through JSON and REPLAY to the same final board and end condition;
//   * fairness: permuting the opponent's hidden card identities (consistently with public information) cannot
//     change the bot's decisions, and neither can the identity fields of the opponent's Action in observe();
//     also with every release option string (v2..v16) on replayed game positions, with a cheat=1 canary;
//   * the formation-book setup is legal (7 cards, both aces, own setup zone, distinct squares, 6 left to draw);
//   * determinism: same seed, same decisions; option parsing rejects bad input.

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include "checards/algo_bot.hpp"
#include "checards/arena.hpp"
#include "checards/game_record.hpp"
#include "checards/selfplay.hpp"
#include "checards/suite.hpp"

using namespace checards;

namespace {

bool sameAction(const Action& a, const Action& b) {
    return a.isSpawn == b.isSpawn && a.from == b.from && a.to == b.to && (a.isSpawn || (a.cardRank == b.cardRank && a.cardSuit == b.cardSuit));
}

void testOptions() {
    AlgoConfig c;
    std::string err;
    assert(parseAlgoConfig("", c, &err));
    assert(parseAlgoConfig("default", c, &err));
    assert(parseAlgoConfig("worlds=8,reply=1,threatOpp=0.9", c, &err));
    assert(c.worlds == 8 && c.reply == 1 && c.threatOpp > 0.89 && c.threatOpp < 0.91);
    assert(!parseAlgoConfig("worlds", c, &err));
    assert(!parseAlgoConfig("nosuchkey=1", c, &err));
    assert(!parseAlgoConfig("worlds=abc", c, &err));
    std::cout << "[ok] algo options parse and reject bad input\n";
}

void testSetupLegal() {
    for (int f = 0; f < 2; f++) {
        for (uint64_t seed = 1; seed <= 200; seed++) {
            Faction fac = static_cast<Faction>(f);
            AlgoBot bot(fac, AlgoConfig{}, seed);
            Board b;
            bot.performSetup(b);
            int n = 0, aces = 0;
            std::set<int> ids;
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++) {
                    const Tile& t = b.grid[x][y];
                    assert(t.count <= 1);
                    for (int i = 0; i < t.count; i++) {
                        const Card& c = t.cards[i];
                        assert(c.owner == fac && c.isInitial && !c.revealed);
                        assert(Board::inSetupZone(fac, Coordinate{static_cast<int8_t>(x), static_cast<int8_t>(y)}));
                        assert(ids.insert(c.localIndex()).second);
                        n++;
                        if (c.rank == RankVal::Ace) aces++;
                    }
                }
            assert(n == kStartingHand && aces == 2);
            assert(b.drawPileSize[f] == kPersonalDeck - kStartingHand);
        }
    }
    std::cout << "[ok] formation-book setups are legal for both factions (400 setups)\n";
}

void testRecordRoundTrip() {
    int games = 0, withSpawn = 0, withCombat = 0;
    for (uint64_t seed = 1; seed <= 12; seed++) {
        std::mt19937 driver(static_cast<uint32_t>(seed * 7919));
        auto red = makeAlgoActor(Faction::Red, "worlds=4,quickWorlds=2,beam1=6,beam2=8,final=8", seed);
        BaselineActor black(Faction::Black, defaultPersonalityRoster()[seed % defaultPersonalityRoster().size()], seed + 100);
        std::vector<TrainingExample> unused;
        GameRecord rec;
        Board final;
        EndCondition end = playGame(*red, black, driver, unused, 600, nullptr, nullptr, &final, &rec);
        assert(rec.end == end);
        const std::string json = gameRecordToJson(rec);
        GameRecord back;
        std::string err;
        bool ok = gameRecordFromJson(json, back, &err);
        if (!ok) std::cerr << "parse error: " << err << "\n";
        assert(ok);
        assert(gameRecordToJson(back) == json); // exact round trip
        Board replayed;
        ok = replayGameRecord(back, &replayed, &err);
        if (!ok) std::cerr << "replay error: " << err << "\n";
        assert(ok);
        assert(boardSignature(replayed) == boardSignature(final));
        games++;
        for (const auto& m : rec.moves) if (m.action.isSpawn) { withSpawn++; break; }
        if (!rec.combats.empty()) withCombat++;

        // A tampered record must not replay.
        if (!back.moves.empty()) {
            GameRecord bad = back;
            bad.moves[0].action.to = Coordinate{0, 3};
            bad.moves[0].action.from = Coordinate{6, 6};
            assert(!replayGameRecord(bad, nullptr, &err));
        }
    }
    assert(games == 12 && withCombat > 0);
    std::cout << "[ok] game records round-trip and replay exactly (" << games << " games, " << withSpawn
              << " with spawns, " << withCombat << " with combat); tampered records are rejected\n";
}

// Permutes the identities of `owner`'s HIDDEN cards on the board in a way that keeps every public fact:
// hidden initial cards are permuted among themselves (so aces stay on initial slots), hidden spawned cards
// among themselves.
Board permuteHidden(const Board& b, Faction owner, std::mt19937& rng) {
    Board out = b;
    for (int initial = 0; initial < 2; initial++) {
        std::vector<Card*> slots;
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++)
                for (int i = 0; i < out.grid[x][y].count; i++) {
                    Card& c = out.grid[x][y].cards[i];
                    if (c.owner == owner && !c.revealed && c.isInitial == (initial == 1)) slots.push_back(&c);
                }
        std::vector<std::pair<Rank, Suit>> ids;
        for (Card* c : slots) ids.push_back({c->rank, c->suit});
        std::shuffle(ids.begin(), ids.end(), rng);
        for (size_t k = 0; k < slots.size(); k++) { slots[k]->rank = ids[k].first; slots[k]->suit = ids[k].second; }
    }
    return out;
}

void testFairness() {
    // Build real game positions, then ask two identically-seeded bots to decide on two true boards that differ
    // only in the opponent's hidden identities. Every decision of the turn must match.
    int checks = 0, differingBoards = 0;
    for (uint64_t seed = 1; seed <= 10; seed++) {
        std::mt19937 rng(static_cast<uint32_t>(seed));
        Board board;
        BaselineActor redSetup(Faction::Red, defaultPersonalityRoster()[0], seed);
        BaselineActor blackSetup(Faction::Black, defaultPersonalityRoster()[1], seed + 1);
        redSetup.performSetup(board);
        blackSetup.performSetup(board);
        board.recomputeAcesAlive();
        // advance a few random plies so stacks and reveals appear
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        const int warmup = static_cast<int>(rng() % 12);
        // play random plies, then finish the current turn so the position is a real turn boundary
        for (int p = 0; (p < warmup || ctx.movesRemaining != kMovesPerTurn) && !board.isTerminal() && p < 60; p++) {
            auto legal = generateLegalActions(board, ctx);
            if (legal.empty()) break;
            Action a = legal[rng() % legal.size()];
            ApplyOutcome o = a.isSpawn ? applyAction(board, ctx, a, RankVal::Nine, suitsOf(ctx.mover)[0]) : applyAction(board, ctx, a);
            if (o.turnEnded) {
                Faction m = ctx.mover;
                resolveAllCombats(board, m);
                if (!board.isTerminal()) ctx.resetForNewTurn(otherFaction(m));
            }
        }
        if (board.isTerminal()) continue;
        // Decide for whoever is to move; permute the OTHER side's hidden identities.
        const Faction me = ctx.mover;
        TurnContext start = ctx;
        start.resetForNewTurn(me);
        Board other = permuteHidden(board, otherFaction(me), rng);
        if (boardSignature(other) != boardSignature(board)) differingBoards++;
        for (const char* opts : {"worlds=6,quickWorlds=3,beam1=6,beam2=8,final=8",
                                 "worlds=4,quickWorlds=2,beam1=4,beam2=6,final=6,reply=1,replyCandidates=3,replyBeam=3"}) {
            AlgoActor a1(me, [&] { AlgoConfig c; parseAlgoConfig(opts, c); return c; }(), seed * 31);
            AlgoActor a2(me, [&] { AlgoConfig c; parseAlgoConfig(opts, c); return c; }(), seed * 31);
            Board b1 = board, b2 = other;
            TurnContext c1 = start, c2 = start;
            for (int step = 0; step < kMovesPerTurn; step++) {
                Action x = a1.chooseAction(b1, c1);
                Action y = a2.chooseAction(b2, c2);
                assert(sameAction(x, y));
                checks++;
                ApplyOutcome o1 = x.isSpawn ? applyAction(b1, c1, x, RankVal::Nine, suitsOf(me)[0]) : applyAction(b1, c1, x);
                ApplyOutcome o2 = y.isSpawn ? applyAction(b2, c2, y, RankVal::Nine, suitsOf(me)[0]) : applyAction(b2, c2, y);
                assert(o1.turnEnded == o2.turnEnded);
                if (o1.turnEnded) break;
            }
        }
    }
    assert(checks > 0 && differingBoards > 0);

    // observe(): the opponent's Action carries the true identity of the moved card. Feeding two different
    // identities must not change the next decision.
    {
        Board board;
        BaselineActor rs(Faction::Red, defaultPersonalityRoster()[0], 5);
        BaselineActor bs(Faction::Black, defaultPersonalityRoster()[1], 6);
        rs.performSetup(board);
        bs.performSetup(board);
        board.recomputeAcesAlive();
        AlgoConfig cfg;
        parseAlgoConfig("worlds=6,quickWorlds=3,beam1=6,beam2=8,final=8", cfg);
        AlgoActor a1(Faction::Black, cfg, 77), a2(Faction::Black, cfg, 77);
        TurnContext ctx;
        ctx.resetForNewTurn(Faction::Red);
        auto legal = generateLegalActions(board, ctx);
        Action real = legal.front();
        Action lie = real;
        lie.cardRank = real.cardRank == RankVal::Ace ? RankVal::King : RankVal::Ace;
        a1.observe(real, false, Faction::Red, board, ctx, nullptr);
        a2.observe(lie, false, Faction::Red, board, ctx, nullptr);
        TurnContext bctx;
        bctx.resetForNewTurn(Faction::Black);
        assert(sameAction(a1.chooseAction(board, bctx), a2.chooseAction(board, bctx)));
    }
    std::cout << "[ok] fairness: " << checks << " decisions identical under hidden-identity permutations ("
              << differingBoards << " positions with a real permutation); observe() ignores action identities\n";
}

// ---- Gate 0 (PLAN_V8): fairness with the real option strings, on real game positions ----------------------------
//
// testFairness() above runs two small configs on positions a few random plies from the setup. Everything added
// since v2 (the KL solver, suspicion, the hunt terms, endCards, the v14+ options) is only reached with the
// options on, and some of it only in later positions (an ace already dead, revealed cards, stacks). This test:
//   * collects turn-start positions by replaying real recorded games (baseline and algo players), and feeds the
//     bot every combat reveal that happened before the position, as the arena does;
//   * permutes the opponent's hidden identities AND re-draws their private move counts (keeping the public
//     "may have moved" bit), so a leak through either is caught;
//   * runs every option string from v2 to v16 (reduced budgets, every code path on);
//   * CANARY: the same check with cheat=1 must see at least one changed decision, so the test is shown to have the
//     power to catch a bot that reads hidden cards.

struct FairPosition {
    Board board;
    TurnContext ctx;
    std::vector<CombatEvent> history; // every combat before this position, in order (public reveals)
};

std::vector<FairPosition> collectFairPositions(int& aceImbalance, int& withReveals, int& hiddenStacks,
                                               int& fewCards, int& movedHidden) {
    std::vector<FairPosition> out;
    aceImbalance = withReveals = hiddenStacks = fewCards = movedHidden = 0;
    for (uint64_t g = 0; g < 8; g++) {
        std::mt19937 driver(static_cast<uint32_t>(1009 + g * 7919));
        const auto& roster = defaultPersonalityRoster();
        std::unique_ptr<GameActor> red, black;
        if (g % 2 == 0) {
            red = std::make_unique<BaselineActor>(Faction::Red, roster[g % roster.size()], 500 + g);
            black = std::make_unique<BaselineActor>(Faction::Black, roster[(g + 1) % roster.size()], 600 + g);
        } else {
            red = makeAlgoActor(Faction::Red, "worlds=4,quickWorlds=2,beam1=6,beam2=8,final=8,threatOwn=1.2", 700 + g);
            black = std::make_unique<BaselineActor>(Faction::Black, roster[g % roster.size()], 800 + g);
        }
        std::vector<TrainingExample> unused;
        GameRecord rec;
        playGame(*red, *black, driver, unused, 700, nullptr, nullptr, nullptr, &rec);
        // Turn-start plies, then pick about six spread over the game (early, middle, late).
        std::vector<int> starts;
        {
            int ply = 0;
            starts.push_back(0);
            for (const auto& m : rec.moves) { ply++; if (m.turnEnded) starts.push_back(ply); }
            if (!starts.empty() && starts.back() >= static_cast<int>(rec.moves.size())) starts.pop_back();
        }
        std::set<int> want;
        for (int k = 0; k < 6 && !starts.empty(); k++)
            want.insert(starts[std::min(starts.size() - 1, (starts.size() - 1) * k / 5)]);
        std::string err;
        const bool ok = replayGameRecord(rec, nullptr, &err, [&](const Board& b, const TurnContext& ctx, int ply) {
            if (!want.count(ply) || b.isTerminal() || ctx.movesRemaining != kMovesPerTurn) return;
            FairPosition p;
            p.board = b;
            p.ctx = ctx;
            for (const auto& c : rec.combats)
                if (c.ply < ply) p.history.push_back(c.event);
            out.push_back(p);
        });
        if (!ok) std::cerr << "replay error: " << err << "\n";
        assert(ok);
    }
    for (const auto& p : out) {
        const Faction me = p.ctx.mover, opp = otherFaction(me);
        if (p.board.acesAlive[0] != p.board.acesAlive[1]) aceImbalance++;
        bool rev = false, stack = false, moved = false;
        int own = 0;
        for (int x = 0; x < kBoardSize; x++)
            for (int y = 0; y < kBoardSize; y++) {
                const Tile& t = p.board.grid[x][y];
                int hiddenOpp = 0;
                for (int i = 0; i < t.count; i++) {
                    const Card& c = t.cards[i];
                    if (c.owner == me) own++;
                    if (c.owner != opp) continue;
                    if (c.revealed) rev = true;
                    else { hiddenOpp++; if (c.pubMoved) moved = true; }
                }
                if (hiddenOpp >= 2) stack = true;
            }
        withReveals += rev;
        hiddenStacks += stack;
        movedHidden += moved;
        fewCards += own <= 8;
    }
    return out;
}

// permuteHidden() plus the private move counts: a hidden card that may have moved gets a random true count
// (0..3); one that publicly never moved keeps 0.
Board permuteHiddenFull(const Board& b, Faction owner, std::mt19937& rng) {
    Board out = permuteHidden(b, owner, rng);
    for (int x = 0; x < kBoardSize; x++)
        for (int y = 0; y < kBoardSize; y++)
            for (int i = 0; i < out.grid[x][y].count; i++) {
                Card& c = out.grid[x][y].cards[i];
                if (c.owner == owner && !c.revealed) c.moves = c.pubMoved ? static_cast<uint8_t>(rng() % 4) : 0;
            }
    return out;
}

// Plays one turn with two identically seeded actors on `b1` and `b2`; returns false at the first differing
// decision. Both actors are first given the same public history.
bool sameTurn(const AlgoConfig& cfg, uint64_t seed, const FairPosition& p, const Board& b1in, const Board& b2in) {
    const Faction me = p.ctx.mover;
    AlgoActor a1(me, cfg, seed), a2(me, cfg, seed);
    for (const auto& ev : p.history) {
        const std::vector<CombatEvent> one{ev};
        a1.observe(Action{}, false, otherFaction(me), b1in, p.ctx, &one);
        a2.observe(Action{}, false, otherFaction(me), b2in, p.ctx, &one);
    }
    Board b1 = b1in, b2 = b2in;
    TurnContext c1 = p.ctx, c2 = p.ctx;
    for (int step = 0; step < kMovesPerTurn; step++) {
        const Action x = a1.chooseAction(b1, c1);
        const Action y = a2.chooseAction(b2, c2);
        if (!sameAction(x, y)) return false;
        ApplyOutcome o1 = x.isSpawn ? applyAction(b1, c1, x, RankVal::Nine, suitsOf(me)[0]) : applyAction(b1, c1, x);
        ApplyOutcome o2 = y.isSpawn ? applyAction(b2, c2, y, RankVal::Nine, suitsOf(me)[0]) : applyAction(b2, c2, y);
        assert(o1.turnEnded == o2.turnEnded);
        if (o1.turnEnded) break;
    }
    return true;
}

void testFairnessReleaseOptions() {
    int aceImbalance, withReveals, hiddenStacks, fewCards, movedHidden;
    const auto positions = collectFairPositions(aceImbalance, withReveals, hiddenStacks, fewCards, movedHidden);
    // The positions must reach the code paths the options gate on.
    assert(positions.size() >= 30);
    assert(aceImbalance > 0 && withReveals > 0 && hiddenStacks > 0 && fewCards > 0 && movedHidden > 0);

    const std::string B = ",worlds=6,quickWorlds=3,beam1=6,beam2=8,final=8";
    const std::string KL = ",klCands=4,klOppCands=3,klOppBeam=3,klViews=3,klIters=40,klWorlds=4";
    const std::string V2 = "hiddenAceTarget=1,loneAce=60,aceGuard=15,prior=1";
    const std::string V13 = V2 + ",aceJoker=150,aceGuard=60,loneAce=150,kl=1,hunt=1000,huntFlee=1,endCards=8,klOppLook=1";
    const std::string V16 = V13 + ",atkExpose=1,selfRead=0.5,atkFix=1,klOppPartial=1,quickWorlds=8";
    struct Opt { const char* name; std::string opts; bool required; };
    const std::vector<Opt> configs = {
        {"v2", V2 + B, true},
        {"v13", V13 + B + KL, true},
        {"v13 kl=2", V13 + B + KL + ",kl=2", true},
        {"v13 + suspicion/pressure/draw terms", V13 + B + KL +
             ",suspicion=1,pressOwn=0.3,pressOpp=0.3,drawPressure=60,drawPressureAhead=60,contempt=-50,huntBare=300", true},
        {"v2 + reply + deep", V2 + B + ",reply=1,replyCandidates=3,replyBeam=3,deep=1,deepCands=3,deepReplies=2,deepBeam=3,deepWorlds=2", true},
        {"v2 + learned eval", V2 + B + ",eval=1", true},
        {"v16", V16 + B + KL, true},
        {"v16 + deep=1", V16 + B + KL + ",deep=1,deepCands=3,deepReplies=2,deepBeam=3,deepWorlds=2", true},
    {"v16 + v17 candidates", V16 + B + KL +
             ",klReply=2,klReplyWorlds=3,klReplyPool=8,ownPartial=1,threatNext=0.5,threatNextSym=1,klDeep=1,priorMix=0.5,jokerRead=0.5", true},
    };

    int checks = 0, differing = 0;
    std::vector<Board> permuted;
    for (size_t i = 0; i < positions.size(); i++) {
        std::mt19937 rng(static_cast<uint32_t>(4242 + i));
        const FairPosition& p = positions[i];
        Board other = permuteHiddenFull(p.board, otherFaction(p.ctx.mover), rng);
        if (boardSignature(other) != boardSignature(p.board)) differing++;
        // The information set itself must be identical: obfuscation removes every private fact.
        assert(boardSignature(obfuscate(other, p.ctx.mover)) == boardSignature(obfuscate(p.board, p.ctx.mover)));
        permuted.push_back(other);
    }
    assert(differing > 0);

    for (const auto& o : configs) {
        AlgoConfig cfg;
        std::string err;
        if (!parseAlgoConfig(o.opts, cfg, &err)) {
            assert(!o.required); // every listed config is required since algo-v16 (PLAN_V9 Gate 0b)
            std::cout << "  [skip] fairness '" << o.name << "': not in this build (" << err << ")\n";
            continue;
        }
        int n = 0;
        for (size_t i = 0; i < positions.size(); i++) {
            const bool same = sameTurn(cfg, 1000 + i, positions[i], positions[i].board, permuted[i]);
            if (!same) std::cerr << "fairness FAILED: '" << o.name << "' position " << i << "\n";
            assert(same);
            n++;
        }
        checks += n;
        std::cout << "  [ok] fairness '" << o.name << "': " << n << " turns identical\n";
    }

    // Every fair algo entry of the gauntlet (tools/gauntlet.tsv, PLAN_V9 1.5) gets the same check, at its own
    // search settings plus the reduced budget. Entries with cheat=1 are the declared cheaters and are skipped.
    {
        std::ifstream g("tools/gauntlet.tsv");
        if (!g) {
            std::cout << "  [skip] gauntlet fairness: tools/gauntlet.tsv not found (run from the tree root)\n";
        } else {
            std::string line;
            int rows = 0;
            while (std::getline(g, line)) {
                if (line.empty() || line[0] == '#') continue;
                const size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
                if (t1 == std::string::npos) continue;
                const std::string name = line.substr(0, t1);
                const std::string spec = line.substr(t1 + 1, t2 == std::string::npos ? std::string::npos : t2 - t1 - 1);
                if (spec.rfind("algo:", 0) != 0) continue;
                AlgoConfig cfg;
                std::string err;
                const bool ok = parseAlgoConfig(spec.substr(5) + B + KL, cfg, &err);
                if (!ok) std::cerr << "gauntlet entry '" << name << "': " << err << "\n";
                assert(ok);
                if (cfg.cheat) continue;
                for (size_t i = 0; i < positions.size(); i++) {
                    const bool same = sameTurn(cfg, 1000 + i, positions[i], positions[i].board, permuted[i]);
                    if (!same) std::cerr << "fairness FAILED: gauntlet '" << name << "' position " << i << "\n";
                    assert(same);
                }
                checks += static_cast<int>(positions.size());
                rows++;
                std::cout << "  [ok] fairness gauntlet '" << name << "': " << positions.size() << " turns identical\n";
            }
            assert(rows > 0);
        }
    }

    // Canary: a bot that reads the hidden cards must be caught by the same check.
    {
        AlgoConfig cheat;
        assert(parseAlgoConfig(V13 + B + KL + ",cheat=1", cheat));
        int caught = 0;
        for (size_t i = 0; i < positions.size(); i++)
            if (!sameTurn(cheat, 1000 + i, positions[i], positions[i].board, permuted[i])) caught++;
        assert(caught > 0);
        std::cout << "  [ok] canary: cheat=1 changed its turn in " << caught << " of " << positions.size() << " positions\n";
    }
    std::cout << "[ok] fairness with release options: " << checks << " turns over " << positions.size()
              << " replayed positions (" << differing << " with a real permutation; coverage: " << aceImbalance
              << " ace-imbalanced, " << withReveals << " with reveals, " << hiddenStacks << " with hidden stacks, "
              << fewCards << " with <= 8 own cards, " << movedHidden << " with moved hidden cards)\n";
}

// PLAN_V9 1.4: the ace-safety oracle. On the TRUE world, every recorded ace loss (own combat or the next reply) must
// be found for the turn that was played; sampled worlds give a risk in [0, 1].
void testAceOracle() {
    int positions = 0, ownLosses = 0, replyLosses = 0;
    for (uint64_t g = 0; g < 6 && positions < 12; g++) {
        std::mt19937 driver(static_cast<uint32_t>(77 + g * 131));
        const auto& roster = defaultPersonalityRoster();
        auto red = makeAlgoActor(Faction::Red, "worlds=4,quickWorlds=2,beam1=6,beam2=8,final=8,threatOwn=1.2", 40 + g);
        BaselineActor black(Faction::Black, roster[g % roster.size()], 90 + g);
        std::vector<TrainingExample> unused;
        GameRecord rec;
        playGame(*red, black, driver, unused, 600, nullptr, nullptr, nullptr, &rec);
        for (Faction side : {Faction::Red, Faction::Black}) {
            std::string err;
            for (const SuitePosition& p : aceLossPositions(rec, side, &err)) {
                Board truth;
                TurnContext ctx;
                std::vector<CombatEvent> hist;
                assert(positionAt(p.rec, p.ply, truth, ctx, hist));
                const AceRisk exact = aceRisk(p, p.played, 1, 0, &truth);
                if (exact.ownLoss + exact.replyLoss == 0)
                    std::cerr << "oracle missed a recorded loss: game " << g << " ply " << p.ply << " " << describeTurn(p.played) << "\n";
                assert(exact.ownLoss + exact.replyLoss == 1);
                assert((exact.ownLoss == 1) == (p.lostOwn > 0)); // own-combat loss iff the record says so
                const AceRisk sampled = aceRisk(p, p.played, 8, 5 + g);
                assert(sampled.worlds == 8 && sampled.frac() >= 0.0 && sampled.frac() <= 1.0);
                positions++;
                ownLosses += p.lostOwn > 0;
                replyLosses += p.lostOwn == 0;
            }
        }
    }
    assert(positions > 0);
    std::cout << "[ok] ace oracle: all " << positions << " recorded ace losses found on the true world (" << ownLosses
              << " in own combat, " << replyLosses << " to the next reply)\n";
}

// PLAN_V9 1.5: priorPath. The file format round-trips exactly, a file holding the compiled-in table plays exactly like
// prior=1, and bad files are refused.
void testPriorFile() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "checards_prior_test";
    fs::create_directories(dir);
    const std::string path = (dir / "default.txt").string();
    assert(savePriorTable(path, defaultFittedPrior(), "test"));
    PriorTable back{};
    std::string err;
    assert(loadPriorTable(path, back, &err));
    assert(back == defaultFittedPrior());

    AlgoConfig fromFile, builtIn;
    assert(parseAlgoConfig("worlds=4,quickWorlds=2,beam1=6,beam2=8,final=8,priorPath=" + path, fromFile, &err));
    assert(parseAlgoConfig("worlds=4,quickWorlds=2,beam1=6,beam2=8,final=8,prior=1", builtIn, &err));
    assert(fromFile.prior == 1);
    for (uint64_t seed = 1; seed <= 2; seed++) {
        std::string sig[2];
        for (int k = 0; k < 2; k++) {
            std::mt19937 driver(static_cast<uint32_t>(seed));
            AlgoActor red(Faction::Red, k == 0 ? fromFile : builtIn, seed);
            BaselineActor black(Faction::Black, defaultPersonalityRoster()[0], seed + 7);
            std::vector<TrainingExample> unused;
            Board fin;
            playGame(red, black, driver, unused, 300, nullptr, nullptr, &fin, nullptr);
            sig[k] = boardSignature(fin);
        }
        assert(sig[0] == sig[1]);
    }

    const std::string bad = (dir / "bad.txt").string();
    { std::ofstream o(bad); o << "1 2 3\n"; }
    assert(!parseAlgoConfig("priorPath=" + bad, fromFile, &err));
    assert(!parseAlgoConfig("priorPath=" + (dir / "missing.txt").string(), fromFile, &err));
    std::cout << "[ok] priorPath: the table file round-trips, plays exactly like prior=1, bad files are refused\n";
}

void testDeterminismAndLegality() {
    // Same seed -> same game, and every game finishes with legal play against two different opponents.
    for (uint64_t seed = 1; seed <= 4; seed++) {
        EndCondition ends[2];
        std::string sigs[2];
        for (int rep = 0; rep < 2; rep++) {
            std::mt19937 driver(static_cast<uint32_t>(seed));
            auto red = makeAlgoActor(Faction::Red, "worlds=4,quickWorlds=2,beam1=6,beam2=8,final=8", seed);
            auto black = makeAlgoActor(Faction::Black, "worlds=4,quickWorlds=2,beam1=6,beam2=8,final=8,reply=1,replyCandidates=2,replyBeam=3", seed + 9);
            std::vector<TrainingExample> unused;
            GameRecord rec;
            Board final;
            ends[rep] = playGame(*red, *black, driver, unused, 400, nullptr, nullptr, &final, &rec);
            std::string err;
            bool ok = replayGameRecord(rec, nullptr, &err); // replay also proves every move was legal
            if (!ok) std::cerr << err << "\n";
            assert(ok);
            sigs[rep] = boardSignature(final);
        }
        assert(ends[0] == ends[1] && sigs[0] == sigs[1]);
    }
    std::cout << "[ok] algo-vs-algo games are deterministic per seed and replay as legal\n";
}

void testArenaExportPlumbing() {
    PlayerSpec a, b;
    a.id = "algo";
    a.algo = "worlds=4,quickWorlds=2,beam1=4,beam2=6,final=6";
    b.id = "bot:positional";
    b.personality = defaultPersonalityRoster()[0];
    MatchConfig mc;
    mc.workers = 2;
    mc.maxPlies = 600;
    mc.keepRecords = true;
    auto games = playMatchGames(a, b, 11, 0, 4, mc);
    for (const auto& g : games) {
        assert(!g.discarded && g.record);
        std::string err;
        assert(replayGameRecord(*g.record, nullptr, &err));
        assert(g.record->end == g.end);
    }
    // A TS player whose bridge cannot start is DISCARDED, never scored.
    PlayerSpec ts;
    ts.id = "ts";
    ts.ts = true;
    ts.tsConfig.nodePath = "definitely-not-a-node-binary";
    ts.tsConfig.bundlePath = "missing.mjs";
    ts.tsConfig.startTimeoutMs = 2000;
    auto bad = playMatchGames(a, ts, 12, 0, 2, mc);
    for (const auto& g : bad) assert(g.discarded && !g.discardReason.empty());
    MatchTally t;
    for (const auto& g : bad) t.add(g);
    assert(t.games == 0);
    std::cout << "[ok] arena keeps replayable records; a failed TS bridge discards the game instead of scoring it\n";
}

} // namespace

int main() {
    testOptions();
    testSetupLegal();
    testRecordRoundTrip();
    testFairness();
    testFairnessReleaseOptions();
    testPriorFile();
    testAceOracle();
    testDeterminismAndLegality();
    testArenaExportPlumbing();
    std::cout << "All algo-bot and game-record tests passed.\n";
    return 0;
}
