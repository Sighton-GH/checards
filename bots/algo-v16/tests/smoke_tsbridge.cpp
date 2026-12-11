// =============================================================================
// smoke_tsbridge.cpp — tests for the C++ <-> TypeScript-engine plumbing.
//
//   Part 1 (no Node needed): JSON reader/escaper, the fog-of-war guarantees of the position and event
//          serializers, imitation-target construction.
//   Part 2 (needs `node` on PATH; skipped with a notice otherwise): child-process I/O, then whole games and
//          harness runs against tests/mock_ts_bridge.mjs, a stand-in bridge that is STRICT about the protocol
//          (it rejects leaks of hidden cards, malformed logs, bad ordinals...) and can inject crashes.
//
// The REAL engine is covered by `make ts-check`, `ts_bridge/test/protocol_test.mjs` and
// `ts_bridge/test/wasm_conformance.mjs` (all slower, so not part of `make check`).
// =============================================================================
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include "checards/ts_actor.hpp"

using namespace checards;

static const char* kMockBridge = "tests/mock_ts_bridge.mjs";

static bool nodeAvailable() {
#ifdef _WIN32
    return std::system("node --version > NUL 2>&1") == 0;
#else
    return std::system("node --version > /dev/null 2>&1") == 0;
#endif
}

static void setEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

static json::Value parseOrDie(const std::string& s) {
    json::Value v;
    std::string err;
    if (!json::parse(s, v, &err)) { std::cerr << "unexpected parse failure: " << err << "\n  in: " << s.substr(0, 300) << "\n"; assert(false); }
    return v;
}

// ---------------------------------------------------------------------------------------------------------------
// Part 1
// ---------------------------------------------------------------------------------------------------------------
static void testJson() {
    auto v = parseOrDie("{\"a\":1,\"b\":[true,null,\"x\\n\\u00e9\\ud83d\\ude00\"],\"c\":{\"d\":-2.5e1},\"e\":\"\"}");
    assert(v.getInt("a") == 1);
    assert(v.find("b")->size() == 3 && (*v.find("b"))[0].asBool() && (*v.find("b"))[1].isNull());
    assert((*v.find("b"))[2].asString() == "x\n\xC3\xA9\xF0\x9F\x98\x80" && "\\u escapes and surrogate pairs decode to UTF-8");
    assert(v.find("c")->getNumber("d") == -25.0);
    assert(v.find("e")->asString().empty());
    assert(!v.has("zzz") && v.getInt("zzz", 7) == 7 && v.getString("zzz", "dflt") == "dflt");

    const char* bad[] = {"{\"a\":}", "{\"a\":1} trailing", "\"unterminated", "[1,2,", "nul", "\"\\q\"", "{\"a\" 1}", "", "{\"a\":1,}", "\"\\ud83d\"", "[1 2]"};
    for (const char* b : bad) {
        json::Value out;
        std::string err;
        assert(!json::parse(b, out, &err) && !err.empty() && "malformed JSON must be rejected with a message");
    }
    std::string deep(100, '[');
    deep += std::string(100, ']');
    json::Value dv;
    assert(!json::parse(deep, dv) && "absurd nesting is rejected");

    std::string nasty = std::string("q\"uote\\ back\nline\ttab") + '\x01' + "ctl";
    std::string esc = json::escape(nasty);
    assert(parseOrDie(esc).asString() == nasty && "escape() round-trips through parse()");
    std::cout << "[ok] JSON: parse, strict error handling, escape round-trip\n";
}

static Board makeFogBoard() {
    using namespace RankVal;
    Board b;
    b.grid[3][3].push(Card(King, SuitVal::Diamonds, Faction::Red, true));
    b.grid[3][3].push(Card(Nine, SuitVal::Hearts, Faction::Red, true)); // a stack: ordinals 0 and 1
    b.grid[0][1].push(Card(Queen, SuitVal::Diamonds, Faction::Red, true));
    b.grid[2][4].push(Card(Joker, SuitVal::JokerSuit, Faction::Black, true));  // HIDDEN
    b.grid[5][4].push(Card(Ace, SuitVal::Clubs, Faction::Black, true));        // HIDDEN
    b.grid[5][5].push(Card(Ace, SuitVal::Spades, Faction::Black, true));       // HIDDEN, same square later
    Card shown(Ten, SuitVal::Spades, Faction::Black, true);
    shown.revealed = true;
    b.grid[6][6].push(shown); // revealed in an earlier fight
    b.drawPileSize[0] = 6;
    b.drawPileSize[1] = 5;
    b.currentTurnNumber = 7;
    b.inactivityPlies = 3;
    b.recomputeAcesAlive();
    return b;
}

static void testStateSerialization() {
    Board b = makeFogBoard();
    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);
    auto legal = generateLegalActions(b, ctx);
    std::string js = tsStateJson(b, ctx, Faction::Red, legal);
    json::Value v = parseOrDie(js);

    // --- fog of war: nothing about hidden enemy cards may appear anywhere in the text ---
    for (const char* secret : {"Jkr", "\"AC\"", "\"AS\"", "\"rank\":0", "\"rank\":1,"}) {
        assert(js.find(secret) == std::string::npos && "hidden enemy identity leaked into the state JSON");
    }
    const json::Value& board = *v.find("board");
    assert(board.size() == 49);
    auto tile = [&](int x, int y) -> const json::Value& { return board[static_cast<size_t>(x * 7 + y)]; };
    const json::Value& hidden = tile(2, 4);
    assert(hidden.size() == 1 && hidden[0].getInt("owner") == 1 && hidden[0].getInt("revealed") == 0);
    assert(!hidden[0].has("name") && !hidden[0].has("rank") && !hidden[0].has("suit"));
    const json::Value& shown = tile(6, 6);
    assert(shown[0].getString("name") == "10S" && shown[0].getInt("revealed") == 1 && "revealed enemy cards ARE identified");
    const json::Value& stack = tile(3, 3);
    assert(stack.size() == 2 && stack[0].getString("name") == "KD" && stack[1].getString("name") == "9H" && "own cards identified, stack order kept");
    assert(stack[0].getInt("rank") == 13 && stack[0].getInt("suit") == 1);

    // --- scalar fields ---
    assert(v.getString("phase") == "play" && v.getInt("human") == 0 && v.getInt("mover") == 0);
    assert(v.getInt("movesRemaining") == 3 && v.getInt("turn") == 7 && v.getInt("inactivity") == 3);
    assert((*v.find("draw"))[0].asInt() == 6 && (*v.find("draw"))[1].asInt() == 5);

    // --- legal list: same length/order as the engine's, with the web app's field conventions ---
    const json::Value& jl = *v.find("legal");
    assert(jl.size() == legal.size());
    bool sawSpawn = false, sawOrd1 = false;
    for (size_t i = 0; i < legal.size(); i++) {
        const Action& a = legal[i];
        const json::Value& j = jl[i];
        assert(j.getInt("spawn") == (a.isSpawn ? 1 : 0));
        assert((*j.find("from"))[0].asInt() == a.from.x && (*j.find("from"))[1].asInt() == a.from.y);
        assert((*j.find("to"))[0].asInt() == a.to.x && (*j.find("to"))[1].asInt() == a.to.y);
        if (a.isSpawn) {
            sawSpawn = true;
            assert(j.getString("card").empty() && j.getInt("ord") == 0 && "spawn: empty card name, ord 0");
            assert(a.to.y == 0 && "Red spawns on its home row");
        } else {
            const Tile& t = b.at(a.from);
            int ord = j.getInt("ord");
            assert(ord >= 0 && ord < t.count && t.cards[ord].rank == a.cardRank && t.cards[ord].suit == a.cardSuit && "ord indexes the moving card within its square");
            assert(j.getString("card") == tsCardName(a.cardRank, a.cardSuit));
            if (ord == 1) sawOrd1 = true;
        }
    }
    assert(sawSpawn && sawOrd1);

    // --- the OTHER viewer sees the mirror image: Red's hidden... nothing of Red's unrevealed cards, Black's own cards identified ---
    TurnContext bctx;
    bctx.resetForNewTurn(Faction::Black);
    std::string jb = tsStateJson(b, bctx, Faction::Black, generateLegalActions(b, bctx));
    assert(jb.find("\"KD\"") == std::string::npos && jb.find("\"QD\"") == std::string::npos && jb.find("\"9H\"") == std::string::npos);
    assert(jb.find("\"AC\"") != std::string::npos && jb.find("\"AS\"") != std::string::npos && jb.find("\"Jkr*\"") != std::string::npos);
    std::cout << "[ok] state JSON: fog of war (both viewers), stack order, ordinals, spawn encoding, counters, legal-list parity\n";
}

static void testEventSerialization() {
    using namespace RankVal;
    // A real fight: Red's King attacks Black's lone Nine.
    Board b;
    b.grid[3][3].push(Card(King, SuitVal::Diamonds, Faction::Red, true));
    b.grid[3][4].push(Card(Nine, SuitVal::Clubs, Faction::Black, true));
    b.grid[0][0].push(Card(Ace, SuitVal::Diamonds, Faction::Red, true));
    b.grid[0][6].push(Card(Ace, SuitVal::Clubs, Faction::Black, true));
    b.recomputeAcesAlive();
    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);
    Action atk;
    for (auto& a : generateLegalActions(b, ctx))
        if (!a.isSpawn && a.from == Coordinate{3, 3} && a.to == Coordinate{3, 4}) atk = a;
    applyAction(b, ctx, atk);
    ctx.movesRemaining = 0;
    auto events = resolveAllCombats(b, Faction::Red);
    assert(events.size() == 1);

    std::string own = tsActEventJson(atk, Faction::Red, Faction::Red, b, &events);
    std::string theirs = tsActEventJson(atk, Faction::Red, Faction::Black, b, &events);
    json::Value vo = parseOrDie(own), vt = parseOrDie(theirs);
    assert(vo.getString("ev") == "act" && vo.getInt("mover") == 0 && !vo.getBool("spawn"));
    assert(vo.getString("card") == "KD" && "the viewer's own move names its card");
    assert(vt.getString("card").empty() && "...but the OPPONENT's move does not name it (only the combat record, which is public, does)");
    const json::Value& c = (*vo.find("combat"))[0];
    assert((*c.find("at"))[0].asInt() == 3 && (*c.find("at"))[1].asInt() == 4);
    assert(c.getInt("attacker") == 0 && c.getInt("attackerDied") == 0 && c.getInt("defenderDied") == 1);
    assert((*c.find("att"))[0].asString() == "KD" && (*c.find("def"))[0].asString() == "9C");
    // Combat names are public: the opponent's view carries them too.
    assert((*(*vt.find("combat"))[0].find("att"))[0].asString() == "KD");

    // No turn end -> empty combat list.
    std::string mid = tsActEventJson(atk, Faction::Red, Faction::Red, b, nullptr);
    assert(parseOrDie(mid).find("combat")->size() == 0);

    // An own spawn names the spawned card (read from the board); the opponent's view does not.
    Board sb;
    Action spawn;
    spawn.isSpawn = true;
    spawn.from = spawn.to = Coordinate{4, 0};
    sb.spawnCard(spawn.to, Jack, SuitVal::Hearts, Faction::Red);
    assert(parseOrDie(tsActEventJson(spawn, Faction::Red, Faction::Red, sb, nullptr)).getString("card") == "JH");
    assert(parseOrDie(tsActEventJson(spawn, Faction::Red, Faction::Black, sb, nullptr)).getString("card").empty());
    assert(parseOrDie(tsActEventJson(spawn, Faction::Red, Faction::Red, sb, nullptr)).getBool("spawn"));

    // setup_done: positions and owners, never identities.
    Board setup = makeFogBoard();
    std::string sd = tsSetupDoneEventJson(setup);
    json::Value vs = parseOrDie(sd);
    assert(vs.getString("ev") == "setup_done" && vs.find("squares")->size() == 7);
    assert(sd.find("name") == std::string::npos && sd.find("rank") == std::string::npos);
    std::cout << "[ok] event JSON: own/opponent card naming, combat records, spawn naming, setup_done carries no identities\n";
}

static void testImitationTargets() {
    using namespace RankVal;
    Board b;
    b.grid[3][3].push(Card(King, SuitVal::Diamonds, Faction::Red, true));
    b.grid[3][4].push(Card(Nine, SuitVal::Clubs, Faction::Black, true)); // an attack target
    b.grid[0][0].push(Card(Ace, SuitVal::Diamonds, Faction::Red, true));
    b.grid[0][6].push(Card(Ace, SuitVal::Clubs, Faction::Black, true));
    TurnContext ctx;
    ctx.resetForNewTurn(Faction::Red);
    auto legal = generateLegalActions(b, ctx);
    Action attack, quiet;
    for (auto& a : legal) {
        if (a.isSpawn) continue;
        if (a.from == Coordinate{3, 3} && a.to == Coordinate{3, 4}) attack = a;
        if (a.from == Coordinate{3, 3} && a.to == Coordinate{2, 3}) quiet = a;
    }
    auto sum = [](const std::array<float, kNumAtomicActions>& p) { double s = 0; for (float x : p) s += x; return s; };

    TrainingExample e1;
    TsEngineActor::buildImitationTargets(e1, b, Faction::Red, legal, attack, 0.10f);
    assert(std::abs(sum(e1.strategicPolicy) - 1.0) < 1e-5 && std::abs(sum(e1.tacticalPolicy) - 1.0) < 1e-5);
    assert(e1.strategicPolicy[static_cast<size_t>(attack.atomicIndex())] >= 0.90f && "the engine's choice keeps >= 1-eps of the mass");
    assert(e1.tacticalPolicy[static_cast<size_t>(attack.atomicIndex())] > 0.99f && "only one forcing move exists, so it takes the whole tactical target");
    assert(e1.gateTarget > 0.9f && "an attack chosen -> the gate (forcing share) is high");

    TrainingExample e2;
    TsEngineActor::buildImitationTargets(e2, b, Faction::Red, legal, quiet, 0.10f);
    assert(std::abs(sum(e2.strategicPolicy) - 1.0) < 1e-5);
    assert(e2.strategicPolicy[static_cast<size_t>(quiet.atomicIndex())] >= 0.90f);
    assert(e2.tacticalPolicy == e2.strategicPolicy && "no forcing move chosen: tactical falls back to the full policy (search.cpp's convention)");
    assert(e2.gateTarget < 0.1f);
    for (size_t i = 0; i < e2.strategicPolicy.size(); i++) {
        if (e2.strategicPolicy[i] > 0.f) {
            bool isLegalIdx = false;
            for (auto& a : legal) if (static_cast<size_t>(a.atomicIndex()) == i) isLegalIdx = true;
            assert(isLegalIdx && "no probability on illegal moves");
        }
    }
    TrainingExample e3;
    TsEngineActor::buildImitationTargets(e3, b, Faction::Red, legal, quiet, 0.0f);
    assert(std::abs(e3.strategicPolicy[static_cast<size_t>(quiet.atomicIndex())] - 1.0f) < 1e-6f && "smoothing 0 = hard one-hot");
    std::cout << "[ok] imitation targets: normalized, legal-only, smoothed, tactical/gate follow search.cpp's conventions\n";
}

// A stand-in "expert" for the learning test: wraps a baseline bot and records, for every decision it makes, the
// position and its choice as an imitation example — exactly the data TsEngineActor records for the real engine.
namespace {
class ExpertRecorder : public GameActor {
public:
    BaselineActor inner;
    BeliefState belief;
    Action last{};
    ExpertRecorder(Faction f, Personality p, uint64_t seed) : inner(f, std::move(p), seed) { belief.resetForNewGame(); }
    Faction faction() const override { return inner.faction(); }
    void performSetup(Board& b) override { inner.performSetup(b); belief.resetForNewGame(); }
    Action chooseAction(const Board& b, const TurnContext& c) override { return last = inner.chooseAction(b, c); }
    void observe(const Action& a, bool attack, Faction mover, const Board& after, const TurnContext& ctx,
                 const std::vector<CombatEvent>* ev) override {
        inner.observe(a, attack, mover, after, ctx, ev);
        if (ev) for (const auto& e : *ev) { for (const auto& c : e.attackerCards) belief.onReveal(c.rank, c.suit, c.owner);
                                             for (const auto& c : e.defenderCards) belief.onReveal(c.rank, c.suit, c.owner); }
    }
    bool wantsTrainingData() const override { return true; }
    void recordDecision(std::vector<TrainingExample>& out, const Board& b, const TurnContext& ctx) override {
        TrainingExample ex;
        ex.perspective = faction();
        ex.sparse = fullPieceSquareFeatures(b, faction(), belief, false);
        ex.global = globalFeatures(b, faction(), ctx.movesRemaining, ctx.mover, belief, false);
        TsEngineActor::buildImitationTargets(ex, b, faction(), generateLegalActions(b, ctx), last, 0.10f);
        fillAuxiliaryTargets(ex, b, faction());
        out.push_back(std::move(ex));
    }
};
} // namespace

// The imitation pipeline end to end, without Node: positions + an expert's choices -> targets -> the real training
// step -> the held-out-style agreement metric. If any link were broken (targets pointing at the wrong index, gate/
// tactical wiring, metric restricted to the wrong set) the network could not learn to pick the expert's moves.
static void testImitationLearns() {
    std::mt19937 rng(4242);
    ExpertRecorder red(Faction::Red, defaultPersonalityRoster()[0], 11), black(Faction::Black, defaultPersonalityRoster()[1], 12);
    std::vector<TrainingExample> ex;
    playGame(red, black, rng, ex, 160);
    assert(ex.size() >= 40 && "need enough positions to make the test meaningful");
    if (ex.size() > 90) ex.resize(90);

    // The harness backfills real game outcomes before anything is trained on. Do the equivalent here: an all-zero WDL
    // target is not a distribution, and the softmax-cross-entropy shortcut gradient (p - t) then drifts without bound
    // and drags the shared trunk with it — exactly the kind of divergence this test would otherwise "discover".
    for (auto& e : ex) e.wdlTarget = {0.f, 1.f, 0.f};

    std::mt19937 netRng(31337);
    Network net(netRng);
    ImitationAgreement before = measureImitationAgreement(net, ex);
    assert(before.positions > 30);
    assert(before.meanChance > 0.0 && before.meanChance < 0.5);
    assert(before.top1Rate() < 0.35 && "an untrained network should be near chance");

    for (int step = 0; step < 120; step++) {
        for (const auto& e : ex) {
            Network::Targets t;
            t.wdl = e.wdlTarget;
            t.tacticalPolicy = e.tacticalPolicy;
            t.strategicPolicy = e.strategicPolicy;
            t.gate = e.gateTarget;
            t.material = e.materialTarget;
            t.territory = e.territoryTarget;
            t.phase = e.phaseTarget;
            net.accumulateGradients(e.sparse, e.global, t, Network::LossWeights(), nullptr);
        }
        net.applyGradients(1e-3f, static_cast<int>(ex.size()));
    }
    ImitationAgreement after = measureImitationAgreement(net, ex);
    std::cout << "      agreement with the expert's move: " << 100.0 * before.top1Rate() << "% -> " << 100.0 * after.top1Rate()
              << "%  (probability on it " << 100.0 * before.meanProbOnExpert << "% -> " << 100.0 * after.meanProbOnExpert
              << "%; chance ~" << 100.0 * before.meanChance << "%)\n";
    std::cout << std::flush;
    assert(after.top1Rate() > 0.85 && after.top1Rate() > before.top1Rate() + 0.50 && "the network must learn to pick the expert's moves");
    assert(after.meanProbOnExpert > 0.5 && after.meanProbOnExpert > 10.0 * before.meanProbOnExpert);
    std::cout << "[ok] imitation learns: expert decisions -> targets -> training step -> agreement metric rises far above chance\n";
}

// ---------------------------------------------------------------------------------------------------------------
// Part 2 (needs node)
// ---------------------------------------------------------------------------------------------------------------
static void testChildProcess() {
    ChildProcess p;
    std::string err, line;
    assert(!p.start({"definitely-not-a-real-program-xyz"}, &err) && !err.empty() && "starting a missing program reports an error");

    assert(p.start({"node", "-e", "process.stdin.on('data',d=>process.stdout.write(d))"}, &err));
    assert(p.writeLine("hello bridge"));
    assert(p.readLine(line, 15000) == ChildProcess::ReadStatus::Line && line == "hello bridge");
    assert(p.writeLine("second"));
    assert(p.readLine(line, 15000) == ChildProcess::ReadStatus::Line && line == "second");
    auto t0 = std::chrono::steady_clock::now();
    assert(p.readLine(line, 200) == ChildProcess::ReadStatus::Timeout && "no data -> Timeout, not a hang");
    auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    assert(waited >= 150 && waited < 3000);
    p.terminate();
    assert(!p.running());

    assert(p.start({"node", "-e", "process.stdout.write('partial line without newline')"}, &err));
    assert(p.readLine(line, 15000) == ChildProcess::ReadStatus::Eof && "child exits -> Eof");
    p.terminate();

    // Two children at once must not share pipes (CLOEXEC): the first child's EOF still arrives after the second started.
    ChildProcess a, b;
    assert(a.start({"node", "-e", "process.stdin.on('end',()=>process.exit(0)); process.stdin.resume()"}, &err));
    assert(b.start({"node", "-e", "process.stdin.resume()"}, &err));
    a.terminate();
    assert(!a.running());
    b.terminate();
    std::cout << "[ok] ChildProcess: echo, timeout, EOF, missing program, independent pipes\n";
}

static TsBridgeConfig mockConfig() {
    TsBridgeConfig bc;
    bc.bundlePath = kMockBridge;
    bc.startTimeoutMs = 30000;
    bc.callTimeoutMs = 30000;
    return bc;
}

static void testActorGamesAgainstMock() {
    std::mt19937 rng(2024);
    std::string err;
    TsBridge bridge(mockConfig());
    assert(bridge.start(&err) && "mock bridge starts");
    assert(bridge.info.find("protocol 1") != std::string::npos);

    // TS as Red, then as Black, each against a baseline bot. The mock aborts the run (-> TsBridgeError) on ANY protocol violation.
    int combatsSeen = 0, spawnsSeen = 0, revealedSeen = 0;
    for (int side = 0; side < 2; side++) {
        Faction tsF = side == 0 ? Faction::Red : Faction::Black;
        TsActorOptions to;
        TsEngineActor ts(tsF, &bridge, to, rng());
        BaselineActor opp(otherFaction(tsF), defaultPersonalityRoster()[side], rng());
        std::vector<TrainingExample> ex;
        EndCondition end;
        try {
            end = tsF == Faction::Red ? playGame(ts, opp, rng, ex, 700) : playGame(opp, ts, rng, ex, 700);
        } catch (const TsBridgeError& e) {
            std::cerr << "protocol failure vs mock (TS as " << (side == 0 ? "Red" : "Black") << "): " << e.what() << "\n";
            assert(false);
        }
        (void)end;
        json::Value st;
        assert(bridge.rawCommand("{\"cmd\":\"stats\"}", st, &err));
        assert(st.getInt("actsLogged") > 0 && st.getInt("ownActs") > 0);
        combatsSeen += st.getInt("combatsSeen");
        spawnsSeen += st.getInt("spawnsSeen");
        revealedSeen += st.getInt("revealedEnemySeen");
        assert(ts.decisions() > 0 && ts.setupFallbacks() == 0 && "engine formation accepted, decisions made");
        assert(ex.empty() && "a sparring partner that is not imitated records nothing");
    }

    assert(combatsSeen > 0 && spawnsSeen > 0 && revealedSeen > 0 && "the games must actually have exercised combat records, spawns and revealed cards");

    // TS vs TS needs TWO processes (the real engine has process-global state): both imitate -> examples for both perspectives.
    TsBridge bridge2(mockConfig());
    assert(bridge2.start(&err));
    TsActorOptions to;
    to.imitate = true;
    to.exploreProb = 0.15;
    TsEngineActor red(Faction::Red, &bridge, to, rng()), black(Faction::Black, &bridge2, to, rng());
    std::vector<TrainingExample> ex;
    try { playGame(red, black, rng, ex, 700); } catch (const TsBridgeError& e) { std::cerr << "TS-vs-TS protocol failure: " << e.what() << "\n"; assert(false); }
    assert(!ex.empty() && "imitation examples recorded");
    bool sawRed = false, sawBlack = false;
    for (auto& e : ex) {
        sawRed |= e.perspective == Faction::Red;
        sawBlack |= e.perspective == Faction::Black;
        double s = 0;
        for (float x : e.strategicPolicy) s += x;
        assert(std::abs(s - 1.0) < 1e-4 && "every recorded policy target is a distribution");
        assert(!e.sparse.empty());
    }
    assert(sawRed && sawBlack);
    assert(red.exploredMoves() + black.exploredMoves() > 0 && "exploration happened");
    assert(static_cast<int>(ex.size()) < red.decisions() + black.decisions() && "examples after an exploratory move are skipped for the rest of that turn");
    std::cout << "[ok] TsEngineActor vs the strict mock bridge: both colours, TS-vs-TS on two processes, imitation + exploration bookkeeping\n";
}

static void testFailureHandling() {
    std::mt19937 rng(7);
    std::string err;
    TsActorOptions to;

    // (1) the bridge process crashes mid-game -> TsBridgeError, process reported dead, restart works
    setEnv("MOCK_FAIL_AFTER", "4");
    TsBridge bridge(mockConfig());
    assert(bridge.start(&err));
    bool threw = false;
    try {
        TsEngineActor ts(Faction::Red, &bridge, to, rng());
        BaselineActor opp(Faction::Black, defaultPersonalityRoster()[0], rng());
        std::vector<TrainingExample> ex;
        playGame(ts, opp, rng, ex, 700);
    } catch (const TsBridgeError& e) { threw = true; assert(std::string(e.what()).find("TS engine decision failed") != std::string::npos); }
    assert(threw && "a crash must surface as TsBridgeError, never as silently different play");
    assert(!bridge.running());
    setEnv("MOCK_FAIL_AFTER", nullptr);
    assert(bridge.restart(&err) && bridge.running());

    // (2) the engine answers with an out-of-range index -> bridge-level error, process stays healthy
    setEnv("MOCK_BAD_INDEX", "1");
    TsBridge bridge2(mockConfig());
    assert(bridge2.start(&err));
    threw = false;
    try {
        TsEngineActor ts(Faction::Black, &bridge2, to, rng());
        BaselineActor opp(Faction::Red, defaultPersonalityRoster()[0], rng());
        std::vector<TrainingExample> ex;
        playGame(opp, ts, rng, ex, 700);
    } catch (const TsBridgeError&) { threw = true; }
    setEnv("MOCK_BAD_INDEX", nullptr);
    assert(threw);

    // (3) a missing bundle is diagnosed up front, with a fix in the message
    TsBridgeConfig missing;
    missing.bundlePath = "no/such/bundle.mjs";
    TsBridge nb(missing);
    assert(!nb.start(&err) && err.find("make ts-bridge") != std::string::npos);
    TsBridgeConfig nonode = mockConfig();
    nonode.nodePath = "definitely-not-node-xyz";
    TsBridge nn(nonode);
    assert(!nn.start(&err) && err.find("Node.js") != std::string::npos);
    std::cout << "[ok] failure handling: crash, bad index, missing bundle, missing node — all loud and recoverable\n";
}

static void testHarnessIntegration() {
    std::mt19937 netRng(99);
    Network net(netRng);
    SearchConfig scfg;
    scfg.numThreads = 1;
    scfg.baseTimeMs = 8;
    scfg.hardCapMs = 24;

    // learner-vs-TS games: scoreboard, data recorded, nothing recorded for the TS side unless asked
    {
        TrainingHarnessConfig hcfg;
        hcfg.tsOpponentFraction = 1.0;
        hcfg.baselineOpponentFraction = 0.0;
        hcfg.tsBridge = mockConfig();
        hcfg.checkpointEveryGames = 1000; // no training needed here
        hcfg.checkpointPath = "smoke_tsbridge_ckpt.bin";
        TrainingHarness h(&net, scfg, hcfg, 5);
        std::string err;
        assert(h.preflightTsBridge(&err));
        int callbacks = 0;
        h.runGames(2, [&](int, EndCondition, size_t) { callbacks++; assert(h.lastGameOpponent == "ts-engine"); });
        assert(h.tsStats.aborted == 0);
        assert(h.tsStats.games + h.discardedAbortedGames == 2);
        assert(h.tsStats.wins + h.tsStats.losses + h.tsStats.draws == h.tsStats.games);
        assert(callbacks == 2);
        if (h.gamesPlayed > 0) assert(!h.buffer.buffer.empty());
    }
    // a dead bridge: every TS game is discarded (not trained on), the run completes
    {
        TrainingHarnessConfig hcfg;
        hcfg.tsOpponentFraction = 1.0;
        hcfg.tsBridge.bundlePath = "no/such/bundle.mjs";
        hcfg.checkpointEveryGames = 1000;
        TrainingHarness h(&net, scfg, hcfg, 6);
        int warnings = 0;
        h.onWarning = [&](const std::string& m) { warnings++; assert(m.find("discarded") != std::string::npos); };
        std::string err;
        assert(!h.preflightTsBridge(&err) && !err.empty());
        h.runGames(3);
        assert(h.tsStats.aborted == 3 && h.gamesPlayed == 0 && h.buffer.buffer.empty() && warnings == 3);
    }
    // TS as teacher: imitation data is trained on and checkpointed
    {
        TrainingHarnessConfig hcfg;
        hcfg.tsBridge = mockConfig();
        hcfg.checkpointPath = "smoke_tsbridge_ckpt.bin";
        hcfg.batchSize = 16;
        TrainingHarness h(&net, scfg, hcfg, 8);
        TsTeacherConfig tc;
        tc.checkpointEveryGames = 1;
        tc.trainStepsPerCheckpoint = 3;
        tc.vsBaselineFraction = 0.5;
        tc.exploreProb = 0.1;
        h.runTsTeacherGames(2, tc);
        assert(h.tsStats.aborted == 0);
        assert(h.gamesPlayed + h.discardedAbortedGames == 2);
        if (h.gamesPlayed > 0) {
            assert(!h.buffer.buffer.empty() && !h.lossHistory.empty() && "imitation examples were trained on");
            for (const auto& ex : h.buffer.buffer) assert(ex.wdlTarget[0] + ex.wdlTarget[1] + ex.wdlTarget[2] > 0.99f && "outcome backfilled");
        }
    }
    std::remove("smoke_tsbridge_ckpt.bin");
    std::cout << "[ok] harness: learner-vs-TS scoreboard, dead bridge discards games, teacher mode trains on imitation data\n";
}

int main() {
    testJson();
    testStateSerialization();
    testEventSerialization();
    testImitationTargets();
    testImitationLearns();
    if (!nodeAvailable()) {
        std::cout << "\n[skipped] `node` not found on PATH: skipping the child-process and mock-bridge tests (install Node.js >= 18 to run them).\n";
    } else {
        testChildProcess();
        testActorGamesAgainstMock();
        testFailureHandling();
        testHarnessIntegration();
    }
    std::cout << "\nAll TS-bridge tests passed.\n";
    return 0;
}
