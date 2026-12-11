#pragma once
// =============================================================================
// algo_bot.hpp - the algorithmic (no network) Checards player.
//
// DESIGN (see checards-fir/PLAN_V7_DRAFT.md and ALGO_STATUS.md):
//   * WHOLE-TURN PLANNING. Combat only resolves when a turn ends, so nothing
//     new is learned between a player's own micro-moves. The bot plans all of
//     its remaining micro-moves at the first decision of a turn and then
//     executes the plan, replanning only if the plan stops being legal.
//   * ONE PLAN, MANY WORLDS. Candidate turns are generated on the bot's own
//     information set (its own cards are known, so its move legality never
//     depends on hidden identities) and every candidate is scored on the SAME
//     set of sampled worlds. The bot's own choice therefore never "fuses"
//     strategies across worlds the way per-world search does.
//   * INFORMATION-AWARE OPPONENT (reply mode). The opponent's reply in each
//     world is chosen from the OPPONENT's information: the bot's hidden cards
//     are resampled from the public belief about the bot's deck before the
//     opponent ranks its replies. The chosen reply is then scored against the
//     bot's true cards. A hidden ace is therefore safer than a revealed one for
//     a reason, not by a hand-set bonus alone.
//   * BUDGETS ARE COUNTS, NOT CLOCKS, so a (seed, position) always produces
//     the same decision and paired arenas stay reproducible.
//
// FAIRNESS: the actor obfuscates every board it is handed before using it,
// reads only combat events (public reveals) in observe(), and never reads the
// identity fields of an opponent's Action. tests/smoke_algo.cpp checks that
// the bot's decisions are invariant to the opponent's hidden identities.
// =============================================================================

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "checards/action.hpp"
#include "checards/belief.hpp"
#include "checards/board.hpp"
#include "checards/rules.hpp"
#include "checards/selfplay.hpp"

namespace checards {

// ---------------------------------------------------------------------------------------------------------------
// Behavioural belief prior (algo v2). Every hidden opponent card falls in one PUBLIC bucket:
//   0..5  an initial card that has never (publicly) moved: (row depth 0/1/2 from its owner's home) x (flank/centre)
//   6     an initial card that may have moved
//   7     a spawned card (never an ace)
// weight[rankPlane][bucket] multiplies the uniform prior when hidden identities are sampled. All ones = the
// historical uniform belief. `checards fit-prior` estimates the table from exported games.
// ---------------------------------------------------------------------------------------------------------------
constexpr int kPriorBuckets = 8;
using PriorTable = std::array<std::array<double, kPriorBuckets>, kNumRankPlanes>;
int priorBucket(const Card& c, int x, int y);
PriorTable uniformPrior();
PriorTable defaultFittedPrior();
PriorTable mixedPrior(const PriorTable& fitted, double m); // v16: ratios blended toward uniform by m
// PLAN_V9 1.5: the text format of `checards fit-prior --out`: kNumRankPlanes lines (Joker, Ace, 9, 10, J, Q, K) of
// kPriorBuckets numbers each; blank lines and lines starting with '#' are ignored.
bool loadPriorTable(const std::string& path, PriorTable& out, std::string* err = nullptr);
bool savePriorTable(const std::string& path, const PriorTable& t, const std::string& comment);
// Samples one world like determinize(), but the opponent's hidden identities are drawn with the prior weights.
Determinization determinizeWithPrior(const Board& obs, Faction perspective, const BeliefState& belief,
                                     std::mt19937& rng, const PriorTable& prior);

// v5 learned evaluation. Features are antisymmetric in `side` (swapping side negates every one), so a
// bias-free logistic model on them is a zero-sum outcome estimate. Index meanings: see algoFeatureNames().
constexpr int kAlgoFeatures = 26;
using AlgoFeatureVec = std::array<double, kAlgoFeatures>;

struct AlgoConfig {
    // --- search budget ---
    int worlds = 16;          // sampled worlds every final candidate is scored on
    int quickWorlds = 4;      // worlds used to rank partial turns inside the beam
    int beam1 = 16;           // partial turns kept after the first micro-move
    int beam2 = 24;           // partial turns kept after the second micro-move
    int endCards = 0;         // v10: with at most this many own cards on the board, the beams grow endBeam times
    int endBeam = 10;
    int finalCandidates = 24; // distinct complete turns scored on all worlds
    // --- opponent reply (v1) ---
    int reply = 0;            // 1 = search one opponent reply turn in every world
    int replyCandidates = 8;  // how many of our best candidates get the reply search
    int replyBeam = 6;        // opponent partial turns kept per micro-move
    int oppInfo = 1;          // 1 = opponent ranks replies on its OWN information (our hidden cards resampled)
    int oppViews = 2;         // samples of our hidden cards the opponent averages over (oppInfo=1)
    // --- setup ---
    int setup = 1;            // 0 = the benchmark ladder's random setup, 1 = formation book
    // --- evaluation weights (units: TS material / 100) ---
    std::array<double, kNumRankPlanes> rankValue = {155.0, 950.0, 14.2, 16.8, 19.8, 23.5, 27.0}; // Jkr A 9 10 J Q K
    double hiddenAce = 26.0, hiddenJoker = 28.0, hiddenCourt = 7.5; // value of a card the opponent cannot identify
    double revealedAce = 60.0;     // extra penalty for an own ace whose identity is public
    double pileFactor = 0.55;      // a draw-pile card is worth this fraction of an average on-board card
    double advance = 0.6;          // per row of advancement for a non-ace card
    double threatOpp = 0.85;       // weight on the opponent's best next-turn attack (opponent to move)
    double threatOwn = 0.45;       // weight on our best next-turn attack (we are to move)
    double threatNext = 0.0;       // v17: weight on the opponent's best next-turn attack when WE are to move (it may not be parryable)
    bool threatNextSym = false;    // ... and, with the opponent to move, our strike after its turn (symmetric eval)
    double hiddenTarget = 0.5;     // an attacker hits an all-hidden stack with this weight (it cannot see it)
    double winBonus = 4000.0;      // a capture that removes the defender's last ace
    // --- v1: ace safety (local TS games: 52 of 64 lost aces died hidden, alone, defending) ---
    double hiddenAceTarget = -1.0; // the OPPONENT finds a hidden stack holding one of our aces with this weight
                                   // (< 0 = same as hiddenTarget, the v0 behaviour)
    double loneAce = 0.0;          // penalty for an ace alone on its square (0 = off, v0 behaviour)
    double aceGuard = 0.0;         // bonus for an ace stacked with a Joker or a defence sum >= 20
    double aceJoker = 0.0;         // extra bonus for an ace stacked with its own Joker (immune to every non-ace attack)
    double aceTwin = 0.0;          // v12: penalty for both aces on one square (two enemy aces kill even a Joker stack,
                                   // one enemy ace kills it without a Joker: either way the game in one combat)
    // v9: the opponent finds our hidden ace stacks in proportion to how ace-like they LOOK from public facts (back
    // rows, never moved, stacked - the TS engine's own belief heuristics). Replaces hiddenAceTarget when > 0:
    // factor = min(1, suspFloor + suspicion * P(ace here | public)).
    double suspicion = 0.0;
    double suspFloor = 0.15;
    // v10: ace hunt. While we have more aces, reward an ace + Joker stack ("hunter") close to an enemy ace:
    // their ace attacking it is a mutual kill (at worst a mutual draw), nothing else beats it, and its
    // ace alone can strike anything within 3 king steps. Value = hunt * 0.5^(max(0, d - 3)) for the nearest pair,
    // with d the king-move path length; huntBare scales the same for an ace stack without a Joker.
    double hunt = 0.0;
    double huntBare = 0.0;
    int huntFlee = 0;              // 1: d = the hunter's path length to the FARTHEST square their ace can flee to next
                                   // turn (a hunter on a central square covers every flight square: a forced win)
    // --- v2: behavioural belief prior ---
    int prior = 0;                 // 0 = uniform belief (v0), 1 = defaultFittedPrior()
    double priorMix = 1.0;         // v16: the fitted prior's likelihood ratios blended toward uniform: 1 + m * (ratio - 1)
    // PLAN_V9 1.5: a prior table read from a file written by `checards fit-prior --out` (e.g. fitted on one bot's own
    // games, for the movement-tell exploiter). Non-empty replaces the compiled-in table and implies prior=1.
    std::string priorPath;
    PriorTable priorFile{};        // filled by parseAlgoConfig when priorPath is set
    // --- v3: draw avoidance (local TS games: 30 of 40 v1/v2 games ended in inactivity draws) ---
    double contempt = 0.0;         // value of a drawn game for the evaluating side (negative = dislike draws)
    double drawPressure = 0.0;     // penalty * (inactivity / threshold)^2: pushes for combat before the draw
    // --- v4: convert a material lead (local TS games: 24 of 62 draws ended with the opponent one ace down) ---
    double drawPressureAhead = 0.0; // the same penalty, but ONLY while the evaluating side has more aces alive
    // --- hybrid: the network's value head as the planner's leaf evaluation (option `net=PATH`) ---
    std::string netPath;            // "" = off. The network is loaded once per path and shared read-only.
    double nnWeight = 0.0;          // 0 = hand-made evaluation only, 1 = network only, between = linear blend
    double nnScale = 1000.0;        // network value (win - loss, in [-1, 1]) -> evaluation units (an ace is 950)
    int nnPhase = 1;                // 1 = network scores only the final candidate turns (cheap), 2 = every partial too
    // --- v5: learned outcome evaluation (logistic regression on game results, Texel-style) ---
    int evalMode = 0;               // 0 = the hand evaluation above, 1 = learnedWeights . algoFeatures (logit * evalScale)
    double evalScale = 1000.0;      // one logit unit in evaluation units (a win is 1e6, a draw 0)
    std::string evalPath;           // optional weights file (one number per line); "" = the compiled-in fit
    AlgoFeatureVec evalW{};         // filled by parseAlgoConfig when evalMode = 1
    // --- v6: knowledge-limited subgame solving (KLUSS-style) over one turn of each side ---
    // Our candidate turns x opponent replies, in a game where the opponent does NOT know our hidden cards: chance
    // picks our cards (the true ones with weight klTrue, or one of klViews resamplings from the public belief about
    // us) and the opponent's cards (one of the sampled worlds). The opponent's reply depends only on what it can see
    // (its own cards + the public result of our turn); our turn depends only on our cards. Solved with CFR+, our
    // move is sampled from the averaged strategy at the true cards, purified to the klPurify most likely turns.
    int kl = 0;               // 1 = always, 2 = only while we have more aces alive
    int klCands = 10;         // our candidate turns (best of the beam)
    int klReply = 0;          // v14: that many of the KL candidates are instead the best turns by a one-reply
                              // lookahead (a safe turn the reply-blind beam ranks low still reaches the solver)
    int klReplyWorlds = 8;    // worlds used for that lookahead
    int klReplyPool = 64;     // how many complete turns (best by the beam) that lookahead ranks
    double selfRead = 0.0;    // v14: chance an opponent view of our cards puts our Joker on our ace stack (habit read)
    double atkExpose = 0.0;   // v14: an unguarded ace that wins an attack is charged for the retake it then faces
    bool atkFix = false;      // v15: atkExpose skips a capture that takes the last enemy ace, and a 20+ stack is
                              // not safe from it when an enemy ace can reach the square
    double jokerMix = 0.0;    // v14: chance per game of a decoy game (Joker set up and played away from the aces)
    bool guardJoker = true;   // a Joker on an ace's square counts as a guard (aceGuard)
    double jokerRead = 0.0;   // v14 exploiter: chance a sampled world puts the opponent's hidden Joker on its ace stack
    double ownPartial = 0.0;  // v17: >0 scores our own part-made turns with us still to move (no enemy threat yet) + this * our strike with the moves left
    int klDeep = 0;           // v17: KL leaves where the opponent still has a big strike get our best parrying turn
    double klDeepGate = 2000.0; // ... "big" = its best next-turn attack gain is at least this
    int klOppCands = 8;       // opponent replies per opponent information set
    int klOppBeam = 4;        // opponent partial turns kept per micro-move while generating replies
    double klOppLook = 0.0;   // v12: rank opponent partial turns + this weight * the strike their remaining moves allow
    bool klOppPartial = false; // v15: a part-made opponent reply is scored without our threat (its turn is not over)
    int klViews = 6;          // resamplings of our hidden cards (the opponent's uncertainty)
    double klTrue = 0.5;      // chance weight of our true cards (1 = the opponent sees everything)
    int klIters = 300;        // CFR+ iterations
    int klPurify = 3;         // play one of the klPurify most likely turns (1 = always the best)
    double klMinProb = 0.05;  // ignore turns below this share of the most likely one when purifying
    int klWorlds = 12;        // opponent worlds used by the solver (<= worlds)
    // --- v7: deeper whole-turn lookahead in every sampled world: our turn, the opponent's best replies, our best
    // follow-up turn (min over replies of max over follow-ups). Applied to the deepCands best candidates. ---
    int deep = 0;
    int deepCands = 8;        // our candidates that get the lookahead
    int deepReplies = 4;      // opponent replies considered (its own ranking)
    int deepBeam = 4;         // partial turns kept per micro-move inside the lookahead
    int deepWorlds = 4;       // worlds used for the lookahead (<= worlds)
    // --- v8: multi-turn pressure: the best attack each side could assemble in 2..pressTurns turns if left alone,
    // discounted by pressGamma per extra turn (pushes the planner to approach and to keep its distance) ---
    double pressOwn = 0.0;    // weight on our pressure (0 = off)
    double pressOpp = 0.0;    // weight on the opponent's pressure
    int pressTurns = 3;
    double pressGamma = 0.6;
    // --- exploiter panel: a CHEATING player that sees the opponent's hidden cards (evaluation only) ---
    int cheat = 0;
};

void algoFeatures(const Board& b, Faction side, Faction toMove, AlgoFeatureVec& out);
const char* const* algoFeatureNames();
AlgoFeatureVec defaultLearnedWeights();
bool loadLearnedWeights(const std::string& path, AlgoFeatureVec& out);

// "key=value,key=value"; unknown keys are an error. "" or "default" = defaults. Examples:
//   "reply=1"   "worlds=24,reply=1,oppInfo=0"   "threatOpp=1.0,hiddenTarget=0.4"
bool parseAlgoConfig(const std::string& options, AlgoConfig& out, std::string* err = nullptr);
std::string describeAlgoConfig(const AlgoConfig& c);

// Static evaluation of a CONCRETE board (combat already resolved) from `side`'s point of view, with
// `toMove` about to take a full turn. Exposed for tests and tuning.
double algoEvaluate(const Board& b, Faction side, Faction toMove, const AlgoConfig& c);
// The best material swing `attacker` can force on its next full turn (3 move points), >= 0. `attackerIsOpponent`:
// the attacker is the evaluating side's opponent (hiddenAceTarget then applies to stacks holding our aces).
double algoBestAttackGain(const Board& b, Faction attacker, const AlgoConfig& c, bool attackerIsOpponent = false,
                          int budget = 3);
// v10: the ace-hunt bonus for `side` (see AlgoConfig::hunt), >= 0.
double algoHunt(const Board& b, Faction side, const AlgoConfig& c);
// The best discounted attack `attacker` could assemble within 2..c.pressTurns turns (up to 4 attackers), >= 0.
double algoPressure(const Board& b, Faction attacker, const AlgoConfig& c, bool attackerIsOpponent = false);
// P(an ace of `owner` is on each square | public information), from a TS-like observer model. Sums to <= aces alive.
void publicAceSuspicion(const Board& b, Faction owner, double out[kBoardSize][kBoardSize]);

class AlgoBot {
public:
    AlgoBot(Faction f, AlgoConfig cfg, uint64_t seed);

    Faction faction() const { return faction_; }
    const AlgoConfig& config() const { return cfg_; }

    // `obs` MUST already be obfuscated for this bot's faction (AlgoActor guarantees it). Returns the next
    // micro-move; plans the rest of the turn on the first call of a turn.
    Action chooseAction(const Board& obs, const TurnContext& ctx, const BeliefState& belief);

    // Formation-book or random setup, written onto `board`.
    void performSetup(Board& board);

    // --- diagnostics ---
    long long evaluations() const { return evals_; }
    int plansMade() const { return plans_; }
    double lastKlValue() const { return klValue_; }
    // Evaluation-only exploiter: when set, every sampled world uses this TRUE board (opponent cards known).
    void setCheatBoard(const Board* b) { cheat_ = b; }
    int replans() const { return replans_; }

private:
    struct Partial {
        std::vector<Action> seq;
        Board board;      // obs-level board after our moves (no combat resolved)
        TurnContext ctx;
        bool ended = false;
        double score = 0.0;
        uint64_t key = 0;
    };

    std::vector<Action> planTurn(const Board& obs, const TurnContext& ctx, const BeliefState& belief);
    std::vector<Action> klSolve(const Board& obs, const TurnContext& ctx, const BeliefState& belief,
                                const std::vector<Partial>& cands, const std::vector<Determinization>& worlds);
    double scoreInWorld(const Determinization& w, const TurnContext& ctx, const std::vector<Action>& seq,
                        bool withReply, const BeliefState& belief);
    double deepValue(const Board& afterOurTurn, const Determinization& w, const BeliefState& belief);
    double replyValue(const Board& afterOurTurn, const std::vector<std::pair<Rank, Suit>>& oppDraws,
                      const BeliefState& belief);
    uint64_t partialKey(const Board& b, const TurnContext& ctx) const;
    // algoEvaluate, blended with the network's value when `net=` is set and the current phase uses it.
    double evalBoard(const Board& b, Faction side, Faction toMove, const BeliefState& belief);

    void applyJokerRead(Determinization& d, Faction perspective);
    Determinization sampleWorld(const Board& obs, Faction perspective, const BeliefState& belief);

    Faction faction_;
    AlgoConfig cfg_;
    bool decoy_ = false;          // v14 jokerMix: this game is a decoy game
    double baseAceJoker_ = 0.0;   // cfg aceJoker as configured (decoy games zero it)
    PriorTable prior_;
    std::mt19937 rng_;
    std::vector<Action> plan_;
    long long evals_ = 0;
    int plans_ = 0, replans_ = 0;
    std::shared_ptr<const Network> net_;
    bool nnActive_ = false; // true while the final candidates are being scored
    double klValue_ = 0.0;
    const Board* cheat_ = nullptr;
};

class AlgoActor : public GameActor {
public:
    AlgoActor(Faction f, const AlgoConfig& cfg, uint64_t seed);

    Faction faction() const override { return bot_.faction(); }
    const BeliefState* beliefState() const override { return &belief_; }
    void performSetup(Board& board) override;
    Action chooseAction(const Board& trueBoard, const TurnContext& ctx) override;
    void observe(const Action& action, bool wasAttack, Faction mover, const Board& boardAfter,
                 const TurnContext& ctxAfter, const std::vector<CombatEvent>* events) override;
    bool wantsTrainingData() const override { return false; }
    void recordDecision(std::vector<TrainingExample>&, const Board&, const TurnContext&) override {}

    const AlgoBot& bot() const { return bot_; }

private:
    AlgoBot bot_;
    BeliefState belief_;
};

// Throws std::runtime_error on a bad option string.
std::unique_ptr<GameActor> makeAlgoActor(Faction f, const std::string& options, uint64_t seed);

} // namespace checards
