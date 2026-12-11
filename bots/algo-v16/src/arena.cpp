#include "checards/arena.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include "checards/algo_bot.hpp"
#include "checards/parallel.hpp"
#include "checards/ts_actor.hpp"

namespace checards {

void MatchTally::add(const MatchGame& g) {
    if (g.discarded) return; // not a game result
    games++;
    scoreSum += g.scoreA;
    scoreSqSum += g.scoreA * g.scoreA;
    if (g.end == EndCondition::AbortedPlyLimit) aborted++;
    else if (g.scoreA > 0.75) wins++;
    else if (g.scoreA < 0.25) losses++;
    else draws++;
}

namespace {
// The TS engine with its own bridge process for exactly one game (the engine's state is process-global).
class OwnedTsActor : public GameActor {
public:
    OwnedTsActor(Faction f, const TsBridgeConfig& cfg, uint64_t seed) : bridge_(cfg) {
        std::string err;
        if (!bridge_.start(&err)) throw TsBridgeError("cannot start the TS bridge: " + err);
        TsActorOptions opts;
        opts.fast = cfg.fast;
        inner_ = std::make_unique<TsEngineActor>(f, &bridge_, opts, seed);
    }
    Faction faction() const override { return inner_->faction(); }
    void performSetup(Board& board) override { inner_->performSetup(board); }
    Action chooseAction(const Board& trueBoard, const TurnContext& ctx) override {
        return inner_->chooseAction(trueBoard, ctx);
    }
    void observe(const Action& action, bool wasAttack, Faction mover, const Board& boardAfter,
                 const TurnContext& ctxAfter, const std::vector<CombatEvent>* events) override {
        inner_->observe(action, wasAttack, mover, boardAfter, ctxAfter, events);
    }
    bool wantsTrainingData() const override { return false; }
    void recordDecision(std::vector<TrainingExample>&, const Board&, const TurnContext&) override {}

private:
    TsBridge bridge_;
    std::unique_ptr<TsEngineActor> inner_;
};

std::unique_ptr<GameActor> makeActor(const PlayerSpec& p, Faction f, const SearchConfig& cfg, uint64_t seed) {
    // The engine's search API takes a non-const Network*, but search only ever calls const members; sharing one
    // read-only network between many concurrent games is exactly what parallel self-play relies on.
    if (p.ts) return std::make_unique<OwnedTsActor>(f, p.tsConfig, seed);
    if (!p.algo.empty()) return makeAlgoActor(f, p.algo, seed);
    if (!p.benchmark.empty()) return std::make_unique<BenchmarkActor>(f, p.benchmark, seed);
    if (p.net) return std::make_unique<AIActor>(f, const_cast<Network*>(p.net), cfg, seed);
    return std::make_unique<BaselineActor>(f, p.personality, seed);
}
} // namespace

std::unique_ptr<GameActor> makeArenaActor(const PlayerSpec& p, Faction f, const SearchConfig& cfg, uint64_t seed) {
    return makeActor(p, f, cfg, seed);
}

std::vector<MatchGame> playMatchGames(const PlayerSpec& a, const PlayerSpec& b, uint64_t seedBase, int firstIndex, int n,
                                      const MatchConfig& mc) {
    std::vector<MatchGame> out(static_cast<size_t>(std::max(0, n)));
    const SearchConfig& cfgA = mc.search;
    const SearchConfig& cfgB = mc.useSearchB ? mc.searchB : mc.search;
    parallelFor(n, mc.workers, mc.cancel, [&](int i, int /*worker*/) {
        const int k = firstIndex + i;
        const bool aIsRed = (k % 2 == 0);
        std::mt19937 driver = makeRng(mixSeed(seedBase, 1, static_cast<uint64_t>(k / 2))); // shared by the pair
        MatchGame g;
        g.index = k;
        g.aIsRed = aIsRed;
        std::shared_ptr<GameRecord> rec = mc.keepRecords ? std::make_shared<GameRecord>() : nullptr;
        EndCondition end = EndCondition::AbortedPlyLimit;
        int plies = 0;
        Board fin;
        try {
            auto actorA = makeActor(a, aIsRed ? Faction::Red : Faction::Black, cfgA, mixSeed(seedBase, 2, static_cast<uint64_t>(k)));
            auto actorB = makeActor(b, aIsRed ? Faction::Black : Faction::Red, cfgB, mixSeed(seedBase, 3, static_cast<uint64_t>(k)));
            std::vector<TrainingExample> unused; // evaluation only
            end = aIsRed ? playGame(*actorA, *actorB, driver, unused, mc.maxPlies, mc.cancel, &plies, &fin, rec.get())
                         : playGame(*actorB, *actorA, driver, unused, mc.maxPlies, mc.cancel, &plies, &fin, rec.get());
        } catch (const TsBridgeError& e) {
            g.discarded = true;
            g.discardReason = e.what();
            out[static_cast<size_t>(i)] = g;
            return;
        }
        g.record = rec;
        g.end = end;
        g.plies = plies;
        const bool aWon = (aIsRed && end == EndCondition::RedWins) || (!aIsRed && end == EndCondition::BlackWins);
        const bool aLost = (aIsRed && end == EndCondition::BlackWins) || (!aIsRed && end == EndCondition::RedWins);
        g.scoreA = aWon ? 1.0 : (aLost ? 0.0 : 0.5);
        for (int fi = 0; fi < 2; fi++) {
            int cards = 0, aces = 0;
            for (int x = 0; x < kBoardSize; x++)
                for (int y = 0; y < kBoardSize; y++)
                    for (int c = 0; c < fin.grid[x][y].count; c++) {
                        const Card& card = fin.grid[x][y].cards[c];
                        if (factionIndex(card.owner) != fi) continue;
                        cards++;
                        if (card.rank == RankVal::Ace) aces++;
                    }
            const int acesLost = 2 - aces, cardsLost = kPersonalDeck - cards - fin.drawPileSize[fi];
            const bool isA = (fi == factionIndex(Faction::Red)) == aIsRed;
            (isA ? g.acesLostA : g.acesLostB) = acesLost;
            (isA ? g.cardsLostA : g.cardsLostB) = cardsLost;
        }
        out[static_cast<size_t>(i)] = g;
    });
    return out;
}

double eloToScore(double elo) { return 1.0 / (1.0 + std::pow(10.0, -elo / 400.0)); }
double scoreToElo(double s) {
    s = std::min(0.999, std::max(0.001, s));
    return -400.0 * std::log10(1.0 / s - 1.0);
}

double regularizedVariance(const MatchTally& t) {
    const double n = static_cast<double>(t.games);
    const double mean = t.mean();
    const double var = n > 0 ? std::max(0.0, t.scoreSqSum / n - mean * mean) : 0.25;
    const double n0 = 8.0, prior = 0.25;
    return (n * var + n0 * prior) / (n + n0);
}

double sprtLlr(const MatchTally& t, const SprtParams& p) {
    if (t.games == 0) return 0.0;
    const double mu0 = eloToScore(p.elo0), mu1 = eloToScore(p.elo1);
    const double var = regularizedVariance(t);
    return t.games * (mu1 - mu0) * (2.0 * t.mean() - mu0 - mu1) / (2.0 * var);
}

SprtVerdict sprtVerdict(double llr, const SprtParams& p) {
    const double upper = std::log((1.0 - p.beta) / p.alpha);
    const double lower = std::log(p.beta / (1.0 - p.alpha));
    if (llr >= upper) return SprtVerdict::AcceptH1;
    if (llr <= lower) return SprtVerdict::AcceptH0;
    return SprtVerdict::Continue;
}

double scoreZ(const MatchTally& t, double nullMean) {
    if (t.games == 0) return 0.0;
    return (t.mean() - nullMean) / std::sqrt(regularizedVariance(t) / t.games);
}

std::map<std::string, double> fitBradleyTerry(const std::vector<LadderRow>& rows, const std::string& anchorId) {
    std::map<std::string, int> index;
    auto idOf = [&](const std::string& s) {
        auto it = index.find(s);
        if (it != index.end()) return it->second;
        int k = static_cast<int>(index.size());
        index[s] = k;
        return k;
    };
    for (const auto& r : rows) { idOf(r.a); idOf(r.b); }
    std::map<std::string, double> ratings;
    if (index.empty()) return ratings;
    idOf(anchorId); // the anchor exists even if it has played nobody yet
    const int N = static_cast<int>(index.size());
    const int anchor = index[anchorId];

    std::vector<double> wins(N, 0.0);
    std::vector<std::vector<double>> games(N, std::vector<double>(N, 0.0));
    for (const auto& r : rows) {
        int i = index[r.a], j = index[r.b];
        if (i == j) continue;
        wins[i] += r.scoreA;
        wins[j] += 1.0 - r.scoreA;
        games[i][j] += 1.0;
        games[j][i] += 1.0;
    }
    for (int i = 0; i < N; i++) {
        if (i == anchor) continue;
        wins[i] += 0.5; wins[anchor] += 0.5;
        games[i][anchor] += 1.0; games[anchor][i] += 1.0;
    }

    std::vector<double> gamma(N, 1.0);
    for (int iter = 0; iter < 2000; iter++) {
        double maxChange = 0.0;
        std::vector<double> next(N, 1.0);
        for (int i = 0; i < N; i++) {
            double denom = 0.0;
            for (int j = 0; j < N; j++)
                if (games[i][j] > 0.0) denom += games[i][j] / (gamma[i] + gamma[j]);
            next[i] = denom > 0.0 ? wins[i] / denom : gamma[i];
        }
        const double scale = next[anchor];
        for (int i = 0; i < N; i++) {
            next[i] /= scale;
            maxChange = std::max(maxChange, std::abs(std::log(next[i]) - std::log(gamma[i])));
        }
        gamma = next;
        if (maxChange < 1e-9) break;
    }
    for (const auto& kv : index) ratings[kv.first] = 400.0 * std::log10(gamma[kv.second]);
    return ratings;
}

} // namespace checards
