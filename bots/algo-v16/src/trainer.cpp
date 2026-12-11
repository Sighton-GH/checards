#include "checards/trainer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include "checards/fsutil.hpp"
#include "checards/json_min.hpp"
#include "checards/parallel.hpp"
#include "checards/ts_actor.hpp"

namespace checards {

namespace {

// Purposes for seed derivation: every random stream is mixSeed(run seed, purpose, iteration, index).
enum : uint64_t { TAG_INIT = 1, TAG_SELFPLAY = 2, TAG_TRAIN = 3, TAG_GATE = 4, TAG_VETO = 5, TAG_EXAM = 6, TAG_POOL = 7, TAG_ARENA = 8, TAG_SEED_ARENA = 9, TAG_SEED_CANARY = 10 };

using Clock = std::chrono::steady_clock;
double secondsSince(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::string fmtD(double v, int prec = 6) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(prec) << v;
    return o.str();
}
std::string fmtG(double v) { // exact round trip, for settings comparison
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.9g", v);
    return buf;
}
std::string champId(int id) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "c%06d", id);
    return buf;
}
std::string numbered(const char* prefix, int n, const char* ext) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s%06d%s", prefix, n, ext);
    return buf;
}
const char* generatorModeName(TrainConfig::GeneratorMode m) {
    switch (m) {
        case TrainConfig::GeneratorMode::Champion: return "champion";
        case TrainConfig::GeneratorMode::Learner: return "learner";
        case TrainConfig::GeneratorMode::Mix: return "mix";
        case TrainConfig::GeneratorMode::Seed: return "seed";
    }
    return "champion";
}
uint64_t next64(std::mt19937& r) { uint64_t hi = r(); return (hi << 32) | r(); }

// ---------------------------------------------------------------------------------------------------------------
// Binary codec for replay shards
// ---------------------------------------------------------------------------------------------------------------
const char kShardMagicV1[8] = {'C', 'H', 'K', 'R', 'P', 'L', '0', '1'};
// v2 appends per-example search-value / view metadata (P0.1/P0.4b/P0.5).
// decodeShard() still accepts v1 so a new binary can read an old replay
// window; encodeShard() always writes v2.
const char kShardMagicV2[8] = {'C', 'H', 'K', 'R', 'P', 'L', '0', '2'};
// v7 (PLAN_V7 P1a): same fields as v2, but the sparse indices and the global array use the v7 feature layout.
// A v7 build writes and reads ONLY v7 shards; a v6 build never reads them. Without this, a v6 shard's indices
// (all < 1029) are valid v7 indices and would be read as silent garbage.
const char kShardMagicV7[8] = {'C', 'H', 'K', 'R', 'P', 'L', '0', '7'};
const char kShardTrailer[8] = {'E', 'N', 'D', 'S', 'H', 'R', 'D', '!'};

struct Writer {
    std::string buf;
    template <class T> void put(const T& v) { buf.append(reinterpret_cast<const char*>(&v), sizeof(T)); }
    void putBytes(const char* p, size_t n) { buf.append(p, n); }
};
struct Reader {
    const std::string& s;
    size_t pos = 0;
    bool ok = true;
    explicit Reader(const std::string& str) : s(str) {}
    template <class T> T get() {
        T v{};
        if (pos + sizeof(T) > s.size()) { ok = false; return v; }
        std::memcpy(&v, s.data() + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    bool getBytes(char* p, size_t n) {
        if (pos + n > s.size()) { ok = false; return false; }
        std::memcpy(p, s.data() + pos, n);
        pos += n;
        return true;
    }
};

void putPolicy(Writer& w, const std::array<float, kNumAtomicActions>& p) {
    uint32_t n = 0;
    for (float v : p) if (v != 0.f) n++;
    w.put(n);
    for (int i = 0; i < kNumAtomicActions; i++)
        if (p[static_cast<size_t>(i)] != 0.f) { w.put(static_cast<uint16_t>(i)); w.put(p[static_cast<size_t>(i)]); }
}
bool getPolicy(Reader& r, std::array<float, kNumAtomicActions>& p) {
    p.fill(0.f);
    uint32_t n = r.get<uint32_t>();
    if (!r.ok || n > static_cast<uint32_t>(kNumAtomicActions)) return false;
    for (uint32_t k = 0; k < n; k++) {
        uint16_t idx = r.get<uint16_t>();
        float v = r.get<float>();
        if (!r.ok || idx >= kNumAtomicActions) return false;
        p[idx] = v;
    }
    return r.ok;
}

// ---------------------------------------------------------------------------------------------------------------
// CSV helpers
// ---------------------------------------------------------------------------------------------------------------
std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> cells;
    std::string cur;
    for (char c : line) {
        if (c == ',') { cells.push_back(cur); cur.clear(); }
        else if (c != '\r') cur.push_back(c);
    }
    cells.push_back(cur);
    return cells;
}

bool appendLineDurable(const std::string& path, const std::string& line) {
    FILE* f = std::fopen(path.c_str(), "ab");
    if (!f) return false;
    bool ok = std::fwrite(line.data(), 1, line.size(), f) == line.size() && std::fputc('\n', f) != EOF;
    ok = (std::fflush(f) == 0) && ok;
#ifndef _WIN32
    ok = (::fsync(::fileno(f)) == 0) && ok;
#endif
    ok = (std::fclose(f) == 0) && ok;
    return ok;
}

// Drops every data row written by an iteration that never reached its commit.
// metrics.csv/ladder.csv label rows with the 0-based committed index, so a
// committed row satisfies iter < nextIter. holdout.csv/views.csv label rows
// with the 1-based completed iteration (iter+1), so they need inclusive=true.
void truncateCsvToIter(const std::string& path, int nextIter, bool inclusive = false) {
    std::string text;
    if (!fsutil::readFile(path, text)) return;
    std::istringstream in(text);
    std::string line, out;
    bool header = true, changed = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (header) { out += line + "\n"; header = false; continue; }
        int iter = std::atoi(line.c_str());
        if (iter < nextIter || (inclusive && iter == nextIter)) out += line + "\n";
        else changed = true;
    }
    if (changed) fsutil::writeFileAtomic(path, out);
}

struct Row {
    std::vector<std::string> names, values;
    void addS(const std::string& n, const std::string& v) { names.push_back(n); values.push_back(v); }
    void addD(const std::string& n, double v, int prec = 6) { addS(n, fmtD(v, prec)); }
    void addI(const std::string& n, long long v) { addS(n, std::to_string(v)); }
    std::string header() const { return join(names); }
    std::string line() const { return join(values); }
    static std::string join(const std::vector<std::string>& v) {
        std::string s;
        for (size_t i = 0; i < v.size(); i++) { if (i) s += ","; s += v[i]; }
        return s;
    }
};

Network::Targets targetsOf(const TrainingExample& ex) {
    Network::Targets t;
    t.wdl = ex.wdlTarget;
    t.tacticalPolicy = ex.tacticalPolicy;
    t.strategicPolicy = ex.strategicPolicy;
    t.gate = ex.gateTarget;
    t.material = ex.materialTarget;
    t.territory = ex.territoryTarget;
    t.phase = ex.phaseTarget;
    return t;
}

struct HeldOut {
    int n = 0;
    int policyN = 0;
    double valueCE = 0, valueBrier = 0, tacticalCE = 0, strategicCE = 0, top1 = 0;
};

// Loss of `net` on positions it has NOT trained on (this iteration's fresh games, scored before the training
// step), per head. Comparing this with the training loss is the overfitting detector the loop never had.
HeldOut evalHeldOut(const Network& net, const std::vector<const TrainingExample*>& exs) {
    HeldOut h;
    int policyN = 0;
    for (const TrainingExample* ex : exs) {
        float tsum = ex->wdlTarget[0] + ex->wdlTarget[1] + ex->wdlTarget[2];
        if (tsum <= 0.f) continue;
        Network::Output out = net.forward(ex->sparse, ex->global);
        for (int k = 0; k < 3; k++) {
            h.valueCE -= ex->wdlTarget[static_cast<size_t>(k)] * std::log(std::max(1e-9f, out.wdl[static_cast<size_t>(k)]));
            float d = out.wdl[static_cast<size_t>(k)] - ex->wdlTarget[static_cast<size_t>(k)];
            h.valueBrier += d * d;
        }
        auto strat = softmaxArr(out.strategicLogits);
        auto tact = softmaxArr(out.tacticalLogits);
        double sce = 0, tce = 0;
        int bestT = -1, bestP = -1;
        bool hasPolicy = false;
        for (int i = 0; i < kNumAtomicActions; i++) {
            const auto u = static_cast<size_t>(i);
            if (ex->strategicPolicy[u] > 0.f) {
                hasPolicy = true;
                sce -= ex->strategicPolicy[u] * std::log(std::max(1e-9f, strat[u]));
                if (bestT < 0 || ex->strategicPolicy[u] > ex->strategicPolicy[static_cast<size_t>(bestT)]) bestT = i;
                if (bestP < 0 || strat[u] > strat[static_cast<size_t>(bestP)]) bestP = i;
            }
            if (ex->tacticalPolicy[u] > 0.f) { hasPolicy = true; tce -= ex->tacticalPolicy[u] * std::log(std::max(1e-9f, tact[u])); }
        }
        h.strategicCE += sce;
        h.tacticalCE += tce;
        if (bestT >= 0 && bestT == bestP) h.top1 += 1.0;
        if (hasPolicy) policyN++;
        h.n++;
    }
    if (h.n > 0) { h.valueCE /= h.n; h.valueBrier /= h.n; }
    if (policyN > 0) { h.strategicCE /= policyN; h.tacticalCE /= policyN; h.top1 /= policyN; }
    h.policyN = policyN;
    return h;
}

std::unique_ptr<Network> loadNet(const std::string& path) {
    std::mt19937 dummy(1); // weights are overwritten by load(); this only sizes the layers
    auto n = std::make_unique<Network>(dummy);
    if (!n->load(path)) return nullptr;
    return n;
}

} // namespace

// ---- frozen holdout guard ----------------------------------------------------------------------------------------
bool loadHoldoutExamples(const std::string& dir, int maxExamples, int maxShards,
                         std::vector<TrainingExample>& out, std::string* err) {
    namespace fs = std::filesystem;
    out.clear();
    std::error_code ec;
    fs::path base(dir);
    if (fs::is_directory(base / "replay", ec)) base /= "replay";
    if (!fs::is_directory(base, ec)) {
        if (err) *err = "holdout directory does not exist: " + dir;
        return false;
    }
    std::vector<fs::path> shards;
    for (const auto& ent : fs::directory_iterator(base, ec)) {
        if (ec) break;
        if (!ent.is_regular_file(ec)) continue;
        if (ent.path().extension() == ".bin") shards.push_back(ent.path());
    }
    if (ec) {
        if (err) *err = "cannot list holdout directory '" + base.string() + "': " + ec.message();
        return false;
    }
    std::sort(shards.begin(), shards.end());
    if (shards.empty()) {
        if (err) *err = "holdout directory has no .bin replay shards: " + base.string();
        return false;
    }
    const int shardCap = maxShards > 0 ? maxShards : static_cast<int>(shards.size());
    int usedShards = 0;
    for (const auto& p : shards) {
        if (usedShards >= shardCap) break;
        std::string bytes;
        if (!fsutil::readFile(p.string(), bytes)) {
            if (err) *err = "cannot read holdout shard " + p.string();
            return false;
        }
        std::vector<TrainingExample> ex;
        if (!decodeShard(bytes, ex)) {
            if (err) *err = "cannot decode holdout shard " + p.string();
            return false;
        }
        for (auto& e : ex) {
            if (maxExamples > 0 && static_cast<int>(out.size()) >= maxExamples) break;
            out.push_back(std::move(e));
        }
        usedShards++;
        if (maxExamples > 0 && static_cast<int>(out.size()) >= maxExamples) break;
    }
    if (out.empty()) {
        if (err) *err = "holdout directory produced no examples: " + base.string();
        return false;
    }
    return true;
}

HoldoutMetrics evaluateHoldout(const Network& net, const std::vector<TrainingExample>& examples) {
    std::vector<const TrainingExample*> ptrs;
    ptrs.reserve(examples.size());
    for (const auto& e : examples) ptrs.push_back(&e);
    const HeldOut h = evalHeldOut(net, ptrs);
    HoldoutMetrics m;
    m.examples = h.n;
    m.policyExamples = h.policyN;
    m.valueCE = h.valueCE;
    m.valueBrier = h.valueBrier;
    m.top1 = h.top1;
    m.tacticalCE = h.tacticalCE;
    m.strategicCE = h.strategicCE;
    return m;
}

bool holdoutGuardPasses(const HoldoutMetrics& candidate, const HoldoutMetrics& seed,
                        double minTop1Delta, double maxValueCeDelta, std::string* reason) {
    auto fail = [&](const std::string& s) {
        if (reason) *reason = s;
        return false;
    };
    if (candidate.examples <= 0 || seed.examples <= 0) return fail("no value examples in the frozen holdout");
    if (candidate.policyExamples <= 0 || seed.policyExamples <= 0) return fail("no policy examples in the frozen holdout");
    const double top1Floor = seed.top1 + minTop1Delta;
    if (candidate.top1 + 1e-12 < top1Floor) {
        std::ostringstream o;
        o << std::fixed << std::setprecision(4) << "top-1 " << candidate.top1 << " < seed " << seed.top1
          << " + slack " << minTop1Delta;
        return fail(o.str());
    }
    if (maxValueCeDelta >= 0.0) {
        const double ceCeiling = seed.valueCE + maxValueCeDelta;
        if (candidate.valueCE > ceCeiling + 1e-12) {
            std::ostringstream o;
            o << std::fixed << std::setprecision(4) << "value CE " << candidate.valueCE << " > seed " << seed.valueCE
              << " + slack " << maxValueCeDelta;
            return fail(o.str());
        }
    }
    if (reason) reason->clear();
    return true;
}

SearchConfig selfplaySearchConfig(const TrainConfig& c) {
    SearchConfig s = c.search;
    s.numThreads = 1; // parallelism is across games
    s.simsBase = c.simsPerMove;
    s.simsHardCap = c.simsHardCap;
    if (!c.simsDynamic) s.stopEarlyIfMarginAbove = 2.0; // "N simulations" means exactly N
    s.selectionTemperature = c.temperature;
    s.temperatureTurns = c.temperatureTurns;
    s.recordViews = c.trainingViews;
    return s;
}

SearchConfig arenaSearchConfig(const TrainConfig& c) {
    SearchConfig s = selfplaySearchConfig(c);
    s.dirichletEpsilon = 0.0; // measuring strength, not generating diverse data
    s.selectionTemperature = 0.0;
    s.recordViews = 0; // evaluation games must not pay for (or perturb) training-view recording
    s.playoutCapCheapSims = 0; // strength measurement always gets the full budget
    s.playoutCapFullSims = 0;
    return s;
}

float trainingLearningRate(const TrainConfig& c, int iteration) {
    if (!c.lrCosine) return c.learningRate;
    const int total = std::max(1, c.iterations);
    const int iter = std::max(0, std::min(iteration, total - 1));
    const int warm = std::max(0, std::min(c.lrWarmupIters, total - 1));
    if (iter < warm) {
        // Linear warmup: iteration warm-1 reaches exactly the base rate.
        return c.learningRate * static_cast<float>(iter + 1) / static_cast<float>(warm);
    }
    const double span = static_cast<double>(std::max(1, total - 1 - warm));
    const double progress = static_cast<double>(iter - warm) / span;
    const double cosine = 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));
    const double floorFactor = std::max(0.0, std::min(1.0, static_cast<double>(c.lrMinFactor)));
    const double factor = floorFactor + (1.0 - floorFactor) * cosine;
    return static_cast<float>(static_cast<double>(c.learningRate) * factor);
}

// ---------------------------------------------------------------------------------------------------------------
// Public codecs
// ---------------------------------------------------------------------------------------------------------------
std::string encodeShard(const std::vector<TrainingExample>& examples) {
    Writer w;
    w.putBytes(kFeaturesV7 ? kShardMagicV7 : kShardMagicV2, 8);
    w.put(static_cast<uint32_t>(examples.size()));
    for (const auto& ex : examples) {
        w.put(static_cast<int8_t>(ex.perspective));
        w.put(static_cast<uint32_t>(ex.sparse.size()));
        for (const auto& f : ex.sparse) { w.put(static_cast<int32_t>(f.index)); w.put(f.weight); }
        for (float g : ex.global) w.put(g);
        putPolicy(w, ex.tacticalPolicy);
        putPolicy(w, ex.strategicPolicy);
        w.put(ex.gateTarget); w.put(ex.materialTarget); w.put(ex.territoryTarget);
        for (float p : ex.phaseTarget) w.put(p);
        for (float p : ex.wdlTarget) w.put(p);
        w.put(ex.searchValue);
        uint8_t flags = static_cast<uint8_t>((ex.hasSearchValue ? 1u : 0u) | (ex.concreteView ? 2u : 0u) |
                                             ((ex.inputMode & 3u) << 2) | ((ex.turnView & 3u) << 4));
        w.put(flags);
    }
    w.putBytes(kShardTrailer, 8);
    return w.buf;
}

bool decodeShard(const std::string& bytes, std::vector<TrainingExample>& out) {
    Reader r(bytes);
    char magic[8];
    if (!r.getBytes(magic, 8)) return false;
    bool v2;
    if (kFeaturesV7) {
        if (std::memcmp(magic, kShardMagicV7, 8) != 0) return false; // v6 shards cannot be read by a v7 build
        v2 = true;
    } else {
        v2 = std::memcmp(magic, kShardMagicV2, 8) == 0;
        if (!v2 && std::memcmp(magic, kShardMagicV1, 8) != 0) return false;
    }
    uint32_t count = r.get<uint32_t>();
    if (!r.ok || count > 50000000u) return false;
    out.clear();
    out.reserve(count);
    for (uint32_t i = 0; i < count; i++) {
        TrainingExample ex;
        int8_t persp = r.get<int8_t>();
        if (persp < 0 || persp > 2) return false;
        ex.perspective = static_cast<Faction>(persp);
        uint32_t ns = r.get<uint32_t>();
        if (!r.ok || ns > static_cast<uint32_t>(kNumPieceSquareFeatures) * 2u) return false;
        ex.sparse.resize(ns);
        for (uint32_t k = 0; k < ns; k++) {
            ex.sparse[k].index = r.get<int32_t>();
            ex.sparse[k].weight = r.get<float>();
            if (ex.sparse[k].index < 0 || ex.sparse[k].index >= kNumPieceSquareFeatures) return false;
        }
        for (auto& g : ex.global) g = r.get<float>();
        if (!getPolicy(r, ex.tacticalPolicy) || !getPolicy(r, ex.strategicPolicy)) return false;
        ex.gateTarget = r.get<float>(); ex.materialTarget = r.get<float>(); ex.territoryTarget = r.get<float>();
        for (auto& p : ex.phaseTarget) p = r.get<float>();
        for (auto& p : ex.wdlTarget) p = r.get<float>();
        if (v2) {
            ex.searchValue = r.get<float>();
            uint8_t flags = r.get<uint8_t>();
            ex.hasSearchValue = (flags & 1u) != 0;
            ex.concreteView = (flags & 2u) != 0;
            ex.inputMode = static_cast<uint8_t>((flags >> 2) & 3u);
            ex.turnView = static_cast<uint8_t>((flags >> 4) & 3u);
            if (ex.inputMode > 1 || ex.turnView > 1) return false;
        }
        if (!r.ok) return false;
        out.push_back(std::move(ex));
    }
    char trailer[8];
    if (!r.getBytes(trailer, 8) || std::memcmp(trailer, kShardTrailer, 8) != 0) return false; // truncated file
    return r.pos == bytes.size();
}

bool decodeShardLegacyV6(const std::string& bytes, std::vector<TrainingExample>& out) {
    Reader r(bytes);
    char magic[8];
    if (!r.getBytes(magic, 8)) return false;
    const bool v2 = std::memcmp(magic, kShardMagicV2, 8) == 0;
    if (!v2 && std::memcmp(magic, kShardMagicV1, 8) != 0) return false;
    uint32_t count = r.get<uint32_t>();
    if (!r.ok || count > 50000000u) return false;
    out.clear();
    out.reserve(count);
    const int oldFeatures = kNumSquares * kV6PlanesPerSquare;
    for (uint32_t i = 0; i < count; i++) {
        TrainingExample ex;
        int8_t persp = r.get<int8_t>();
        if (persp < 0 || persp > 2) return false;
        ex.perspective = static_cast<Faction>(persp);
        uint32_t ns = r.get<uint32_t>();
        if (!r.ok || ns > static_cast<uint32_t>(oldFeatures) * 2u) return false;
        ex.sparse.resize(ns);
        for (uint32_t k = 0; k < ns; k++) {
            const int32_t idx = r.get<int32_t>();
            ex.sparse[k].weight = r.get<float>();
            if (idx < 0 || idx >= oldFeatures) return false;
            ex.sparse[k].index = (idx / kV6PlanesPerSquare) * kPlanesPerSquare + (idx % kV6PlanesPerSquare);
        }
        ex.global.fill(0.f); // features beyond the v6 globals (v7 only) stay zero
        for (int g = 0; g < kV6GlobalFeatures; g++) ex.global[static_cast<size_t>(g)] = r.get<float>();
        if (!getPolicy(r, ex.tacticalPolicy) || !getPolicy(r, ex.strategicPolicy)) return false;
        ex.gateTarget = r.get<float>(); ex.materialTarget = r.get<float>(); ex.territoryTarget = r.get<float>();
        for (auto& p : ex.phaseTarget) p = r.get<float>();
        for (auto& p : ex.wdlTarget) p = r.get<float>();
        if (v2) {
            ex.searchValue = r.get<float>();
            uint8_t flags = r.get<uint8_t>();
            ex.hasSearchValue = (flags & 1u) != 0;
            ex.concreteView = (flags & 2u) != 0;
            ex.inputMode = static_cast<uint8_t>((flags >> 2) & 3u);
            ex.turnView = static_cast<uint8_t>((flags >> 4) & 3u);
            if (ex.inputMode > 1 || ex.turnView > 1) return false;
        }
        if (!r.ok) return false;
        out.push_back(std::move(ex));
    }
    char trailer[8];
    if (!r.getBytes(trailer, 8) || std::memcmp(trailer, kShardTrailer, 8) != 0) return false;
    return r.pos == bytes.size();
}

bool sameExample(const TrainingExample& a, const TrainingExample& b) {
    if (a.perspective != b.perspective || a.sparse.size() != b.sparse.size()) return false;
    for (size_t i = 0; i < a.sparse.size(); i++)
        if (a.sparse[i].index != b.sparse[i].index || a.sparse[i].weight != b.sparse[i].weight) return false;
    return a.global == b.global && a.tacticalPolicy == b.tacticalPolicy && a.strategicPolicy == b.strategicPolicy &&
           a.gateTarget == b.gateTarget && a.materialTarget == b.materialTarget && a.territoryTarget == b.territoryTarget &&
           a.phaseTarget == b.phaseTarget && a.wdlTarget == b.wdlTarget &&
           a.searchValue == b.searchValue && a.hasSearchValue == b.hasSearchValue && a.inputMode == b.inputMode &&
           a.turnView == b.turnView && a.concreteView == b.concreteView;
}

std::string encodeState(const TrainState& s) {
    std::ostringstream o;
    o << "{\n  \"version\": 1,\n"
      << "  \"next_iteration\": " << s.nextIteration << ",\n"
      << "  \"games_played\": " << s.gamesPlayed << ",\n"
      << "  \"positions_generated\": " << s.positionsGenerated << ",\n"
      << "  \"max_iter_seconds\": " << fmtD(s.maxIterSeconds, 3) << ",\n"
      << "  \"champion_id\": " << s.championId << ",\n"
      << "  \"promotions\": " << s.promotions << ",\n"
      << "  \"train_state_file\": " << json::escape(s.trainStateFile) << ",\n"
      << "  \"ema_state_file\": " << json::escape(s.emaStateFile) << ",\n"
      << "  \"best_learner_file\": " << json::escape(s.bestLearnerFile) << ",\n"
      << "  \"best_gate_score\": " << fmtD(s.bestGateScore, 6) << ",\n"
      << "  \"best_learner_iter\": " << s.bestLearnerIter << ",\n"
      << "  \"champions\": [";
    for (size_t i = 0; i < s.champions.size(); i++) {
        const auto& c = s.champions[i];
        o << (i ? ",\n    " : "\n    ") << "{\"id\": " << c.id << ", \"file\": " << json::escape(c.file) << ", \"iter\": " << c.iter
          << ", \"parent\": " << c.parent << ", \"arch\": " << json::escape(c.arch) << "}";
    }
    o << (s.champions.empty() ? "" : "\n  ") << "]\n}\n";
    return o.str();
}

bool decodeState(const std::string& text, TrainState& out, std::string* err) {
    json::Value v;
    std::string e;
    if (!json::parse(text, v, &e)) { if (err) *err = "state.json: " + e; return false; }
    if (!v.isObject() || v.getInt("version", 0) != 1) { if (err) *err = "state.json: unsupported version"; return false; }
    TrainState s;
    s.nextIteration = v.getInt("next_iteration", -1);
    s.gamesPlayed = static_cast<long long>(v.getNumber("games_played", 0));
    s.positionsGenerated = static_cast<long long>(v.getNumber("positions_generated", 0));
    s.maxIterSeconds = v.getNumber("max_iter_seconds", 0);
    s.championId = v.getInt("champion_id", -1);
    s.promotions = v.getInt("promotions", 0);
    s.trainStateFile = v.getString("train_state_file");
    s.emaStateFile = v.getString("ema_state_file");
    s.bestLearnerFile = v.getString("best_learner_file");
    s.bestGateScore = v.getNumber("best_gate_score", -1.0);
    s.bestLearnerIter = v.getInt("best_learner_iter", -1);
    if (s.nextIteration < 0 || s.trainStateFile.empty()) { if (err) *err = "state.json: missing fields"; return false; }
    if (const json::Value* arr = v.find("champions")) {
        for (const auto& c : arr->arr) {
            ChampionEntry ce;
            ce.id = c.getInt("id", -1);
            ce.file = c.getString("file");
            ce.iter = c.getInt("iter", 0);
            ce.parent = c.getInt("parent", -1);
            ce.arch = c.getString("arch");
            if (ce.id < 0 || ce.file.empty()) { if (err) *err = "state.json: bad champion entry"; return false; }
            s.champions.push_back(ce);
        }
    }
    out = s;
    return true;
}

std::vector<std::vector<std::string>> readCsv(const std::string& path) {
    std::vector<std::vector<std::string>> rows;
    std::string text;
    if (!fsutil::readFile(path, text)) return rows;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line))
        if (!line.empty()) rows.push_back(splitCsvLine(line));
    return rows;
}

// ---------------------------------------------------------------------------------------------------------------
// Trainer::Impl
// ---------------------------------------------------------------------------------------------------------------
struct Trainer::Impl {
    Trainer& T;
    TrainConfig& cfg;
    TrainState& st;
    std::string& err;

    std::string dir, replayDir, modelDir, champDir;
    std::unique_ptr<Network> net;      // the candidate: the only network that is trained
    std::unique_ptr<Network> ema;      // P2.5: optional evaluation copy of the learner (emaDecay > 0)
    std::unique_ptr<Network> champion; // generator when gating (read-only after load)
    struct Shard { int iter = 0; std::vector<TrainingExample> ex; };
    std::deque<Shard> window;
    std::vector<Personality> trainRoster, examRoster;
    std::vector<std::unique_ptr<TsBridge>> tsBridges;
    // Frozen-holdout promotion guard (empty examples = disabled). Seed metrics are computed once.
    std::vector<TrainingExample> holdoutExamples;
    std::unique_ptr<Network> holdoutSeedNet;
    std::unique_ptr<Network> generatorSeedOwn; // Seed generator mode: only when it is not the holdout seed
    const Network* generatorSeed = nullptr;
    HoldoutMetrics holdoutSeedMetrics;
    std::string holdoutSeedId;
    std::string holdoutSeedPath; // resolved path, used to skip the seed arena when champion == seed
    std::string canaryStopReason; // non-empty: stop cleanly after this iteration (STOPPED_CANARY.md)
    double lastIterSeconds = 0.0;
    bool used = false;

    explicit Impl(Trainer& t) : T(t), cfg(t.cfg_), st(t.state_), err(t.lastError_) {}

    void say(const std::string& s) const { if (!cfg.quiet) std::cout << s << "\n"; }
    void hook(const char* point, int iter) const { if (T.crashHook) T.crashHook(point, iter); }
    bool cancelled() const { return T.cancelFlag && T.cancelFlag->load(std::memory_order_relaxed); }
    std::string path(const std::string& rel) const { return dir + "/" + rel; }

    // ---- search configurations -------------------------------------------------------------------------------
    SearchConfig selfplaySearch() const { return selfplaySearchConfig(cfg); }
    MatchConfig matchConfig() const {
        MatchConfig mc;
        mc.search = arenaSearchConfig(cfg);
        mc.maxPlies = cfg.maxPlies;
        mc.workers = cfg.workers;
        mc.cancel = T.cancelFlag;
        return mc;
    }
    const Network* generator() const {
        if (cfg.generatorMode == TrainConfig::GeneratorMode::Seed && generatorSeed) return generatorSeed;
        return (cfg.gate && champion) ? champion.get() : net.get();
    }
    // P2.5: everything that measures the learner (gate, direct arena, exam,
    // snapshots, promoted champions) sees the EMA when it is enabled. The raw
    // `net` remains the training state and the generator for Learner/Mix
    // self-play, so the EMA never feeds back into its own update.
    const Network* evalNet() const { return (cfg.emaDecay > 0.f && ema) ? ema.get() : net.get(); }

    bool syncEmaToNet() {
        if (!(cfg.emaDecay > 0.f)) { ema.reset(); return true; }
        if (!net) return false;
        if (!ema) ema = std::make_unique<Network>(*net);
        else *ema = *net;
        ema->zeroGradients();
        return true;
    }

    // ---- rosters ---------------------------------------------------------------------------------------------
    bool buildRosters() {
        auto roster = defaultPersonalityRoster();
        std::set<std::string> exam(cfg.examBots.begin(), cfg.examBots.end());
        for (const auto& name : cfg.examBots) {
            auto it = std::find_if(roster.begin(), roster.end(), [&](const Personality& p) { return p.name == name; });
            if (it == roster.end()) { err = "unknown exam bot '" + name + "'"; return false; }
            examRoster.push_back(*it);
        }
        for (const auto& p : roster) if (!exam.count(p.name)) trainRoster.push_back(p);
        if (trainRoster.empty()) { err = "every baseline personality is held out as an exam bot; nothing left to train against"; return false; }
        return true;
    }

    // ---- run_config.json -------------------------------------------------------------------------------------
    std::map<std::string, std::string> softSettings() const {
        return {{"iterations", std::to_string(cfg.iterations)}, {"workers", std::to_string(cfg.workers)},
                {"deadline_epoch", std::to_string(cfg.deadlineEpoch)}, {"segment_iters", std::to_string(cfg.segmentIters)},
                {"init_model", cfg.initModel}, {"snapshot_every", std::to_string(cfg.snapshotEvery)},
                {"holdout_eval_every", std::to_string(cfg.holdoutEvalEvery)},
                {"canary_stop_drop", fmtG(cfg.canaryStopDrop)},
                {"canary_stop_ce_delta", fmtG(cfg.canaryStopCeDelta)},
                {"seed_canary_games", std::to_string(cfg.seedCanaryGames)},
                {"seed_canary_min_score", fmtG(cfg.seedCanaryMinScore)},
                {"seed_canary_every", std::to_string(cfg.seedCanaryEvery)},
                {"view_telemetry_examples", std::to_string(cfg.viewTelemetryExamples)}};
    }
    std::string configJson() const {
        std::ostringstream o;
        o << "{\n  \"hard\": {";
        bool first = true;
        for (const auto& kv : T.workDefiningSettings()) {
            o << (first ? "\n    " : ",\n    ") << json::escape(kv.first) << ": " << json::escape(kv.second);
            first = false;
        }
        o << "\n  },\n  \"soft\": {";
        first = true;
        for (const auto& kv : softSettings()) {
            o << (first ? "\n    " : ",\n    ") << json::escape(kv.first) << ": " << json::escape(kv.second);
            first = false;
        }
        o << "\n  }\n}\n";
        return o.str();
    }
    // 0 = same; 2 = differs and not allowed
    int verifyConfig() {
        std::string text;
        if (!fsutil::readFile(path("run_config.json"), text)) return 0;
        json::Value root;
        if (!json::parse(text, root, nullptr)) return 0;
        const json::Value* hard = root.find("hard");
        if (!hard) return 0;
        std::map<std::string, std::string> stored;
        for (const auto& kv : hard->obj) stored[kv.first] = kv.second.asString();
        std::vector<std::string> diffs;
        auto now = T.workDefiningSettings();
        for (const auto& kv : now) {
            auto it = stored.find(kv.first);
            if (it == stored.end()) diffs.push_back(kv.first + ": (not recorded) -> " + kv.second);
            else if (it->second != kv.second) diffs.push_back(kv.first + ": " + it->second + " -> " + kv.second);
        }
        if (diffs.empty()) return 0;
        std::string msg = "run directory '" + dir + "' was created with different work-defining settings:\n";
        for (const auto& d : diffs) msg += "  " + d + "\n";
        if (!cfg.allowConfigChange) {
            err = msg + "Use a new --run-dir, restore the old values, or pass --allow-config-change to continue anyway.";
            return 2;
        }
        say("WARNING: continuing with changed settings (--allow-config-change):\n" + msg);
        appendLineDurable(path("config_changes.log"), "before iteration " + std::to_string(st.nextIteration) + ":\n" + msg);
        return 0;
    }

    // ---- start / resume --------------------------------------------------------------------------------------
    bool newNetwork() {
        std::mt19937 initRng = makeRng(mixSeed(cfg.seed, TAG_INIT));
        net = std::make_unique<Network>(initRng);
        if (!cfg.initModel.empty()) {
            if (!net->load(cfg.initModel)) { err = "cannot load --init-model '" + cfg.initModel + "'"; return false; }
            net->adamT = 0; // a fresh optimizer on warm-started weights
        }
        return true;
    }

    void removeStaleArtifacts() {
        std::error_code ec;
        for (const char* d : {"replay", "model", "champions"}) std::filesystem::remove_all(path(d), ec);
        for (const char* f : {"metrics.csv", "ladder.csv", "arena.csv", "holdout.csv", "views.csv", "seed_canary.csv", "DONE", "state.json", "config_changes.log"}) fsutil::removeFile(path(f));
        for (const char* d : {"replay", "model", "champions"}) fsutil::makeDirs(path(d)); // emptied, not gone
    }

    bool startFresh() {
        removeStaleArtifacts();
        if (!newNetwork()) return false;
        if (!syncEmaToNet()) return false;
        st = TrainState{};
        st.nextIteration = 0;
        if (cfg.gate) {
            ChampionEntry c0;
            c0.id = 0;
            c0.file = "champions/" + champId(0) + ".bin";
            c0.iter = 0;
            c0.parent = -1;
            c0.arch = Network::archTag();
            if (!net->saveAtomic(path(c0.file))) { err = "cannot write " + c0.file; return false; }
            st.champions.push_back(c0);
            st.championId = 0;
            champion = loadNet(path(c0.file));
            if (!champion) { err = "cannot reload the initial champion"; return false; }
        } else {
            st.championId = -1;
        }
        if (!fsutil::writeFileAtomic(path("run_config.json"), configJson())) { err = "cannot write run_config.json"; return false; }
        return true;
    }

    bool prepareHoldoutGuard() {
        if (cfg.holdoutRunDir.empty()) return true;
        if (!cfg.gate) {
            err = "--holdout-run requires the gate; the guard only runs before a promotion";
            return false;
        }
        std::string e;
        if (!loadHoldoutExamples(cfg.holdoutRunDir, cfg.holdoutMaxExamples, cfg.holdoutShards, holdoutExamples, &e)) {
            err = "holdout guard: " + e;
            return false;
        }
        std::string seedPath = cfg.holdoutSeedModel;
        if (seedPath.empty()) {
            if (st.champions.empty()) {
                err = "holdout guard: no initial champion is available to use as the frozen seed";
                return false;
            }
            seedPath = path(st.champions.front().file);
            holdoutSeedId = champId(st.champions.front().id);
        } else {
            namespace fs = std::filesystem;
            if (fs::path(seedPath).is_relative() && fsutil::exists(path(seedPath))) seedPath = path(seedPath);
            holdoutSeedId = fs::path(seedPath).stem().string();
            if (holdoutSeedId.empty()) holdoutSeedId = "seed";
        }
        holdoutSeedPath = seedPath;
        holdoutSeedNet = loadNet(seedPath);
        if (!holdoutSeedNet) {
            err = "holdout guard: cannot load the frozen seed model '" + seedPath + "'";
            return false;
        }
        holdoutSeedMetrics = evaluateHoldout(*holdoutSeedNet, holdoutExamples);
        if (holdoutSeedMetrics.examples <= 0 || holdoutSeedMetrics.policyExamples <= 0) {
            err = "holdout guard: the frozen holdout has no usable value/policy examples";
            return false;
        }
        std::string policy = "holdout is diagnostic only";
        if (cfg.holdoutMinTop1Delta >= 0.0)
            policy += "; top-1 veto >= " + fmtD(holdoutSeedMetrics.top1 + cfg.holdoutMinTop1Delta, 4);
        if (cfg.holdoutMaxValueCeDelta >= 0.0)
            policy += "; value-CE veto <= " + fmtD(holdoutSeedMetrics.valueCE + cfg.holdoutMaxValueCeDelta, 4);
        say("Frozen holdout diagnostic: " + std::to_string(holdoutExamples.size()) + " examples, seed " + holdoutSeedId +
            " (top-1 " + fmtD(holdoutSeedMetrics.top1, 4) + ", value CE " + fmtD(holdoutSeedMetrics.valueCE, 4) +
            "); " + policy);
        ensureSeedHoldoutRow();
        return true;
    }

    // G3's frozen seed teacher. Reuses the holdout seed model when the guard
    // already loaded it; otherwise accepts an explicit --generator-seed-model
    // or falls back to the initial champion. Fail-closed: no silent teacher.
    bool prepareGeneratorSeed() {
        if (cfg.generatorMode != TrainConfig::GeneratorMode::Seed) return true;
        if (holdoutSeedNet) {
            generatorSeed = holdoutSeedNet.get();
        } else if (!cfg.generatorSeedModel.empty()) {
            generatorSeedOwn = loadNet(cfg.generatorSeedModel);
            if (!generatorSeedOwn) {
                err = "generator seed: cannot load '" + cfg.generatorSeedModel + "'";
                return false;
            }
            generatorSeed = generatorSeedOwn.get();
        } else if (!st.champions.empty()) {
            generatorSeedOwn = loadNet(path(st.champions.front().file));
            if (!generatorSeedOwn) {
                err = "generator seed: cannot load the initial champion '" + st.champions.front().file + "'";
                return false;
            }
            generatorSeed = generatorSeedOwn.get();
        } else {
            err = "generator seed: no model available (pass --generator-seed-model)";
            return false;
        }
        say("Generator mode seed: self-play games are learner vs the frozen teacher" +
            std::string(holdoutSeedNet ? " (the holdout seed)" :
                        (!cfg.generatorSeedModel.empty() ? " '" + cfg.generatorSeedModel + "'" : " (initial champion)")));
        return true;
    }

    const ChampionEntry* entryById(int id) const {
        for (const auto& c : st.champions) if (c.id == id) return &c;
        return nullptr;
    }

    bool resume(const std::string& stateText) {
        TrainState s;
        std::string e;
        if (!decodeState(stateText, s, &e)) { err = e; return false; }
        st = s;
        int rc = verifyConfig();
        if (rc != 0) return false;
        std::mt19937 dummy(1);
        net = std::make_unique<Network>(dummy);
        if (!net->loadTrainingState(path(st.trainStateFile))) { err = "cannot load the model state '" + st.trainStateFile + "' (missing, truncated, or from a build with different tensor shapes)"; return false; }
        if (cfg.emaDecay > 0.f) {
            if (!st.emaStateFile.empty()) {
                ema = std::make_unique<Network>(dummy);
                if (!ema->load(path(st.emaStateFile))) {
                    err = "cannot load the EMA state '" + st.emaStateFile + "' (missing or truncated)";
                    return false;
                }
            } else if (!syncEmaToNet()) {
                return false;
            }
        }
        if (cfg.gate) {
            const ChampionEntry* ce = entryById(st.championId);
            if (!ce) { err = "state.json names champion " + std::to_string(st.championId) + " which is not in its champion list"; return false; }
            if (ce->arch != Network::archTag()) { err = "champion " + champId(ce->id) + " was written by a build with different tensor shapes (" + ce->arch + ")"; return false; }
            champion = loadNet(path(ce->file));
            if (!champion) { err = "cannot load champion file " + ce->file; return false; }
        }
        // The replay window: the last replayIters committed shards, in order.
        for (int i = std::max(0, st.nextIteration - cfg.replayIters); i < st.nextIteration; i++) {
            std::string bytes;
            Shard sh;
            sh.iter = i;
            if (!fsutil::readFile(path("replay/" + numbered("iter_", i, ".bin")), bytes) || !decodeShard(bytes, sh.ex)) {
                err = "replay shard for iteration " + std::to_string(i) + " is missing or corrupt";
                return false;
            }
            window.push_back(std::move(sh));
        }
        truncateCsvToIter(path("metrics.csv"), st.nextIteration);
        truncateCsvToIter(path("ladder.csv"), st.nextIteration);
        truncateCsvToIter(path("holdout.csv"), st.nextIteration, /*inclusive=*/true);
        truncateCsvToIter(path("views.csv"), st.nextIteration, /*inclusive=*/true);
        truncateCsvToIter(path("seed_canary.csv"), st.nextIteration, /*inclusive=*/true);
        cleanOrphans();
        return true;
    }

    // Files a killed iteration may have left behind: shards from iterations that never committed, superseded model
    // states, champions the state does not know, half-written temp files.
    void cleanOrphans() {
        namespace fs = std::filesystem;
        std::error_code ec;
        auto sweep = [&](const std::string& d, const std::function<bool(const std::string&)>& keep) {
            if (!fs::exists(d, ec)) return;
            std::vector<fs::path> doomed;
            for (auto& ent : fs::directory_iterator(d, ec)) {
                std::string name = ent.path().filename().string();
                if (name.size() > 4 && name.substr(name.size() - 4) == ".tmp") { doomed.push_back(ent.path()); continue; }
                if (!keep(name)) doomed.push_back(ent.path());
            }
            for (auto& p : doomed) fs::remove(p, ec);
        };
        const int lo = std::max(0, st.nextIteration - cfg.replayIters);
        sweep(path("replay"), [&](const std::string& n) {
            int it = std::atoi(n.c_str() + std::min<size_t>(5, n.size()));
            return n.rfind("iter_", 0) == 0 && it >= lo && it < st.nextIteration;
        });
        const std::string curTrain = fs::path(st.trainStateFile).filename().string();
        const std::string curEma = fs::path(st.emaStateFile).filename().string();
        sweep(path("model"), [&](const std::string& n) {
            if (n.rfind("train_", 0) == 0) return n == curTrain;
            if (n.rfind("ema_", 0) == 0) return n == curEma;
            return true; // candidate.bin / champion.bin are derived files, rewritten every commit
        });
        std::set<std::string> champFiles;
        for (const auto& c : st.champions) champFiles.insert(fs::path(c.file).filename().string());
        sweep(path("champions"), [&](const std::string& n) { return champFiles.count(n) > 0; });
    }

    // ---- self-play -------------------------------------------------------------------------------------------
    struct GameOutcome {
        EndCondition end = EndCondition::Ongoing;
        std::vector<TrainingExample> examples;
        int plies = 0;
        char kind = 's'; // s self-play, b baseline, t TS engine
        bool discarded = false;
        double seconds = 0.0;
        Board finalBoard; // P2.4: terminal position, copied only when the option is on
    };

    TsBridge* bridgeFor(int worker) {
        auto& b = tsBridges[static_cast<size_t>(worker)];
        if (!b) b = std::make_unique<TsBridge>(cfg.tsBridge);
        if (!b->running()) {
            std::string e;
            if (!b->start(&e)) throw TsBridgeError("cannot start the TS engine bridge: " + e);
        }
        return b.get();
    }

    GameOutcome playTrainingGame(int iter, int g, int worker, const SearchConfig& sc) {
        GameOutcome out;
        auto t0 = Clock::now();
        std::mt19937 rng = makeRng(mixSeed(cfg.seed, TAG_SELFPLAY, static_cast<uint64_t>(iter), static_cast<uint64_t>(g)));
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        const double c1 = coin(rng), c2 = coin(rng); // always drawn, so the stream never depends on the fractions
        const bool vsTs = cfg.tsOpponentFraction > 0.0 && c1 < cfg.tsOpponentFraction;
        const bool vsBaseline = !vsTs && c2 < cfg.baselineFraction;
        const bool learnerIsRed = (g % 2 == 0);
        const uint64_t seedA = next64(rng), seedB = next64(rng), pick = next64(rng);
        Network* teacher = const_cast<Network*>(generator());
        Network* candidate = net.get();
        // P2.1: the learner can generate its own data, while the champion still
        // provides anchors. With gate off there is no separate teacher, so all
        // modes collapse to the learner (the historical --no-gate behaviour).
        Network* learnerNet = (cfg.generatorMode == TrainConfig::GeneratorMode::Champion) ? teacher : candidate;
        Network* redNet = learnerNet;
        Network* blackNet = learnerNet;
        SearchConfig teacherSc = sc;
        if (cfg.teacherOmniscient) {
            teacherSc.omniscient = true;
            // A privileged teacher should not mix a fogged root prior with
            // omniscient leaves; use the concrete root world too.
            teacherSc.fogRootPriors = false;
        }
        if (!vsTs && !vsBaseline && cfg.generatorMode == TrainConfig::GeneratorMode::Mix) {
            // Drawn only in Mix mode, so Champion/Learner runs keep their old
            // RNG stream bit-for-bit. The three shares sum to <= 1; any
            // remainder is a champion-vs-champion anchor.
            const uint32_t u = static_cast<uint32_t>(rng() % 10000u);
            const double f = static_cast<double>(u) / 10000.0;
            const double learnerShare = std::max(0.0, std::min(1.0, cfg.generatorLearnerShare));
            const double championShare = std::max(0.0, std::min(1.0 - learnerShare, cfg.generatorChampionShare));
            if (f < learnerShare) {
                redNet = blackNet = candidate; // true learner self-play
            } else if (f < learnerShare + championShare) {
                // Learner-vs-champion anchor: learner takes its usual colour.
                if (learnerIsRed) { redNet = candidate; blackNet = teacher; }
                else { redNet = teacher; blackNet = candidate; }
            } else {
                redNet = blackNet = teacher; // champion anchor
            }
        } else if (!vsTs && !vsBaseline && cfg.generatorMode == TrainConfig::GeneratorMode::Seed) {
            // Learner always plays its usual colour; the other side is the
            // frozen seed. The learner records training data either way.
            if (learnerIsRed) { redNet = candidate; blackNet = teacher; }
            else { redNet = teacher; blackNet = candidate; }
        }
        const Faction learnerF = learnerIsRed ? Faction::Red : Faction::Black;
        const Faction oppF = otherFaction(learnerF);
        std::mt19937 driver = makeRng(next64(rng));
        try {
            if (vsTs) {
                out.kind = 't';
                TsActorOptions to;
                to.imitate = cfg.tsImitate;
                to.imitationKeepProb = cfg.tsImitationKeepFraction;
                to.labelSmoothing = cfg.tsLabelSmoothing;
                to.fast = cfg.tsBridge.fast;
                AIActor learner(learnerF, learnerNet, sc, seedA);
                TsEngineActor opp(oppF, bridgeFor(worker), to, seedB);
                out.end = learnerIsRed ? playGame(learner, opp, driver, out.examples, cfg.maxPlies, T.cancelFlag, &out.plies, cfg.auxFinalTargets ? &out.finalBoard : nullptr)
                                       : playGame(opp, learner, driver, out.examples, cfg.maxPlies, T.cancelFlag, &out.plies, cfg.auxFinalTargets ? &out.finalBoard : nullptr);
            } else if (vsBaseline) {
                out.kind = 'b';
                const Personality& p = trainRoster[pick % trainRoster.size()];
                AIActor learner(learnerF, learnerNet, sc, seedA);
                BaselineActor opp(oppF, p, seedB);
                out.end = learnerIsRed ? playGame(learner, opp, driver, out.examples, cfg.maxPlies, T.cancelFlag, &out.plies, cfg.auxFinalTargets ? &out.finalBoard : nullptr)
                                       : playGame(opp, learner, driver, out.examples, cfg.maxPlies, T.cancelFlag, &out.plies, cfg.auxFinalTargets ? &out.finalBoard : nullptr);
            } else {
                out.kind = 's';
                const SearchConfig& redSc = (redNet == teacher && cfg.teacherOmniscient) ? teacherSc : sc;
                const SearchConfig& blackSc = (blackNet == teacher && cfg.teacherOmniscient) ? teacherSc : sc;
                AIActor red(Faction::Red, redNet, redSc, seedA), black(Faction::Black, blackNet, blackSc, seedB);
                out.end = playGame(red, black, driver, out.examples, cfg.maxPlies, T.cancelFlag, &out.plies, cfg.auxFinalTargets ? &out.finalBoard : nullptr);
            }
        } catch (const TsBridgeError& e) {
            // The engine's per-game state is gone: whatever happened after the failure was not the TS engine
            // playing. Discard the game (and its examples); the next TS game restarts the bridge.
            if (!cfg.quiet) std::cerr << "[warn] game " << g + 1 << " vs TS engine discarded: " << e.what() << "\n";
            out.discarded = true;
            out.examples.clear();
        }
        if (out.end == EndCondition::AbortedPlyLimit) { out.discarded = true; out.examples.clear(); }
        if (!out.discarded) {
            backfillOutcome(out.examples, out.end, cfg.valueSearchMix);
            if (cfg.auxFinalTargets) backfillFinalAuxTargets(out.examples, out.finalBoard);
        }
        out.seconds = secondsSince(t0);
        return out;
    }

    // ---- training --------------------------------------------------------------------------------------------
    struct TrainStats {
        Network::LossBreakdown loss;
        long long samples = 0;
    };

    TrainStats trainOnWindow(int iter) {
        TrainStats ts;
        std::vector<size_t> cum;
        size_t total = 0;
        for (const auto& sh : window) { total += sh.ex.size(); cum.push_back(total); }
        if (total == 0) return ts;
        std::mt19937 rng = makeRng(mixSeed(cfg.seed, TAG_TRAIN, static_cast<uint64_t>(iter)));
        const float stepLr = trainingLearningRate(cfg, iter);
        std::uniform_int_distribution<size_t> pickIdx(0, total - 1);
        std::vector<TrainingExample> mirrored(static_cast<size_t>(cfg.batchSize));
        Network::LossBreakdown sum;
        long long n = 0;
        // Data-parallel shards: minibatch slot b is worked by shard b/chunkSize. Shard boundaries
        // and the shard-order gradient combine below are FIXED, so results are identical for any
        // thread count; shards == 1 reduces to the original serial loop bit-for-bit.
        const int shards = std::max(1, std::min(cfg.trainShards, cfg.batchSize));
        const int chunkSize = (cfg.batchSize + shards - 1) / shards;
        std::vector<Network> partials;
        if (shards > 1) {
            partials.resize(static_cast<size_t>(shards));
            for (auto& p : partials) { p = *net; p.zeroGradients(); }
        }
        std::vector<Network::LossBreakdown> shardLoss(static_cast<size_t>(shards));
        for (int step = 0; step < cfg.trainSteps; step++) {
            // Draw the whole minibatch first (serially): the RNG stream stays identical to the
            // single-shard trainer regardless of shard count.
            std::vector<const TrainingExample*> batch(static_cast<size_t>(cfg.batchSize));
            for (int b = 0; b < cfg.batchSize; b++) {
                size_t r = pickIdx(rng);
                size_t s = static_cast<size_t>(std::upper_bound(cum.begin(), cum.end(), r) - cum.begin());
                size_t within = r - (s == 0 ? 0 : cum[s - 1]);
                const TrainingExample* ex = &window[s].ex[within];
                if (cfg.symmetry && (rng() & 1u)) {
                    mirrored[static_cast<size_t>(b)] = mirrorExample(*ex);
                    ex = &mirrored[static_cast<size_t>(b)];
                }
                batch[static_cast<size_t>(b)] = ex;
            }
            Network::LossWeights lossW;
            lossW.value = cfg.lossValue;
            lossW.tacticalPolicy = cfg.lossTactical;
            lossW.strategicPolicy = cfg.lossStrategic;
            lossW.gate = cfg.lossGate;
            lossW.material = cfg.lossMaterial;
            lossW.territory = cfg.lossTerritory;
            lossW.phase = cfg.lossPhase;
            if (shards == 1) {
                for (int b = 0; b < cfg.batchSize; b++) {
                    const TrainingExample* ex = batch[static_cast<size_t>(b)];
                    Network::LossBreakdown bd;
                    net->accumulateGradients(ex->sparse, ex->global, targetsOf(*ex), lossW, &bd);
                    sum.total += bd.total; sum.value += bd.value; sum.tacticalPolicy += bd.tacticalPolicy;
                    sum.strategicPolicy += bd.strategicPolicy; sum.gate += bd.gate; sum.material += bd.material;
                    sum.territory += bd.territory; sum.phase += bd.phase;
                    n++;
                }
            } else {
                for (auto& sl : shardLoss) sl = Network::LossBreakdown{};
                parallelFor(shards, shards, nullptr, [&](int k, int /*worker*/) {
                    Network& p = partials[static_cast<size_t>(k)];
                    // Refresh the per-shard forward copy from the CURRENT net before every
                    // step. Without this, all trainSteps Adam steps after the first evaluate
                    // the same iteration-start weights, so a 300-step iteration applies a
                    // nearly constant stale gradient 300 times (the observed v4 policy-head
                    // collapse). The copy runs inside the parallel region: each shard owns
                    // its partial and only reads `*net`.
                    p.copyWeightsFrom(*net);
                    p.zeroGradients();
                    const int lo = k * chunkSize;
                    const int hi = std::min(cfg.batchSize, lo + chunkSize);
                    Network::LossBreakdown bd;
                    for (int b = lo; b < hi; b++) {
                        const TrainingExample* ex = batch[static_cast<size_t>(b)];
                        p.accumulateGradients(ex->sparse, ex->global, targetsOf(*ex), lossW, &bd);
                    }
                    shardLoss[static_cast<size_t>(k)] = bd;
                });
                // Fixed shard order for both gradients and loss sums: bit-identical for any
                // thread count (each shard's slots never move between calls).
                for (int k = 0; k < shards; k++) net->consumeGradientsFrom(partials[static_cast<size_t>(k)]);
                for (int k = 0; k < shards; k++) {
                    const Network::LossBreakdown& bd = shardLoss[static_cast<size_t>(k)];
                    sum.total += bd.total; sum.value += bd.value; sum.tacticalPolicy += bd.tacticalPolicy;
                    sum.strategicPolicy += bd.strategicPolicy; sum.gate += bd.gate; sum.material += bd.material;
                    sum.territory += bd.territory; sum.phase += bd.phase;
                }
                n += cfg.batchSize;
            }
            net->applyGradients(stepLr, cfg.batchSize);
            if (cfg.emaDecay > 0.f && ema) ema->updateEmaFrom(*net, cfg.emaDecay);
        }
        if (n > 0) {
            float inv = 1.0f / static_cast<float>(n);
            ts.loss.total = sum.total * inv; ts.loss.value = sum.value * inv; ts.loss.tacticalPolicy = sum.tacticalPolicy * inv;
            ts.loss.strategicPolicy = sum.strategicPolicy * inv; ts.loss.gate = sum.gate * inv; ts.loss.material = sum.material * inv;
            ts.loss.territory = sum.territory * inv; ts.loss.phase = sum.phase * inv;
        }
        ts.samples = n;
        return ts;
    }

    // ---- gate, pool, exam ------------------------------------------------------------------------------------
    // Direct-play stability canary. Unlike the frozen holdout, this measures
    // the objective we actually care about: paired games against the frozen
    // seed. It is deliberately cheaper than the 400-game promotion arena and
    // runs at fixed iteration checkpoints so a long arm cannot silently drift
    // below the seed between promotions.
    struct SeedCanaryOutcome {
        bool ran = false, finished = true;
        int games = 0;
        double score = 0.0, lower = 0.0;
    };

    SeedCanaryOutcome runSeedCanary(int iter) {
        SeedCanaryOutcome co;
        if (cfg.seedCanaryGames <= 0 || !holdoutSeedNet) return co;
        int n = cfg.seedCanaryGames;
        n += n % 2;
        if (n < 2) return co;
        PlayerSpec me{"candidate", evalNet(), {}, {}};
        PlayerSpec seedSpec{holdoutSeedId, holdoutSeedNet.get(), {}, {}};
        auto games = playMatchGames(me, seedSpec,
                                    mixSeed(cfg.seed, TAG_SEED_CANARY, static_cast<uint64_t>(iter)), 0, n,
                                    matchConfig());
        if (cancelled()) { co.finished = false; return co; }
        MatchTally t;
        for (const auto& g : games) t.add(g);
        co.ran = true;
        co.games = t.games;
        co.score = t.mean();
        co.lower = t.games > 0
            ? t.mean() - 1.645 * std::sqrt(regularizedVariance(t) / static_cast<double>(t.games))
            : 0.0;
        return co;
    }

    struct GateOutcome {
        bool ran = false, promoted = false, finished = true;
        bool guardRan = false, guardPassed = true, seedArenaRan = false;
        int games = 0;
        double score = 0.5, llr = 0.0;
        std::string verdict = "none", vetoedBy, guardReason;
        HoldoutMetrics holdout, seedHoldout;
        int seedArenaGames = 0;
        double seedArenaScore = 0.5, seedArenaLower = 0.0;
        std::vector<LadderRow> rows; // candidate games, identity filled in once the verdict is known
        std::vector<std::pair<std::string, MatchGame>> pending; // (opponent id, game)
    };

    void addPending(GateOutcome& go, const std::string& oppId, const std::vector<MatchGame>& games) {
        for (const auto& g : games) go.pending.push_back({oppId, g});
    }

    GateOutcome runGate(int iter) {
        GateOutcome go;
        go.ran = true;
        const ChampionEntry* ce = entryById(st.championId);
        PlayerSpec cand{"cand", evalNet(), {}, {}};
        PlayerSpec champ{champId(st.championId), champion.get(), {}, {}};
        MatchConfig mc = matchConfig();
        const uint64_t base = mixSeed(cfg.seed, TAG_GATE, static_cast<uint64_t>(iter));
        MatchTally tally;
        SprtVerdict verdict = SprtVerdict::Continue;
        int played = 0;
        const int round = std::max(2, cfg.gateRoundGames - (cfg.gateRoundGames % 2));
        while (played < cfg.gateMaxGames && verdict == SprtVerdict::Continue) {
            int n = std::min(round, cfg.gateMaxGames - played);
            n -= n % 2;
            if (n <= 0) break;
            auto games = playMatchGames(cand, champ, base, played, n, mc);
            if (cancelled()) { go.finished = false; return go; }
            for (const auto& g : games) tally.add(g);
            addPending(go, champ.id, games);
            played += n;
            go.llr = sprtLlr(tally, cfg.sprt);
            verdict = sprtVerdict(go.llr, cfg.sprt);
        }
        go.games = tally.games;
        go.score = tally.mean();
        go.verdict = verdict == SprtVerdict::AcceptH1 ? "accept_h1" : verdict == SprtVerdict::AcceptH0 ? "accept_h0" : "undecided";
        if (verdict != SprtVerdict::AcceptH1) return go;

        // Beat the champion — now make sure it did not forget how to beat older champions or the training bots.
        std::mt19937 prng = makeRng(mixSeed(cfg.seed, TAG_POOL, static_cast<uint64_t>(iter)));
        std::vector<const ChampionEntry*> older;
        for (auto it = st.champions.rbegin(); it != st.champions.rend(); ++it)
            if (it->id != st.championId) older.push_back(&*it);
        std::vector<const ChampionEntry*> chosen;
        for (size_t i = 0; i < older.size() && static_cast<int>(i) < cfg.poolRecent; i++) chosen.push_back(older[i]);
        std::vector<const ChampionEntry*> rest(older.begin() + static_cast<long>(std::min<size_t>(cfg.poolRecent, older.size())), older.end());
        for (int k = 0; k < cfg.poolOld && !rest.empty(); k++) {
            size_t j = prng() % rest.size();
            chosen.push_back(rest[j]);
            rest.erase(rest.begin() + static_cast<long>(j));
        }
        (void)ce;
        int tag = 0;
        for (const ChampionEntry* oc : chosen) {
            tag++;
            if (oc->arch != Network::archTag()) { say("  pool: skipping " + champId(oc->id) + " (different tensor shapes)"); continue; }
            auto onet = loadNet(path(oc->file));
            if (!onet) { say("  pool: cannot load " + oc->file + ", skipped"); continue; }
            PlayerSpec opp{champId(oc->id), onet.get(), {}, {}};
            auto games = playMatchGames(cand, opp, mixSeed(cfg.seed, TAG_VETO, static_cast<uint64_t>(iter), static_cast<uint64_t>(tag)), 0, cfg.vetoGames, mc);
            if (cancelled()) { go.finished = false; return go; }
            MatchTally t;
            for (const auto& g : games) t.add(g);
            addPending(go, opp.id, games);
            double z = scoreZ(t);
            if (z < -cfg.vetoZ && go.vetoedBy.empty()) go.vetoedBy = opp.id;
        }
        std::vector<Personality> anchors = trainRoster;
        for (int k = 0; k < cfg.poolAnchors && !anchors.empty(); k++) {
            size_t j = prng() % anchors.size();
            Personality p = anchors[j];
            anchors.erase(anchors.begin() + static_cast<long>(j));
            tag++;
            PlayerSpec opp{"bot:" + p.name, nullptr, p, {}};
            auto games = playMatchGames(cand, opp, mixSeed(cfg.seed, TAG_VETO, static_cast<uint64_t>(iter), static_cast<uint64_t>(tag)), 0, cfg.vetoGames, mc);
            if (cancelled()) { go.finished = false; return go; }
            MatchTally t;
            for (const auto& g : games) t.add(g);
            addPending(go, opp.id, games);
            double z = scoreZ(t);
            if (z < -cfg.vetoZ && go.vetoedBy.empty()) go.vetoedBy = opp.id;
        }
        go.promoted = go.vetoedBy.empty();
        if (!go.vetoedBy.empty()) go.verdict = "vetoed";
        if (!go.promoted) return go;

        // Frozen-holdout guard: the champion pool and training-bot veto only see the current league. This
        // compares the candidate with a fixed reference model on positions it has never trained on, so a run
        // cannot promote its way out of a regression by beating progressively weaker champions.
        if (!holdoutExamples.empty()) {
            go.guardRan = true;
            go.holdout = evaluateHoldout(*evalNet(), holdoutExamples);
            go.seedHoldout = holdoutSeedMetrics;
            std::string reason;
            if (!holdoutGuardPasses(go.holdout, go.seedHoldout, cfg.holdoutMinTop1Delta,
                                    cfg.holdoutMaxValueCeDelta, &reason)) {
                go.promoted = false;
                go.guardPassed = false;
                go.guardReason = reason;
                go.verdict = "holdout_veto";
                return go;
            }
            go.guardReason = "pass";
        }

        // Seed non-inferiority arena: 400 paired games against the frozen start model. The lower one-sided
        // 95% bound must clear seedArenaMinScore; this is deliberately less strict than the SPRT gate because
        // its job is to catch a catastrophic regression, not to prove an improvement.
        // Skip only when the current champion *is* the frozen seed (first
        // promotion in a fresh run): the 400-game gate just measured exactly
        // that pairing, so playing it again would spend games for nothing.
        bool championIsSeed = false;
        if (const ChampionEntry* cce = entryById(st.championId))
            championIsSeed = (path(cce->file) == holdoutSeedPath);
        if (cfg.seedArenaGames > 0 && holdoutSeedNet && !championIsSeed) {
            int n = cfg.seedArenaGames;
            n += n % 2;
            if (n >= 2) {
                PlayerSpec seedSpec{holdoutSeedId, holdoutSeedNet.get(), {}, {}};
                auto games = playMatchGames(cand, seedSpec, mixSeed(cfg.seed, TAG_SEED_ARENA, static_cast<uint64_t>(iter)), 0, n, mc);
                if (cancelled()) { go.finished = false; return go; }
                MatchTally t;
                for (const auto& g : games) t.add(g);
                addPending(go, seedSpec.id, games);
                go.seedArenaRan = true;
                go.seedArenaGames = t.games;
                go.seedArenaScore = t.mean();
                go.seedArenaLower = t.games > 0
                    ? t.mean() - 1.645 * std::sqrt(regularizedVariance(t) / static_cast<double>(t.games))
                    : 0.0;
                if (go.seedArenaLower < cfg.seedArenaMinScore) {
                    go.promoted = false;
                    go.guardPassed = false;
                    go.guardReason = "seed arena lower 95% bound " + fmtD(go.seedArenaLower, 4) + " < " +
                                     fmtD(cfg.seedArenaMinScore, 4);
                    go.verdict = "seed_veto";
                    return go;
                }
                if (go.guardReason.empty() || go.guardReason == "pass") go.guardReason = "pass";
            }
        }
        return go;
    }

    struct ExamOutcome {
        bool ran = false, finished = true;
        double score = 0.0;
        std::string subject;
        std::vector<LadderRow> rows;
    };

    ExamOutcome runExam(int iter, int rowIter, const Network* subject, const std::string& subjectId) {
        ExamOutcome eo;
        if (cfg.examBots.empty() || cfg.examGames <= 0) return eo;
        eo.ran = true;
        eo.subject = subjectId;
        MatchConfig mc = matchConfig();
        PlayerSpec me{subjectId, subject, {}, {}};
        double sum = 0.0;
        int nBots = 0;
        for (size_t b = 0; b < examRoster.size(); b++) {
            PlayerSpec bot{"bot:" + examRoster[b].name, nullptr, examRoster[b], {}};
            auto games = playMatchGames(me, bot, mixSeed(cfg.seed, TAG_EXAM, static_cast<uint64_t>(iter), static_cast<uint64_t>(b)), 0, cfg.examGames, mc);
            if (cancelled()) { eo.finished = false; return eo; }
            MatchTally t;
            for (const auto& g : games) {
                t.add(g);
                eo.rows.push_back({rowIter, subjectId, bot.id, g.scoreA});
            }
            sum += t.mean();
            nBots++;
        }
        eo.score = nBots ? sum / nBots : 0.0;
        return eo;
    }

    void appendLadder(const std::vector<LadderRow>& rows) {
        const std::string p = path("ladder.csv");
        if (!fsutil::exists(p)) appendLineDurable(p, "iter,a,b,score_a");
        for (const auto& r : rows) appendLineDurable(p, std::to_string(r.iter) + "," + r.a + "," + r.b + "," + fmtD(r.scoreA, 1));
    }

    // Row 0 of holdout.csv is the frozen seed itself, so a report can compare
    // every candidate against it without parsing the run's log.
    void ensureSeedHoldoutRow() {
        const std::string p = path("holdout.csv");
        std::string existing;
        if (fsutil::exists(p)) fsutil::readFile(p, existing);
        if (existing.rfind("0,", 0) == 0 || existing.find("\n0,") != std::string::npos) return;
        if (existing.empty())
            appendLineDurable(p, "iter,top1,value_ce,top1_delta,value_ce_delta,examples,guard");
        appendLineDurable(p, "0," + fmtD(holdoutSeedMetrics.top1, 4) + "," + fmtD(holdoutSeedMetrics.valueCE, 4) +
                                 ",0.0000,0.0000," + std::to_string(holdoutSeedMetrics.examples) + ",seed");
    }

    // Per-view / per-perspective canary sidecar. The policy regression in
    // run03 was not uniform across fog vs concrete or own vs opponent turns;
    // this keeps those four series visible without changing metrics.csv.
    void appendViewTelemetry(int iter) {
        if (cfg.viewTelemetryExamples == 0) return;
        const std::string p = path("views.csv");
        if (!fsutil::exists(p)) appendLineDurable(p, "iter,view,n,top1,value_ce");
        struct V { const char* name; int mode; int turn; };
        static const V views[] = {{"fog_own", 0, 0}, {"fog_opp", 0, 1}, {"concrete_own", 1, 0}, {"concrete_opp", 1, 1}};
        const int cap = cfg.viewTelemetryExamples;
        for (const V& v : views) {
            std::vector<const TrainingExample*> sub;
            sub.reserve(static_cast<size_t>(std::max(0, cap)));
            for (const TrainingExample& ex : holdoutExamples) {
                if (static_cast<int>(ex.inputMode) != v.mode || static_cast<int>(ex.turnView) != v.turn) continue;
                sub.push_back(&ex);
                if (cap > 0 && static_cast<int>(sub.size()) >= cap) break;
            }
            if (sub.size() < 16) continue;
            const HeldOut h = evalHeldOut(*evalNet(), sub);
            if (h.policyN < 16) continue; // a view with no policy targets has no top-1 to report
            appendLineDurable(p, std::to_string(iter) + "," + v.name + "," + std::to_string(h.policyN) + "," +
                                     fmtD(h.top1, 4) + "," + fmtD(h.valueCE, 4));
        }
    }

    void appendHoldout(int iter, const HoldoutMetrics& h) {
        const std::string p = path("holdout.csv");
        if (!fsutil::exists(p))
            appendLineDurable(p, "iter,top1,value_ce,top1_delta,value_ce_delta,examples,guard");
        const double dTop = h.top1 - holdoutSeedMetrics.top1;
        const double dCe = h.valueCE - holdoutSeedMetrics.valueCE;
        std::string verdict = "ok";
        std::string why;
        if (!holdoutGuardPasses(h, holdoutSeedMetrics, cfg.holdoutMinTop1Delta, cfg.holdoutMaxValueCeDelta, &why))
            verdict = "fail:" + why;
        appendLineDurable(p, std::to_string(iter) + "," + fmtD(h.top1, 4) + "," + fmtD(h.valueCE, 4) + "," +
                                 fmtD(dTop, 4) + "," + fmtD(dCe, 4) + "," + std::to_string(h.examples) + "," + verdict);
    }

    // Elo of `id` relative to the first exam bot (fixed at 0), from every committed + just-written arena game.
    bool eloOf(const std::string& id, double& elo) const {
        std::vector<LadderRow> rows;
        auto csv = readCsv(path("ladder.csv"));
        for (size_t i = 1; i < csv.size(); i++) {
            if (csv[i].size() < 4) continue;
            if (csv[i][1].rfind("rej@", 0) == 0 || csv[i][2].rfind("rej@", 0) == 0) continue; // rejected candidates are not players
            rows.push_back({std::atoi(csv[i][0].c_str()), csv[i][1], csv[i][2], std::atof(csv[i][3].c_str())});
        }
        const std::string anchor = cfg.examBots.empty() ? champId(0) : "bot:" + cfg.examBots[0];
        auto ratings = fitBradleyTerry(rows, anchor);
        auto it = ratings.find(id);
        if (it == ratings.end()) return false;
        elo = it->second;
        return true;
    }

    // ---- P0.1 direct candidate-vs-champion arena -------------------------------------------------------------
    struct DirectArenaOutcome {
        bool ran = false, finished = true;
        int games = 0;
        double score = 0.5;
    };

    DirectArenaOutcome runDirectArena(int iter) {
        DirectArenaOutcome ao;
        if (cfg.directArenaEvery <= 0 || cfg.directArenaGames <= 0 || !cfg.gate || !champion) return ao;
        const int completed = iter + 1;
        if (completed % cfg.directArenaEvery != 0 && completed < cfg.iterations) return ao;
        int n = cfg.directArenaGames;
        n += n % 2; // alternate colours in pairs
        if (n <= 0) return ao;
        PlayerSpec cand{"net@" + numbered("", iter, ""), evalNet(), {}, {}};
        PlayerSpec champ{champId(st.championId), champion.get(), {}, {}};
        auto games = playMatchGames(cand, champ, mixSeed(cfg.seed, TAG_ARENA, static_cast<uint64_t>(iter)), 0, n, matchConfig());
        if (cancelled()) { ao.finished = false; return ao; }
        MatchTally t;
        for (const auto& g : games) t.add(g);
        ao.ran = true;
        ao.games = t.games;
        ao.score = t.mean();
        const std::string p = path("arena.csv");
        if (!fsutil::exists(p)) appendLineDurable(p, "iter,candidate,champion,games,score");
        appendLineDurable(p, std::to_string(iter) + "," + cand.id + "," + champ.id + "," +
                                 std::to_string(ao.games) + "," + fmtD(ao.score, 4));
        return ao;
    }

    bool resetLearnerToChampion() {
        if (!cfg.gate || !champion) return true;
        const ChampionEntry* ce = entryById(st.championId);
        if (!ce) { err = "cannot reset learner: state names no current champion"; return false; }
        if (!net->load(path(ce->file))) { err = "cannot reset learner: cannot load " + ce->file; return false; }
        net->adamT = 0; // a fresh optimiser on the champion's weights
        return syncEmaToNet();
    }

    bool resetLearnerToBest() {
        std::string rel = st.bestLearnerFile;
        if (rel.empty() && cfg.gate) {
            const ChampionEntry* ce = entryById(st.championId);
            if (ce) rel = ce->file;
        }
        if (rel.empty()) return true;
        if (!net->load(path(rel))) {
            // A best-checkpoint may have been pruned by an older build. Falling
            // back to the current champion is safer than refusing to resume.
            say("  warning: best learner '" + rel + "' is missing; falling back to the current champion");
            return resetLearnerToChampion();
        }
        net->adamT = 0;
        return syncEmaToNet();
    }

    // Save the candidate that produced `go` if it is the strongest gate result
    // seen so far. Called before any reset-to-best, so the saved weights are
    // exactly the ones the gate measured.
    bool updateBestLearner(int iter, const GateOutcome& go, TrainState& next) {
        if (!cfg.gate || !go.ran || go.games <= 0) return true;
        if (go.promoted) {
            // The promoted candidate is the new champion; point at that file
            // instead of making a second copy.
            if (!next.champions.empty()) {
                next.bestLearnerFile = next.champions.back().file;
                next.bestGateScore = go.score;
                next.bestLearnerIter = iter + 1;
            }
            return true;
        }
        // A vetoed or guard-rejected candidate regressed against the frozen reference; it should not become
        // the reset target just because its champion score was high.
        if (!go.vetoedBy.empty() || !go.guardPassed) return true;
        if (!st.bestLearnerFile.empty() && go.score <= st.bestGateScore) return true;
        // Versioned, like train_*.bin: a crash between this save and the
        // state commit must not overwrite the previous best checkpoint.
        const std::string rel = "model/" + numbered("best_learner_", iter + 1, ".bin");
        if (!evalNet()->saveAtomic(path(rel))) { err = "cannot write " + rel; return false; }
        next.bestLearnerFile = rel;
        next.bestGateScore = go.score;
        next.bestLearnerIter = iter + 1;
        return true;
    }

    // ---- one iteration ---------------------------------------------------------------------------------------
    // Returns 0 = committed, 1 = cancelled (nothing committed), -1 = error.
    int runIteration(int iter) {
        const auto tIter = Clock::now();
        Row row;
        row.addI("iter", iter);

        // S2: optionally start every iteration from the current champion. This
        // is deliberately before self-play so the generated data comes from
        // the reset policy and the gate measures only this iteration's update.
        if (cfg.resetToChampionEveryIter && cfg.gate && !resetLearnerToChampion()) return -1;

        // 1. self-play ---------------------------------------------------------------------------------------
        const auto tSelf = Clock::now();
        const int G = cfg.gamesPerIter;
        std::vector<GameOutcome> outs(static_cast<size_t>(G));
        if (cfg.tsOpponentFraction > 0.0 && tsBridges.size() != static_cast<size_t>(std::max(1, cfg.workers)))
            tsBridges.resize(static_cast<size_t>(std::max(1, cfg.workers)));
        const SearchConfig sc = selfplaySearch();
        parallelFor(G, cfg.workers, T.cancelFlag, [&](int i, int w) { outs[static_cast<size_t>(i)] = playTrainingGame(iter, i, w, sc); });
        if (cancelled()) return 1;
        const double tSelfS = secondsSince(tSelf);

        int nSelf = 0, nBase = 0, nTs = 0, redW = 0, blackW = 0, dMut = 0, dIna = 0, aborted = 0;
        long long plies = 0;
        int counted = 0;
        std::vector<TrainingExample> shard;
        for (auto& o : outs) {
            if (o.discarded) { aborted++; continue; }
            (o.kind == 's' ? nSelf : o.kind == 'b' ? nBase : nTs)++;
            if (o.end == EndCondition::RedWins) redW++;
            else if (o.end == EndCondition::BlackWins) blackW++;
            else if (o.end == EndCondition::DrawMutual) dMut++;
            else dIna++;
            plies += o.plies;
            counted++;
            for (auto& ex : o.examples) shard.push_back(std::move(ex));
        }

        // 2. held-out loss on the fresh games, then train ---------------------------------------------------------
        std::vector<const TrainingExample*> probe;
        const size_t stride = std::max<size_t>(1, shard.size() / 1024);
        for (size_t i = 0; i < shard.size(); i += stride) probe.push_back(&shard[i]);
        const HeldOut ho = evalHeldOut(*net, probe);

        Shard sh;
        sh.iter = iter;
        sh.ex = std::move(shard);
        const size_t newExamples = sh.ex.size();
        window.push_back(std::move(sh));
        while (static_cast<int>(window.size()) > cfg.replayIters) window.pop_front();
        size_t poolSize = 0;
        for (const auto& s : window) poolSize += s.ex.size();

        const auto tTrain = Clock::now();
        TrainStats ts = trainOnWindow(iter);
        const double tTrainS = secondsSince(tTrain);
        if (cancelled()) return 1;

        if (!fsutil::writeFileAtomic(path("replay/" + numbered("iter_", iter, ".bin")), encodeShard(window.back().ex))) {
            err = "cannot write the replay shard";
            return -1;
        }
        hook("after_shard", iter);

        // 3. gate ------------------------------------------------------------------------------------------------
        const auto tGate = Clock::now();
        GateOutcome go;
        int newChampionId = -1;
        std::vector<LadderRow> ladderRows;
        const bool gateNow = cfg.gate && (cfg.gateEvery <= 1 || (iter + 1) % cfg.gateEvery == 0 || iter + 1 >= cfg.iterations);
        if (cfg.gate && !gateNow) go.verdict = "skipped";
        if (gateNow) {
            go = runGate(iter);
            if (!go.finished) return 1;
            if (go.promoted) {
                newChampionId = st.champions.back().id + 1;
                const std::string who = champId(newChampionId);
                for (const auto& pg : go.pending) ladderRows.push_back({iter, who, pg.first, pg.second.scoreA});
            } else {
                const std::string who = "rej@" + numbered("", iter, "");
                for (const auto& pg : go.pending) ladderRows.push_back({iter, who, pg.first, pg.second.scoreA});
            }
        }
        // 4. exam ------------------------------------------------------------------------------------------------
        ExamOutcome eo;
        const bool lastIter = (iter + 1 >= cfg.iterations);
        if (cfg.examEvery > 0 && ((iter + 1) % cfg.examEvery == 0 || lastIter)) {
            if (cfg.gate) {
                // The exam measures the champion as it stands after this iteration's decision.
                std::unique_ptr<Network> promotedNet;
                const Network* subject = champion.get();
                std::string subjectId = champId(st.championId);
                if (go.promoted) { subject = evalNet(); subjectId = champId(newChampionId); }
                eo = runExam(iter, iter, subject, subjectId);
            } else {
                eo = runExam(iter, iter, evalNet(), "net@" + numbered("", iter, ""));
            }
            if (eo.ran && !eo.finished) return 1;
            for (const auto& r : eo.rows) ladderRows.push_back(r);
        }

        // P0.1 telemetry: a direct, noisy-free candidate-vs-champion match at
        // the same search budget as the gate. It does not feed promotion.
        DirectArenaOutcome ao = runDirectArena(iter);
        if (!ao.finished) return 1;

        // Dense canary telemetry: independent of promotion decisions, this is the series the stability screen
        // reads (top-1 / value CE against the frozen seed). It is written before the commit, so a killed
        // iteration is truncated on resume just like metrics.csv.
        bool canaryRan = false;
        HoldoutMetrics canary;
        if (!holdoutExamples.empty() && cfg.holdoutEvalEvery > 0 &&
            ((iter + 1) % cfg.holdoutEvalEvery == 0 || lastIter)) {
            canary = go.guardRan ? go.holdout : evaluateHoldout(*evalNet(), holdoutExamples);
            appendHoldout(iter + 1, canary);
            appendViewTelemetry(iter + 1);
            canaryRan = true;
            // Legacy style-drift stop (off by default). Kept so an explicitly
            // strict caller can still opt in.
            if (cfg.canaryStopDrop > 0.0 &&
                holdoutSeedMetrics.top1 - canary.top1 > cfg.canaryStopDrop + 1e-12 && canaryStopReason.empty()) {
                canaryStopReason = "iteration " + std::to_string(iter + 1) + ": canary top-1 " + fmtD(canary.top1, 4) +
                                   " is more than " + fmtD(cfg.canaryStopDrop, 4) + " below the seed " +
                                   fmtD(holdoutSeedMetrics.top1, 4);
            }
            // Catastrophic value collapse is the only holdout signal strong
            // enough to stop an arm; top-1 style drift is not.
            if (cfg.canaryStopCeDelta > 0.0 &&
                canary.valueCE - holdoutSeedMetrics.valueCE > cfg.canaryStopCeDelta + 1e-12 &&
                canaryStopReason.empty()) {
                canaryStopReason = "iteration " + std::to_string(iter + 1) + ": canary value CE " +
                                   fmtD(canary.valueCE, 4) + " is more than " + fmtD(cfg.canaryStopCeDelta, 4) +
                                   " above the seed " + fmtD(holdoutSeedMetrics.valueCE, 4);
            }
        }

        // Periodic direct-play canary vs the frozen seed. This is the
        // trustworthy stability signal: c000003's holdout top-1 was 5.7 points
        // below c000000's while it beat c000000 0.6275 in 400 paired games.
        bool seedCanaryRan = false;
        SeedCanaryOutcome seedCanary;
        if (holdoutSeedNet && cfg.seedCanaryGames > 0 && cfg.seedCanaryEvery > 0 &&
            (iter + 1) >= cfg.seedCanaryEvery &&
            ((iter + 1) % cfg.seedCanaryEvery == 0 || lastIter)) {
            seedCanary = runSeedCanary(iter);
            if (!seedCanary.finished) return 1;
            if (seedCanary.ran) {
                const std::string sp = path("seed_canary.csv");
                if (!fsutil::exists(sp)) appendLineDurable(sp, "iter,games,score,lower95");
                appendLineDurable(sp, std::to_string(iter + 1) + "," + std::to_string(seedCanary.games) + "," +
                                          fmtD(seedCanary.score, 4) + "," + fmtD(seedCanary.lower, 4));
                seedCanaryRan = true;
                if (seedCanary.lower < cfg.seedCanaryMinScore && canaryStopReason.empty()) {
                    canaryStopReason = "iteration " + std::to_string(iter + 1) + ": seed canary lower 95% bound " +
                                       fmtD(seedCanary.lower, 4) + " < " + fmtD(cfg.seedCanaryMinScore, 4) +
                                       " (" + fmtD(seedCanary.score, 4) + " over " +
                                       std::to_string(seedCanary.games) + " games)";
                }
            }
        }

        const double tGateS = secondsSince(tGate);

        // promotion takes effect now (still uncommitted: state.json names the champion)
        TrainState next = st;
        if (go.promoted) {
            ChampionEntry ce;
            ce.id = newChampionId;
            ce.file = "champions/" + champId(newChampionId) + ".bin";
            ce.iter = iter + 1;
            ce.parent = st.championId;
            ce.arch = Network::archTag();
            if (!evalNet()->saveAtomic(path(ce.file))) { err = "cannot write " + ce.file; return -1; }
            next.champions.push_back(ce);
            next.championId = newChampionId;
            next.promotions++;
        }
        appendLadder(ladderRows);

        // 5. metrics row -------------------------------------------------------------------------------------------
        const double games = std::max(1, counted);
        row.addI("games", counted);
        row.addI("self_games", nSelf); row.addI("baseline_games", nBase); row.addI("ts_games", nTs);
        row.addI("red_wins", redW); row.addI("black_wins", blackW); row.addI("draw_mutual", dMut); row.addI("draw_inactivity", dIna);
        row.addI("discarded", aborted);
        row.addD("avg_plies", plies / games, 2);
        row.addI("new_positions", static_cast<long long>(newExamples));
        row.addD("avg_positions_per_game", newExamples / games, 2);
        row.addI("pool_positions", static_cast<long long>(poolSize));
        // samples drawn per newly generated position (the pool counts mirrored copies as separate entries)
        const double newEntries = std::max<double>(1.0, static_cast<double>(newExamples) * (cfg.symmetry ? 2.0 : 1.0));
        row.addD("reuse_ratio", static_cast<double>(ts.samples) / newEntries, 3);
        row.addD("lr", trainingLearningRate(cfg, iter), 8);
        row.addD("loss_total", ts.loss.total); row.addD("loss_value", ts.loss.value);
        row.addD("loss_tactical", ts.loss.tacticalPolicy); row.addD("loss_strategic", ts.loss.strategicPolicy);
        row.addD("loss_gate", ts.loss.gate); row.addD("loss_material", ts.loss.material);
        row.addD("loss_territory", ts.loss.territory); row.addD("loss_phase", ts.loss.phase);
        row.addD("heldout_value_ce", ho.valueCE); row.addD("heldout_value_brier", ho.valueBrier);
        row.addD("heldout_tactical_ce", ho.tacticalCE); row.addD("heldout_strategic_ce", ho.strategicCE);
        row.addD("heldout_policy_top1", ho.top1);
        row.addI("gate_games", go.games);
        row.addD("gate_score", go.score, 4);
        row.addD("gate_llr", go.llr, 4);
        row.addS("gate_verdict", go.verdict);
        row.addI("promoted", go.promoted ? 1 : 0);
        row.addS("vetoed_by", go.vetoedBy);
        row.addI("holdout_guard_ran", go.guardRan ? 1 : 0);
        row.addD("holdout_top1", go.guardRan ? go.holdout.top1 : -1.0, 4);
        row.addD("holdout_value_ce", go.guardRan ? go.holdout.valueCE : -1.0, 4);
        row.addD("holdout_top1_delta", go.guardRan ? go.holdout.top1 - go.seedHoldout.top1 : 0.0, 4);
        row.addD("holdout_value_ce_delta", go.guardRan ? go.holdout.valueCE - go.seedHoldout.valueCE : 0.0, 4);
        row.addS("holdout_guard", go.guardReason);
        row.addI("seed_arena_ran", go.seedArenaRan ? 1 : 0);
        row.addI("seed_arena_games", go.seedArenaGames);
        row.addD("seed_arena_score", go.seedArenaRan ? go.seedArenaScore : -1.0, 4);
        row.addD("seed_arena_lower95", go.seedArenaRan ? go.seedArenaLower : -1.0, 4);
        row.addI("seed_canary_ran", seedCanaryRan ? 1 : 0);
        row.addI("seed_canary_games", seedCanaryRan ? seedCanary.games : 0);
        row.addD("seed_canary_score", seedCanaryRan ? seedCanary.score : -1.0, 4);
        row.addD("seed_canary_lower95", seedCanaryRan ? seedCanary.lower : -1.0, 4);
        row.addI("champion_id", next.championId);
        row.addS("exam_subject", eo.ran ? eo.subject : "");
        row.addS("exam_score", eo.ran ? fmtD(eo.score, 4) : "");
        double elo = 0.0;
        bool haveElo = eo.ran && eloOf(eo.subject, elo);
        row.addS("elo_vs_exam", haveElo ? fmtD(elo, 1) : "");
        const double tTotal = secondsSince(tIter);
        row.addD("t_selfplay_s", tSelfS, 2); row.addD("t_train_s", tTrainS, 2); row.addD("t_gate_s", tGateS, 2);
        row.addD("t_total_s", tTotal, 2);
        row.addD("t_games_per_s", counted / std::max(1e-9, tSelfS), 3);
        row.addI("direct_arena_games", ao.games);
        row.addD("direct_arena_score", ao.ran ? ao.score : -1.0, 4);

        const std::string mpath = path("metrics.csv");
        if (!fsutil::exists(mpath)) appendLineDurable(mpath, row.header());
        appendLineDurable(mpath, row.line());
        hook("after_metrics", iter);

        // 6. model state + derived files, then the commit ----------------------------------------------------------
        next.nextIteration = iter + 1;
        next.gamesPlayed = st.gamesPlayed + counted;
        next.positionsGenerated = st.positionsGenerated + static_cast<long long>(newExamples);
        next.maxIterSeconds = std::max(st.maxIterSeconds, tTotal);
        next.trainStateFile = "model/" + numbered("train_", iter + 1, ".bin");

        // P0.1: a telemetry snapshot of the exact candidate the gate just
        // measured. Saved before any reset-to-best so it is not overwritten.
        if (cfg.snapshotEvery > 0 && ((iter + 1) % cfg.snapshotEvery == 0 || lastIter)) {
            const std::string snap = "model/" + numbered("candidate_", iter + 1, ".bin");
            if (!evalNet()->saveAtomic(path(snap))) say("  warning: cannot write candidate snapshot " + snap);
        }
        if (!updateBestLearner(iter, go, next)) return -1;
        if (cfg.resetToBestOnReject && go.ran && !go.promoted) {
            const bool currentIsBest = next.bestLearnerIter == iter + 1 &&
                                       next.bestLearnerFile.rfind("model/best_learner_", 0) == 0;
            if (!currentIsBest && !resetLearnerToBest()) return -1;
        }

        if (!net->saveTrainingState(path(next.trainStateFile))) { err = "cannot write the model state"; return -1; }
        if (cfg.emaDecay > 0.f && ema) {
            next.emaStateFile = "model/" + numbered("ema_", iter + 1, ".bin");
            if (!ema->saveAtomic(path(next.emaStateFile))) { err = "cannot write the EMA state"; return -1; }
        } else {
            next.emaStateFile.clear();
        }
        evalNet()->saveAtomic(path("model/candidate.bin"));
        if (cfg.gate) {
            if (go.promoted) evalNet()->saveAtomic(path("model/champion.bin"));
            else if (!fsutil::exists(path("model/champion.bin"))) champion->saveAtomic(path("model/champion.bin"));
        }
        hook("after_model", iter);

        if (!fsutil::writeFileAtomic(path("state.json"), encodeState(next))) { err = "cannot write state.json"; return -1; }
        const std::string oldTrain = st.trainStateFile;
        st = next; // committed
        lastIterSeconds = tTotal;
        if (go.promoted) {
            champion = loadNet(path(st.champions.back().file));
            if (!champion) { err = "cannot reload the promoted champion"; return -1; }
        }
        cleanOrphans();
        (void)oldTrain;

        if (!cfg.quiet) {
            std::ostringstream o;
            o << "[iter " << iter + 1 << "/" << cfg.iterations << "] " << counted << " games (self " << nSelf << " / base " << nBase
              << " / ts " << nTs << ")  R" << redW << " B" << blackW << " D" << dMut + dIna << " discarded " << aborted
              << "  plies/game " << fmtD(plies / games, 1) << "  positions +" << newExamples << " (pool " << poolSize << ", reuse "
              << fmtD(ts.samples / newEntries, 2) << ")\n"
              << "    loss " << fmtD(ts.loss.total, 3) << " (value " << fmtD(ts.loss.value, 3) << ", tactical " << fmtD(ts.loss.tacticalPolicy, 3)
              << ", strategic " << fmtD(ts.loss.strategicPolicy, 3) << ")  held-out: value CE " << fmtD(ho.valueCE, 3) << ", strategic CE "
              << fmtD(ho.strategicCE, 3) << ", policy top-1 " << fmtD(ho.top1, 3) << "\n";
            if (cfg.gate) {
                o << "    gate: " << go.verdict << " after " << go.games << " games, score " << fmtD(go.score, 3) << ", LLR " << fmtD(go.llr, 2);
                if (!go.vetoedBy.empty()) o << ", veto by " << go.vetoedBy;
                if (go.promoted) o << "  -> new champion " << champId(st.championId);
                o << "\n";
                if (go.guardRan)
                    o << "    holdout: top-1 " << fmtD(go.holdout.top1, 4) << " (" << std::showpos
                      << fmtD(go.holdout.top1 - go.seedHoldout.top1, 4) << std::noshowpos << "), value CE "
                      << fmtD(go.holdout.valueCE, 4) << " (" << std::showpos
                      << fmtD(go.holdout.valueCE - go.seedHoldout.valueCE, 4) << std::noshowpos << "); guard "
                      << (go.guardReason.empty() ? "pass" : go.guardReason) << "\n";
                if (go.seedArenaRan)
                    o << "    seed arena: " << go.seedArenaScore << " over " << go.seedArenaGames
                      << " games, lower 95% " << go.seedArenaLower << "\n";
            }
            if (eo.ran) o << "    exam: " << eo.subject << " scores " << fmtD(eo.score, 3) << " vs held-out bots" << (haveElo ? ", Elo " + fmtD(elo, 0) : "") << "\n";
            if (ao.ran) o << "    direct arena: candidate vs " << champId(st.championId) << " scores " << fmtD(ao.score, 3)
                             << " over " << ao.games << " games\n";
            if (canaryRan) o << "    frozen canary: top-1 " << fmtD(canary.top1, 4) << " (" << std::showpos
                                << fmtD(canary.top1 - holdoutSeedMetrics.top1, 4) << std::noshowpos << "), value CE "
                                << fmtD(canary.valueCE, 4) << " (" << std::showpos
                                << fmtD(canary.valueCE - holdoutSeedMetrics.valueCE, 4) << std::noshowpos << ")\n";
            if (seedCanaryRan) o << "    seed canary: " << fmtD(seedCanary.score, 4) << " over " << seedCanary.games
                                    << " games vs the frozen seed, lower 95% " << fmtD(seedCanary.lower, 4) << "\n";
            const double remaining = (cfg.iterations - st.nextIteration) * std::max(lastIterSeconds, 1e-9);
            o << "    time: self-play " << fmtD(tSelfS, 1) << "s, train " << fmtD(tTrainS, 1) << "s, gate+exam " << fmtD(tGateS, 1)
              << "s, total " << fmtD(tTotal, 1) << "s  (~" << fmtD(remaining / 3600.0, 2) << " h left at this pace)";
            std::cout << o.str() << "\n";
        }
        return 0;
    }

    bool fitsBeforeDeadline() const {
        if (cfg.deadlineEpoch <= 0) return true;
        const double est = std::max(lastIterSeconds, st.maxIterSeconds) * 1.2;
        if (est <= 0.0) return true; // nothing measured yet: run it
        return static_cast<double>(std::time(nullptr)) + est <= static_cast<double>(cfg.deadlineEpoch);
    }

    int run() {
        if (used) { err = "Trainer::run() can only be called once per Trainer"; return 1; }
        used = true;
        if (cfg.gamesPerIter < 1 || cfg.iterations < 1 || cfg.batchSize < 1 || cfg.simsPerMove < 1 || cfg.replayIters < 1) {
            err = "gamesPerIter, iterations, batchSize, simsPerMove and replayIters must all be >= 1";
            return 1;
        }
        cfg.workers = std::max(1, cfg.workers);
        dir = cfg.runDir;
        replayDir = path("replay"); modelDir = path("model"); champDir = path("champions");
        if (!buildRosters()) return 1;
        for (const auto& d : {dir, replayDir, modelDir, champDir})
            if (!fsutil::makeDirs(d)) { err = "cannot create directory " + d; return 1; }

        if (cfg.tsOpponentFraction > 0.0) {
            // Fail fast, before hours of work: start the first worker's bridge now and keep it.
            tsBridges.resize(static_cast<size_t>(cfg.workers));
            tsBridges[0] = std::make_unique<TsBridge>(cfg.tsBridge);
            std::string e;
            if (!tsBridges[0]->start(&e)) { err = "the TS engine was requested (ts_fraction > 0) but is not usable: " + e; return 1; }
        }

        std::string stateText;
        const bool resuming = fsutil::readFile(path("state.json"), stateText);
        if (resuming) {
            if (!resume(stateText)) return err.find("different work-defining") != std::string::npos ? 2 : 1;
            say("Resuming '" + dir + "' at iteration " + std::to_string(st.nextIteration) + " of " + std::to_string(cfg.iterations) +
                " (" + std::to_string(st.gamesPlayed) + " games so far, champion " + (cfg.gate ? champId(st.championId) : std::string("-")) + ")");
            if (st.nextIteration < cfg.iterations) fsutil::removeFile(path("DONE")); // the run was extended
        } else {
            if (!startFresh()) return 1;
            say("Starting a new run in '" + dir + "': " + std::to_string(cfg.iterations) + " iterations x " + std::to_string(cfg.gamesPerIter) +
                " games, " + std::to_string(cfg.simsPerMove) + " simulations/move, " + std::to_string(cfg.workers) + " workers");
        }
        if (st.nextIteration >= cfg.iterations) {
            fsutil::writeFileAtomic(path("DONE"), "complete\n");
            say("Run already complete (" + std::to_string(st.nextIteration) + " iterations).");
            return 0;
        }
        if (!prepareHoldoutGuard()) return 1;
        if (!prepareGeneratorSeed()) return 1;

        // A reference point before any training: how the initial network does against the held-out bots.
        if (!resuming && cfg.examEvery > 0 && !cfg.examBots.empty() && cfg.examGames > 0) {
            const Network* subject = cfg.gate ? champion.get() : evalNet();
            const std::string id = cfg.gate ? champId(0) : "net@init";
            ExamOutcome eo = runExam(0, 0, subject, id);
            if (eo.ran && !eo.finished) return 0;
            if (eo.ran) {
                if (!cfg.gate) for (auto& r : eo.rows) r.a = "net@init";
                appendLadder(eo.rows);
                double elo = 0.0;
                say("Initial network " + id + " scores " + fmtD(eo.score, 3) + " against the held-out bots" + (eloOf(id, elo) ? " (Elo " + fmtD(elo, 0) + ")" : ""));
            }
        }

        int ranThisRun = 0;
        for (int iter = st.nextIteration; iter < cfg.iterations; iter++) {
            if (cancelled()) { say("Stop requested: pausing at the iteration boundary."); break; }
            if (cfg.segmentIters > 0 && ranThisRun >= cfg.segmentIters) { say("Segment limit reached: pausing."); break; }
            if (!fitsBeforeDeadline()) { say("The next iteration would not finish before the deadline: pausing (resubmit to continue)."); break; }
            int rc = runIteration(iter);
            if (rc < 0) return 1;
            if (rc == 1) { say("Stop requested during iteration " + std::to_string(iter + 1) + ": it is discarded and will be redone on resume."); break; }
            ranThisRun++;
            if (!canaryStopReason.empty()) {
                fsutil::writeFileAtomic(path("STOPPED_CANARY.md"),
                                        "Stopped by the frozen-canary early-stop rule.\n" + canaryStopReason + "\n");
                say("Early stop (frozen canary): " + canaryStopReason + ". See STOPPED_CANARY.md.");
                break;
            }
        }
        if (st.nextIteration >= cfg.iterations) {
            fsutil::writeFileAtomic(path("DONE"), "complete\n");
            say("Run complete after " + std::to_string(st.nextIteration) + " iterations.");
        }
        return 0;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------------------------------------------------
Trainer::Trainer(TrainConfig cfg) : cfg_(std::move(cfg)), impl_(new Impl(*this)) {}
Trainer::~Trainer() = default;

int Trainer::run() { return impl_->run(); }

std::map<std::string, std::string> Trainer::workDefiningSettings() const {
    std::map<std::string, std::string> m;
    const SearchConfig& s = cfg_.search;
    m["arch"] = Network::archTag();
    m["seed"] = std::to_string(cfg_.seed);
    m["games_per_iter"] = std::to_string(cfg_.gamesPerIter);
    m["sims_per_move"] = std::to_string(cfg_.simsPerMove);
    m["sims_hard_cap"] = std::to_string(cfg_.simsHardCap);
    m["sims_dynamic"] = cfg_.simsDynamic ? "1" : "0";
    m["train_steps"] = std::to_string(cfg_.trainSteps);
    m["train_shards"] = std::to_string(cfg_.trainShards);
    m["batch_size"] = std::to_string(cfg_.batchSize);
    m["learning_rate"] = fmtG(cfg_.learningRate);
    m["lr_schedule"] = cfg_.lrCosine ? "cosine" : "constant";
    m["lr_warmup_iters"] = std::to_string(cfg_.lrWarmupIters);
    m["lr_min_factor"] = fmtG(cfg_.lrMinFactor);
    m["ema_decay"] = fmtG(cfg_.emaDecay);
    m["loss.value"] = fmtG(cfg_.lossValue);
    m["loss.tactical"] = fmtG(cfg_.lossTactical);
    m["loss.strategic"] = fmtG(cfg_.lossStrategic);
    m["loss.gate"] = fmtG(cfg_.lossGate);
    m["loss.material"] = fmtG(cfg_.lossMaterial);
    m["loss.territory"] = fmtG(cfg_.lossTerritory);
    m["loss.phase"] = fmtG(cfg_.lossPhase);
    m["replay_iters"] = std::to_string(cfg_.replayIters);
    m["symmetry"] = cfg_.symmetry ? "1" : "0";
    m["max_plies"] = std::to_string(cfg_.maxPlies);
    m["baseline_fraction"] = fmtG(cfg_.baselineFraction);
    m["temperature"] = fmtG(cfg_.temperature);
    m["temperature_turns"] = std::to_string(cfg_.temperatureTurns);
    m["generator_mode"] = generatorModeName(cfg_.generatorMode);
    if (!cfg_.generatorSeedModel.empty()) m["generator_seed_model"] = cfg_.generatorSeedModel;
    m["generator_learner_share"] = fmtG(cfg_.generatorLearnerShare);
    m["generator_champion_share"] = fmtG(cfg_.generatorChampionShare);
    m["reset_to_champion_every_iter"] = cfg_.resetToChampionEveryIter ? "1" : "0";
    m["reset_to_best_on_reject"] = cfg_.resetToBestOnReject ? "1" : "0";
    m["teacher_omniscient"] = cfg_.teacherOmniscient ? "1" : "0";
    m["aux_final_targets"] = cfg_.auxFinalTargets ? "1" : "0";
    m["training_views"] = std::to_string(cfg_.trainingViews);
    m["value_search_mix"] = fmtG(cfg_.valueSearchMix);
    m["search.fog_root_priors"] = s.fogRootPriors ? "1" : "0";
    m["search.belief_particles"] = std::to_string(s.beliefParticles);
    m["search.belief_temperature"] = fmtG(s.beliefTemperature);
    // PLAN_V7 search fixes: recorded only when ON, so every run started before they existed resumes unchanged.
    if (s.remapHiddenMoves) m["search.remap_hidden_moves"] = "1";
    if (s.blindOpponentIdentity) m["search.blind_opponent_identity"] = "1";
    if (s.leafFogView) m["search.leaf_fog_view"] = "1";
    if (s.setupFirstMover) m["search.setup_first_mover"] = "1";
    if (s.validateRootReuse) m["search.validate_root_reuse"] = "1";
    m["training.policy_prune"] = fmtG(static_cast<double>(s.policyPruneFraction));
    m["training.playout_cap_cheap"] = std::to_string(s.playoutCapCheapSims);
    m["training.playout_cap_full"] = std::to_string(s.playoutCapFullSims);
    m["training.playout_cap_full_fraction"] = fmtG(s.playoutCapFullFraction);
    m["search.cpuct"] = fmtG(s.cpuct);
    m["search.dirichlet_alpha"] = fmtG(s.dirichletAlpha);
    m["search.dirichlet_epsilon"] = fmtG(s.dirichletEpsilon);
    m["search.virtual_loss"] = fmtG(s.virtualLoss);
    m["search.fpu_reduction"] = fmtG(s.fpuReduction);
    m["search.opponent_model_blend"] = fmtG(s.opponentModelBlend);
    m["search.extend_if_margin_below"] = fmtG(s.extendIfMarginBelow);
    m["search.stop_early_if_margin_above"] = fmtG(s.stopEarlyIfMarginAbove);
    m["ts_fraction"] = fmtG(cfg_.tsOpponentFraction);
    m["ts_imitate"] = cfg_.tsImitate ? "1" : "0";
    m["ts_imitation_keep"] = fmtG(cfg_.tsImitationKeepFraction);
    m["ts_label_smoothing"] = fmtG(cfg_.tsLabelSmoothing);
    m["ts_fast"] = cfg_.tsBridge.fast ? "1" : "0";
    m["gate"] = cfg_.gate ? "1" : "0";
    m["sprt.elo0"] = fmtG(cfg_.sprt.elo0);
    m["sprt.elo1"] = fmtG(cfg_.sprt.elo1);
    m["sprt.alpha"] = fmtG(cfg_.sprt.alpha);
    m["sprt.beta"] = fmtG(cfg_.sprt.beta);
    m["gate_every"] = std::to_string(cfg_.gateEvery);
    m["gate_round_games"] = std::to_string(cfg_.gateRoundGames);
    m["gate_max_games"] = std::to_string(cfg_.gateMaxGames);
    if (!cfg_.holdoutRunDir.empty()) {
        m["holdout_run"] = cfg_.holdoutRunDir;
        m["holdout_seed_model"] = cfg_.holdoutSeedModel;
        m["holdout_max_examples"] = std::to_string(cfg_.holdoutMaxExamples);
        m["holdout_shards"] = std::to_string(cfg_.holdoutShards);
        m["holdout_min_top1_delta"] = fmtG(cfg_.holdoutMinTop1Delta);
        m["holdout_max_value_ce_delta"] = fmtG(cfg_.holdoutMaxValueCeDelta);
        m["seed_arena_games"] = std::to_string(cfg_.seedArenaGames);
        m["seed_arena_min_score"] = fmtG(cfg_.seedArenaMinScore);
    }
    m["pool_recent"] = std::to_string(cfg_.poolRecent);
    m["pool_old"] = std::to_string(cfg_.poolOld);
    m["pool_anchors"] = std::to_string(cfg_.poolAnchors);
    m["veto_games"] = std::to_string(cfg_.vetoGames);
    m["veto_z"] = fmtG(cfg_.vetoZ);
    std::string exam;
    for (size_t i = 0; i < cfg_.examBots.size(); i++) exam += (i ? "," : "") + cfg_.examBots[i];
    m["exam_bots"] = exam;
    m["exam_every"] = std::to_string(cfg_.examEvery);
    m["exam_games"] = std::to_string(cfg_.examGames);
    return m;
}

} // namespace checards
