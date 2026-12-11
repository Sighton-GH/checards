#include "checards/network.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include "checards/fsutil.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace checards {
// --- optional hot-path profiler (CHECARDS_PROFILE=1) ----------------------------------------------
// Telemetry only: wall-clock around accumulator maintenance and the forward tail, printed at process
// exit. Never influences any decision (determinism untouched); disabled cost is one well-predicted
// branch per instrumented call.
inline bool profileEnabled() {
    static const bool on = [] { const char* e = std::getenv("CHECARDS_PROFILE"); return e && e[0] == '1'; }();
    return on;
}
struct HotPathProfile {
    std::atomic<long long> accNs{0}, fwdNs{0};
    ~HotPathProfile() {
        if (!profileEnabled()) return;
        std::fprintf(stderr, "[profile] accumulator %.2f ms; forwardFromAccumulator %.2f ms\n",
                     static_cast<double>(accNs.load()) / 1e6, static_cast<double>(fwdNs.load()) / 1e6);
    }
};
inline HotPathProfile& hotPathProfile() { static HotPathProfile p; return p; }
struct ScopedNs {
    std::atomic<long long>& acc;
    std::chrono::steady_clock::time_point t0;
    bool on;
    explicit ScopedNs(std::atomic<long long>& a) : acc(a), on(profileEnabled()) {
        t0 = on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    }
    ~ScopedNs() {
        if (on) acc.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
    }
};
void Network::zeroGradients() {
    auto z = [](auto& l) {
        std::fill(l.gradW.begin(), l.gradW.end(), 0.f);
        std::fill(l.gradB.begin(), l.gradB.end(), 0.f);
    };
    z(accInput); z(globalBranch); z(trunk);
    z(valueHidden); z(valueOut); z(tacticalHidden); z(tacticalOut);
    z(strategicHidden); z(strategicOut); z(gateOut); z(auxHidden);
    z(materialOut); z(territoryOut); z(phaseOut);
}
void Network::copyWeightsFrom(const Network& src) {
    auto c = [](auto& d, const auto& s) { d.W = s.W; d.b = s.b; };
    c(accInput, src.accInput); c(globalBranch, src.globalBranch); c(trunk, src.trunk);
    c(valueHidden, src.valueHidden); c(valueOut, src.valueOut);
    c(tacticalHidden, src.tacticalHidden); c(tacticalOut, src.tacticalOut);
    c(strategicHidden, src.strategicHidden); c(strategicOut, src.strategicOut);
    c(gateOut, src.gateOut); c(auxHidden, src.auxHidden);
    c(materialOut, src.materialOut); c(territoryOut, src.territoryOut); c(phaseOut, src.phaseOut);
}

void Network::consumeGradientsFrom(Network& src) {
    auto c = [](auto& d, auto& s) {
        for (size_t i = 0; i < d.gradW.size(); i++) { d.gradW[i] += s.gradW[i]; s.gradW[i] = 0.f; }
        for (size_t i = 0; i < d.gradB.size(); i++) { d.gradB[i] += s.gradB[i]; s.gradB[i] = 0.f; }
    };
    c(accInput, src.accInput); c(globalBranch, src.globalBranch); c(trunk, src.trunk);
    c(valueHidden, src.valueHidden); c(valueOut, src.valueOut);
    c(tacticalHidden, src.tacticalHidden); c(tacticalOut, src.tacticalOut);
    c(strategicHidden, src.strategicHidden); c(strategicOut, src.strategicOut);
    c(gateOut, src.gateOut); c(auxHidden, src.auxHidden);
    c(materialOut, src.materialOut); c(territoryOut, src.territoryOut); c(phaseOut, src.phaseOut);
}

Network::Network(std::mt19937& rng)
    : accInput(kNumPieceSquareFeatures, kAccHidden, rng),
      globalBranch(kNumGlobalFeatures, kGlobalHidden, rng),
      trunk(kAccHidden + kGlobalHidden, kSharedTrunk, rng),
      valueHidden(kSharedTrunk, kValueHidden, rng), valueOut(kValueHidden, 3, rng),
      tacticalHidden(kSharedTrunk, kPolicyHidden, rng), tacticalOut(kPolicyHidden, kNumAtomicActions, rng),
      strategicHidden(kSharedTrunk, kPolicyHidden, rng), strategicOut(kPolicyHidden, kNumAtomicActions, rng),
      gateOut(kSharedTrunk, 1, rng),
      auxHidden(kSharedTrunk, kAuxHidden, rng),
      materialOut(kAuxHidden, 1, rng), territoryOut(kAuxHidden, 1, rng), phaseOut(kAuxHidden, 3, rng) {}

Network::Output Network::forwardCommon(const std::vector<float>& h1Act, const std::array<float, kNumGlobalFeatures>& global,
                                        ForwardCache* cache) const {
    Output out;
    std::vector<float> globalVec(global.begin(), global.end());
    std::vector<float> g1Preact, g1Act;
    globalBranch.forward(globalVec, g1Preact);
    g1Act = g1Preact; reluInplace(g1Act);

    std::vector<float> concatAct;
    concatAct.reserve(kAccHidden + kGlobalHidden);
    concatAct.insert(concatAct.end(), h1Act.begin(), h1Act.end());
    concatAct.insert(concatAct.end(), g1Act.begin(), g1Act.end());

    std::vector<float> trunkPreact, trunkAct;
    trunk.forward(concatAct, trunkPreact);
    trunkAct = trunkPreact; reluInplace(trunkAct);

    // value
    std::vector<float> vHPre, vHAct, vOutPre;
    valueHidden.forward(trunkAct, vHPre); vHAct = vHPre; reluInplace(vHAct);
    valueOut.forward(vHAct, vOutPre);
    out.wdl = softmaxArr(std::array<float, 3>{vOutPre[0], vOutPre[1], vOutPre[2]});

    // tactical policy
    std::vector<float> tHPre, tHAct, tOutPre;
    tacticalHidden.forward(trunkAct, tHPre); tHAct = tHPre; reluInplace(tHAct);
    tacticalOut.forward(tHAct, tOutPre);
    for (int i = 0; i < kNumAtomicActions; i++) out.tacticalLogits[i] = tOutPre[i];

    // strategic policy
    std::vector<float> sHPre, sHAct, sOutPre;
    strategicHidden.forward(trunkAct, sHPre); sHAct = sHPre; reluInplace(sHAct);
    strategicOut.forward(sHAct, sOutPre);
    for (int i = 0; i < kNumAtomicActions; i++) out.strategicLogits[i] = sOutPre[i];

    // gate
    std::vector<float> gatePre;
    gateOut.forward(trunkAct, gatePre);
    out.tacticalityGate = sigmoidScalar(gatePre[0]);

    // aux
    std::vector<float> auxHPre, auxHAct, matPre, terrPre, phasePre;
    auxHidden.forward(trunkAct, auxHPre); auxHAct = auxHPre; reluInplace(auxHAct);
    materialOut.forward(auxHAct, matPre);
    territoryOut.forward(auxHAct, terrPre);
    phaseOut.forward(auxHAct, phasePre);
    out.materialEval = std::tanh(matPre[0]);
    out.territoryEval = sigmoidScalar(terrPre[0]);
    out.phase = softmaxArr(std::array<float, 3>{phasePre[0], phasePre[1], phasePre[2]});

    if (cache) {
        cache->g1Preact = g1Preact; cache->g1Act = g1Act;
        cache->concatAct = concatAct;
        cache->trunkPreact = trunkPreact; cache->trunkAct = trunkAct;
        cache->valueHPre = vHPre; cache->valueHAct = vHAct; cache->valueOutPre = vOutPre;
        cache->tactHPre = tHPre; cache->tactHAct = tHAct; cache->tactOutPre = tOutPre;
        cache->stratHPre = sHPre; cache->stratHAct = sHAct; cache->stratOutPre = sOutPre;
        cache->gatePre = gatePre;
        cache->auxHPre = auxHPre; cache->auxHAct = auxHAct;
        cache->matPre = matPre; cache->terrPre = terrPre; cache->phasePre = phasePre;
        cache->globalInput = global;
    }
    return out;
}

Network::Output Network::forward(const std::vector<WeightedFeature>& sparse,
                                  const std::array<float, kNumGlobalFeatures>& global, ForwardCache* cache) const {
    std::vector<float> h1Preact, h1Act;
    accInput.forward(sparse, h1Preact);
    h1Act = h1Preact; reluInplace(h1Act);
    Output out = forwardCommon(h1Act, global, cache);
    if (cache) { cache->h1Preact = h1Preact; cache->h1Act = h1Act; cache->sparseInput = sparse; }
    return out;
}

Network::Output Network::forwardFromAccumulator(const std::vector<float>& hiddenPreact,
                                                  const std::array<float, kNumGlobalFeatures>& global) const {
    ScopedNs profNs(hotPathProfile().fwdNs);
    std::vector<float> h1Act = hiddenPreact;
    reluInplace(h1Act);
    return forwardCommon(h1Act, global, nullptr);
}

float Network::accumulateGradients(const std::vector<WeightedFeature>& sparse,
                                    const std::array<float, kNumGlobalFeatures>& global,
                                    const Targets& targets, const LossWeights& w, LossBreakdown* breakdown) {
    ForwardCache c;
    Output out = forward(sparse, global, &c);
    float loss = 0.f;
    std::vector<float> dTrunkAct(kSharedTrunk, 0.f);
    auto addTo = [](std::vector<float>& dst, const std::vector<float>& src) {
        for (size_t i = 0; i < dst.size(); i++) dst[i] += src[i];
    };

    // ---- value: softmax + cross-entropy (shortcut: dPre = softmax - target) ----
    {
        float targetSum = targets.wdl[0] + targets.wdl[1] + targets.wdl[2];
        if (targetSum > 0.f) {
            std::vector<float> dPre(3);
            float headLoss = 0.f;
            for (int i = 0; i < 3; i++) {
                dPre[i] = (out.wdl[i] - targets.wdl[i]) * w.value;
                headLoss += -w.value * targets.wdl[i] * std::log(std::max(1e-8f, out.wdl[i]));
            }
            loss += headLoss;
            if (breakdown) breakdown->value = headLoss;
            std::vector<float> dHAct;
            valueOut.backward(c.valueHAct, dPre, &dHAct);
            std::vector<float> dHPre(dHAct.size());
            for (size_t i = 0; i < dHAct.size(); i++) dHPre[i] = (c.valueHPre[i] > 0.f) ? dHAct[i] : 0.f;
            std::vector<float> dTrunkContrib;
            valueHidden.backward(c.trunkAct, dHPre, &dTrunkContrib);
            addTo(dTrunkAct, dTrunkContrib);
        }
    }

    // ---- tactical policy: softmax + cross-entropy ----
    {
        float targetSum = 0.f;
        for (float t : targets.tacticalPolicy) targetSum += t;
        if (targetSum > 0.f) {
            auto sm = softmaxArr(out.tacticalLogits);
            std::vector<float> dPre(kNumAtomicActions);
            float headLoss = 0.f;
            for (int i = 0; i < kNumAtomicActions; i++) {
                dPre[i] = (sm[i] - targets.tacticalPolicy[i]) * w.tacticalPolicy;
                if (targets.tacticalPolicy[i] > 0.f) headLoss += -targets.tacticalPolicy[i] * std::log(std::max(1e-8f, sm[i]));
            }
            loss += w.tacticalPolicy * headLoss;
            if (breakdown) breakdown->tacticalPolicy = w.tacticalPolicy * headLoss;
            std::vector<float> dHAct;
            tacticalOut.backward(c.tactHAct, dPre, &dHAct);
            std::vector<float> dHPre(dHAct.size());
            for (size_t i = 0; i < dHAct.size(); i++) dHPre[i] = (c.tactHPre[i] > 0.f) ? dHAct[i] : 0.f;
            std::vector<float> dTrunkContrib;
            tacticalHidden.backward(c.trunkAct, dHPre, &dTrunkContrib);
            addTo(dTrunkAct, dTrunkContrib);
        }
    }

    // ---- strategic policy: same pattern ----
    {
        float targetSum = 0.f;
        for (float t : targets.strategicPolicy) targetSum += t;
        if (targetSum > 0.f) {
            auto sm = softmaxArr(out.strategicLogits);
            std::vector<float> dPre(kNumAtomicActions);
            float headLoss = 0.f;
            for (int i = 0; i < kNumAtomicActions; i++) {
                dPre[i] = (sm[i] - targets.strategicPolicy[i]) * w.strategicPolicy;
                if (targets.strategicPolicy[i] > 0.f) headLoss += -targets.strategicPolicy[i] * std::log(std::max(1e-8f, sm[i]));
            }
            loss += w.strategicPolicy * headLoss;
            if (breakdown) breakdown->strategicPolicy = w.strategicPolicy * headLoss;
            std::vector<float> dHAct;
            strategicOut.backward(c.stratHAct, dPre, &dHAct);
            std::vector<float> dHPre(dHAct.size());
            for (size_t i = 0; i < dHAct.size(); i++) dHPre[i] = (c.stratHPre[i] > 0.f) ? dHAct[i] : 0.f;
            std::vector<float> dTrunkContrib;
            strategicHidden.backward(c.trunkAct, dHPre, &dTrunkContrib);
            addTo(dTrunkAct, dTrunkContrib);
        }
    }

    // ---- gate: sigmoid + binary cross-entropy (shortcut: dPre = pred - target) ----
    if (targets.gate >= 0.f) {
        float pred = out.tacticalityGate, target = targets.gate;
        float gateHeadLoss = -(target * std::log(std::max(1e-8f, pred)) + (1 - target) * std::log(std::max(1e-8f, 1 - pred)));
        loss += w.gate * gateHeadLoss;
        if (breakdown) breakdown->gate = w.gate * gateHeadLoss;
        std::vector<float> dPre{(pred - target) * w.gate};
        std::vector<float> dTrunkContrib;
        gateOut.backward(c.trunkAct, dPre, &dTrunkContrib);
        addTo(dTrunkAct, dTrunkContrib);
    }

    // ---- aux heads: material (tanh+MSE), territory (sigmoid+BCE), phase (softmax+CE) ----
    // all three read off auxHidden, so their dL/d(auxAct) contributions must
    // be summed before backpropagating through auxHidden once.
    {
        std::vector<float> dAuxAct(kAuxHidden, 0.f);
        {
            float pred = out.materialEval, diff = pred - targets.material;
            loss += w.material * diff * diff;
            if (breakdown) breakdown->material = w.material * diff * diff;
            float dPreScalar = 2.f * diff * (1.f - pred * pred) * w.material; // tanh'(z)=1-tanh(z)^2
            std::vector<float> dPre{dPreScalar}, dContrib;
            materialOut.backward(c.auxHAct, dPre, &dContrib);
            addTo(dAuxAct, dContrib);
        }
        {
            float pred = out.territoryEval, target = targets.territory;
            float terrHeadLoss = -(target * std::log(std::max(1e-8f, pred)) + (1 - target) * std::log(std::max(1e-8f, 1 - pred)));
            loss += w.territory * terrHeadLoss;
            if (breakdown) breakdown->territory = w.territory * terrHeadLoss;
            std::vector<float> dPre{(pred - target) * w.territory}, dContrib;
            territoryOut.backward(c.auxHAct, dPre, &dContrib);
            addTo(dAuxAct, dContrib);
        }
        {
            auto sm = softmaxArr(std::array<float, 3>{c.phasePre[0], c.phasePre[1], c.phasePre[2]});
            std::vector<float> dPre(3);
            float headLoss = 0.f;
            for (int i = 0; i < 3; i++) {
                dPre[i] = (sm[i] - targets.phase[i]) * w.phase;
                headLoss += -targets.phase[i] * std::log(std::max(1e-8f, sm[i]));
            }
            loss += w.phase * headLoss;
            if (breakdown) breakdown->phase = w.phase * headLoss;
            std::vector<float> dContrib;
            phaseOut.backward(c.auxHAct, dPre, &dContrib);
            addTo(dAuxAct, dContrib);
        }
        std::vector<float> dAuxPre(kAuxHidden);
        for (int i = 0; i < kAuxHidden; i++) dAuxPre[i] = (c.auxHPre[i] > 0.f) ? dAuxAct[i] : 0.f;
        std::vector<float> dTrunkContrib;
        auxHidden.backward(c.trunkAct, dAuxPre, &dTrunkContrib);
        addTo(dTrunkAct, dTrunkContrib);
    }

    // ---- backprop the summed trunk gradient down to the two branches ----
    std::vector<float> dTrunkPre(kSharedTrunk);
    for (int i = 0; i < kSharedTrunk; i++) dTrunkPre[i] = (c.trunkPreact[i] > 0.f) ? dTrunkAct[i] : 0.f;
    std::vector<float> dConcat;
    trunk.backward(c.concatAct, dTrunkPre, &dConcat);

    std::vector<float> dH1Act(dConcat.begin(), dConcat.begin() + kAccHidden);
    std::vector<float> dG1Act(dConcat.begin() + kAccHidden, dConcat.end());

    std::vector<float> dH1Pre(kAccHidden);
    for (int i = 0; i < kAccHidden; i++) dH1Pre[i] = (c.h1Preact[i] > 0.f) ? dH1Act[i] : 0.f;
    accInput.backward(c.sparseInput, dH1Pre);

    std::vector<float> dG1Pre(kGlobalHidden);
    for (int i = 0; i < kGlobalHidden; i++) dG1Pre[i] = (c.g1Preact[i] > 0.f) ? dG1Act[i] : 0.f;
    std::vector<float> globalVec(global.begin(), global.end());
    globalBranch.backward(globalVec, dG1Pre, nullptr);

    if (breakdown) breakdown->total = loss;
    return loss;
}

void Network::applyGradients(float lr, int batchSize, float beta1, float beta2, float eps, float maxGradNorm) {
    adamT++;
    float invBatch = 1.0f / static_cast<float>(std::max(1, batchSize));

    std::vector<float>* allGrads[] = {
        &accInput.gradW, &accInput.gradB, &globalBranch.gradW, &globalBranch.gradB,
        &trunk.gradW, &trunk.gradB, &valueHidden.gradW, &valueHidden.gradB,
        &valueOut.gradW, &valueOut.gradB, &tacticalHidden.gradW, &tacticalHidden.gradB,
        &tacticalOut.gradW, &tacticalOut.gradB, &strategicHidden.gradW, &strategicHidden.gradB,
        &strategicOut.gradW, &strategicOut.gradB, &gateOut.gradW, &gateOut.gradB,
        &auxHidden.gradW, &auxHidden.gradB, &materialOut.gradW, &materialOut.gradB,
        &territoryOut.gradW, &territoryOut.gradB, &phaseOut.gradW, &phaseOut.gradB,
    };

    // Global-norm clip, computed on the batch-AVERAGED gradient (as if
    // invBatch were already applied) so maxGradNorm means the same thing
    // regardless of batch size. Direction preserved, magnitude capped.
    double sumSq = 0.0;
    for (auto* g : allGrads)
        for (float x : *g) { double v = static_cast<double>(x) * invBatch; sumSq += v * v; }
    double globalNorm = std::sqrt(sumSq);
    float clipScale = (maxGradNorm > 0.f && globalNorm > maxGradNorm) ? static_cast<float>(maxGradNorm / globalNorm) : 1.0f;
    float scale = invBatch * clipScale;
    auto scaleGrad = [&](std::vector<float>& g) { for (auto& x : g) x *= scale; };

    scaleGrad(accInput.gradW); scaleGrad(accInput.gradB);
    scaleGrad(globalBranch.gradW); scaleGrad(globalBranch.gradB);
    scaleGrad(trunk.gradW); scaleGrad(trunk.gradB);
    scaleGrad(valueHidden.gradW); scaleGrad(valueHidden.gradB);
    scaleGrad(valueOut.gradW); scaleGrad(valueOut.gradB);
    scaleGrad(tacticalHidden.gradW); scaleGrad(tacticalHidden.gradB);
    scaleGrad(tacticalOut.gradW); scaleGrad(tacticalOut.gradB);
    scaleGrad(strategicHidden.gradW); scaleGrad(strategicHidden.gradB);
    scaleGrad(strategicOut.gradW); scaleGrad(strategicOut.gradB);
    scaleGrad(gateOut.gradW); scaleGrad(gateOut.gradB);
    scaleGrad(auxHidden.gradW); scaleGrad(auxHidden.gradB);
    scaleGrad(materialOut.gradW); scaleGrad(materialOut.gradB);
    scaleGrad(territoryOut.gradW); scaleGrad(territoryOut.gradB);
    scaleGrad(phaseOut.gradW); scaleGrad(phaseOut.gradB);

    accInput.adamStep(lr, beta1, beta2, eps, adamT);
    globalBranch.adamStep(lr, beta1, beta2, eps, adamT);
    trunk.adamStep(lr, beta1, beta2, eps, adamT);
    valueHidden.adamStep(lr, beta1, beta2, eps, adamT);
    valueOut.adamStep(lr, beta1, beta2, eps, adamT);
    tacticalHidden.adamStep(lr, beta1, beta2, eps, adamT);
    tacticalOut.adamStep(lr, beta1, beta2, eps, adamT);
    strategicHidden.adamStep(lr, beta1, beta2, eps, adamT);
    strategicOut.adamStep(lr, beta1, beta2, eps, adamT);
    gateOut.adamStep(lr, beta1, beta2, eps, adamT);
    auxHidden.adamStep(lr, beta1, beta2, eps, adamT);
    materialOut.adamStep(lr, beta1, beta2, eps, adamT);
    territoryOut.adamStep(lr, beta1, beta2, eps, adamT);
    phaseOut.adamStep(lr, beta1, beta2, eps, adamT);
}

void Network::updateEmaFrom(const Network& src, float decay) {
    if (!(decay > 0.f)) return;
    decay = std::min(decay, 0.99999994f); // never freeze the EMA completely
    const float keep = 1.f - decay;
    auto u = [&](auto& dst, const auto& from) {
        for (size_t i = 0; i < dst.W.size(); i++) dst.W[i] = decay * dst.W[i] + keep * from.W[i];
        for (size_t i = 0; i < dst.b.size(); i++) dst.b[i] = decay * dst.b[i] + keep * from.b[i];
    };
    u(accInput, src.accInput); u(globalBranch, src.globalBranch); u(trunk, src.trunk);
    u(valueHidden, src.valueHidden); u(valueOut, src.valueOut);
    u(tacticalHidden, src.tacticalHidden); u(tacticalOut, src.tacticalOut);
    u(strategicHidden, src.strategicHidden); u(strategicOut, src.strategicOut);
    u(gateOut, src.gateOut); u(auxHidden, src.auxHidden);
    u(materialOut, src.materialOut); u(territoryOut, src.territoryOut); u(phaseOut, src.phaseOut);
    adamT = src.adamT;
}

namespace {
#ifdef CHECARDS_FEATURES_V7
const char kWeightsMagic[8] = {'C', 'H', 'K', 'N', 'N', 'U', 'E', '7'};
#else
const char kWeightsMagic[8] = {'C', 'H', 'K', 'N', 'N', 'U', 'E', '1'};
#endif
const char kV6WeightsMagic[8] = {'C', 'H', 'K', 'N', 'N', 'U', 'E', '1'};
const char kTrainStateMagic[8] = {'C', 'H', 'K', 'T', 'R', 'N', '0', '1'};
const char kTrainStateTrailer[8] = {'E', 'N', 'D', 'S', 'T', 'A', 'T', 'E'};
} // namespace

std::string Network::archTag() {
    return "CHKNNUE1/f" + std::to_string(kNumPieceSquareFeatures) + "/g" + std::to_string(kNumGlobalFeatures) +
           "/acc" + std::to_string(kAccHidden) + "/gb" + std::to_string(kGlobalHidden) +
           "/trunk" + std::to_string(kSharedTrunk) + "/pol" + std::to_string(kPolicyHidden) +
           "/aux" + std::to_string(kAuxHidden) + "/val" + std::to_string(kValueHidden) +
           "/act" + std::to_string(kNumAtomicActions);
}

bool Network::saveAtomic(const std::string& path) const {
    std::ostringstream buf(std::ios::binary);
    buf.write(kWeightsMagic, 8);
    int32_t t = adamT;
    buf.write(reinterpret_cast<const char*>(&t), sizeof(t));
    accInput.save(buf); globalBranch.save(buf); trunk.save(buf);
    valueHidden.save(buf); valueOut.save(buf);
    tacticalHidden.save(buf); tacticalOut.save(buf);
    strategicHidden.save(buf); strategicOut.save(buf);
    gateOut.save(buf);
    auxHidden.save(buf); materialOut.save(buf); territoryOut.save(buf); phaseOut.save(buf);
    return fsutil::writeFileAtomic(path, buf.str());
}

bool Network::saveTrainingState(const std::string& path) const {
    std::ostringstream buf(std::ios::binary);
    buf.write(kTrainStateMagic, 8);
    const std::string tag = archTag();
    uint32_t tagLen = static_cast<uint32_t>(tag.size());
    buf.write(reinterpret_cast<const char*>(&tagLen), sizeof(tagLen));
    buf.write(tag.data(), static_cast<std::streamsize>(tag.size()));
    int32_t t = adamT;
    buf.write(reinterpret_cast<const char*>(&t), sizeof(t));
    accInput.saveFull(buf); globalBranch.saveFull(buf); trunk.saveFull(buf);
    valueHidden.saveFull(buf); valueOut.saveFull(buf);
    tacticalHidden.saveFull(buf); tacticalOut.saveFull(buf);
    strategicHidden.saveFull(buf); strategicOut.saveFull(buf);
    gateOut.saveFull(buf);
    auxHidden.saveFull(buf); materialOut.saveFull(buf); territoryOut.saveFull(buf); phaseOut.saveFull(buf);
    buf.write(kTrainStateTrailer, 8);
    return fsutil::writeFileAtomic(path, buf.str());
}

bool Network::loadTrainingState(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, kTrainStateMagic, 8) != 0) return false;
    uint32_t tagLen = 0;
    in.read(reinterpret_cast<char*>(&tagLen), sizeof(tagLen));
    if (!in || tagLen > 4096) return false;
    std::string tag(tagLen, '\0');
    in.read(&tag[0], static_cast<std::streamsize>(tagLen));
    if (!in || tag != archTag()) return false; // written by a build with different tensor shapes
    int32_t t = 0;
    in.read(reinterpret_cast<char*>(&t), sizeof(t));
    adamT = t;
    accInput.loadFull(in); globalBranch.loadFull(in); trunk.loadFull(in);
    valueHidden.loadFull(in); valueOut.loadFull(in);
    tacticalHidden.loadFull(in); tacticalOut.loadFull(in);
    strategicHidden.loadFull(in); strategicOut.loadFull(in);
    gateOut.loadFull(in);
    auxHidden.loadFull(in); materialOut.loadFull(in); territoryOut.loadFull(in); phaseOut.loadFull(in);
    char trailer[8];
    in.read(trailer, 8);
    // The trailer proves the file was written to the end; a truncated file fails here instead of silently
    // resuming from half-zeroed optimizer state.
    return static_cast<bool>(in) && std::memcmp(trailer, kTrainStateTrailer, 8) == 0;
}

bool Network::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(kWeightsMagic, 8);
    int32_t t = adamT;
    out.write(reinterpret_cast<const char*>(&t), sizeof(t));
    accInput.save(out); globalBranch.save(out); trunk.save(out);
    valueHidden.save(out); valueOut.save(out);
    tacticalHidden.save(out); tacticalOut.save(out);
    strategicHidden.save(out); strategicOut.save(out);
    gateOut.save(out);
    auxHidden.save(out); materialOut.save(out); territoryOut.save(out); phaseOut.save(out);
    return static_cast<bool>(out);
}

bool Network::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, kWeightsMagic, 8) != 0) return false; // wrong feature layout (see network.hpp)
    int32_t t = 0;
    in.read(reinterpret_cast<char*>(&t), sizeof(t));
    adamT = t;
    accInput.load(in); globalBranch.load(in); trunk.load(in);
    valueHidden.load(in); valueOut.load(in);
    tacticalHidden.load(in); tacticalOut.load(in);
    strategicHidden.load(in); strategicOut.load(in);
    gateOut.load(in);
    auxHidden.load(in); materialOut.load(in); territoryOut.load(in); phaseOut.load(in);
    return static_cast<bool>(in);
}

bool Network::loadConvertedFromV6(const std::string& path) {
#ifndef CHECARDS_FEATURES_V7
    (void)path;
    return false;
#else
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, kV6WeightsMagic, 8) != 0) return false;
    int32_t t = 0;
    in.read(reinterpret_cast<char*>(&t), sizeof(t));
    adamT = 0; // a converted network starts a fresh optimizer
    auto readVec = [&](std::vector<float>& v) {
        in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    // accInput: v6 W is [1029 features x kAccHidden], feature = square * 21 + plane.
    std::vector<float> w6(static_cast<size_t>(kNumSquares * kV6PlanesPerSquare) * kAccHidden), b6(kAccHidden);
    readVec(w6);
    readVec(b6);
    std::fill(accInput.W.begin(), accInput.W.end(), 0.f);
    for (int sq = 0; sq < kNumSquares; sq++)
        for (int p = 0; p < kV6PlanesPerSquare; p++) {
            const size_t from = static_cast<size_t>(sq * kV6PlanesPerSquare + p) * kAccHidden;
            const size_t to = static_cast<size_t>(sq * kPlanesPerSquare + p) * kAccHidden;
            std::copy(w6.begin() + static_cast<std::ptrdiff_t>(from), w6.begin() + static_cast<std::ptrdiff_t>(from + kAccHidden),
                      accInput.W.begin() + static_cast<std::ptrdiff_t>(to));
        }
    accInput.b = b6;
    // globalBranch: W is [kGlobalHidden x inputs] row-major; v6 has 30 inputs, v7 appends 6 zero columns.
    std::vector<float> g6(static_cast<size_t>(kGlobalHidden) * kV6GlobalFeatures), gb6(kGlobalHidden);
    readVec(g6);
    readVec(gb6);
    std::fill(globalBranch.W.begin(), globalBranch.W.end(), 0.f);
    for (int o = 0; o < kGlobalHidden; o++)
        for (int i = 0; i < kV6GlobalFeatures; i++)
            globalBranch.W[static_cast<size_t>(o * kNumGlobalFeatures + i)] = g6[static_cast<size_t>(o * kV6GlobalFeatures + i)];
    globalBranch.b = gb6;
    trunk.load(in);
    valueHidden.load(in); valueOut.load(in);
    tacticalHidden.load(in); tacticalOut.load(in);
    strategicHidden.load(in); strategicOut.load(in);
    gateOut.load(in);
    auxHidden.load(in); materialOut.load(in); territoryOut.load(in); phaseOut.load(in);
    if (!in) return false;
    if (in.peek() != std::ifstream::traits_type::eof()) return false; // not exactly a v6 layout
    auto zeroMoments = [](auto& l) {
        std::fill(l.mW.begin(), l.mW.end(), 0.f); std::fill(l.vW.begin(), l.vW.end(), 0.f);
        std::fill(l.mb.begin(), l.mb.end(), 0.f); std::fill(l.vb.begin(), l.vb.end(), 0.f);
    };
    zeroMoments(accInput); zeroMoments(globalBranch);
    return true;
#endif
}

void Network::refreshAccumulator(const Board& board, Faction perspective, const BeliefState& belief, bool concreteKnown,
                                  std::vector<float>& hiddenPreactOut) const {
    ScopedNs profNs(hotPathProfile().accNs);
    auto sparse = fullPieceSquareFeatures(board, perspective, belief, concreteKnown);
    accInput.forward(sparse, hiddenPreactOut);
}

void Network::updateAccumulatorForSquare(std::vector<float>& hiddenPreact, const std::array<float, kPlanesPerSquare>& oldPlanes,
                                          const std::array<float, kPlanesPerSquare>& newPlanes, Coordinate sq) const {
    int base = squareIndex(sq) * kPlanesPerSquare;
    ScopedNs profNs(hotPathProfile().accNs);
    for (int p = 0; p < kPlanesPerSquare; p++) {
        float delta = newPlanes[p] - oldPlanes[p];
        if (delta == 0.f) continue;
        const float* row = &accInput.W[static_cast<size_t>(base + p) * kAccHidden];
        for (int h = 0; h < kAccHidden; h++) hiddenPreact[h] += delta * row[h];
    }
}

void Network::quantizeAccumulator(QuantizedAccumulator& q) const {
    q.numFeatures = accInput.numFeatures;
    q.outSize = accInput.outSize;
    q.W.resize(accInput.W.size());
    for (size_t i = 0; i < accInput.W.size(); i++) {
        float v = accInput.W[i] * QuantizedAccumulator::kScale;
        v = std::max(-32000.f, std::min(32000.f, v));
        q.W[i] = static_cast<int16_t>(std::lround(v));
    }
    q.b.resize(accInput.b.size());
    for (size_t i = 0; i < accInput.b.size(); i++) {
        float v = accInput.b[i] * QuantizedAccumulator::kScale;
        v = std::max(-32000.f, std::min(32000.f, v));
        q.b[i] = static_cast<int16_t>(std::lround(v));
    }
}

// Only valid for one-hot (weight==1.0) active features — i.e. concreteKnown
// evaluation, the hot path inside MCTS rollouts. Fog-aware belief-weighted
// evaluation always goes through the float accInput.forward() path instead.
void Network::quantizedAccumulate(const QuantizedAccumulator& q, const std::vector<WeightedFeature>& active,
                                   std::vector<float>& hiddenOut) {
    thread_local std::vector<int32_t> acc;
    acc.assign(q.outSize, 0);
    for (int h = 0; h < q.outSize; h++) acc[h] = q.b[h];

#if defined(__AVX2__)
    for (const auto& f : active) {
        const int16_t* row = &q.W[static_cast<size_t>(f.index) * q.outSize];
        int h = 0;
        for (; h + 16 <= q.outSize; h += 16) {
            __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + h));
            __m256i lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(wv));
            __m256i hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(wv, 1));
            __m256i accLo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc[h]));
            __m256i accHi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc[h + 8]));
            accLo = _mm256_add_epi32(accLo, lo);
            accHi = _mm256_add_epi32(accHi, hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[h]), accLo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[h + 8]), accHi);
        }
        for (; h < q.outSize; h++) acc[h] += row[h];
    }
#else
    for (const auto& f : active) {
        const int16_t* row = &q.W[static_cast<size_t>(f.index) * q.outSize];
        for (int h = 0; h < q.outSize; h++) acc[h] += row[h];
    }
#endif

    hiddenOut.resize(q.outSize);
    for (int h = 0; h < q.outSize; h++) {
        float v = static_cast<float>(acc[h]) / QuantizedAccumulator::kScale;
        hiddenOut[h] = v; // pre-activation; caller applies ReLU (see header note)
    }
}

} // namespace checards
