#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include "checards/network.hpp"

using namespace checards;

static float computeLossOnly(const Network& net, const std::vector<WeightedFeature>& sparse,
                              const std::array<float, kNumGlobalFeatures>& global,
                              const Network::Targets& targets, const Network::LossWeights& w) {
    Network::Output out = net.forward(sparse, global, nullptr);
    float loss = 0.f;
    for (int i = 0; i < 3; i++) loss += -w.value * targets.wdl[i] * std::log(std::max(1e-8f, out.wdl[i]));
    auto smT = softmaxArr(out.tacticalLogits);
    for (int i = 0; i < kNumAtomicActions; i++)
        if (targets.tacticalPolicy[i] > 0.f) loss += -w.tacticalPolicy * targets.tacticalPolicy[i] * std::log(std::max(1e-8f, smT[i]));
    auto smS = softmaxArr(out.strategicLogits);
    for (int i = 0; i < kNumAtomicActions; i++)
        if (targets.strategicPolicy[i] > 0.f) loss += -w.strategicPolicy * targets.strategicPolicy[i] * std::log(std::max(1e-8f, smS[i]));
    float g = out.tacticalityGate, gt = targets.gate;
    loss += -w.gate * (gt * std::log(std::max(1e-8f, g)) + (1 - gt) * std::log(std::max(1e-8f, 1 - g)));
    float md = out.materialEval - targets.material;
    loss += w.material * md * md;
    float t = out.territoryEval, tt = targets.territory;
    loss += -w.territory * (tt * std::log(std::max(1e-8f, t)) + (1 - tt) * std::log(std::max(1e-8f, 1 - t)));
    // NOTE: out.phase (like out.wdl) is already post-softmax — unlike
    // out.tacticalLogits/out.strategicLogits, which are raw logits. Do not
    // re-apply softmax here, or this test double-softmaxes and produces a
    // spurious gradient mismatch against the (correct) implementation in
    // network.cpp, which recomputes softmax from the raw cached pre-softmax
    // logits, not from Output::phase.
    for (int i = 0; i < 3; i++) loss += -w.phase * targets.phase[i] * std::log(std::max(1e-8f, out.phase[i]));
    return loss;
}

int main() {
    std::mt19937 rng(7);
    Network net(rng);

    std::vector<WeightedFeature> sparse = {{5, 1.0f}, {100, 0.6f}, {100 + 1, 0.4f}, {700, 1.0f}, {1028, 1.0f}};
    std::array<float, kNumGlobalFeatures> global{};
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (auto& x : global) x = u(rng);

    Network::Targets targets;
    targets.wdl = {0.7f, 0.2f, 0.1f};
    targets.tacticalPolicy[10] = 0.5f; targets.tacticalPolicy[20] = 0.5f;
    targets.strategicPolicy[15] = 0.3f; targets.strategicPolicy[25] = 0.7f;
    targets.gate = 0.8f;
    targets.material = 0.3f;
    targets.territory = 0.6f;
    targets.phase = {0.1f, 0.8f, 0.1f};
    Network::LossWeights w;

    float lossAtCall = net.accumulateGradients(sparse, global, targets, w);
    std::cout << "loss at accumulateGradients() call: " << lossAtCall << "\n";

    auto checkParam = [&](std::vector<float>& W, std::vector<float>& gradW, size_t idx, const char* name, float eps = 3e-3f) {
        float orig = W[idx];
        W[idx] = orig + eps;
        float lp = computeLossOnly(net, sparse, global, targets, w);
        W[idx] = orig - eps;
        float lm = computeLossOnly(net, sparse, global, targets, w);
        W[idx] = orig;
        float numeric = (lp - lm) / (2 * eps);
        float analytic = gradW[idx];
        float relErr = std::abs(numeric - analytic) / std::max(1e-3f, std::abs(numeric) + std::abs(analytic));
        // Absolute floor: a float32 central difference on a loss of ~12 carries ~2e-4 of rounding noise, so a
        // near-zero gradient can miss 3% relative error without any backprop error (seen in the v7 build, whose
        // different parameter count changes the random init: numeric -0.00286/-0.00270/-0.00362/-0.00197 at
        // eps 1e-3/3e-3/1e-2/3e-2 around analytic -0.00295).
        const bool ok = relErr < 0.03f || std::abs(numeric - analytic) < 5e-4f;
        std::cout << "  [" << name << "#" << idx << "] numeric=" << numeric << " analytic=" << analytic
                  << " relErr=" << relErr << (ok ? "  OK" : "  <<<< MISMATCH") << std::endl;
        assert(ok);
    };

    checkParam(net.accInput.W, net.accInput.gradW, 5 * Network::kAccHidden + 3, "accInput.W(feat5,h3)");
    checkParam(net.accInput.W, net.accInput.gradW, 700 * Network::kAccHidden + 100, "accInput.W(feat700,h100)");
    checkParam(net.globalBranch.W, net.globalBranch.gradW, 4, "globalBranch.W");
    checkParam(net.trunk.W, net.trunk.gradW, 50, "trunk.W");
    checkParam(net.valueOut.W, net.valueOut.gradW, 2, "valueOut.W");
    checkParam(net.tacticalOut.W, net.tacticalOut.gradW, 10 * Network::kPolicyHidden + 5, "tacticalOut.W(action10)");
    checkParam(net.strategicOut.W, net.strategicOut.gradW, 25 * Network::kPolicyHidden + 7, "strategicOut.W(action25)");
    checkParam(net.gateOut.W, net.gateOut.gradW, 3, "gateOut.W");
    checkParam(net.materialOut.W, net.materialOut.gradW, 1, "materialOut.W");
    checkParam(net.territoryOut.W, net.territoryOut.gradW, 1, "territoryOut.W", 3e-3f);
    checkParam(net.phaseOut.W, net.phaseOut.gradW, 2, "phaseOut.W", 3e-3f);
    checkParam(net.auxHidden.W, net.auxHidden.gradW, 5, "auxHidden.W", 3e-3f);
    checkParam(net.phaseOut.W, net.phaseOut.gradW, 2, "phaseOut.W");

    // P2.5: the EMA copy must be a pure weight-space convex update. Check a
    // sparse-input weight, a dense weight, and a bias; then verify decay <= 0
    // is a no-op and the source is not mutated.
    Network ema(rng), src(rng);
    const float oldAcc = ema.accInput.W[5], srcAcc = src.accInput.W[5];
    const float oldTrunk = ema.trunk.W[7], srcTrunk = src.trunk.W[7];
    const float oldBias = ema.valueOut.b[1], srcBias = src.valueOut.b[1];
    ema.updateEmaFrom(src, 0.9f);
    const float d = 0.9f;
    assert(std::abs(ema.accInput.W[5] - (d * oldAcc + (1.f - d) * srcAcc)) < 1e-6f);
    assert(std::abs(ema.trunk.W[7] - (d * oldTrunk + (1.f - d) * srcTrunk)) < 1e-6f);
    assert(std::abs(ema.valueOut.b[1] - (d * oldBias + (1.f - d) * srcBias)) < 1e-6f);
    assert(src.accInput.W[5] == srcAcc && src.trunk.W[7] == srcTrunk && src.valueOut.b[1] == srcBias);
    const float before = ema.trunk.W[7];
    ema.updateEmaFrom(src, 0.f);
    assert(ema.trunk.W[7] == before && "decay 0 leaves the EMA untouched");

    std::cout << "\nAll numeric-gradient checks passed (backprop implementation verified).\n";
    std::cout << "[ok] EMA update: weight-space convex combination, source untouched, decay 0 is a no-op\n";
    return 0;
}
