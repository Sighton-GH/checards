#pragma once
// =============================================================================
// network.hpp — the multi-head evaluator.
//
//   piece-square features (1029, belief-weighted) -> accInput (256)   -+
//                                                                       +-> concat(288) -> trunk(128) -> heads
//   global features (30)                          -> globalBranch(32) -+
//
// Heads read off the shared 128-wide trunk:
//   value        : 128->32->3   softmax  (Win/Draw/Loss from `perspective`)
//   tacticalPolicy   : 128->192->399 logits over the atomic action space
//   strategicPolicy  : 128->192->399 logits over the atomic action space
//   tacticalityGate  : 128->1   sigmoid, learned blend weight (see search.hpp)
//   material/territory/phase : share a 128->24 aux trunk, then three small
//                              linear read-outs (regression/regression/softmax)
//
// WHY TWO POLICY HEADS: the brainstorm asked for tactical vs strategic
// separation ("immediate danger" vs "long-term position"). They are trained
// on two different targets built from the *same* search tree — see
// selfplay.hpp for exactly how — rather than being two copies of the same
// signal, so they specialize instead of duplicating each other.
//
// WHY A LEARNED GATE INSTEAD OF A HAND-WRITTEN ONE: a hard-coded "is this
// tactical" rule (e.g. "any capture available") is brittle and ignores
// context (a capture that loses material is not really a tactical
// opportunity). The gate head is trained directly against whether the
// position actually contained a forcing move worth taking, so search.hpp's
// blend adapts instead of following a fixed heuristic.
// =============================================================================

#include <array>
#include <string>
#include <vector>
#include "checards/action.hpp"
#include "checards/features.hpp"
#include "checards/layers.hpp"

namespace checards {

class Network {
public:
    static constexpr int kAccHidden = 256;
    static constexpr int kGlobalHidden = 32;
    static constexpr int kSharedTrunk = 128;
    static constexpr int kPolicyHidden = 192;
    static constexpr int kAuxHidden = 24;
    static constexpr int kValueHidden = 32;

    SparseInputLayer accInput;     // 1029 -> 256
    DenseLayer globalBranch;       // 30   -> 32
    DenseLayer trunk;              // 288  -> 128

    DenseLayer valueHidden, valueOut;           // 128->32, 32->3
    DenseLayer tacticalHidden, tacticalOut;     // 128->192, 192->399
    DenseLayer strategicHidden, strategicOut;   // 128->192, 192->399
    DenseLayer gateOut;                         // 128->1
    DenseLayer auxHidden;                       // 128->24
    DenseLayer materialOut, territoryOut, phaseOut; // 24->1, 24->1, 24->3

    int adamT = 0;

    Network() = default;
    explicit Network(std::mt19937& rng);

    struct Output {
        std::array<float, 3> wdl{};
        std::array<float, kNumAtomicActions> tacticalLogits{};
        std::array<float, kNumAtomicActions> strategicLogits{};
        float tacticalityGate = 0.5f;
        float materialEval = 0.f;
        float territoryEval = 0.5f;
        std::array<float, 3> phase{};
    };

    // Every intermediate activation needed to backprop a single example.
    struct ForwardCache {
        std::vector<float> h1Preact, h1Act;     // accumulator
        std::vector<float> g1Preact, g1Act;     // global branch
        std::vector<float> concatAct;           // [h1Act ; g1Act]
        std::vector<float> trunkPreact, trunkAct;

        std::vector<float> valueHPre, valueHAct, valueOutPre;
        std::vector<float> tactHPre, tactHAct, tactOutPre;
        std::vector<float> stratHPre, stratHAct, stratOutPre;
        std::vector<float> gatePre;
        std::vector<float> auxHPre, auxHAct, matPre, terrPre, phasePre;

        std::vector<WeightedFeature> sparseInput; // kept for backward()
        std::array<float, kNumGlobalFeatures> globalInput{};
    };

    Output forward(const std::vector<WeightedFeature>& sparse, const std::array<float, kNumGlobalFeatures>& global,
                    ForwardCache* cache = nullptr) const;

    // Shared tail of forward(), starting from an already-activated
    // accumulator output. Used directly by forwardFromAccumulator() so the
    // incremental hot path and the full recompute path can't drift apart.
    Output forwardCommon(const std::vector<float>& h1Act, const std::array<float, kNumGlobalFeatures>& global,
                          ForwardCache* cache) const;

    struct Targets {
        std::array<float, 3> wdl{};
        std::array<float, kNumAtomicActions> tacticalPolicy{}; // pre-normalized; zero on unvisited/illegal actions
        std::array<float, kNumAtomicActions> strategicPolicy{};
        float gate = 0.f;
        float material = 0.f;
        float territory = 0.f;
        std::array<float, 3> phase{};
    };

    // Head loss weights (aux heads deliberately weighted down: they exist to
    // shape the shared trunk's representation, not to dominate training).
    struct LossWeights {
        float value = 1.0f, tacticalPolicy = 1.0f, strategicPolicy = 0.7f; // rebalanced 1.0->0.7: strategic is the noisiest head (~49% of total loss at last checkpoint); revisit with metrics.csv
        float gate = 0.1f, material = 0.1f, territory = 0.1f, phase = 0.1f;
    };

    // Per-head loss breakdown, for training diagnostics — a single combined
    // scalar can't tell you WHICH head is misbehaving. Optional out-param
    // on accumulateGradients (default nullptr) so existing callers are
    // unaffected.
    struct LossBreakdown {
        float total = 0.f;
        float value = 0.f, tacticalPolicy = 0.f, strategicPolicy = 0.f;
        float gate = 0.f, material = 0.f, territory = 0.f, phase = 0.f;
    };

    // Runs forward + backward for one example and ACCUMULATES gradients into
    // every layer (does not step the optimizer). Returns the scalar loss for
    // logging. Call applyGradients() after a minibatch of these.
    // NOTE: no default argument for `weights` here — GCC/Clang both reject a
    // default member-initializer-backed type as a default *argument* value
    // referenced from within the same enclosing class body. Callers pass
    // Network::LossWeights{} explicitly (selfplay.cpp does).
    float accumulateGradients(const std::vector<WeightedFeature>& sparse,
                               const std::array<float, kNumGlobalFeatures>& global,
                               const Targets& targets, const LossWeights& weights, LossBreakdown* breakdown = nullptr);

    // maxGradNorm: global L2-norm gradient clipping across every layer's
    // batch-averaged gradient at once (direction preserved, magnitude
    // capped) — a guard against a rare high-loss example in one minibatch
    // disproportionately corrupting the weights via a single Adam step.
    // 10.0 is a generous starting default (rarely triggers in the common
    // case), not a value derived from real training data; pass 0 to
    // disable clipping entirely.
    void applyGradients(float lr, int batchSize, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f,
                         float maxGradNorm = 10.0f);
    // P2.5: move this network's evaluation weights toward `src` by one EMA
    // step: dst = decay*dst + (1-decay)*src. Only W/b are touched (the
    // optimizer moments in `dst` are irrelevant to inference); decay <= 0 is
    // a no-op, and decay is clamped to [0,1). The caller owns the schedule.
    void updateEmaFrom(const Network& src, float decay);
    // --- Data-parallel training (trainer's --train-shards) ----------------------------------------
    // Zero every layer's gradient buffer (weights, Adam moments and adamT untouched).
    void zeroGradients();
    // Adds every gradient buffer of `src` into this network's and zeroes `src`'s ("consume").
    // The trainer combines per-shard partial gradients this way in FIXED shard order, so the
    // result is identical for any thread count. consumeGradientsFrom() + applyGradients() is the
    // serial accumulate-then-step loop up to float association order (shards=1 stays bit-exact).
    void consumeGradientsFrom(Network& src);
    // Copies only the evaluation weights/biases (W/b) of every layer from `src`. Optimizer
    // moments, gradients and adamT are left untouched. The sharded trainer must call this at
    // the start of EVERY Adam step: the per-shard copies do the forward pass, so stale copies
    // would keep evaluating the iteration-start model while `net` itself moves.
    void copyWeightsFrom(const Network& src);

    bool save(const std::string& path) const;
    // Plain weights files carry a layout magic: "CHKNNUE1" = v6 features, "CHKNNUE7" = v7 features (PLAN_V7 P1a).
    // load() refuses the other layout's file instead of reading misaligned floats.
    bool load(const std::string& path);
    // v7 builds only: reads a v6 ("CHKNNUE1") weights file into this network, copying every v6 weight to its v7
    // position and giving every NEW input zero weights, so the result computes exactly what the v6 network did.
    // Also requires the file to end exactly where the v6 layout ends. Always false in a v6 build.
    bool loadConvertedFromV6(const std::string& path);

    // --- Resumable-training support (trainer.hpp) ---------------------------------------------------
    // Same bytes as save(), but written to "<path>.tmp" and renamed into place, so a reader (or a restarted
    // job) never sees a half-written weights file.
    bool saveAtomic(const std::string& path) const;
    // Identifies every tensor shape in this build. Two builds can exchange weights / training states iff
    // their tags are equal; the champion pool stores the tag of each member so that a pool written by an
    // incompatible build is detected (and skipped with a warning) instead of being loaded as garbage.
    static std::string archTag();
    // Weights + Adam moments + step counter. A resumed run needs the moments: with m and v restarted from
    // zero while the bias correction has already decayed to ~1, the first Adam steps after a restart are
    // roughly 3x too large. Atomic like saveAtomic(). load requires a Network already constructed (sized).
    bool saveTrainingState(const std::string& path) const;
    bool loadTrainingState(const std::string& path);

    // --- Incremental accumulator maintenance ---
    // All three operate on the accumulator's PRE-activation values (ReLU is
    // nonlinear, so deltas can only be summed before it is applied). Call
    // reluInplace() (layers.hpp) — or just forwardFromAccumulator(), which
    // does it internally — when you need the activated vector.
    void refreshAccumulator(const Board& board, Faction perspective, const BeliefState& belief, bool concreteKnown,
                             std::vector<float>& hiddenPreactOut) const;
    void updateAccumulatorForSquare(std::vector<float>& hiddenPreact, const std::array<float, kPlanesPerSquare>& oldPlanes,
                                     const std::array<float, kPlanesPerSquare>& newPlanes, Coordinate sq) const;
    // Completes evaluation given an already-current PRE-activation accumulator
    // state (skips the accInput stage). Used by search.hpp's hot path together
    // with the incremental updates above.
    Output forwardFromAccumulator(const std::vector<float>& hiddenPreact, const std::array<float, kNumGlobalFeatures>& global) const;

    // --- Quantized inference path for the accumulator (AVX2 when available) ---
    struct QuantizedAccumulator {
        static constexpr float kScale = 64.0f;
        int numFeatures = 0, outSize = 0;
        std::vector<int16_t> W, b;
    };
    void quantizeAccumulator(QuantizedAccumulator& q) const;
    static void quantizedAccumulate(const QuantizedAccumulator& q, const std::vector<WeightedFeature>& active,
                                     std::vector<float>& hiddenOut);
};

} // namespace checards
