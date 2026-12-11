#pragma once
// =============================================================================
// parallel.hpp — seed derivation and the tiny worker pool behind parallel self-play and arena matches.
//
// DETERMINISM CONTRACT. Everything random in a game is derived from mixSeed(...) of (run seed, purpose, iteration,
// game index), never from a shared RNG that games consume in turn. A game is therefore a pure function of its
// index: it plays out identically whichever worker picks it up and however many workers there are. Results are
// stored by game index and merged in index order, so the same holds for everything built from them.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>

namespace checards {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t mixSeed(uint64_t a, uint64_t b) { return splitmix64(a ^ splitmix64(b)); }
inline uint64_t mixSeed(uint64_t a, uint64_t b, uint64_t c) { return mixSeed(mixSeed(a, b), c); }
inline uint64_t mixSeed(uint64_t a, uint64_t b, uint64_t c, uint64_t d) { return mixSeed(mixSeed(a, b, c), d); }

// std::mt19937 only takes a 32-bit seed directly; seed_seq spreads all 64 bits over its whole state.
inline std::mt19937 makeRng(uint64_t seed) {
    std::seed_seq ss{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    return std::mt19937(ss);
}

// Runs fn(index, workerId) for index in [0, n) on `workers` threads (the calling thread is worker 0).
// Indices are handed out in increasing order; once `cancel` becomes true no new index is started.
// fn must not throw (an exception escaping a worker thread would terminate the process).
template <class F>
void parallelFor(int n, int workers, const std::atomic<bool>* cancel, F&& fn) {
    std::atomic<int> next{0};
    auto body = [&](int workerId) {
        for (;;) {
            if (cancel && cancel->load(std::memory_order_relaxed)) return;
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            fn(i, workerId);
        }
    };
    const int w = std::max(1, std::min(workers, n));
    if (w == 1) { body(0); return; }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(w - 1));
    for (int t = 1; t < w; t++) pool.emplace_back(body, t);
    body(0);
    for (auto& th : pool) th.join();
}

} // namespace checards
