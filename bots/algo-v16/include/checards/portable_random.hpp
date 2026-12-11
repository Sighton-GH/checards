#pragma once
// =============================================================================
// portable_random.hpp - random draws whose results do not depend on the C++ standard library.
//
// std::shuffle and std::uniform_int_distribution are implementation-defined: the same mt19937 stream gives
// different results under libstdc++ (the native w64devkit build) and libc++ (the browser's wasm32 build). That is
// why a native build cannot replay a browser game move for move even with the same seeds (PLAN_V9 Gate 0b.4).
//
// With CHECARDS_LIBCXX_RANDOM defined, prand::shuffle and prand::uniformInt follow libc++ on a 32-bit target
// exactly (uniform_int_distribution via __independent_bits_engine with rejection; shuffle as libc++'s __shuffle).
// Without it (the default) they ARE the standard-library calls, so every existing record and test is unchanged.
// uniform_real_distribution<double> needs no wrapper: both libraries compute (b - a) * generate_canonical + a with
// the same two-draw generate_canonical for mt19937.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <random>
#include <utility>
#include <algorithm>

namespace checards {
namespace prand {

// libc++ uniform_int_distribution<T>(a, b)(g) for a 32-bit T (or size_t/ptrdiff_t on wasm32) and an engine with
// the full 32-bit range (mt19937).
template <class URNG>
inline uint32_t libcxxUniformInt32(URNG& g, uint32_t a, uint32_t b) {
    static_assert(URNG::min() == 0 && URNG::max() == 0xFFFFFFFFu, "libc++ emulation assumes a full 32-bit engine");
    const uint32_t rp = b - a + 1;
    if (rp == 1) return a;
    if (rp == 0) return static_cast<uint32_t>(g());
    int w = 32 - __builtin_clz(rp) - 1;
    if ((rp & (0xFFFFFFFFu >> (32 - w))) != 0) ++w;
    const uint32_t mask = 0xFFFFFFFFu >> (32 - w);
    uint32_t u;
    do { u = static_cast<uint32_t>(g()) & mask; } while (u >= rp);
    return u + a;
}

// libc++ std::shuffle (uniform_int_distribution<ptrdiff_t>, 32-bit on wasm32).
template <class It, class URNG>
inline void libcxxShuffle(It first, It last, URNG& g) {
    auto d = std::distance(first, last);
    if (d < 2) return;
    --last;
    --d;
    for (; first < last; ++first, --d) {
        const uint32_t i = libcxxUniformInt32(g, 0u, static_cast<uint32_t>(d));
        if (i != 0) std::iter_swap(first, first + i);
    }
}

template <class Int, class URNG>
inline Int uniformInt(URNG& g, Int a, Int b) {
#ifdef CHECARDS_LIBCXX_RANDOM
    return static_cast<Int>(libcxxUniformInt32(g, static_cast<uint32_t>(a), static_cast<uint32_t>(b)));
#else
    return std::uniform_int_distribution<Int>(a, b)(g);
#endif
}

template <class It, class URNG>
inline void shuffle(It first, It last, URNG& g) {
#ifdef CHECARDS_LIBCXX_RANDOM
    libcxxShuffle(first, last, g);
#else
    std::shuffle(first, last, g);
#endif
}

} // namespace prand
} // namespace checards
