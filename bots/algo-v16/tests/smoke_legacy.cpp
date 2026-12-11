#include <cassert>
#include <iostream>
#include "checards/legacy_hybrid.hpp"

using namespace checards;
using namespace checards::legacy;

int main() {
    LegacyHybridActor red(Faction::Red, 1);
    LegacyHybridActor black(Faction::Black, 2);

    bool ok = red.bot.loadWeights("weights/bob.bin");
    if (!ok) ok = red.bot.loadWeights("bob.bin");
    if (!ok) {
        std::cout << "[skip] bob.bin not found relative to the working directory - this test only\n"
                     "       verifies loading + a short game, and is skipped (not failed) without\n"
                     "       weights available. Run from the project root with weights/bob.bin\n"
                     "       present for full coverage.\n";
        return 0;
    }
    black.bot.loadWeights("weights/bob.bin");
    red.bot.timeLimitMs = 150;
    black.bot.timeLimitMs = 150;

    std::mt19937 driverRng(42);
    std::vector<TrainingExample> unused;
    EndCondition end = playGame(red, black, driverRng, unused, 60);
    std::cout << "legacy-vs-legacy short game: end=" << static_cast<int>(end) << "\n";
    assert(end != EndCondition::Ongoing);
    std::cout << "\nLegacy hybrid actor integration smoke test passed.\n";
    return 0;
}
