# CHECARDS engine build.
#
#   make            -> builds bin/checards (release, -O3, native SIMD if available)
#   make tests       -> builds every tests/smoke_*.cpp into bin/
#   make check       -> builds and runs the full test suite
#   make debug       -> debug build (asserts on, -O0 -g -fsanitize=address,undefined)
#   make fir         -> PORTABLE build for clusters (see below): AVX2 only, objects kept in build/obj-portable
#   make clean
#
# CLUSTERS (Alliance/FIR): the default -march=native bakes in whatever CPU the machine you compile ON has. If the
# login node and the compute nodes differ (FIR's CPU nodes are Zen 5, its GPU nodes Zen 4), a native binary can
# die with "illegal instruction" on the other kind. `make fir` targets x86-64-v3 (AVX2/FMA/BMI2), which both
# generations run, and which is what the quantized accumulator's vector path needs anyway.
#
# TypeScript engine bridge (needs Node.js >= 18; see ts_bridge/README.md):
#   make ts-bridge   -> bundles the TS smart engine into ts_bridge/dist/ts_engine_bridge.mjs
#                       (TS_ENGINE_SRC=../Checards/src/services builds against your live repo)
#   make ts-check    -> bin/checards ts-check: end-to-end self-test of the C++ <-> TS link
#   make ts-test     -> the Node-side protocol test (no C++ involved)

CXX      ?= g++
STD      := -std=c++17
INCLUDE  := -Iinclude
WARN     := -Wall -Wextra
THREADS  := -pthread

# AVX2 gives the quantized accumulator path (network.cpp) its vectorized
# code path; falls back to a portable scalar loop automatically if unset.
NATIVE   := -march=native
RELFLAGS := -O3 $(NATIVE) -DNDEBUG
# Tests deliberately do NOT get -DNDEBUG: their pass/fail signal is
# assert(), which -DNDEBUG silently compiles out to a no-op. Optimized but
# with asserts live is what "test build" means here.
TESTFLAGS := -O2 $(NATIVE)
DBGFLAGS := -O0 -g -fsanitize=address,undefined -fno-omit-frame-pointer

SRC := src/board.cpp src/combat.cpp src/features.cpp src/network.cpp src/search.cpp src/selfplay.cpp \
       src/child_process.cpp src/ts_bridge.cpp src/ts_actor.cpp src/arena.cpp src/trainer.cpp \
       src/game_record.cpp src/algo_bot.cpp src/suite.cpp
# Objects live in build/obj (not build/): this build now tracks header dependencies (-MMD), and a fresh directory
# guarantees that objects compiled by an older Makefile — which had NO header tracking — are never linked against
# the changed headers (types.hpp/board.hpp changed the size of Tile; a stale object would corrupt memory silently).
OBJDIR := build/obj
BINDIR := bin
DEPFLAGS := -MMD -MP

OBJS := $(patsubst src/%.cpp,$(OBJDIR)/%.o,$(SRC))

.PHONY: all tests check debug clean fir v7 parity ts-bridge ts-bridge-deps ts-check ts-test

all: $(BINDIR)/checards

$(OBJDIR)/%.o: src/%.cpp | $(OBJDIR)
	$(CXX) $(STD) $(RELFLAGS) $(WARN) $(THREADS) $(INCLUDE) $(DEPFLAGS) -c $< -o $@

-include $(OBJS:.o=.d)

$(BINDIR)/checards: $(OBJS) src/main.cpp | $(BINDIR)
	$(CXX) $(STD) $(RELFLAGS) $(WARN) $(THREADS) $(INCLUDE) $(OBJS) src/main.cpp -o $@

TEST_SRCS := $(wildcard tests/smoke_*.cpp)
TEST_BINS := $(patsubst tests/%.cpp,$(BINDIR)/%,$(TEST_SRCS))

tests: $(TEST_BINS)

$(BINDIR)/smoke_%: tests/smoke_%.cpp $(OBJS) | $(BINDIR)
	$(CXX) $(STD) $(TESTFLAGS) $(WARN) $(THREADS) $(INCLUDE) $(OBJS) $< -o $@

check: tests
	@for t in $(TEST_BINS); do \
		echo "=== running $$t ==="; \
		./$$t || exit 1; \
	done
	@echo; echo "All test suites passed."

debug:
	$(CXX) $(STD) $(DBGFLAGS) $(WARN) $(THREADS) $(INCLUDE) $(SRC) src/main.cpp -o $(BINDIR)/checards_debug

$(OBJDIR) $(BINDIR):
	mkdir -p $@

clean:
	rm -rf build $(BINDIR)

# PLAN_V7 P1a: the v7 feature layout (appended planes/globals). Separate object and binary directories, so a v7
# object can never be linked into a v6 binary. `make v7` then `bin-v7/checards convert-v7 --in OLD --out NEW`.
V7_OBJDIR ?= build/obj-v7
V7_BINDIR ?= bin-v7
v7:
	$(MAKE) NATIVE="$(NATIVE) -DCHECARDS_FEATURES_V7" OBJDIR=$(V7_OBJDIR) BINDIR=$(V7_BINDIR) all tests

# Browser-parity build (PLAN_V9 Gate 0b.4): the bot's random draws follow libc++ (the wasm build's standard library)
# and no FMA contraction (wasm has none), so `bin-parity/checards replay-bot --games tools/parity/browser_games.jsonl`
# replays the browser's games move for move. Not for measuring: same strength, different random stream.
parity:
	$(MAKE) NATIVE="$(NATIVE) -ffp-contract=off -DCHECARDS_LIBCXX_RANDOM" OBJDIR=build/obj-parity BINDIR=bin-parity all

# Portable cluster build. A separate object directory, so portable and native objects can never be mixed.
fir:
	$(MAKE) NATIVE=-march=x86-64-v3 OBJDIR=build/obj-portable all

# ---- TypeScript engine bridge ---------------------------------------------------------------
NODE ?= node
TS_ENGINE_SRC ?=

ts-bridge-deps:
	cd ts_bridge && npm install

ts-bridge:
	$(NODE) ts_bridge/build.mjs $(if $(TS_ENGINE_SRC),--engine-src $(TS_ENGINE_SRC),)

ts-test:
	$(NODE) ts_bridge/test/protocol_test.mjs

ts-check: $(BINDIR)/checards
	./$(BINDIR)/checards ts-check
