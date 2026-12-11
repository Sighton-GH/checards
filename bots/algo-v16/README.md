# checards-v13: the algo-bot development tree (PLAN_V8)

A copy of `../checards-v4` (engine, tests, tools, Makefile), put under local git (no remote) on 2026-12-04, carrying
the algorithmic bot from v13 onwards. Plans and results: `../checards-fir/PLAN_V8_DRAFT.md` and `ALGO_STATUS.md`.
`../checards-v4/` and `../checards-algo/` are left untouched.

History:
1. the `checards-v4` import;
2. algo bot v13, rebuilt from `checards-algo/runs/*.pre_v13` + `algo_v13.diff` (its binary is byte-identical to the
   2026-11-27 v13 binary);
3. Gate 0: the cheat guard and the extended fairness test;
4. the v16 benchmark's `algo_bot` and play tools (`checards-algo-v16.tgz`). The v16 code plays v13's option string
   identically, so one binary hosts the whole ladder;
5. the v16 fairness configs made required;
6. browser parity: `checards replay-bot`, `include/checards/portable_random.hpp`, `make parity`.

Tags: `algo-v13` (b5c11e6) and `algo-v16` (37bdf74; its `checards.exe` md5 is `dd8ecf6b...`). Frozen release binaries
are in `bin-frozen/` (gitignored): `checards-algo-v13.exe` (`bd0400d1...`, identical to the 2026-11-27 build) and
`checards-algo-v16.exe` (`dd8ecf6b...`). Freeze a copy of the exe per experiment: a running exe locks the file.

## Browser parity

The browser page runs this engine compiled to wasm with libc++. The native build uses libstdc++, whose `std::shuffle`
and `uniform_int_distribution` turn the same seed into different draws, so the same game diverges within a few moves.
Same strength, different random stream. To replay the browser's games move for move:

```
make parity                                   # -DCHECARDS_LIBCXX_RANDOM -ffp-contract=off -> bin-parity/
bin-parity/checards replay-bot --games tools/parity/browser_games.jsonl    # exit 0 = every game identical
```

`replay-bot` also checks the deal and the bot's setup (play-server seeding) and prints the bot's time per turn. Add new
browser records to `tools/parity/` and keep this check passing before trusting local numbers for a browser release.

## Build and test (w64devkit)

```
make -j16 OBJDIR=build/obj-win BINDIR=bin-dev all tests
make OBJDIR=build/obj-win BINDIR=bin-dev check
make -j16 NATIVE="-march=native -DCHECARDS_FEATURES_V7" OBJDIR=build/obj-v7 BINDIR=bin-v7 all tests
make NATIVE="-march=native -DCHECARDS_FEATURES_V7" OBJDIR=build/obj-v7 BINDIR=bin-v7 check
```

Run the two builds' checks one after the other, never at once (they share `%TEMP%/checards_trainer_tests`).

## The ladder (option strings; later keys override earlier ones)

```
v2  = algo:hiddenAceTarget=1,loneAce=60,aceGuard=15,prior=1
v13 = algo:hiddenAceTarget=1,loneAce=60,aceGuard=15,prior=1,aceJoker=150,aceGuard=60,loneAce=150,kl=1,hunt=1000,huntFlee=1,endCards=8,klOppLook=1
v16 = algo:hiddenAceTarget=1,loneAce=150,aceGuard=60,prior=1,aceJoker=150,kl=1,hunt=1000,huntFlee=1,endCards=8,klOppLook=1,atkExpose=1,selfRead=0.5,atkFix=1,klOppPartial=1,quickWorlds=8
```

The README's v13 string orders the keys differently but sets the same values.

Example: `bin-dev/checards arena --a "<v13>" --b ts --ts-bridge tools/ts/ts_engine_bridge.mjs --games 100 --threads 20 --seed S --export games.jsonl --json`

## Fairness

- `cheat=1` (the X3/X5 exploiter panel) reads the opponent's hidden cards. `arena` and `algo-spsa` refuse it unless
  `--allow-cheat` is given; `play-server` never allows it.
- `smoke_algo` checks that every release option string decides identically when the opponent's hidden identities and
  private move counts are permuted, and that a `cheat=1` bot is caught by the same check.
- Any new option needs a row in `testFairnessReleaseOptions` before it is measured.

## Measurement tools (PLAN_V9 Phase 1)

- `checards arena ... --results R.jsonl` adds per-game losses; the JSON has `ace_diff_a` / `card_diff_a` with paired CIs.
- `python -I tools/sprt.py --a A --b B --elo0 0 --elo1 10 --out runs/x [-- extra arena args]`: sequential test on colour
  pairs (`--metric aces --d0 0 --d1 0.1` for the ace differential). It answers better-or-not; its stopped-run mean is biased.
- `python -I tools/seeds.py next --what "..."`: a fresh dev seed, recorded in `tools/seeds.tsv`. Held-out seeds
  (50000-59999) need `--heldout --allow-heldout` and are for claims only.
- `tools/gauntlet.tsv`: the opponents (name, spec, notes). Every fair algo entry is fairness-checked by `smoke_algo`.
- `checards fit-prior --games G.jsonl --player ID --out P.txt`, then the algo option `priorPath=P.txt`.
- `checards suite-pilot --games G.jsonl --ref algo:OPTS [--bot ID]`: the ace-safety oracle on every recorded ace loss.

