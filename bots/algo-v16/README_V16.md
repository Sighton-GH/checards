# Algo bot v16: the benchmark to beat

Algo bot v16 is a hand-built search bot for Checards. It does not use a neural network. It is the strongest version we have, and it is the opponent on the browser play page. This package gives you everything you need to play your bot against it, on the real C++ rules.

**The bar:** score above 0.5 against v16 over at least 200 colour-balanced games, counting a win as 1 and a draw as ½. With that many games, about 0.55 is needed before the edge is clearly real rather than noise.

## How the bot works

1. **Belief.** The bot keeps a distribution over where the opponent's hidden cards are. It starts from a prior fitted on past games, then updates the prior with every move, spawn and combat it sees. From that distribution it samples "worlds", meaning complete guesses of the hidden board.
2. **Turn search.** It enumerates whole turns of up to 3 micro-moves with a beam search. A spawn ends the turn. Each turn is scored by a hand-tuned evaluation averaged over the sampled worlds. The evaluation counts ace safety, joker cover, threats and material.
3. **One-turn equilibrium.** The top candidate turns, and the opponent's best replies across several worlds and views, form a small matrix game. The bot solves it with CFR+ and picks the turn that is safest against the worst reply. This stage is what makes it hard to exploit.

The bot is deterministic for a given seed. A move takes about 1 s on one core, and about 1.2 s in the browser (wasm).

## Build

```
make            # Linux/macOS, g++ or clang++, C++17 -> bin/checards
make fir        # portable x86-64-v3 build, if you will copy the binary to other machines
```

On Windows, run the same `make` inside w64devkit (MinGW-w64). Node.js is only needed if you also want to play the old TypeScript engine (`ts`).

## The v16 setting

v16 is the `algo` player with this option string. Every other `algo` option keeps its default.

```
algo:hiddenAceTarget=1,loneAce=150,aceGuard=60,prior=1,aceJoker=150,kl=1,hunt=1000,huntFlee=1,endCards=8,klOppLook=1,atkExpose=1,selfRead=0.5,atkFix=1,klOppPartial=1,quickWorlds=8
```

Older versions make a ladder, so you can measure progress before you can beat v16. Each version adds options to the one before it.

| Rung | Adds to the previous rung |
|---|---|
| v2 | `algo:hiddenAceTarget=1,loneAce=60,aceGuard=15,prior=1` |
| v13 | joker/ace weights, the CFR+ turn solve (`kl=1`), ace hunting, endgame cards |
| v14 | `atkExpose=1,selfRead=0.5` |
| v15 | `atkFix=1,klOppPartial=1` |
| v16 | `quickWorlds=8` |

`tools/play_vs_v16.py` has every rung's full option string.

## Three ways to play against it

### 1. Your bot runs inside this engine (a network `.bin` or a C++ actor)

```
bin/checards arena --a YOUR_PLAYER --b "algo:<v16 string above>" --games 200 --threads 8 --seed 1 --export games.jsonl
```

`YOUR_PLAYER` can be a network file, with `--a-search fixes` and `--sims N` or `--time-ms N`. It can also be any built-in player, such as `bench:mcts-200` or `bench:belief-800`. Arena games are colour-balanced and seed-paired. The output lists W/L/D, score, Elo with a 95% CI, and wins by colour. `--export` writes every game as a full-information record.

### 2. Your bot is an external program, in any language

`bin/checards play-server` speaks JSON lines over stdin/stdout. The real rules engine runs the game and only ever shows your side its own information set. `tools/play_vs_v16.py` is a working client that needs only the Python standard library. Replace `choose_action()` with your bot:

```
python tools/play_vs_v16.py --games 200 --opp v16 --export my_games.jsonl
python tools/play_vs_v16.py --games 50  --opp v13          # a lower rung
```

Your bot receives a `state` with these fields:

- `me`: 0 for Red, 1 for Black.
- `moves`: micro-moves left this turn.
- `board`: every non-empty square, cards bottom first. Each card has `o` (owner), `r` (revealed), and `n` (its name, when you can see it).
- `legal`: the legal actions. Moves look like `{f:[x,y], t:[x,y], c:"card"}` and spawns like `{s:1, col:x}`.
- `events`: the full move, spawn and combat log.
- `dead`: the cards each side has lost.
- `draw`: the draw-pile sizes.
- `turn`, `inact` and `inactMax`: the turn number and the draw-by-inactivity counter.

Return one entry of `legal`. The protocol commands are `hello`, `config`, `auto_setup`, `new`, `state`, `act`, `spawn`, `export` and `quit`. `runPlayServer()` in `src/main.cpp` documents the exact fields.

The client waits 0.3 s after each action, so a game takes 10 s or more even against a fast opponent. Use way 1 when you need thousands of games.

### 3. Play it yourself in the browser

https://claude.ai/artifact/8y2nKWMmbdgPvFW8EWmrf9 runs the same engine compiled to wasm. Choose "Algo bot v16".

## How strong it is

All results below are from v16's side. Draws are mostly inactivity draws between two careful players.

| Opponent | Games | v16 W-L-D | v16 score |
|---|---|---|---|
| TypeScript smart engine (`ts`) | 40 | 32-2-6 | 0.88 |
| X5, a cheating exploiter that sees all hidden cards | 40 | 5-0-35 | 0.56 |
| v15 | 40 | 6-5-29 | 0.51 |
| v16 + one-turn lookahead for its own partial turns (v17 candidate) | 200 | 19-24-157 | 0.49 |
| `bench:mcts-200` (flat determinized MCTS, in tree) | 40 | 38-0-2 | 0.98 |
| v2 | 40 | 1-0-39 | 0.51 |

v2 almost never attacks, so nearly every game against it is an inactivity draw. Use it as a check that your bot never loses, not as a measure of strength. The X5 row is the one to watch. X5 sees every hidden card, and it still converts only a few games against v16, because v16's turns are chosen to be safe against the worst reply rather than the expected one.

## Known weaknesses

These are fair game.

- **Two-turn tactics.** v16 looks one full turn ahead, its own turn plus the reply. A plan that sets up a raid over two turns can win, and a human has beaten it this way. One game had no safe turn at all by the time the bot could see the threat.
- **Inactivity draws.** v16 is cautious when no attack is clearly good, so many games end as inactivity draws. A bot that keeps safe pressure on, and converts small edges, scores well.
- **Belief at the start.** The prior is fitted on past games. Setups far from that data, such as aces in unusual columns, are read more slowly.

## What's in the package

```
README_V16.md          this file
Makefile, src/, include/, tests/    the engine (rules, arena, play-server, algo bot)
tools/play_vs_v16.py   external-bot client and ladder definitions
tools/play_server.py + play.html    local browser play against any player
```

The bot is in `src/algo_bot.cpp` and `include/checards/algo_bot.hpp`. Each option is documented in the header. Newer options in the code, such as `ownPartial`, `threatNext` and `klDeep`, are off in v16 and were not proven to help.
