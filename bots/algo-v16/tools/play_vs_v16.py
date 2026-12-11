#!/usr/bin/env python3
"""play_vs_v16.py - play your own bot against Algo bot v16 (or any ladder rung) over the play-server protocol.

    python tools/play_vs_v16.py --games 20                 # random-move stub vs v16, prints W-L-D
    python tools/play_vs_v16.py --games 20 --opp v13       # an easier rung of the ladder
    python tools/play_vs_v16.py --games 2 --verbose        # show each state the bot sees

Plug your engine in by replacing choose_action() below (or importing this file and passing your own function to
play_match). Your bot only ever sees its own information set: your cards by name, the opponent's cards as hidden
unless revealed, the event log, and the list of legal actions. The rules are the real C++ driver (bin/checards).

Standard library only. Needs the built engine: bin/checards (Linux/macOS) or bin/checards.exe (Windows).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# The ladder. v16 is the benchmark; the others are weaker rungs for measuring progress.
V2 = "algo:hiddenAceTarget=1,loneAce=60,aceGuard=15,prior=1"
V13 = ("algo:hiddenAceTarget=1,loneAce=150,aceGuard=60,prior=1,aceJoker=150,kl=1,hunt=1000,huntFlee=1,"
       "endCards=8,klOppLook=1")
V14 = V13 + ",atkExpose=1,selfRead=0.5"
V15 = V14 + ",atkFix=1,klOppPartial=1"
V16 = V15 + ",quickWorlds=8"
LADDER = {"v2": V2, "v13": V13, "v14": V14, "v15": V15, "v16": V16}


def choose_action(state, rng):
    """YOUR BOT GOES HERE. Return one entry of state["legal"].

    state keys (see README_V16.md for the full format):
      me       0 = Red, 1 = Black          moves    micro-moves left this turn (3 per turn; a spawn ends the turn)
      board    [{x, y, c:[{o: owner, r: revealed, n: card name if you can see it}]}]  (bottom card first)
      legal    [{f:[x,y], t:[x,y], c:"card"}  move/attack,  or  {s:1, col:x}  spawn]
      events   every move/spawn/combat so far, in order (opponent moves show squares, not hidden card names)
      dead     [[red cards lost], [black cards lost]]
      draw     [red draw-pile size, black draw-pile size]   turn, inact, inactMax: turn and draw counters
    """
    return rng.choice(state["legal"])


class Engine:
    def __init__(self, exe, opponents, threads=1):
        spec = "|".join(f"{k}={v}" for k, v in opponents.items())
        self.p = subprocess.Popen([exe, "play-server", "--opponents", spec, "--threads", str(threads)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def call(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited")
        return json.loads(line)

    def close(self):
        try:
            self.call(cmd="quit")
        except Exception:
            pass
        self.p.wait(timeout=10)


def play_game(eng, opp, me, seed, chooser, rng, verbose=False):
    """One game. me: 0 = you play Red (move first), 1 = Black. Returns ("W"|"L"|"D", end, record)."""
    setup = eng.call(cmd="auto_setup", human=me)["setup"]     # or build your own: 7 cards incl. both aces
    st = eng.call(cmd="new", human=me, opp=opp, setup=setup, seed=seed, wait_ms=600000)
    if not st.get("ok"):
        raise RuntimeError(st.get("error"))
    events = []
    while True:
        events += st.get("events", [])
        if st["done"]:
            break
        if not st["awaiting"]:
            st = eng.call(cmd="state", since=len(events), wait_ms=600000)
            continue
        view = dict(st, me=me, events=events)
        if verbose:
            print(json.dumps({k: view[k] for k in ("turn", "moves", "board", "legal")}))
        a = chooser(view, rng)
        if a.get("s"):
            st = eng.call(cmd="spawn", col=a["col"], since=len(events))
        else:
            st = eng.call(cmd="act", **{"from": a["f"], "to": a["t"], "card": a["c"]}, since=len(events))
        if not st.get("ok"):
            raise RuntimeError(f"rejected {a}: {st.get('error')}")
    end = st["end"]
    res = "D"
    if end in ("RedWins", "BlackWins"):
        res = "W" if (end == "RedWins") == (me == 0) else "L"
    rec = eng.call(cmd="export").get("record")
    return res, end, rec


def play_match(exe, opp="v16", games=20, seed=1, chooser=choose_action, export=None, verbose=False):
    eng = Engine(exe, {opp: LADDER.get(opp, opp)})
    rng = random.Random(seed)
    score = {"W": 0, "L": 0, "D": 0}
    out = open(export, "a") if export else None
    try:
        for g in range(games):
            me = g % 2                                         # alternate colours
            t0 = time.time()
            res, end, rec = play_game(eng, opp, me, seed * 1000 + g, chooser, rng, verbose)
            score[res] += 1
            if out and rec:
                out.write(json.dumps({"game": g, "you": "red" if me == 0 else "black", "result": res, "record": rec}) + "\n")
            print(f"game {g + 1}/{games}: you={'Red' if me == 0 else 'Black'} {res} ({end}, {time.time() - t0:.0f}s)  "
                  f"total W{score['W']}-L{score['L']}-D{score['D']}", flush=True)
    finally:
        eng.close()
        if out:
            out.close()
    return score


def default_exe():
    for rel in ("../bin/checards.exe", "../bin/checards", "../bin-dev/checards.exe", "../bin-dev/checards"):
        p = os.path.normpath(os.path.join(HERE, rel))
        if os.path.exists(p):
            return p
    sys.exit("build the engine first (make), or pass --exe")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--opp", default="v16", help="v2 | v13 | v14 | v15 | v16 | ts | algo:...  (default v16)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--exe", default=None)
    ap.add_argument("--export", default=None, help="append each finished game (full record) as a JSON line")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    s = play_match(a.exe or default_exe(), a.opp, a.games, a.seed, export=a.export, verbose=a.verbose)
    n = max(1, sum(s.values()))
    print(f"\nvs {a.opp}: W{s['W']}-L{s['L']}-D{s['D']}  score {(s['W'] + 0.5 * s['D']) / n:.3f}")
