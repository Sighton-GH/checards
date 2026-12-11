#!/usr/bin/env python3
"""parse_human_games.py - parse the web UI's human-vs-AI game exports and report how the human wins.

Inputs (all in a directory, default ~/Downloads): `checards-game-<ISO>.json` (one game) and
`checards-all-games*.json` / `checards-safe-games*.json` (dict ISO timestamp -> game). Games are de-duplicated by
timestamp. A game is a list of events:
  {"ev":"start","model":"/models/champion-it32.bin"|"patient:...","humanSide":"red"|"black","iters":N}
  {"ev":"setup_done","board":[{x,y,c:{owner,revealed,name?,rank?,suit?}}]}   (the HUMAN's view: own cards named)
  {"ev":"act","mover":0|1,"a":{spawn,from,to,ord,card},"spawned":name,"turnEnded":0|1,
       "combat":[{at,attacker,attackerDied,defenderDied,att:[names],def:[names]}]}
  {"ev":"end","result":1|2|3,"finalBoard":[...]}        result 1 = Red wins, 2 = Black wins, 3 = draw
Faction 0 = Red, 1 = Black. Card names: "AH" (ace of hearts), "10S", "KC", "Jkr*" (the Joker).
Records are PARTIAL-information (the human's view), so they cannot be replayed by `game_record.hpp`.

Usage: python parse_human_games.py [DIR] [--out human_games.jsonl]
"""
import argparse
import collections
import glob
import json
import os
import sys


def load_games(directory):
    games = {}
    for f in sorted(glob.glob(os.path.join(directory, "checards-game-*.json"))):
        ts = os.path.basename(f)[len("checards-game-"):].split(".json")[0].split(" (")[0].replace("_", ":")
        try:
            games[ts] = json.load(open(f, encoding="utf-8"))
        except Exception:
            pass
    for f in sorted(glob.glob(os.path.join(directory, "checards-all-games*.json")) +
                    glob.glob(os.path.join(directory, "checards-safe-games*.json"))):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        for k, v in d.items():
            games.setdefault(k, v)
    return games


def is_ace(n): return n.startswith("A")
def is_joker(n): return n.startswith("Jkr")


def normalize(ts, g):
    """-> dict, or None if the game is malformed/unfinished."""
    if not (isinstance(g, list) and g and g[0].get("ev") == "start"):
        return None
    st = g[0]
    end = [e for e in g if e.get("ev") == "end"]
    if not end:
        return None
    human = {"red": 0, "black": 1}[st["humanSide"]]
    res = end[-1]["result"]
    outcome = "draw" if res == 3 else ("win" if (res == 1) == (human == 0) else "loss")
    model = st.get("model", "?")
    patient = model.startswith("patient:")
    setup = next((e for e in g if e.get("ev") == "setup_done"), None)
    own = [x["c"].get("name") for x in (setup["board"] if setup else []) if x["c"]["owner"] == human]
    acts = [e for e in g if e.get("ev") == "act"]
    combats = [dict(c, ply=i) for i, e in enumerate(acts) for c in e.get("combat", [])]
    return {"ts": ts, "model": model.replace("patient:", ""), "patient": patient, "iters": st.get("iters"),
            "human": human, "outcome": outcome, "setup": own, "plies": len(acts),
            "turns": sum(e.get("turnEnded", 0) for e in acts), "acts": [
                [e["mover"], e["a"].get("spawn", 0), e["a"].get("from"), e["a"].get("to"), e.get("turnEnded", 0),
                 e.get("spawned", "")] for e in acts], "combats": combats}


def ace_deaths(rec):
    """Who lost an ace how: counters keyed (who, public, role, killer, alone); who = 'human' | 'ai'."""
    out = collections.Counter()
    seen = set()
    h = rec["human"]
    for c in rec["combats"]:
        att, dfn = c["att"], c["def"]
        att_aces = sum(is_ace(n) for n in att)
        def_joker = any(is_joker(n) for n in dfn)
        for side, cards, died, role in ((c["attacker"], att, c["attackerDied"], "attacking"),
                                        (1 - c["attacker"], dfn, c["defenderDied"], "defending")):
            if not died:
                continue
            for n in cards:
                if not is_ace(n):
                    continue
                who = "human" if side == h else "ai"
                public = "revealed" if (side, n) in seen else "hidden"
                if role == "defending":
                    killer = "enemy ace" if att_aces else "sum"
                else:
                    killer = "joker" if def_joker else "sum"
                out[(who, public, role, killer, "alone" if len(cards) == 1 else "stacked")] += 1
        for n in att:
            seen.add((c["attacker"], n))
        for n in dfn:
            seen.add((1 - c["attacker"], n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default=os.path.expanduser("~/Downloads"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    raw = load_games(args.dir)
    recs, skipped = [], 0
    for ts, g in sorted(raw.items()):
        r = normalize(ts, g)
        if r is None:
            skipped += 1
        else:
            recs.append(r)
    print(f"{len(raw)} unique games, {len(recs)} finished, {skipped} unfinished/malformed")
    tot = collections.Counter(r["outcome"] for r in recs)
    n = max(1, len(recs))
    print(f"human overall: {tot['win']}W {tot['loss']}L {tot['draw']}D  score {(tot['win'] + 0.5 * tot['draw']) / n:.3f}")
    by = collections.defaultdict(collections.Counter)
    for r in recs:
        by[(r["model"], "patient" if r["patient"] else "normal")][r["outcome"]] += 1
    print("by opponent (model, mode):")
    for k, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
        m = sum(c.values())
        print(f"  {k[0]:36s} {k[1]:8s} {c['win']:3d}W {c['loss']:3d}L {c['draw']:2d}D  score {(c['win'] + 0.5 * c['draw']) / m:.3f}")
    by_color = collections.defaultdict(collections.Counter)
    for r in recs:
        by_color["red" if r["human"] == 0 else "black"][r["outcome"]] += 1
    print("by human colour:", {k: dict(v) for k, v in by_color.items()})
    wins = [r for r in recs if r["outcome"] == "win"]
    losses = [r for r in recs if r["outcome"] == "loss"]
    if wins:
        print(f"mean turns: wins {sum(r['turns'] for r in wins) / len(wins):.0f}"
              f"  losses {sum(r['turns'] for r in losses) / max(1, len(losses)):.0f}")
    deaths = collections.Counter()
    for r in recs:
        deaths.update(ace_deaths(r))
    for who, label in (("ai", "AI aces lost (how the human kills them)"), ("human", "human aces lost")):
        tot_d = sum(v for k, v in deaths.items() if k[0] == who)
        print(f"{label}: {tot_d}")
        for k, v in sorted(((k, v) for k, v in deaths.items() if k[0] == who), key=lambda kv: -kv[1]):
            print(f"  {v:4d}  {k[1]:8s} {k[2]:10s} killed by {k[3]:9s} ({k[4]})")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(recs)} normalized games to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
