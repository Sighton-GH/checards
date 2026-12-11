#!/usr/bin/env python3
"""analyze_games.py - classify losses in exported Checards games (PLAN_V7 P1c).

Reads one or more .jsonl files written by `checards arena --export PATH` (see
include/checards/game_record.hpp) and reports, from the point of view of the
player named by --side (default: the arena's A side):

  * results (W/L/D, by colour);
  * every ace that player lost, classified by
      - whether the ace's identity was already PUBLIC (it had fought before)
        when it died,
      - whether it died attacking or defending,
      - what killed it (an enemy ace, a Joker trap, or a higher sum);
  * Joker traps: the player's non-ace attacks that ran into a hidden Joker;
  * the same ace statistics for the opponent, for comparison.

Only combat events are needed: a card becomes public exactly when it takes
part in a combat, so "revealed before death" is "appeared in an earlier combat".
Usage:  python tools/analyze_games.py games.jsonl [--side a|b]
"""
import argparse
import collections
import json
import sys

ACE, JOKER = 1, 0


def card_key(owner, rank, suit):
    return (owner, rank, suit)


def analyze(records, side_key):
    stats = collections.Counter()
    ace_deaths = {"me": collections.Counter(), "opp": collections.Counter()}
    plies = []
    for rec in records:
        meta = rec.get("meta", {})
        a_is_red = bool(meta.get("a_is_red", True))
        me = 0 if (a_is_red == (side_key == "a")) else 1  # faction index of the analysed side
        opp = 1 - me
        end = rec["end"]
        plies.append(rec["plies"])
        won = (end == "RedWins" and me == 0) or (end == "BlackWins" and me == 1)
        lost = (end == "RedWins" and me == 1) or (end == "BlackWins" and me == 0)
        colour = "red" if me == 0 else "black"
        stats["games"] += 1
        stats["win" if won else ("loss" if lost else "draw")] += 1
        stats[f"{colour}_games"] += 1
        if won:
            stats[f"{colour}_wins"] += 1
        if not won and not lost:
            stats[f"draw_{end}"] += 1

        seen = set()  # cards whose identity is public
        dead_aces = {me: 0, opp: 0}
        for c in rec.get("combats", []):
            _p, _x, _y, _att, _ad, _dd, _ac, _dc = c
            for owner_side, cards, died in ((_att, _ac, _ad), (1 - _att, _dc, _dd)):
                if died:
                    dead_aces[owner_side] += sum(1 for r, s in cards if r == ACE)
            ply, x, y, attacker, att_died, def_died, att_cards, def_cards = c
            defender = 1 - attacker
            att = [card_key(attacker, r, s) for r, s in att_cards]
            dfn = [card_key(defender, r, s) for r, s in def_cards]
            att_aces = sum(1 for k in att if k[1] == ACE)
            def_joker = any(k[1] == JOKER for k in dfn)
            # Joker traps: a non-ace attack into a hidden Joker
            if att_aces == 0 and def_joker:
                joker = [k for k in dfn if k[1] == JOKER][0]
                if joker not in seen:
                    who = "me" if attacker == me else "opp"
                    stats[f"joker_trap_sprung_on_{who}"] += 1
            for owner_side, cards, died, role in ((attacker, att, att_died, "attacking"), (defender, dfn, def_died, "defending")):
                if not died:
                    continue
                for k in cards:
                    if k[1] != ACE:
                        continue
                    who = "me" if owner_side == me else "opp"
                    public = "revealed" if k in seen else "hidden"
                    if role == "defending":
                        killer = "enemy ace" if att_aces > 0 else "sum"
                    else:
                        killer = "joker" if def_joker else "sum"
                    alone = "alone" if len(cards) == 1 else "stacked"
                    ace_deaths[who][(public, role, killer, alone)] += 1
            for k in att + dfn:
                seen.add(k)
        # end-of-game ace count by outcome: where do the draws stall? (mine dead, theirs dead)
        outcome = "win" if won else ("loss" if lost else "draw")
        stats[f"end_{outcome}_me{dead_aces[me]}_opp{dead_aces[opp]}"] += 1
    return stats, ace_deaths, plies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--side", choices=["a", "b"], default="a")
    args = ap.parse_args()
    records = []
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    if not records:
        print("no games")
        return 1
    name = records[0].get("meta", {}).get(args.side, args.side)
    other = records[0].get("meta", {}).get("b" if args.side == "a" else "a", "?")
    stats, deaths, plies = analyze(records, args.side)
    n = stats["games"]
    score = (stats["win"] + 0.5 * stats["draw"]) / max(1, n)
    print(f"{name} vs {other}: {n} games  {stats['win']}W {stats['loss']}L {stats['draw']}D  score {score:.3f}")
    print(f"  as red {stats['red_wins']}/{stats['red_games']}  as black {stats['black_wins']}/{stats['black_games']}"
          f"  mean plies {sum(plies) / len(plies):.0f}")
    draws = {k[5:]: v for k, v in stats.items() if k.startswith("draw_")}
    if draws:
        print(f"  draws: {draws}")
    ends = {k[4:]: v for k, v in sorted(stats.items()) if k.startswith("end_")}
    print(f"  aces dead at the end (outcome_me<mine>_opp<theirs>): {ends}")
    print(f"  joker traps sprung on {name}: {stats['joker_trap_sprung_on_me']}   on opponent: {stats['joker_trap_sprung_on_opp']}")
    for who, label in (("me", name), ("opp", other)):
        total = sum(deaths[who].values())
        print(f"  aces lost by {label}: {total}")
        for (public, role, killer, alone), c in sorted(deaths[who].items(), key=lambda kv: -kv[1]):
            print(f"    {c:4d}  {public:8s} {role:10s} killed by {killer:9s} ({alone})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
