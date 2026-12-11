#!/usr/bin/env python3
"""seeds.py - the seed registry (tools/seeds.tsv, PLAN_V9 1.3).

    python tools/seeds.py next --what "v16 vs TS, 2.1"            # print and record the next free dev seed
    python tools/seeds.py next --heldout --allow-heldout --what "2.1 milestone run"   # a held-out seed (50000-59999)
    python tools/seeds.py check 901                               # is it used? which kind?
    python tools/seeds.py list

Held-out seeds are for claims only. Each is handed out once, and only with --allow-heldout.
Standard library only; import it (allocate(), lookup()) from other tools such as sprt.py.
"""
import argparse
import datetime
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.join(HERE, "seeds.tsv")
HELDOUT = range(50000, 60000)
DEV_START = 2000  # fresh dev seeds are handed out from here up (below it: historical seeds)


def load(path=REGISTRY):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            rows[int(parts[0])] = {"kind": parts[1], "date": parts[2] if len(parts) > 2 else "",
                                   "what": parts[3] if len(parts) > 3 else ""}
    return rows


def kind_of(seed):
    return "heldout" if seed in HELDOUT else "dev"


def lookup(seed, path=REGISTRY):
    return load(path).get(seed)


def allocate(what, heldout=False, allow_heldout=False, path=REGISTRY):
    """Record and return the next unused seed of the requested kind."""
    if heldout and not allow_heldout:
        raise SystemExit("held-out seeds are for claims: pass --allow-heldout (and say what the claim is in --what)")
    rows = load(path)
    seeds = HELDOUT if heldout else range(DEV_START, 50000)
    for s in seeds:
        if s not in rows:
            record(s, what, path)
            return s
    raise SystemExit("no free seed left in that range")


def record(seed, what, path=REGISTRY):
    rows = load(path)
    if seed in rows:
        raise SystemExit(f"seed {seed} is already registered: {rows[seed]}")
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{seed}\t{kind_of(seed)}\t{datetime.date.today().isoformat()}\t{what}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("next")
    n.add_argument("--what", required=True)
    n.add_argument("--heldout", action="store_true")
    n.add_argument("--allow-heldout", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("seed", type=int)
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "next":
        print(allocate(a.what, a.heldout, a.allow_heldout))
    elif a.cmd == "check":
        r = lookup(a.seed)
        print(f"{a.seed}: " + (f"USED ({r['kind']}, {r['date']}: {r['what']})" if r else f"free ({kind_of(a.seed)})"))
    else:
        for s, r in sorted(load().items()):
            print(f"{s}\t{r['kind']}\t{r['date']}\t{r['what']}")


if __name__ == "__main__":
    sys.exit(main())
