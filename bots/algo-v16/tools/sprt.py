#!/usr/bin/env python3
"""sprt.py - a sequential test between two arena players, on colour pairs (PLAN_V9 1.2).

    python -I tools/sprt.py --a "algo:<new>" --b "algo:<release>" --elo0 0 --elo1 10 --out runs/sprt_x
    python -I tools/sprt.py --a ... --b ts --metric aces --d0 0 --d1 0.1 --out runs/sprt_y -- --ts-bridge tools/ts/ts_engine_bridge.mjs

Each chunk is one `checards arena` call (--chunk-pairs colour-swapped pairs, a fresh seed from tools/seeds.tsv).
A pair is the two games that share a deal. Its value is:
  - metric score: the pair's mean score for A (0, .25, .5, .75 or 1; the counts are the pentanomial);
  - metric aces:  the pair's mean ace differential for A (B's aces lost minus A's, -2..2).
After each chunk the generalized SPRT (normal approximation, as fishtest's) is updated:
  LLR = n (m1 - m0) (2 mean - m0 - m1) / (2 var),
with H0: mean = m0 and H1: mean = m1 (for score, m = 1 / (1 + 10^(-elo/400))). With most pairs drawn, the sample
variance can be near 0, so it is shrunk toward a prior (8 pseudo-pairs) and no verdict is given before --min-pairs.

READ THIS: an SPRT answers "is A better than B by at least the H1 margin, or not better than H0", nothing more. The
mean of a run that stopped early is biased by the stopping rule: never quote it as a strength level. A level (such
as Phase 2.1's milestone) needs a fixed-n run on held-out seeds.

Writes OUT/pairs.jsonl (one line per pair), OUT/summary.json, and a line per chunk on stdout. Re-running with the
same --out resumes from pairs.jsonl. Held-out seeds need --heldout --allow-heldout. Exit 0 = H1 accepted,
1 = H0 accepted, 2 = inconclusive at --max-pairs, 3 = error.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seeds  # noqa: E402  (tools/seeds.py)

HERE = os.path.dirname(os.path.abspath(__file__))


def elo_to_score(elo):
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def llr(values, m0, m1, prior_var, n0=8.0):
    n = len(values)
    if n == 0:
        return 0.0, 0.0, prior_var
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    reg = (n * var + n0 * prior_var) / (n + n0)
    return n * (m1 - m0) * (2.0 * mean - m0 - m1) / (2.0 * reg), mean, reg


def default_exe():
    for rel in ("../bin-dev/checards.exe", "../bin-dev/checards", "../bin/checards.exe", "../bin/checards"):
        p = os.path.normpath(os.path.join(HERE, rel))
        if os.path.exists(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="player A (the candidate), as for checards arena --a")
    ap.add_argument("--b", required=True, help="player B (the reference)")
    ap.add_argument("--out", required=True, help="directory for pairs.jsonl / summary.json (resumes if present)")
    ap.add_argument("--metric", choices=("score", "aces"), default="score")
    ap.add_argument("--elo0", type=float, default=0.0, help="H0 in logistic Elo (metric score)")
    ap.add_argument("--elo1", type=float, default=10.0, help="H1 in logistic Elo (metric score)")
    ap.add_argument("--d0", type=float, default=0.0, help="H0 mean ace differential per game (metric aces)")
    ap.add_argument("--d1", type=float, default=0.1, help="H1 mean ace differential per game (metric aces)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--chunk-pairs", type=int, default=10)
    ap.add_argument("--min-pairs", type=int, default=50, help="no verdict before this many pairs")
    ap.add_argument("--max-pairs", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--exe", default=None)
    ap.add_argument("--heldout", action="store_true", help="draw chunk seeds from the held-out range")
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--export", action="store_true", help="also keep every chunk's game records in OUT/")
    ap.add_argument("--name", default=None, help="label for the seed registry (default: the --out folder name)")
    ap.add_argument("--registry", default=seeds.REGISTRY, help="seed registry file (tests use a copy)")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra arguments for checards arena")
    a = ap.parse_args()
    extra = a.extra[1:] if a.extra[:1] == ["--"] else a.extra
    exe = a.exe or default_exe()
    if not exe:
        print("ERROR: build the engine first or pass --exe", file=sys.stderr)
        return 3
    if a.metric == "score":
        m0, m1, prior_var = elo_to_score(a.elo0), elo_to_score(a.elo1), 0.25
    else:
        m0, m1, prior_var = a.d0, a.d1, 1.0
    if m1 <= m0:
        print("ERROR: H1 must be above H0", file=sys.stderr)
        return 3
    upper = math.log((1.0 - a.beta) / a.alpha)
    lower = math.log(a.beta / (1.0 - a.alpha))
    os.makedirs(a.out, exist_ok=True)
    pairs_path = os.path.join(a.out, "pairs.jsonl")
    pairs = []
    if os.path.exists(pairs_path):
        with open(pairs_path, encoding="utf-8") as f:
            pairs = [json.loads(line) for line in f if line.strip()]
        print(f"resuming with {len(pairs)} pairs from {pairs_path}")
    name = a.name or os.path.basename(os.path.normpath(a.out))
    verdict = "inconclusive"
    t_start = time.time()
    while True:
        values = [p["score"] if a.metric == "score" else p["ace_diff"] for p in pairs]
        L, mean, reg = llr(values, m0, m1, prior_var)
        if len(pairs) >= a.min_pairs:
            if L >= upper:
                verdict = "H1"
                break
            if L <= lower:
                verdict = "H0"
                break
        if len(pairs) >= a.max_pairs:
            break
        seed = seeds.allocate(f"sprt {name}: {a.a} vs {a.b} ({a.metric})", heldout=a.heldout,
                              allow_heldout=a.allow_heldout, path=a.registry)
        res = os.path.join(a.out, f"chunk_{seed}.results.jsonl")
        cmd = [exe, "arena", "--a", a.a, "--b", a.b, "--games", str(2 * a.chunk_pairs), "--threads", str(a.threads),
               "--seed", str(seed), "--results", res, "--json"] + extra
        if a.export:
            cmd += ["--export", os.path.join(a.out, f"chunk_{seed}.jsonl")]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"ERROR: arena failed (seed {seed}): {proc.stderr.strip()[:500]}", file=sys.stderr)
            return 3
        games = {}
        with open(res, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    g = json.loads(line)
                    games.setdefault(g["pair"], []).append(g)
        with open(pairs_path, "a", encoding="utf-8", newline="\n") as f:
            for pid, gs in sorted(games.items()):
                if len(gs) != 2 or any(g["discarded"] for g in gs):
                    continue  # a TS bridge failure drops the whole pair
                p = {"seed": seed, "pair": pid,
                     "score": (gs[0]["score_a"] + gs[1]["score_a"]) / 2.0,
                     "ace_diff": sum(g["aces_lost_b"] - g["aces_lost_a"] for g in gs) / 2.0,
                     "card_diff": sum(g["cards_lost_b"] - g["cards_lost_a"] for g in gs) / 2.0}
                pairs.append(p)
                f.write(json.dumps(p) + "\n")
        values = [p["score"] if a.metric == "score" else p["ace_diff"] for p in pairs]
        L, mean, reg = llr(values, m0, m1, prior_var)
        penta = [sum(1 for p in pairs if round(p["score"] * 4) == k) for k in range(5)]
        ace = sum(p["ace_diff"] for p in pairs) / max(1, len(pairs))
        sc = sum(p["score"] for p in pairs) / max(1, len(pairs))
        print(f"pairs {len(pairs):5d}  penta {penta}  score {sc:.4f}  ace-diff {ace:+.3f}  "
              f"LLR {L:+.2f} [{lower:.2f}, {upper:.2f}]  ({time.time() - t_start:.0f} s)", flush=True)
    penta = [sum(1 for p in pairs if round(p["score"] * 4) == k) for k in range(5)]
    summary = {"a": a.a, "b": a.b, "metric": a.metric, "h0": m0, "h1": m1, "alpha": a.alpha, "beta": a.beta,
               "pairs": len(pairs), "pentanomial": penta, "mean": mean, "llr": L, "bounds": [lower, upper],
               "verdict": verdict, "note": "stopped-run means are biased; use a fixed-n held-out run for levels"}
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"verdict: {verdict} after {len(pairs)} pairs (LLR {L:+.2f}); summary in {os.path.join(a.out, 'summary.json')}")
    return {"H1": 0, "H0": 1}.get(verdict, 2)


if __name__ == "__main__":
    sys.exit(main())
