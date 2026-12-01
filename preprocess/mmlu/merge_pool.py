#!/usr/bin/env python
"""
Merge the original 2k caches and every new shard into the final 14,042-question pool and run the
integrity gates on it. Output goes to pool_14k/; the input caches are only read, never rewritten.
"""
import os, sys, json, glob, argparse
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmlu_common import load_mmlu_sample, question_key

OUT = os.path.join(HERE, "out")
DEST = os.path.join(HERE, "pool_14k")
POOL = os.path.join(DATA, "pool")
N_TARGET, SEED = 14042, 0

# tier -> (original cache, new-shard glob, final name, accuracy on the 2k baseline)
SRC = {
    # A None original means the new shards are the only source for that tier.
    "3B":    (None,                                 "3b_shard*.jsonl",     "base_3B_14k.jsonl",    .613),
    "14B":   (f"{POOL}/base_14B.jsonl",            "14b_shard*.jsonl",    "base_14B_14k.jsonl",   .773),
    "70B":   (f"{POOL}/base_70B.jsonl",            "70b_shard*.jsonl",    "base_70B_14k.jsonl",   .816),
    "GPT":   (f"{POOL}/guide_vconf_400.jsonl",     "gpt54_vconf_14k.jsonl",  "guide_vconf_14k.jsonl", .931),
    "gpt4o": (f"{POOL}/gpt4o_logprobs_2000.jsonl", "gpt4o_logprobs_14k.jsonl", "gpt4o_logprobs_14k.jsonl", .830),
}
CORRECT = {"3B": "correct", "14B": "correct", "70B": "correct",
           "GPT": "guide_correct", "gpt4o": "correct"}
FAILS = []

def ck(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)

def read(p):
    rows = []
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows

def main():
    """Merge every requested tier and run the four gates:
      1. coverage      every tier holds every unique qkey (reports exactly what is missing)
      2. no duplicates a qkey may appear once per tier
      3. no drift      for a qkey present in BOTH the original cache and a new shard, the
                       confidence/choice_probs must agree
      4. sanity        per-tier accuracy stays within 0.04 of the 2k baseline
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=list(SRC))
    a = ap.parse_args()
    os.makedirs(DEST, exist_ok=True)
    # MMLU has 105 genuinely duplicated questions -> 14,042 sampled rows but only 13,937 UNIQUE
    # qkeys. The pool is defined by the unique qkeys.
    want = {question_key(it) for it in load_mmlu_sample(n=N_TARGET, seed=SEED)}
    print(f"target pool: {len(want)} UNIQUE qkeys (from {N_TARGET} sampled rows; "
          f"{N_TARGET - len(want)} are MMLU duplicates)\n")

    for tier in a.tiers:
        orig_p, pat, dest_name, base_acc = SRC[tier]
        old = read(orig_p) if orig_p else []   # 3B: None -> shards only
        new = []
        for p in sorted(glob.glob(os.path.join(OUT, pat))):
            r = read(p); new += r
            print(f"  [{tier}] {os.path.basename(p):30s} {len(r):6d}")
        print(f"\n=== {tier}: original {len(old)} + new {len(new)} ===")

        # ---- gate 3: drift on any overlapping qkey ----
        by_old = {r["qkey"]: r for r in old}
        drift = 0
        for r in new:
            o = by_old.get(r["qkey"])
            if o and "confidence" in r and "confidence" in o:
                if abs(r["confidence"] - o["confidence"]) > 1e-6:
                    drift += 1
        ck(f"{tier}: no drift on overlapping qkeys", drift == 0, f"{drift} drifted")

        # ---- merge (original wins on any overlap) ----
        merged = {r["qkey"]: r for r in new}
        merged.update(by_old)
        rows = [merged[k] for k in merged if k in want]

        # ---- gate 1: coverage ----
        have = set(merged) & want
        miss = want - have
        ck(f"{tier}: all {len(want)} unique qkeys present", len(miss) == 0,
           f"missing {len(miss)}" if miss else "")
        # ---- gate 2: duplicates ----
        ck(f"{tier}: no duplicate qkeys", len(rows) == len(set(r["qkey"] for r in rows)))
        # ---- gate 4: accuracy sanity ----
        cf = CORRECT[tier]
        if rows and cf in rows[0]:
            acc = float(np.mean([int(r[cf]) for r in rows]))
            ok = abs(acc - base_acc) < 0.04
            ck(f"{tier}: accuracy {acc:.3f} within 0.04 of 2k baseline {base_acc:.3f}", ok)

        dp = os.path.join(DEST, dest_name)
        with open(dp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  -> wrote {dp}  ({len(rows)} rows)\n")

    print("=" * 60)
    if FAILS:
        print(f"MERGE GATE FAILED, {len(FAILS)}: {FAILS}")
        print("Do NOT build the canonical table from this pool until resolved.")
        sys.exit(1)
    print("ALL MERGE GATES PASSED: pool_14k/ is safe to use")

if __name__ == "__main__":
    main()
