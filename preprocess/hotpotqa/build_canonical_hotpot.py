#!/usr/bin/env python
"""
Build `canonical_hotpot.parquet`, the single joined HotpotQA feature frame the whole pipeline reads.
It is ledger-independent: per-tier costs live in the registry module, not in this frame.
"""
import os, sys, json, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, HERE)
import hotpot_data                                          # noqa: E402
from hotpot_eval import normalize_answer, f1 as F1          # noqa: E402  the OFFICIAL evaluator

TIERS = ["3B", "14B", "70B", "GPT"]
PAIRS = [(a, b) for i, a in enumerate(TIERS) for b in TIERS[i + 1:]]
OUT = os.path.join(HERE, "canonical_hotpot.parquet")

# ---------------------------------------------------------------------------------------------------
# WHAT THE FRAME CONTAINS
#
# Per-tier features are [conf, u] only.  On MMLU each local tier also carries entropy and margin, and
# both are computed from the distribution over the 4 answer choices (`p{m}_A..D`); free-form QA has no
# such distribution, so on HotpotQA every local tier has the same shape MMLU's GPT tier has,
# `["conf_GPT", "u_GPT"]`.  When the local caches carry the vocab-level bottleneck fields, the local
# tiers additionally get `entropy_{t}`/`margin_{t}` read off the decode-step vocab distribution rather
# than off a 4-choice distribution.
#
# `agree_{a}_{b}` is exact match between two tiers' predictions, computed with the OFFICIAL
# `normalize_answer`.  Agreement is defined by the same operator that defines correctness:
#     MMLU:     correct = (choice_m == gold)          agree = (choice_a == choice_b)
#     HotpotQA: correct = EM = (norm(p) == norm(g))   agree = (norm(a) == norm(b))
#
# `f1_{a}_{b}` is the continuous official token-F1 between the two predictions.
#
# `level` and `type` are both carried in the frame.  `level` (easy/medium/hard) is an ANNOTATOR's
# difficulty judgement; `type` (bridge/comparison) is inferable from the question text.
#
# The per-tier cost ledger is not written into this frame.  The measured ledgers (same regime,
# all-4xA10, 200 questions per tier, 0 failures) are
#     MMLU      1 : 4.80 : 25.02 : 36.0
#     HotpotQA  1 : 4.32 : 15.69 : 78.74
# and the per-dataset ledger is injected by the runner.  3B is bf16 while 14B/70B are nf4-4bit, and
# HotpotQA's prompt is 1451 tokens against MMLU's 666, so the fixed dequantization overhead is
# amortised over 2.2x more prefill and the big local models get relatively cheaper.  GPT is
# token-priced and its prompt grew 10.5x, so it gets relatively dearer: GPT/70B goes from 1.44x to
# 5.0x.
# ---------------------------------------------------------------------------------------------------

def load_local(tag):
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "out", f"hotpot_{tag.lower()}_shard*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    d = pd.DataFrame(rows).drop_duplicates("qkey")
    # Pull the BOTTLENECK logprob features when the cache carries them:
    #   entropy := entropy_max (the most-uncertain generated token)
    #   margin  := margin_min  (the weakest token's top1-top2 gap)
    cols = ["qkey", "pred_answer", "correct", "wrong", "confidence"]
    ren = {"pred_answer": f"pred_{tag}", "correct": f"correct_{tag}",
           "wrong": f"wrong_{tag}", "confidence": f"conf_{tag}"}
    if "entropy_max" in d.columns and "margin_min" in d.columns:
        cols += ["entropy_max", "margin_min"]
        ren["entropy_max"] = f"entropy_{tag}"
        ren["margin_min"] = f"margin_{tag}"
        d["entropy_max"] = d["entropy_max"].astype(float).replace([np.inf, -np.inf], np.nan)
        d["margin_min"] = d["margin_min"].astype(float).replace([np.inf, -np.inf], np.nan)
    else:
        print(f"[canonical_hotpot] WARNING {tag}: no entropy_max/margin_min in cache -> "
              f"frame built without the bottleneck features")
    return d[cols].rename(columns=ren)

def load_gpt():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "out", "hotpot_gpt54_vconf_14k.jsonl"))]
    d = pd.DataFrame(rows).drop_duplicates("qkey")
    # GPT's confidence is `vconf` (verbalized) -- the API exposes no logprobs. Same as MMLU's GPT.
    return d[["qkey", "gpt_answer", "correct", "wrong", "vconf"]].rename(
        columns={"gpt_answer": "pred_GPT", "correct": "correct_GPT",
                 "wrong": "wrong_GPT", "vconf": "conf_GPT"})

def main():
    pool, audit = hotpot_data.build()
    d = pool[["qkey", "question", "answer", "type", "level"]].copy()   # level and type both carried
    d = d.rename(columns={"answer": "gold"})
    n0 = len(d)
    for t in ["3B", "14B", "70B"]:
        d = d.merge(load_local(t), on="qkey", how="inner")
    d = d.merge(load_gpt(), on="qkey", how="inner")
    print(f"[canonical_hotpot] pool={n0} -> joined={len(d)}  (all 4 tiers present)")
    assert len(d) == n0, (f"JOIN LOST {n0-len(d)} ROWS. A silent inner-join drop would make every "
                          f"downstream denominator wrong. Refusing to write a partial frame.")

    for t in TIERS:                                         # [conf, u] only -- mirrors MMLU's GPT tier
        d[f"conf_{t}"] = d[f"conf_{t}"].astype(float)
        d[f"u_{t}"] = 1.0 - d[f"conf_{t}"]
        d[f"wrong_{t}"] = d[f"wrong_{t}"].astype(int)
        d[f"correct_{t}"] = d[f"correct_{t}"].astype(int)
        d[f"norm_{t}"] = d[f"pred_{t}"].astype(str).map(normalize_answer)
        for feat in (f"entropy_{t}", f"margin_{t}"):        # bottleneck features (local tiers only)
            if feat in d.columns:
                d[feat] = d[feat].astype(float)
                d[feat] = d[feat].fillna(d[feat].median())   # inf->nan (in load_local) -> median-fill

    d["qlen"] = d["question"].fillna("").str.split().str.len().astype(float)   # mirrors add_meta
    for a, b in PAIRS:                     # pairwise EM agreement and continuous token-F1
        d[f"agree_{a}_{b}"] = (d[f"norm_{a}"] == d[f"norm_{b}"]).astype(float)
        d[f"f1_{a}_{b}"] = [F1(x, y) for x, y in zip(d[f"pred_{a}"].astype(str), d[f"pred_{b}"].astype(str))]

    d.to_parquet(OUT, index=False)
    print(f"[canonical_hotpot] wrote {OUT}   {d.shape[0]} rows x {d.shape[1]} cols")
    print(f"\n### error rates (W = 1 - em)")
    for t in TIERS:
        print(f"   {t:4s}  wrong = {d[f'wrong_{t}'].mean():.4f}   mean conf = {d[f'conf_{t}'].mean():.4f}")
    print(f"\n### agreement (EM between predictions) and continuous F1")
    for a, b in PAIRS:
        print(f"   {a:3s}-{b:<3s}  agree(EM) = {d[f'agree_{a}_{b}'].mean():.4f}   mean F1 = {d[f'f1_{a}_{b}'].mean():.4f}")
    print(f"\n### the sanity check that matters: does agreement track correctness?")
    for a, b in PAIRS[:3]:
        g = d.groupby(f"agree_{a}_{b}")[f"wrong_{a}"].mean()
        if len(g) == 2:
            print(f"   {a}-{b}: when they DISAGREE {a} is wrong {g[0.0]:.3f} of the time; "
                  f"when they AGREE, {g[1.0]:.3f}   (gap {g[0.0]-g[1.0]:+.3f})")
    print("\n   ^ a LARGE positive gap = agreement carries real signal -> the feature is worth its slot.")
    print("     a gap near 0 = it carries nothing, and HotpotQA's routing has less to work with than MMLU's.")

if __name__ == "__main__":
    main()
