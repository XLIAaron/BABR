#!/usr/bin/env python
"""
HotpotQA feature legality by path: which columns each state is allowed to use, and the static
columns that legality rests on.
"""
import os
from itertools import combinations
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

MODELS = ["3B", "14B", "70B", "GPT"]
PAIRS = list(combinations(MODELS, 2))

# ============================================================================================
# PER-TIER FEATURES
# ============================================================================================
# The HotpotQA cache exposes the vocab-distribution analogues per generated token:
# entropy := entropy_max, margin := margin_min.  GPT stays [conf, u] (API, no distribution).
# These columns are materialized by build_canonical_hotpot.py.
#
# The v1 arm below is [conf, u] only.
USE_V2_FEATS = os.environ.get("HOTPOT_FEATS_V1", "0") != "1"     # default v2; escape hatch to v1
if USE_V2_FEATS:
    MODEL_FEATS = {m: [f"conf_{m}", f"u_{m}", f"entropy_{m}", f"margin_{m}"] for m in MODELS[:3]}
    MODEL_FEATS["GPT"] = ["conf_GPT", "u_GPT"]
else:
    MODEL_FEATS = {m: [f"conf_{m}", f"u_{m}"] for m in MODELS}   # the v1 set

# `level` and `type` are both static question metadata, `type` one-hot and `level` ordinal (0/1/2).
# `level` (easy/medium/hard) is an annotator's difficulty judgement, included when
# HOTPOT_USE_LEVEL=1.
USE_LEVEL = os.environ.get("HOTPOT_USE_LEVEL", "1") == "1"

LEVEL_ORDER = {"easy": 0.0, "medium": 1.0, "hard": 2.0}      # ordinal encoding
TYPE_VALUES = ["bridge", "comparison"]                       # one-hot encoding

# `qlen` is the question length in words.  `type_comparison` is one-hot with the first level
# dropped (2 values -> 1 column).
STATIC_FEATS_BASE = ["qlen", "type_comparison"]
STATIC_FEATS = STATIC_FEATS_BASE + (["level_ord"] if USE_LEVEL else [])

# Columns excluded from every feature matrix (targets, raw predictions, identity).
FORBIDDEN = ({f"correct_{m}" for m in MODELS} | {f"wrong_{m}" for m in MODELS}
             | {f"norm_{m}" for m in MODELS} | {f"pred_{m}" for m in MODELS}
             | {"gold", "answer", "em", "qkey", "question"})

# `agree_{a}_{b}` is exact match between the two predictions under the official normalize_answer;
# `f1_{a}_{b}` is the continuous official token-F1 between them.

def agree_col(a, b):
    return f"agree_{a}_{b}"

def f1_col(a, b):
    return f"f1_{a}_{b}"

def add_meta(df):
    """
    Materialize static columns.  Deterministic per row, no fitting, no split dependence.

    `agree_*` and `f1_*` are materialized by build_canonical_hotpot.py, which has the official
    evaluator; this function fills what canonical_hotpot.parquet does not carry.
    """
    df = df.copy()
    if "qlen" not in df.columns:
        df["qlen"] = df["question"].fillna("").str.split().str.len().astype(float)
    df["type_comparison"] = (df["type"].astype(str) == "comparison").astype(float)
    df["level_ord"] = df["level"].astype(str).map(LEVEL_ORDER).astype(float)
    assert df["level_ord"].notna().all(), \
        f"unmapped level value(s): {sorted(set(df['level'].astype(str)) - set(LEVEL_ORDER))}"
    return df

def legal_feats(path):
    """
    Ordered, deduped legal feature columns for a state (a tuple of visited models).

    The whitelist:
      static question metadata  +  own features of every visited model
      +  pairwise agreement/F1 ONLY where BOTH models are on the path.
    Nothing downstream; never correctness/gold.
    """
    pset = set(path)
    feats = list(STATIC_FEATS)
    for m in path:
        feats += MODEL_FEATS[m]
    for a, b in PAIRS:
        if a in pset and b in pset:              # BOTH have run -> both were paid for
            feats.append(agree_col(a, b))
            feats.append(f1_col(a, b))
    seen, out = set(), []
    for f in feats:
        if f not in seen:
            seen.add(f); out.append(f)

    # ---- leakage assertions ----
    bad = set(out) & FORBIDDEN
    assert not bad, f"LEAKAGE: forbidden column(s) in {path}: {sorted(bad)}"
    for f in out:
        if f in STATIC_FEATS:
            continue
        if f.startswith(("agree_", "f1_")):
            a, b = f.split("_")[1], f.split("_")[2]
            assert a in pset and b in pset, \
                f"ILLEGAL: {f} at {path} -- needs a model that has not been paid for"
        else:
            owner = next((m for m in MODELS if f in MODEL_FEATS[m]), None)
            assert owner is not None, f"unowned feature {f}"
            assert owner in pset, f"ILLEGAL: {f} at {path} -- {owner} is not on the path"
    return out

def check_frame(df):
    """Every feature any state could ask for must exist in the frame.  Run this ONCE, up front."""
    from hotpot_registry import TOPOLOGIES, reachable_states
    need = set()
    for t in TOPOLOGIES:
        for s in reachable_states(t):
            need |= set(legal_feats(s))
    missing = sorted(need - set(df.columns))
    assert not missing, f"canonical frame is missing {len(missing)} legal feature(s): {missing}"
    return sorted(need)

if __name__ == "__main__":
    import pandas as pd
    from hotpot_registry import TOPOLOGIES, reachable_states
    df = add_meta(pd.read_parquet(os.path.join(HERE, "canonical_hotpot.parquet")))
    print(f"HOTPOT FEATURE LEDGER   (HOTPOT_USE_LEVEL={'1' if USE_LEVEL else '0'} -> "
          f"STATIC_FEATS={STATIC_FEATS})\n")
    need = check_frame(df)
    for t in TOPOLOGIES:
        for s in reachable_states(t):
            fs = legal_feats(s)
            print(f"  {t:20s} {'->'.join(s):18s} legal({len(fs):2d}): {fs}")
        print()
    print(f"  frame check: all {len(need)} legal features present in canonical_hotpot.parquet")
    print(f"\n  note the ENTRY NODE ('3B',): {len(legal_feats(('3B',)))} features, and NOT ONE of "
          f"them is an agreement feature.\n     That is where 'conf is the ceiling' was measured, and "
          f"it is where most routing value is decided.")
