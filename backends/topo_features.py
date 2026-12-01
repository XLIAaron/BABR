#!/usr/bin/env python
"""
Feature legality by path: which feature columns a predictor is allowed to see at a given
state, and the ledger that records that legality decision for every state.
"""
import os, csv
import numpy as np
from itertools import combinations

from topo_registry import TOPOLOGIES, reachable_states, state_successors
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

MODELS = ["3B", "14B", "70B", "GPT"]

# each model's OWN legal features (local tiers have probs -> entropy/margin; GPT has only vconf)
MODEL_FEATS = {
    "3B":  ["conf_3B", "u_3B", "entropy_3B", "margin_3B"],
    "14B": ["conf_14B", "u_14B", "entropy_14B", "margin_14B"],
    "70B": ["conf_70B", "u_70B", "entropy_70B", "margin_70B"],
    "GPT": ["conf_GPT", "u_GPT"],
}
PAIRS = list(combinations(MODELS, 2))               # 6 unordered model pairs
STATIC_FEATS = ["qlen"]

# columns excluded from every feature matrix (targets / identity)
FORBIDDEN = ({f"correct_{m}" for m in MODELS} | {f"wrong_{m}" for m in MODELS} |
             {"gold"} | {f"choice_{m}" for m in MODELS})

def agree_col(a, b):
    return f"agree_{a}_{b}"

def add_meta(df):
    """Materialize static + pairwise-agreement columns (deterministic per row, no fitting)."""
    df = df.copy()
    df["qlen"] = df["question"].fillna("").str.split().str.len().astype(float)
    for a, b in PAIRS:
        df[agree_col(a, b)] = (df[f"choice_{a}"] == df[f"choice_{b}"]).astype(float)
    return df

def legal_feats(path):
    """
    Ordered, deduped legal feature columns for a state (tuple of visited models).

    The whitelist is positive: the legal features at a state are the union of each
    visited model's own confidence-family features, plus static question metadata, plus
    pairwise agreement between two models that are BOTH already run on this path. Nothing
    downstream of the state is legal, and correctness or gold columns never are.

    The same set is used for both the commit-risk predictor p_m at the path's last model
    and the edge continuation g_{s->j}, whose input is current-path features only.
    """
    pset = set(path)
    feats = list(STATIC_FEATS)
    for m in path:                                  # own features of each visited model
        feats += MODEL_FEATS[m]
    for a, b in PAIRS:                               # agreement only if BOTH already run
        if a in pset and b in pset:
            feats.append(agree_col(a, b))
    # dedup preserving order + leakage assertion
    seen, out = set(), []
    for f in feats:
        if f not in seen:
            seen.add(f); out.append(f)
    assert not (set(out) & FORBIDDEN), f"leakage: forbidden col in {path}: {set(out)&FORBIDDEN}"
    # every feature must come from a model that is actually on the path (or be static)
    for f in out:
        if f in STATIC_FEATS:
            continue
        owners = [m for m in MODELS if f in MODEL_FEATS[m] or f.startswith(f"agree_") and m in f.split("_")[1:]]
        assert any(m in pset for m in owners), f"illegal feature {f} at path {path}"
    return out

def build_feature_ledger():
    """One row per (topology, state, feature) with legality provenance."""
    rows = []
    for t in TOPOLOGIES:
        for s in reachable_states(t):
            sig = "->".join(s)
            for f in legal_feats(s):
                if f in STATIC_FEATS:
                    src = "static"
                elif f.startswith("agree_"):
                    src = "+".join(f.split("_")[1:])
                else:
                    src = next(m for m in MODELS if f in MODEL_FEATS[m])
                rows.append(dict(topology_id=t, node=s[-1], path_signature=sig,
                                 feature_name=f, source_model=src, legal=1,
                                 requires_downstream=0, requires_gold=0,
                                 notes="path-legal whitelist"))
    p = os.path.join(HERE, "feature_ledger.csv")
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return rows

if __name__ == "__main__":
    rows = build_feature_ledger()
    # show the legal feature set for a few representative states
    for t, s in [("T7_14B_70B_GPT", ("14B",)),
                 ("T4_3B_choose_14B_or_70B_GPT", ("3B", "70B")),
                 ("T5_full_skip_DAG", ("3B", "GPT")),
                 ("T5_full_skip_DAG", ("3B", "14B", "70B", "GPT"))]:
        print(f"{t:30s} {'->'.join(s):20s} legal({len(legal_feats(s))}): {legal_feats(s)}")
    print(f"\n[topo_features] wrote feature_ledger.csv ({len(rows)} rows)")
