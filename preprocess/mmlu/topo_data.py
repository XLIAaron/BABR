#!/usr/bin/env python
"""
Build the canonical per-question table and its data audit from the four cached MMLU tiers.
Keyed by qkey over the clean four-tier intersection; a pure read of cached outputs, no GPU or API.
"""
import os, json, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

POOL = os.path.join(DATA, "pool_14k")
LETTERS = ["A", "B", "C", "D"]

# Tiers read below, canonical name -> cache file:
#   3B  = base_3B_14k.jsonl   (softmax confidence + A/B/C/D probabilities)
#   14B = base_14B_14k.jsonl  (softmax confidence + A/B/C/D probabilities)
#   70B = base_70B_14k.jsonl  (softmax confidence + A/B/C/D probabilities)
#   GPT = whichever GPT_SOURCE entry GPT_MODE selects, see below
#
# GPT source selector.
GPT_SOURCE = {
    "reasoning": dict(file="guide_vconf_14k.jsonl", choice="guide_letter",
                      correct="guide_correct", conf="vconf", has_probs=False,
                      note="GPT-5.4 reasoning (effort=low), verbalized conf; matches cost=36"),
    "nonreason": dict(file="gpt54none_logprobs_14k.jsonl", choice="pred_letter",
                      correct="correct", conf="confidence", has_probs=True,
                      note="GPT-5.4 non-reasoning; real A/B/C/D probs; true cost ~11 not 36"),
}
GPT_MODE = "reasoning"

def _load(fn):
    p = os.path.join(POOL, fn)
    return [json.loads(l) for l in open(p) if l.strip()]

def _probs_row(cp):
    """cache stores choice_probs as {'A':..,'B':..,'C':..,'D':..}; return [pA,pB,pC,pD]."""
    if isinstance(cp, dict):
        return [float(cp.get(L, 0.0)) for L in LETTERS]
    if isinstance(cp, list) and len(cp) == 4:
        return [float(x) for x in cp]
    return [np.nan] * 4

def _entropy(P):
    P = np.clip(P, 1e-12, 1.0)
    return -(P * np.log(P)).sum(axis=1)

def _margin(P):
    S = np.sort(P, axis=1)
    return S[:, -1] - S[:, -2]

def build():
    """Write canonical.parquet (one row per surviving qkey) and data_audit.json, and return both.

    A question is dropped only if the GPT tier has no usable confidence for it; the audit reports
    how many that was.
    """
    gcfg = GPT_SOURCE[GPT_MODE]
    raw = {
        "3B": _load("base_3B_14k.jsonl"),
        "14B": _load("base_14B_14k.jsonl"),
        "70B": _load("base_70B_14k.jsonl"),
        "GPT": _load(gcfg["file"]),
    }
    keys = {m: {str(r["qkey"]) for r in rows} for m, rows in raw.items()}
    inter = keys["3B"] & keys["14B"] & keys["70B"] & keys["GPT"]

    # index each tier by qkey
    idx = {m: {str(r["qkey"]): r for r in rows} for m, rows in raw.items()}

    rows_out, dropped_null_conf = [], 0
    for qk in sorted(inter):
        r3, r14, r70, rg = idx["3B"][qk], idx["14B"][qk], idx["70B"][qk], idx["GPT"][qk]
        gconf = rg.get(gcfg["conf"], None)
        if gconf is None or (isinstance(gconf, float) and np.isnan(gconf)):
            dropped_null_conf += 1
            continue
        gold = r3["answer_letter"]                       # gold from local cache
        row = dict(qkey=qk, subject=r3.get("subject", ""),
                   question=r3.get("question", ""), gold=gold)
        # local tiers: choice, correct, conf, probs
        for m, r in (("3B", r3), ("14B", r14), ("70B", r70)):
            P = _probs_row(r["choice_probs"])
            row[f"choice_{m}"] = r["pred_letter"]
            row[f"correct_{m}"] = int(r["correct"])
            row[f"wrong_{m}"] = 1 - int(r["correct"])
            row[f"conf_{m}"] = float(r["confidence"])
            for L, p in zip(LETTERS, P):
                row[f"p{m}_{L}"] = p
        # GPT: choice, correct, verbalized conf, (no probs in reasoning mode)
        row["choice_GPT"] = rg[gcfg["choice"]]
        row["correct_GPT"] = int(rg[gcfg["correct"]])
        row["wrong_GPT"] = 1 - int(rg[gcfg["correct"]])
        row["conf_GPT"] = float(gconf)
        rows_out.append(row)

    df = pd.DataFrame(rows_out)

    # derived per-model features (entropy/margin only where probs exist; u for all)
    for m in ("3B", "14B", "70B"):
        P = df[[f"p{m}_{L}" for L in LETTERS]].to_numpy(float)
        df[f"entropy_{m}"] = _entropy(P)
        df[f"margin_{m}"] = _margin(P)
        df[f"u_{m}"] = 1.0 - df[f"conf_{m}"]
    df["u_GPT"] = 1.0 - df["conf_GPT"]                   # GPT: only scalar (verbalized) conf

    df.to_parquet(os.path.join(HERE, "canonical.parquet"), index=False)

    audit = {
        "gpt_source_mode": GPT_MODE, "gpt_source_file": gcfg["file"],
        "gpt_source_note": gcfg["note"],
        "qkey_counts_per_tier": {m: len(keys[m]) for m in keys},
        "intersection_4tier": len(inter),
        "dropped_null_gpt_conf": dropped_null_conf,
        "final_rows": int(len(df)),
        "accuracy_per_tier": {m: round(float(df[f"correct_{m}"].mean()), 4)
                              for m in ("3B", "14B", "70B", "GPT")},
        "probs_available": {"3B": True, "14B": True, "70B": True, "GPT": gcfg["has_probs"]},
        "conf_field": {"3B": "softmax", "14B": "softmax", "70B": "softmax",
                       "GPT": "verbalized(vconf)"},
        "cost_vector": {"3B": 1.0, "14B": 4.8, "70B": 25.0, "GPT": 36.0},
        "canonical_columns": list(df.columns),
    }
    json.dump(audit, open(os.path.join(HERE, "data_audit.json"), "w"), indent=2)
    return df, audit

if __name__ == "__main__":
    df, audit = build()
    print(json.dumps(audit, indent=2)[:1600])
    print(f"\n[topo_data] wrote canonical.parquet ({len(df)} rows), data_audit.json")
