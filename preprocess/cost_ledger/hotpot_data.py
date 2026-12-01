#!/usr/bin/env python
"""HotpotQA canonical pool builder. Builds one frozen 14,000-row pool from the
HotpotQA distractor train parquet, keyed by a stable `qkey`, and wires it into the
same single-pool split machinery MMLU uses. No GPU, no API, no model calls.
"""
import os
import sys
import json
import hashlib

import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

# --- data locations ---------------------------------------------------------
# The pool is drawn from the two TRAIN shards only; the validation shard is never
# read. MMLU likewise draws from a single pool.
HOTPOT_DIR = os.path.join(DATA, "hotpotqa")
TRAIN_SHARDS = [                                   # sorted, deterministic order
    os.path.join(HOTPOT_DIR, "train-00000-of-00002.parquet"),
    os.path.join(HOTPOT_DIR, "train-00001-of-00002.parquet"),
]
POOL_PARQUET = os.path.join(HERE, "hotpot_pool_14k.parquet")
AUDIT_JSON = os.path.join(HERE, "hotpot_data_audit.json")

# POOL_SIZE 14,000 -> fit 3000 + opt 3000 + cert 6000 + test 2000, since
# topo_split.SIZES = {fit: 3000, opt: 3000, cert: 6000} and test is the remainder.
# (MMLU: 13937 -> test 1937.)
POOL_SIZE = 14_000
# SAMPLE_SEED is the seed of the 14,000-row draw ITSELF and is frozen. It is wholly
# independent of the per-experiment split seed passed to make_split(). The frozen
# sample IS the pool, and it is saved to hotpot_pool_14k.parquet so it is
# byte-reproducible: build() loads that file when present.
SAMPLE_SEED = 0                                    # FROZEN sample seed (NOT split seed)
POOL_COLUMNS = ["qkey", "id", "question", "answer",
                "type", "level", "supporting_facts", "context"]

# --- reuse the MMLU single-pool split ----------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from topo_split import make_split, SIZES          # noqa: E402

def qkey(question, _id):

    """Stable cache key over (question, id).  Mirrors mmlu_common.question_key
    hashing style exactly; substitutes `id` for MMLU's `choices`.

    MMLU keys on {"q", "c"} (question + choices); HotpotQA has no choices, so the
    dataset `id` takes their place. It is unique per row, which is what makes the
    qkeys unique (asserted in _build_pool). The hashing style, meaning the
    json.dumps flags, sha256 and the [:16] truncation, matches
    mmlu_common.question_key exactly."""
    payload = json.dumps(
        {"q": question, "id": _id},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

def _answer_type(normalized):
    """Bucket a normalize_answer(answer) string: yes / no / noanswer / span."""
    if normalized in ("yes", "no", "noanswer"):
        return normalized
    return "span"

def _build_pool():
    """Freshly sample the frozen 14,000-row pool from the TRAIN shards."""
    frames = [pd.read_parquet(p) for p in TRAIN_SHARDS]
    train = pd.concat(frames, ignore_index=True)   # shard0 then shard1, stable order

    rng = np.random.default_rng(SAMPLE_SEED)
    idx = rng.choice(len(train), size=POOL_SIZE, replace=False)
    idx = np.sort(idx)                             # stable row order in the pool
    pool = train.iloc[idx].reset_index(drop=True).copy()

    pool["qkey"] = [qkey(q, i) for q, i in zip(pool["question"], pool["id"])]
    assert pool["qkey"].is_unique, "qkeys are NOT unique -- key collision!"
    pool = pool[POOL_COLUMNS]
    return pool

def _audit(pool):
    """Recompute the audit dict from a built/loaded pool (cheap, deterministic).

    The answer-type audit classifies answers with the official evaluator's
    normalize_answer into yes / no / noanswer / span, matching how f1_score
    special-cases 'yes' / 'no' / 'noanswer'. It reports how many rows are
    boolean-comparison answers rather than free-text spans."""
    from hotpot_eval import normalize_answer      # official normalizer

    norm = pool["answer"].astype(str).map(normalize_answer)
    kinds = norm.map(_answer_type)
    dist = kinds.value_counts().to_dict()
    n_empty = int((norm == "").sum())

    return {
        "dataset": "hotpotqa_distractor",
        "source_shards": [os.path.basename(p) for p in TRAIN_SHARDS],
        "source_split": "train_only (validation untouched)",
        "sample_seed_frozen": SAMPLE_SEED,
        "pool_size": int(len(pool)),
        "qkey_unique": bool(pool["qkey"].is_unique),
        "n_qkey": int(pool["qkey"].nunique()),
        "id_unique": bool(pool["id"].is_unique),
        "answer_type_distribution": {
            "yes": int(dist.get("yes", 0)),
            "no": int(dist.get("no", 0)),
            "noanswer": int(dist.get("noanswer", 0)),
            "span": int(dist.get("span", 0)),
        },
        "n_answer_normalizes_empty": n_empty,        # all-punctuation answers
        "type_distribution": {k: int(v) for k, v in
                              pool["type"].value_counts().to_dict().items()},
        "level_distribution": {k: int(v) for k, v in
                               pool["level"].value_counts().to_dict().items()},
        "split_sizes": {**dict(SIZES), "test": int(len(pool)) - sum(SIZES.values())},
        "columns": list(pool.columns),
        "wrongness_label": "W = 1 - em (em is PRIMARY, f1 SECONDARY)",
    }

def build():
    """Return (df, audit).  Loads the frozen pool parquet if present, else builds
    + saves it.  The audit is always recomputed from the pool so it is consistent
    whether the pool was freshly built or loaded."""
    if os.path.exists(POOL_PARQUET):
        pool = pd.read_parquet(POOL_PARQUET)
        pool = pool[POOL_COLUMNS]
    else:
        pool = _build_pool()
        pool.to_parquet(POOL_PARQUET, index=False)

    audit = _audit(pool)
    json.dump(audit, open(AUDIT_JSON, "w"), indent=2)
    return pool, audit

def make_hotpot_split(seed):
    """Split-wiring: partition the frozen pool's qkeys with the SHARED MMLU
    make_split (single-pool shuffle by seed -> fit/opt/cert/test).  `seed` is the
    per-experiment split seed, NOT the frozen sample seed.  Returns the dict
    {fit, opt, cert, test} of qkey sets."""
    pool, _ = build()
    return make_split(list(pool["qkey"]), seed)

if __name__ == "__main__":
    df, audit = build()
    print(json.dumps(audit, indent=2))
    print(f"\n[hotpot_data] pool = {len(df)} rows -> {POOL_PARQUET}")
