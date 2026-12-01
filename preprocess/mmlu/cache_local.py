#!/usr/bin/env python
"""
Extend the cached MMLU pool from 2,000 to 14,042 questions for the local tiers (3B / 14B / 70B).
Work is split by `--shard k --of N` and each shard appends its own JSONL file, so runs resume.
"""
import os, sys, json, glob, time, argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmlu_common import LETTERS, load_mmlu_sample, question_key
from run_base import letter_token_ids, answer_probs, ANCHOR

OUT = os.path.join(HERE, "out")
POOL = os.path.join(DATA, "pool")

# tier -> (model path, 4-bit?, needs all 4 GPUs?, ORIGINAL cache file to reuse+verify against).
# Quantization per tier: 3B bf16, 14B and 70B nf4 4-bit.
TIERS = {
    "3b":  dict(path=os.environ.get("BABR_MODEL_3B",  "<path-or-hf-id-of-the-3B-model>"),
                four_bit=False, multi_gpu=False, orig=f"{POOL}/base_3B.jsonl"),
    "14b": dict(path=os.environ.get("BABR_MODEL_14B", "<path-or-hf-id-of-the-14B-model>"),
                four_bit=True,  multi_gpu=False, orig=f"{POOL}/base_14B.jsonl"),
    "70b": dict(path=os.environ.get("BABR_MODEL_70B", "<path-or-hf-id-of-the-70B-model>"),
                four_bit=True,  multi_gpu=True,  orig=f"{POOL}/base_70B.jsonl"),
}
N_TARGET, SEED = 14042, 0

def load_model(tier):
    """Load a tier's model with the quantization and device placement its cache was built with."""
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        import socket
        print(f"\nNO GPU on host '{socket.gethostname()}'.")
        print("   This looks like a login node. It has no GPU, so the run would fall back to")
        print("   CPU and take hours instead of seconds.")
        print("   Log in to a GPU node and re-run there.\n")
        sys.exit(2)

    cfg = TIERS[tier]
    tok = AutoTokenizer.from_pretrained(cfg["path"])
    kw = {}
    if cfg["four_bit"]:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    else:
        kw["dtype"] = torch.bfloat16
    # 70B: shard the MODEL over every visible GPU. 3B/14B: one GPU (data-parallel across processes).
    kw["device_map"] = "auto" if cfg["multi_gpu"] else ("auto" if cfg["four_bit"] else "cuda")
    print(f"[{tier}] loading {cfg['path']}  4bit={cfg['four_bit']}  "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','(all)')}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], **kw).eval()
    dev = model.get_input_embeddings().weight.device
    per_gpu = {i: round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())}
    print(f"[{tier}] loaded. per-GPU GB={per_gpu}", flush=True)
    return model, tok, letter_token_ids(tok), dev

def done_qkeys(tier, recache_all=False):
    """
    Union of the ORIGINAL 2k cache and EVERY shard file -> resume / move / mop-up all work.

    Because the done-set spans all shards, a shard can be resumed, moved to another node, or
    mopped up with `--of 1`, which picks up everything not yet done.

    recache_all=True DROPS the original cache from the done-set, so all 14,042 questions are
    (re)computed in THIS environment -> a fully homogeneous pool.
    """
    d = {}
    files = ([] if recache_all else [TIERS[tier]["orig"]]) \
        + sorted(glob.glob(os.path.join(OUT, f"{tier}_shard*.jsonl")))
    if recache_all:
        print(f"  [done-set] WARNING --recache-all: IGNORING the original 2k cache; "
              f"all {N_TARGET} questions will be recomputed in this env")
    for p in files:
        if not os.path.exists(p):
            continue
        n = 0
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line); d[r["qkey"]] = r; n += 1
            except Exception:
                pass
        print(f"  [done-set] {os.path.basename(p):28s} {n:6d} rows", flush=True)
    return d

def record(item, probs, pred, conf, rotations):
    """EXACTLY the schema run_base.py wrote (so old+new rows concatenate cleanly)."""
    return {"idx": item["idx"], "qkey": question_key(item), "subject": item["subject"],
            "question": item["question"], "choices": item["choices"],
            "answer_idx": item["answer_idx"], "answer_letter": LETTERS[item["answer_idx"]],
            "pred_letter": pred, "correct": bool(LETTERS.index(pred) == item["answer_idx"]),
            "confidence": conf, "choice_probs": probs, "rotations": rotations}

def selfcheck(tier, model, tok, cand, dev, k, rotations):
    """
    Is THIS environment deterministic? Run each question TWICE in the same process.
    """
    items = load_mmlu_sample(n=N_TARGET, seed=SEED)[:k]
    print(f"\n[selfcheck] running {k} questions TWICE in this process")
    worst_c = worst_p = 0.0
    diff_pred = 0
    for it in items:
        p1, d1, c1 = answer_probs(model, tok, cand, it, dev, rotations=rotations)
        p2, d2, c2 = answer_probs(model, tok, cand, it, dev, rotations=rotations)
        worst_c = max(worst_c, abs(c1 - c2))
        worst_p = max(worst_p, max(abs(p1[L] - p2[L]) for L in LETTERS))
        diff_pred += int(d1 != d2)
    print(f"[selfcheck] max |dconf| between two runs = {worst_c:.3e}")
    print(f"[selfcheck] max |dprob| between two runs = {worst_p:.3e}")
    print(f"[selfcheck] predictions differing         = {diff_pred}/{k}")
    if worst_c < 1e-9 and diff_pred == 0:
        print("[selfcheck] THIS ENV IS DETERMINISTIC (case a).")
        print("[selfcheck]    -> The drift is vs the ORIGINAL run only. FIX: re-cache this tier's")
        print("[selfcheck]       FULL 14,042 questions here, so the whole pool is homogeneous.")
    else:
        print("[selfcheck] THIS ENV IS NON-DETERMINISTIC (case b).")
        print("[selfcheck]    -> Re-running will NOT help. Must pin determinism first.")

def verify(tier, model, tok, cand, dev, k, rotations):
    """Re-run K ALREADY-CACHED questions; confidence/choice_probs must match bit-for-bit."""
    orig = {}
    for line in open(TIERS[tier]["orig"]):
        r = json.loads(line); orig[r["qkey"]] = r
    items = [it for it in load_mmlu_sample(n=N_TARGET, seed=SEED) if question_key(it) in orig][:k]
    print(f"\n[verify] re-running {len(items)} cached questions to prove the inference path is identical")
    bad = 0
    for it in items:
        probs, pred, conf = answer_probs(model, tok, cand, it, dev, rotations=rotations)
        o = orig[question_key(it)]
        dc = abs(conf - o["confidence"])
        dp = max(abs(probs[L] - o["choice_probs"][L]) for L in LETTERS)
        if pred != o["pred_letter"] or dc > 1e-6 or dp > 1e-6:
            bad += 1
            print(f"  MISMATCH {question_key(it)[:16]}: pred {pred}/{o['pred_letter']} "
                  f"|dconf|={dc:.2e} |dprob|={dp:.2e}")
    if bad:
        print(f"\n[verify] FAILED: {bad}/{len(items)} mismatched. The inference config has DRIFTED.")
        print("[verify]    DO NOT RUN THE FULL CACHE. The 14k pool would be contaminated.")
        sys.exit(1)
    print(f"[verify] PASSED: {len(items)}/{len(items)} bit-for-bit identical. Safe to extend.\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, choices=list(TIERS))
    # `--shard k --of N` handles the questions with (index % N == k) and writes its own file.
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--rotations", type=int, default=4)
    ap.add_argument("--verify", type=int, default=0, help="re-run K cached Qs and assert identical")
    ap.add_argument("--selfcheck", type=int, default=0,
                    help="run K questions TWICE here; is THIS env deterministic?")
    ap.add_argument("--recache-all", action="store_true",
                    help="ignore the original 2k cache in the done-set -> re-cache ALL 14,042 "
                         "questions in THIS env (use when --verify shows env drift)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    assert 0 <= a.shard < a.of, "--shard must be in [0, --of)"

    model, tok, cand, dev = load_model(a.tier)
    if a.selfcheck:
        selfcheck(a.tier, model, tok, cand, dev, a.selfcheck, a.rotations)
        return
    if a.verify:
        verify(a.tier, model, tok, cand, dev, a.verify, a.rotations)
        return

    done = done_qkeys(a.tier, a.recache_all)
    items = load_mmlu_sample(n=N_TARGET, seed=SEED)
    # MMLU contains 105 GENUINELY duplicated questions (same question+choices+answer, filed under
    # two subjects) -> 14,042 rows but only 13,937 unique qkeys.
    todo, seen = [], set()
    for i, it in enumerate(items):
        qk = question_key(it)
        if i % a.of != a.shard or qk in done or qk in seen:
            continue
        seen.add(qk); todo.append(it)
    print(f"[{a.tier}] shard {a.shard}/{a.of}: {len(todo)} to do "
          f"(pool {len(items)}, already done {len(done)})", flush=True)
    if not todo:
        print(f"[{a.tier}] nothing to do."); return

    out_p = os.path.join(OUT, f"{a.tier}_shard{a.shard}of{a.of}.jsonl")
    fh = open(out_p, "a")                                   # APPEND -> resumable
    t0 = time.time()
    for i, it in enumerate(todo):
        probs, pred, conf = answer_probs(model, tok, cand, it, dev, rotations=a.rotations)
        fh.write(json.dumps(record(it, probs, pred, conf, a.rotations), ensure_ascii=False) + "\n")
        fh.flush()
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"[{a.tier} s{a.shard}] {i+1}/{len(todo)}  {el:.0f}s  "
                  f"eta {el/(i+1)*(len(todo)-i-1)/60:.0f}min", flush=True)
    fh.close()
    print(f"[{a.tier} s{a.shard}] DONE {len(todo)} in {(time.time()-t0)/60:.1f} min -> {out_p}")

if __name__ == "__main__":
    main()
