#!/usr/bin/env python
"""
HotpotQA LOCAL-tier cache (3B / 14B / 70B): greedy free-form generation with answer-span token
statistics, scored inline with the official EM/F1 evaluator.
"""
import os, sys, json, glob, time, argparse
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, HERE)
import hotpot_data
from hotpot_prompt import build_messages, extract_answer, PROMPT_VERSION
from hotpot_eval import em as EM, f1 as F1

OUT = os.path.join(HERE, "out")

# tier -> model path + quantization.  Identical serving to the MMLU local cache (cache_local.py):
# same models, same quantization (3B bf16, 14B/70B nf4-4bit), same multi-GPU sharding.
TIERS = {
    "3b":  dict(path=os.environ.get("BABR_MODEL_3B",  "<path-or-hf-id-of-the-3B-model>"), four_bit=False, multi_gpu=False),
    "14b": dict(path=os.environ.get("BABR_MODEL_14B", "<path-or-hf-id-of-the-14B-model>"),             four_bit=True,  multi_gpu=False),
    "70b": dict(path=os.environ.get("BABR_MODEL_70B", "<path-or-hf-id-of-the-70B-model>"),        four_bit=True,  multi_gpu=True),
}
MAX_NEW_TOKENS = 64            # short answers; yes/no/entity/date

# ---------------------------------------------------------------------------------------------
# WHAT THIS CACHE RECORDS, AND HOW TO RUN IT
#
# The only difference from the MMLU local cache is the scoring path: MCQ letter-logit scoring is
# replaced by a `model.generate()` free-text decode, because HotpotQA has no answer choices.
#   * Decoding is GREEDY (do_sample=False), therefore deterministic, so `--selfcheck` can assert
#     bit-stability of the answers and the confidences.
#   * Confidence is the answer-span token logprob signal: the mean log P of the generated (greedy)
#     tokens, exponentiated to a [0,1] confidence.
#   * The full per-position distribution summaries are stored as well (see generate_answer and
#     record): chosen-token logprobs, full-vocab entropy, top1-top2 margin, and the top-5 tokens.
#   * Cost overlay: n_gen_tokens and prompt_len are recorded per row so the per-tier MEAN generation
#     cost can be measured afterwards and used as the constant tier cost in the DP.  The DP uses one
#     scalar per tier; this cache only records the raw counts.
#   * EM/F1 are scored inline via hotpot_eval (a byte-match of the official hotpot_evaluate_v1), and
#     the wrongness label is W = 1 - em.
#
# This script needs a GPU node.  Usage:
#   python cache_local_hotpot.py --tier 3b --pivot 100       # preflight: inspect answers/EM/F1/conf
#   python cache_local_hotpot.py --tier 3b --selfcheck 20    # determinism check in this environment
#   python cache_local_hotpot.py --tier 3b --shard 0 --of 4  # one process per GPU (70b: --of 2)
# ---------------------------------------------------------------------------------------------

def load_model(tier):
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        import socket
        print(f"\nNO GPU on host '{socket.gethostname()}'. Run this on a GPU node.\n")
        sys.exit(2)
    cfg = TIERS[tier]
    tok = AutoTokenizer.from_pretrained(cfg["path"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if cfg["four_bit"]:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    else:
        kw["dtype"] = torch.bfloat16
    kw["device_map"] = "auto" if (cfg["multi_gpu"] or cfg["four_bit"]) else "cuda"
    print(f"[{tier}] loading {cfg['path']}  4bit={cfg['four_bit']}  "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','(all)')}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], **kw).eval()
    dev = model.get_input_embeddings().weight.device
    return model, tok, dev

@torch.no_grad()
def generate_answer(model, tok, row, dev, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy free-form decode; return (answer, raw_text, conf, mean_logprob, n_gen_tok, prompt_len)."""
    kw = dict(add_generation_prompt=True, return_tensors="pt", return_dict=True)
    try:                                    # Qwen3 has a THINKING mode -> disabled here
        enc = tok.apply_chat_template(build_messages(row), enable_thinking=False, **kw)
    except TypeError:                       # Llama tokenizers reject the flag -> plain call (no thinking mode)
        enc = tok.apply_chat_template(build_messages(row), **kw)
    input_ids = enc["input_ids"].to(dev)
    attn = enc.get("attention_mask")
    attn = attn.to(dev) if attn is not None else None
    out = model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                         do_sample=False, num_beams=1, return_dict_in_generate=True,
                         output_scores=True, pad_token_id=tok.pad_token_id)
    gen_ids = out.sequences[0, input_ids.shape[1]:]
    raw = tok.decode(gen_ids, skip_special_tokens=True)
    # ------------------------------------------------------------------------------------------
    # Per-token greedy logprobs, stopping at EOS.
    #
    # `torch.log_softmax(score[0])` is the FULL vocab log-distribution at this decode step, and
    # generation computes it anyway, so entropy and margin can be read off it per position:
    #
    #     MMLU      entropy_m / margin_m  <- the distribution over the 4 CHOICES  (`p{m}_A..D`)
    #     HotpotQA  entropy_m / margin_m  <- the distribution over the VOCAB at a generated position
    # ------------------------------------------------------------------------------------------
    logps, ents, margins, top5 = [], [], [], []
    for i, score in enumerate(out.scores):
        tid = int(gen_ids[i])
        if tid == tok.eos_token_id:
            break
        lp = torch.log_softmax(score[0].float(), dim=-1)          # full vocab, already computed
        logps.append(float(lp[tid]))
        p = lp.exp()
        ents.append(float(-(p * lp).sum()))                        # nats; the entropy_m analogue
        t2 = torch.topk(lp, 2)
        margins.append(float(t2.values[0] - t2.values[1]))         # the margin_m analogue (top1 - top2 in logprob)
        t5 = torch.topk(lp, 5)                                     # kept for post-hoc features/debugging
        top5.append([[int(j), float(v)] for j, v in zip(t5.indices, t5.values)])
    answer = extract_answer(raw)
    mean_lp = float(np.mean(logps)) if logps else float("nan")
    conf = float(np.exp(mean_lp)) if logps else float("nan")
    return (answer, raw, conf, mean_lp, len(logps), int(input_ids.shape[1]),
            logps, ents, margins, top5)

def record(row, gen):
    answer, raw, conf, mean_lp, n_tok, plen, logps, ents, margins, top5 = gen
    gold = str(row["answer"])
    em = EM(answer, gold)
    r = {"qkey": row["qkey"], "id": row["id"], "question": row["question"],
         "answer_gold": gold, "pred_answer": answer, "raw": raw,
         "em": em, "f1": F1(answer, gold), "correct": bool(em), "wrong": 1 - em,
         "confidence": conf, "mean_logprob": mean_lp,
         "n_gen_tokens": n_tok, "prompt_len": plen, "prompt_version": PROMPT_VERSION}
    # ---- distribution-level signal, stored RAW per position -----------------------------------
    r["logprobs"] = logps                  # chosen-token logprob per position
    r["entropies"] = ents                  # full-vocab entropy per position (nats)  -> entropy_m
    r["margins"] = margins                 # top1 - top2 logprob per position        -> margin_m
    r["top5"] = top5                       # [[token_id, logprob] x5] per position   -> post-hoc features
    # Convenience scalars.  Position 0 is the closest analogue of MMLU's single-shot letter
    # distribution: MMLU reads ONE distribution (over A/B/C/D), and here the FIRST generated token is
    # the one decision the model makes before it is committed to a span.  The min/std summaries are
    # the "weakest link" of the generated span.
    if logps:
        r["entropy_first"] = ents[0]; r["margin_first"] = margins[0]; r["logprob_first"] = logps[0]
        r["entropy_mean"] = float(np.mean(ents)); r["entropy_max"] = float(np.max(ents))
        r["margin_min"] = float(np.min(margins)); r["logprob_min"] = float(np.min(logps))
        r["logprob_std"] = float(np.std(logps)) if len(logps) > 1 else 0.0
    else:
        for k in ("entropy_first", "margin_first", "logprob_first", "entropy_mean", "entropy_max",
                  "margin_min", "logprob_min", "logprob_std"):
            r[k] = float("nan")
    return r

def done_qkeys(tier):
    d = {}
    for p in sorted(glob.glob(os.path.join(OUT, f"hotpot_{tier}_shard*.jsonl"))):
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line); d[r["qkey"]] = r
                except Exception:
                    pass
    return d

def selfcheck(model, tok, dev, rows, k):
    """Determinism check: run k questions TWICE; greedy answers + conf must match bit-for-bit."""
    print(f"\n[selfcheck] running {k} questions TWICE (is THIS env deterministic?)")
    worst = 0.0; diff = 0
    for row in rows[:k]:
        a1, _, c1, *_ = generate_answer(model, tok, row, dev)
        a2, _, c2, *_ = generate_answer(model, tok, row, dev)
        worst = max(worst, abs((c1 if c1 == c1 else 0) - (c2 if c2 == c2 else 0)))
        diff += int(a1 != a2)
    print(f"[selfcheck] max |dconf| = {worst:.3e} | answers differing = {diff}/{k}")
    print("[selfcheck] " + ("DETERMINISTIC -- safe to cache." if worst < 1e-9 and diff == 0
                            else "NON-DETERMINISTIC -- pin determinism before caching."))

def pivot(model, tok, dev, rows, k):
    """PREFLIGHT: run k questions, print each answer + EM/F1 + conf, then summary stats."""
    print(f"\n[pivot] {k} questions (prompt_version={PROMPT_VERSION})\n" + "-" * 70)
    ems, f1s, confs = [], [], []
    pf = open(os.path.join(OUT, "hotpot_pivot.jsonl"), "w")
    for row in rows[:k]:
        gen = generate_answer(model, tok, row, dev)
        r = record(row, gen)
        pf.write(json.dumps(r, ensure_ascii=False) + "\n"); pf.flush()   # crash-safe + mid-run inspectable
        ems.append(r["em"]); f1s.append(r["f1"]); confs.append(r["confidence"])
        print(f"  Q: {row['question'][:80]}\n    gold={r['answer_gold']!r}  pred={r['pred_answer']!r}  "
              f"EM={r['em']} F1={r['f1']:.2f} conf={r['confidence']:.3f} ntok={r['n_gen_tokens']}")
    pf.close()
    c = np.array(confs, float)
    print("-" * 70)
    print(f"[pivot] EM={np.mean(ems):.3f}  F1={np.mean(f1s):.3f}  mean_conf={np.nanmean(c):.3f}  "
          f"conf-EM corr={np.corrcoef(c[~np.isnan(c)], np.array(ems)[~np.isnan(c)])[0,1]:.3f}")
    print(f"[pivot] wrote {os.path.join(OUT,'hotpot_pivot.jsonl')} -- eyeball before the full cache.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, choices=list(TIERS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--selfcheck", type=int, default=0)
    ap.add_argument("--pivot", type=int, default=0, help="preflight: run N Qs, print answers/EM/F1/conf")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    assert 0 <= a.shard < a.of

    df, _ = hotpot_data.build()
    rows = df.to_dict("records")
    model, tok, dev = load_model(a.tier)

    if a.selfcheck:
        selfcheck(model, tok, dev, rows, a.selfcheck); return
    if a.pivot:
        pivot(model, tok, dev, rows, a.pivot); return

    done = done_qkeys(a.tier)
    todo = [r for i, r in enumerate(rows) if i % a.of == a.shard and r["qkey"] not in done]
    print(f"[{a.tier}] shard {a.shard}/{a.of}: {len(todo)} to do (pool {len(rows)}, done {len(done)})", flush=True)
    if not todo:
        print(f"[{a.tier}] nothing to do."); return
    out_p = os.path.join(OUT, f"hotpot_{a.tier}_shard{a.shard}of{a.of}.jsonl")
    fh = open(out_p, "a"); t0 = time.time()
    for i, row in enumerate(todo):
        fh.write(json.dumps(record(row, generate_answer(model, tok, row, dev, a.max_new_tokens)),
                            ensure_ascii=False) + "\n")
        fh.flush()
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"[{a.tier} s{a.shard}] {i+1}/{len(todo)}  {el:.0f}s  "
                  f"eta {el/(i+1)*(len(todo)-i-1)/60:.0f}min", flush=True)
    fh.close()
    print(f"[{a.tier} s{a.shard}] DONE {len(todo)} in {(time.time()-t0)/60:.1f} min -> {out_p}")

if __name__ == "__main__":
    main()
