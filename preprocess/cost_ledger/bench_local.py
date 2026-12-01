#!/usr/bin/env python
"""
Local-model cost benchmark, run on a GPU node. Times the exact action the cascade uses (the
anchored 4-rotation letter-logit forward passes) and writes one raw action-ledger entry per tier.
"""
import argparse, json, os, sys, time, hashlib
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # run_base + mmlu_common live here
from mmlu_common import PREAMBLE, format_question, load_mmlu_sample, question_key, LETTERS
from run_base import letter_token_ids, answer_probs, ANCHOR

def rendered_ids(tok, item):

    """Reproduce EXACTLY what _logits_at_end tokenizes (chat(PREAMBLE+question) + anchor)."""
    msg = [{"role": "system", "content": PREAMBLE},
           {"role": "user", "content": format_question(item)}]
    kw = dict(add_generation_prompt=True, return_tensors="pt", return_dict=True)
    try:
        enc = tok.apply_chat_template(msg, enable_thinking=False, **kw)
    except TypeError:
        enc = tok.apply_chat_template(msg, **kw)
    ids = enc["input_ids"]
    pre = tok.encode(ANCHOR, add_special_tokens=False, return_tensors="pt")
    return torch.cat([ids, pre], dim=1).shape[1]

def input_tokens_for_query(tok, item, rotations):
    """Sum tokens processed across the `rotations` reordered prompts (the real work done)."""
    orig = item["choices"]; K = len(orig); total = 0
    for r in range(rotations):
        rot = {"question": item["question"], "choices": [orig[(i + r) % K] for i in range(K)]}
        total += rendered_ids(tok, rot)
    return total

def prompt_hash():
    h = hashlib.sha256()
    h.update(PREAMBLE.encode()); h.update(b"|"); h.update(ANCHOR.encode())
    h.update(b"|anchored_letter_logit|rotations")
    return h.hexdigest()[:16]

# The timed action is `answer_probs` from run_base, so what is measured here is bit-for-bit the
# action that generated the base_3B / base_14B / base_70B caches. The record holds wall-clock time,
# aggregate GPU-seconds (wall * num_gpus), token usage, latency percentiles and full provenance.
# This file contains no routing and no policy code; it is measurement only.
#
# Cost regime: the 70B runs 4-bit sharded over 4 A10s, so num_gpus=4 and the charged
# aggregate_gpu_seconds is wall * 4.
#
# Usage:
#   python bench_local.py --tag 3b  --model /.../Llama-3.2-3B-Instruct --num-gpus 1
#   python bench_local.py --tag 14b --model /.../Qwen3-14B            --num-gpus 1
#   python bench_local.py --tag 70b --model <Llama-3.3-70B-Instruct-path> --num-gpus 4 --load-4bit
#   # smoke test first:  add  --n 2 --warmup 1 --dry-run   (prints the record, writes nothing)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["3b", "14b", "70b"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-gpus", type=int, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rotations", type=int, default=4)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--no-4bit", action="store_true", help="force bf16 (14b/70b will OOM on a 22GB A10)")
    ap.add_argument("--shard-gpus", type=int, default=None,
                    help="force-shard the model across N GPUs via max_memory (same-regime comparison)")
    ap.add_argument("--per-gpu-gib", type=float, default=2.0,
                    help="max weight memory per GPU when --shard-gpus (tight -> forces N-way split)")
    ap.add_argument("--suffix", default="", help="output filename suffix, e.g. _4gpu (don't overwrite)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "measured"))
    ap.add_argument("--pool-n", type=int, default=2000, help="the full seed-0 pool the tiers used")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if not torch.cuda.is_available():
        print("FATAL: no CUDA. Run this on the GPU node.", file=sys.stderr); sys.exit(2)
    dev_count = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0)

    # deterministic benchmark subset: first n of the SAME seed-0 pool every tier used
    pool = load_mmlu_sample(n=a.pool_n, seed=a.seed)
    n = 2 if a.dry_run else a.n
    items = pool[: a.warmup + n]
    warm, bench = items[: a.warmup], items[a.warmup: a.warmup + n]
    qkeys = [question_key(it) for it in bench]
    if not a.dry_run:
        with open(os.path.join(a.out, f"benchmark_qkeys{a.suffix}.txt"), "w") as f:
            f.write("\n".join(qkeys) + "\n")

    tok = AutoTokenizer.from_pretrained(a.model)
    # The cached tiers were generated in 4-bit; --no-4bit forces bf16.
    four_bit = (a.load_4bit or a.tag in ("14b", "70b")) and not a.no_4bit
    kw = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        dtype = "nf4_4bit_double"
    else:
        kw["dtype"] = torch.bfloat16; dtype = "none_bf16"
    if a.shard_gpus:                        # force N-way shard (same-regime comparison) via EXPLICIT device_map
        from accelerate import init_empty_weights
        from transformers import AutoConfig
        N = a.shard_gpus
        cfg = AutoConfig.from_pretrained(a.model)
        L = cfg.num_hidden_layers
        with init_empty_weights():                                  # meta model: enumerate real module names, no alloc
            _mm = AutoModelForCausalLM.from_config(cfg)
        dmap = {}
        for nm, _ in _mm.model.named_children():                    # embed_tokens / norm / rotary_emb -> GPU 0
            if nm != "layers":
                dmap[f"model.{nm}"] = 0
        for nm, _ in _mm.named_children():                          # lm_head (+ any other top-level) -> GPU 0
            if nm != "model":
                dmap[nm] = 0                                         # kept with embed_tokens
        for i in range(L):                                          # decoder layers: contiguous even blocks across N GPUs
            dmap[f"model.layers.{i}"] = (i * N) // L
        del _mm
        kw["device_map"] = dmap
        dtype += f"_shard{N}"
        _dist = {g: sum(1 for i in range(L) if (i * N) // L == g) for g in range(N)}
        print(f"[bench_local:{a.tag}] manual device_map: {L} layers over {N} GPUs = {_dist}", flush=True)
    else:
        kw["device_map"] = "auto" if four_bit else "cuda"
    print(f"[bench_local:{a.tag}] loading {a.model}  4bit={four_bit}  shard={a.shard_gpus}  num_gpus={a.num_gpus}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    dev = model.get_input_embeddings().weight.device
    cand = letter_token_ids(tok)

    for it in warm:                                    # warmup, NOT timed
        answer_probs(model, tok, cand, it, dev, rotations=a.rotations)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    # audit: which GPUs the model actually occupies
    per_gpu_gb = {i: round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(dev_count)}
    gpus_occupied = sum(1 for g in per_gpu_gb.values() if g > 0.05)
    print(f"[bench_local:{a.tag}] per-GPU alloc GB={per_gpu_gb}  gpus_occupied={gpus_occupied}", flush=True)

    lat, in_tok, fails = [], 0, 0
    t0 = time.perf_counter()
    for it in bench:
        try:
            q0 = time.perf_counter()
            answer_probs(model, tok, cand, it, dev, rotations=a.rotations)
            torch.cuda.synchronize()
            lat.append(time.perf_counter() - q0)
            in_tok += input_tokens_for_query(tok, it, a.rotations)
        except Exception as e:
            fails += 1
            print(f"[fail] {question_key(it)}: {str(e)[:100]}", file=sys.stderr)
    wall = time.perf_counter() - t0
    nq = len(lat)

    lat = np.array(lat) if lat else np.array([float("nan")])
    rec = {
        "action_name": f"run_{a.tag}", "model_name": os.path.basename(a.model.rstrip("/")),
        "action_type": "escalate_to_" + a.tag, "kind": "local",
        "model_id": a.model, "tokenizer_id": a.model,
        "engine": "hf_transformers_forward", "dtype_or_quantization": dtype,
        "batch_size": 1, "tensor_parallel_size": a.num_gpus if four_bit else 1,
        "rotations": a.rotations, "decoding": "anchored letter-logit softmax over A/B/C/D; no generation",
        "prompt_hash": prompt_hash(),
        "num_queries": nq, "failures": fails,
        "num_gpus_used": a.num_gpus, "torch_device_count": dev_count,
        "gpus_occupied_measured": gpus_occupied, "per_gpu_alloc_gb": per_gpu_gb,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"),
        "gpu_sku": gpu_name,
        "wall_clock_total_sec": round(wall, 4),
        "wall_clock_sec_per_query": round(wall / nq, 6) if nq else None,
        "aggregate_gpu_seconds_total": round(wall * a.num_gpus, 4),
        "aggregate_gpu_seconds_per_query": round(wall * a.num_gpus / nq, 6) if nq else None,
        "input_tokens_total": int(in_tok),
        "output_tokens_total": 0,                       # anchored logit-read: NO generation
        "input_tokens_per_query": round(in_tok / nq, 2) if nq else None,
        "output_tokens_per_query": 0.0,
        "total_tokens_per_query": round(in_tok / nq, 2) if nq else None,
        "tokens_per_second": round(in_tok / wall, 1) if wall > 0 else None,
        "p50_latency_sec": round(float(np.percentile(lat, 50)), 6),
        "p95_latency_sec": round(float(np.percentile(lat, 95)), 6),
        "mean_latency_sec": round(float(np.mean(lat)), 6),
        "max_new_tokens": 0,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
    }
    # fairness self-checks
    rec["_check_70b_4gpu"] = (a.tag != "70b") or (a.num_gpus == 4)
    rec["_check_70b_spans_multigpu"] = (a.tag != "70b") or (gpus_occupied > 1)
    rec["_check_charge_equals_occupied"] = (a.num_gpus == gpus_occupied)         # charge = GPUs actually used
    rec["_check_charge_not_undercount"] = a.num_gpus >= gpus_occupied            # charge >= GPUs occupied
    rec["_check_agg_ge_wall"] = rec["aggregate_gpu_seconds_per_query"] >= rec["wall_clock_sec_per_query"]
    if not all(v for k, v in rec.items() if k.startswith("_check")):
        print("[bench_local] WARNING: a fairness check FAILED -- inspect the record before using it.", file=sys.stderr)

    if a.dry_run:
        print(json.dumps(rec, indent=2)); return
    outp = os.path.join(a.out, f"bench_local_{a.tag}{a.suffix}.json")
    with open(outp, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"[bench_local:{a.tag}] {nq} queries, {fails} fails | "
          f"wall/q={rec['wall_clock_sec_per_query']}s  agg_gpu_sec/q={rec['aggregate_gpu_seconds_per_query']} "
          f"({a.num_gpus} GPU)  in_tok/q={rec['input_tokens_per_query']}")
    print(f"[bench_local:{a.tag}] wrote {outp}")

if __name__ == "__main__":
    main()
