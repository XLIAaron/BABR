#!/usr/bin/env python
"""
HotpotQA local-tier cost benchmark for the 3B / 14B / 70B rungs, run on a GPU node. It reuses the
MMLU benchmark's timing, GPU-second ledger, sharding and output schema and changes only the
workload: MMLU's anchored letter-logit forward pass becomes HotpotQA's greedy free-form generate.
"""
import argparse, json, os, sys, time, hashlib
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, HERE)

import hotpot_data                                                    # noqa: E402
from hotpot_prompt import PROMPT_VERSION                              # noqa: E402
# The workload: same prompt, same greedy generate, same MAX_NEW_TOKENS.
from cache_local_hotpot import TIERS, MAX_NEW_TOKENS, generate_answer  # noqa: E402

GPU_HOURLY_USD = 0.203        # vast.ai spot A10 -- identical to bench_local.py's anchor
OUT = os.path.join(HERE, "measured_cost")

# Measured on the frozen HotpotQA pool:
#     n_gen_tokens: mean 3.53 (3B) / 3.40 (70B), median 3, p95 7, max 64
#     prompt_len  : mean ~1470     (MMLU's was 665.82 input tokens/query, 2.2x less)
# HotpotQA is prefill-dominated: ~1470 prompt tokens against ~3.5 generated, a 420:1 ratio. Its
# answers are short entity spans ("Scott Derrickson", "1985", "yes"), so the task is generative but
# barely decodes.
#
# Cost regime: every tier is sharded over 4 A10s and charged wall x 4 ("same-regime"), which gives
# the ledger 1 : 4.8 : 25 : 36.
#
# Sharding uses bench_local.py's explicit per-layer device_map.
#
# Usage, on a 4-GPU A10 node:
#     python bench_local_hotpot.py --tag 3b  --model <3b_path>  --num-gpus 4 --shard-gpus 4 --suffix _4gpu
#     python bench_local_hotpot.py --tag 14b --model <14b_path> --num-gpus 4 --shard-gpus 4 --suffix _4gpu
#     python bench_local_hotpot.py --tag 70b --model <70b_path> --num-gpus 4 --shard-gpus 4 --suffix _4gpu
#     python bench_local_hotpot.py --build-ledger        # after all three: writes the two CSVs
# Model paths default to `cache_local_hotpot.TIERS` when --model is omitted. GPT's row is computed
# off-GPU from the cache's own `prompt_tokens` / `completion_tokens`, so no API call is made.

def prompt_hash():
    """Hash of the prompt SPEC, recorded in the ledger row."""
    from hotpot_prompt import build_messages
    import inspect
    src = inspect.getsource(build_messages) + PROMPT_VERSION
    return hashlib.sha256(src.encode()).hexdigest()[:16]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", choices=["3b", "14b", "70b"])
    ap.add_argument("--model", default=None, help="default: cache_local_hotpot.TIERS[tag] -- do not override lightly")
    ap.add_argument("--num-gpus", type=int, default=4, help="the CHARGED gpu count (same-regime => 4)")
    ap.add_argument("--shard-gpus", type=int, default=4, help="force N-way explicit shard (same-regime)")
    ap.add_argument("--n", type=int, default=200, help="benchmark queries -- MMLU used 200; keep it")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="_4gpu")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--build-ledger", action="store_true", help="assemble the CSVs from measured/*.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.build_ledger:
        return build_ledger(a.out, a.suffix)
    if not a.tag:
        ap.error("--tag is required unless --build-ledger")

    # Resolve the checkpoint and the quantization from cache_local_hotpot.TIERS:
    #   TIERS[tag] = dict(path=..., four_bit=..., multi_gpu=...)
    tcfg = TIERS[a.tag]
    model_id = a.model or tcfg["path"]
    tier_four_bit = bool(tcfg["four_bit"])

    # ---- the SAME 200 rows every tier sees, from the FROZEN pool, seed 0 ----------------------
    print(f"[bench_hotpot:{a.tag}] resolving model={model_id}  four_bit={tier_four_bit}", flush=True)
    pool, _audit = hotpot_data.build()      # build() returns (pool_df, audit_dict)
    assert len(pool) == 14000, f"frozen pool is {len(pool)} rows, expected 14000 -- wrong object?"
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(pool), a.warmup + a.n, replace=False)
    rows = [pool.iloc[int(i)] for i in idx]
    warm, bench = rows[:a.warmup], rows[a.warmup:]
    print(f"[bench_hotpot:{a.tag}] pool={len(pool)}  warmup={len(warm)}  bench={len(bench)}  "
          f"prompt_version={PROMPT_VERSION}  max_new_tokens={MAX_NEW_TOKENS}", flush=True)
    if a.dry_run:
        return

    dev_count = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0) if dev_count else "cpu"
    if a.shard_gpus and dev_count < a.shard_gpus:
        raise SystemExit(f"--shard-gpus {a.shard_gpus} but torch sees {dev_count} GPUs. "
                         f"Same-regime REQUIRES {a.shard_gpus}; refusing to silently measure a different regime.")

    tok = AutoTokenizer.from_pretrained(model_id)
    four_bit = tier_four_bit                            # from TIERS
    kw = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        dtype = "nf4_4bit_double"
    else:
        kw["dtype"] = torch.bfloat16; dtype = "none_bf16"

    if a.shard_gpus:                                    # identical to bench_local.py
        from accelerate import init_empty_weights
        from transformers import AutoConfig
        N = a.shard_gpus
        cfg_m = AutoConfig.from_pretrained(model_id)
        L = cfg_m.num_hidden_layers
        with init_empty_weights():
            _mm = AutoModelForCausalLM.from_config(cfg_m)
        dmap = {}
        for nm, _ in _mm.model.named_children():
            if nm != "layers":
                dmap[f"model.{nm}"] = 0
        for nm, _ in _mm.named_children():
            if nm != "model":
                dmap[nm] = 0                            # lm_head with embed_tokens
        for i in range(L):
            dmap[f"model.layers.{i}"] = (i * N) // L
        del _mm
        kw["device_map"] = dmap
        dtype += f"_shard{N}"
        print(f"[bench_hotpot:{a.tag}] manual device_map: {L} layers over {N} GPUs = "
              f"{ {g: sum(1 for i in range(L) if (i*N)//L == g) for g in range(N)} }", flush=True)
    else:
        kw["device_map"] = "auto" if four_bit else "cuda"

    print(f"[bench_hotpot:{a.tag}] loading {model_id}  4bit={four_bit}  shard={a.shard_gpus}  "
          f"charged_gpus={a.num_gpus}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
    dev = model.get_input_embeddings().weight.device

    for r in warm:                                      # warmup, NOT timed
        generate_answer(model, tok, r, dev)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    per_gpu_gb = {i: round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(dev_count)}
    gpus_occupied = sum(1 for g in per_gpu_gb.values() if g > 0.05)
    print(f"[bench_hotpot:{a.tag}] per-GPU alloc GB={per_gpu_gb}  gpus_occupied={gpus_occupied}", flush=True)
    if a.shard_gpus and gpus_occupied < a.shard_gpus:
        print(f"[bench_hotpot:{a.tag}] WARNING: asked for {a.shard_gpus}-way shard but only "
              f"{gpus_occupied} GPUs hold weights, so the wall x {a.num_gpus} charge is not justified.",
              file=sys.stderr, flush=True)

    lat, in_tok, out_tok, fails = [], 0, 0, 0
    t0 = time.perf_counter()
    for r in bench:
        try:
            q0 = time.perf_counter()
            gen = generate_answer(model, tok, r, dev)   # THE cached path: greedy, same prompt, same params
            torch.cuda.synchronize()
            lat.append(time.perf_counter() - q0)
            # generate_answer -> (answer, raw, conf, mean_logprob, n_gen_tok, prompt_len)
            out_tok += int(gen[4]); in_tok += int(gen[5])
        except Exception as e:
            fails += 1
            print(f"[fail] {str(e)[:120]}", file=sys.stderr)
    wall = time.perf_counter() - t0
    nq = len(lat)
    lat = np.array(lat) if lat else np.array([float("nan")])

    rec = {
        "action_name": f"run_{a.tag}", "model_name": os.path.basename(str(model_id).rstrip("/")),
        "action_type": "escalate_to_" + a.tag, "kind": "local",
        "model_id": str(model_id), "tokenizer_id": str(model_id),
        "engine": "hf_transformers_generate", "dtype_or_quantization": dtype,
        "batch_size": 1, "tensor_parallel_size": a.num_gpus,
        "decoding": f"greedy free-form generate (do_sample=False, num_beams=1, "
                    f"max_new_tokens={MAX_NEW_TOKENS}); imported from cache_local_hotpot",
        "prompt_version": PROMPT_VERSION, "prompt_hash": prompt_hash(),
        "dataset": "hotpotqa_14k_frozen_pool", "regime": "same_regime_all_4xA10",
        "num_queries": nq, "failures": fails,
        "num_gpus_used": a.num_gpus, "torch_device_count": dev_count,
        "gpus_occupied_measured": gpus_occupied, "per_gpu_alloc_gb": per_gpu_gb,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"),
        "gpu_sku": gpu_name,
        "wall_clock_total_sec": wall,
        "wall_clock_sec_per_query": wall / max(nq, 1),
        "aggregate_gpu_seconds_total": wall * a.num_gpus,             # <- the same-regime charge
        "aggregate_gpu_seconds_per_query": wall * a.num_gpus / max(nq, 1),
        "input_tokens_total": in_tok, "output_tokens_total": out_tok,
        "input_tokens_per_query": in_tok / max(nq, 1),
        "output_tokens_per_query": out_tok / max(nq, 1),
        "total_tokens_per_query": (in_tok + out_tok) / max(nq, 1),
        "local_gpu_hourly_usd": GPU_HOURLY_USD,
        "local_usd_per_query": (wall * a.num_gpus / max(nq, 1)) * GPU_HOURLY_USD / 3600.0,
        "p50_latency_sec": float(np.percentile(lat, 50)), "p95_latency_sec": float(np.percentile(lat, 95)),
        "price_date": time.strftime("%Y-%m-%d"), "cost_source": "vast.ai (spot A10)",
        "notes": f"free-form greedy generation (NOT MMLU's logit-read); failures={fails}",
    }
    p = os.path.join(a.out, f"bench_local_hotpot_{a.tag}{a.suffix}.json")
    json.dump(rec, open(p, "w"), indent=2)
    print(f"\n[bench_hotpot:{a.tag}] wall={wall:.2f}s  n={nq}  fails={fails}")
    print(f"  agg_gpu_s/query = {rec['aggregate_gpu_seconds_per_query']:.5f}   "
          f"in_tok/q={rec['input_tokens_per_query']:.1f}  out_tok/q={rec['output_tokens_per_query']:.2f}")
    print(f"  wrote {p}")
    print(f"\n  -> run all three tags, then:  python bench_local_hotpot.py --build-ledger")

def build_ledger(out, suffix):
    """Assemble the two CSVs from the three measured JSONs.  Normalizes to 3B = 1, as MMLU does."""
    import pandas as pd
    rows = []
    for tag in ("3b", "14b", "70b"):
        p = os.path.join(out, f"bench_local_hotpot_{tag}{suffix}.json")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p} -- run --tag {tag} first. Refusing to build a partial ledger.")
        rows.append(json.load(open(p)))
    R = pd.DataFrame(rows)
    base = float(R.loc[R.action_name == "run_3b", "aggregate_gpu_seconds_per_query"].iloc[0])
    R["normalized_cost_gpu"] = R.aggregate_gpu_seconds_per_query / base
    R["normalized_cost_usd"] = R.local_usd_per_query / float(R.loc[R.action_name == "run_3b", "local_usd_per_query"].iloc[0])
    praw = os.path.join(out, "raw_action_ledger_hotpot.csv")
    R.to_csv(praw, index=False)
    N = R[["action_name", "normalized_cost_gpu", "normalized_cost_usd", "aggregate_gpu_seconds_per_query",
           "input_tokens_per_query", "output_tokens_per_query"]].copy()
    N["c_norm_main"] = N.normalized_cost_gpu
    N["include_in_main"] = True
    N["notes"] = "same-regime all-4xA10; GPU-normalized; GPT row added separately (token-priced)"
    pn = os.path.join(out, "normalized_action_costs_hotpot.csv")
    N.to_csv(pn, index=False)
    print(R[["action_name", "num_gpus_used", "wall_clock_sec_per_query", "aggregate_gpu_seconds_per_query",
             "input_tokens_per_query", "output_tokens_per_query", "normalized_cost_gpu"]].to_string(index=False))
    print(f"\nHotpotQA same-regime ledger:  3B : 14B : 70B  =  "
          f"{' : '.join(f'{v:.3f}' for v in R.normalized_cost_gpu)}")
    print(f"MMLU  same-regime ledger:     3B : 14B : 70B  =  1.000 : 4.800 : 25.020")
    print("\nThe comparison this benchmark exists to make: do the ratios move between the datasets?")
    print("  Both datasets are prefill-dominated and prefill tracks model FLOPs, so they may be close.")
    print("  Close  => the ledger is a property of the models, not of the task.")
    print("  Moved  => MMLU's ledger cannot be reused for HotpotQA and each dataset needs its own.")
    print(f"\nwrote {praw}\nwrote {pn}")

if __name__ == "__main__":
    main()
