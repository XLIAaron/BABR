#!/usr/bin/env python
"""
API cost accounting from cached responses; it makes no API calls. Reconstructs the input prompt
for each cached qkey, counts its input tokens, and writes measured/bench_api_<model>.json.
"""
import argparse, json, os, sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmlu_common import PREAMBLE, format_question, load_mmlu_sample, question_key

DEFAULT_CACHE = os.path.join(DATA, "pool"/guide_400.jsonl)

# Usage:
#   python bench_api.py --model gpt_5_4 --cache /.../guide_400.jsonl
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt_5_4")
    ap.add_argument("--api-model-id", default="gpt-5.4")
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--pool-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "measured"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    if not os.path.exists(a.cache):
        print(f"FATAL: cache not found: {a.cache}", file=sys.stderr); sys.exit(2)
    cached = [json.loads(l) for l in open(a.cache) if l.strip()]
    qkeys = {str(r["qkey"]) for r in cached}
    # reconstruct prompts for the cached qkeys
    pool = {question_key(it): it for it in load_mmlu_sample(n=a.pool_n, seed=a.seed)}
    prompts = [PREAMBLE + "\n" + format_question(pool[k]) for k in qkeys if k in pool]
    n_reconstructed = len(prompts)

    rec = {"action_name": f"api_{a.model}", "kind": "api", "api_model_id": a.api_model_id,
           "request_count": len(cached), "n_prompts_reconstructed": n_reconstructed,
           "cache_file": a.cache}

    # ---- input tokens via tiktoken (o200k_base ~ GPT-4o/5 family) ----
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        tot = sum(len(enc.encode(p)) for p in prompts)
        rec.update(input_tokens_total=int(tot),
                   input_tokens_per_query=round(tot / n_reconstructed, 2) if n_reconstructed else None,
                   input_token_status="ok_approx",
                   input_token_notes="tiktoken o200k_base; approximate for gpt-5.4 (exact tokenizer not public)")
    except ModuleNotFoundError:
        rec.update(input_tokens_total=None, input_tokens_per_query=None,
                   input_token_status="BLOCKED",
                   input_token_notes="tiktoken not installed -> `pip install tiktoken` then rerun to count input tokens")

    # ---- output tokens ----
    rec.update(output_tokens_total=None, output_tokens_per_query=None,
               total_tokens_per_query=None, output_token_status="BLOCKED",
               output_token_notes=("cached guide file has only the final letter (no output text) and "
                                   "gpt-5.4 reasoning tokens are hidden+billed but unavailable; to unblock, "
                                   "re-run the API storing response.usage {prompt_tokens,completion_tokens}"))

    outp = os.path.join(a.out, f"bench_api_{a.model}.json")
    with open(outp, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec, indent=2)); print(f"[bench_api] wrote {outp}")

if __name__ == "__main__":
    main()
