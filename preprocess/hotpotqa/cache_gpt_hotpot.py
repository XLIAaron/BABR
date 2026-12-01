#!/usr/bin/env python
"""
HotpotQA GPT-tier cache: free-form short answer plus a VERBALIZED confidence, scored inline with the
official EM/F1 evaluator.
"""
import os, sys, json, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # reuse the rate limiter
import hotpot_data
from hotpot_prompt import build_messages_vconf, parse_answer_vconf, PROMPT_VERSION
from hotpot_eval import em as EM, f1 as F1
from ratelimit import RateLimiter, with_retry, Budget
from openai import OpenAI

OUT = os.path.join(HERE, "out")

EST_TOK = 900 + 40                          # HotpotQA prompts carry 10 context paragraphs -> long IN
IN_PRICE, OUT_PRICE = 2.50 / 1e6, 15.00 / 1e6

# Serving mirrors the MMLU GPT cache (cache_gpt54.py): a ThreadPool over a client-side RPM/TPM
# limiter, resumable JSONL output keyed by qkey, and a hard call fuse.  The task differs: HotpotQA is
# free-form, so the model returns "Answer: <ans>\nConfidence: <0-100>".  The GPT tier exposes no token
# logprobs, so its confidence is VERBALIZED and is isotonic-calibrated downstream, exactly as on MMLU.

_wlock = threading.Lock()
_stats = {"api": 0, "spend": 0.0, "unparsed": 0}

def done_qkeys(out_path):
    d = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                d.add(json.loads(line)["qkey"])
            except Exception:
                pass
    return d

def one(client, row, lim, budget, effort, maxc):
    budget.take(); lim.acquire(EST_TOK)
    r = with_retry(lambda: client.chat.completions.create(
        model="gpt-5.4", messages=build_messages_vconf(row),
        reasoning_effort=effort, max_completion_tokens=maxc))
    txt = r.choices[0].message.content or ""
    ans, vc = parse_answer_vconf(txt)
    u = r.usage; gold = str(row["answer"]); em = EM(ans, gold)
    with _wlock:
        _stats["api"] += 1
        _stats["spend"] += u.prompt_tokens * IN_PRICE + u.completion_tokens * OUT_PRICE
        _stats["unparsed"] += int(vc is None)
    return {"qkey": row["qkey"], "id": row["id"], "answer_gold": gold,
            "gpt_answer": ans, "vconf": vc, "em": em, "f1": F1(ans, gold),
            "correct": bool(em), "wrong": 1 - em, "raw": txt,
            "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
            "prompt_version": PROMPT_VERSION}

# Usage.  OPENAI_API_KEY must be set in the environment.
#   python cache_gpt_hotpot.py --verify        # print the exact prompt, then exit
#   python cache_gpt_hotpot.py --dry-run 20    # 20 real calls, for inspection
#   python cache_gpt_hotpot.py                 # the full pool; --max-calls is the spend fuse
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--rpm", type=int, default=4000)
    ap.add_argument("--tpm", type=int, default=1_600_000)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--maxc", type=int, default=2048)
    ap.add_argument("--max-calls", type=int, default=15000)
    ap.add_argument("--out", default=os.path.join(OUT, "hotpot_gpt54_vconf_14k.jsonl"))
    ap.add_argument("--verify", action="store_true", help="print the exact prompt and exit")
    ap.add_argument("--dry-run", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    df, _ = hotpot_data.build()
    rows = df.to_dict("records")

    if a.verify:
        msgs = build_messages_vconf(rows[0])
        print("=== SYSTEM ===\n" + msgs[0]["content"])
        print("\n=== USER (truncated to 1200 chars) ===\n" + msgs[1]["content"][:1200])
        print(f"\n=== reasoning_effort={a.effort} max_completion_tokens={a.maxc} "
              f"prompt_version={PROMPT_VERSION} ===")
        return

    done = done_qkeys(a.out)
    todo = [r for r in rows if r["qkey"] not in done]
    if a.dry_run:
        todo = todo[:a.dry_run]
    est = len(todo) * (EST_TOK * IN_PRICE + 40 * OUT_PRICE)
    print(f"[gpt-5.4] {len(todo)} to run (pool {len(rows)}, done {len(done)})  est ${est:.2f}", flush=True)
    if not todo:
        return
    client = OpenAI(); lim = RateLimiter(a.rpm, a.tpm); budget = Budget(a.max_calls)
    fh = open(a.out, "a"); t0 = time.time(); n = 0
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(one, client, r, lim, budget, a.effort, a.maxc): r for r in todo}
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as e:
                print(f"  [fail] {futs[fu]['qkey'][:16]}: {str(e)[:90]}", flush=True); continue
            with _wlock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            n += 1
            if n % 250 == 0:
                el = time.time() - t0
                print(f"[gpt-5.4] {n}/{len(todo)}  {el:.0f}s  {60*n/el:.0f} req/min  "
                      f"spend ${_stats['spend']:.2f}  eta {el/n*(len(todo)-n)/60:.1f}min", flush=True)
    fh.close()
    print(f"\n[gpt-5.4] DONE {n}/{len(todo)} in {(time.time()-t0)/60:.1f} min  "
          f"spend ${_stats['spend']:.2f}  unparsed vconf: {_stats['unparsed']}  -> {a.out}")

if __name__ == "__main__":
    main()
