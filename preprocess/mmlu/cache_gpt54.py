#!/usr/bin/env python
"""
Extend the GPT-5.4 cache (reasoning mode, verbalized confidence) from 2,000 to 14,042 questions.
One JSONL row is appended per question, so a run is resumable and never re-pays for a question.
"""
import os, sys, json, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmlu_common import LETTERS, format_question, load_mmlu_sample, question_key
from run_vconf import VCONF_SYS, parse_vconf
from ratelimit import RateLimiter, with_retry, Budget

OUT = os.path.join(HERE, "out")
ORIG = os.path.join(DATA, "pool"/guide_vconf_400.jsonl)   # holds 2000 rows
N_TARGET, SEED = 14042, 0
EST_TOK = 139 + 55                                            # measured in/out per query
IN_PRICE, OUT_PRICE = 2.50 / 1e6, 15.00 / 1e6                 # $/token, list price

_wlock = threading.Lock()
_stats = {"api": 0, "spend": 0.0, "unparsed": 0}

def build_messages(item):
    return [{"role": "system", "content": VCONF_SYS},
            {"role": "user", "content": format_question(item)}]

def done_qkeys(out_path):
    """Union of the qkeys already in the output file and in the original 2k cache."""
    d = set()
    for p in (ORIG, out_path):
        if os.path.exists(p):
            n = 0
            for line in open(p):
                try:
                    d.add(json.loads(line)["qkey"]); n += 1
                except Exception:
                    pass
            print(f"  [done-set] {os.path.basename(p):26s} {n:6d} rows", flush=True)
    return d

def one(client, item, lim, budget, effort, maxc):
    budget.take()
    lim.acquire(EST_TOK)
    r = with_retry(lambda: client.chat.completions.create(
        model="gpt-5.4", messages=build_messages(item),
        reasoning_effort=effort, max_completion_tokens=maxc))
    txt = r.choices[0].message.content or ""
    let, vc = parse_vconf(txt)
    u = r.usage
    gold = LETTERS[item["answer_idx"]]
    with _wlock:
        _stats["api"] += 1
        _stats["spend"] += u.prompt_tokens * IN_PRICE + u.completion_tokens * OUT_PRICE
        _stats["unparsed"] += int(vc is None)
    # EXACT schema of guide_vconf_400.jsonl, plus raw text (kept for auditability)
    return {"idx": item["idx"], "qkey": question_key(item), "answer_letter": gold,
            "guide_letter": let, "vconf": vc, "guide_correct": bool(let == gold), "raw": txt}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=48)
    # gpt-5.4 allows 2,000,000 TPM and 5,000 RPM, so RPM is the binding limit. The defaults sit at
    # 80% of each cap.
    ap.add_argument("--rpm", type=int, default=4000)          # 80% of the 5,000 RPM cap
    ap.add_argument("--tpm", type=int, default=1_600_000)     # 80% of the 2M TPM cap
    ap.add_argument("--effort", default="low")
    ap.add_argument("--maxc", type=int, default=2048)
    ap.add_argument("--max-calls", type=int, default=15000)   # cost fuse
    ap.add_argument("--out", default=os.path.join(OUT, "gpt54_vconf_14k.jsonl"))
    ap.add_argument("--verify", action="store_true", help="print the exact prompt and exit")
    ap.add_argument("--dry-run", type=int, default=0, help="run only N questions")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if a.verify:
        it = load_mmlu_sample(n=1, seed=SEED)[0]
        print("=== SYSTEM (VCONF_SYS, imported verbatim from run_vconf.py) ===")
        print(VCONF_SYS)
        print("\n=== USER (format_question, imported verbatim from mmlu_common) ===")
        print(format_question(it))
        print(f"\n=== reasoning_effort={a.effort}  max_completion_tokens={a.maxc} ===")
        print("\nThis is byte-identical to what produced guide_vconf_400.jsonl.")
        return

    done = done_qkeys(a.out)
    items = load_mmlu_sample(n=N_TARGET, seed=SEED)
    # dedup: MMLU has 105 duplicated questions -> 14,042 rows, 13,937 unique qkeys.
    todo, seen = [], set()
    for it in items:
        qk = question_key(it)
        if qk in done or qk in seen:
            continue
        seen.add(qk); todo.append(it)
    if a.dry_run:
        todo = todo[:a.dry_run]
    est = len(todo) * EST_TOK * 0 + len(todo) * (139 * IN_PRICE + 55 * OUT_PRICE)
    print(f"[gpt-5.4] {len(todo)} to run (pool {len(items)}, done {len(done)})")
    print(f"[gpt-5.4] concurrency={a.concurrency}  limiter={a.rpm} RPM / {a.tpm:,} TPM  "
          f"fuse={a.max_calls} calls")
    print(f"[gpt-5.4] estimated spend ${est:.2f}\n", flush=True)
    if not todo:
        return

    client = OpenAI()
    lim = RateLimiter(a.rpm, a.tpm)
    budget = Budget(a.max_calls)
    fh = open(a.out, "a")
    t0 = time.time(); n = 0
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(one, client, it, lim, budget, a.effort, a.maxc): it for it in todo}
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as e:
                print(f"  [fail] {question_key(futs[fu])[:16]}: {str(e)[:90]}", flush=True)
                continue
            with _wlock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            n += 1
            if n % 250 == 0:
                el = time.time() - t0
                print(f"[gpt-5.4] {n}/{len(todo)}  {el:.0f}s  {60*n/el:.0f} req/min  "
                      f"spend ${_stats['spend']:.2f}  eta {el/n*(len(todo)-n)/60:.1f}min", flush=True)
    fh.close()
    print(f"\n[gpt-5.4] DONE {n}/{len(todo)} in {(time.time()-t0)/60:.1f} min")
    print(f"[gpt-5.4] spend ${_stats['spend']:.2f}   unparsed vconf: {_stats['unparsed']}")
    print(f"[gpt-5.4] -> {a.out}")

if __name__ == "__main__":
    main()
