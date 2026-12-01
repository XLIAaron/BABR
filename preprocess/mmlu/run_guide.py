"""Ask the guide model (GPT-5.4, via the API) the questions the base model got wrong.

Reads a base run's JSONL, sends the identical question text to the guide, and reports the fraction
of base-wrong questions the guide answers correctly.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

from mmlu_common import LETTERS, PREAMBLE, format_question, parse_letter

# Stdlib only, so this runs under any Python, no extra packages on the API-side host.
# Responses are cached per question key, so re-running never re-pays for a question.
IN_PRICE = 2.50 / 1_000_000     # $/input token
OUT_PRICE = 15.00 / 1_000_000   # $/output token
API_URL = "https://api.openai.com/v1/chat/completions"


def load_key(path=None):
    # file may wrap the key in quotes / whitespace -> strip them
    if path and os.path.exists(path):
        k = open(path).read().strip().strip('"').strip("'").strip()
        if k:
            return k
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"].strip()
    raise RuntimeError("No API key: pass --key-file or set OPENAI_API_KEY")


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line:
                r = json.loads(line)
                cache[r["qkey"]] = r
    return cache


def call_guide(key, model, item, effort, max_tok):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": PREAMBLE},
            {"role": "user", "content": format_question(item)},
        ],
        "reasoning_effort": effort,
        "max_completion_tokens": max_tok,
    }
    for attempt in range(6):
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            API_URL, data=data,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")
            if e.code == 400 and "reasoning_effort" in msg and "reasoning_effort" in body:
                body.pop("reasoning_effort")  # model rejects the param -> retry without
                continue
            if e.code in (429, 500, 502, 503):
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
    raise RuntimeError("guide call failed after retries")


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(here, "..", "results", "base_results.jsonl"))
    ap.add_argument("--cache", default=os.path.join(here, "..", "cache", "guide_cache.jsonl"))
    ap.add_argument("--out", default=os.path.join(here, "..", "results", "preflight_verdict.json"))
    ap.add_argument("--key-file", default=None)
    ap.add_argument("--model", default="gpt-5.4")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tok", type=int, default=2048)
    args = ap.parse_args()

    key = load_key(args.key_file)
    base = [json.loads(l) for l in open(os.path.abspath(args.base)) if l.strip()]
    wrong = [b for b in base if not b["correct"]]
    print(f"[guide] base: {len(base)} Qs, base-wrong: {len(wrong)}")
    if not wrong:
        print("[guide] base got everything right -> no informative gap to test.")
        return

    cache_path = os.path.abspath(args.cache)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    cache = load_cache(cache_path)
    cf = open(cache_path, "a")

    spend = 0.0
    tok_in = tok_out = 0
    rescued = 0
    rows = []
    for i, b in enumerate(wrong):
        item = {"question": b["question"], "choices": b["choices"]}
        if b["qkey"] in cache:
            c = cache[b["qkey"]]
            src = "cache"
        else:
            resp = call_guide(key, args.model, item, args.effort, args.max_tok)
            content = resp["choices"][0]["message"]["content"]
            usage = resp.get("usage", {})
            ui, uo = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            tok_in += ui
            tok_out += uo
            spend += ui * IN_PRICE + uo * OUT_PRICE
            c = {"qkey": b["qkey"], "letter": parse_letter(content), "raw": content,
                 "prompt_tokens": ui, "completion_tokens": uo}
            cf.write(json.dumps(c, ensure_ascii=False) + "\n")
            cf.flush()
            src = "api"
        guide_correct = c["letter"] == b["answer_letter"]
        rescued += bool(guide_correct)
        rows.append({"qkey": b["qkey"], "subject": b["subject"],
                     "answer": b["answer_letter"], "guide": c["letter"],
                     "guide_correct": bool(guide_correct), "src": src})
        print(f"  [{i+1}/{len(wrong)}] {src:5s} ans={b['answer_letter']} "
              f"guide={c['letter']} {'OK' if guide_correct else 'x'}  "
              f"spend=${spend:.4f}")

    cf.close()
    # Pass condition: the guide answers at least 50% of the base-wrong questions correctly.
    frac = rescued / len(wrong)
    verdict = "PASS" if frac >= 0.50 else "FAIL"
    result = {
        "model_guide": args.model,
        "n_base": len(base),
        "base_accuracy": sum(b["correct"] for b in base) / len(base),
        "n_base_wrong": len(wrong),
        "n_guide_rescued": rescued,
        "rescue_fraction": frac,
        "pass_threshold": 0.50,
        "verdict": verdict,
        "api_spend_usd": round(spend, 4),
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "rows": rows,
    }
    with open(os.path.abspath(args.out), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n===== GUIDE RESCUE VERDICT =====")
    print(f"base accuracy      : {result['base_accuracy']:.3f}")
    print(f"base-wrong         : {len(wrong)}")
    print(f"guide rescued      : {rescued}  ({frac:.1%})")
    print(f"threshold          : >= 50%")
    print(f"VERDICT            : {verdict}")
    print(f"API spend (this run): ${spend:.4f}  (in {tok_in} tok, out {tok_out} tok)")
    print(f"wrote {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
