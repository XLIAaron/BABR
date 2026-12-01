"""Collect the gpt-5.4 answer letter plus its verbalized confidence (0-100) over an MMLU sample.

The terminal tier exposes no logits, so its uncertainty signal has to be self-reported; results are
cached per question key and incremental spend is reported.
"""
import argparse
import json
import os
import re

from mmlu_common import LETTERS, format_question, load_mmlu_sample, question_key
from run_guide import IN_PRICE, OUT_PRICE, call_guide, load_key

VCONF_SYS = ("You are answering a multiple-choice question. Think, then report your final "
             "answer and how confident you are that it is correct. Respond with EXACTLY two "
             "lines and nothing else:\nAnswer: <one of A,B,C,D>\nConfidence: <integer 0-100>")


def parse_vconf(text):
    """Return (letter, confidence) from a two-line reply, either element None if unreadable.

    The confidence is rescaled from the elicited 0-100 integer to [0, 1], clipped to that range.
    When the two-line format is absent, the letter falls back to the first A/B/C/D character in
    the text and the confidence to the last integer in it.
    """
    if not text:
        return None, None
    let = None
    m = re.search(r"Answer:\s*([ABCD])", text, re.I)
    if m:
        let = m.group(1).upper()
    else:
        for ch in text:
            if ch.upper() in LETTERS:
                let = ch.upper(); break
    conf = None
    m = re.search(r"Confidence:\s*(\d{1,3})", text, re.I)
    if m:
        conf = max(0, min(100, int(m.group(1))))
    else:
        nums = re.findall(r"\b(\d{1,3})\b", text)
        if nums:
            conf = max(0, min(100, int(nums[-1])))
    return let, (conf / 100.0 if conf is not None else None)


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=os.path.join(here, "..", "cache", "guide_vconf_cache.jsonl"))
    ap.add_argument("--out", default=os.path.join(here, "..", "results", "guide_vconf_400.jsonl"))
    ap.add_argument("--key-file", default=None)
    ap.add_argument("--model", default="gpt-5.4")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tok", type=int, default=2048)
    args = ap.parse_args()

    key = load_key(args.key_file)
    items = load_mmlu_sample(n=args.n, seed=args.seed)
    cache_path = os.path.abspath(args.cache)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    cache = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            if line.strip():
                r = json.loads(line); cache[r["qkey"]] = r
    cf = open(cache_path, "a")

    spend = tin = tout = n_api = n_cache = n_parsed = 0
    with open(os.path.abspath(args.out), "w") as f:
        for i, item in enumerate(items):
            qk = question_key(item)
            gold = LETTERS[item["answer_idx"]]
            if qk in cache:
                c = cache[qk]; n_cache += 1
            else:
                body_item = {"question": item["question"], "choices": item["choices"]}
                resp = _call_vconf(key, args.model, body_item, args.effort, args.max_tok)
                content = resp["choices"][0]["message"]["content"]
                u = resp.get("usage", {})
                ui, uo = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
                tin += ui; tout += uo; spend += ui * IN_PRICE + uo * OUT_PRICE
                let, vc = parse_vconf(content)
                c = {"qkey": qk, "letter": let, "vconf": vc, "raw": content}
                cf.write(json.dumps(c, ensure_ascii=False) + "\n"); cf.flush()
                cache[qk] = c; n_api += 1
            n_parsed += int(c["vconf"] is not None)
            f.write(json.dumps({"idx": item["idx"], "qkey": qk, "answer_letter": gold,
                                "guide_letter": c["letter"], "vconf": c["vconf"],
                                "guide_correct": bool(c["letter"] == gold)},
                               ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(items)} api={n_api} cache={n_cache} "
                      f"parsed_conf={n_parsed} spend=${spend:.4f}")
    cf.close()
    print(f"[vconf] n={len(items)} conf_parsed={n_parsed}/{len(items)} "
          f"api={n_api} cache={n_cache} spend=${spend:.4f} (in {tin}, out {tout})")
    print(f"[vconf] wrote {os.path.abspath(args.out)}")


def _call_vconf(key, model, item, effort, max_tok):
    import urllib.request
    body = {"model": model, "messages": [
        {"role": "system", "content": VCONF_SYS},
        {"role": "user", "content": format_question(item)}],
        "reasoning_effort": effort, "max_completion_tokens": max_tok}
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            import time
            msg = e.read().decode("utf-8", "replace")
            if e.code == 400 and "reasoning_effort" in body:
                body.pop("reasoning_effort"); continue
            if e.code in (429, 500, 502, 503):
                time.sleep(2 ** attempt); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
    raise RuntimeError("vconf call failed")


if __name__ == "__main__":
    import urllib.error
    main()
