"""Run a local base model over a fixed MMLU sample on a GPU and cache one JSONL row per question.

Each row carries the predicted letter, correctness, the softmax-over-choices confidence and the
per-option probabilities.
"""
import argparse
import json
import math
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mmlu_common import LETTERS, PREAMBLE, format_question, load_mmlu_sample, question_key

# Example invocation:
#     python run_base.py \
#         --model <Llama-3.2-3B-Instruct-path> \
#         --n 100 --seed 0

# Prefill the assistant turn so the very next token IS the answer letter.
ANCHOR = "The correct answer is ("


def letter_token_ids(tok):
    """Map each of A/B/C/D to the set of single-token ids that render to it
    (bare and space-prefixed), so we can read the answer logit robustly."""
    cand = {}
    for L in LETTERS:
        ids = set()
        for form in (L, " " + L):
            toks = tok.encode(form, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(toks[0])
        if not ids:
            raise RuntimeError(f"No single-token id for letter {L!r}; tokenizer mismatch.")
        cand[L] = sorted(ids)
    return cand


def _logits_at_end(model, tok, item, device, anchor):
    """Forward the templated prompt (optionally + anchor prefill); return last-pos logits."""
    messages = [
        {"role": "system", "content": PREAMBLE},
        {"role": "user", "content": format_question(item)},
    ]
    # enable_thinking=False keeps Qwen3-style templates from injecting a <think>
    # block before our anchored prefill; harmlessly ignored by other tokenizers.
    kw = dict(add_generation_prompt=True, return_tensors="pt", return_dict=True)
    try:
        enc = tok.apply_chat_template(messages, enable_thinking=False, **kw)
    except TypeError:
        enc = tok.apply_chat_template(messages, **kw)
    ids = enc["input_ids"]
    if anchor:
        prefill = tok.encode(anchor, add_special_tokens=False, return_tensors="pt")
        ids = torch.cat([ids, prefill], dim=1)
    ids = ids.to(device)
    return model(input_ids=ids).logits[0, -1, :]


def _slot_probs(model, tok, cand, item, device, anchor):
    """Softmax over the 4 letter-SLOTS (A/B/C/D positions) for one option ordering."""
    logits = _logits_at_end(model, tok, item, device, anchor)
    slot_lg = {L: max(float(logits[i]) for i in cand[L]) for L in LETTERS}
    mx = max(slot_lg.values())
    ex = {L: math.exp(slot_lg[L] - mx) for L in LETTERS}
    Z = sum(ex.values())
    return {L: ex[L] / Z for L in LETTERS}


@torch.no_grad()
def answer_probs(model, tok, cand, item, device, anchor=ANCHOR, rotations=4):
    """Probability per ORIGINAL option, cyclic-permutation debiased.

    Rotate the 4 options through all letter slots; map each slot's prob back to
    the option's original identity and average. rotations=1 -> plain single ordering.
    Returns (probs_by_letter, pred_letter, confidence).
    """
    K = len(item["choices"])                       # 4 for MMLU
    orig = item["choices"]
    acc = [0.0] * K
    for r in range(rotations):
        rotated = [orig[(i + r) % K] for i in range(K)]   # slot i shows option (i+r)%K
        titem = {"question": item["question"], "choices": rotated}
        slot_prob = _slot_probs(model, tok, cand, titem, device, anchor)
        for j in range(K):                          # option j sits in slot (j-r)%K
            acc[j] += slot_prob[LETTERS[(j - r) % K]]
    probs = {LETTERS[j]: acc[j] / rotations for j in range(K)}  # sums to 1
    pred = max(probs, key=probs.get)
    return probs, pred, probs[pred]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(__file__), "..", "results", "base_results.jsonl"),
    )
    ap.add_argument("--rotations", type=int, default=4,
                    help="cyclic option rotations for debiasing (4=full debias, 1=single ordering)")
    ap.add_argument("--load-4bit", action="store_true",
                    help="4-bit (nf4) quantization + device_map=auto, for big tiers (e.g. 70B) across GPUs")
    ap.add_argument("--compare", action="store_true",
                    help="also compute single-ordering (rotations=1) prediction for contrast")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[base] device={device} model={args.model} 4bit={args.load_4bit}")
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=qcfg, device_map="auto").eval()
        device = model.get_input_embeddings().weight.device   # inputs -> embedding shard's device
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map=device).eval()
    cand = letter_token_ids(tok)

    items = load_mmlu_sample(n=args.n, seed=args.seed)
    print(f"[base] loaded {len(items)} MMLU questions (seed={args.seed})")

    from collections import Counter
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n_correct = n_wrong = 0
    pred_counter = Counter()
    single_correct = 0
    single_counter = Counter()
    with open(out_path, "w") as f:
        for item in items:
            probs, pred_letter, conf = answer_probs(          # cyclic-permutation debiased
                model, tok, cand, item, device, rotations=args.rotations)
            correct = LETTERS.index(pred_letter) == item["answer_idx"]
            n_correct += correct
            n_wrong += not correct
            pred_counter[pred_letter] += 1
            rec = {
                "idx": item["idx"],
                "qkey": question_key(item),
                "subject": item["subject"],
                "question": item["question"],
                "choices": item["choices"],
                "answer_idx": item["answer_idx"],
                "answer_letter": LETTERS[item["answer_idx"]],
                "pred_letter": pred_letter,
                "correct": bool(correct),
                "confidence": conf,                     # max_option p(option), debiased
                "choice_probs": probs,                  # per ORIGINAL option, not per letter slot
                "rotations": args.rotations,
            }
            if args.compare:                            # single-ordering (rotations=1) for contrast
                _, s_pred, _ = answer_probs(model, tok, cand, item, device, rotations=1)
                single_correct += LETTERS.index(s_pred) == item["answer_idx"]
                single_counter[s_pred] += 1
                rec["single_pred_letter"] = s_pred
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    acc = n_correct / len(items)
    print(f"[base] DEBIASED (rot={args.rotations}) accuracy = {n_correct}/{len(items)} = {acc:.3f}")
    print(f"[base] DEBIASED pred dist = {dict(pred_counter)}")
    print(f"[base] base-WRONG = {n_wrong}  (these feed the guide step)")
    if args.compare:
        print(f"[base] single-order accuracy = {single_correct}/{len(items)} = {single_correct/len(items):.3f}")
        print(f"[base] single-order pred dist = {dict(single_counter)}")
    print(f"[base] gold dist = {dict(Counter(LETTERS[i['answer_idx']] for i in items))}")
    print(f"[base] wrote {out_path}")


if __name__ == "__main__":
    main()
