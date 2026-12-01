"""Shared MMLU helpers. Loads a fixed, reproducible sample of MMLU multiple-choice
questions and provides the prompt format used by both the base (local LLaMA) and the
guide (GPT-5.4 API) sides, so both see exactly the same question text.
"""
import hashlib
import json

LETTERS = ["A", "B", "C", "D"]

PREAMBLE = (
    "The following is a multiple choice question. "
    "Respond with only the single letter (A, B, C, or D) of the correct answer."
)


def load_mmlu_sample(n=100, seed=0, split="test"):
    """Return a list of dicts: {idx, subject, question, choices, answer_idx}.

    A fixed (n, seed) pair yields an identical sample on every machine, so the base
    run and the guide run operate on the same questions even when they execute on
    different hosts.
    """
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split=split)
    # deterministic shuffle + take first n
    ds = ds.shuffle(seed=seed).select(range(n))
    items = []
    for i, row in enumerate(ds):
        items.append(
            {
                "idx": i,
                "subject": row["subject"],
                "question": row["question"],
                "choices": row["choices"],       # list[str], length 4
                "answer_idx": int(row["answer"]),  # 0..3
            }
        )
    return items


def format_question(item):
    """The exact user-facing question block, shared by base and guide."""
    lines = [f"Question: {item['question']}"]
    for letter, choice in zip(LETTERS, item["choices"]):
        lines.append(f"{letter}. {choice}")
    lines.append("Answer:")
    return "\n".join(lines)


def question_key(item):
    """Stable cache key over the semantic content of a question."""
    payload = json.dumps(
        {"q": item["question"], "c": item["choices"]},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def parse_letter(text):
    """Extract the first A/B/C/D letter from free-form model text; None if absent."""
    if not text:
        return None
    for ch in text.strip():
        up = ch.upper()
        if up in LETTERS:
            return up
    return None
