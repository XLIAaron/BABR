#!/usr/bin/env python
"""
Frozen HotpotQA prompt and answer extraction (prompt_version = "hotpot_v1"). It is the single
source of truth for the prompt, imported by both the local-tier generator and the GPT generator
so that the query every tier sees is byte-identical.
"""
import re

PROMPT_VERSION = "hotpot_v1"

# Properties of this prompt that downstream code depends on:
#   * Distractor setting: all 10 context paragraphs (2 gold + 8 distractor) are shown, in dataset
#     order. This is the standard HotpotQA-distractor reading task, and having to find the answer
#     among the distractors is the difficulty signal the router keys on.
#   * The short-answer instruction asks for a single entity, phrase, date or number, or exactly
#     'yes' / 'no' for boolean-comparison questions. This matches how the official EM/F1 evaluator
#     scores: short spans, with yes/no special-cased.
#   * Local tiers use a plain "Answer:" completion (free-form greedy generation). Their confidence
#     is the answer-span token logprobs captured by the generator.
#   * The GPT tier uses a verbalized "Answer: <ans>\nConfidence: <0-100>". That verbalized
#     confidence is isotonic-calibrated downstream.

SHORT_RULE = ("Answer with a SHORT answer only -- a single entity, name, phrase, date, or number, "
              "taken from the context when possible. For yes/no questions answer exactly 'yes' or "
              "'no'. Do not explain, do not add a sentence.")

# local tiers: free-form short answer
HOTPOT_SYS = ("You are an expert at answering questions using the given context passages. "
              "Read the context and answer the question. " + SHORT_RULE)

# GPT tier: short answer + verbalized confidence (mirrors the MMLU vconf path)
HOTPOT_SYS_VCONF = (
    "You are an expert at answering questions using the given context passages. Read the context and "
    "answer the question. " + SHORT_RULE + "\nThen state your confidence that your answer is correct "
    "as an integer from 0 to 100. Respond in EXACTLY this format and nothing else:\n"
    "Answer: <your short answer>\nConfidence: <0-100>")


def format_context(context):
    """HF hotpot_qa distractor context = {'title': [10], 'sentences': [[..],..]} -> one string."""
    titles = list(context["title"]); sents = list(context["sentences"])
    blocks = []
    for t, ss in zip(titles, sents):
        para = " ".join(str(s) for s in ss).strip()
        blocks.append(f"{t}: {para}")
    return "\n".join(blocks)


def user_content(row):
    """The user-turn text (identical across tiers)."""
    return f"Context:\n{format_context(row['context'])}\n\nQuestion: {row['question']}\nAnswer:"


def build_messages(row):
    """Local-tier chat messages (free-form)."""
    return [{"role": "system", "content": HOTPOT_SYS},
            {"role": "user", "content": user_content(row)}]


def build_messages_vconf(row):
    """GPT-tier chat messages (verbalized confidence)."""
    return [{"role": "system", "content": HOTPOT_SYS_VCONF},
            {"role": "user", "content": user_content(row)}]


def extract_answer(raw):
    """Take the text after the first "Answer:" if the model echoes the tag, else the whole
    continuation; then the first non-empty line, stripped."""
    if raw is None:
        return ""
    txt = str(raw).strip()
    m = re.search(r"(?i)answer\s*:\s*(.*)", txt)
    if m:
        txt = m.group(1).strip()
    # first non-empty line
    for line in txt.splitlines():
        line = line.strip()
        if line:
            return line
    return txt.strip()


def parse_answer_vconf(raw):
    """Parse 'Answer: X\\nConfidence: N' -> (answer_str, conf_float_in_[0,1] or None)."""
    if raw is None:
        return "", None
    txt = str(raw)
    ans = extract_answer(txt)
    cm = re.search(r"(?i)confidence\s*:\s*([0-9]+(?:\.[0-9]+)?)", txt)
    conf = None
    if cm:
        try:
            v = float(cm.group(1))
            conf = max(0.0, min(1.0, v / 100.0))
        except ValueError:
            conf = None
    return ans, conf
