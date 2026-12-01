#!/usr/bin/env python
"""HotpotQA answer scoring: a byte-match of the answer-scoring half of the
official hotpot_evaluate_v1.py, plus thin helpers that return clean 0/1 and
float labels for the routing pipeline.
"""
import re
import string
from collections import Counter

# ============================================================================
# BEGIN VERBATIM COPY of hotpot_evaluate_v1.py answer-scoring functions.
#
# `normalize_answer`, `f1_score` and `exact_match_score` are copied
# character-for-character from the reference `hotpot_evaluate_v1.py`
# (https://github.com/hotpotqa/hotpot).  The supporting-facts and joint metrics
# are not reproduced, because the routing pipeline only scores the committed
# ANSWER string.
# ============================================================================


def normalize_answer(s):

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))


# ============================================================================
# END VERBATIM COPY.  Clean helpers for the routing pipeline follow.
#
#   em(pred, gold)    -> int in {0,1}    exact match, the PRIMARY metric
#   f1(pred, gold)    -> float in [0,1]  token-overlap F1, the SECONDARY metric
#   wrong(pred, gold) -> int in {0,1}    W = 1 - em, the wrongness label
#
# EM is primary and F1 secondary, so W = 1 - em, mirroring the MMLU pipeline
# where wrong = 1 - correct.  The helpers coerce the official bool to int so
# downstream numpy and DP code sees a clean 0/1.  They also coerce inputs with
# str() before the official normalizer sees them.
# ============================================================================


def em(pred, gold):
    """Exact-match, 0/1 (PRIMARY HotpotQA metric)."""
    return int(exact_match_score(str(pred), str(gold)))


def f1(pred, gold):
    """Token-overlap F1, float in [0,1] (SECONDARY metric).

    Returns only the f1 component of the official (f1, precision, recall) triple.
    """
    return float(f1_score(str(pred), str(gold))[0])


def wrong(pred, gold):
    """Committed-answer wrongness label W = 1 - em, 0/1 (fed to the routing DP)."""
    return 1 - em(pred, gold)
