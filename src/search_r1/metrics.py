"""Standard HotpotQA / 2WikiMultihopQA evaluation and reward metrics."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, Sequence

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def normalize_answer(text: str) -> str:
    """Normalize QA answer string using standard SQuAD / HotpotQA rules."""
    if not text:
        return ""
    lowered = text.lower()
    no_punct = lowered.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return _WHITESPACE_RE.sub(" ", no_articles).strip()


def normalize_title(title: str) -> str:
    """Normalize Wikipedia article title for case/whitespace-insensitive matching."""
    if not title:
        return ""
    return _WHITESPACE_RE.sub(" ", title.strip().lower())


def exact_match_score(prediction: str, ground_truth: str | Sequence[str]) -> float:
    """Return 1.0 if normalized prediction matches any normalized ground truth."""
    pred_norm = normalize_answer(prediction)
    gts = [ground_truth] if isinstance(ground_truth, str) else list(ground_truth)
    for gt in gts:
        if pred_norm == normalize_answer(gt):
            return 1.0
    return 0.0


def _single_f1(prediction: str, ground_truth: str) -> float:
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)

    # HotpotQA official rule: yes/no/noanswer must match strictly
    special = {"yes", "no", "noanswer"}
    if (norm_pred in special or norm_gt in special) and norm_pred != norm_gt:
        return 0.0

    pred_tokens = norm_pred.split()
    gt_tokens = norm_gt.split()
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def f1_score(prediction: str, ground_truth: str | Sequence[str]) -> float:
    """Return max token-level F1 against one or more ground-truth answers."""
    gts = [ground_truth] if isinstance(ground_truth, str) else list(ground_truth)
    if not gts:
        return 0.0
    return max(_single_f1(prediction, gt) for gt in gts)


def length_capped_f1(
    prediction: str,
    ground_truth: str | Sequence[str],
    max_words: int = 15,
) -> float:
    """Compute F1 with linear decay penalty for verbose answers (anti-F1-hacking).

    Answers up to `max_words` tokens receive full F1; answers between `max_words`
    and `2 * max_words` decay linearly to 0.0.
    """
    raw_f1 = f1_score(prediction, ground_truth)
    if raw_f1 <= 0.0:
        return 0.0
    n_words = len(normalize_answer(prediction).split())
    if n_words <= max_words:
        return raw_f1
    if n_words >= 2 * max_words:
        return 0.0
    decay = 1.0 - (n_words - max_words) / float(max_words)
    return raw_f1 * max(0.0, decay)


def extract_answer_text(text: str) -> str | None:
    """Extract the final `<answer>...</answer>` content if present."""
    matches = _ANSWER_TAG_RE.findall(text or "")
    if not matches:
        return None
    return matches[-1].strip()


def evidence_recall_metrics(
    retrieved_titles: Iterable[str],
    gold_titles: Sequence[str],
) -> dict[str, float]:
    """Compute trajectory-level evidence recall against gold supporting titles.

    Returns:
      - hit: 1.0 if at least one unique gold title was retrieved
      - all_covered: 1.0 if every unique gold title was retrieved
      - recall: fraction of unique gold titles retrieved
    """
    gold_set = {normalize_title(t) for t in gold_titles if normalize_title(t)}
    if not gold_set:
        return {"hit": 0.0, "all_covered": 0.0, "recall": 0.0}
    ret_set = {normalize_title(t) for t in retrieved_titles if normalize_title(t)}
    matched = len(gold_set & ret_set)
    return {
        "hit": 1.0 if matched > 0 else 0.0,
        "all_covered": 1.0 if matched == len(gold_set) else 0.0,
        "recall": matched / float(len(gold_set)),
    }
