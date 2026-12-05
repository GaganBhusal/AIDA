"""AIDA 2026 NSL Dual-Task Challenge -- official Kaggle custom metric.

Upload this single file at **Host > Evaluation Metric > Custom Python Metric**.

Kaggle calls exactly one entry point::

    score(solution, submission, row_id_column_name) -> float

It satisfies the requirements Kaggle documents for custom metrics:

* a single entry point accepting ``(solution, submission, row_id_column_name)``;
* every argument and the return value carry a type annotation;
* competitor-facing failures raise :class:`ParticipantVisibleError`, so the
  message is shown to the participant instead of a generic scoring error;
* no network access, no filesystem access, no randomness -- deterministic and
  far inside the 30-minute scoring budget (pure Python over a few thousand
  rows).

``from __future__ import annotations`` is deliberately absent from this file.
It would turn every annotation into a plain string, and Kaggle checks that the
entry point's arguments and return value really are annotated.

Leaderboard score, from ``docs/overall-metrics-evaluation.md``::

    S_final = 0.50 * S_T1 + 0.50 * S_T2
    S_T1    = 0.40 * BLEU-4 + 0.30 * ROUGE-L + 0.30 * ChrF++
    S_T2    = 0.40 * Accuracy + 0.60 * Macro F1

The component implementations are behaviour-identical to the repository's local
scorer (``metrics/bleu4.py``, ``metrics/rouge_l.py``, ``metrics/chrf.py``,
``metrics/common.py``, ``metrics/recognition_score.py``,
``metrics/overall_score.py``). They are inlined because Kaggle uploads this as
one standalone file that cannot import from the repository. If you ever change
the local scorer, change it here too -- otherwise participants validate against
one formula and are ranked by another.

Run this file directly to check a submission before launch (pasting it into a
Kaggle notebook only defines ``score``; the command-line entry point is skipped)::

    python metric.py solution.csv submission.csv
"""

import argparse
import math
import re
import sys
import unicodedata
from collections import Counter
from typing import Optional

import pandas as pd


class ParticipantVisibleError(Exception):
    """Raised for submission problems the competitor can see and fix.

    Kaggle displays this message to the participant. Use it only for faults the
    participant controls -- never for organizer-side misconfiguration.
    """


# ── Official weights (docs/overall-metrics-evaluation.md) ────────────────────
T1_WEIGHTS: dict[str, float] = {"bleu4": 0.40, "rouge_l": 0.30, "chrf++": 0.30}
T2_ACCURACY_WEIGHT: float = 0.40
T2_MACRO_F1_WEIGHT: float = 0.60
T1_TASK_WEIGHT: float = 0.50
T2_TASK_WEIGHT: float = 0.50

TASK_TYPES: tuple[str, ...] = ("translation", "recognition")
REQUIRED_COLUMNS: tuple[str, ...] = ("task_type", "prediction")
DEFAULT_ROW_ID_COLUMN: str = "sequence_id"

#: Set to ``True`` to reject Task-2 labels outside the published vocabulary
#: instead of scoring them as ordinary wrong predictions. Left ``False`` on
#: purpose: a single unknown label would otherwise void an entire submission,
#: and macro F1 already penalises it. See docs/kaggle-competition-setup.md.
REJECT_UNKNOWN_LABELS: bool = False


# ── Text normalisation (metrics/common.py) ───────────────────────────────────
def _normalize_text(value: str) -> str:
    """NFC-normalise, collapse whitespace, strip. Never lowercases."""
    if not isinstance(value, str):
        raise ValueError("prediction/reference must be a string")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip()


def _words(value: str) -> list[str]:
    normalized = _normalize_text(value)
    return normalized.split(" ") if normalized else []


def _ngrams(items: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(items[i:i + n]) for i in range(len(items) - n + 1))


# ── Task 1: corpus BLEU-4 (metrics/bleu4.py) ─────────────────────────────────
def _corpus_bleu4(predictions: list[str], references: list[str]) -> float:
    """Corpus-level BLEU-4, equal 1-4 gram weights, brevity penalty, no smoothing.

    Returns ``0.0`` when any n-gram order has no candidate n-grams or no matches.
    That is the published behaviour: it means a corpus whose references are all
    shorter than four tokens scores BLEU-4 = 0 even for a perfect submission.
    """
    if len(predictions) != len(references) or not predictions:
        raise ValueError("prediction/reference lengths must match and be non-empty")
    matches = [0] * 4
    totals = [0] * 4
    pred_len = ref_len = 0
    for prediction, reference in zip(predictions, references):
        p, r = _words(prediction), _words(reference)
        pred_len += len(p)
        ref_len += len(r)
        for n in range(1, 5):
            pc, rc = _ngrams(p, n), _ngrams(r, n)
            matches[n - 1] += sum((pc & rc).values())
            totals[n - 1] += sum(pc.values())
    if any(not total or not match for total, match in zip(totals, matches)):
        return 0.0
    precision = [match / total for match, total in zip(matches, totals)]
    bp = 1.0 if pred_len > ref_len else math.exp(1 - ref_len / pred_len) if pred_len else 0.0
    return bp * math.exp(sum(math.log(p) for p in precision) / 4)


# ── Task 1: ROUGE-L (metrics/rouge_l.py) ─────────────────────────────────────
def _rouge_l(prediction: str, reference: str) -> float:
    """Word-level LCS F1 (beta = 1). Zero when there is no shared subsequence."""
    p, r = _words(prediction), _words(reference)
    if not p or not r:
        return 1.0 if not p and not r else 0.0
    row = [0] * (len(r) + 1)
    for token in p:
        previous = 0
        for j, ref_token in enumerate(r, 1):
            saved = row[j]
            row[j] = previous + 1 if token == ref_token else max(row[j], row[j - 1])
            previous = saved
    lcs = row[-1]
    if not lcs:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


# ── Task 1: ChrF++ (metrics/chrf.py) ─────────────────────────────────────────
def _f_score(pred: Counter, ref: Counter, beta: float = 2.0) -> float:
    overlap = sum((pred & ref).values())
    if not pred or not ref or not overlap:
        return 0.0
    precision, recall = overlap / sum(pred.values()), overlap / sum(ref.values())
    return (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall)


def _chrf_plus_plus(prediction: str, reference: str) -> float:
    """Character 1-6 gram and word 1-2 gram F-scores (beta = 2), averaged."""
    p, r = _normalize_text(prediction), _normalize_text(reference)
    char_scores = [_f_score(_ngrams(list(p), n), _ngrams(list(r), n)) for n in range(1, 7)]
    word_scores = [_f_score(_ngrams(_words(p), n), _ngrams(_words(r), n)) for n in range(1, 3)]
    return sum(char_scores + word_scores) / 8


# ── Task 2: accuracy and macro F1 (metrics/recognition_score.py) ─────────────
def _accuracy(predictions: list[str], references: list[str]) -> float:
    if not predictions or len(predictions) != len(references):
        raise ValueError("prediction/reference labels must match and be non-empty")
    return sum(p == r for p, r in zip(predictions, references)) / len(references)


def _macro_f1(predictions: list[str], references: list[str]) -> float:
    """Unweighted mean F1 over the union of predicted and reference labels."""
    if not predictions or len(predictions) != len(references):
        raise ValueError("prediction/reference labels must match and be non-empty")
    classes = set(predictions) | set(references)
    scores: list[float] = []
    for label in classes:
        true_positive = sum(p == label and r == label for p, r in zip(predictions, references))
        false_positive = sum(p == label and r != label for p, r in zip(predictions, references))
        false_negative = sum(p != label and r == label for p, r in zip(predictions, references))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else (2 * true_positive) / denominator)
    return sum(scores) / len(scores)


# ── Alignment and validation ─────────────────────────────────────────────────
def _id_key(series: pd.Series) -> pd.Series:
    """Canonical join key so ``1001``, ``1001.0`` and ``" 1001 "`` all match."""
    text = series.astype(str).str.strip()
    numeric = pd.to_numeric(text, errors="coerce")
    whole = numeric.notna() & (numeric % 1 == 0)
    if bool(whole.all()):
        return numeric.astype("int64").astype(str)
    return text


def _usage_column(frame: pd.DataFrame) -> Optional[str]:
    return next((c for c in frame.columns if str(c).strip().lower() == "usage"), None)


def _align(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str,
) -> pd.DataFrame:
    """Join submission onto solution by row id and validate the contract."""
    for label, frame in (("solution", solution), ("submission", submission)):
        if row_id_column_name not in frame.columns:
            raise ParticipantVisibleError(
                f"The {label} file has no '{row_id_column_name}' column."
            )
        if frame[row_id_column_name].isna().any():
            raise ParticipantVisibleError(
                f"The {label} file contains empty {row_id_column_name} values."
            )
    for column in REQUIRED_COLUMNS:
        if column not in solution.columns:
            raise ParticipantVisibleError(
                f"The solution file is missing the required '{column}' column; "
                "contact the organizers."
            )
        if column not in submission.columns:
            raise ParticipantVisibleError(
                f"Submission is missing the required '{column}' column. "
                f"Expected exactly: {row_id_column_name}, task_type, prediction."
            )

    # Kaggle's Usage column assigns each solution row to the public board, the
    # private board, or neither. Rows marked Ignored are not scored, and a
    # submission row for one of them is skipped rather than called unknown.
    scorable = pd.Series(True, index=solution.index)
    usage_column = _usage_column(solution)
    if usage_column is not None:
        usage = solution[usage_column].astype(str).str.strip().str.lower()
        scorable = usage != "ignored"
    ignored_keys = (
        set(_id_key(solution.loc[~scorable, row_id_column_name]))
        if usage_column is not None else set()
    )

    scorable_solution = solution.loc[scorable]
    if scorable_solution.empty:
        raise ParticipantVisibleError("The solution file contains no scorable rows.")

    sol = scorable_solution.assign(
        __key=_id_key(scorable_solution[row_id_column_name]))
    sub = submission.assign(__key=_id_key(submission[row_id_column_name]))
    if ignored_keys:
        sub = sub[~sub["__key"].isin(ignored_keys)]

    if sub["__key"].duplicated().any():
        duplicates = sorted(sub.loc[sub["__key"].duplicated(), row_id_column_name].astype(str).unique())
        raise ParticipantVisibleError(
            f"Submission repeats {len(duplicates)} {row_id_column_name} value(s), "
            f"for example {duplicates[:5]}. Every test row must appear exactly once."
        )

    solution_keys, submission_keys = set(sol["__key"]), set(sub["__key"])
    missing = sorted(solution_keys - submission_keys)
    unknown = sorted(submission_keys - solution_keys)
    if missing:
        raise ParticipantVisibleError(
            f"Submission is missing {len(missing)} of {len(solution_keys)} required "
            f"{row_id_column_name} value(s), for example {missing[:5]}. "
            "Emit one row for every row of test.csv."
        )
    if unknown:
        raise ParticipantVisibleError(
            f"Submission contains {len(unknown)} {row_id_column_name} value(s) that are "
            f"not in test.csv, for example {unknown[:5]}."
        )

    submission_side = sub[["__key", "task_type", "prediction"]].rename(
        columns={"task_type": "__submitted_task", "prediction": "__submitted_prediction"}
    )
    merged = sol.merge(submission_side, on="__key", how="left")

    submitted_task = merged["__submitted_task"].astype(str).str.strip()
    reference_task = merged["task_type"].astype(str).str.strip()
    mismatched = merged.loc[submitted_task != reference_task, row_id_column_name]
    if len(mismatched):
        raise ParticipantVisibleError(
            f"{len(mismatched)} row(s) declare a task_type that disagrees with test.csv, "
            f"for example {sorted(mismatched.astype(str).unique())[:5]}. "
            "Copy task_type from test.csv verbatim; never infer it."
        )
    if not set(reference_task) <= set(TASK_TYPES):
        unexpected = sorted(set(reference_task) - set(TASK_TYPES))
        raise ParticipantVisibleError(
            f"task_type must be one of {TASK_TYPES}; found {unexpected}."
        )

    predictions = merged["__submitted_prediction"]
    if predictions.isna().any():
        bad = sorted(merged.loc[predictions.isna(), row_id_column_name].astype(str).unique())
        raise ParticipantVisibleError(
            f"{len(bad)} row(s) have an empty prediction, for example {bad[:5]}. "
            "Null, NaN and blank predictions are rejected."
        )
    merged["__submitted_prediction"] = predictions.astype(str)
    if (merged["__submitted_prediction"] == "").any():
        bad = sorted(merged.loc[merged["__submitted_prediction"] == "", row_id_column_name].astype(str).unique())
        raise ParticipantVisibleError(
            f"{len(bad)} row(s) have an empty prediction, for example {bad[:5]}. "
            "Null, NaN and blank predictions are rejected."
        )

    return merged


# ── Scoring ──────────────────────────────────────────────────────────────────
def compute_components(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str = DEFAULT_ROW_ID_COLUMN,
) -> dict[str, float]:
    """Return every component score plus the final leaderboard score.

    Not called by Kaggle -- it exists so the host can inspect a breakdown with
    ``python metric.py solution.csv submission.csv``.
    """
    merged = _align(solution, submission, row_id_column_name)

    translation = merged[merged["task_type"].astype(str).str.strip() == "translation"]
    recognition = merged[merged["task_type"].astype(str).str.strip() == "recognition"]

    components: dict[str, float] = {}
    task_scores: list[float] = []

    if len(translation):
        predicted = [_normalize_text(v) for v in translation["__submitted_prediction"]]
        reference = [_normalize_text(v) for v in translation["prediction"]]
        bleu4 = _corpus_bleu4(predicted, reference)
        rouge_l = sum(_rouge_l(p, r) for p, r in zip(predicted, reference)) / len(predicted)
        chrf = sum(_chrf_plus_plus(p, r) for p, r in zip(predicted, reference)) / len(predicted)
        t1 = (T1_WEIGHTS["bleu4"] * bleu4
              + T1_WEIGHTS["rouge_l"] * rouge_l
              + T1_WEIGHTS["chrf++"] * chrf)
        components.update({"t1_bleu4": bleu4, "t1_rouge_l": rouge_l, "t1_chrf++": chrf, "t1": t1})
        task_scores.append(t1)

    if len(recognition):
        predicted = list(recognition["__submitted_prediction"])
        reference = list(recognition["prediction"])
        accuracy = _accuracy(predicted, reference)
        macro_f1 = _macro_f1(predicted, reference)
        t2 = T2_ACCURACY_WEIGHT * accuracy + T2_MACRO_F1_WEIGHT * macro_f1
        components.update({"t2_accuracy": accuracy, "t2_macro_f1": macro_f1, "t2": t2})
        task_scores.append(t2)

    if not task_scores:
        raise ParticipantVisibleError(
            "Solution contains neither translation nor recognition rows."
        )

    # Equal task weights. When a leaderboard split happens to hold only one task
    # the present task carries full weight rather than scoring the missing task
    # as zero, which would otherwise penalise every participant identically.
    final = sum(task_scores) / len(task_scores)
    components["t1_rows"] = float(len(translation))
    components["t2_rows"] = float(len(recognition))
    components["final"] = min(max(final, 0.0), 1.0)
    return components


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str,
) -> float:
    """Official AIDA 2026 NSL leaderboard score.

    Args:
        solution: Ground-truth rows with the row id, ``task_type`` and the
            reference ``prediction``. May carry Kaggle's ``Usage`` column.
        submission: Participant rows with the row id, ``task_type`` and the
            predicted ``prediction``.
        row_id_column_name: Name of the shared identifier column, supplied by
            Kaggle (``sequence_id`` for this competition).

    Returns:
        The final score in ``[0.0, 1.0]``.

    Raises:
        ParticipantVisibleError: If the submission breaks the documented format.
    """
    return float(compute_components(solution, submission, row_id_column_name)["final"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score a submission with the official AIDA 2026 NSL metric."
    )
    parser.add_argument("solution", help="ground-truth CSV; never distribute")
    parser.add_argument("submission", help="participant submission CSV")
    parser.add_argument("--row-id-column", default=DEFAULT_ROW_ID_COLUMN)
    args = parser.parse_args()

    components = compute_components(
        pd.read_csv(args.solution, dtype={args.row_id_column: "object"}),
        pd.read_csv(args.submission, dtype={args.row_id_column: "object"}),
        args.row_id_column,
    )

    rows = [
        ("T1  BLEU-4", components.get("t1_bleu4"), T1_WEIGHTS["bleu4"] * T1_TASK_WEIGHT),
        ("T1  ROUGE-L", components.get("t1_rouge_l"), T1_WEIGHTS["rouge_l"] * T1_TASK_WEIGHT),
        ("T1  ChrF++", components.get("t1_chrf++"), T1_WEIGHTS["chrf++"] * T1_TASK_WEIGHT),
        ("T1  task score", components.get("t1"), T1_TASK_WEIGHT),
        ("T2  Accuracy", components.get("t2_accuracy"), T2_ACCURACY_WEIGHT * T2_TASK_WEIGHT),
        ("T2  Macro F1", components.get("t2_macro_f1"), T2_MACRO_F1_WEIGHT * T2_TASK_WEIGHT),
        ("T2  task score", components.get("t2"), T2_TASK_WEIGHT),
    ]
    print(f"rows scored: T1={int(components['t1_rows'])} T2={int(components['t2_rows'])}")
    print(f"{'metric':<16}{'score':>10}{'weight':>9}{'contribution':>14}")
    for name, value, weight in rows:
        if value is None:
            print(f"{name:<16}{'n/a':>10}{weight:>8.0%}{'n/a':>14}")
        else:
            print(f"{name:<16}{value:>10.6f}{weight:>8.0%}{value * weight:>14.6f}")
    print(f"{'FINAL':<16}{components['final']:>10.6f}{1.0:>8.0%}{components['final']:>14.6f}")


# A Kaggle metric notebook also runs with __name__ == "__main__", but with no
# CLI arguments, so argparse would abort the notebook. Only run the CLI from a shell.
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
