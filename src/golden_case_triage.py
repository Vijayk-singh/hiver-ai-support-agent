"""Binary customer-comment triage trained on the curated 150-case benchmark.

The model predicts whether a new comment should be routed to AI handling or
human handling. The decision layer is deliberately conservative: critical
safety patterns and comments outside the benchmark's similarity coverage go
to a human instead of being auto-handled.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "data" / "golden_evaluation_set.csv"

AI_HANDLE = "AI_HANDLE"
HUMAN_HANDLE = "HUMAN_HANDLE"

# This is a safety routing layer, not a substitute for reviewing the full policy.
SAFETY_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "Possible account compromise or unauthorized access",
        re.compile(
            r"\b(?:hacked|account compromised|someone (?:has )?(?:accessed|is using) my account|"
            r"unauthori[sz]ed access|unknown login|stolen credentials|account takeover)\b",
            re.I,
        ),
    ),
    (
        "Possible payment fraud or disputed financial transaction",
        re.compile(
            r"\b(?:charged twice|double charged|charged me twice|unauthori[sz]ed (?:charge|payment)|"
            r"fraud(?:ulent)? (?:charge|payment|transaction)|money (?:was )?deducted twice|"
            r"payment dispute|money (?:was )?taken from my account)\b",
            re.I,
        ),
    ),
    (
        "Delivery non-receipt, loss or suspected theft",
        re.compile(
            r"\b(?:marked (?:as )?delivered.{0,45}(?:never received|not received|did not arrive)|"
            r"(?:never received|not received|never arrived|did not arrive).{0,45}(?:package|parcel|order)|"
            r"(?:package|parcel|order).{0,35}(?:lost|stolen)|stolen (?:package|parcel))\b",
            re.I,
        ),
    ),
    (
        "Legal threat or immediate time-critical situation",
        re.compile(
            r"\b(?:lawyer|legal action|lawsuit|sue you|police complaint|"
            r"emergency|urgent medical|hospital today|flight today|wedding today)\b",
            re.I,
        ),
    ),
]


class GoldenCaseTriage:
    """Train and run a local, explainable binary classifier using curated cases."""

    def __init__(self, benchmark_path: Path = DEFAULT_BENCHMARK_PATH):
        self.benchmark_path = Path(benchmark_path)
        self.texts, self.labels, self.case_ids = self._load_benchmark()

        label_counts = pd.Series(self.labels).value_counts().to_dict()
        if set(label_counts) != {AI_HANDLE, HUMAN_HANDLE}:
            raise ValueError(
                "The curated benchmark must contain both AUTO_HANDLE and ESCALATE labels."
            )
        if min(label_counts.values()) < 2:
            raise ValueError("At least two examples of each decision are required.")

        self.model = self._build_model()
        self.cv_metrics = self._cross_validate_policy()
        self.model.fit(self.texts, self.labels)

        self.feature_transformer = self.model.named_steps["features"]
        self.training_matrix = self.feature_transformer.transform(self.texts)
        self.coverage_threshold = self._coverage_threshold(self.training_matrix)
        self.class_index = {
            label: index
            for index, label in enumerate(self.model.named_steps["classifier"].classes_)
        }
        self.label_counts = {
            AI_HANDLE: int(label_counts.get(AI_HANDLE, 0)),
            HUMAN_HANDLE: int(label_counts.get(HUMAN_HANDLE, 0)),
        }

    def _load_benchmark(self) -> Tuple[List[str], List[str], List[str]]:
        if not self.benchmark_path.exists():
            raise FileNotFoundError(
                f"Curated benchmark file not found: {self.benchmark_path}"
            )

        frame = pd.read_csv(self.benchmark_path, dtype=str, keep_default_na=False)
        if "customer_text" not in frame.columns:
            raise ValueError("Benchmark CSV must contain a customer_text column.")

        # Prefer the explicit gold label; retain manually corrected labels as a
        # compatibility fallback for older copies of the curated dataset.
        label_column = (
            "gold_escalation"
            if "gold_escalation" in frame.columns
            else "manually_corrected_escalation"
        )
        if label_column not in frame.columns:
            raise ValueError(
                "Benchmark CSV needs gold_escalation or manually_corrected_escalation."
            )

        texts: List[str] = []
        labels: List[str] = []
        case_ids: List[str] = []

        for _, row in frame.iterrows():
            text = str(row.get("customer_text", "")).strip()
            raw_label = str(row.get(label_column, "")).strip().upper()
            if not text or raw_label not in {"AUTO_HANDLE", "ESCALATE"}:
                continue

            texts.append(text)
            labels.append(HUMAN_HANDLE if raw_label == "ESCALATE" else AI_HANDLE)
            case_ids.append(str(row.get("customer_tweet_id", "")).strip())

        if len(texts) < 10:
            raise ValueError(
                f"Only {len(texts)} usable labelled comments were found; at least 10 are required."
            )

        return texts, labels, case_ids

    @staticmethod
    def _build_model() -> Pipeline:
        features = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        strip_accents="unicode",
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=6000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "character",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        lowercase=True,
                        strip_accents="unicode",
                        ngram_range=(3, 5),
                        min_df=1,
                        max_features=24000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        classifier = LogisticRegression(
            class_weight="balanced",
            C=1.0,
            max_iter=2000,
            random_state=42,
        )
        return Pipeline(
            [
                ("features", features),
                ("classifier", classifier),
            ]
        )

    @staticmethod
    def _coverage_threshold(training_matrix) -> float:
        """Estimate the lower edge of similarity seen between benchmark cases."""
        if training_matrix.shape[0] < 2:
            return 0.0
        similarities = cosine_similarity(training_matrix)
        np.fill_diagonal(similarities, -1.0)
        nearest = similarities.max(axis=1)
        # A conservative lower-tail estimate from the training corpus.
        return float(max(0.02, np.percentile(nearest, 5)))

    @staticmethod
    def _safety_override(text: str) -> Optional[str]:
        for reason, pattern in SAFETY_PATTERNS:
            if pattern.search(text):
                return reason
        return None

    @staticmethod
    def _neighbor_human_share(
        similarities: np.ndarray, labels: List[str], top_k: int = 3
    ) -> Tuple[float, List[int]]:
        count = min(top_k, len(similarities))
        indices = np.argsort(similarities)[::-1][:count]
        weights = np.maximum(similarities[indices], 0.0)
        if float(weights.sum()) <= 1e-12:
            return 0.5, [int(index) for index in indices]
        human_weights = sum(
            float(weights[position])
            for position, index in enumerate(indices)
            if labels[int(index)] == HUMAN_HANDLE
        )
        return float(human_weights / weights.sum()), [int(index) for index in indices]

    @staticmethod
    def _route(
        human_risk_score: float,
        max_similarity: float,
        coverage_threshold: float,
        safety_override: Optional[str],
    ) -> Tuple[str, str]:
        if safety_override:
            return HUMAN_HANDLE, safety_override

        # An unfamiliar comment should not be auto-handled simply because the
        # classifier has a low human-risk score.
        if max_similarity < coverage_threshold:
            return (
                HUMAN_HANDLE,
                "The comment is outside the similarity coverage of the curated cases; human review is safer.",
            )

        # The threshold favors recall of escalation-worthy comments. It is a
        # product decision and must be reassessed as more reviewed cases accrue.
        if human_risk_score >= 0.45:
            return (
                HUMAN_HANDLE,
                "The curated-case classifier and nearest examples indicate elevated human-escalation risk.",
            )

        # Borderline scores are sent to a person rather than automatically handled.
        if abs(human_risk_score - 0.45) <= 0.05:
            return (
                HUMAN_HANDLE,
                "The model score is close to the routing threshold; human review is required.",
            )

        return (
            AI_HANDLE,
            "The comment resembles curated cases labelled for automated handling and no safety override was triggered.",
        )

    def _cross_validate_policy(self) -> Dict[str, Any]:
        """Out-of-fold evaluation of the full decision policy on the curated set."""
        labels_array = np.asarray(self.labels)
        class_counts = pd.Series(self.labels).value_counts()
        folds = min(5, int(class_counts.min()))
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

        predictions: List[str] = [""] * len(self.texts)
        for train_indices, test_indices in splitter.split(self.texts, labels_array):
            fold_model = clone(self._build_model())
            train_texts = [self.texts[int(i)] for i in train_indices]
            test_texts = [self.texts[int(i)] for i in test_indices]
            train_labels = [self.labels[int(i)] for i in train_indices]
            fold_model.fit(train_texts, train_labels)

            fold_features = fold_model.named_steps["features"]
            train_matrix = fold_features.transform(train_texts)
            test_matrix = fold_features.transform(test_texts)
            coverage = self._coverage_threshold(train_matrix)
            probabilities = fold_model.predict_proba(test_texts)
            classes = list(fold_model.named_steps["classifier"].classes_)
            human_index = classes.index(HUMAN_HANDLE)

            for row_number, original_index in enumerate(test_indices):
                model_human_score = float(probabilities[row_number][human_index])
                similarities = cosine_similarity(
                    test_matrix[row_number], train_matrix
                ).ravel()
                max_similarity = float(similarities.max()) if len(similarities) else 0.0
                neighbor_human_share, _ = self._neighbor_human_share(
                    similarities, train_labels, top_k=3
                )
                combined_human_risk = (
                    0.70 * model_human_score + 0.30 * neighbor_human_share
                )
                override = self._safety_override(test_texts[row_number])
                decision, _ = self._route(
                    combined_human_risk, max_similarity, coverage, override
                )
                predictions[int(original_index)] = decision

        y_true = labels_array
        y_pred = np.asarray(predictions)
        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[AI_HANDLE, HUMAN_HANDLE],
        )
        true_ai, false_human, false_auto, true_human = [
            int(value) for value in matrix.ravel()
        ]
        human_support = true_human + false_auto
        ai_support = true_ai + false_human

        return {
            "evaluation_method": f"{folds}-fold stratified cross-validation (out-of-fold)",
            "evaluation_cases": int(len(self.texts)),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "human_precision": round(
                float(precision_score(y_true, y_pred, pos_label=HUMAN_HANDLE, zero_division=0)),
                4,
            ),
            "human_recall": round(
                float(recall_score(y_true, y_pred, pos_label=HUMAN_HANDLE, zero_division=0)),
                4,
            ),
            "human_f1": round(
                float(f1_score(y_true, y_pred, pos_label=HUMAN_HANDLE, zero_division=0)),
                4,
            ),
            "dangerous_auto_handle_rate": round(
                float(false_auto / human_support) if human_support else 0.0,
                4,
            ),
            "false_human_handle_rate": round(
                float(false_human / ai_support) if ai_support else 0.0,
                4,
            ),
            "confusion_matrix": {
                "true_ai_handle": true_ai,
                "false_human_handle": false_human,
                "false_auto_handle": false_auto,
                "true_human_handle": true_human,
            },
        }

    def classify(self, comment: str, top_k: int = 3) -> Dict[str, Any]:
        text = str(comment or "").strip()
        if not text:
            raise ValueError("Enter a customer comment.")
        if len(text) > 5000:
            raise ValueError("Comment is too long. Maximum length is 5,000 characters.")

        probabilities = self.model.predict_proba([text])[0]
        model_human_score = float(probabilities[self.class_index[HUMAN_HANDLE]])
        ai_score = float(probabilities[self.class_index[AI_HANDLE]])

        query_matrix = self.feature_transformer.transform([text])
        similarities = cosine_similarity(query_matrix, self.training_matrix).ravel()
        neighbor_human_share, neighbor_indices = self._neighbor_human_share(
            similarities, self.labels, top_k=top_k
        )
        # Blend the global supervised classifier with a similarity-weighted
        # vote from the closest human-curated examples.
        human_risk_score = (
            0.70 * model_human_score + 0.30 * neighbor_human_share
        )
        max_similarity = float(similarities.max()) if len(similarities) else 0.0
        override = self._safety_override(text)

        decision, reason = self._route(
            human_risk_score,
            max_similarity,
            self.coverage_threshold,
            override,
        )

        matched_cases = []
        for index in neighbor_indices:
            source_text = self.texts[index]
            matched_cases.append(
                {
                    "case_id": self.case_ids[index] or f"CURATED-{index + 1:03d}",
                    "comment": source_text[:380] + ("…" if len(source_text) > 380 else ""),
                    "gold_decision": self.labels[index],
                    "similarity": round(float(similarities[index]), 4),
                }
            )

        return {
            "decision": decision,
            "decision_label": "Human handle" if decision == HUMAN_HANDLE else "AI handle",
            "reason": reason,
            "human_risk_score": round(human_risk_score, 4),
            "model_human_score": round(model_human_score, 4),
            "ai_handle_score": round(ai_score, 4),
            "nearest_case_similarity": round(max_similarity, 4),
            "nearest_cases_human_share": round(neighbor_human_share, 4),
            "coverage_threshold": round(self.coverage_threshold, 4),
            "safety_override": override,
            "benchmark_size": len(self.texts),
            "benchmark_label_counts": self.label_counts,
            "matched_cases": matched_cases,
            "model": "TF-IDF word/character n-grams + balanced Logistic Regression",
            "decision_policy": "Safety override → low-coverage fallback → human-risk threshold",
        }
