"""
Feature engineering for the ML candidate shortlisting model.

`FeatureExtractor` transforms raw ATS analysis results and parsed
resume data into the exact feature vector the trained model expects.
It also persists and validates the feature column order so that
prediction-time data always matches training-time data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Transforms ATS/resume data into a model-ready feature vector.

    The feature columns are defined once in `FEATURE_COLUMNS` and used
    by both the training pipeline and the prediction service. The column
    order is saved to a JSON file after training and loaded at prediction
    time to guarantee alignment.

    Usage (training):
        extractor = FeatureExtractor()
        X = extractor.transform(resume_data_list, ats_results_list)

    Usage (prediction):
        extractor = FeatureExtractor()
        extractor.load_columns("data/feature_columns.json")
        X = extractor.transform_single(resume_data, ats_result)
    """

    # The features the Random Forest model is trained on.
    # Order matters — it must be identical between training and prediction.
    FEATURE_COLUMNS: list[str] = [
        "ats_score",
        "skill_match",
        "experience_match",
        "education_match",
        "keyword_match",
        "completeness",
        "num_projects",
        "num_skills",
        "has_certifications",
        "overall_assessment_score",
        "assessment_skill_average",
        "assessment_skill_min",
        "assessment_skill_max",
    ]

    def __init__(self, feature_columns: list[str] | None = None) -> None:
        self._columns = feature_columns or list(self.FEATURE_COLUMNS)

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    # ── Batch transform (used during training) ──────────────────────

    def transform(
        self,
        resumes_data: list[dict[str, Any]],
        ats_results: list[dict[str, Any]],
        assessment_scores: list[float] | None = None,
        assessment_skill_scores: list[dict[str, float] | None] | None = None,
    ) -> pd.DataFrame:
        """Transform multiple resume/ATS pairs into a feature DataFrame.

        Args:
            resumes_data: List of parsed resume dictionaries.
            ats_results: List of ATS analysis result dictionaries
                         (must contain `score_breakdown`).
            assessment_scores: Optional list of questionnaire scores.
            assessment_skill_scores: Optional list of skill-wise score maps.

        Returns:
            DataFrame with columns matching `self._columns`.
        """
        if len(resumes_data) != len(ats_results):
            raise ValueError(
                f"resumes_data ({len(resumes_data)}) and ats_results "
                f"({len(ats_results)}) must have the same length."
            )

        if assessment_scores is None:
            assessment_scores = [None] * len(resumes_data)
        if len(assessment_scores) != len(resumes_data):
            raise ValueError(
                f"assessment_scores ({len(assessment_scores)}) and resumes_data "
                f"({len(resumes_data)}) must have the same length."
            )
        if assessment_skill_scores is None:
            assessment_skill_scores = [None] * len(resumes_data)
        if len(assessment_skill_scores) != len(resumes_data):
            raise ValueError(
                f"assessment_skill_scores ({len(assessment_skill_scores)}) and "
                f"resumes_data ({len(resumes_data)}) must have the same length."
            )

        rows = [
            self._extract_features(resume, ats, score, skill_scores)
            for resume, ats, score, skill_scores in zip(
                resumes_data,
                ats_results,
                assessment_scores,
                assessment_skill_scores,
            )
        ]
        df = pd.DataFrame(rows)
        # Ensure column order matches what the model expects
        return df[self._columns]

    # ── Single transform (used during prediction) ───────────────────

    def transform_single(
        self,
        resume_data: dict[str, Any],
        ats_result: dict[str, Any],
        assessment_score: float | None = None,
        assessment_skill_scores: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """Transform a single resume/ATS pair into a 1-row DataFrame.

        Args:
            resume_data: Parsed resume dictionary.
            ats_result: ATS analysis result dictionary (must contain
                        `score_breakdown`).
            assessment_score: Optional candidate questionnaire score.
            assessment_skill_scores: Optional skill-wise questionnaire scores.

        Returns:
            Single-row DataFrame with columns matching `self._columns`.
        """
        row = self._extract_features(
            resume_data,
            ats_result,
            assessment_score,
            assessment_skill_scores,
        )
        df = pd.DataFrame([row])
        return df[self._columns]

    # ── Column persistence ──────────────────────────────────────────

    def save_columns(self, path: str | Path) -> None:
        """Save the feature column list to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self._columns, f)
        logger.info("Saved %d feature columns to %s", len(self._columns), path)

    def load_columns(self, path: str | Path) -> list[str]:
        """Load feature columns from a JSON file and validate them.

        Args:
            path: Path to the feature_columns.json file.

        Returns:
            The loaded list of column names.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the loaded columns don't match the expected
                        feature set.
        """
        path = Path(path)
        with open(path) as f:
            loaded: list[str] = json.load(f)

        expected = set(self.FEATURE_COLUMNS)
        loaded_set = set(loaded)
        if loaded_set != expected:
            missing = expected - loaded_set
            extra = loaded_set - expected
            raise ValueError(
                f"Feature column mismatch. "
                f"Missing: {sorted(missing)}. Extra: {sorted(extra)}."
            )

        self._columns = loaded
        logger.info("Loaded %d feature columns from %s", len(loaded), path)
        return self._columns

    # ── Internal helpers ────────────────────────────────────────────

    def _extract_features(
        self,
        resume_data: dict[str, Any],
        ats_result: dict[str, Any],
        assessment_score: float | None = None,
        assessment_skill_scores: dict[str, float] | None = None,
    ) -> dict[str, float | int]:
        """Extract model features from a single resume/ATS/assessment pair."""
        breakdown = ats_result.get("score_breakdown", {})

        # Count projects from the parsed resume data
        projects_raw = resume_data.get("projects", "")
        num_projects = self._count_items(projects_raw)

        # Count skills
        skills_raw = resume_data.get("skills", [])
        num_skills = len(skills_raw) if isinstance(skills_raw, list) else 0

        # Certifications presence
        certs_raw = resume_data.get("certifications", "")
        has_certifications = 1 if self._has_content(certs_raw) else 0

        # Overall assessment score: if provided use it, otherwise fall back to skill_match
        if assessment_score is not None:
            eval_score = float(assessment_score)
        else:
            eval_score = float(breakdown.get("skills", ats_result.get("ats_score", 0)))

        skill_average, skill_min, skill_max = self._assessment_skill_features(
            assessment_skill_scores,
            fallback=eval_score,
        )

        return {
            "ats_score": float(ats_result.get("ats_score", 0)),
            "skill_match": float(breakdown.get("skills", 0)),
            "experience_match": float(breakdown.get("experience", 0)),
            "education_match": float(breakdown.get("education", 0)),
            "keyword_match": float(breakdown.get("keywords", 0)),
            "completeness": float(breakdown.get("completeness", 0)),
            "num_projects": float(num_projects),
            "num_skills": float(num_skills),
            "has_certifications": float(has_certifications),
            "overall_assessment_score": eval_score,
            "assessment_skill_average": skill_average,
            "assessment_skill_min": skill_min,
            "assessment_skill_max": skill_max,
        }

    @staticmethod
    def _assessment_skill_features(
        skill_scores: dict[str, float] | None,
        *,
        fallback: float,
    ) -> tuple[float, float, float]:
        """Summarize relevant skill-level assessment scores for a fixed model vector."""
        if not skill_scores:
            fallback_score = float(fallback)
            return fallback_score, fallback_score, fallback_score

        values = [
            max(0.0, min(100.0, float(score)))
            for score in skill_scores.values()
            if score is not None
        ]
        if not values:
            fallback_score = float(fallback)
            return fallback_score, fallback_score, fallback_score

        return (
            round(sum(values) / len(values), 2),
            round(min(values), 2),
            round(max(values), 2),
        )

    @staticmethod
    def _count_items(value: Any) -> int:
        """Count items in a projects/certifications field."""
        if not value:
            return 0
        if isinstance(value, list):
            return len([v for v in value if str(v).strip()])
        if isinstance(value, str):
            lines = [ln.strip() for ln in value.split("\n") if ln.strip()]
            return len(lines)
        return 0

    @staticmethod
    def _has_content(value: Any) -> bool:
        """Check if a field has meaningful content."""
        if not value:
            return False
        if isinstance(value, list):
            return any(str(v).strip() for v in value)
        if isinstance(value, str):
            return bool(value.strip())
        return bool(value)
