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

    # The 9 features the Random Forest model is trained on.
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
    ) -> pd.DataFrame:
        """Transform multiple resume/ATS pairs into a feature DataFrame.

        Args:
            resumes_data: List of parsed resume dictionaries.
            ats_results: List of ATS analysis result dictionaries
                         (must contain `score_breakdown`).

        Returns:
            DataFrame with columns matching `self._columns`.
        """
        if len(resumes_data) != len(ats_results):
            raise ValueError(
                f"resumes_data ({len(resumes_data)}) and ats_results "
                f"({len(ats_results)}) must have the same length."
            )

        rows = [
            self._extract_features(resume, ats)
            for resume, ats in zip(resumes_data, ats_results)
        ]
        df = pd.DataFrame(rows)
        # Ensure column order matches what the model expects
        return df[self._columns]

    # ── Single transform (used during prediction) ───────────────────

    def transform_single(
        self,
        resume_data: dict[str, Any],
        ats_result: dict[str, Any],
    ) -> pd.DataFrame:
        """Transform a single resume/ATS pair into a 1-row DataFrame.

        Args:
            resume_data: Parsed resume dictionary.
            ats_result: ATS analysis result dictionary (must contain
                        `score_breakdown`).

        Returns:
            Single-row DataFrame with columns matching `self._columns`.
        """
        row = self._extract_features(resume_data, ats_result)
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
    ) -> dict[str, float | int]:
        """Extract the 9 features from a single resume/ATS pair."""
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
        }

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